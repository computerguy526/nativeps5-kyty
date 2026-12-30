#include "graphics/psm/psm_shader.h"
#include "keel/stall.h"

#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_cache_state.h"
#include "graphics/psm/psm_guard.h"
#include "graphics/psm/psm_jobs.h"
#include "graphics/psm/psm_output_adapt.h"
#include "graphics/psm/psm_pipeline.h"
#include "graphics/psm/psm_settings.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

// Switches (read once):
//   NPS5_PSM_MATH=0|1|2          MTLMathMode safe / relaxed (default) / fast
//   NPS5_PSM_UNCHECKED=1         every module without bounds checks (ShaderFlagUnchecked)
//   NPS5_PSM_SHADER_OPT=<mask>   1 fast half exports, 2 near reads unchecked, 4 constant reads (default 7); off:
//                                8 constant reads beside our own feedback, 16 loop exits merged, 32 exact maths only
//                                where asked for, 64 short denormal flush, 128 page groups, 256 fast sines,
//                                512 fast roots, 1024 a budget per loop nest, 2048 node test called (psm_spirv.h)
//   NPS5_PSM_LINK=1              vertex functions hand over only what the pixel function reads (psm_shader.h)
//   NPS5_PSM_WAVE_ALL=0          wave operations may run in fewer lanes than their block's (psm_spirv.h)
//   NPS5_PSM_LOOP_BUDGET=<n>    loop iterations of a vertex/pixel invocation (default 4096)
//   NPS5_PSM_BOUNDS=1            all bounds on kernels' loops (psm_spirv.h; default 0)
//   NPS5_PSM_LOOP_COUNT=1        counts the threads that ran out of one (psm_loops.h; a diagnostic, default 0)
//   NPS5_PSM_RAY_NODES=<n>       hierarchy nodes a ray of a kernel may test (default 0: KYTY_RT_NODE_BUDGET's, psm_settings.h)
//   NPS5_PSM_SHADER_DENY=<hash>,...  guest shaders never run (psm_shader.h)
//   NPS5_PSM_MSL_DUMP=<dir>      writes <stage>_<key>.metal (local only)
//   NPS5_PSM_NODE_CALL=1         ray kernels call their node test (NPS5_PSM_SHADER_OPT bit 2048; Rayman's play word)
//   NPS5_PSM_ADAPT_OUTPUTS=1     adapt pixel [[color(n)]] MSL output types to attachment pixel formats (default 0)

namespace Libs::Graphics::Psm {

namespace {

struct Job {
	ShaderModule*         module = nullptr;
	std::vector<uint32_t> spirv;
	uint32_t              missing = 0;
	ShaderModule*         base    = nullptr; // built ahead from other SPIR-V of the same record
	uint32_t              attempt = 0; // failed builds so far
	Jobs::Handle          queued;      // (the state's mutex) null: between two attempts
};

// A build that fails although the MSL itself is fine (the connection to Metal's compiler service
// dropped) is tried again: this often, this far apart (about 60 frames).
constexpr uint32_t MaxRetries = 3;

struct State {
	id<MTLDevice>            device = nil;
	std::filesystem::path    cache;
	std::string              dump;
	int64_t                  math      = 1;
	bool                     unchecked = false;
	bool                     link      = false; // NPS5_PSM_LINK
	bool                     adapt_outputs = false; // NPS5_PSM_ADAPT_OUTPUTS
	uint32_t                 opt       = 0; // ShaderFlags added to every module
	uint32_t                 cs_opt    = 0; // and to every compute module (NPS5_PSM_PAGE_GROUPS)
	uint32_t                 budget    = 0; // NPS5_PSM_LOOP_BUDGET (0: the default)
	std::mutex               mutex;
	std::condition_variable  done;
	std::unordered_map<uint64_t, std::unique_ptr<ShaderModule>> modules;
	std::unordered_map<const ShaderModule*, std::shared_ptr<Job>> open; // asked for and not built
	std::chrono::milliseconds                                   retry_delay {1000};
	std::atomic<uint32_t>                                       faults {0}; // tests: builds to fail
	std::mutex                                                  library_mutex;
	std::unordered_map<std::string, id<MTLLibrary>>             libraries; // by text hash
	std::unordered_map<const ShaderModule*, std::string>        texts; // (library_mutex) for LinkFunctions and VariantFunctions: those the store has not
	std::string                                                 compiler;  // of prebuilt libraries
	std::string                                                 safe_compiler; // m0 variant of compiler
	bool                     stop = false;
	std::atomic<uint64_t>    requested {0}, ready {0}, failed {0}, disk_hits {0}, convert_ns {0}, library_ns {0};
};

State& S() {
	static auto* state = new State; // never destroyed: the compile threads may outlive main()
	return *state;
}

int64_t Env(const char* name, int64_t fallback) {
	const char* v = std::getenv(name);
	return v != nullptr && *v != 0 ? std::strtoll(v, nullptr, 0) : fallback;
}

uint64_t NowNs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

uint64_t Mix(uint64_t h, uint64_t v) {
	return MixKey(h, v);
}

const char* StageName(ShaderType stage) {
	switch (stage) {
		case ShaderType::Vertex: return "vs";
		case ShaderType::Pixel: return "ps";
		case ShaderType::Compute: return "cs";
		case ShaderType::Mesh: return "ms";
		default: return "xx";
	}
}

std::string KeyName(const ShaderModule& m) {
	char text[40];
	std::snprintf(text, sizeof(text), "%s_%016llx", StageName(m.stage),
	              static_cast<unsigned long long>(m.key));
	return text;
}

bool ReadFile(const std::filesystem::path& path, std::string& out) {
	std::ifstream in(path, std::ios::binary);
	if (!in) return false;
	out.assign(std::istreambuf_iterator<char>(in), {});
	return !in.bad();
}

void WriteFile(const std::filesystem::path& path, const void* data, size_t size) {
	auto tmp = path;
	tmp += ".tmp" + std::to_string(reinterpret_cast<uintptr_t>(&tmp));
	{
		std::ofstream out(tmp, std::ios::binary);
		if (!out || !out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size))) return;
	}
	std::error_code error;
	std::filesystem::rename(tmp, path, error);
	if (error) std::filesystem::remove(tmp, error);
}

// The MSL + reflection of a module: one file, "PSMS", reflection size, reflection, text.
bool LoadText(const ShaderModule& m, std::string& msl, ShaderReflection& refl) {
	if (S().cache.empty()) return false;
	std::string bytes;
	if (!ReadFile(S().cache / (KeyName(m) + ".msl"), bytes) || bytes.size() < 8 ||
	    bytes.compare(0, 4, "PSMS") != 0) {
		return false;
	}
	uint32_t size = 0;
	std::memcpy(&size, bytes.data() + 4, 4);
	if (size > bytes.size() - 8) return false;
	if (!DecodeReflection({reinterpret_cast<const uint8_t*>(bytes.data()) + 8, size}, refl)) return false;
	msl = bytes.substr(8 + size);
	return !msl.empty() && MslFits(msl, m.flags);
}

void SaveText(const ShaderModule& m, const std::string& msl, const ShaderReflection& refl) {
	if (S().cache.empty()) return;
	const auto  r    = EncodeReflection(refl);
	const auto  size = static_cast<uint32_t>(r.size());
	std::string bytes("PSMS");
	bytes.append(reinterpret_cast<const char*>(&size), 4);
	bytes.append(reinterpret_cast<const char*>(r.data()), r.size());
	bytes += msl;
	WriteFile(S().cache / (KeyName(m) + ".msl"), bytes.data(), bytes.size());
}

// What a text depends on besides the guest shader and its SPIR-V: the converter and our options.
uint64_t TextAbi(uint32_t flags) {
	return TextKey(flags, S().budget, RayNodeLimit(), SizedBudgetWords());
}

} // namespace

uint64_t ShaderTextAbi() {
	auto& s = S();
	const uint64_t h = Mix(TextAbi(s.opt | (s.unchecked ? ShaderFlagUnchecked : 0u)), s.link ? 1 : 0);
	return s.cs_opt != 0 ? Mix(h, s.cs_opt) : h; // (a list prepared without it is not prepared)
}

namespace {

// The module key of a record: the guest's identity alone, unless a caller asks for a variant the
// record does not name.
uint64_t RecordModuleKey(const Cache::ShaderRecord& record, uint32_t asked) {
	const auto other = asked & ~Cache::FlagsOf(Cache::VariantOf(asked));
	return other != 0 ? Mix(record.Key(), other) : record.Key();
}

// A library of this text: one this process has, one built ahead of time, or from source.
id<MTLLibrary> MakeLibrary(const std::string& msl, const Cache::TextHash& hash, NSError** error,
                           bool safe_math = false) {
	auto&      s        = S();
	const auto math     = safe_math ? MTLMathModeSafe : static_cast<MTLMathMode>(s.math);
	const bool use_safe = math == MTLMathModeSafe && s.math != 0;
	const auto name     = hash.Empty() ? std::string() : (use_safe ? hash.Hex() + "-m0" : hash.Hex());
	if (!name.empty()) {
		{
			std::scoped_lock lock(s.library_mutex);
			if (const auto it = s.libraries.find(name); it != s.libraries.end()) return it->second;
		}
		const auto& compiler = use_safe ? s.safe_compiler : s.compiler;
		if (const auto path = Cache::GetStore().Metallib(hash, compiler); !path.empty()) {
			NSError*       ignored = nil;
			id<MTLLibrary> library = [s.device newLibraryWithURL:[NSURL fileURLWithPath:@(path.c_str())] error:&ignored];
			if (library != nil) {
				std::scoped_lock lock(s.library_mutex);
				s.libraries[name] = library;
				return library;
			}
		}
	}
	MTLCompileOptions* options = [MTLCompileOptions new];
	options.languageVersion    = MTLLanguageVersion3_2;
	options.mathMode           = math;
	options.preserveInvariance = YES;
	NSString*      source      = [[NSString alloc] initWithBytes:msl.data() length:msl.size() encoding:NSUTF8StringEncoding];
	id<MTLLibrary> library     = [s.device newLibraryWithSource:source options:options error:error];
	if (library != nil && !name.empty()) {
		std::scoped_lock lock(s.library_mutex);
		s.libraries[name] = library;
	}
	return library;
}

// What the store has for a record with these flags, and (msl) its text; made from that SPIR-V (0: any). One stored with the
// other ShaderFlagWaveAll will do when the two would be the same, or when it was made before that flag was one.
std::optional<Cache::StoredShader> FindText(const Cache::ShaderRecord& record, uint32_t flags, uint64_t spirv,
                                            std::string* msl = nullptr) {
	auto& store = Cache::GetStore();
	for (const uint32_t f: {flags, flags ^ ShaderFlagWaveAll}) {
		auto found = store.Find(record.Key(), TextAbi(f));
		if (!found.has_value() || (spirv != 0 && found->spirv != spirv)) continue;
		auto text = store.Text(found->text);
		if (!text.has_value() || text->empty() || !MslFits(*text, flags)) continue;
		if (msl != nullptr) *msl = std::move(*text);
		return found;
	}
	return std::nullopt;
}

// The stored text of a record's module, made from that SPIR-V (0: any, which is then set).
bool LoadStored(ShaderModule& m, uint64_t& spirv, std::string& msl) {
	std::string text;
	const auto  stored = FindText(m.record, m.flags, spirv, &text);
	if (!stored.has_value() || !DecodeReflection(stored->reflection, m.refl)) return false;
	msl    = std::move(text);
	m.text = stored->text;
	spirv  = stored->spirv;
	return true;
}

void Queue(const std::shared_ptr<Job>& job, Jobs::Need need = Jobs::Need::Soon);

// True: the module is Ready or Failed. False: it stays Pending, and job is queued again.
bool Build(const std::shared_ptr<Job>& queued) {
	auto& s     = S();
	auto& job   = *queued;
	auto& m     = *job.module;
	bool  final = true;
	@autoreleasepool {
		std::string msl, error;
		bool        transient = false; // an error that says nothing about the MSL
		const auto  t0        = NowNs();
		const bool recorded = m.record.guest != 0 && Cache::IsOpen();
		bool       made     = false; // converted now
		if (recorded ? LoadStored(m, m.spirv, msl) : LoadText(m, msl, m.refl)) {
			s.disk_hits++;
		} else if (job.spirv.empty()) {
			error = "its stored text is damaged";
		} else {
			auto r = SpirvToMsl(job.spirv, m.stage, m.flags, job.missing);
			if (r.ok) {
				msl    = std::move(r.msl);
				m.refl = std::move(r.refl);
				made   = true;
				if (recorded) {
					m.text = Cache::HashText(msl);
				} else {
					SaveText(m, msl, m.refl);
				}
			} else {
				error = "convert: " + r.error;
			}
		}
		const auto t1 = NowNs();
		s.convert_ns += t1 - t0;
		if (error.empty() && !s.dump.empty()) {
			WriteFile(std::filesystem::path(s.dump) / (KeyName(m) + ".metal"), msl.data(), msl.size());
		}
		if (error.empty()) {
			NSError*       ns_error = nil;
			id<MTLLibrary> library  = nil;
			bool fault = false; // (tests)
			for (uint32_t n = s.faults.load(); n != 0 && !fault;) fault = s.faults.compare_exchange_weak(n, n - 1);
			if (!fault) library = MakeLibrary(msl, m.text, &ns_error, m.safe_math);
			if (library == nil) {
				error = std::string("msl: ") + (ns_error != nil ? ns_error.localizedDescription.UTF8String : "?");
				// The compiler's own messages name the source: those errors are the shader's.
				transient = error.find("program_source") == std::string::npos;
			} else {
				m.library  = library;
				m.function = [library newFunctionWithName:@"main0"];
				if (m.function == nil) {
					error     = "no main0";
					transient = true;
				}
			}
			s.library_ns += NowNs() - t1;
		}
		if ((s.link || (s.adapt_outputs && m.stage == ShaderType::Pixel)) && error.empty() && !recorded &&
		    (m.stage == ShaderType::Vertex || m.stage == ShaderType::Pixel)) {
			std::scoped_lock lock(s.library_mutex);
			s.texts[&m] = msl;
		}
		if (!error.empty() && transient && job.attempt < MaxRetries) {
			job.attempt++;
			std::fprintf(stderr, "[psm] shader %s retry %u (%.200s)\n", KeyName(m).c_str(), job.attempt,
			             error.c_str());
			m.library  = nil;
			m.function = nil;
			final      = false;
			std::chrono::milliseconds delay {};
			{
				std::scoped_lock lock(s.mutex);
				job.queued     = nullptr;
				s.open[&m]     = queued;
				delay          = s.retry_delay;
			}
			const std::shared_ptr<Job> again = queued; // (a block keeps a reference as one)
			dispatch_after(dispatch_time(DISPATCH_TIME_NOW, delay.count() * NSEC_PER_MSEC),
			               dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
				               std::scoped_lock lock(S().mutex);
				               Queue(again);
			               });
		} else {
			if (!error.empty()) {
				m.error = error;
				std::fprintf(stderr, "[psm] shader %s failed: %.600s\n", KeyName(m).c_str(), error.c_str());
			}
			if (error.empty() && recorded && made) {
				auto& store = Cache::GetStore();
				if (store.PutText(m.text, msl)) {
					(void)store.Put(m.record.Key(), TextAbi(m.flags), {m.spirv, m.text, EncodeReflection(m.refl)});
				}
			}
			if (job.base != nullptr) {
				// The same text as the module built ahead: its pipelines are this one's.
				const bool same = error.empty() && !m.text.Empty() && job.base->text == m.text;
				if (same) m.key = job.base->key;
				Cache::NoteVerified(same);
				Cache::NoteShader(m.record, same);
			}
			if (!error.empty() && recorded) Cache::NoteFailed(Cache::Failed::Shader);
			{
				std::scoped_lock lock(s.mutex);
				s.open.erase(&m);
				m.state.store(error.empty() ? ShaderState::Ready : ShaderState::Failed, std::memory_order_release);
			}
			(error.empty() ? s.ready : s.failed)++;
			s.done.notify_all();
		}
	}
	return final;
}

// (With the mutex held.)
void Queue(const std::shared_ptr<Job>& job, Jobs::Need need) {
	auto& s = S();
	if (s.stop) return; // (s.open keeps it)
	s.open[job->module] = job;
	job->queued         = Jobs::ThePool().Submit(need, [job] { Build(job); });
}

// The job of a module that nobody builds yet: it is the caller's now. (With the mutex held.)
std::shared_ptr<Job> TakeOpen(const ShaderModule* module) {
	auto&      s  = S();
	const auto it = s.open.find(module);
	if (it == s.open.end() || !Jobs::ThePool().Take(it->second->queued)) return nullptr;
	return it->second;
}

} // namespace

void InitShaders(id<MTLDevice> device, const std::string& cache_dir) {
	auto&            s = S();
	std::scoped_lock lock(s.mutex);
	if (s.device != nil) return;
	s.device    = device;
	s.math      = std::clamp<int64_t>(Env("NPS5_PSM_MATH", 1), 0, 2);
	s.unchecked = Env("NPS5_PSM_UNCHECKED", 0) != 0;
	s.link      = Env("NPS5_PSM_LINK", 0) != 0;
	s.adapt_outputs = OutputAdapt::AdaptOutputsEnabled();
	s.budget   = static_cast<uint32_t>(std::clamp<int64_t>(Env("NPS5_PSM_LOOP_BUDGET", 0), 0, 1 << 20));
	SetGraphicsLoopBudget(s.budget);
	SetRayNodeLimit(Settings::RayNodes(std::getenv("NPS5_PSM_RAY_NODES")));
	s.opt = (static_cast<uint32_t>(Env("NPS5_PSM_SHADER_OPT", ShaderOptDefault)) & ShaderOptMask) << ShaderOptShift;
	if (Env("NPS5_PSM_WAVE_ALL", WaveAllDefault ? 1 : 0) != 0) s.opt |= ShaderFlagWaveAll;
	if (Env("NPS5_PSM_BOUNDS", BoundsDefault ? 1 : 0) != 0) s.opt |= ShaderFlagBounds;
	if (Env("NPS5_PSM_LOOP_COUNT", 0) != 0) s.opt |= ShaderFlagLoopCount;
	if (Env("NPS5_PSM_NODE_CALL", 0) != 0) s.opt |= ShaderFlagNodeCall; // (= NPS5_PSM_SHADER_OPT bit 2048)
	switch (Settings::ComputePageGroups(std::getenv("NPS5_PSM_PAGE_GROUPS"))) {
		case Settings::PageGroups::Off: break;
		case Settings::PageGroups::On: s.cs_opt = ShaderFlagPageGroups; break;
		case Settings::PageGroups::Verify: s.cs_opt = ShaderFlagPageGroups | ShaderFlagPageVerify; break;
		case Settings::PageGroups::Strict: s.cs_opt = ShaderFlagPageGroups | ShaderFlagPageStrict; break;
	}
	if (s.cs_opt != 0) {
		std::fprintf(stderr, "[psm] page groups: compute kernels, %s%s\n", (s.cs_opt & ShaderFlagPageVerify) != 0 ? "verify (reads compared)" : (s.cs_opt & ShaderFlagPageStrict) != 0 ? "strict (budgeted kernels only)" : "grouped",
		             (s.cs_opt & (ShaderFlagPageVerify | ShaderFlagPageStrict)) != 0 && (s.opt & ShaderFlagLoopCount) == 0 ? " - NO NPS5_PSM_LOOP_COUNT: nothing is compared/grouped" : "");
	}
	if (const char* dump = std::getenv("NPS5_PSM_MSL_DUMP"); dump != nullptr && *dump != 0) s.dump = dump;
	std::error_code error;
	if (!s.dump.empty()) std::filesystem::create_directories(s.dump, error);
	if (!cache_dir.empty()) {
		s.cache = std::filesystem::path(cache_dir) / ("psm-msl-v" + std::to_string(SpirvConverterVersion));
		std::filesystem::create_directories(s.cache, error);
		if (error) s.cache.clear();
	}
	@autoreleasepool {
		// Libraries built ahead of time are for one OS version's Metal and one set of options.
		const auto os = NSProcessInfo.processInfo.operatingSystemVersion;
		const auto os_tag = "-os" + std::to_string(os.majorVersion) + "." + std::to_string(os.minorVersion);
		s.compiler      = "m" + std::to_string(s.math) + os_tag;
		s.safe_compiler = "m0" + os_tag;
	}
	device.shouldMaximizeConcurrentCompilation = YES;
}

namespace {
void KeepText(const Job& job) {
	const auto& m = *job.module;
	if (m.record.guest == 0 || !Cache::IsOpen() || job.spirv.empty()) return;
	auto& store = Cache::GetStore();
	if (FindText(m.record, m.flags, m.spirv).has_value()) return;
	auto r = SpirvToMsl(job.spirv, m.stage, m.flags, job.missing);
	if (!r.ok) return;
	const auto hash = Cache::HashText(r.msl);
	if (store.PutText(hash, r.msl)) (void)store.Put(m.record.Key(), TextAbi(m.flags), {m.spirv, hash, EncodeReflection(r.refl)});
}
} // namespace

void ShutdownShaders() {
	auto& s = S();
	{
		std::scoped_lock lock(s.mutex);
		s.stop = true;
	}
	Jobs::ThePool().Stop();
	s.done.notify_all();
	// What was still queued: its text goes to the store (about a millisecond each), so that the next
	// start builds it ahead.
	const auto begin = NowNs();
	std::scoped_lock lock(s.mutex);
	for (const auto& [module, job]: s.open) {
		if (NowNs() - begin < 3000000000ull) KeepText(*job);
	}
}

ShaderModule* GetShaderModule(std::span<const uint32_t> spirv, ShaderType stage, uint64_t id, uint32_t flags,
                              bool wait, uint32_t missing_inputs, uint64_t guest_hash, uint64_t guest_key, bool spare) {
	auto&      s     = S();
	const auto asked = flags;
	const auto need  = spare ? Jobs::Need::Spare : Jobs::Need::Soon;
	if (s.unchecked) flags |= ShaderFlagUnchecked;
	flags |= s.opt | (stage == ShaderType::Compute ? s.cs_opt : 0u);
	uint64_t key = Mix(ConverterVersion(flags), id);
	key          = Mix(key, (uint64_t {flags} << 32u) | missing_inputs);
	key          = Mix(key, static_cast<uint64_t>(stage));
	if (s.budget != 0) key = Mix(key, s.budget);
	if ((flags & ShaderFlagRayLimit) != 0) key = Mix(key, RayNodeLimit());
	if ((flags & ShaderFlagSizedBudget) != 0) key = Mix(key, SizedBudgetWords());
	Cache::ShaderRecord record;
	if (guest_key != 0) {
		record = {guest_key, guest_hash, static_cast<uint32_t>(stage), Cache::VariantOf(asked), missing_inputs};
		key    = RecordModuleKey(record, asked);
	}

	ShaderModule*        module = nullptr;
	std::shared_ptr<Job> own;
	bool                 first = false, ready = false; // the game's first use; built by then
	{
		std::unique_lock lock(s.mutex);
		ShaderModule*    base = nullptr;
		if (guest_key != 0) {
			// Built ahead from SPIR-V that this build's recompiler no longer makes?
			if (const auto it = s.modules.find(key); it != s.modules.end() && it->second->spirv != id) {
				base = it->second.get();
				key  = Mix(key, id);
			}
		}
		auto& entry = s.modules[key];
		if (entry != nullptr && entry->ahead && !entry->live) {
			entry->live = true;
			first       = true;
			ready       = entry->parked || entry->state.load(std::memory_order_acquire) == ShaderState::Ready;
		}
		if (entry != nullptr && entry->parked) {
			entry->parked = false; // (its text is in the store, its library in Metal's cache)
			auto job      = std::make_shared<Job>();
			job->module   = entry.get();
			job->missing  = missing_inputs;
			job->spirv.assign(spirv.begin(), spirv.end());
			if (wait) own = std::move(job);
			else Queue(job, need);
		} else if (entry == nullptr) {
			entry         = std::make_unique<ShaderModule>();
			entry->key    = key;
			entry->record = record;
			entry->spirv  = id;
			entry->live   = true;
			first         = base == nullptr; // (else: once it is known whether the text is the same)
			entry->stage     = stage;
			entry->flags     = flags;
			entry->safe_math = ShaderSafeMath(guest_hash);
			s.requested++;
			if (ShaderDenied(guest_hash)) {
				entry->error = "on the deny list";
				entry->state.store(ShaderState::Failed, std::memory_order_release);
				s.failed++;
				std::fprintf(stderr, "[psm] shader %s failed: guest %016llx is on the deny list\n",
				             KeyName(*entry).c_str(), static_cast<unsigned long long>(guest_hash));
				return entry.get();
			}
			auto job     = std::make_shared<Job>();
			job->module  = entry.get();
			job->missing = missing_inputs;
			job->base    = base;
			job->spirv.assign(spirv.begin(), spirv.end());
			if (wait) own = std::move(job);
			else Queue(job, need);
		} else if (wait && entry->state.load(std::memory_order_acquire) == ShaderState::Pending) {
			own = TakeOpen(entry.get()); // queued but not started: this thread builds it
		}
		module = entry.get();
	}
	if (first && guest_key != 0) {
		Cache::NoteShader(record, ready || spare);
	}
	if (own != nullptr) {
		Build(own);
	}
	if (wait && module->state.load(std::memory_order_acquire) == ShaderState::Pending) {
		Keel::Stall::Scope stall(Keel::Stall::Site::Build, guest_key, 5);
		std::unique_lock   lock(s.mutex);
		s.done.wait(lock, [&] { return s.stop || module->state.load(std::memory_order_acquire) != ShaderState::Pending; });
	}
	return module;
}

bool HelpShaderModule(ShaderModule* module) {
	std::shared_ptr<Job> own;
	{
		std::scoped_lock lock(S().mutex);
		own = TakeOpen(module);
	}
	if (own == nullptr) return false;
	Build(own);
	return true;
}

void RaiseShaderModule(const ShaderModule* module) {
	auto&            s = S();
	std::scoped_lock lock(s.mutex);
	if (const auto it = s.open.find(module); it != s.open.end()) Jobs::ThePool().Raise(it->second->queued, Jobs::Need::Now);
}

uint32_t ParkShaderModules(const ShaderModule* only) {
	auto&            s      = S();
	uint32_t         parked = 0;
	std::scoped_lock lock(s.mutex, s.library_mutex);
	for (auto& [key, m]: s.modules) {
		if ((only != nullptr && m.get() != only) || !m->ahead || m->kept || m->live || m->state.load(std::memory_order_acquire) != ShaderState::Ready ||
		    m->text.Empty() || Cache::GetStore().TextBytes(m->text) == 0) {
			continue;
		}
		m->parked   = true;
		m->library  = nil;
		m->function = nil;
		m->state.store(ShaderState::Pending, std::memory_order_release);
		s.libraries.erase(m->text.Hex());
		parked++;
	}
	return parked;
}

ShaderModule* PrepareShaderModule(const Cache::ShaderRecord& record, std::span<const uint32_t> spirv, uint64_t id, bool keep) {
	if (record.guest == 0 || ShaderDenied(record.program)) return nullptr;
	auto&          s     = S();
	const uint32_t asked = Cache::FlagsOf(record.variant);
	const auto     key   = RecordModuleKey(record, asked);
	std::shared_ptr<Job> again;
	{
		std::scoped_lock lock(s.mutex);
		if (const auto it = s.modules.find(key); it != s.modules.end()) {
			auto& module = *it->second;
			module.kept  = module.kept || keep;
			if (!module.parked) return &module;
			module.parked  = false;
			again          = std::make_shared<Job>();
			again->module  = &module;
			again->missing = record.missing;
			again->spirv.assign(spirv.begin(), spirv.end());
		}
	}
	if (again != nullptr) {
		Build(again);
		return again->module;
	}
	const uint32_t flags  = asked | s.opt | (s.unchecked ? ShaderFlagUnchecked : 0u) |
	                       (record.stage == static_cast<uint32_t>(ShaderType::Compute) ? s.cs_opt : 0u);
	const auto     stored = FindText(record, flags, id);
	const bool     have   = stored.has_value();
	if (!have && spirv.empty()) return nullptr;
	auto module    = std::make_unique<ShaderModule>();
	module->key    = key;
	module->stage  = static_cast<ShaderType>(record.stage);
	module->flags  = flags;
	module->record = record;
	module->spirv  = have ? stored->spirv : id;
	module->text   = have ? stored->text : Cache::TextHash {};
	module->ahead     = true;
	module->kept      = keep;
	module->safe_math = ShaderSafeMath(record.program);
	auto job      = std::make_shared<Job>();
	job->module    = module.get();
	job->missing   = record.missing;
	job->spirv.assign(spirv.begin(), spirv.end());
	{
		std::scoped_lock lock(s.mutex);
		const auto [it, added] = s.modules.try_emplace(key, std::move(module));
		if (!added) return it->second.get();
	}
	s.requested++;
	Build(job);
	return job->module;
}

namespace {
// A built module's text; "": it is not there any more.
std::string TextOf(const ShaderModule& m) {
	auto& s = S();
	{
		std::scoped_lock lock(s.library_mutex);
		if (const auto it = s.texts.find(&m); it != s.texts.end()) return it->second;
	}
	if (m.text.Empty() || !Cache::IsOpen()) return {};
	return Cache::GetStore().Text(m.text).value_or(std::string());
}
} // namespace

id<MTLFunction> FitMeshFunction(const ShaderModule* mesh, const ShaderModule* fragment) {
	if (mesh == nullptr || mesh->stage != ShaderType::Mesh) return nil;
	std::string msl = TextOf(*mesh);
	if (msl.empty() || !MslFitMesh(msl, fragment != nullptr ? fragment->refl.input_locations : 0u)) return nil;
	NSError*        error    = nil;
	id<MTLFunction> function = [MakeLibrary(msl, {}, &error, mesh->safe_math) newFunctionWithName:@"main0"];
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1) < 8) {
		std::fprintf(stderr, "[psm] mesh shader %s puts out more than Metal takes: less of it%s%.300s\n", KeyName(*mesh).c_str(),
		             error != nil ? ": " : "", error != nil ? error.localizedDescription.UTF8String : "");
	}
	return function;
}

static bool ChangeTexts(std::string& vertex, std::string& pixel, uint32_t variant) {
	switch (variant & 0xffu) {
		case PipelineKey::WritesIds: return MslWriteIds(vertex, pixel);
		case PipelineKey::OneInstance: return MslOneInstance(vertex);
		case PipelineKey::SwapOutputs: return MslSwapOutputs(pixel, variant >> 8u & 7u, variant >> 12u & 7u);
		default: return false;
	}
}

LinkedFunctions VariantFunctions(const ShaderModule* vertex, const ShaderModule* fragment, uint32_t variant,
                                 const uint32_t* color_formats) {
	if (vertex == nullptr || fragment == nullptr || fragment->stage != ShaderType::Pixel) return {};
	// A mesh shader stays as it is: only what changes nothing but the pixels' text has one.
	const bool mesh = vertex->stage == ShaderType::Mesh && (variant & 0xffu) == PipelineKey::SwapOutputs;
	if (!mesh && vertex->stage != ShaderType::Vertex) return {};
	std::string vs = mesh ? std::string() : TextOf(*vertex), fs = TextOf(*fragment);
	if ((!mesh && vs.empty()) || fs.empty()) return {};
	if (S().link && !mesh) (void)MslLink(vs, fs);
	LinkedFunctions out;
	NSError*        error = nil;
	const bool      fits  = ChangeTexts(vs, fs, variant);
	if (fits && color_formats != nullptr) {
		uint32_t formats[8] {};
		std::memcpy(formats, color_formats, sizeof(formats));
		(void)OutputAdapt::MslAdaptOutputs(fs, formats);
	}
	@autoreleasepool {
		if (fits && mesh) {
			out.fragment = [MakeLibrary(fs, {}, &error, fragment->safe_math) newFunctionWithName:@"main0"];
		} else if (fits) out.vertex = [MakeLibrary(vs, {}, &error, vertex->safe_math) newFunctionWithName:@"main0"];
		if (out.vertex != nil) out.fragment = [MakeLibrary(fs, {}, &error, fragment->safe_math) newFunctionWithName:@"main0"];
	}
	static std::atomic<uint32_t> logged {0};
	if (out.fragment == nil && logged.fetch_add(1) < 16) {
		std::fprintf(stderr, "[psm] variant %x of %s + %s: none: %.300s\n", variant, KeyName(*vertex).c_str(), KeyName(*fragment).c_str(),
		             error != nil ? error.localizedDescription.UTF8String : "another form of text");
	}
	return out.fragment != nil ? out : LinkedFunctions {};
}

LinkedFunctions LinkFunctions(const ShaderModule* vertex, const ShaderModule* fragment,
                              const uint32_t* color_formats) {
	auto& s = S();
	if (!s.link || vertex == nullptr || fragment == nullptr || vertex->stage != ShaderType::Vertex || fragment->stage != ShaderType::Pixel) return {};
	std::string vs = TextOf(*vertex), fs = TextOf(*fragment);
	LinkStats   stats;
	if (vs.empty() || fs.empty() || !MslLink(vs, fs, &stats)) return {};
	if (color_formats != nullptr) {
		uint32_t formats[8] {};
		std::memcpy(formats, color_formats, sizeof(formats));
		(void)OutputAdapt::MslAdaptOutputs(fs, formats);
	}
	LinkedFunctions out;
	@autoreleasepool {
		const auto make = [](const std::string& msl, bool safe_math) -> id<MTLFunction> {
			NSError*       error   = nil;
			id<MTLLibrary> library = MakeLibrary(msl, {}, &error, safe_math);
			if (library == nil) {
				static std::atomic<uint32_t> logged {0};
				if (logged.fetch_add(1) < 8) std::fprintf(stderr, "[psm] link: %.400s\n", error != nil ? error.localizedDescription.UTF8String : "?");
			}
			return [library newFunctionWithName:@"main0"];
		};
		out.vertex = make(vs, vertex->safe_math);
		if (out.vertex != nil) out.fragment = make(fs, fragment->safe_math);
	}
	if (out.fragment == nil) return {};
	static std::atomic<uint64_t> pipelines {0}, slots[2], components[2];
	slots[0] += stats.slots_before;
	slots[1] += stats.slots_after;
	components[0] += stats.components_before;
	components[1] += stats.components_after;
	if (const auto n = ++pipelines; n == 1 || n % 100 == 0) {
		std::fprintf(stderr, "[psm] link: %llu pipelines, on average %.1f parameters of %.1f components -> %.1f of %.1f\n",
		             static_cast<unsigned long long>(n), double(slots[0]) / double(n), double(components[0]) / double(n),
		             double(slots[1]) / double(n), double(components[1]) / double(n));
	}
	return out;
}

id<MTLFunction> AdaptFragmentFunction(const ShaderModule* fragment, const uint32_t (&color_formats)[8]) {
	if (!OutputAdapt::AdaptOutputsEnabled() || fragment == nullptr || fragment->stage != ShaderType::Pixel) return nil;
	std::string fs = TextOf(*fragment);
	if (fs.empty() || !OutputAdapt::MslAdaptOutputs(fs, color_formats)) return nil;
	id<MTLFunction> fn = nil;
	@autoreleasepool {
		NSError*       error   = nil;
		id<MTLLibrary> library = MakeLibrary(fs, Cache::HashText(fs), &error, fragment->safe_math);
		if (library == nil) {
			static std::atomic<uint32_t> logged {0};
			if (logged.fetch_add(1) < 16) {
				std::fprintf(stderr, "[psm] adapt outputs of %s failed: %.300s\n", KeyName(*fragment).c_str(),
				             error != nil ? error.localizedDescription.UTF8String : "?");
			}
		} else {
			fn = [library newFunctionWithName:@"main0"];
		}
	}
	return fn;
}

uint64_t StoredTextBytes(const Cache::ShaderRecord& record) {
	auto&          s     = S();
	const uint32_t flags = Cache::FlagsOf(record.variant) | s.opt | (s.unchecked ? ShaderFlagUnchecked : 0u) |
	                       (record.stage == static_cast<uint32_t>(ShaderType::Compute) ? s.cs_opt : 0u);
	const auto     found = FindText(record, flags, 0);
	return found.has_value() ? Cache::GetStore().TextBytes(found->text) : 0;
}

namespace {
void AppendHashFile(const char* path, std::vector<uint64_t>& hashes) {
	if (path == nullptr || *path == 0) return;
	std::ifstream in(path);
	std::string   line;
	while (std::getline(in, line)) {
		const auto comment = line.find('#');
		if (comment != std::string::npos) line.resize(comment);
		const auto begin = line.find_first_not_of(" \t\r\n");
		if (begin == std::string::npos) continue;
		char*      end  = nullptr;
		const auto hash = std::strtoull(line.c_str() + begin, &end, 16);
		if (end != line.c_str() + begin) hashes.push_back(hash);
	}
}
} // namespace

bool ShaderDenied(uint64_t guest_hash) {
	static const std::vector<uint64_t> list = [] {
		// 4a8a48db9945ef24 (pixel): hung the GPU in the differential validation, cause unknown.
		std::vector<uint64_t> hashes {0x4a8a48db9945ef24ull};
		const char*           at = std::getenv("NPS5_PSM_SHADER_DENY");
		if (at != nullptr && std::strncmp(at, "none", 4) == 0) {
			hashes.clear();
			at += 4;
		}
		while (at != nullptr && *at != 0) {
			char*      end  = nullptr;
			const auto hash = std::strtoull(at, &end, 16);
			if (end == at) {
				at++; // (a separator)
				continue;
			}
			hashes.push_back(hash);
			at = end;
		}
		return hashes;
	}();
	// Guard::Denied: the shaders that were in flight at a GPU stall or error of an earlier run.
	return guest_hash != 0 &&
	       (std::ranges::find(list, guest_hash) != list.end() || Guard::Denied(guest_hash));
}

bool ShaderSafeMath(uint64_t guest_hash) {
	static const std::vector<uint64_t> list = [] {
		// 8a83497a293619d2 (pixel): sky/sun-glare shader emits NaNs under MTLMathModeRelaxed (black column).
		std::vector<uint64_t> hashes {0x8a83497a293619d2ull};
		AppendHashFile(std::getenv("KYTY_FAST_MATH_DENY"), hashes);
		std::sort(hashes.begin(), hashes.end());
		hashes.erase(std::unique(hashes.begin(), hashes.end()), hashes.end());
		return hashes;
	}();
	return guest_hash != 0 && std::binary_search(list.begin(), list.end(), guest_hash);
}

void SetShaderFaultsForTest(uint32_t builds, uint32_t retry_ms) {
	auto&            s = S();
	std::scoped_lock lock(s.mutex);
	s.faults      = builds;
	s.retry_delay = std::chrono::milliseconds(retry_ms);
}

ShaderCounters GetShaderCounters() {
	auto&          s = S();
	ShaderCounters c;
	c.requested  = s.requested;
	c.ready      = s.ready;
	c.failed     = s.failed;
	c.disk_hits  = s.disk_hits;
	c.convert_ns = s.convert_ns;
	c.library_ns = s.library_ns;
	c.pending    = PendingOf(c.requested, c.ready, c.failed);
	return c;
}

} // namespace Libs::Graphics::Psm
