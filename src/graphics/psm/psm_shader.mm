#include "graphics/psm/psm_shader.h"

#import <Foundation/Foundation.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

// Switches (read once):
//   NPS5_PSM_SHADER_THREADS=<n>  compile threads (default 4)
//   NPS5_PSM_MATH=0|1|2          MTLMathMode safe / relaxed (default) / fast
//   NPS5_PSM_UNCHECKED=1         every module without bounds checks (ShaderFlagUnchecked)
//   NPS5_PSM_SHADER_OPT=<mask>   1 fast half exports, 2 near reads unchecked, 4 constant reads (default 7)
//   NPS5_PSM_MSL_DUMP=<dir>      writes <stage>_<key>.metal (local only)

namespace Libs::Graphics::Psm {

namespace {

struct Job {
	ShaderModule*         module = nullptr;
	std::vector<uint32_t> spirv;
	uint32_t              missing = 0;
};

struct State {
	id<MTLDevice>            device = nil;
	std::filesystem::path    cache;
	std::string              dump;
	int64_t                  math      = 1;
	bool                     unchecked = false;
	uint32_t                 opt       = 0; // ShaderFlags added to every module
	std::mutex               mutex;
	std::condition_variable  work, done;
	std::unordered_map<uint64_t, std::unique_ptr<ShaderModule>> modules;
	std::deque<std::shared_ptr<Job>>                            queue;
	std::vector<std::thread> threads;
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
	h ^= v + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
	h = (h ^ (h >> 30u)) * 0xbf58476d1ce4e5b9ull;
	h = (h ^ (h >> 27u)) * 0x94d049bb133111ebull;
	return h ^ (h >> 31u);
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
	return !msl.empty();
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

void Build(Job& job) {
	auto&      s = S();
	auto&      m = *job.module;
	@autoreleasepool {
		std::string msl, error;
		const auto  t0 = NowNs();
		if (LoadText(m, msl, m.refl)) {
			s.disk_hits++;
		} else {
			auto r = SpirvToMsl(job.spirv, m.stage, m.flags, job.missing);
			if (r.ok) {
				msl    = std::move(r.msl);
				m.refl = std::move(r.refl);
				SaveText(m, msl, m.refl);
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
			MTLCompileOptions* options = [MTLCompileOptions new];
			options.languageVersion    = MTLLanguageVersion3_2;
			options.mathMode           = static_cast<MTLMathMode>(s.math);
			options.preserveInvariance = YES;
			NSError*       ns_error    = nil;
			id<MTLLibrary> library     = nil;
			NSString*      source      = [[NSString alloc] initWithBytes:msl.data()
			                                            length:msl.size()
			                                          encoding:NSUTF8StringEncoding];
			library = [s.device newLibraryWithSource:source options:options error:&ns_error];
			if (library == nil) {
				error = std::string("msl: ") + (ns_error != nil ? ns_error.localizedDescription.UTF8String : "?");
			} else {
				m.library  = library;
				m.function = [library newFunctionWithName:@"main0"];
				if (m.function == nil) error = "no main0";
			}
			s.library_ns += NowNs() - t1;
		}
		if (!error.empty()) {
			m.error = error;
			std::fprintf(stderr, "[psm] shader %s failed: %.600s\n", KeyName(m).c_str(), error.c_str());
		}
		{
			std::scoped_lock lock(s.mutex);
			m.state.store(error.empty() ? ShaderState::Ready : ShaderState::Failed, std::memory_order_release);
		}
		(error.empty() ? s.ready : s.failed)++;
		s.done.notify_all();
	}
}

void Worker() {
	pthread_setname_np("psm-shader");
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, -4);
	auto& s = S();
	for (;;) {
		std::shared_ptr<Job> job;
		{
			std::unique_lock lock(s.mutex);
			s.work.wait(lock, [&] { return s.stop || !s.queue.empty(); });
			if (s.stop) return;
			job = std::move(s.queue.front());
			s.queue.pop_front();
		}
		Build(*job);
	}
}

} // namespace

void InitShaders(id<MTLDevice> device, const std::string& cache_dir) {
	auto&            s = S();
	std::scoped_lock lock(s.mutex);
	if (s.device != nil) return;
	s.device    = device;
	s.math      = std::clamp<int64_t>(Env("NPS5_PSM_MATH", 1), 0, 2);
	s.unchecked = Env("NPS5_PSM_UNCHECKED", 0) != 0;
	const auto opt = Env("NPS5_PSM_SHADER_OPT", 7);
	s.opt = ((opt & 1) != 0 ? ShaderFlagFastHalf : 0u) | ((opt & 2) != 0 ? ShaderFlagNearUnchecked : 0u) |
	        ((opt & 4) != 0 ? ShaderFlagConstantReads : 0u);
	if (const char* dump = std::getenv("NPS5_PSM_MSL_DUMP"); dump != nullptr && *dump != 0) s.dump = dump;
	std::error_code error;
	if (!s.dump.empty()) std::filesystem::create_directories(s.dump, error);
	if (!cache_dir.empty()) {
		s.cache = std::filesystem::path(cache_dir) / ("psm-msl-v" + std::to_string(SpirvConverterVersion));
		std::filesystem::create_directories(s.cache, error);
		if (error) s.cache.clear();
	}
	const auto threads = std::clamp<int64_t>(Env("NPS5_PSM_SHADER_THREADS", 4), 1, 16);
	device.shouldMaximizeConcurrentCompilation = YES;
	for (int64_t i = 0; i < threads; i++) s.threads.emplace_back(Worker);
}

void ShutdownShaders() {
	auto&                    s = S();
	std::vector<std::thread> threads;
	{
		std::scoped_lock lock(s.mutex);
		s.stop = true;
		threads.swap(s.threads);
	}
	s.work.notify_all();
	for (auto& t: threads) t.join();
}

ShaderModule* GetShaderModule(std::span<const uint32_t> spirv, ShaderType stage, uint64_t id, uint32_t flags,
                              bool wait, uint32_t missing_inputs) {
	auto& s = S();
	if (s.unchecked) flags |= ShaderFlagUnchecked;
	flags |= s.opt;
	uint64_t key = Mix(SpirvConverterVersion, id);
	key          = Mix(key, (uint64_t {flags} << 32u) | missing_inputs);
	key          = Mix(key, static_cast<uint64_t>(stage));

	ShaderModule*        module = nullptr;
	std::shared_ptr<Job> own;
	{
		std::unique_lock lock(s.mutex);
		auto&            entry = s.modules[key];
		if (entry == nullptr) {
			entry        = std::make_unique<ShaderModule>();
			entry->key   = key;
			entry->stage = stage;
			entry->flags = flags;
			s.requested++;
			auto job     = std::make_shared<Job>();
			job->module  = entry.get();
			job->missing = missing_inputs;
			job->spirv.assign(spirv.begin(), spirv.end());
			if (wait) own = std::move(job);
			else s.queue.push_back(std::move(job));
		} else if (wait && entry->state.load(std::memory_order_acquire) == ShaderState::Pending) {
			// Queued but not started: this thread builds it.
			for (auto it = s.queue.begin(); it != s.queue.end(); ++it) {
				if ((*it)->module == entry.get()) {
					own = std::move(*it);
					s.queue.erase(it);
					break;
				}
			}
		}
		module = entry.get();
	}
	if (own != nullptr) {
		Build(*own);
	} else if (!wait) {
		if (module->state.load(std::memory_order_relaxed) == ShaderState::Pending) s.work.notify_one();
	} else if (module->state.load(std::memory_order_acquire) == ShaderState::Pending) {
		std::unique_lock lock(s.mutex);
		s.done.wait(lock, [&] { return s.stop || module->state.load(std::memory_order_acquire) != ShaderState::Pending; });
	}
	return module;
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
	c.pending    = c.requested - c.ready - c.failed;
	return c;
}

} // namespace Libs::Graphics::Psm
