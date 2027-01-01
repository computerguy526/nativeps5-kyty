// psmetal: builds the known shaders, pipelines and kernels ahead of their use (psm_cache_prepare.h).

#include "graphics/psm/psm_cache_prepare.h"
#include "keel/stall.h"

#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_compile_gate.h"
#include "graphics/psm/psm_cache_state.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_jobs.h"
#include "graphics/psm/psm_memcap.h"
#include "hybrid/footprintGovernor.h"
#include "graphics/psm/psm_memgov.h"
#include "graphics/psm/psm_depth_export.h"
#include "graphics/psm/psm_pipeline.h"
#include "graphics/psm/psm_program.h"
#include "graphics/psm/psm_prepare_count.h"
#include "graphics/psm/psm_prepare_stage.h"
#include "graphics/psm/psm_prepare_tune.h"
#include "graphics/psm/psm_shader.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mach/mach.h>
#include <map>
#include <mutex>
#include <pthread.h>
#include <QuartzCore/QuartzCore.h>
#include <span>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::Psm::Cache {

namespace {

// The journal's records are built first and stay in memory; the game's first draw waits for those of
// the scene the game starts in. A list's come behind and leave memory again: only Metal's cache on disk and our
// store keep them, so that what the game does ask for of them takes milliseconds. The first draw waits for them
// too (or for those of the first scene, the others being built beside the game), until this Mac has built the whole
// list once (<title>.prepared says so).
enum class Hold : uint8_t { None, Scene, All };

struct State {
	std::mutex              mutex;
	std::condition_variable changed;
	std::thread             loader; // of the list
	KernelBuilder           kernel = nullptr, warm = nullptr;
	Records                 records; // the journal's; fixed while running
	ListInput               list;    // fixed once its items are queued
	ListInput               guest;   // the guest-code journal's programs (fixed while running; empty: none)
	bool                    guest_first = false; // translated again before the store is asked (a prepare run)
	std::atomic<size_t>     guest_built {0}, guest_missing {0}, guest_failed {0}; // shaders made from guest code; not in it; in it and not made
	std::atomic<uint64_t>   guest_ns {0};
	std::unordered_set<const ShaderModule*> kernels; // (mutex) the list's that are built
	std::atomic<bool>       stop {false}, running {false}, first {false}; // first: the journal's
	std::atomic<size_t>     total {0}, done {0}, built {0};
	std::atomic<size_t>     late {0}; // not built only because a shader they needed was not ready in time: <title>.prepared is not written
	std::atomic<uint64_t>   translate_ns {0}, kernel_ns {0}; // all threads: the list's programs (guest code -> SPIR-V), kernels made
	std::atomic<uint64_t>   timed_ns {0}; // the last "prepare time" line while the game waits
	std::atomic<uint32_t>   at_once {0};  // builds at once while the first draw waits (0: not boosted)
	std::atomic<uint32_t>   tune_start {0}, tune_remembered {0}, tune_final {0}; // the threads: first, learned before (0: none), where it ended
	std::atomic<bool>       tuning {false}; // the thread count is adapted (Tune)
	std::atomic<bool>       tune_capped {false}; // the memory controller held builds back meanwhile: what the tuner saw is not learned
	std::mutex              tune_mutex;
	std::unique_ptr<Prepare::PrepareTuner> tuner; // (tune_mutex)
	std::string             tune_key;
	std::filesystem::path   tune_file;
	uint64_t                base_convert = 0, base_library = 0, base_pipeline = 0; // (fixed while running) those counters at the start
	std::atomic<size_t>     left {0}, first_left {0}; // items, and one for who still adds some
	std::atomic<size_t>     first_total {0};
	std::atomic<bool>       counted {true}; // everything is queued (false while a list is being read)
	std::atomic<uint64_t>   gave_up_ms {0}; // the first draw went on before the prepare was done (CACurrentMediaTime ms); 0: no
	std::chrono::steady_clock::time_point begin;
	uint64_t                              begin_footprint = 0;
	Hold                    hold = Hold::None; // (fixed while running: these four)
	std::string             prepared;          // what <title>.prepared says once the list is built
	std::atomic<uint64_t>   said_ns {0};       // the last line of progress
	std::atomic<size_t>     kinds[3] {}, kinds_built[3] {}; // shaders, pipelines, kernels
	std::atomic<size_t>     kinds_done[3] {}, first_kinds[3] {}, first_done[3] {}; // (for the card's time left: built or not)
	std::map<std::string, std::vector<Jobs::Handle>> by_scene; // (mutex) the list's pipelines that wait, by scene
	std::string             followed;                          // (mutex) the scene FollowScene saw last
	Stage::Tracker          start_stage {"start"}, loader_stage {"loader"}; // where each thread of the prepare is (psm_prepare_stage.h)
	std::mutex              token_mutex;      // the list loader's token of the first draw's wait: token, adding, gave_up
	bool                    token = false, adding = false, gave_up = false;
	std::thread             watch;            // heartbeat lines + the token's give-up (joined by StopPrepare)
	std::atomic<bool>       watch_stop {false};
	std::mutex              watch_mutex;
	std::condition_variable watch_cv;
	PrepareCount::Tally     tally; // what was not built, and what is in the total twice (psm_prepare_count.h)
};

State& S() {
	static auto* state = new State; // never destroyed: the threads may outlive main()
	return *state;
}

// The totals with each item once: one of the journal's that failed and that the list has too counts as the list's.
size_t Total() {
	const auto total = S().total.load();
	return total - std::min(total, S().tally.Twice());
}
size_t FirstTotal() {
	const auto total = S().first_total.load();
	return total - std::min(total, S().tally.TwiceFirst());
}

int64_t Env(const char* name, int64_t fallback) {
	const char* v = std::getenv(name);
	return v != nullptr && *v != 0 ? std::strtoll(v, nullptr, 0) : fallback;
}

// A run that builds everything and ends (the launcher's word, as for the Vulkan renderer).
bool PrepareRun() {
	static const bool on = Env("KYTY_PIPELINE_LIST_PREPARE", 0) != 0;
	return on;
}

Hold HoldWord() {
	const char* v = std::getenv("NPS5_PSM_PREPARE_HOLD");
	if (PrepareRun() || v == nullptr) {
		return Hold::All;
	}
	return std::strcmp(v, "scene") == 0 ? Hold::Scene : std::strcmp(v, "none") == 0 || std::strcmp(v, "0") == 0 ? Hold::None : Hold::All;
}

// What an item that is being built cannot be built for.
thread_local std::string t_why;
thread_local bool        t_not_needed = false; // ... and nothing asks for it
thread_local bool        t_late       = false; // ... only because a shader it needs was not ready in time (it may be next time)

// How long an item waits for a shader that another thread builds (NPS5_PSM_PREPARE_SHADER_WAIT_MS, default 30 s).
std::chrono::milliseconds ShaderWait() {
	static const auto ms = std::chrono::milliseconds(std::max<int64_t>(0, Env("NPS5_PSM_PREPARE_SHADER_WAIT_MS", 30000)));
	return ms;
}

const char* StageText(uint32_t stage) {
	switch (static_cast<ShaderType>(stage)) {
		case ShaderType::Vertex: return "vs";
		case ShaderType::Pixel: return "ps";
		case ShaderType::Compute: return "cs";
		case ShaderType::Mesh: return "ms";
		default: return "stage";
	}
}

void Refuse(const ShaderRecord& record, const std::string& why) {
	char name[40];
	std::snprintf(name, sizeof(name), "%s %016llx: ", StageText(record.stage), static_cast<unsigned long long>(record.program));
	t_why        = name + why;
	t_not_needed = why == NotNeeded;
	t_late       = false;
}

// From the guest-code journal: the guest program translated again with this process's words. Null: it is not in it, or it
// cannot be translated now.
ShaderModule* FromGuest(const ShaderRecord& record, bool keep) {
	auto& s = S();
	if (!s.guest.program) {
		return nullptr;
	}
	const auto begin   = std::chrono::steady_clock::now();
	const auto program = s.guest.program(record);
	ShaderModule* module = nullptr;
	if (program.has_value()) {
		auto own  = record;
		own.guest = program->guest_key;
		own.variant |= program->variant;
		module    = PrepareShaderModule(own, program->spirv, program->id, keep);
	}
	const auto ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin).count());
	s.guest_ns.fetch_add(ns);
	s.translate_ns.fetch_add(ns);
	(program.has_value() ? (module != nullptr ? s.guest_built : s.guest_failed) : s.guest_missing).fetch_add(1);
	return module;
}

// Built, or null (no result in the store for it, denied, or it failed).
ShaderModule* Shader(const ShaderRecord& record, bool listed) {
	ShaderModule* module = S().guest_first ? FromGuest(record, !listed) : nullptr;
	if (module == nullptr) {
		module = PrepareShaderModule(record, {}, 0, !listed);
	}
	if (module == nullptr && listed && S().list.program) {
		const auto begin   = std::chrono::steady_clock::now();
		const auto program = S().list.program(record);
		S().translate_ns.fetch_add(static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin).count()));
		if (program.has_value()) {
			auto own  = record;
			own.guest = program->guest_key;
			own.variant |= program->variant;
			module    = PrepareShaderModule(own, program->spirv, program->id, false);
		}
	}
	if (module == nullptr && !S().guest_first) {
		module = FromGuest(record, !listed);
	}
	const auto since = std::chrono::steady_clock::now();
	while (module != nullptr && module->state.load(std::memory_order_acquire) == ShaderState::Pending) {
		if (HelpShaderModule(module)) { // the game asked for it, and nobody had started
			continue;
		}
		if (std::chrono::steady_clock::now() - since > ShaderWait() || S().stop.load(std::memory_order_relaxed)) {
			Refuse(record, "not built in time");
			t_late = !S().stop.load(std::memory_order_relaxed);
			return nullptr;
		}
		usleep(100);
	}
	if (module == nullptr) {
		Refuse(record, ShaderDenied(record.program) ? "on the deny list" : listed && S().list.why ? S().list.why(record)
		                       : S().guest.why ? "no stored text, and " + S().guest.why(record) : "no stored text");
		return nullptr;
	}
	if (module->state.load(std::memory_order_acquire) != ShaderState::Ready) {
		Refuse(record, module->error);
		return nullptr;
	}
	return module;
}

const ShaderRecord* ShaderOf(const Records& known, uint64_t key) {
	const auto it = known.shader_index.find(key);
	return it != known.shader_index.end() ? &known.shaders[it->second] : nullptr;
}

bool EachNotBuilt();

bool BuildItem(const Records& known, const Records::Item& item, bool listed) {
	if (!item.pipeline) {
		const auto& record = known.shaders[item.index];
		auto*       module = Shader(record, listed);
		if (module == nullptr) {
			return false;
		}
		const auto kernel = listed ? S().warm : S().kernel;
		if (record.stage == static_cast<uint32_t>(ShaderType::Compute) && kernel != nullptr) {
			if (listed) { // (several of a list's records can be one kernel here; the first one's thread has it)
				std::scoped_lock lock(S().mutex);
				if (!S().kernels.insert(module).second) {
					return true;
				}
			}
			const auto begin = std::chrono::steady_clock::now();
			const bool built = kernel(*module);
			S().kernel_ns.fetch_add(static_cast<uint64_t>(
			    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin).count()));
			if (listed) {
				(void)ParkShaderModules(module); // nothing else uses it
			}
			if (!built) {
				Refuse(record, "no pipeline from it");
			}
			return built;
		}
		return true;
	}
	const auto& record   = known.pipelines[item.index];
	const auto* vertex   = ShaderOf(known, record.vertex);
	const auto* fragment = record.fragment != 0 ? ShaderOf(known, record.fragment) : nullptr;
	PipelineKey key {};
	if (vertex == nullptr || (record.fragment != 0 && fragment == nullptr) || !DecodeState(record.state, key)) {
		t_why = "pipeline: an unknown stage or state";
		return false;
	}
	const auto* vertex_module   = Shader(*vertex, listed);
	if (vertex_module == nullptr) { // (not the pixel stage now: its Refuse would forget that this one was only late)
		t_why = "pipeline of " + t_why;
		return false;
	}
	const auto* fragment_module = fragment != nullptr ? Shader(*fragment, listed) : nullptr;
	if (vertex_module == nullptr || (fragment != nullptr && fragment_module == nullptr)) {
		t_why = "pipeline of " + t_why;
		return false;
	}
	if (fragment_module != nullptr && fragment->missing == 0) {
		// A list does not say which pixel inputs the vertex stage leaves out (as psm_draw asks).
		if (const auto missing = fragment_module->refl.input_locations & ~vertex_module->refl.output_locations; missing != 0) {
			auto variant    = *fragment;
			variant.missing = missing;
			fragment_module = Shader(variant, listed);
			if (fragment_module == nullptr) {
				return false;
			}
		}
	}
	// As psm_draw: a pixel program that exports depth, in a pass without a depth target (NPS5_PSM_DROP_DEPTH_EXPORT=1), is built as
	// its NoDepthExport variant. A journal record from before the variant was a record of its own names the plain program, which
	// Metal refuses ("depthAttachmentPixelFormat is not valid and shader writes to depth").
	if (EachNotBuilt() && fragment_module != nullptr && !DepthExport::KeyHasDepth(key.depth_format)) {
		std::fprintf(stderr, "[psm] cache: depth-less pipeline ps %016llx writes_depth=%d word=%d\n", static_cast<unsigned long long>(fragment->program),
		             fragment_module->refl.writes_depth ? 1 : 0, DepthExport::ParseOn(std::getenv("NPS5_PSM_DROP_DEPTH_EXPORT")) ? 1 : 0);
	}
	if (fragment_module != nullptr &&
	    DepthExport::Drop(DepthExport::ParseOn(std::getenv("NPS5_PSM_DROP_DEPTH_EXPORT")), fragment_module->refl.writes_depth,
	                      DepthExport::KeyHasDepth(key.depth_format))) {
		auto variant = *fragment;
		variant.variant |= Cache::VariantNoDepthExport;
		if (variant.missing == 0) {
			variant.missing = fragment_module->refl.input_locations & ~vertex_module->refl.output_locations;
		}
		if (const auto* dropped = Shader(variant, listed); dropped != nullptr) {
			fragment_module = dropped;
		} else if (EachNotBuilt()) {
			std::fprintf(stderr, "[psm] cache: no depth-export variant of ps %016llx: %s\n", static_cast<unsigned long long>(fragment->program),
			             t_why.c_str());
		}
	}
	key.vertex_key   = vertex_module->key;
	key.fragment_key = fragment_module != nullptr ? fragment_module->key : 0;
	if (listed && key.mesh == 0) { // as psm_draw makes a key: what this vertex stage reads
		SettleVertexInput(key, vertex_module->refl.attributes);
	}
	if (const char* problem = KeyProblem(key); problem != nullptr) { // (Metal ends the process at some of these)
		t_why = std::string("pipeline: ") + problem;
		return false;
	}
	const bool built = PreparePipeline(key, vertex_module, fragment_module, !listed);
	if (!built) {
		char name[64];
		std::snprintf(name, sizeof(name), "pipeline vs %016llx ps %016llx: ", static_cast<unsigned long long>(vertex->program),
		              static_cast<unsigned long long>(fragment != nullptr ? fragment->program : 0));
		t_why = std::string(name) + "refused by Metal";
	}
	return built;
}

// A line for each item that cannot be built (NPS5_PSM_PREPARE_LOG=1); otherwise one at the end, a count per reason (SayNotBuilt).
bool EachNotBuilt() {
	static const bool each = Env("NPS5_PSM_PREPARE_LOG", 0) != 0;
	return each;
}

void NoteNotBuilt(bool listed) {
	if (EachNotBuilt()) {
		std::fprintf(stderr, "[psm] cache: not built (%s): %s\n", listed ? "list" : "journal", t_why.c_str());
	}
}

void SayNotBuilt() {
	if (const auto said = S().tally.Summary(); !said.empty()) {
		std::fprintf(stderr, "[psm] cache: %s%s\n", said.c_str(), EachNotBuilt() ? "" : " (NPS5_PSM_PREPARE_LOG=1: a line each)");
	}
}

// --- builds and the memory limit (psm_memcap.h) ------------------------------------------------------------------------
// The self guard's thread calls Listen with each sample; the pool reads the level.
std::atomic<uint32_t> g_mem_steps {0}, g_mem_lowest {0};

MemCap::Controller& MemController() {
	static auto* controller = new MemCap::Controller(MemCap::FromEnv()); // (the guard's thread only, after Install)
	return *controller;
}

void ListenFootprint(uint64_t counted_mib, uint64_t limit_mib) {
	auto&      c   = MemController();
	const auto was = c.Current();
	const auto now = static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
	if (!c.Step(counted_mib, limit_mib, now)) {
		return;
	}
	Jobs::ThePool().SetMemLevel(c.Current());
	g_mem_steps.store(c.Steps(), std::memory_order_relaxed);
	g_mem_lowest.store(static_cast<uint32_t>(c.Lowest()), std::memory_order_relaxed);
	char line[320];
	(void)MemCap::FormatStep(line, sizeof(line), was, c, counted_mib, limit_mib, Jobs::ThePool().FullCount());
	std::fprintf(stderr, "%s\n", line);
}

void InstallBuildMemCap() {
	static std::atomic<bool> done {false};
	if (done.exchange(true)) {
		return;
	}
	const auto& config = MemController().GetConfig();
	if (!config.enabled) {
		std::fprintf(stderr, "[psm] builds: memory-aware build count off (NPS5_PSM_BUILD_MEMCAP=0)\n");
		return;
	}
	Hybrid::g_footprint_listener.store(&ListenFootprint, std::memory_order_release);
	std::fprintf(stderr,
	             "[psm] builds: fewer at once near the memory limit: half below %llu MiB of headroom, one below %llu, background paused "
	             "below %llu (back up after +%llu MiB for %llu ms; NPS5_PSM_BUILD_MEMCAP=0 off)\n",
	             static_cast<unsigned long long>(config.half_mib), static_cast<unsigned long long>(config.one_mib),
	             static_cast<unsigned long long>(config.pause_mib), static_cast<unsigned long long>(config.rise_mib),
	             static_cast<unsigned long long>(config.rise_ms));
}

// The process's memory footprint (what the memory guard counts).
uint64_t Footprint() {
	task_vm_info_data_t    info {};
	mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
	return task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS
	           ? info.phys_footprint
	           : 0;
}

uint64_t ElapsedNs() {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - S().begin).count());
}

uint64_t ElapsedMs() {
	return ElapsedNs() / 1000000ull;
}

// Where a thread of the prepare is: "[psm] cache: <who> stage <x> done in N ms" when the one before ended (a stall names its stage).
void EnterStage(Stage::Tracker& who, const char* name) {
	if (const auto line = who.Enter(name, ElapsedMs()); !line.empty()) {
		std::fprintf(stderr, "[psm] cache: %s\n", line.c_str());
	}
}
void LeaveStage(Stage::Tracker& who) {
	if (const auto line = who.Leave(ElapsedMs()); !line.empty()) {
		std::fprintf(stderr, "[psm] cache: %s\n", line.c_str());
	}
}

void Note(bool running) {
	auto& s = S();
	NotePrepare(s.built.load(), Total(), ElapsedNs(), running);
}

// Where the time went, added up over all threads (seconds), and how many builds ran at once: a slow prepare says which step is slow.
// (The shader and pipeline counters are the process's: what they had at the start is taken off. Builds the game asks for meanwhile
// are in them too.)
void SayTimes() {
	auto&      s        = S();
	const auto shaders  = GetShaderCounters();
	const auto pipes    = GetPipelineCounters();
	const auto since    = [](uint64_t now, uint64_t base) { return now - std::min(now, base); };
	std::fprintf(stderr, "%s\n",
	             FormatPrepareTimes({s.at_once.load(), Jobs::ThePool().Threads(), ElapsedNs(), s.translate_ns.load(),
	                                 since(shaders.convert_ns, s.base_convert), since(shaders.library_ns, s.base_library),
	                                 since(pipes.compile_ns, s.base_pipeline), s.kernel_ns.load(), s.tune_start.load(), s.tune_remembered.load(), s.tune_final.load()})
	                 .c_str());
}

void PrintDone(const char* what, size_t built, size_t total) {
	auto&      s = S();
	const auto c = GetPipelineCounters();
	char       archive[64] = "";
	if (c.archive_open || c.archive_hits != 0) { // (NPS5_PSM_ARCHIVE; otherwise Metal's own cache serves the known ones)
		std::snprintf(archive, sizeof(archive), ", %llu pipelines from the archive", static_cast<unsigned long long>(c.archive_hits));
	}
	std::fprintf(stderr, "[psm] cache: prepared %zu of %zu %s in %.2f s%s; process memory %+lld MB meanwhile\n", built, total, what,
	             static_cast<double>(ElapsedNs()) / 1e9, archive,
	             (static_cast<long long>(Footprint()) - static_cast<long long>(s.begin_footprint)) / 1048576);
	SayTimes();
	if (const auto steps = g_mem_steps.load(std::memory_order_relaxed); steps != 0) {
		std::fprintf(stderr, "[psm] cache: builds held back near the memory limit meanwhile: %u steps, tightest %s, now %s\n", steps,
		             MemCap::Name(static_cast<MemCap::Level>(g_mem_lowest.load(std::memory_order_relaxed))),
		             MemCap::Name(Jobs::ThePool().MemLevel()));
	}
}

// The first draws of later sessions need not wait for this list.
void NoteListPrepared() {
	auto& s = S();
	if (const auto late = s.late.load(); late != 0 && !s.stop.load() && !s.prepared.empty()) {
		// (A slow or busy Mac: what was not ready in time is no failure of the list's. Marked as built, it would be built while
		// the game runs at every later start, and the first draw would not wait for it.)
		static std::atomic<bool> said {false};
		if (!said.exchange(true)) {
			std::fprintf(stderr, "[psm] cache: %zu of the list's items were not built in time: the list is not marked as built\n", late);
		}
		return;
	}
	if (!s.stop.load() && !s.prepared.empty()) {
		// The second line: what the store had then (IsPrepared: a store that lost files since is built again).
		std::ofstream(TitleFile(".prepared"), std::ios::trunc) << s.prepared << '\n' << FormatStoreCounts(GetStore().Count()) << '\n';
	}
}

// One less to wait for of what the first draw needs.
void SaveTuning();

void FirstLess() {
	auto& s = S();
	if (s.first_left.fetch_sub(1) != 1) {
		return;
	}
	if (s.hold != Hold::None) {
		PrintDone("of what the first draw waits for", s.built.load(), FirstTotal());
	}
	if (s.hold == Hold::All) {
		NoteListPrepared(); // (what it does not wait for now it does not wait for later either)
	}
	if (!PrepareRun()) {
		SaveTuning();
		Jobs::ThePool().Boost(0);
	}
	{
		std::scoped_lock lock(s.mutex);
		s.first.store(false);
		Note(s.left.load() > 1);
	}
	s.changed.notify_all();
}

// The list loader gives its token of the first draw's wait back (once: whoever comes first, the loader or the watch).
bool ReleaseLoaderToken(bool gave_up) {
	auto& s = S();
	{
		std::scoped_lock lock(s.token_mutex);
		if (!s.token || (gave_up && s.adding)) {
			return false;
		}
		s.token   = false;
		s.adding  = false;
		s.gave_up = s.gave_up || gave_up;
	}
	FirstLess();
	return true;
}

// While the game waits: a line every 5 s, and for a prepare run the launcher's (common/kytyEvents.h).
void Say() {
	auto&      s    = S();
	const auto now  = ElapsedNs();
	auto       last = s.said_ns.load();
	if (now - last < (PrepareRun() ? 1000000000ull : 5000000000ull) || !s.said_ns.compare_exchange_strong(last, now)) {
		return;
	}
	if (PrepareRun()) {
		const auto kind = [&](size_t k) { // (each item once)
			const auto n = s.kinds[k].load();
			return n - std::min(n, s.tally.Twice(static_cast<PrepareCount::Kind>(k)));
		};
		std::printf("KYTY_EVENT: prepare-progress frame=0 t=%.1f phase=pipelines shaders=%zu/%zu pipelines=%zu/%zu compute=%zu/%zu\n",
		            static_cast<double>(now) / 1e9, s.kinds_built[0].load(), kind(0), s.kinds_built[1].load(), kind(1),
		            s.kinds_built[2].load(), kind(2));
		std::fflush(stdout);
	} else if (s.hold != Hold::None && s.first.load()) {
		const auto total = FirstTotal();
		std::fprintf(stderr, "[psm] cache: preparing: %zu of %zu before the game's first draw\n", total - std::min(total, s.first_left.load()), total);
		if (auto timed = s.timed_ns.load(); now - timed >= 30000000000ull && s.timed_ns.compare_exchange_strong(timed, now)) {
			SayTimes(); // (every 30 s)
		}
	}
}

// The prepare run's end.
[[noreturn]] void EndPrepareRun() {
	auto& s = S();
	std::printf("KYTY_EVENT: prepare-done frame=0 t=%.1f seconds=%.0f shaders=%zu pipelines=%zu known=0 compute=%zu\n",
	            static_cast<double>(ElapsedNs()) / 1e9, static_cast<double>(ElapsedNs()) / 1e9, s.kinds_built[0].load(), s.kinds_built[1].load(),
	            s.kinds_built[2].load());
	std::fflush(stdout);
	Close();
	// _exit skips every destructor: the program cache's last save is made here (a prepare run's programs.bin
	// is what the next start loads; the saver thread alone left it out or half-written).
	FlushProgramCache();
	_exit(0);
}

// The disk that keeps a prepare for the next start: ours and Metal's.
void SayDisk() {
	@autoreleasepool {
		char user[1024] = {};
		(void)confstr(_CS_DARWIN_USER_CACHE_DIR, user, sizeof(user));
		NSString*  bundle = NSBundle.mainBundle.bundleIdentifier;
		const auto metal  = MetalCacheFolder(user, bundle != nil ? bundle.UTF8String : "");
		const auto ours   = TitleFile("").parent_path();
		std::fprintf(stderr, "[psm] cache: on disk for the next start: ours %llu MB, Metal's %s %llu MB\n",
		             static_cast<unsigned long long>(FolderBytes(ours) >> 20u), metal.empty() ? "(no bundle id)" : metal.c_str(),
		             static_cast<unsigned long long>(FolderBytes(metal) >> 20u));
	}
}

// The prepare's thread count (psm_prepare_tune.h): where it starts, from what this Mac learned; NPS5_PSM_PREPARE_THREADS fixes it.
void StartTuning() {
	auto&      s     = S();
	const auto cores = Jobs::ActiveCores();
	const auto metal = static_cast<uint32_t>(Device().maximumConcurrentCompilationTaskCount);
	uint32_t   start = Prepare::StartThreads(cores, metal), remembered = 0;
	s.tuning         = false;
	if (const auto word = Prepare::ThreadsWord(std::getenv("NPS5_PSM_PREPARE_THREADS"))) {
		start = *word;
	} else {
		const auto hi = std::max(cores, 2u);
		char       model[64] = {};
		size_t     size      = sizeof(model) - 1;
		(void)sysctlbyname("hw.model", model, &size, nullptr, 0);
		char   os[32] = {};
		size = sizeof(os) - 1;
		(void)sysctlbyname("kern.osrelease", os, &size, nullptr, 0);
		s.tune_key  = Prepare::MachineKey(model, cores, metal, std::atoi(os));
		const auto dir = TitleFile("").parent_path();
		s.tune_file = dir.empty() ? std::filesystem::path() : dir / "psm.prepare_threads";
		if (!s.tune_file.empty()) {
			if (const auto learned = Prepare::LoadLearned(s.tune_file, s.tune_key)) {
				remembered = *learned;
				start      = std::clamp(*learned, 2u, hi);
			}
		}
		std::scoped_lock lock(s.tune_mutex);
		s.tuner  = std::make_unique<Prepare::PrepareTuner>(start, 2u, hi);
		s.tuning = true;
	}
	s.at_once = start;
	s.tune_start = start;
	s.tune_remembered = remembered;
	s.tune_final = start;
	std::fprintf(stderr, "[psm] cache: prepare with %u threads (%u cores active; Metal compiles %u at once; learned before: %u; %s)\n", start,
	             cores, metal, remembered, s.tuning.load() ? "adapting" : "fixed");
	Jobs::ThePool().Boost(start);
}

// After each item: the count follows the items finished per second (one thread at a time).
void Tune() {
	auto& s = S();
	if (!s.tuning.load(std::memory_order_relaxed)) {
		return;
	}
	if (Jobs::ThePool().MemLevel() != MemCap::Level::Full) { // (fewer builds for memory: the rate says nothing about threads)
		s.tune_capped.store(true, std::memory_order_relaxed);
		return;
	}
	std::unique_lock lock(s.tune_mutex, std::try_to_lock);
	if (!lock.owns_lock() || !s.tuning.load() || s.tuner == nullptr) {
		return;
	}
	const auto now = static_cast<double>(ElapsedNs()) / 1e9;
	const auto n   = s.tuner->Feed(s.done.load(), now);
	s.tune_final   = s.tuner->Best();
	if (n != s.at_once.load()) {
		s.at_once = n;
		Jobs::ThePool().Boost(n);
	}
}

// The end of a prepare that adapted: what it settled on is where the next one starts.
void SaveTuning() {
	auto&            s = S();
	std::scoped_lock lock(s.tune_mutex);
	if (!s.tuning.exchange(false) || s.tuner == nullptr) {
		return;
	}
	s.tune_final = s.tuner->Best();
	if (s.tuner->Windows() >= 6 && !s.tune_file.empty() && !s.tune_capped.load()) {
		Prepare::SaveLearned(s.tune_file, s.tune_key, s.tune_final.load());
	}
}

// The end of a prepare that had guest code: what it made from it, and what it could not.
void SayGuest() {
	auto& s = S();
	if (const auto off = GetOfflineMetalCounters(); PrepareRun() || off.built + off.failed != 0) { // (a prepare run: 0 and 0 says it was not reached)
		std::fprintf(stderr, "[psm] cache: Metal libraries by the command line tools (NPS5_PSM_OFFLINE_METAL): built offline %llu, fell back to the runtime compile %llu, %.1f s added up\n",
		             static_cast<unsigned long long>(off.built), static_cast<unsigned long long>(off.failed), static_cast<double>(off.ns) / 1e9);
	}
	CompileGate::Report(TheCompileGate()); // NPS5_PSM_COMPILE_GATE (nothing when off)
	if (!s.guest.program) {
		return;
	}
	const auto total = Total(), built = s.built.load();
	std::fprintf(stderr,
	             "[psm] cache: guest code: %zu shaders translated again from it (%.1f s added up), %zu not in it, %zu it could not make; prepare: %zu of %zu built, %zu not built, %.1f s\n",
	             s.guest_built.load(), static_cast<double>(s.guest_ns.load()) / 1e9, s.guest_missing.load(), s.guest_failed.load(), built, total,
	             total - std::min(total, built), static_cast<double>(ElapsedNs()) / 1e9);
}

// One less of all. The last: what only the preparing needed leaves memory.
void Less() {
	auto& s = S();
	if (s.left.fetch_sub(1) != 1) {
		return;
	}
	Note(false);
	if (s.list.program) {
		s.list.program = {}; // the list's shader code
		(void)ParkShaderModules();
	}
	SayGuest();
	if (s.guest.program) {
		s.guest = {}; // the guest programs leave memory (the file stays)
		s.guest_first = false;
		(void)ParkShaderModules();
	}
	SavePipelines();
	ReleasePipelineArchive();
	SaveTuning();
	SayNotBuilt();
	if (const auto total = Total(); total != 0) {
		PrintDone("known shaders and pipelines", s.built.load(), total);
		SayDisk();
	}
	(void)MemGov::Relieve("after preparing"); // NPS5_PSM_RELIEF
	NoteListPrepared();
	if (PrepareRun()) {
		EndPrepareRun();
	}
	{
		std::scoped_lock lock(s.mutex);
		s.running.store(false);
	}
	s.changed.notify_all();
}

// The journal's: the first draw waits for it | its others. A list's, likewise.
enum class Tier : uint8_t { First, Rest, ListFirst, Listed };

size_t KindOf(const Records& known, const Records::Item& item) {
	return item.pipeline ? 1 : known.shaders[item.index].stage == static_cast<uint32_t>(ShaderType::Compute) ? 2 : 0;
}

void Run(const Records& known, const Records::Item& item, Tier tier) {
	auto&      s      = S();
	const bool listed = tier == Tier::Listed || tier == Tier::ListFirst;
	if (!s.stop.load(std::memory_order_relaxed)) {
		@autoreleasepool {
			t_why.clear();
			t_not_needed = false;
			t_late       = false;
			if (BuildItem(known, item, listed) || t_not_needed) {
				s.built.fetch_add(1);
				s.kinds_built[KindOf(known, item)].fetch_add(1);
			} else if (!s.stop.load(std::memory_order_relaxed)) {
				if (t_late) {
					s.late.fetch_add(1);
				}
				s.tally.Failed(listed, static_cast<PrepareCount::Kind>(KindOf(known, item)), PrepareCount::KeyOf(known, item),
				               tier == Tier::First || tier == Tier::ListFirst, t_why);
				NoteNotBuilt(listed);
			}
		}
	}
	s.done.fetch_add(1);
	s.kinds_done[KindOf(known, item)].fetch_add(1);
	Tune();
	if (tier == Tier::First || tier == Tier::ListFirst) {
		s.first_done[KindOf(known, item)].fetch_add(1);
	}
	Note(true);
	Say();
	if (tier == Tier::First || tier == Tier::ListFirst) {
		FirstLess();
	}
	Less();
}

void Add(const Records& known, std::span<const Records::Item> all_items, Tier tier) {
	auto& s = S();
	// NPS5_PSM_PREPARE_SLICE=i/N (psm_prepare_tune.h): this process builds every N-th item of the list only (a prepare run).
	static const auto slice = PrepareRun() ? Prepare::SliceWord(std::getenv("NPS5_PSM_PREPARE_SLICE")) : Prepare::Slice {};
	static std::atomic<uint64_t> slice_seen {0};
	std::vector<Records::Item>   sliced;
	std::span<const Records::Item> items = all_items;
	if (slice.Active()) {
		for (const auto& item: all_items) {
			if (slice.Mine(slice_seen.fetch_add(1))) {
				sliced.push_back(item);
			}
		}
		items = sliced; // (the jobs copy their item; the vector may end here)
		std::fprintf(stderr, "[psm] cache: slice %u/%u: %zu of %zu items\n", slice.index, slice.count, sliced.size(), all_items.size());
	}
	s.total.fetch_add(items.size());
	s.left.fetch_add(items.size());
	if (tier == Tier::First || tier == Tier::ListFirst) {
		s.first_total.fetch_add(items.size());
		s.first_left.fetch_add(items.size());
	}
	for (const auto& item: items) {
		s.kinds[KindOf(known, item)].fetch_add(1);
		if (tier == Tier::First || tier == Tier::ListFirst) {
			s.first_kinds[KindOf(known, item)].fetch_add(1);
		}
		// (what the first draw waits for is never held at 0 by the memory levels, psm_jobs.h)
		auto job = Jobs::ThePool().Submit(tier == Tier::Listed ? Jobs::Need::Later : Jobs::Need::Ahead,
		                                  [&known, item, tier] { Run(known, item, tier); }, tier == Tier::First || tier == Tier::ListFirst);
		if (tier != Tier::Listed || !item.pipeline) {
			continue;
		}
		if (const auto usage = known.usage.find(known.pipelines[item.index].Key()); usage != known.usage.end()) {
			std::scoped_lock lock(s.mutex);
			for (const auto& scene: usage->second.levels) {
				s.by_scene[scene].push_back(job);
			}
		}
	}
}

// An item of the list that draws do without until it is built.
bool IsSpare(const Records::Item& item) {
	const auto& list = S().list;
	return list.spare.contains(item.pipeline ? list.records.pipelines[item.index].fragment : list.records.shaders[item.index].Key());
}

// Those of the list's items that the first draw waits for come first; where the others begin.
std::vector<Records::Item>::iterator Waited(std::vector<Records::Item>& items, Hold hold) {
	const auto& list  = S().list.records;
	const auto  named = [&](const PipelineRecord& p) {
		const auto it = list.usage.find(p.Key());
		return it != list.usage.end() && !it->second.levels.empty();
	};
	if (hold == Hold::None) {
		return items.begin();
	}
	const auto end = PrepareRun() || S().list.spare.empty()
	                     ? items.end()
	                     : std::ranges::stable_partition(items, [](const Records::Item& item) { return !IsSpare(item); }).begin();
	if (hold == Hold::All || std::ranges::none_of(list.pipelines, named)) {
		return end;
	}
	std::vector<std::string> scenes;
	const char*              word = std::getenv("NPS5_PSM_PREPARE_SCENES");
	for (std::string rest = word != nullptr ? word : ""; !rest.empty();) {
		const auto comma = rest.find(',');
		scenes.push_back(rest.substr(0, comma));
		rest = comma != std::string::npos ? rest.substr(comma + 1) : "";
	}
	if (auto scene = CurrentScene(); !scene.empty()) {
		scenes.push_back(std::move(scene));
	}
	const auto here = [&](const PipelineRecord& p) {
		const auto it = list.usage.find(p.Key());
		return it == list.usage.end() || it->second.levels.empty() ||
		       std::ranges::any_of(it->second.levels, [&](const auto& level) { return std::ranges::find(scenes, level) != scenes.end(); });
	};
	if (std::ranges::none_of(list.pipelines, [&](const auto& p) { return named(p) && here(p); })) {
		scenes.push_back(FirstScene(list)); // (the one it starts in is none of the list's)
	}
	std::unordered_set<uint64_t> shaders; // of those pipelines
	for (const auto& p: list.pipelines) {
		if (here(p)) {
			shaders.insert({p.vertex, p.fragment});
		}
	}
	return std::ranges::stable_partition(items.begin(), end, [&](const Records::Item& item) {
		       if (item.pipeline) {
			       return here(list.pipelines[item.index]);
		       }
		       const auto& shader = list.shaders[item.index]; // (where a kernel runs is not known)
		       return shader.stage == static_cast<uint32_t>(ShaderType::Compute) || shaders.contains(shader.Key());
	       }).begin();
}

// What a list that is all built was built from: its entries as they are asked for here, the converter,
// and the system whose cache has the results.
std::string PreparedText(const Records& list) {
	uint64_t h = ShaderTextAbi();
	for (const auto& item: list.order) {
		if (IsSpare(item)) {
			continue;
		}
		h = (h ^ (item.pipeline ? list.pipelines[item.index].Key() : list.shaders[item.index].Key())) * 0x9e3779b97f4a7c15ull;
		h ^= h >> 29u;
	}
	char text[160];
	std::snprintf(text, sizeof(text), "list %016llx os %s device %s", static_cast<unsigned long long>(h),
	              NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String, Device().name.UTF8String);
	return text;
}

bool IsPrepared(const std::string& text) {
	std::ifstream in(TitleFile(".prepared"));
	std::string   line, counts;
	if (!std::getline(in, line) || line != text) {
		return false;
	}
	// A store pruned or deleted after the list was built (NPS5_PSM_PREPARED_STORE_CHECK=0: not looked at): built again, before
	// the first draw, instead of while the game runs.
	std::string why;
	if (std::getline(in, counts) && Env("NPS5_PSM_PREPARED_STORE_CHECK", 1) != 0 && StoreShrank(counts, GetStore().Count(), &why)) {
		std::fprintf(stderr, "[psm] cache: the list was built on this Mac, but %s (pruned or deleted?): it is built again before the first draw\n",
		             why.c_str());
		return false;
	}
	return true;
}

// The list's items that the journal's did not build, kernels first: a dispatch waits for its kernel,
// a draw can be left out of a frame.
std::vector<Records::Item> ListItems() {
	auto&      s     = S();
	const auto mine  = [&](const ShaderRecord& record) { // built from the store's text
		return s.records.shader_index.contains(record.Key()) && StoredTextBytes(record) != 0;
	};
	const auto& list  = s.list.records;
	auto        items = PrepareOrder(list, StoredTextBytes);
	std::erase_if(items, [&](const Records::Item& item) {
		if (!item.pipeline) {
			return mine(list.shaders[item.index]);
		}
		const auto& p = list.pipelines[item.index];
		const auto  text = [&](uint64_t key) {
			const auto* record = ShaderOf(s.records, key);
			return key == 0 || (record != nullptr && StoredTextBytes(*record) != 0);
		};
		return s.records.pipeline_index.contains(p.Key()) && text(p.vertex) && text(p.fragment);
	});
	std::ranges::stable_partition(items, [&](const Records::Item& item) {
		return !item.pipeline && list.shaders[item.index].stage == static_cast<uint32_t>(ShaderType::Compute);
	});
	return items;
}

// Any number that changes when the prepare makes progress of any kind (psm_prepare_stage.h LoaderWatch).
uint64_t ProgressSignature() {
	auto&      s = S();
	const auto c = Jobs::ThePool().GetCounts();
	return s.translate_ns.load() + s.kernel_ns.load() + s.built.load() * 7919u + s.done.load() * 104729u + s.total.load() * 31u +
	       c.running * 1000003u + c.done * 15485863u + GetShaderCounters().convert_ns + GetShaderCounters().library_ns +
	       GetPipelineCounters().compile_ns;
}

// While the first draw waits for the list loader's token: a line every NPS5_PSM_PREPARE_BEAT_S s (5) naming the stage a thread of
// the prepare is in, with the first count and the pool's; and, when the token is all that is outstanding and the prepare shows no
// progress at all for NPS5_PSM_PREPARE_LOADER_STALL_S s (30; 0 = never), the token is given up: the list's items are queued behind
// the game (as for a prepared list) instead of the first draw waiting on a loader that does not come back.
void WatchLoop() {
	auto&            s          = S();
	const auto       beat_ms    = static_cast<uint64_t>(std::max<int64_t>(Env("NPS5_PSM_PREPARE_BEAT_S", 5), 0)) * 1000;
	const auto       limit_ms   = Stage::StallLimitMs(std::getenv("NPS5_PSM_PREPARE_LOADER_STALL_S"));
	Stage::LoaderWatch watch;
	std::unique_lock lock(s.watch_mutex);
	while (!s.watch_stop.load() && !s.stop.load() && s.first.load()) {
		s.watch_cv.wait_for(lock, std::chrono::milliseconds(500), [&] { return s.watch_stop.load(); });
		if (s.watch_stop.load() || !s.first.load()) {
			break;
		}
		const auto now = ElapsedMs();
		bool       say = false;
		for (auto* who: {&s.start_stage, &s.loader_stage}) {
			if (const auto line = who->Beat(now, beat_ms); !line.empty()) {
				std::fprintf(stderr, "[psm] cache: %s\n", line.c_str());
				say = true;
			}
		}
		if (say) {
			const auto c = Jobs::ThePool().GetCounts();
			std::fprintf(stderr, "[psm] cache: waiting: first_left %zu, left %zu, built %zu of %zu; pool %llu queued %llu running %llu done, memory level %s\n",
			             s.first_left.load(), s.left.load(), s.built.load(), s.total.load(), static_cast<unsigned long long>(c.queued),
			             static_cast<unsigned long long>(c.running), static_cast<unsigned long long>(c.done), MemCap::Name(Jobs::ThePool().MemLevel()));
		}
		bool only_token = false;
		{
			std::scoped_lock token_lock(s.token_mutex);
			only_token = s.token && !s.adding && s.first_left.load() == 1;
		}
		if (watch.Stalled(now, ProgressSignature(), only_token, limit_ms)) {
			std::fprintf(stderr, "[psm] cache: the list loader holds the first draw (stage %s) and nothing has progressed for %llu s "
			             "(NPS5_PSM_PREPARE_LOADER_STALL_S): the first draw goes on, the list is queued behind it\n",
			             s.loader_stage.Name().c_str(), static_cast<unsigned long long>(limit_ms / 1000));
			lock.unlock();
			(void)ReleaseLoaderToken(true);
			lock.lock();
			watch.Reset();
		}
	}
}

} // namespace

void StartPrepare(KernelBuilder kernel, ListLoader list, KernelBuilder warm, ListLoader guest) {
	auto& s = S();
	InstallBuildMemCap(); // (live and background builds too, with or without a prepare)
	SetDescribe(DescribeState);
	if (!IsOpen() || Env("NPS5_PSM_PREPARE", 1) == 0) {
		return;
	}
	if (!s.running.load() && s.watch.joinable()) {
		s.watch.join(); // (the last prepare's: it ends when the first draw is released)
	}
	{
		std::scoped_lock lock(s.mutex);
		if (s.running.load()) {
			return;
		}
		s.kernel     = kernel;
		s.warm       = warm;
		s.records    = Known();
		s.list       = {};
		s.guest      = {};
		s.guest_first = false;
		s.guest_built = 0;
		s.guest_missing = 0;
		s.guest_failed = 0;
		s.guest_ns   = 0;
		s.kernels.clear();
		s.total      = 0;
		s.done       = 0;
		s.built      = 0;
		s.late       = 0;
		s.translate_ns = 0;
		s.kernel_ns  = 0;
		s.at_once    = 0;
		s.tuning     = false;
		s.tune_capped = false;
		s.timed_ns   = 0;
		s.base_convert  = GetShaderCounters().convert_ns;
		s.base_library  = GetShaderCounters().library_ns;
		s.base_pipeline = GetPipelineCounters().compile_ns;
		s.left       = 1;
		s.first_left = 1;
		s.first_total = 0;
		s.said_ns    = 0;
		s.prepared.clear();
		s.by_scene.clear();
		s.followed.clear();
		s.tally.Clear();
		for (auto& n: s.kinds) n = 0;
		for (auto& n: s.kinds_built) n = 0;
		s.hold       = list ? HoldWord() : Hold::None;
		s.counted    = !list;
		s.stop       = false;
		s.running    = true;
		s.first      = true;
		{
			std::scoped_lock token_lock(s.token_mutex);
			s.token   = list && s.hold != Hold::None;
			s.adding  = false;
			s.gave_up = false;
		}
		s.watch_stop = false;
		s.begin      = std::chrono::steady_clock::now();
		s.begin_footprint = Footprint();
	}
	if (guest) { // (before anything is queued: nothing runs yet that could ask)
		s.guest       = guest();
		s.guest_first = PrepareRun() && s.guest.program != nullptr;
	}
	// Nothing is drawn yet: all the threads this Mac can use build (psm_prepare_tune.h; StartTuning).
	EnterStage(s.start_stage, "start-tuning");
	if (s.hold != Hold::None || PrepareRun()) {
		StartTuning();
	}
	// What the scene the game starts in uses comes first, and the first draw waits for that only. On a first start with a
	// list (this Mac has not built it: no <title>.prepared), the first draw waits for all of it, the journal's too.
	EnterStage(s.start_stage, "journal-order");
	auto       items = PrepareOrder(s.records, StoredTextBytes);
	const auto scene = FirstScene(s.records);
	const bool all   = Env("NPS5_PSM_PREPARE_ALL", 0) != 0 || (s.hold == Hold::All && !std::filesystem::exists(TitleFile(".prepared")));
	// NPS5_PSM_PREPARE_DEDUP=1 (default off; a list the first draw waits for): the journal's items whose text is not stored for this
	// text ABI wait for the list. Those it has too are built from it only; the others are queued then, as they would have been.
	const bool                 dedup = list && s.hold != Hold::None && Env("NPS5_PSM_PREPARE_DEDUP", 0) != 0;
	std::vector<Records::Item> unstored;
	if (dedup) {
		auto split = PrepareCount::HoldUnstored(s.records, items, [](const ShaderRecord& r) { return StoredTextBytes(r) != 0; });
		items      = std::move(split.now);
		unstored   = std::move(split.held);
	}
	const auto rest  = std::ranges::stable_partition(items, [&](const Records::Item& item) {
		return all || UsedIn(s.records, item, scene);
	});
	EnterStage(s.start_stage, "journal-add");
	Add(s.records, {items.begin(), rest.begin()}, Tier::First);
	Add(s.records, {rest.begin(), rest.end()}, Tier::Rest);
	Note(!items.empty());
	LeaveStage(s.start_stage);
	if (list) {
		s.left.fetch_add(1);
		s.first_left.fetch_add(s.hold != Hold::None ? 1 : 0);
		s.loader = std::thread([load = std::move(list), hold = s.hold, unstored = std::move(unstored), dedup, all, scene] {
			pthread_setname_np("psm-prepare");
			pthread_set_qos_class_self_np(hold != Hold::None ? QOS_CLASS_USER_INITIATED : QOS_CLASS_UTILITY, 0);
			auto& state = S();
			EnterStage(state.loader_stage, "list-load");
			if (Keel::Stall::Inject::Take(Keel::Stall::Inject::Where::Prepare)) [[unlikely]] {
				std::fprintf(stderr, "[psm] cache: NPS5_STALL_INJECT prepare: the list loader holds its token and does not come back (test)\n");
				Keel::Stall::Inject::Hold(); // (the RC5 watch gives the token up after NPS5_PSM_PREPARE_LOADER_STALL_S)
			}
			state.list  = load();
			EnterStage(state.loader_stage, "list-left-out");
			for (const auto& line: state.list.left_out) {
				t_why = line;
				state.tally.LeftOut();
				NoteNotBuilt(true);
			}
			// Still the loader's token of the first draw's wait? (the watch gives it up when nothing progresses: then the list's items
			// are queued behind the game, as for a prepared list)
			bool keep = false;
			{
				std::scoped_lock token_lock(state.token_mutex);
				keep          = state.token;
				state.adding  = keep;
			}
			const Hold eff = keep ? hold : Hold::None;
			if (!state.stop.load()) {
				EnterStage(state.loader_stage, "list-items");
				auto       items = ListItems();
				const bool whole = !state.list.records.order.empty() && state.list.pending == 0;
				EnterStage(state.loader_stage, "list-prepared-text");
				const auto text  = whole ? PreparedText(state.list.records) : std::string();
				EnterStage(state.loader_stage, "list-waited");
				const bool built = !text.empty() && IsPrepared(text);
				const bool held  = HoldsList(built, PrepareRun(), Env("NPS5_PSM_PREPARE_WARM_HOLD", 0) != 0, state.records);
				const auto rest  = Waited(items, held ? eff : Hold::None);
				if (held && built && !PrepareRun()) {
					std::fprintf(stderr, "[psm] cache: list built on this Mac, but the journal names no scene yet (first session): the first draw waits for it (NPS5_PSM_PREPARE_WARM_HOLD)\n");
				}
				EnterStage(state.loader_stage, "list-twins");
				if (!dedup) {
					for (auto it = items.begin(); it != items.end(); ++it) { // the journal's too (no stored text): counted once
						if (PrepareCount::InJournal(state.records, state.list.records, *it)) {
							state.tally.Twin(static_cast<PrepareCount::Kind>(KindOf(state.list.records, *it)), PrepareCount::KeyOf(state.list.records, *it),
							                 it < rest);
						}
					}
				}
				state.prepared   = text;
				EnterStage(state.loader_stage, "list-add");
				Add(state.list.records, {items.begin(), rest}, Tier::ListFirst);
				Add(state.list.records, {rest, items.end()}, Tier::Listed);
				if (!unstored.empty()) { // (NPS5_PSM_PREPARE_DEDUP; this thread still holds the first draw)
					auto       left  = PrepareCount::NotCovered(state.records, unstored, state.list.records, items);
					const auto later = std::ranges::stable_partition(left, [&](const Records::Item& item) {
						return all || UsedIn(state.records, item, scene);
					});
					std::fprintf(stderr, "[psm] cache: %zu of the journal's items have no stored text for this text ABI: %zu of them the list has too, "
					             "built from it only (NPS5_PSM_PREPARE_DEDUP)\n", unstored.size(), unstored.size() - left.size());
					Add(state.records, {left.begin(), later.begin()}, keep ? Tier::First : Tier::Rest);
					Add(state.records, {later.begin(), left.end()}, Tier::Rest);
				}
			}
			state.counted = true;
			LeaveStage(state.loader_stage);
			if (hold != Hold::None) {
				(void)ReleaseLoaderToken(false);
			}
			Less();
		});
		if (s.hold != Hold::None) {
			s.watch = std::thread([] {
				pthread_setname_np("psm-prepare-watch");
				WatchLoop();
			});
		}
	}
	FirstLess();
	Less();
}

std::filesystem::path MetalCacheFolder(const std::string& user_cache, const std::string& bundle) {
	if (user_cache.empty() || bundle.empty() || bundle == "." || bundle == ".." || bundle.find('/') != std::string::npos) {
		return {};
	}
	return std::filesystem::path(user_cache) / bundle / "com.apple.metal";
}

uint64_t FolderBytes(const std::filesystem::path& folder) {
	std::error_code error;
	uint64_t        bytes = 0;
	if (folder.empty() || !std::filesystem::is_directory(folder, error)) {
		return 0;
	}
	for (auto it = std::filesystem::recursive_directory_iterator(folder, std::filesystem::directory_options::skip_permission_denied, error);
	     !error && it != std::filesystem::recursive_directory_iterator(); it.increment(error)) {
		std::error_code ignored;
		if (it->is_regular_file(ignored)) {
			const auto size = it->file_size(ignored);
			bytes += ignored ? 0 : size;
		}
	}
	return bytes;
}

bool WaitPrepared(int64_t wait_ms) {
	auto& s = S();
	if (!s.first.load()) {
		return true;
	}
	if (wait_ms < 0) {
		// (a list on the slowest Mac: about 30 minutes)
		wait_ms = PrepareRun() ? 24ll * 3600 * 1000 : Env("NPS5_PSM_PREPARE_WAIT_S", s.hold != Hold::None ? 3600 : 60) * 1000;
	}
	Keel::Stall::Scope waiting(Keel::Stall::Site::Prepare, s.first_left.load(), static_cast<uint64_t>(wait_ms));
	std::unique_lock   lock(s.mutex);
	const bool done = s.changed.wait_for(lock, std::chrono::milliseconds(wait_ms), [&] { return !s.first.load(); });
	if (!done) {
		s.gave_up_ms = std::max<uint64_t>(1, static_cast<uint64_t>(CACurrentMediaTime() * 1000.0));
		std::fprintf(stderr, "[psm] cache: the first draw waited %lld s, its limit (NPS5_PSM_PREPARE_WAIT_S): the game goes on, the rest is built behind it\n",
		             static_cast<long long>(wait_ms / 1000));
	}
	return done;
}

uint64_t PrepareProgressSignature() {
	return ProgressSignature();
}

bool PrepareHoldsGame() {
	auto& s = S();
	return s.running.load(std::memory_order_relaxed) && s.first.load(std::memory_order_relaxed);
}

bool WaitListed(int64_t wait_ms) {
	auto&            s = S();
	std::unique_lock lock(s.mutex);
	return s.changed.wait_for(lock, std::chrono::milliseconds(wait_ms), [&] { return !s.running.load(); });
}

void FollowScene() {
	auto& s = S();
	if (!s.running.load(std::memory_order_relaxed)) {
		return;
	}
	const auto                scene = CurrentScene();
	std::vector<Jobs::Handle> jobs;
	{
		std::scoped_lock lock(s.mutex);
		const auto       it = s.by_scene.find(scene);
		if (it == s.by_scene.end() || s.followed == scene) {
			return; // (a scene's jobs may still be added: it is looked for again)
		}
		s.followed = scene;
		jobs       = it->second;
	}
	for (const auto& job: jobs) {
		Jobs::ThePool().Raise(job, Jobs::Need::Ahead);
	}
	std::fprintf(stderr, "[psm] cache: scene %s: %zu of the list's pipelines before the others\n", scene.c_str(), jobs.size());
}

void StopPrepare() {
	auto& s = S();
	s.stop  = true;
	s.watch_stop = true;
	s.watch_cv.notify_all();
	if (s.watch.joinable()) {
		s.watch.join();
	}
	if (s.loader.joinable()) {
		s.loader.join();
	}
	(void)WaitListed(30000); // what is queued returns at once
}

bool PrepareStopped() {
	return S().stop.load(std::memory_order_relaxed);
}

bool PrepareWork(ProgressEta::Work& first, ProgressEta::Work& all) {
	auto& s = S();
	// (done is read before total: a build that finishes between them only makes the fraction a little low)
	const auto fill = [](ProgressEta::Work& w, const std::atomic<size_t> (&done)[3], const std::atomic<size_t> (&total)[3]) {
		w.shaders_done    = done[0].load();
		w.pipelines_done  = done[1].load();
		w.kernels_done    = done[2].load();
		w.shaders_total   = std::max<uint64_t>(total[0].load(), w.shaders_done);
		w.pipelines_total = std::max<uint64_t>(total[1].load(), w.pipelines_done);
		w.kernels_total   = std::max<uint64_t>(total[2].load(), w.kernels_done);
	};
	fill(first, s.first_done, s.first_kinds);
	fill(all, s.kinds_done, s.kinds);
	return s.running.load();
}

bool PrepareTotalKnown() {
	return S().counted.load(std::memory_order_relaxed);
}

uint64_t PrepareGaveUpMs() {
	return S().gave_up_ms.load(std::memory_order_relaxed);
}

bool PrepareProgress(uint64_t& done, uint64_t& total) {
	auto& s          = S();
	const auto left  = s.first_left.load();
	total            = FirstTotal();
	done             = total - std::min<uint64_t>(total, left);
	return s.first.load();
}

} // namespace Libs::Graphics::Psm::Cache
