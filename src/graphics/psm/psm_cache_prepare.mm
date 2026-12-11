// psmetal: builds the known shaders, pipelines and kernels ahead of their use (psm_cache_prepare.h).

#include "graphics/psm/psm_cache_prepare.h"

#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_cache_state.h"
#include "graphics/psm/psm_jobs.h"
#include "graphics/psm/psm_large_mesh.h"
#include "graphics/psm/psm_pipeline.h"
#include "graphics/psm/psm_shader.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mach/mach.h>
#include <mutex>
#include <pthread.h>
#include <span>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::Psm::Cache {

namespace {

// The journal's records are built first and stay in memory; the game's first draw waits for those of
// the scene the game starts in. A list's come behind, beside the game, and leave memory again: only Metal's cache on disk and our
// store keep them, so that what the game does ask for of them takes milliseconds.
struct State {
	std::mutex              mutex;
	std::condition_variable changed;
	std::thread             loader; // of the list
	KernelBuilder           kernel = nullptr, warm = nullptr;
	Records                 records; // the journal's; fixed while running
	ListInput               list;    // fixed once its items are queued
	std::unordered_set<const ShaderModule*> kernels; // (mutex) the list's that are built
	std::atomic<bool>       stop {false}, running {false}, first {false}; // first: the journal's
	std::atomic<size_t>     total {0}, done {0}, built {0};
	std::atomic<size_t>     left {0}, first_left {0}; // items, and one for who still adds some
	size_t                  first_total = 0;
	std::chrono::steady_clock::time_point begin;
	uint64_t                              begin_footprint = 0;
};

State& S() {
	static auto* state = new State; // never destroyed: the threads may outlive main()
	return *state;
}

int64_t Env(const char* name, int64_t fallback) {
	const char* v = std::getenv(name);
	return v != nullptr && *v != 0 ? std::strtoll(v, nullptr, 0) : fallback;
}

// What an item that is being built cannot be built for.
thread_local std::string t_why;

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
	t_why = name + why;
}

// Built, or null (no result in the store for it, denied, or it failed).
ShaderModule* Shader(const ShaderRecord& record, bool listed) {
	// (A mesh stage with halved groups is another program than the record's.)
	const bool    halved = listed && record.stage == static_cast<uint32_t>(ShaderType::Mesh) && LargeMesh::Halvings(record.program) != 0;
	ShaderModule* module = halved ? nullptr : PrepareShaderModule(record, {}, 0, !listed);
	if (module == nullptr && listed && S().list.program) {
		if (const auto program = S().list.program(record); program.has_value()) {
			auto own  = record;
			own.guest = program->guest_key;
			own.variant |= program->variant;
			module    = PrepareShaderModule(own, program->spirv, program->id, false);
		}
	}
	for (int i = 0; module != nullptr && module->state.load(std::memory_order_acquire) == ShaderState::Pending; i++) {
		if (HelpShaderModule(module)) { // the game asked for it, and nobody had started
			continue;
		}
		if (i > 300000 || S().stop.load(std::memory_order_relaxed)) { // 30 s
			Refuse(record, "not built in time");
			return nullptr;
		}
		usleep(100);
	}
	if (module == nullptr) {
		Refuse(record, ShaderDenied(record.program) ? "on the deny list" : listed && S().list.why ? S().list.why(record) : "no stored text");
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
			const bool built = kernel(*module);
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
	const auto  halvings        = LargeMesh::Halvings(vertex->program);
	const auto* vertex_module   = Shader(*vertex, listed);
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
	if (!built && listed && key.mesh != 0 && MeshTooLarge(key.vertex_key) && LargeMesh::Halve(vertex->program, halvings)) {
		return BuildItem(known, item, listed); // in smaller groups, as a draw of it
	}
	if (!built) {
		char name[64];
		std::snprintf(name, sizeof(name), "pipeline vs %016llx ps %016llx: ", static_cast<unsigned long long>(vertex->program),
		              static_cast<unsigned long long>(fragment != nullptr ? fragment->program : 0));
		t_why = std::string(name) + "refused by Metal";
	}
	return built;
}

// A line for each item that cannot be built, up to 64 (NPS5_PSM_PREPARE_LOG=1: all of them).
void NoteNotBuilt(bool listed) {
	static std::atomic<uint32_t> lines {0};
	static const uint32_t        most = Env("NPS5_PSM_PREPARE_LOG", 0) != 0 ? UINT32_MAX : 64;
	if (lines.fetch_add(1) < most) {
		std::fprintf(stderr, "[psm] cache: not built (%s): %s\n", listed ? "list" : "journal", t_why.c_str());
	}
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

void Note(bool running) {
	auto& s = S();
	NotePrepare(s.built.load(), s.total.load(), ElapsedNs(), running);
}

void PrintDone(const char* what, size_t built, size_t total) {
	auto& s = S();
	std::fprintf(stderr,
	             "[psm] cache: prepared %zu of %zu %s in %.2f s, %llu pipelines from the archive; process memory %+lld MB meanwhile\n",
	             built, total, what, static_cast<double>(ElapsedNs()) / 1e9,
	             static_cast<unsigned long long>(GetPipelineCounters().archive_hits),
	             (static_cast<long long>(Footprint()) - static_cast<long long>(s.begin_footprint)) / 1048576);
}

// One less to wait for of what the first draw needs.
void FirstLess() {
	auto& s = S();
	if (s.first_left.fetch_sub(1) != 1) {
		return;
	}
	{
		std::scoped_lock lock(s.mutex);
		s.first.store(false);
		Note(s.left.load() > 1);
	}
	s.changed.notify_all();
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
	SavePipelines();
	ReleasePipelineArchive();
	if (const auto total = s.total.load(); total != 0) {
		PrintDone("known shaders and pipelines", s.built.load(), total);
	}
	{
		std::scoped_lock lock(s.mutex);
		s.running.store(false);
	}
	s.changed.notify_all();
}

enum class Tier : uint8_t { First, Rest, Listed }; // the first draw waits for it | the journal's others | a list's

void Run(const Records& known, const Records::Item& item, Tier tier) {
	auto& s = S();
	if (!s.stop.load(std::memory_order_relaxed)) {
		@autoreleasepool {
			t_why.clear();
			if (BuildItem(known, item, tier == Tier::Listed)) {
				s.built.fetch_add(1);
			} else if (!s.stop.load(std::memory_order_relaxed)) {
				NoteNotBuilt(tier == Tier::Listed);
			}
		}
	}
	s.done.fetch_add(1);
	Note(true);
	if (tier == Tier::First) {
		FirstLess();
	}
	Less();
}

void Add(const Records& known, std::span<const Records::Item> items, Tier tier) {
	auto& s = S();
	s.total.fetch_add(items.size());
	s.left.fetch_add(items.size());
	if (tier == Tier::First) {
		s.first_total = items.size();
		s.first_left.fetch_add(items.size());
	}
	for (const auto& item: items) {
		(void)Jobs::ThePool().Submit(tier == Tier::Listed ? Jobs::Need::Later : Jobs::Need::Ahead,
		                             [&known, item, tier] { Run(known, item, tier); });
	}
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

} // namespace

void StartPrepare(KernelBuilder kernel, ListLoader list, KernelBuilder warm) {
	auto& s = S();
	SetDescribe(DescribeState);
	if (!IsOpen() || Env("NPS5_PSM_PREPARE", 1) == 0) {
		return;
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
		s.kernels.clear();
		s.total      = 0;
		s.done       = 0;
		s.built      = 0;
		s.left       = 1;
		s.first_left = 1;
		s.stop       = false;
		s.running    = true;
		s.first      = true;
		s.begin      = std::chrono::steady_clock::now();
		s.begin_footprint = Footprint();
	}
	// What the scene the game starts in uses comes first, and the first draw waits for that only.
	auto       items = PrepareOrder(s.records, StoredTextBytes);
	const auto scene = FirstScene(s.records);
	const auto rest  = std::ranges::stable_partition(items, [&](const Records::Item& item) {
		return Env("NPS5_PSM_PREPARE_ALL", 0) != 0 || UsedIn(s.records, item, scene);
	});
	Add(s.records, {items.begin(), rest.begin()}, Tier::First);
	Add(s.records, {rest.begin(), rest.end()}, Tier::Rest);
	Note(!items.empty());
	if (list) {
		s.left.fetch_add(1);
		s.loader = std::thread([load = std::move(list)] {
			pthread_setname_np("psm-prepare");
			pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
			auto& state = S();
			state.list  = load();
			for (const auto& line: state.list.left_out) {
				t_why = line;
				NoteNotBuilt(true);
			}
			if (!state.stop.load()) {
				Add(state.list.records, ListItems(), Tier::Listed);
			}
			Less();
		});
	}
	FirstLess();
	Less();
}

bool WaitPrepared(int64_t wait_ms) {
	auto& s = S();
	if (!s.first.load()) {
		return true;
	}
	if (wait_ms < 0) {
		wait_ms = Env("NPS5_PSM_PREPARE_WAIT_S", 60) * 1000;
	}
	std::unique_lock lock(s.mutex);
	return s.changed.wait_for(lock, std::chrono::milliseconds(wait_ms), [&] { return !s.first.load(); });
}

bool WaitListed(int64_t wait_ms) {
	auto&            s = S();
	std::unique_lock lock(s.mutex);
	return s.changed.wait_for(lock, std::chrono::milliseconds(wait_ms), [&] { return !s.running.load(); });
}

void StopPrepare() {
	auto& s = S();
	s.stop  = true;
	if (s.loader.joinable()) {
		s.loader.join();
	}
	(void)WaitListed(30000); // what is queued returns at once
}

bool PrepareProgress(uint64_t& done, uint64_t& total) {
	auto& s          = S();
	const auto left  = s.first_left.load();
	total            = s.first_total;
	done             = total - std::min<uint64_t>(total, left);
	return s.first.load();
}

} // namespace Libs::Graphics::Psm::Cache
