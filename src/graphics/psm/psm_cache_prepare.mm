// psmetal: builds the known shaders, pipelines and kernels ahead of their use (psm_cache_prepare.h).

#include "graphics/psm/psm_cache_prepare.h"

#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_cache_state.h"
#include "graphics/psm/psm_pipeline.h"
#include "graphics/psm/psm_shader.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <mach/mach.h>
#include <pthread.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace Libs::Graphics::Psm::Cache {

namespace {

struct State {
	std::mutex                 mutex;
	std::condition_variable    done_cv;
	std::vector<std::thread>   threads;
	std::vector<Records::Item> items;
	std::atomic<size_t>        next {0}, done {0}, built {0};
	std::atomic<bool>          stop {false}, running {false};
	uint32_t                   active  = 0;
	KernelBuilder              kernel  = nullptr;
	Records                    records; // the journal's and the list's; fixed once workers run
	ListInput                  list;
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

uint32_t Threads() {
	int    cores = 0;
	size_t size  = sizeof(cores);
	if (sysctlbyname("hw.perflevel0.physicalcpu", &cores, &size, nullptr, 0) != 0 || cores <= 0) {
		cores = 6;
	}
	return static_cast<uint32_t>(std::clamp<int64_t>(Env("NPS5_PSM_PREPARE_THREADS", std::max(cores - 2, 2)), 1, 16));
}

// Built, or null (no result in the store for it, denied, or it failed).
const ShaderModule* Shader(const ShaderRecord& record) {
	const ShaderModule* module = PrepareShaderModule(record);
	if (module == nullptr && S().list.program) {
		if (const auto program = S().list.program(record); program.has_value()) {
			auto own  = record;
			own.guest = program->guest_key;
			module    = PrepareShaderModule(own, program->spirv, program->id);
		}
	}
	for (int i = 0; module != nullptr && module->state.load(std::memory_order_acquire) == ShaderState::Pending; i++) {
		if (i > 300000 || S().stop.load(std::memory_order_relaxed)) { // 30 s
			return nullptr;
		}
		usleep(100);
	}
	return module != nullptr && module->state.load(std::memory_order_acquire) == ShaderState::Ready ? module : nullptr;
}

const ShaderRecord* ShaderOf(const Records& known, uint64_t key) {
	const auto it = known.shader_index.find(key);
	return it != known.shader_index.end() ? &known.shaders[it->second] : nullptr;
}

bool BuildItem(const Records::Item& item) {
	const auto& known = S().records;
	if (!item.pipeline) {
		const auto& record = known.shaders[item.index];
		const auto* module = Shader(record);
		if (module == nullptr) {
			return false;
		}
		if (record.stage == static_cast<uint32_t>(ShaderType::Compute) && S().kernel != nullptr) {
			return S().kernel(*module);
		}
		return true;
	}
	const auto& record   = known.pipelines[item.index];
	const auto* vertex   = ShaderOf(known, record.vertex);
	const auto* fragment = record.fragment != 0 ? ShaderOf(known, record.fragment) : nullptr;
	PipelineKey key {};
	if (vertex == nullptr || (record.fragment != 0 && fragment == nullptr) || !DecodeState(record.state, key)) {
		return false;
	}
	const auto* vertex_module   = Shader(*vertex);
	const auto* fragment_module = fragment != nullptr ? Shader(*fragment) : nullptr;
	if (vertex_module == nullptr || (fragment != nullptr && fragment_module == nullptr)) {
		return false;
	}
	if (fragment_module != nullptr && fragment->missing == 0) {
		// A list does not say which pixel inputs the vertex stage leaves out (as psm_draw asks).
		if (const auto missing = fragment_module->refl.input_locations & ~vertex_module->refl.output_locations; missing != 0) {
			auto variant    = *fragment;
			variant.missing = missing;
			fragment_module = Shader(variant);
			if (fragment_module == nullptr) {
				return false;
			}
		}
	}
	key.vertex_key   = vertex_module->key;
	key.fragment_key = fragment_module != nullptr ? fragment_module->key : 0;
	return PreparePipeline(key, vertex_module, fragment_module);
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

void Worker() {
	pthread_setname_np("psm-prepare");
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, -2);
	auto& s = S();
	while (!s.stop.load(std::memory_order_relaxed)) {
		const auto at = s.next.fetch_add(1);
		if (at >= s.items.size()) {
			break;
		}
		@autoreleasepool {
			if (BuildItem(s.items[at])) {
				s.built.fetch_add(1);
			}
		}
		const auto done = s.done.fetch_add(1) + 1;
		NotePrepare(s.built.load(), s.items.size(), ElapsedNs(), done < s.items.size());
	}
	bool last = false;
	{
		std::scoped_lock lock(s.mutex);
		last = --s.active == 0;
		if (last) {
			s.running.store(false);
			NotePrepare(s.built.load(), s.items.size(), ElapsedNs(), false);
		}
	}
	if (last) {
		s.done_cv.notify_all();
		// What only the preparing needed leaves memory: the list's shader code, the pipeline archive.
		s.list = {};
		SavePipelines();
		ReleasePipelineArchive();
		std::fprintf(stderr,
		             "[psm] cache: prepared %zu of %zu known shaders and pipelines in %.2f s, %llu pipelines from the archive; "
		             "process memory %+lld MB meanwhile\n",
		             s.built.load(), s.items.size(), static_cast<double>(ElapsedNs()) / 1e9,
		             static_cast<unsigned long long>(GetPipelineCounters().archive_hits),
		             (static_cast<long long>(Footprint()) - static_cast<long long>(s.begin_footprint)) / 1048576);
	}
}

} // namespace

namespace {
void Launch() { // (with the mutex held)
	auto& s = S();
	s.items = PrepareOrder(s.records, StoredTextBytes);
	if (s.items.empty() || s.stop.load()) {
		s.list    = {};
		s.running = false;
		ReleasePipelineArchive();
		s.done_cv.notify_all();
		return;
	}
	NotePrepare(0, s.items.size(), 0, true);
	s.active = Threads();
	for (uint32_t i = 0; i < s.active; i++) {
		s.threads.emplace_back(Worker);
	}
}
} // namespace

void StartPrepare(KernelBuilder kernel, ListLoader list) {
	auto& s = S();
	SetDescribe(DescribeState);
	if (!IsOpen() || Env("NPS5_PSM_PREPARE", 1) == 0) {
		return;
	}
	std::scoped_lock lock(s.mutex);
	if (s.active != 0 || s.running.load()) {
		return;
	}
	s.kernel  = kernel;
	s.records = Known();
	s.next    = 0;
	s.done    = 0;
	s.built   = 0;
	s.stop    = false;
	s.running = true;
	s.begin   = std::chrono::steady_clock::now();
	s.begin_footprint = Footprint();
	if (!list) {
		Launch();
		return;
	}
	s.threads.emplace_back([load = std::move(list)] {
		pthread_setname_np("psm-prepare");
		auto  input = load();
		auto& state = S();
		std::scoped_lock own(state.mutex);
		state.records.Merge(input.records);
		state.list = std::move(input);
		Launch();
	});
}

bool WaitPrepared(int64_t wait_ms) {
	auto& s = S();
	if (!s.running.load()) {
		return true;
	}
	if (wait_ms < 0) {
		wait_ms = Env("NPS5_PSM_PREPARE_WAIT_S", 60) * 1000;
	}
	std::unique_lock lock(s.mutex);
	return s.done_cv.wait_for(lock, std::chrono::milliseconds(wait_ms), [&] { return !s.running.load(); });
}

void StopPrepare() {
	auto&                    s = S();
	std::vector<std::thread> threads;
	{
		std::scoped_lock lock(s.mutex);
		s.stop = true;
		threads.swap(s.threads);
	}
	for (auto& t: threads) {
		t.join();
	}
	// The thread that read the list may have started the others meanwhile.
	{
		std::scoped_lock lock(s.mutex);
		threads.swap(s.threads);
	}
	for (auto& t: threads) {
		if (t.joinable()) {
			t.join();
		}
	}
}

bool PrepareProgress(uint64_t& done, uint64_t& total) {
	auto& s = S();
	done    = s.done.load();
	total   = s.items.size();
	return s.running.load();
}

} // namespace Libs::Graphics::Psm::Cache
