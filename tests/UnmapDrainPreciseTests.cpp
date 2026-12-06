// KYTY_UNMAP_DRAIN_SKIP=2 / =verify and KYTY_UNMAP_GPU_FIRST
// (graphics/host_gpu/renderer/cache/unmapDrainDecision.h, kernel/hostedRanges.h UnregisterGpuFirst).
// CPU only, synthetic data, no Vulkan device:
//  - the switch values, the overlap rule (touching ranges do not overlap, one byte does);
//  - each fact alone forces the right action (full drain / recorder drain / staging wait / skip);
//  - unset and =1 decide as before (golden rule over every fact combination), =verify drains as unset;
//  - a safety specification that the decision meets and four rule mutations break;
//  - a StagingCopier model (the job stays visible while it runs): the =2 wait returns only after the
//    job copied the pre-unmap bytes; a recorder model: the pending host copy runs before the unmap
//    returns; the mutated rules copy the recycled page's bytes instead;
//  - =verify counts equal the =2 decisions on 2,000 seeded cases; the watch splits readers at the
//    decision and the verdicts follow;
//  - the hosted unregister order: with the cut first a GPU-thread reader (buffer upload, image read)
//    finds a range it still has mapped unregistered (the exit-65 re-entry and the image backing
//    exit); with the GPU side first it never does.

#include "graphics/host_gpu/renderer/cache/unmapDrainDecision.h"
#include "kernel/guestReadNoFault.h"
#include "kernel/hostedGuard.h"
#include "kernel/hostedRanges.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <map>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

using namespace Libs::Graphics::UnmapDrain;

int g_checks   = 0;
int g_failures = 0;

void Check(bool condition, const std::string& what) {
	g_checks++;
	if (!condition) {
		std::printf("UnmapDrainPreciseTests: failed: %s\n", what.c_str());
		g_failures++;
	}
}

using DecideFn = Decision (*)(Mode, const Facts&);

Decision Real(Mode mode, const Facts& f) {
	return Decide(mode, f);
}

// ---- switches ----

void TestParse() {
	Check(ParseMode(nullptr) == Mode::Drain, "unset is the full drain");
	Check(ParseMode("") == Mode::Drain, "empty is the full drain");
	Check(ParseMode("0") == Mode::Drain, "0 is the full drain");
	Check(ParseMode("1") == Mode::Skip, "1 is the skip");
	Check(ParseMode("2") == Mode::Precise, "2 is the precise drain");
	Check(ParseMode("verify") == Mode::Verify, "verify");
	Check(ParseMode("3") == Mode::Drain, "3 is the full drain");
	Check(ParseMode("2 ") == Mode::Drain, "trailing space is the full drain");
	Check(ParseMode("12") == Mode::Drain, "12 is the full drain");
	Check(ParseMode("Verify") == Mode::Drain, "other spellings are the full drain");
	static_assert(ParseMode("2") == Mode::Precise && ParseMode(nullptr) == Mode::Drain);
	Check(std::strcmp(ModeName(Mode::Precise), "2") == 0 && std::strcmp(ModeName(Mode::Verify), "verify") == 0,
	      "mode names");
	// KYTY_UNMAP_GPU_FIRST follows the mode unless given.
	Check(!GpuFirst(nullptr, Mode::Drain) && !GpuFirst(nullptr, Mode::Skip), "gpu-first off with unset and =1");
	Check(GpuFirst(nullptr, Mode::Precise) && GpuFirst(nullptr, Mode::Verify), "gpu-first on with =2 and =verify");
	Check(GpuFirst("1", Mode::Drain) && GpuFirst("1", Mode::Skip), "gpu-first=1 turns it on");
	Check(!GpuFirst("0", Mode::Precise) && !GpuFirst("0", Mode::Verify), "gpu-first=0 turns it off");
	Check(!GpuFirst("", Mode::Drain) && GpuFirst("yes", Mode::Precise), "other values follow the mode");
	Check(!Join(nullptr, Mode::Drain) && !Join(nullptr, Mode::Skip) && Join(nullptr, Mode::Precise) &&
	          Join(nullptr, Mode::Verify) && Join("1", Mode::Drain) && !Join("0", Mode::Precise),
	      "join follows the mode unless given");
	Check(!SafeReads(nullptr, Mode::Drain) && !SafeReads(nullptr, Mode::Skip) && SafeReads(nullptr, Mode::Precise) &&
	          SafeReads(nullptr, Mode::Verify) && SafeReads("1", Mode::Skip) && !SafeReads("0", Mode::Verify),
	      "safe reads follow the mode unless given");
	std::printf("UnmapDrainPreciseTests: switches checked\n");
}

void TestOverlaps() {
	Check(!Overlaps(0x1000, 0x1000, 0x2000, 0x1000), "touching (after) does not overlap");
	Check(!Overlaps(0x2000, 0x1000, 0x1000, 0x1000), "touching (before) does not overlap");
	Check(Overlaps(0x1000, 0x1001, 0x2000, 0x1000), "one byte over the end overlaps");
	Check(Overlaps(0x1fff, 0x1, 0x1000, 0x1000), "the last byte overlaps");
	Check(Overlaps(0x1000, 0x1, 0x1000, 0x1000), "the first byte overlaps");
	Check(Overlaps(0x0, 0x10000, 0x8000, 0x10), "containment overlaps");
	Check(Overlaps(0x8000, 0x10, 0x0, 0x10000), "contained overlaps");
	Check(!Overlaps(0x1000, 0, 0x1000, 0x1000) && !Overlaps(0x1000, 0x1000, 0x1800, 0), "empty ranges overlap nothing");
	Check(Overlaps(UINT64_MAX - 0xf, 0x100, UINT64_MAX - 0x1, 0x1), "ends past the top are clamped");
	Check(!Overlaps(UINT64_MAX - 0xf, 0x8, UINT64_MAX - 0x7, 0x100), "clamped ranges still touch only");

	struct R {
		uint64_t guest_address;
		uint64_t size;
	};
	struct J {
		uint64_t       value;
		std::vector<R> ranges;
	};
	std::deque<J> jobs;
	jobs.push_back({1, {{0x10000, 0x10000}}});
	jobs.push_back({2, {{0x40000, 0x1000}, {0x30000, 0x100}}});
	jobs.push_back({3, {{0x30080, 0x10}}});
	Check(NewestOverlappingJob(jobs, 0x20000, 0x10000) == 0, "no job over a page between them");
	Check(NewestOverlappingJob(jobs, 0x10000, 0x10000) == 1, "the job over the page");
	Check(NewestOverlappingJob(jobs, 0x30000, 0x10000) == 3, "the newest of two jobs over the page");
	Check(NewestOverlappingJob(jobs, 0x41000, 0x1000) == 0, "touching the end of a range");
	Check(NewestOverlappingJob(jobs, 0x40fff, 0x1) == 2, "the second range of a job");
	jobs.pop_front();
	Check(NewestOverlappingJob(jobs, 0x10000, 0x10000) == 0, "a completed job is gone");

	struct C {
		uint64_t begin;
		uint64_t end;
	};
	std::vector<C> copies {{0x1000, 0x1100}, {0x5000, 0x5000}, {0x9000, 0x9040}};
	Check(AnyCopyOverlaps(copies.begin(), copies.end(), 0x1000, 0x100), "a copy over the range");
	Check(!AnyCopyOverlaps(copies.begin(), copies.end(), 0x1100, 0x100), "a copy that ends where the range starts");
	Check(!AnyCopyOverlaps(copies.begin(), copies.end(), 0x5000, 0x1000), "an empty copy reads nothing");
	Check(!AnyCopyOverlaps(copies.begin() + 1, copies.end(), 0x1000, 0x100), "executed copies are not looked at");
	Check(AnyCopyOverlaps(copies.begin() + 1, copies.end(), 0x903f, 0x1), "the last byte of a copy");
	std::printf("UnmapDrainPreciseTests: overlap rule checked\n");
}

Facts ClearFacts() {
	Facts f;
	f.active     = true;
	f.valid      = true;
	f.gpu_thread = true;
	return f;
}

void TestEachFactAlone() {
	const auto clear = Decide(Mode::Precise, ClearFacts());
	Check(!clear.full_drain && !clear.recorder_drain && !clear.staging_wait && clear.Skipped(),
	      "=2: nothing pending: no drain, no wait");
	struct Row {
		const char* name;
		bool Facts::*field;
		bool          set;
		Reason        reason;
	};
	const Row drains[] = {
	    {"gpu-dirty bytes", &Facts::gpu_dirty, true, Reason::GpuDirty},
	    {"GPU-modified image", &Facts::image_gpu_modified, true, Reason::ImageGpuModified},
	    {"pending publication", &Facts::pending_publication, true, Reason::PendingPublication},
	    {"deferred label", &Facts::deferred_label, true, Reason::DeferredLabel},
	    {"unchecked reader", &Facts::unchecked_reader, true, Reason::UncheckedReader},
	    {"invalid range", &Facts::valid, false, Reason::Invalid},
	    {"not the GPU thread", &Facts::gpu_thread, false, Reason::NotGpuThread},
	};
	for (const auto& row: drains) {
		auto f       = ClearFacts();
		f.*row.field = row.set;
		f.recorder_overlap = true; // the full drain covers the readers too
		f.staging_overlap  = true;
		const auto d       = Decide(Mode::Precise, f);
		Check(d.full_drain && !d.recorder_drain && !d.staging_wait && d.reason == row.reason,
		      std::string("=2: ") + row.name + " alone takes the full drain");
	}
	auto f             = ClearFacts();
	f.recorder_overlap = true;
	auto d             = Decide(Mode::Precise, f);
	Check(!d.full_drain && d.recorder_drain && !d.staging_wait && d.Skipped(),
	      "=2: a pending stream copy alone drains the recorder only");
	f                 = ClearFacts();
	f.staging_overlap = true;
	d                 = Decide(Mode::Precise, f);
	Check(!d.full_drain && !d.recorder_drain && d.staging_wait && d.Skipped(),
	      "=2: a staging job alone waits for it only");
	f.recorder_overlap = true;
	d                  = Decide(Mode::Precise, f);
	Check(!d.full_drain && d.recorder_drain && d.staging_wait, "=2: both readers: both waits");
	f        = ClearFacts();
	f.active = false;
	f.gpu_dirty = true;
	for (const auto mode: {Mode::Drain, Mode::Skip, Mode::Precise, Mode::Verify}) {
		d = Decide(mode, f);
		Check(!d.full_drain && !d.recorder_drain && !d.staging_wait && !d.Skipped() &&
		          d.reason == Reason::Inactive,
		      std::string("inactive scheduler: nothing in mode ") + ModeName(mode));
	}
	std::printf("UnmapDrainPreciseTests: each fact alone checked\n");
}

// Every combination of the ten facts.
template <typename Fn>
void ForEachFacts(Fn&& fn) {
	for (uint32_t bits = 0; bits < (1u << 10u); bits++) {
		Facts f;
		f.active              = (bits & 1u) != 0;
		f.valid               = (bits & 2u) != 0;
		f.gpu_thread          = (bits & 4u) != 0;
		f.gpu_dirty           = (bits & 8u) != 0;
		f.image_gpu_modified  = (bits & 16u) != 0;
		f.pending_publication = (bits & 32u) != 0;
		f.deferred_label      = (bits & 64u) != 0;
		f.unchecked_reader    = (bits & 128u) != 0;
		f.recorder_overlap    = (bits & 256u) != 0;
		f.staging_overlap     = (bits & 512u) != 0;
		fn(f);
	}
}

void TestGoldenUnsetAndSkip() {
	int bad_drain = 0, bad_skip = 0, bad_verify = 0;
	ForEachFacts([&](const Facts& f) {
		// Unset: RenderContext::UnmapMemory drains whenever the scheduler is active.
		const auto drain = Decide(Mode::Drain, f);
		bad_drain += drain.full_drain != f.active || drain.recorder_drain || drain.staging_wait;
		// =1, as renderContext.cpp has it: skip_drain = Active() && Valid() && !dirty && !image &&
		// !publication && label == 0; drain when not skipped and Active(); nothing else.
		const bool skip = f.active && f.valid && !f.gpu_dirty && !f.image_gpu_modified &&
		                  !f.pending_publication && !f.deferred_label;
		const auto one = Decide(Mode::Skip, f);
		bad_skip += one.full_drain != (f.active && !skip) || one.Skipped() != skip ||
		            one.recorder_drain || one.staging_wait;
		// =verify takes the full drain exactly as unset.
		const auto verify = Decide(Mode::Verify, f);
		bad_verify += verify.full_drain != drain.full_drain || verify.recorder_drain ||
		              verify.staging_wait;
	});
	Check(bad_drain == 0, "unset: golden rule over 1024 fact combinations");
	Check(bad_skip == 0, "=1: golden rule over 1024 fact combinations");
	Check(bad_verify == 0, "=verify drains as unset over 1024 fact combinations");
	std::printf("UnmapDrainPreciseTests: unset / =1 / =verify golden decisions checked\n");
}

// The =2 safety specification: every reader of the range is finished before the pages go, and no
// full drain is taken without a reason.
int SpecViolations(DecideFn decide) {
	int violations = 0;
	ForEachFacts([&](const Facts& f) {
		const auto d = decide(Mode::Precise, f);
		if (!f.active) {
			violations += d.full_drain || d.recorder_drain || d.staging_wait;
			return;
		}
		const bool must_drain = !f.valid || !f.gpu_thread || f.gpu_dirty || f.image_gpu_modified ||
		                        f.pending_publication || f.deferred_label || f.unchecked_reader;
		if (must_drain) {
			violations += !d.full_drain;
			return;
		}
		violations += d.full_drain; // precision: the reason of =2
		violations += f.recorder_overlap && !d.recorder_drain;
		violations += f.staging_overlap && !d.staging_wait;
		violations += (!f.recorder_overlap && d.recorder_drain) || (!f.staging_overlap && d.staging_wait);
	});
	return violations;
}

Decision MutantNoRecorder(Mode mode, const Facts& f) {
	auto d           = Decide(mode, f);
	d.recorder_drain = false;
	return d;
}
Decision MutantNoStaging(Mode mode, const Facts& f) {
	auto d         = Decide(mode, f);
	d.staging_wait = false;
	return d;
}
Decision MutantIgnoreLabel(Mode mode, const Facts& facts) {
	auto f           = facts;
	f.deferred_label = false;
	return Decide(mode, f);
}
Decision MutantIgnoreUnchecked(Mode mode, const Facts& facts) {
	auto f             = facts;
	f.unchecked_reader = false;
	return Decide(mode, f);
}
Decision MutantOverDrain(Mode mode, const Facts& f) {
	auto d = Decide(mode, f);
	if (d.Skipped() && (f.recorder_overlap || f.staging_overlap)) {
		d.full_drain = true;
	}
	return d;
}

void TestSpecAndMutations() {
	Check(SpecViolations(&Real) == 0, "=2 meets the safety specification");
	const struct {
		const char* name;
		DecideFn    fn;
	} mutants[] = {
	    {"no recorder drain", &MutantNoRecorder},
	    {"no staging wait", &MutantNoStaging},
	    {"deferred label ignored", &MutantIgnoreLabel},
	    {"unchecked readers ignored", &MutantIgnoreUnchecked},
	    {"full drain for a copy overlap", &MutantOverDrain},
	};
	for (const auto& mutant: mutants) {
		Check(SpecViolations(mutant.fn) > 0, std::string("specification catches mutation: ") + mutant.name);
	}
	std::printf("UnmapDrainPreciseTests: specification and %zu mutations checked\n", std::size(mutants));
}

// ---- models of the two readers ----

constexpr uint64_t PageSize = 0x10000;

// Guest pages: present (mapped) or not; an unmap and re-map gives the address another page's bytes.
class ModelMemory {
public:
	void Map(uint64_t page, uint8_t fill) {
		std::scoped_lock lock(m_mutex);
		m_pages[page] = std::vector<uint8_t>(PageSize, fill);
	}
	void Unmap(uint64_t page) {
		std::scoped_lock lock(m_mutex);
		m_pages.erase(page);
	}
	// As StagingCopier::Run / the recorder's hostCopy: an unreadable source reads as zeros.
	bool Read(uint64_t address, uint8_t* out, uint64_t size) {
		std::scoped_lock lock(m_mutex);
		const auto it = m_pages.find(address & ~(PageSize - 1));
		if (it == m_pages.end() || (address & (PageSize - 1)) + size > PageSize) {
			std::memset(out, 0, size);
			return false;
		}
		std::memcpy(out, it->second.data() + (address & (PageSize - 1)), size);
		return true;
	}

private:
	std::mutex                              m_mutex;
	std::map<uint64_t, std::vector<uint8_t>> m_pages;
};

// StagingCopier's job tracking: the running job stays at the front until its bytes are copied;
// the worker starts only once opened (a late worker), and copies in slices.
class ModelCopier {
public:
	struct Range {
		uint64_t guest_address = 0;
		uint8_t* destination   = nullptr;
		uint64_t size          = 0;
	};
	struct Job {
		std::vector<Range> ranges;
		uint64_t           value = 0;
	};
	explicit ModelCopier(ModelMemory& memory): m_memory(memory) {
		m_worker = std::thread([this] { Worker(); });
	}
	~ModelCopier() {
		{
			std::scoped_lock lock(m_mutex);
			m_stopping = true;
			m_open     = true;
		}
		m_cv.notify_all();
		m_worker.join();
	}
	uint64_t Enqueue(std::vector<Range> ranges) {
		std::scoped_lock lock(m_mutex);
		m_jobs.push_back({std::move(ranges), ++m_enqueued});
		m_cv.notify_all();
		return m_enqueued;
	}
	uint64_t PendingOverlap(uint64_t address, uint64_t size) {
		std::scoped_lock lock(m_mutex);
		return NewestOverlappingJob(m_jobs, address, size);
	}
	void Open() {
		std::scoped_lock lock(m_mutex);
		m_open = true;
		m_cv.notify_all();
	}
	void WaitHost(uint64_t value) {
		Open(); // the worker gets to it eventually; the waiter waits
		std::unique_lock lock(m_mutex);
		m_cv.wait(lock, [&] { return m_completed >= value; });
	}
	uint64_t Completed() {
		std::scoped_lock lock(m_mutex);
		return m_completed;
	}
	bool Running() const { return m_running.load(); }
	void SetSliceDelay(std::chrono::microseconds delay) { m_slice_delay = delay; }

private:
	void Worker() {
		for (;;) {
			Job* job = nullptr;
			{
				std::unique_lock lock(m_mutex);
				m_cv.wait(lock, [&] { return m_stopping || (m_open && !m_jobs.empty()); });
				if (m_jobs.empty()) {
					return;
				}
				job = &m_jobs.front();
			}
			m_running = true;
			for (const auto& range: job->ranges) {
				for (uint64_t done = 0; done < range.size; done += 0x1000) {
					const auto bytes = std::min<uint64_t>(0x1000, range.size - done);
					(void)m_memory.Read(range.guest_address + done, range.destination + done, bytes);
					std::this_thread::sleep_for(m_slice_delay);
				}
			}
			m_running = false;
			std::scoped_lock lock(m_mutex);
			m_completed = job->value;
			m_jobs.pop_front();
			m_cv.notify_all();
		}
	}
	ModelMemory&              m_memory;
	std::mutex                m_mutex;
	std::condition_variable   m_cv;
	std::deque<Job>           m_jobs;
	uint64_t                  m_enqueued  = 0;
	uint64_t                  m_completed = 0;
	bool                      m_open      = false;
	bool                      m_stopping  = false;
	std::atomic<bool>         m_running {false};
	std::chrono::microseconds m_slice_delay {0};
	std::thread               m_worker;
};

// The unmap of one page under a decision function: facts from the models, the steps the decision
// names, then the page goes and the ring maps another page's bytes at its address.
void ModelUnmapStaging(DecideFn decide, ModelMemory& memory, ModelCopier& copier, uint64_t page,
                       uint64_t* waited_value) {
	auto       f       = ClearFacts();
	const auto value   = copier.PendingOverlap(page, PageSize);
	f.staging_overlap  = value != 0;
	const auto d       = decide(Mode::Precise, f);
	*waited_value      = 0;
	if (d.full_drain || d.staging_wait) {
		copier.WaitHost(value);
		*waited_value = value;
	}
	memory.Unmap(page);
	memory.Map(page, 0x5a); // recycled: another frame's bytes
}

bool StagingScenario(DecideFn decide, bool* waited_completed) {
	ModelMemory memory;
	ModelCopier copier(memory);
	constexpr uint64_t page = 0x41c2050000;
	memory.Map(page, 0xa5);
	std::vector<uint8_t> destination(PageSize, 0);
	const auto value = copier.Enqueue({{page, destination.data(), PageSize}});
	uint64_t   waited = 0;
	ModelUnmapStaging(decide, memory, copier, page, &waited);
	*waited_completed = waited == value && copier.Completed() >= value;
	copier.WaitHost(value);
	for (const auto byte: destination) {
		if (byte != 0xa5) {
			return false;
		}
	}
	return true;
}

void TestStagingModel() {
	bool completed = false;
	Check(StagingScenario(&Real, &completed), "staging model: the job copied the pre-unmap bytes");
	Check(completed, "staging model: the wait returned only after the job completed");
	Check(!StagingScenario(&MutantNoStaging, &completed), "staging model catches mutation: no staging wait");

	// A job over another page is not waited for.
	{
		ModelMemory memory;
		ModelCopier copier(memory);
		memory.Map(0x10000, 0x11);
		memory.Map(0x20000, 0x22);
		std::vector<uint8_t> destination(PageSize, 0);
		const auto value = copier.Enqueue({{0x20000, destination.data(), PageSize}});
		uint64_t   waited = 1;
		ModelUnmapStaging(&Real, memory, copier, 0x10000, &waited);
		Check(waited == 0 && copier.Completed() < value, "staging model: a job over another page is not waited for");
		copier.WaitHost(value);
		Check(destination[0] == 0x22 && destination[PageSize - 1] == 0x22, "staging model: that job still copies its page");
	}
	// A running job (popped by the old worker before it copied) is still found.
	{
		ModelMemory memory;
		ModelCopier copier(memory);
		copier.SetSliceDelay(std::chrono::microseconds(2000));
		memory.Map(0x30000, 0x33);
		std::vector<uint8_t> destination(PageSize, 0);
		const auto value = copier.Enqueue({{0x30000, destination.data(), PageSize}});
		copier.Open();
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
		while (!copier.Running() && std::chrono::steady_clock::now() < deadline) {
			std::this_thread::yield();
		}
		Check(copier.Running() && copier.PendingOverlap(0x30000, PageSize) == value,
		      "staging model: the running job is still pending for the overlap query");
		copier.WaitHost(value);
		Check(copier.PendingOverlap(0x30000, PageSize) == 0, "staging model: a completed job is not pending");
	}
	std::printf("UnmapDrainPreciseTests: staging model checked\n");
}

// The recorder: host copies encoded on the command processor, executed later in stream order by
// the recorder thread (only when kicked: a late recorder). BufferCache's deferred list beside it.
class ModelRecorder {
public:
	explicit ModelRecorder(ModelMemory& memory): m_memory(memory) {
		m_thread = std::thread([this] { Run(); });
	}
	~ModelRecorder() {
		{
			std::scoped_lock lock(m_mutex);
			m_stopping = true;
		}
		m_cv.notify_all();
		m_thread.join();
	}
	void EncodeCopy(uint8_t* destination, uint64_t source, uint64_t size) {
		std::scoped_lock lock(m_mutex);
		m_packets.push_back({destination, source, size, ++m_write});
		m_deferred.push_back({source, source + size, m_write});
	}
	// BufferCache::StreamCopyPendingOverlap: prune what the recorder consumed, then look.
	bool PendingOverlap(uint64_t address, uint64_t size) {
		std::scoped_lock lock(m_mutex);
		while (!m_deferred.empty() && m_deferred.front().position <= m_consumed) {
			m_deferred.pop_front();
		}
		return AnyCopyOverlaps(m_deferred.begin(), m_deferred.end(), address, size);
	}
	// CommandRecorder::Drain: everything encoded so far is executed when it returns.
	void Drain() {
		std::unique_lock lock(m_mutex);
		m_kick = m_write;
		m_cv.notify_all();
		m_cv.wait(lock, [&] { return m_consumed >= m_write; });
	}
	uint64_t ExecutedSequence() const { return m_executed_at.load(); }

	std::atomic<uint64_t> clock {0}; // ordering of events (copy executed, unmap returned)

private:
	struct Packet {
		uint8_t* destination;
		uint64_t source;
		uint64_t size;
		uint64_t position;
	};
	struct Deferred {
		uint64_t begin;
		uint64_t end;
		uint64_t position;
	};
	void Run() {
		std::unique_lock lock(m_mutex);
		for (;;) {
			m_cv.wait(lock, [&] { return m_stopping || m_kick > m_consumed; });
			if (m_kick <= m_consumed && m_stopping) {
				return;
			}
			while (!m_packets.empty() && m_packets.front().position <= m_kick) {
				const auto packet = m_packets.front();
				m_packets.pop_front();
				lock.unlock();
				(void)m_memory.Read(packet.source, packet.destination, packet.size);
				m_executed_at = ++clock;
				lock.lock();
				m_consumed = packet.position;
			}
			m_cv.notify_all();
		}
	}
	ModelMemory&            m_memory;
	std::mutex              m_mutex;
	std::condition_variable m_cv;
	std::deque<Packet>      m_packets;
	std::deque<Deferred>    m_deferred;
	uint64_t                m_write    = 0;
	uint64_t                m_consumed = 0;
	uint64_t                m_kick     = 0;
	bool                    m_stopping = false;
	std::atomic<uint64_t>   m_executed_at {0};
	std::thread             m_thread;
};

bool RecorderScenario(DecideFn decide, bool* ran_before_return) {
	ModelMemory   memory;
	ModelRecorder recorder(memory);
	constexpr uint64_t page = 0x414b5d0000;
	memory.Map(page, 0xa5);
	std::vector<uint8_t> destination(0x200, 0);
	recorder.EncodeCopy(destination.data(), page + 0x100, destination.size());
	// The unmap callback.
	auto f             = ClearFacts();
	f.recorder_overlap = recorder.PendingOverlap(page, PageSize);
	const auto d       = decide(Mode::Precise, f);
	if (d.full_drain || d.recorder_drain) {
		recorder.Drain();
	}
	const auto returned = ++recorder.clock;
	memory.Unmap(page);
	memory.Map(page, 0x5a);
	recorder.Drain(); // the recorder reaches the copy eventually
	*ran_before_return = recorder.ExecutedSequence() != 0 && recorder.ExecutedSequence() < returned;
	for (const auto byte: destination) {
		if (byte != 0xa5) {
			return false;
		}
	}
	return true;
}

void TestRecorderModel() {
	bool before = false;
	Check(RecorderScenario(&Real, &before), "recorder model: the copy read the pre-unmap bytes");
	Check(before, "recorder model: the pending copy ran before the unmap callback returned");
	Check(!RecorderScenario(&MutantNoRecorder, &before), "recorder model catches mutation: no recorder drain");
	// A copy of another page is not drained for.
	{
		ModelMemory   memory;
		ModelRecorder recorder(memory);
		memory.Map(0x10000, 0x11);
		std::vector<uint8_t> destination(0x10, 0);
		recorder.EncodeCopy(destination.data(), 0x10000, destination.size());
		Check(!recorder.PendingOverlap(0x20000, PageSize), "recorder model: a copy of another page does not overlap");
		Check(!recorder.PendingOverlap(0x10010, 0x10) && recorder.PendingOverlap(0x1000f, 0x10),
		      "recorder model: touching copy does not overlap, one byte does");
		recorder.Drain();
		Check(!recorder.PendingOverlap(0x10000, PageSize), "recorder model: an executed copy is pruned");
	}
	std::printf("UnmapDrainPreciseTests: recorder model checked\n");
}

// ---- =verify ----

void TestVerifyCounts() {
	std::mt19937_64 random(0x5eedu);
	Counts          precise_counts;  // =2 counting its decisions
	Counts          verify_counts;   // =verify counting the =2 decision it evaluated
	uint64_t        expect_skippable = 0, expect_recorder = 0, expect_staging = 0, expect_drained = 0;
	uint64_t        expect_by[static_cast<int>(Reason::Count)] {};
	uint64_t        expect_inactive = 0, verify_drains = 0;
	for (int i = 0; i < 2000; i++) {
		const auto bits = random();
		Facts      f;
		f.active              = (bits % 16u) != 0;
		f.valid               = ((bits >> 4u) % 32u) != 0;
		f.gpu_thread          = ((bits >> 9u) % 32u) != 0;
		f.gpu_dirty           = ((bits >> 14u) % 4u) == 0;
		f.image_gpu_modified  = ((bits >> 16u) % 8u) == 0;
		f.pending_publication = ((bits >> 19u) % 16u) == 0;
		f.deferred_label      = ((bits >> 23u) % 16u) == 0;
		f.unchecked_reader    = ((bits >> 27u) % 32u) == 0;
		f.recorder_overlap    = ((bits >> 32u) % 4u) == 0;
		f.staging_overlap     = ((bits >> 34u) % 4u) == 0;
		const auto precise    = Decide(Mode::Precise, f);
		Count(precise_counts, precise);
		const auto taken = Decide(Mode::Verify, f);
		verify_drains += taken.full_drain ? 1 : 0;
		Count(verify_counts, Decide(Mode::Precise, f));
		// The expectation from the facts alone, written out.
		if (!f.active) {
			expect_inactive++;
			continue;
		}
		Reason first = Reason::Clear;
		if (!f.valid) {
			first = Reason::Invalid;
		} else if (f.gpu_dirty) {
			first = Reason::GpuDirty;
		} else if (f.image_gpu_modified) {
			first = Reason::ImageGpuModified;
		} else if (f.pending_publication) {
			first = Reason::PendingPublication;
		} else if (f.deferred_label) {
			first = Reason::DeferredLabel;
		} else if (!f.gpu_thread) {
			first = Reason::NotGpuThread;
		} else if (f.unchecked_reader) {
			first = Reason::UncheckedReader;
		}
		if (first != Reason::Clear) {
			expect_drained++;
			expect_by[static_cast<int>(first)]++;
		} else {
			expect_skippable++;
			expect_recorder += f.recorder_overlap ? 1 : 0;
			expect_staging += f.staging_overlap ? 1 : 0;
		}
	}
	const auto same = [](const Counts& a, const Counts& b) {
		bool equal = a.unmaps == b.unmaps && a.skippable == b.skippable && a.recorder == b.recorder &&
		             a.staging == b.staging && a.drained == b.drained && a.inactive == b.inactive;
		for (int r = 0; r < static_cast<int>(Reason::Count); r++) {
			equal = equal && a.by_reason[r] == b.by_reason[r];
		}
		return equal;
	};
	Check(same(precise_counts, verify_counts), "=verify counts equal the =2 counts (2,000 seeded cases)");
	bool by_ok = true;
	for (int r = 0; r < static_cast<int>(Reason::Count); r++) {
		by_ok = by_ok && precise_counts.by_reason[r] == expect_by[r];
	}
	Check(precise_counts.skippable == expect_skippable && precise_counts.recorder == expect_recorder &&
	          precise_counts.staging == expect_staging && precise_counts.drained == expect_drained &&
	          precise_counts.inactive == expect_inactive && by_ok,
	      "=2 counts equal the decisions written out from the facts");
	Check(precise_counts.unmaps == 2000 - expect_inactive && verify_drains == precise_counts.unmaps,
	      "=verify took the full drain at every unmap with an active scheduler");
	Check(precise_counts.skippable > 100 && precise_counts.recorder > 10 && precise_counts.staging > 10 &&
	          precise_counts.drained > 100,
	      "the seeded cases reach every branch");

	// Verdicts: readers the decision covers are fine; uncovered readers after the decision are
	// misses, while deciding are raced.
	std::mt19937_64 rng(42);
	Counts          c;
	uint64_t        injected_misses = 0, injected_raced = 0;
	for (int i = 0; i < 2000; i++) {
		auto f             = ClearFacts();
		f.gpu_dirty        = rng() % 5u == 0;
		f.recorder_overlap = rng() % 3u == 0;
		f.staging_overlap  = rng() % 3u == 0;
		const auto d       = Decide(Mode::Precise, f);
		Observed   o;
		// A real reader the facts saw: the drain finishes it after the decision.
		o.recorder_decided = f.recorder_overlap ? 1 : 0;
		o.staging_decided  = f.staging_overlap ? 1 : 0;
		const auto kind    = rng() % 20u;
		if (kind == 0 && !d.full_drain && !f.recorder_overlap) {
			o.recorder_decided = 1; // a reader the overlap query missed
			injected_misses++;
		} else if (kind == 1 && !d.full_drain && !f.staging_overlap) {
			o.staging_deciding = 1; // a reader that ran while deciding
			injected_raced++;
		}
		Count(c, d);
		(void)CountVerify(c, d, o);
	}
	Check(c.missed == injected_misses && c.raced == injected_raced && injected_misses > 0 && injected_raced > 0,
	      "=verify: misses and raced readers are exactly the injected ones");
	std::printf("UnmapDrainPreciseTests: =verify counts checked (%llu skippable, %llu misses injected)\n",
	            static_cast<unsigned long long>(precise_counts.skippable),
	            static_cast<unsigned long long>(injected_misses));
}

void TestWatch() {
	NoteGuestRead(Reader::Recorder, 0x1000, 0x10); // nothing watched: nothing counted
	{
		VerifyWatch watch(0x10000, 0x10000);
		NoteGuestRead(Reader::Recorder, 0x1fff0, 0x20); // deciding, overlaps
		NoteGuestRead(Reader::Staging, 0x20000, 0x10);  // touching: not counted
		watch.Decided();
		NoteGuestRead(Reader::Staging, 0x10000, 0x1); // decided
		NoteGuestRead(Reader::Staging, 0x18000, 0x10);
		NoteGuestRead(Reader::Recorder, 0x0, 0x10000); // touching from below
		const auto o = watch.Finish();
		Check(o.recorder_deciding == 1 && o.staging_deciding == 0 && o.recorder_decided == 0 &&
		          o.staging_decided == 2,
		      "watch: readers split at the decision, touching ranges not counted");
		NoteGuestRead(Reader::Staging, 0x10000, 0x10); // after Finish
		const auto again = watch.Finish();
		Check(again.staging_decided == 2, "watch: nothing counted after the drain");
	}
	{
		VerifyWatch watch(0x50000, 0x10000);
		watch.Decided();
		const auto o = watch.Finish();
		Check(o.recorder_deciding == 0 && o.staging_decided == 0, "watch: a new watch starts at zero");
	}
	Check(g_watch.phase.load() == 0, "watch: off after its scope");

	Decision skip;
	skip.reason = Reason::Clear;
	Decision recorder = skip;
	recorder.recorder_drain = true;
	Decision drain;
	drain.full_drain = true;
	drain.reason     = Reason::GpuDirty;
	Observed none, rec_after, stag_after, rec_while;
	rec_after.recorder_decided = 1;
	stag_after.staging_decided = 1;
	rec_while.recorder_deciding = 1;
	Check(Judge(skip, none) == Verdict::Clean, "judge: no reader is clean");
	Check(Judge(skip, rec_after) == Verdict::Missed, "judge: an uncovered recorder copy after deciding is a miss");
	Check(Judge(recorder, rec_after) == Verdict::Covered, "judge: a recorder drain covers the copy");
	Check(Judge(recorder, stag_after) == Verdict::Missed, "judge: a recorder drain does not cover a staging job");
	Check(Judge(skip, rec_while) == Verdict::Raced, "judge: an uncovered copy while deciding is raced");
	Check(Judge(drain, rec_after) == Verdict::Covered && Judge(drain, stag_after) == Verdict::Covered,
	      "judge: the full drain covers every reader");
	std::printf("UnmapDrainPreciseTests: =verify watch and verdicts checked\n");
}

void TestFormatLine() {
	Counts c;
	auto   f = ClearFacts();
	Count(c, Decide(Mode::Precise, f));
	f.recorder_overlap = true;
	Count(c, Decide(Mode::Precise, f));
	f.gpu_dirty = true;
	Count(c, Decide(Mode::Precise, f));
	c.drain_ns = 2'500'000;
	char line[768];
	const int n = FormatLine(line, sizeof(line), "10s", Mode::Precise, c);
	const std::string text(line);
	Check(n > 0 && text.rfind("UnmapDrain 10s (=2): 3 unmaps, 2 skippable, 1 recorder-overlap, 0 staging-overlap, 1 drained (dirty 1",
	                          0) == 0,
	      "line: " + text);
	Check(text.find("drain 2.50") != std::string::npos && text.find("verify") == std::string::npos,
	      "=2 line has the drain ms and no verify part");
	Counts u;
	u.unreadable[static_cast<int>(Unreadable::Recorder)] = 1;
	u.unreadable[static_cast<int>(Unreadable::Staging)]  = 2;
	u.unreadable[static_cast<int>(Unreadable::Upload)]   = 3;
	FormatLine(line, sizeof(line), "10s", Mode::Precise, u);
	Check(std::string(line).find("; unreadable recorder 1 staging 2 upload 3") != std::string::npos,
	      std::string("unreadable part: ") + line);
	const auto before = g_unreadable[static_cast<int>(Unreadable::Upload)].load();
	NoteUnreadable(Unreadable::Upload);
	Check(g_unreadable[static_cast<int>(Unreadable::Upload)].load() == before + 1, "unreadable counter counts");
	Observed miss;
	miss.recorder_decided = 1;
	Decision skip;
	skip.reason = Reason::Clear;
	(void)CountVerify(c, skip, miss);
	FormatLine(line, sizeof(line), "total", Mode::Verify, c);
	Check(std::string(line).find("verify: needed recorder 1 staging 0, missed 1, raced 0") != std::string::npos,
	      std::string("verify line: ") + line);
	char tiny[16];
	FormatLine(tiny, sizeof(tiny), "10s", Mode::Verify, c);
	Check(std::strlen(tiny) == sizeof(tiny) - 1, "a short buffer is cut, not overrun");
	std::printf("UnmapDrainPreciseTests: line format checked\n");
}

// ---- hosted unregister order (KYTY_UNMAP_GPU_FIRST) ----

namespace H = Common::HostedRanges;

Common::ReaderSlots<128> g_slots;
std::shared_mutex        g_mutex;
struct Shared: Common::ReaderSlots<128>::Shared {
	Shared(): Common::ReaderSlots<128>::Shared(g_slots, g_mutex) {}
};
struct Exclusive: Common::ReaderSlots<128>::Exclusive {
	Exclusive(): Common::ReaderSlots<128>::Exclusive(g_slots, g_mutex) {}
};

// Hosted::Read: every byte of the span must be registered (alias or not); false otherwise.
bool HostedSpanRegistered(const H::Map& ranges, uint64_t address, uint64_t size) {
	const Shared lock;
	auto         at = address;
	while (at < address + size) {
		auto it = ranges.upper_bound(at);
		if (it == ranges.begin()) {
			return false;
		}
		--it;
		if (at - it->first >= it->second.size) {
			return false;
		}
		at = it->first + it->second.size;
	}
	return true;
}

// The GPU thread: runs ops (a BDA pass uploading the page's CPU-dirty bytes, an image refresh over
// several pages) on the ranges the renderer has mapped, and between two ops the unmap command it
// was sent (SendCommandSync). An op that finds a renderer-mapped span unregistered is what read the
// guest view (re-entering the tracker) or ended the emulator (image backing read).
struct GpuThreadModel {
	H::Map&                 ranges;
	std::mutex              mutex;
	std::condition_variable cv;
	std::map<uint64_t, bool> renderer_mapped; // page -> mapped in m_mapped_ranges
	bool                    command      = false;
	uint64_t                command_page = 0;
	bool                    done         = false;
	bool                    stop         = false;
	uint64_t                ops          = 0;
	std::atomic<uint64_t>   failed_reads {0};
	std::atomic<uint64_t>   reads {0};
	std::thread             thread;

	explicit GpuThreadModel(H::Map& r): ranges(r) {
		thread = std::thread([this] { Run(); });
	}
	~GpuThreadModel() {
		{
			std::scoped_lock lock(mutex);
			stop = true;
		}
		cv.notify_all();
		thread.join();
	}
	void Run() {
		std::unique_lock lock(mutex);
		while (!stop) {
			// One op: the image spans three pages, the upload the middle one.
			std::vector<uint64_t> pages;
			for (const auto& [page, mapped]: renderer_mapped) {
				if (mapped) {
					pages.push_back(page);
				}
			}
			lock.unlock();
			for (const auto page: pages) {
				reads++;
				if (!HostedSpanRegistered(ranges, page, PageSize)) {
					failed_reads++;
				}
			}
			lock.lock();
			ops++;
			cv.notify_all();
			if (command) {
				renderer_mapped[command_page] = false; // RenderContext::UnmapMemory
				command                       = false;
				done                          = true;
				cv.notify_all();
			}
			cv.wait_for(lock, std::chrono::microseconds(50));
		}
	}
	// SendCommandSync from the guest thread. The GPU thread is in the middle of its work when the
	// command arrives: one whole op that starts after this call runs before it takes the command.
	void SendUnmap(uint64_t page) {
		std::unique_lock lock(mutex);
		const auto       seen = ops;
		cv.wait(lock, [&] { return ops >= seen + 2; });
		command      = true;
		command_page = page;
		done         = false;
		cv.wait(lock, [&] { return done; });
	}
	void WaitOps(uint64_t count) {
		std::unique_lock lock(mutex);
		const auto       target = ops + count;
		cv.wait(lock, [&] { return ops >= target; });
	}
	void MapPage(uint64_t page) {
		std::scoped_lock lock(mutex);
		renderer_mapped[page] = true;
	}
};

uint64_t RecycleRun(bool gpu_first, int cycles) {
	H::Map                ranges;
	std::atomic<uint64_t> generation {1};
	constexpr uint64_t    base = 0x41f97f0000;
	const auto*           alias = reinterpret_cast<const uint8_t*>(uintptr_t {0x7000000000});
	H::Pieces             removed;
	for (uint64_t page = base; page < base + 3 * PageSize; page += PageSize) {
		H::Register<Exclusive>(ranges, generation, page, PageSize, 0x33, alias, removed);
	}
	GpuThreadModel gpu(ranges);
	for (uint64_t page = base; page < base + 3 * PageSize; page += PageSize) {
		gpu.MapPage(page);
	}
	gpu.WaitOps(2);
	const uint64_t page = base + PageSize; // the ring page in the middle of the image
	for (int i = 0; i < cycles; i++) {
		removed.clear();
		// unregister_memory(page) as kernel/memory.cpp HostedUnregister does it.
		if (gpu_first) {
			(void)H::UnregisterGpuFirst<Shared, Exclusive>(
			    ranges, generation, page, PageSize,
			    [&](uint64_t start, uint64_t) { gpu.SendUnmap(start); }, removed);
		} else {
			(void)H::Unregister<Exclusive>(ranges, generation, page, PageSize, removed);
			for (const auto& [start, bytes]: removed) {
				(void)bytes;
				gpu.SendUnmap(start);
			}
		}
		// The host decommits, commits and re-maps the page, then reports it again.
		removed.clear();
		H::Register<Exclusive>(ranges, generation, page, PageSize, 0x33, alias, removed);
		gpu.MapPage(page);
		gpu.WaitOps(1);
	}
	gpu.WaitOps(2);
	return gpu.failed_reads.load();
}

void TestGpuFirstOrder() {
	H::Map                ranges;
	std::atomic<uint64_t> generation {1};
	H::Pieces             removed;
	const auto*           alias = reinterpret_cast<const uint8_t*>(uintptr_t {0x7000000000});
	H::Register<Exclusive>(ranges, generation, 0x10000, 0x10000, 0x33, alias, removed);
	H::Register<Exclusive>(ranges, generation, 0x20000, 0x30000, 0x33, alias, removed);
	H::Pieces inside;
	H::Inside(ranges, 0x18000, 0x20000, inside);
	Check(inside.size() == 2 && inside[0] == std::make_pair(uint64_t {0x18000}, uint64_t {0x8000}) &&
	          inside[1] == std::make_pair(uint64_t {0x20000}, uint64_t {0x18000}),
	      "Inside: the registered parts in the range, clipped");
	Check(ranges.size() == 2, "Inside changes nothing");
	// The GPU side sees every part while it is still registered, then the cut is Unregister's.
	H::Pieces seen_registered;
	removed.clear();
	const bool any = H::UnregisterGpuFirst<Shared, Exclusive>(
	    ranges, generation, 0x18000, 0x20000,
	    [&](uint64_t start, uint64_t bytes) {
		    Check(HostedSpanRegistered(ranges, start, bytes), "GPU side runs while the part is registered");
		    seen_registered.emplace_back(start, bytes);
	    },
	    removed);
	Check(any && seen_registered == inside && removed == inside, "the cut removed what the GPU side let go");
	Check(!HostedSpanRegistered(ranges, 0x18000, 0x1000) && HostedSpanRegistered(ranges, 0x10000, 0x8000) &&
	          HostedSpanRegistered(ranges, 0x38000, 0x18000),
	      "the outer parts stay registered");

	// KYTY_UNMAP_JOIN: one renderer unmap per contiguous span.
	{
		using P = std::pair<uint64_t, uint64_t>;
		Check(H::JoinContiguous({}).empty(), "join: nothing");
		Check(H::JoinContiguous({{0x10000, 0x10000}}) == H::Pieces {P {0x10000, 0x10000}}, "join: one piece");
		Check(H::JoinContiguous({{0x10000, 0x10000}, {0x20000, 0x10000}, {0x30000, 0x8000}}) ==
		          H::Pieces {P {0x10000, 0x28000}},
		      "join: adjacent pieces become one span");
		Check(H::JoinContiguous({{0x10000, 0x10000}, {0x28000, 0x8000}, {0x30000, 0x10000}}) ==
		          H::Pieces({P {0x10000, 0x10000}, P {0x28000, 0x18000}}),
		      "join: a gap keeps two spans");
		H::Map                ring;
		std::atomic<uint64_t> gen {1};
		H::Pieces             cut;
		for (uint64_t page = 0; page < 8; page++) {
			H::Register<Exclusive>(ring, gen, 0x41c2000000 + page * 0x10000, 0x10000, 0x33, alias, cut);
		}
		H::Register<Exclusive>(ring, gen, 0x41c2090000, 0x10000, 0x33, alias, cut); // after a gap
		uint64_t calls_joined = 0, calls_split = 0, bytes_joined = 0;
		H::Map   copy = ring;
		cut.clear();
		(void)H::UnregisterGpuFirst<Shared, Exclusive>(
		    ring, gen, 0x41c2000000, 0xa0000,
		    [&](uint64_t, uint64_t bytes) {
			    calls_joined++;
			    bytes_joined += bytes;
		    },
		    cut, true);
		Check(calls_joined == 2 && bytes_joined == 0x90000 && cut.size() == 9 && ring.empty(),
		      "join: a coalesced unmap of 8 + 1 ring pages is 2 renderer unmaps, the cut removes all 9");
		cut.clear();
		(void)H::UnregisterGpuFirst<Shared, Exclusive>(
		    copy, gen, 0x41c2000000, 0xa0000, [&](uint64_t, uint64_t) { calls_split++; }, cut, false);
		Check(calls_split == 9, "no join: one renderer unmap per registered range");
	}
	// KYTY_UNMAP_JOIN alias swap: the outer part of a cut, registered again with its new alias.
	{
		H::Map                outer;
		std::atomic<uint64_t> gen {1};
		H::Pieces             cut;
		const auto*           old_alias = reinterpret_cast<const uint8_t*>(uintptr_t {0x7100000000});
		const auto*           new_alias = reinterpret_cast<const uint8_t*>(uintptr_t {0x7200000000});
		H::Register<Exclusive>(outer, gen, 0x100000, 0x30000, 0x33, old_alias, cut);
		cut.clear();
		(void)H::Unregister<Exclusive>(outer, gen, 0x110000, 0x10000, cut); // the middle page goes
		Check(outer.size() == 2 && outer[0x100000].alias == nullptr && outer[0x120000].alias == nullptr,
		      "swap: the outer parts stay registered without an alias");
		const auto before = gen.load();
		Check(!H::SwapAlias<Exclusive>(outer, gen, 0x100000, 0x10000, 0x31, new_alias), "swap: other flags are a real registration");
		Check(!H::SwapAlias<Exclusive>(outer, gen, 0x100000, 0x8000, 0x33, new_alias), "swap: another size is a real registration");
		Check(!H::SwapAlias<Exclusive>(outer, gen, 0x100000, 0x10000, 0x33, nullptr), "swap: no alias given");
		Check(gen.load() == before, "swap: refused swaps change nothing");
		Check(H::SwapAlias<Exclusive>(outer, gen, 0x100000, 0x10000, 0x33, new_alias) &&
		          outer[0x100000].alias == new_alias && gen.load() > before,
		      "swap: the outer part takes its new alias, the generation moves");
		Check(!H::SwapAlias<Exclusive>(outer, gen, 0x100000, 0x10000, 0x33, old_alias),
		      "swap: a range that has an alias is a real registration (other pages)");
	}

	// The recycled ring page under a GPU thread that reads it until its unmap command runs.
	const auto cut_first = RecycleRun(false, 40);
	const auto gpu_first = RecycleRun(true, 40);
	Check(cut_first > 0, "cut first: the GPU thread found its mapped page unregistered (reproduces the re-entry / image exit)");
	Check(gpu_first == 0, "GPU first: no GPU-thread read of a mapped page ever finds it unregistered");
	std::printf("UnmapDrainPreciseTests: hosted unregister order checked (cut first: %llu failed reads, GPU first: %llu)\n",
	            static_cast<unsigned long long>(cut_first), static_cast<unsigned long long>(gpu_first));
}

// ---- host copies racing an unmap (KYTY_UNMAP_SAFE_READS, kernel/guestReadNoFault.h) ----

namespace R = Common::GuestReadNoFault;

constexpr uint64_t HostPage = 0x4000;

struct GuestView {
	uint8_t* base  = nullptr; // host view of guest page 0 of the window
	uint64_t pages = 0;
	uint64_t guest = 0; // guest address of the first page
	GuestView(uint64_t guest_base, uint64_t count): pages(count), guest(guest_base) {
		base = static_cast<uint8_t*>(
		    mmap(nullptr, count * HostPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0));
	}
	~GuestView() { munmap(base, pages * HostPage); }
	const uint8_t* At(uint64_t address) const { return base + (address - guest); }
	void Fill(uint64_t page, uint8_t value) const { std::memset(base + page * HostPage, value, HostPage); }
	void Close(uint64_t page) const { mprotect(base + page * HostPage, HostPage, PROT_NONE); }
	void Open(uint64_t page) const { mprotect(base + page * HostPage, HostPage, PROT_READ | PROT_WRITE); }
};

bool AllBytes(const uint8_t* bytes, uint64_t size, uint8_t value) {
	for (uint64_t i = 0; i < size; i++) {
		if (bytes[i] != value) {
			return false;
		}
	}
	return true;
}

void TestSafeReads() {
	{
		GuestView view(0x40006b0000, 4);
		for (uint64_t page = 0; page < 4; page++) {
			view.Fill(page, static_cast<uint8_t>(0x10 + page));
		}
		std::vector<uint8_t> out(4 * HostPage, 0xee);
		Check(R::CopyNoFault(out.data(), view.base, out.size()) && AllBytes(out.data() + 2 * HostPage, HostPage, 0x12),
		      "no-fault copy of readable pages");
		view.Close(1); // decommitted: the page between the guest's unmap and re-map
		munmap(view.base + 3 * HostPage, HostPage); // and a page with no mapping at all
		std::fill(out.begin(), out.end(), 0xee);
		const bool all = R::CopyNoFault(out.data() + 0x100, view.base + 0x100, out.size() - 0x200);
		Check(!all, "no-fault copy reports the unreadable pages");
		Check(AllBytes(out.data() + 0x100, HostPage - 0x100, 0x10) && AllBytes(out.data() + HostPage, HostPage, 0) &&
		          AllBytes(out.data() + 2 * HostPage, HostPage, 0x12) && AllBytes(out.data() + 3 * HostPage, HostPage - 0x100, 0),
		      "readable pages copied, unreadable ones read as zero (no SIGBUS)");
		Check(out[0] == 0xee && out[out.size() - 1] == 0xee, "nothing written outside the copy");
		view.Open(1);
		mmap(view.base + 3 * HostPage, HostPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
	}
	// The hosted map: registered with an alias (alias bytes), registered without one and a gap (guest
	// view, which may be closed).
	{
		constexpr uint64_t guest = 0x40006b0000;
		GuestView          view(guest, 4);
		std::vector<uint8_t> alias(HostPage, 0xa1);
		view.Fill(0, 0x01);
		view.Fill(1, 0x02);
		view.Fill(2, 0x03);
		view.Fill(3, 0x04);
		H::Map                ranges;
		std::atomic<uint64_t> generation {1};
		H::Pieces             removed;
		H::Register<Exclusive>(ranges, generation, guest, HostPage, 0x33, alias.data(), removed);
		H::Register<Exclusive>(ranges, generation, guest + HostPage, HostPage, 0x33, nullptr, removed);
		// guest + 2 pages, + 3 pages: not registered (the ring page the guest unmapped, module memory)
		const auto viewer = [&](uint64_t address) { return view.At(address); };
		std::vector<uint8_t> out(4 * HostPage, 0xee);
		bool all = false;
		{
			const Shared lock;
			all = R::CopyUnlocked(ranges, guest, out.size(), out.data(), viewer);
		}
		Check(all && AllBytes(out.data(), HostPage, 0xa1) && AllBytes(out.data() + HostPage, HostPage, 0x02) &&
		          AllBytes(out.data() + 2 * HostPage, HostPage, 0x03) && AllBytes(out.data() + 3 * HostPage, HostPage, 0x04),
		      "hosted copy: alias, alias-less view and unregistered view bytes");
		view.Close(2);
		view.Close(1);
		view.Close(0); // the alias is read, never the view of a registered page with an alias
		{
			const Shared lock;
			all = R::CopyUnlocked(ranges, guest + 0x80, out.size() - 0x100, out.data(), viewer);
		}
		Check(!all && AllBytes(out.data(), HostPage - 0x80, 0xa1) && AllBytes(out.data() + HostPage - 0x80, 2 * HostPage, 0) &&
		          AllBytes(out.data() + 3 * HostPage - 0x80, HostPage - 0x80, 0x04),
		      "hosted copy: closed view pages read as zero, the alias still read");
	}
	// The race: the guest thread unmaps and re-maps a ring page (closes and reopens its view, new
	// bytes) while a Kyty thread uploads the buffer over it. Every copy completes, and each page
	// reads either whole new bytes, whole old bytes or zeros: never a crash.
	{
		constexpr uint64_t guest = 0x41c2050000;
		GuestView          view(guest, 2);
		view.Fill(0, 0x55);
		view.Fill(1, 0x66);
		H::Map                ranges; // unregistered: the guest view only
		std::atomic<bool>     stop {false};
		std::atomic<uint64_t> cycles {0};
		std::thread           guest_thread([&] {
			uint8_t value = 0x66;
			while (!stop.load()) {
				view.Close(1);
				std::this_thread::yield();
				view.Open(1);
				value = value == 0x66 ? 0x77 : 0x66;
				view.Fill(1, value);
				cycles++;
			}
		});
		std::vector<uint8_t> out(2 * HostPage);
		uint64_t copies = 0, zeroed = 0, torn_first = 0;
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
		while (std::chrono::steady_clock::now() < deadline || cycles.load() < 50) {
			bool all = false;
			{
				const Shared lock;
				all = R::CopyUnlocked(ranges, guest, out.size(), out.data(),
				                      [&](uint64_t address) { return view.At(address); });
			}
			copies++;
			zeroed += all ? 0 : 1;
			torn_first += AllBytes(out.data(), HostPage, 0x55) ? 0 : 1;
		}
		stop = true;
		guest_thread.join();
		Check(copies > 100 && torn_first == 0, "racing copies complete and never touch the steady page");
		std::printf("UnmapDrainPreciseTests: %llu copies raced %llu unmap/re-map cycles, %llu read zeros, 0 faults\n",
		            static_cast<unsigned long long>(copies), static_cast<unsigned long long>(cycles.load()),
		            static_cast<unsigned long long>(zeroed));
	}
	// The old path (a plain copy of the guest view, GuestReadCopy's fallback) dies on the same page:
	// the safe read is what keeps the process alive (mutation: no safe read).
	{
		GuestView view(0x40006b0000, 1);
		view.Close(0);
		std::fflush(stdout);
		const pid_t pid = fork();
		if (pid == 0) {
			signal(SIGBUS, SIG_DFL);
			signal(SIGSEGV, SIG_DFL);
			const volatile uint8_t* page = view.base;
			_exit(page[0] == 0x7f ? 2 : 0); // a load of the closed page
		}
		int status = 0;
		waitpid(pid, &status, 0);
		Check(WIFSIGNALED(status) && (WTERMSIG(status) == SIGBUS || WTERMSIG(status) == SIGSEGV),
		      "mutation: a plain copy of the closed page faults (SIGBUS / SIGSEGV)");
		std::vector<uint8_t> out(64, 0xee);
		Check(!R::CopyNoFault(out.data(), view.base, out.size()) && AllBytes(out.data(), out.size(), 0),
		      "the safe read of the same page reads zeros");
		view.Open(0);
	}
	std::printf("UnmapDrainPreciseTests: safe reads checked\n");
}

} // namespace

int main() {
	TestParse();
	TestOverlaps();
	TestEachFactAlone();
	TestGoldenUnsetAndSkip();
	TestSpecAndMutations();
	TestStagingModel();
	TestRecorderModel();
	TestVerifyCounts();
	TestWatch();
	TestFormatLine();
	TestGpuFirstOrder();
	TestSafeReads();
	if (g_failures != 0) {
		std::printf("UnmapDrainPreciseTests: %d of %d checks failed\n", g_failures, g_checks);
		return 1;
	}
	std::printf("UnmapDrainPreciseTests: all %d checks passed\n", g_checks);
	return 0;
}
