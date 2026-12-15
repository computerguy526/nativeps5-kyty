// SPDX-License-Identifier: GPL-2.0-only
// Keel stall supervisor (keelstall design H1 + H7): turns a silent freeze into a named one.
//
//   KEEL_STALL_WATCH   0 off | 1 watch, report and say (never changes guest execution; default) | 2 = 1 (+ give-ups of their own words)
//   KEEL_STALL_WATCH_S seconds without a flip before the first verdict (default 8)
//   KEEL_STALL_WORK_S  seconds without any build/prepare progress before a build wait is called stuck (default 30)
//   KEEL_STALL_REPORT  path of the report (default: stall.txt beside the exit-reason file)
//   NPS5_STALL_INJECT  <site>:<after_flips>[:<ms>] test rig (label, labellate, prepare, build, eop, flipslot); honoured only with
//                      NPS5_STALL_INJECT_OK=1 (a test word no preset carries) and never with NPS5_RELEASE=1 (the release bundle)
//
// Three parts, all here so that the psm sources (also built without keel_diag) and the Keel CP can use them:
//   - the wait registry: a fixed table of 64 slots, lock-free. With the word off a Scope costs one relaxed load. Taking a slot is
//     one CAS and a few relaxed stores, leaving it one add and one store. No lock, no allocation; a full table is counted, not waited.
//   - the decision model (Model::Step): pure, a fake clock in the tests.
//   - the injection plan (Inject): which site misbehaves once, after how many flips.
// The monitor thread, the report and the message sink are in src/keel/diag/stall.cpp (keel_diag).
#ifndef KEEL_STALL_H_
#define KEEL_STALL_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mach/mach_time.h>
#include <pthread.h>
#include <unistd.h>

namespace Keel::Stall {

// ---------------------------------------------------------------------------------------------------------------------------------
// Sites: who waits.
enum class Site : uint32_t {
	None = 0,
	GpuTick,   // psm Sync::Wait (a = tick, b = WaitReason)
	Priority,  // psm priority operations: the runner runs one (a = tick), or a thread waits for them (WaitPriorityOperations)
	Drain,     // psm PopOperations waiting for the priority operations of a pending operation's tick
	Label,     // Keel CP WAIT_REG_MEM suspended (a = address, b = reference)
	LabelKyty, // Kyty CP WAIT_REG_MEM suspended (a = address, b = reference)
	Park,      // Keel scheduler: every queue blocked, the recorder sleeps (a = 0)
	FrameDone, // Keel scheduler: the game thread waits for its frame's prefix
	FlipSlot,  // flip queue full: waiting for a slot (a = handle, b = tries)
	Prepare,   // the first draw waits for the prepare (psm_cache_prepare WaitPrepared)
	Build,     // a draw or dispatch waits for a pipeline / kernel / shader build (a = key)
	Staging,   // upload staging full: waits for the oldest upload's command buffer
	Count
};

[[nodiscard]] constexpr const char* SiteName(Site s) noexcept {
	switch (s) {
		case Site::None: return "none";
		case Site::GpuTick: return "gpu-tick";
		case Site::Priority: return "priority";
		case Site::Drain: return "drain";
		case Site::Label: return "label";
		case Site::LabelKyty: return "label-kyty";
		case Site::Park: return "park";
		case Site::FrameDone: return "frame-done";
		case Site::FlipSlot: return "flip-slot";
		case Site::Prepare: return "prepare";
		case Site::Build: return "build";
		case Site::Staging: return "staging";
		case Site::Count: break;
	}
	return "?";
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Switches and clock.
inline std::atomic<int>      g_level {0};         // KEEL_STALL_WATCH in effect (0 until the monitor starts)
inline std::atomic<bool>     g_stopping {false};  // shutdown: no verdicts, injected holds return
inline std::atomic<uint64_t (*)()> g_clock {nullptr}; // tests: a fake clock (ns)

[[nodiscard]] inline bool On() noexcept {
	return g_level.load(std::memory_order_relaxed) != 0;
}
// The clock. Begin stamps with mach_approximate_time (~1 ns, 14 us steps; clock_gettime_nsec_np costs ~9 ns, mach_absolute_time
// ~5 ns): a wait is judged in seconds. The stamp is kept as raw ticks and scaled to ns by whoever reads it (ToNs, the monitor).
// A fake clock (tests) returns ns and wins everywhere (ToNs is then the identity).
struct TickScale {
	uint32_t numer = 1, denom = 1;
	TickScale() noexcept {
		mach_timebase_info_data_t tb {};
		if (mach_timebase_info(&tb) == 0 && tb.denom != 0) {
			numer = tb.numer;
			denom = tb.denom;
		}
	}
};
[[nodiscard]] inline uint64_t Stamp() noexcept {
	if (auto* c = g_clock.load(std::memory_order_relaxed); c != nullptr) [[unlikely]] return c();
	return mach_approximate_time();
}
[[nodiscard]] inline uint64_t ToNs(uint64_t stamp) noexcept {
	if (g_clock.load(std::memory_order_relaxed) != nullptr) [[unlikely]] return stamp;
	static const TickScale scale;
	return (stamp / scale.denom) * scale.numer + (stamp % scale.denom) * scale.numer / scale.denom;
}
[[nodiscard]] inline uint64_t NowNs() noexcept {
	return ToNs(Stamp());
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The registry.
inline constexpr uint32_t kSlots = 64;
inline constexpr uint32_t kBusy  = 0xffffffffu; // a slot being filled

struct alignas(64) Slot { // one cache line a slot: two threads never share a line
	std::atomic<uint32_t> site {0}; // Site; 0 free, kBusy being filled
	std::atomic<uint32_t> thread {0};
	std::atomic<uint64_t> since_ns {0}, a {0}, b {0}, owed {0};
	std::atomic<uint64_t> taken {0}; // how often this slot was taken (written by the thread that holds it only)
	std::atomic<uint64_t> gen {0}; // a sequence lock: odd while the slot is written (a reader that saw it change drops what it read)
};
struct Registry {
	Slot                  slots[kSlots];
	alignas(64) std::atomic<uint64_t> overflow {0}; // only a full table writes here
};
inline Registry g_registry;

[[nodiscard]] inline uint32_t ThreadTag() noexcept {
	static thread_local uint32_t tag = 0;
	if (tag == 0) [[unlikely]] {
		uint64_t id = 0;
		(void)pthread_threadid_np(nullptr, &id);
		tag = static_cast<uint32_t>(id != 0 ? id : 1);
	}
	return tag;
}

// Waits begun since the start (sum over the slots; the monitor and the tests read it, the hot path never touches a shared counter).
[[nodiscard]] inline uint64_t Taken() noexcept {
	uint64_t n = 0;
	for (uint32_t k = 0; k < kSlots; k++) n += g_registry.slots[k].taken.load(std::memory_order_relaxed);
	return n;
}

// A slot for `site` (any thread). -1: off or the table is full (counted).
inline int BeginAt(uint64_t stamp, Site site, uint64_t a, uint64_t b) noexcept {
	auto&          r     = g_registry;
	const uint32_t tag   = ThreadTag();
	static thread_local uint32_t hint = 0xffffffffu; // the slot this thread took last: free again after its End, on its own line
	const uint32_t start = hint != 0xffffffffu ? hint : (tag * 2654435761u) % kSlots;
	for (uint32_t i = 0; i < kSlots; i++) {
		const uint32_t k        = (start + i) % kSlots;
		Slot&          s        = r.slots[k];
		uint32_t       expected = 0;
		if (s.site.load(std::memory_order_relaxed) != 0 ||
		    !s.site.compare_exchange_strong(expected, kBusy, std::memory_order_acquire, std::memory_order_relaxed)) {
			continue;
		}
		const uint64_t g = s.gen.load(std::memory_order_relaxed); // this thread holds the slot: the only writer
		s.gen.store(g + 1, std::memory_order_relaxed); // odd
		std::atomic_thread_fence(std::memory_order_release);
		s.since_ns.store(stamp, std::memory_order_relaxed); // raw ticks (ToNs)
		s.a.store(a, std::memory_order_relaxed);
		s.b.store(b, std::memory_order_relaxed);
		s.owed.store(0, std::memory_order_relaxed);
		s.thread.store(tag, std::memory_order_relaxed);
		s.site.store(static_cast<uint32_t>(site), std::memory_order_relaxed);
		s.gen.store(g + 2, std::memory_order_release); // even
		s.taken.store(s.taken.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
		hint = k;
		return static_cast<int>(k);
	}
	r.overflow.fetch_add(1, std::memory_order_relaxed);
	return -1;
}
inline int Begin(Site site, uint64_t a = 0, uint64_t b = 0) noexcept {
	return BeginAt(Stamp(), site, a, b);
}
inline void End(int slot) noexcept {
	if (slot < 0 || slot >= static_cast<int>(kSlots)) return;
	Slot& s = g_registry.slots[slot];
	const uint64_t g = s.gen.load(std::memory_order_relaxed); // the holder is the only writer
	s.gen.store(g + 1, std::memory_order_relaxed); // odd
	std::atomic_thread_fence(std::memory_order_release);
	s.site.store(kBusy, std::memory_order_relaxed);
	s.gen.store(g + 2, std::memory_order_release); // even
	s.site.store(0, std::memory_order_release);    // free: a Begin may take it now
}
// What the waiter knows of who still owes its word (a GPU tick; 0: nobody it knows of).
inline void SetOwed(int slot, uint64_t tick) noexcept {
	if (slot >= 0 && slot < static_cast<int>(kSlots)) g_registry.slots[slot].owed.store(tick, std::memory_order_relaxed);
}

// The usual form: a wait that ends in the same scope.
class Scope {
public:
	explicit Scope(Site site, uint64_t a = 0, uint64_t b = 0) noexcept {
		if (g_level.load(std::memory_order_relaxed) != 0) [[unlikely]] m_slot = Begin(site, a, b);
	}
	~Scope() {
		if (m_slot >= 0) [[unlikely]] End(m_slot);
	}
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;
	void Owed(uint64_t tick) noexcept { SetOwed(m_slot, tick); }

private:
	int m_slot = -1;
};

// A wait that becomes one inside a retry loop: taken at the first Note, left at the end of the scope (one wait, not one per retry).
class LazyScope {
public:
	LazyScope() noexcept = default;
	~LazyScope() {
		if (m_slot >= 0) [[unlikely]] End(m_slot);
	}
	LazyScope(const LazyScope&)            = delete;
	LazyScope& operator=(const LazyScope&) = delete;
	void Note(Site site, uint64_t a = 0, uint64_t b = 0) noexcept {
		if (m_slot < 0 && g_level.load(std::memory_order_relaxed) != 0) [[unlikely]] m_slot = Begin(site, a, b);
	}
	// Late registration for a wait that began at `stamp` (Stamp() taken when it began): a fast wait never writes the table, a
	// blocked one is in it with its true age. The caller reads Stamp() only when On().
	void NoteSince(uint64_t stamp, Site site, uint64_t a = 0, uint64_t b = 0) noexcept {
		if (m_slot < 0 && g_level.load(std::memory_order_relaxed) != 0) [[unlikely]] m_slot = BeginAt(stamp, site, a, b);
	}

private:
	int m_slot = -1;
};

// One registered wait as the monitor reads it.
struct WaitView {
	Site     site   = Site::None;
	uint64_t age_ms = 0;
	uint64_t a = 0, b = 0, owed = 0;
	uint32_t thread = 0;
	uint32_t slot   = 0;
};
// The table now (monitor thread). Returns how many were written to out.
inline size_t Snapshot(WaitView* out, size_t max_out, uint64_t now_ns) noexcept {
	size_t n = 0;
	for (uint32_t k = 0; k < kSlots && n < max_out; k++) {
		const Slot&    s    = g_registry.slots[k];
		const uint64_t g1   = s.gen.load(std::memory_order_acquire);
		if ((g1 & 1u) != 0) continue; // being written
		const uint32_t site = s.site.load(std::memory_order_relaxed);
		if (site == 0 || site == kBusy) continue;
		WaitView v;
		v.site            = static_cast<Site>(site);
		const uint64_t at = ToNs(s.since_ns.load(std::memory_order_relaxed));
		v.a               = s.a.load(std::memory_order_relaxed);
		v.b               = s.b.load(std::memory_order_relaxed);
		v.owed            = s.owed.load(std::memory_order_relaxed);
		v.thread          = s.thread.load(std::memory_order_relaxed);
		v.slot            = k;
		std::atomic_thread_fence(std::memory_order_acquire);
		if (s.gen.load(std::memory_order_relaxed) != g1) continue;
		v.age_ms = now_ns > at ? (now_ns - at) / 1'000'000u : 0;
		out[n++] = v;
	}
	return n;
}

// Frame fence timeouts (Keel sched / Kyty CP): counted only while the supervisor is on.
inline std::atomic<uint64_t> g_fence_timeouts {0};
inline void NoteFenceTimeout() noexcept {
	if (On()) g_fence_timeouts.fetch_add(1, std::memory_order_relaxed);
}

// Label debt: the oldest pending label of a command processor (Keel CP, Kyty CP), asked only while frames have stopped. A provider
// must not wait for a lock (try-lock; false: busy or none).
struct Debt {
	uint64_t id = 0, tick = 0, address = 0; // id 0: none
};
using DebtFn = bool (*)(void* ctx, Debt& out);
struct DebtProvider {
	std::atomic<DebtFn>   fn {nullptr};
	std::atomic<void*>    ctx {nullptr};
	std::atomic<uint32_t> calls {0}; // monitor calls in flight (ClearDebtProvider waits for them: the owner is destroyed next)
};
inline DebtProvider g_debt[2];
inline void SetDebtProvider(int which, DebtFn fn, void* ctx) noexcept {
	if (which < 0 || which > 1) return;
	g_debt[which].ctx.store(ctx, std::memory_order_relaxed);
	g_debt[which].fn.store(fn, std::memory_order_release);
}
// Returns only when no call of the provider is running any more, so its owner may be destroyed right after (rcreview 12-15: the
// monitor asked a destroyed command processor while the process shut down). The monitor's calls never wait, so this is short.
inline void ClearDebtProvider(int which, void* ctx) noexcept {
	if (which < 0 || which > 1) return;
	auto& p = g_debt[which];
	if (p.ctx.load(std::memory_order_relaxed) == ctx) p.fn.store(nullptr, std::memory_order_seq_cst);
	while (p.calls.load(std::memory_order_seq_cst) != 0) usleep(100);
}
// The monitor's question to one provider (false: none, busy or nothing pending). Pairs with ClearDebtProvider: the count is raised
// before fn is read, so a Clear that saw no call in flight has hidden fn from every later call.
inline bool AskDebt(int which, Debt& out) noexcept {
	if (which < 0 || which > 1) return false;
	auto& p = g_debt[which];
	p.calls.fetch_add(1, std::memory_order_seq_cst);
	const DebtFn fn = p.fn.load(std::memory_order_seq_cst);
	const bool   ok = fn != nullptr && fn(p.ctx.load(std::memory_order_relaxed), out);
	p.calls.fetch_sub(1, std::memory_order_release);
	return ok;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The decision model.
enum class Verdict : uint8_t {
	None,
	Working,     // a build or prepare wait, its work still moving (the prepare card): nothing to say
	Late,        // the waited word is owed by a GPU tick that is still running: it will end
	Gpu,         // GPU work in flight and not completing: the GPU guard owns it (exit 88)
	BuildStuck,  // a build wait and no build progress at all for KEEL_STALL_WORK_S
	PrepareStuck, // the shader prepare is up (its wait or Inputs::preparing) and no progress at all for KEEL_STALL_WORK_S
	OrphanLabel, // a CP label wait, the GPU idle, nobody known to owe the word
	LostLabel,   // a pending label whose tick completed long ago was never written (the game's CPU may poll it)
	Blocked,     // a wait for completion work (ticks, priority operations, staging) with the GPU idle: the runner is blocked
	Present,     // the flip queue is full and no slot comes back
	FenceLoop,   // frame fence timeouts >= 3 in 10 s (report only)
	Guest,       // no registered wait, no submissions, no flips for long: the game itself waits (report only)
};
[[nodiscard]] constexpr const char* VerdictName(Verdict v) noexcept {
	switch (v) {
		case Verdict::None: return "none";
		case Verdict::Working: return "working";
		case Verdict::Late: return "late";
		case Verdict::Gpu: return "gpu";
		case Verdict::BuildStuck: return "build-stuck";
		case Verdict::PrepareStuck: return "prepare-stuck";
		case Verdict::OrphanLabel: return "orphan-label";
		case Verdict::LostLabel: return "lost-label";
		case Verdict::Blocked: return "blocked";
		case Verdict::Present: return "present";
		case Verdict::FenceLoop: return "fence-loop";
		case Verdict::Guest: return "guest";
	}
	return "?";
}
// The verdicts the player is told of.
[[nodiscard]] constexpr bool Says(Verdict v) noexcept {
	return v == Verdict::BuildStuck || v == Verdict::PrepareStuck || v == Verdict::OrphanLabel || v == Verdict::LostLabel || v == Verdict::Blocked || v == Verdict::Present;
}
// The verdicts that write a report.
[[nodiscard]] constexpr bool Reports(Verdict v) noexcept {
	return Says(v) || v == Verdict::FenceLoop || v == Verdict::Guest;
}
// Line 2 of the message.
[[nodiscard]] constexpr const char* VerdictWords(Verdict v) noexcept {
	switch (v) {
		case Verdict::BuildStuck: return "Waiting for the graphics driver's shader compiler.";
		case Verdict::PrepareStuck: return "Shader preparation is not progressing.";
		case Verdict::OrphanLabel: return "Waiting for a signal from the game's renderer that does not come.";
		case Verdict::LostLabel: return "A signal from the graphics card did not reach the game.";
		case Verdict::Blocked: return "The renderer's completion work is blocked.";
		case Verdict::Present: return "Waiting for the display to take the next frame.";
		default: break;
	}
	return "";
}

struct Config {
	uint64_t limit_ms = 8000;   // KEEL_STALL_WATCH_S
	uint64_t work_ms  = 30000;  // KEEL_STALL_WORK_S
	uint64_t guest_ms = 30000;  // Guest: report only after this
	uint64_t close_ms = 60000;  // after this the message says that the window may be closed
	uint64_t fence_window_ms = 10000;
	uint32_t fence_count     = 3;
};

struct Inputs {
	uint64_t        now_ms        = 0;
	uint64_t        flips         = 0;
	uint64_t        gpu_committed = 0, gpu_completed = 0; // command buffers
	uint64_t        gpu_tick_done = 0;                    // the newest completed tick (owed ticks are compared with it)
	uint64_t        open_tick     = 0;                    // the tick being recorded, not committed (0: unknown); ticks below it are committed
	uint64_t        work          = 0;                    // any number that moves when builds/prepare make progress
	Debt            debt {};                              // the oldest pending label (id 0: none or not asked)
	uint64_t        fence_timeouts = 0;
	const WaitView* waits = nullptr;
	size_t          n     = 0;
	bool            stopping = false;
	bool            preparing = false;                    // the shader prepare / its loading card is up: label waits are the game's, held behind it
};

struct Decision {
	Verdict  verdict    = Verdict::None;
	bool     changed    = false; // a new verdict this step (None after one: the stall is over)
	bool     close_now  = false; // the "you can close the window" line is due from this step on (once)
	WaitView wait {};            // the wait it is about (site None: none)
	uint64_t stalled_ms = 0;     // since the last flip
	Debt     debt {};
};

class Model {
public:
	explicit Model(Config c = {}) : m_c(c) {}
	[[nodiscard]] const Config& Cfg() const noexcept { return m_c; }
	// Whether the next step wants the label debt (the providers take a try-lock: asked only once frames stopped for a while).
	[[nodiscard]] bool WantsDebt(uint64_t now_ms) const noexcept { return m_started && now_ms - m_flip_ms >= 1000; }

	Decision Step(const Inputs& in) noexcept {
		Decision d;
		if (!m_started) {
			m_started  = true;
			m_flips    = in.flips;
			m_flip_ms  = m_done_ms = m_work_ms = m_commit_ms = in.now_ms;
			m_done     = in.gpu_completed;
			m_commit   = in.gpu_committed;
			m_work     = in.work;
			m_fence_at[0] = in.now_ms;
			m_fence_n[0]  = in.fence_timeouts;
		}
		const uint64_t now = in.now_ms;
		if (in.flips != m_flips) {
			m_flips   = in.flips;
			m_flip_ms = now;
		}
		if (in.gpu_completed != m_done || in.gpu_committed == in.gpu_completed) {
			m_done    = in.gpu_completed;
			m_done_ms = now;
		}
		if (in.gpu_committed != m_commit) {
			m_commit    = in.gpu_committed;
			m_commit_ms = now;
		}
		if (in.work != m_work) {
			m_work    = in.work;
			m_work_ms = now;
		}
		if (in.debt.id != m_debt.id) {
			m_debt    = in.debt;
			m_debt_ms = now;
		}
		// fence timeouts: a sample a step, the oldest one within the window is the base
		const uint32_t k = m_fence_pos = (m_fence_pos + 1) % kFenceRing;
		m_fence_at[k] = now;
		m_fence_n[k]  = in.fence_timeouts;
		uint64_t base = in.fence_timeouts;
		for (uint32_t i = 0; i < kFenceRing; i++) {
			if (m_fence_at[i] != 0 && now - m_fence_at[i] <= m_c.fence_window_ms && m_fence_n[i] < base) base = m_fence_n[i];
		}
		d.stalled_ms = now - m_flip_ms;
		Verdict v    = Verdict::None;
		if (!in.stopping) {
			v = Judge(in, d);
			if (v == Verdict::None && in.fence_timeouts - base >= m_c.fence_count) v = Verdict::FenceLoop;
		}
		d.verdict = v;
		if (v != m_verdict) {
			d.changed    = true;
			m_verdict    = v;
			m_verdict_ms = now;
			m_closed     = false;
		}
		if (Says(v) && !m_closed && now - m_verdict_ms >= m_c.close_ms) {
			m_closed    = true;
			d.close_now = true;
		}
		return d;
	}

private:
	Verdict Judge(const Inputs& in, Decision& d) const noexcept {
		const uint64_t now = in.now_ms;
		if (now - m_flip_ms < m_c.limit_ms) return Verdict::None;
		const bool gpu_busy = in.gpu_committed != in.gpu_completed;
		if (gpu_busy && now - m_done_ms >= m_c.limit_ms) return Verdict::Gpu; // the guard's (stop 3 s, exit 88)
		// the oldest wait that is old enough (Park sleeps are short by construction: in the report only)
		const WaitView* oldest = nullptr;
		const WaitView* prep   = nullptr; // a prepare wait of any age, or a build wait that is old enough
		bool            any    = false;
		for (size_t i = 0; i < in.n; i++) {
			const auto& w = in.waits[i];
			if (w.site == Site::Park || w.site == Site::None) continue;
			any = true;
			if ((w.site == Site::Prepare || (w.site == Site::Build && w.age_ms >= m_c.limit_ms)) && (prep == nullptr || w.age_ms > prep->age_ms)) prep = &w;
			if (w.age_ms >= m_c.limit_ms && (oldest == nullptr || w.age_ms > oldest->age_ms)) oldest = &w;
		}
		// The prepare explains every other wait (the game's label waits are held behind it, the oldest of them may be older than the
		// prepare wait itself: seen on the first start of a title, "orphan label" at 17 s of a healthy prepare). Only its progress counts.
		if (in.preparing || prep != nullptr) {
			if (prep != nullptr) d.wait = *prep;
			else if (oldest != nullptr) d.wait = *oldest;
			if (now - m_work_ms < m_c.work_ms) return Verdict::Working;
			return prep != nullptr && prep->site == Site::Build && !in.preparing ? Verdict::BuildStuck : Verdict::PrepareStuck;
		}
		if (oldest != nullptr) {
			d.wait = *oldest;
			switch (oldest->site) {
				case Site::Prepare:
				case Site::Build: return now - m_work_ms >= m_c.work_ms ? Verdict::BuildStuck : Verdict::Working;
				case Site::Label:
				case Site::LabelKyty:
					if (oldest->owed != 0 && oldest->owed > in.gpu_tick_done) {
						// Owed by a tick that was never committed while the GPU is idle: nothing will run it (rcreview 12-15:
						// a wait on a label of the open tick was Late forever, the hang it is meant to name stayed silent).
						if (!gpu_busy && in.open_tick != 0 && oldest->owed >= in.open_tick) return Verdict::OrphanLabel;
						return Verdict::Late;
					}
					return gpu_busy ? Verdict::Late : Verdict::OrphanLabel;
				case Site::FlipSlot: return Verdict::Present;
				default: return gpu_busy ? Verdict::Late : Verdict::Blocked;
			}
		}
		if (m_debt.id != 0 && m_debt.tick <= in.gpu_tick_done && !gpu_busy && now - m_debt_ms >= m_c.limit_ms / 2) {
			d.debt = m_debt;
			return Verdict::LostLabel;
		}
		if (!any && !gpu_busy && now - m_commit_ms >= m_c.guest_ms && now - m_flip_ms >= m_c.guest_ms) return Verdict::Guest;
		return Verdict::None;
	}

	static constexpr uint32_t kFenceRing = 32;
	Config   m_c;
	bool     m_started = false;
	uint64_t m_flips = 0, m_flip_ms = 0, m_done = 0, m_done_ms = 0, m_commit = 0, m_commit_ms = 0, m_work = 0, m_work_ms = 0;
	Debt     m_debt {};
	uint64_t m_debt_ms = 0;
	uint64_t m_fence_at[kFenceRing] {}, m_fence_n[kFenceRing] {};
	uint32_t m_fence_pos = 0;
	Verdict  m_verdict   = Verdict::None;
	uint64_t m_verdict_ms = 0;
	bool     m_closed     = false;
};

// ---------------------------------------------------------------------------------------------------------------------------------
// Injection (H7): one site misbehaves once.
namespace Inject {

enum class Where : uint8_t { None, Label, LabelLate, Prepare, Build, Eop, FlipSlot };
[[nodiscard]] constexpr const char* WhereName(Where w) noexcept {
	switch (w) {
		case Where::None: return "none";
		case Where::Label: return "label";
		case Where::LabelLate: return "labellate";
		case Where::Prepare: return "prepare";
		case Where::Build: return "build";
		case Where::Eop: return "eop";
		case Where::FlipSlot: return "flipslot";
	}
	return "?";
}

struct Plan {
	Where       where       = Where::None;
	uint64_t    after_flips = 0;
	uint64_t    ms          = 0;       // labellate: the delay
	const char* refused     = nullptr; // why it is not honoured (null: honoured, or nothing asked)
};

// value: NPS5_STALL_INJECT, ok: NPS5_STALL_INJECT_OK, release: NPS5_RELEASE (the release app bundle, nps5 keelrt.py). Pure.
[[nodiscard]] inline Plan Parse(const char* value, const char* ok, const char* release = nullptr) noexcept {
	Plan p;
	if (value == nullptr || *value == 0 || std::strcmp(value, "0") == 0) return p;
	static constexpr struct {
		const char* name;
		Where       where;
	} names[] = {{"labellate", Where::LabelLate}, {"label", Where::Label},   {"prepare", Where::Prepare},
	             {"build", Where::Build},         {"eop", Where::Eop},       {"flipslot", Where::FlipSlot}};
	const char* colon = std::strchr(value, ':');
	const size_t len  = colon != nullptr ? static_cast<size_t>(colon - value) : std::strlen(value);
	for (const auto& n: names) {
		if (std::strlen(n.name) == len && std::strncmp(value, n.name, len) == 0) p.where = n.where;
	}
	if (p.where == Where::None) {
		p.refused = "unknown site";
		return p;
	}
	if (colon != nullptr) {
		char* end     = nullptr;
		p.after_flips = std::strtoull(colon + 1, &end, 10);
		if (end != nullptr && *end == ':') p.ms = std::strtoull(end + 1, nullptr, 10);
	}
	if (p.where == Where::LabelLate && p.ms == 0) p.ms = 1000;
	if (release != nullptr && std::strcmp(release, "1") == 0) {
		p.refused = "a release (NPS5_RELEASE=1) never injects";
		p.where   = Where::None;
	} else if (ok == nullptr || std::strcmp(ok, "1") != 0) {
		p.refused = "a test word: needs NPS5_STALL_INJECT_OK=1 (never in a preset)";
		p.where   = Where::None;
	}
	return p;
}

inline std::atomic<uint8_t>                      g_where {0};
inline std::atomic<uint64_t>                     g_after {0}, g_ms {0};
inline std::atomic<bool>                         g_fired {false};
inline std::atomic<uint64_t>                     g_fired_ns {0};
inline std::atomic<const std::atomic<uint64_t>*> g_flips {nullptr}; // the renderer's flip counter (arming)

inline void Arm(const Plan& p) noexcept {
	g_after.store(p.after_flips, std::memory_order_relaxed);
	g_ms.store(p.ms, std::memory_order_relaxed);
	g_fired.store(false, std::memory_order_relaxed);
	g_where.store(static_cast<uint8_t>(p.where), std::memory_order_release);
}
inline void SetFlipCounter(const std::atomic<uint64_t>* flips) noexcept {
	g_flips.store(flips, std::memory_order_release);
}
// True once, for the site of the plan, from its flip on. One relaxed load when nothing is planned.
[[nodiscard]] inline bool Take(Where w) noexcept {
	if (g_where.load(std::memory_order_relaxed) != static_cast<uint8_t>(w)) [[likely]] return false;
	if (const uint64_t after = g_after.load(std::memory_order_relaxed); after != 0) {
		const auto* flips = g_flips.load(std::memory_order_acquire);
		if (flips == nullptr || flips->load(std::memory_order_relaxed) < after) return false;
	}
	if (g_fired.exchange(true, std::memory_order_acq_rel)) return false;
	g_fired_ns.store(NowNs(), std::memory_order_relaxed);
	return true;
}
[[nodiscard]] inline uint64_t DelayMs() noexcept {
	return g_ms.load(std::memory_order_relaxed);
}
// The injected wait: returns only at shutdown (KEEL stall stopping) or after limit_ms (0: never).
inline void Hold(uint64_t limit_ms = 0) noexcept {
	const uint64_t start = NowNs();
	while (!g_stopping.load(std::memory_order_relaxed)) {
		if (limit_ms != 0 && NowNs() - start >= limit_ms * 1'000'000ull) return;
		usleep(20'000);
	}
}

} // namespace Inject

} // namespace Keel::Stall

#endif // KEEL_STALL_H_
