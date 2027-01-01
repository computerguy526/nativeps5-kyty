// SPDX-License-Identifier: GPL-2.0-only
// keel::Cp public functions (keel/cp.h) as glue over sched.h, back.h, back_ports.h, stats.h. Owner: lead.
// One process-wide runtime (one command processor). Start() builds Back + EngineCore + Scheduler; the front registers through
// cp_glue.h. KEEL_CP words are read by the caller (ConfigFromEnvironment); this file never calls getenv.
#include "keel/cp.h"

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>

#include "keel/cp/back.h"
#include "keel/cp/back_ports.h"
#include "keel/cp/cp_glue.h"
#include "keel/cp/leadctl.h"
#include "keel/cp/sched.h"
#include "keel/cp/stats.h"
#include "keel/cp/waits.h"

namespace Keel::Cp {
namespace {

struct State {
	Config                            config;
	const Renderer*                   renderer = nullptr;
	const Ports*                      ports    = nullptr;
	StreamLink                        link {};
	std::atomic<uint64_t>             tick {0}, gpu_tick {0};
	bool                              pass_open = false;
	uint64_t                          pass_serial = 0;
	std::unique_ptr<back::Back>       back;
	std::unique_ptr<back::EngineCore> core;
	std::unique_ptr<sched::Scheduler> sched;
	glue::Runtime                     runtime;
	uint64_t                          tess_base = 0, hs_a = 0, hs_b = 0, hs_c = 0;
	uint32_t                          tess_size = 0, defaults_version = 0;
	LeadBound                         lead;   // KYTY_CP_LEAD_MAX_MS, recorder thread only
	LeadOps                           lead_ops;
};
std::atomic<State*>        g_state {nullptr};
const glue::Front*         g_front = nullptr;
// Driver state AGC functions write before Start (kept so a later Start sees it).
uint64_t g_tess_base = 0, g_hs_a = 0, g_hs_b = 0, g_hs_c = 0;
uint32_t g_tess_size = 0, g_defaults_version = 0;

// Lead bound: after every flush the back took, wait for a GPU tick older than the bound (design 1.2 CP_LEAD_MAX_MS; leadctl.h).
// render.h ABI 4 has wait_tick_for (bounded, never flushes); an older table falls back to wait_tick (unbounded), only asked for
// ticks the GPU already owes for longer than the bound.
uint64_t LeadCurrentTick(void* c) { auto* st = static_cast<State*>(c); return st->renderer->current_tick != nullptr ? st->renderer->current_tick() : 0; }
uint64_t LeadGpuTick(void* c) { auto* st = static_cast<State*>(c); return st->renderer->known_gpu_tick != nullptr ? st->renderer->known_gpu_tick() : 0; }
void     LeadRefresh(void*) {}
LeadWait LeadWaitFn(void* c, uint64_t tick, uint64_t timeout_ns) {
	auto* st = static_cast<State*>(c);
	if (tick >= LeadCurrentTick(c)) return LeadWait::NotDispatched;
	if (st->renderer->wait_tick_for != nullptr) return st->renderer->wait_tick_for(tick, timeout_ns) ? LeadWait::Done : LeadWait::Timeout;
	if (st->renderer->wait_tick == nullptr) return LeadWait::Failed;
	st->renderer->wait_tick(tick); // older renderer table: unbounded
	return LeadWait::Done;
}
uint64_t LeadNow(void* c) { auto* st = static_cast<State*>(c); return st->ports->now_ns(); }
void AfterFlushHook(void* c) { auto* st = static_cast<State*>(c); (void)st->lead.AfterSubmit(st->lead_ops); }

bool RecorderThread() { return sched::Scheduler::IsRecordingThread(); }

sched::SliceResult RunSlice(void* ctx, sched::Submission& s) {
	auto* st = static_cast<State*>(ctx);
	return g_front->run_slice(g_front->ctx, s, st->runtime);
}
void OnRecorderStart(void* ctx) {
	(void)ctx;
	stats::InstallCpGapsHook();
	stats::AttachRecorderThread();
}
void NotifyProgressThunk() { Keel::Cp::NotifyProgress(); }
uint64_t NextFlipRequest(void* ctx) {
	auto* st = static_cast<State*>(ctx);
	return st->ports != nullptr && st->ports->flip_next_request_id != nullptr ? st->ports->flip_next_request_id() : UINT64_MAX;
}
void WaitFrameDone(void* ctx, uint64_t tick) {
	auto* st = static_cast<State*>(ctx);
	if (st->renderer != nullptr && st->renderer->wait_tick != nullptr && tick != 0) st->renderer->wait_tick(tick);
}
bool FlushHeld(void* ctx) { return static_cast<State*>(ctx)->back->HeldFlushPending(); }
void ReleaseHeld(void* ctx) { static_cast<State*>(ctx)->back->ReleaseHeld(); }
bool CarryPending(void* ctx) { return static_cast<State*>(ctx)->back->CarryPending(); }
void FlushCarry(void* ctx) { static_cast<State*>(ctx)->back->FlushCarry(); }
// KEEL_CP_STATS: the frame's line is made on the recorder thread (its meter is the recorder's own); the game's thread only posts.
void StatsFrame(void* ctx) {
	auto* st = static_cast<State*>(ctx);
	(void)stats::ReportFrame(st->config.stats_every, stats::ReportSink());
}
void BeforePick(void* ctx) {
	auto* st = static_cast<State*>(ctx);
	if (st->renderer->drain_draws != nullptr) { stats::Timed t(stats::Tm::Drain); st->renderer->drain_draws(); }
}
void DumpStuckThunk(void* ctx, uint64_t wait_addr, uint32_t wait_size) {
	auto* st = static_cast<State*>(ctx);
	if (g_front != nullptr && g_front->dump_stuck != nullptr) {
		g_front->dump_stuck(g_front->ctx, st->runtime, wait_addr, wait_size);
		return;
	}
	if (st->sched == nullptr) return;
	sched::QueueHeadSnapshot heads[sched::kQueueCount] {};
	uint64_t oldest = 0;
	const size_t n = st->sched->SnapshotQueueHeads(heads, sched::kQueueCount, &oldest);
	std::fprintf(stderr, "[keel-cp] wait trace: queue heads=%zu oldest_inflight=%" PRIu64 "\n", n, oldest);
	for (size_t i = 0; i < n; ++i) {
		const auto& h = heads[i];
		std::fprintf(stderr, "[keel-cp] wait trace:   q 0x%x sub %" PRIu64 " depth %u active %d started %d blocked %d fence %" PRIu64
		             " addr 0x%" PRIx64 " dw %u\n",
		             h.queue_id, h.sequence, h.depth, h.active ? 1 : 0, h.started ? 1 : 0, h.blocked ? 1 : 0, h.frame_fence, h.addr, h.dwords);
	}
}

} // namespace

namespace glue {
void SetFront(const Front* front) noexcept { g_front = front; }
const Front* GetFront() noexcept { return g_front; }
FlushAnswer EndSlice(Runtime& rt, bool made_progress) noexcept {
	return made_progress && rt.back != nullptr ? rt.back->SliceEnd() : FlushAnswer::Commit;
}
Runtime* LiveRuntime() noexcept { State* s = g_state.load(std::memory_order_acquire); return s != nullptr ? &s->runtime : nullptr; }
} // namespace glue

bool Start(const Renderer* r, const Ports* p, const Config& c) {
	if (g_state.load() != nullptr) return true;
	if (c.mode != Mode::Keel) return false; // 0 = Kyty; 2 = shadow compares in Kyty's command processor, never takes over
	if (r == nullptr || p == nullptr || !r->HasCore() || !r->HasStream() || !p->Complete()) return false;
	if (g_front == nullptr || g_front->run_slice == nullptr) return false; // no front yet: stay on Kyty's command processor
	auto st = std::make_unique<State>();
	st->config = c; st->renderer = r; st->ports = p;
	st->tess_base = g_tess_base; st->tess_size = g_tess_size; st->hs_a = g_hs_a; st->hs_b = g_hs_b; st->hs_c = g_hs_c;
	st->defaults_version = g_defaults_version;
	st->link.tick = &st->tick; st->link.gpu_tick = &st->gpu_tick; st->link.pass_open = &st->pass_open; st->link.pass_serial = &st->pass_serial;
	st->link.front_is_recording_thread = &RecorderThread;
	r->connect(st->link);

	back::Options bo = back::Options::From(c);
	st->back = std::make_unique<back::Back>(r, p, bo);
	st->back->SetLink(&st->link);
	st->lead_ops = {st.get(), &LeadCurrentTick, &LeadGpuTick, &LeadRefresh, &LeadWaitFn, &LeadNow};
	st->lead.SetLimitMs(c.lead_max_ms);
	if (c.lead_max_ms != 0) st->back->SetFlushHook(&AfterFlushHook, st.get());
	back::CoreOptions co;
	co.journal = c.wait_journal; co.split_write_data = c.split_write_data; co.split_flips = c.split_flips;
	co.flip_watermark = false; co.predication_no_drain = static_cast<int>(c.predication_no_drain);
	co.notify_progress = &NotifyProgressThunk;
	co.flip_hooks = c.flip_hooks;
	co.wait_now = c.wait_now;
	co.wait_ask = c.wait_ask;
	stats::EnableTiming(c.stats); // keeldrain diagnostics: recorder wall split in the KEEL_CP_STATS line (no effect on behaviour)
	co.predication_clean = c.pred_clean;
	co.labels_auto = c.labels_auto; co.label_reset = c.label_reset;
	co.label_order = labels::LabelOrderFromGetter([](const char* n) -> const char* { return std::getenv(n); });
	const bool wait_trace = waits::WaitTraceFromGetter([](const char* n) -> const char* { return std::getenv(n); });
	waits::EnableWaitTrace(wait_trace);
	co.wait_trace = wait_trace;
	if (wait_trace) {
		co.dump_stuck     = &DumpStuckThunk;
		co.dump_stuck_ctx = st.get();
	}
	st->core = std::make_unique<back::EngineCore>(*st->back, co);
	st->back->SetDeps(st->core->AsDeps());

	sched::Executor ex;
	ex.ctx = st.get(); ex.run_slice = &RunSlice; ex.on_recorder_start = &OnRecorderStart; ex.next_flip_request = &NextFlipRequest;
	ex.wait_frame_done = c.frame_done ? &WaitFrameDone : nullptr; ex.before_pick = &BeforePick;
	ex.flush_held = &FlushHeld; ex.release_held = &ReleaseHeld; ex.carry_pending = &CarryPending; ex.flush_carry = &FlushCarry;
	sched::Config sc = sched::ConfigFromEnv();
	sc.frame_fence = c.frame_fence; sc.parser_thread = c.cp_seq && g_front->parser != nullptr;
	sc.fence_trip = c.fence_trip;
	if (c.wake_parity) sc.blocked_wait_us = 1000; // KEEL_CP_WAKE_PARITY: Kyty's 1 ms (WaitFor takes microseconds), not 1 s
	st->sched = std::make_unique<sched::Scheduler>(ex, sc);

	st->runtime = {st->back.get(), st->core.get(), st->sched.get(), r, p, &st->config};
	if (!st->sched->Start(g_front->parser, g_front->parser_ctx)) { r->disconnect(); return false; }
	g_state.store(st.release(), std::memory_order_release);
	return true;
}

void Shutdown() {
	State* st = g_state.exchange(nullptr);
	if (st == nullptr) return;
	waits::EnableWaitTrace(false);
	st->sched->Stop();
	if (st->back != nullptr) st->back->OnRendererReset();
	if (st->renderer != nullptr && st->renderer->disconnect != nullptr) st->renderer->disconnect();
	// Not freed: label completions, deferred writes and EOP interrupts the renderer still holds (defer_priority) point at Back,
	// EngineCore and the ports, and the renderer runs them when it shuts down after us (agc Shutdown -> ShutdownGpu) or when a
	// late tick completes. Freeing here was a use-after-free at exit: the State is kept (reachable, one per Start).
	static std::mutex          retired_mu;
	static std::vector<State*> retired;
	std::lock_guard<std::mutex> g(retired_mu);
	retired.push_back(st);
}
void NoteRendererReset() noexcept {
	if (State* st = g_state.load(std::memory_order_acquire); st != nullptr && st->back != nullptr) st->back->OnRendererReset();
}
bool Running() noexcept { return g_state.load(std::memory_order_acquire) != nullptr; }

uint64_t Submit(uint32_t queue, uint64_t guest_addr, uint32_t dwords, uint32_t flags) {
	State* st = g_state.load(std::memory_order_acquire);
	return st != nullptr ? st->sched->Submit(queue, guest_addr, dwords, flags) : 0;
}
void SubmitFlipPreparation(uint64_t request_id) {
	if (State* st = g_state.load(std::memory_order_acquire)) st->sched->SubmitFlipPreparation(request_id);
}
void FrameEnd() {
	State* st = g_state.load(std::memory_order_acquire);
	if (st == nullptr) return;
	st->sched->FrameEnd();
	stats::NoteFrame();
	if (st->config.stats) (void)st->sched->TryPost(&StatsFrame, st); // (the line was never printed before 12-13: nothing called ReportFrame)
}
void Post(void (*fn)(void*), void* arg) { if (State* st = g_state.load(std::memory_order_acquire)) st->sched->Post(fn, arg); }
void PostSync(void (*fn)(void*), void* arg) { if (State* st = g_state.load(std::memory_order_acquire)) st->sched->PostSync(fn, arg); }
bool TryPost(void (*fn)(void*), void* arg) {
	State* st = g_state.load(std::memory_order_acquire);
	return st != nullptr && st->sched->TryPost(fn, arg);
}
void NotifyProgress() { if (State* st = g_state.load(std::memory_order_acquire)) st->sched->NotifyProgress(); }
void NotifyPresent() {
	State* st = g_state.load(std::memory_order_acquire);
	if (st != nullptr && st->config.wake_parity) st->sched->NotifyProgress();
}
bool IsRecordingThread() noexcept { return sched::Scheduler::IsRecordingThread(); }
bool RunOnWanted() noexcept {
	State* st = g_state.load(std::memory_order_acquire);
	return st != nullptr && st->config.wait_ask && sched::Scheduler::IsRecordingThread();
}
bool CanGoOn(uint64_t* progress) {
	State* st = g_state.load(std::memory_order_acquire);
	return st != nullptr && st->sched->CanGoOn(progress);
}

void SetRegisterDefaultsVersion(uint32_t v) { g_defaults_version = v; if (State* st = g_state.load()) st->defaults_version = v; }
void SetTessFactorRing(uint64_t base, uint32_t size) { g_tess_base = base; g_tess_size = size; if (State* st = g_state.load()) { st->tess_base = base; st->tess_size = size; } }
void SetHsOffchip(uint64_t a, uint64_t b, uint64_t c) { g_hs_a = a; g_hs_b = b; g_hs_c = c; if (State* st = g_state.load()) { st->hs_a = a; st->hs_b = b; st->hs_c = c; } }

int FormatStats(char* out, int size) {
	State* st = g_state.load(std::memory_order_acquire);
	if (st == nullptr || out == nullptr || size <= 0) return 0;
	int n = st->sched->FormatStats(out, size);
	return n < 0 ? 0 : n;
}

} // namespace Keel::Cp

// Test / harness door (dlsym by name): which command processor took the submissions. Returns 1 when Keel's runs, else 0;
// `out` gets "running=<0|1> <FormatStats line>". The conformance host prints it per case (tests/psm/conf/conf_host.mm).
extern "C" __attribute__((visibility("default"))) int keel_cp_report(char* out, int size) {
	if (out == nullptr || size <= 0) return 0;
	if (!Keel::Cp::Running()) { std::snprintf(out, static_cast<size_t>(size), "running=0"); return 0; }
	char line[640] = {};
	(void)Keel::Cp::FormatStats(line, sizeof line);
	std::snprintf(out, static_cast<size_t>(size), "running=1 %s", line);
	return 1;
}
