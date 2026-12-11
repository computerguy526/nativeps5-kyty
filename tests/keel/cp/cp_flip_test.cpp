// SPDX-License-Identifier: GPL-2.0-only
// keel_cp flip part on fake ports and a fake renderer: every R_FLIP form, queue-full policy, CPU flips, WAIT_FLIP_DONE
// (suspend / flush once / retry), the flip watermark, completion order, and a two-thread run for ThreadSanitizer.
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../check.h"
#include "keel/cp/flip.h"
#include "keel/front_eop.h"

using namespace Keel;
using namespace Keel::Cp;

namespace {
// ---- fakes --------------------------------------------------------------------------------------------------------
struct World {
	std::mutex                          m;
	std::vector<std::string>            log;
	uint64_t                            next_id = 1;
	std::vector<uint64_t>               queued_ids;      // requests in the flip queue (all for handle 0)
	std::vector<int>                    queued_index;
	int                                 submit_results_full = 0; // first N submits answer queue-full
	int                                 submit_error        = 0; // >0: answer this SCE error
	bool                                submit_zero_id      = false;
	int                                 slot_waits          = 0;
	std::vector<std::pair<void (*)(void*), void*>> deferred;
	std::vector<DeferKind>              kinds;
	int                                 barriers            = 0;
	void Log(const std::string& s) { std::lock_guard<std::mutex> l(m); log.push_back(s); }
} W;

int P_submit(int h, int i, int mode, int64_t arg, uint64_t* id) {
	W.Log("submit " + std::to_string(h) + "," + std::to_string(i) + "," + std::to_string(mode) + "," + std::to_string(arg));
	if (W.submit_results_full > 0) { W.submit_results_full--; return kVideoOutErrorFlipQueueFull; }
	if (W.submit_error != 0) return W.submit_error;
	*id = W.submit_zero_id ? 0 : W.next_id++;
	std::lock_guard<std::mutex> l(W.m);
	W.queued_ids.push_back(*id); W.queued_index.push_back(i);
	return 0;
}
void P_wait_slot(int) { W.slot_waits++; W.Log("wait-slot"); }
void P_complete(uint64_t id) {
	std::lock_guard<std::mutex> l(W.m);
	W.log.push_back("complete " + std::to_string(id));
	for (size_t k = 0; k < W.queued_ids.size(); k++) if (W.queued_ids[k] == id) { W.queued_ids.erase(W.queued_ids.begin() + k); W.queued_index.erase(W.queued_index.begin() + k); break; }
}
void P_prepare(uint64_t id) {
	W.Log("prepare " + std::to_string(id));
	std::lock_guard<std::mutex> l(W.m);
	W.queued_ids.push_back(id); W.queued_index.push_back(0);
}
bool P_pending(int, int i, uint64_t before) {
	std::lock_guard<std::mutex> l(W.m);
	for (size_t k = 0; k < W.queued_ids.size(); k++) if (W.queued_index[k] == i && W.queued_ids[k] < before) return true;
	return false;
}
bool P_done(int h, int i) { return !P_pending(h, i, UINT64_MAX); }
uint64_t P_next() { std::lock_guard<std::mutex> l(W.m); return W.next_id; }
void P_interrupt(int ev, uint32_t ctx) { W.Log("interrupt " + std::to_string(ev) + "," + std::to_string(ctx)); }
void P_wake(uint64_t) {}

void R_defer_priority(void (*fn)(void*), void* arg, DeferKind k) {
	std::lock_guard<std::mutex> l(W.m);
	W.deferred.push_back({fn, arg}); W.kinds.push_back(k);
}
void R_barrier(BarrierKind) { W.barriers++; }

void RunDeferred() { // the completion runner
	std::vector<std::pair<void (*)(void*), void*>> d;
	{ std::lock_guard<std::mutex> l(W.m); d.swap(W.deferred); W.kinds.clear(); }
	for (auto& p : d) p.first(p.second);
}

struct Back { // hooks
	bool defer_result = false; int deferred_calls = 0; bool last_interrupt = false;
	int written = 0, flushes = 0, suspending_flushes = 0, after = 0;
} B;
bool H_defer(void*, uint64_t, uint32_t, bool interrupt) { B.deferred_calls++; B.last_interrupt = interrupt; W.Log(B.defer_result ? "label-deferred" : "label-not-deferred"); return B.defer_result; }
void H_write(void*, uint64_t, uint32_t) { B.written++; W.Log("label-now"); }
void H_flush(void*, bool s) { B.flushes++; if (s) B.suspending_flushes++; W.Log(s ? "flush-susp" : "flush"); }
void H_after(void*) { B.after++; W.Log("after"); }

Ports   g_ports;
Renderer g_r;
void Reset() {
	{ std::lock_guard<std::mutex> l(W.m); W.log.clear(); W.queued_ids.clear(); W.queued_index.clear(); W.deferred.clear(); W.kinds.clear(); }
	W.next_id = 1; W.submit_results_full = 0; W.submit_error = 0; W.submit_zero_id = false; W.slot_waits = 0; W.barriers = 0;
	B = Back{};
	g_ports = Ports{};
	g_ports.interrupt = P_interrupt; g_ports.wake_address = P_wake; g_ports.flip_submit = P_submit; g_ports.flip_wait_slot = P_wait_slot;
	g_ports.flip_complete = P_complete; g_ports.flip_done = P_done; g_ports.flip_prepare = P_prepare; g_ports.flip_pending = P_pending;
	g_ports.flip_next_request_id = P_next;
	g_r = Renderer{};
	g_r.defer_priority = R_defer_priority; g_r.barrier = R_barrier;
}
FlipHooks Hooks() {
	FlipHooks h; h.defer_label = H_defer; h.write_label_now = H_write; h.flush = H_flush; h.after_flip = H_after; return h;
}
std::string Joined() { std::string s; for (auto& l : W.log) { s += l; s += ";"; } return s; }
FlipOp MakeFlip(FlipVariant v) {
	FlipOp o; o.handle = 3; o.index = 2; o.flip_mode = 1; o.flip_arg = 77; o.variant = static_cast<uint32_t>(v);
	o.dst = 0x1000; o.value = 0xabcd; o.eop_event_type = 4; o.cache_action = 0x38; return o;
}

void T_decode() {
	const uint32_t body[5] = {7, 3, 2, 0x89abcdefu, 0x01234567u};
	const auto f = DecodeFlipBody(body);
	CHECK_EQ(f.handle, 7); CHECK_EQ(f.index, 3); CHECK_EQ(f.mode, 2);
	CHECK_EQ(static_cast<uint64_t>(f.arg), 0x0123456789abcdefull);
	const uint32_t neg[5] = {0xffffffffu, 0, 0, 0, 0}; CHECK_EQ(DecodeFlipBody(neg).handle, -1);
}

void T_plain() {
	Reset();
	Flip f(&g_r, &g_ports, FlipConfig{}, Hooks());
	const auto r = f.ExecFlip(MakeFlip(FlipVariant::Plain));
	CHECK(r.status == FlipStatus::Ok); CHECK_EQ(r.request_id, 1u);
	CHECK_EQ(Joined(), std::string("submit 3,2,1,77;flush;after;"));
	CHECK_EQ(W.barriers, 0);                 // OnlyFlip row: no GFX end-of-pipe barrier
	CHECK_EQ(W.deferred.size(), 1u); CHECK(W.kinds[0] == DeferKind::Generic);
	CHECK_EQ(B.written, 0); CHECK_EQ(B.deferred_calls, 0);
	RunDeferred();
	CHECK_EQ(Joined(), std::string("submit 3,2,1,77;flush;after;complete 1;"));
	CHECK(W.queued_ids.empty());
}

void T_label_forms() {
	// split flips on, label deferred: no CP write, request submitted after the label decision
	Reset(); B.defer_result = true;
	{ Flip f(&g_r, &g_ports, FlipConfig{}, Hooks()); f.ExecFlip(MakeFlip(FlipVariant::Label)); }
	CHECK_EQ(Joined(), std::string("label-deferred;submit 3,2,1,77;flush;after;")); CHECK_EQ(B.written, 0); CHECK(!B.last_interrupt);
	// not deferred: the label is written now, before the request
	Reset(); B.defer_result = false;
	{ Flip f(&g_r, &g_ports, FlipConfig{}, Hooks()); f.ExecFlip(MakeFlip(FlipVariant::Label)); }
	CHECK_EQ(Joined(), std::string("label-not-deferred;label-now;submit 3,2,1,77;flush;after;"));
	// KYTY_LABEL_SPLIT_FLIPS=0: the deferral is not even asked
	Reset(); B.defer_result = true;
	{ FlipConfig c; c.split_flips = false; Flip f(&g_r, &g_ports, c, Hooks()); f.ExecFlip(MakeFlip(FlipVariant::Label)); }
	CHECK_EQ(B.deferred_calls, 0); CHECK_EQ(B.written, 1);
	// dst == 0 is never deferred (Kyty: dst == nullptr)
	Reset(); B.defer_result = true;
	{ auto o = MakeFlip(FlipVariant::Label); o.dst = 0; Flip f(&g_r, &g_ports, FlipConfig{}, Hooks()); f.ExecFlip(o); }
	CHECK_EQ(B.deferred_calls, 0);
}

void T_label_interrupt() {
	// bad event type or cache action: refused before anything happens
	Reset();
	{ Flip f(&g_r, &g_ports, FlipConfig{}, Hooks());
	  auto o = MakeFlip(FlipVariant::LabelInterrupt); o.eop_event_type = 5;
	  CHECK(f.ExecFlip(o, 0x20).status == FlipStatus::BadEopEvent);
	  o = MakeFlip(FlipVariant::LabelInterrupt); o.cache_action = 0x39;
	  CHECK(f.ExecFlip(o, 0x20).status == FlipStatus::BadEopEvent); }
	CHECK(W.log.empty()); CHECK(W.deferred.empty());
	// deferred label raises the interrupt itself: the flip closure only completes the flip
	Reset(); B.defer_result = true;
	{ Flip f(&g_r, &g_ports, FlipConfig{}, Hooks()); f.ExecFlip(MakeFlip(FlipVariant::LabelInterrupt), 0x21); }
	CHECK(B.last_interrupt); CHECK_EQ(B.written, 0);
	RunDeferred();
	CHECK_EQ(Joined(), std::string("label-deferred;submit 3,2,1,77;flush;after;complete 1;"));
	// not deferred: label now, flip completes first, then the interrupt with context 0
	Reset(); B.defer_result = false;
	{ Flip f(&g_r, &g_ports, FlipConfig{}, Hooks()); f.ExecFlip(MakeFlip(FlipVariant::LabelInterrupt), 0x21); }
	CHECK_EQ(B.written, 1); CHECK_EQ(W.deferred.size(), 1u);
	RunDeferred();
	CHECK_EQ(Joined(), std::string("label-not-deferred;label-now;submit 3,2,1,77;flush;after;complete 1;interrupt 33,0;"));
}

void T_plan_table() { // the rows this part runs are the ones front_eop.h states
	using namespace Keel::Front;
	for (auto v : {EopVariant::OnlyFlip, EopVariant::Flip32, EopVariant::InterruptWriteBackFlip32}) {
		const auto p = EopPlanFor(v); CHECK(p.flip); CHECK(!p.barrier); CHECK(!p.eop_kind);
	}
	CHECK(EopPlanFor(EopVariant::InterruptWriteBackFlip32).interrupt);
	CHECK(!EopPlanFor(EopVariant::Flip32).interrupt);
}

void T_queue_full() {
	Reset(); W.submit_results_full = 3;
	Flip f(&g_r, &g_ports, FlipConfig{}, Hooks());
	auto r = f.SubmitFlipRequest(0, 1, 0, 0);
	CHECK(r.status == FlipStatus::Ok); CHECK_EQ(r.queue_full_waits, 3u); CHECK_EQ(W.slot_waits, 3); CHECK_EQ(r.request_id, 1u);
	Reset(); W.submit_error = -2144796673; // some other SCE error: not retried
	r = f.SubmitFlipRequest(0, 1, 0, 0);
	CHECK(r.status == FlipStatus::SubmitFailed); CHECK_EQ(r.sce_error, -2144796673); CHECK_EQ(W.slot_waits, 0);
	Reset(); W.submit_zero_id = true;
	CHECK(f.SubmitFlipRequest(0, 1, 0, 0).status == FlipStatus::SubmitFailed);
	Reset(); W.submit_results_full = 1000000; FlipConfig c; c.queue_full_retries = 5; Flip g(&g_r, &g_ports, c, Hooks());
	r = g.SubmitFlipRequest(0, 1, 0, 0); CHECK(r.status == FlipStatus::QueueStuck); CHECK_EQ(W.slot_waits, 5);
	// a failed submit through ExecFlip records nothing and runs no hook
	Reset(); W.submit_error = -1;
	Flip h(&g_r, &g_ports, FlipConfig{}, Hooks());
	CHECK(h.ExecFlip(MakeFlip(FlipVariant::Plain)).status == FlipStatus::SubmitFailed);
	CHECK(W.deferred.empty()); CHECK_EQ(B.flushes, 0); CHECK_EQ(B.after, 0);
}

void T_cpu_flip() {
	Reset();
	Flip f(&g_r, &g_ports, FlipConfig{}, Hooks());
	CHECK(f.ExecCpuFlip(42).status == FlipStatus::Ok);
	CHECK_EQ(Joined(), std::string("prepare 42;flush;after;"));
	RunDeferred();
	CHECK_EQ(Joined(), std::string("prepare 42;flush;after;complete 42;"));
	// no prepare port: refused, nothing queued
	Reset(); g_ports.flip_prepare = nullptr;
	Flip g(&g_r, &g_ports, FlipConfig{}, Hooks());
	CHECK(g.ExecCpuFlip(1).status == FlipStatus::NoRenderer); CHECK(W.deferred.empty());
}

void T_wait_flip_done() {
	Reset();
	Flip f(&g_r, &g_ports, FlipConfig{}, Hooks());
	FlipWaitState st;
	WaitFlipDoneOp op; op.video_out_handle = 0; op.display_buffer_index = 2;
	CHECK(f.ExecWaitFlipDone(op, st));                 // nothing queued: passes, no flush
	CHECK_EQ(B.flushes, 0); CHECK(!st.suspended);
	f.ExecFlip(MakeFlip(FlipVariant::Plain));           // buffer 2 now has a queued flip
	const int base = B.flushes;
	CHECK(!f.ExecWaitFlipDone(op, st));                // suspends, flushes once
	CHECK_EQ(B.flushes, base + 1); CHECK_EQ(B.suspending_flushes, 1); CHECK(st.suspended);
	CHECK(!f.ExecWaitFlipDone(op, st));                // retry: no second flush
	CHECK(!f.ExecWaitFlipDone(op, st));
	CHECK_EQ(B.flushes, base + 1);
	WaitFlipDoneOp other = op; other.display_buffer_index = 1; FlipWaitState st2;
	CHECK(f.ExecWaitFlipDone(other, st2));             // another buffer is not waited for
	RunDeferred();                                      // the flip completes
	CHECK(f.ExecWaitFlipDone(op, st)); CHECK(!st.suspended);
	// the next suspension flushes again
	f.ExecFlip(MakeFlip(FlipVariant::Plain));
	CHECK(!f.ExecWaitFlipDone(op, st)); CHECK_EQ(B.suspending_flushes, 2);
	// without flip_pending the plain flip_done answers
	Reset(); g_ports.flip_pending = nullptr;
	Flip g(&g_r, &g_ports, FlipConfig{}, Hooks()); FlipWaitState s3;
	g.ExecFlip(MakeFlip(FlipVariant::Plain));
	CHECK(!g.ExecWaitFlipDone(op, s3)); RunDeferred(); CHECK(g.ExecWaitFlipDone(op, s3));
}

void T_watermark() {
	// off: no watermark, a wait sees every queued flip
	Reset();
	{ Flip f(&g_r, &g_ports, FlipConfig{}, Hooks()); CHECK_EQ(f.TakeWatermark(), UINT64_MAX); }
	// on: the id the next request gets
	Reset(); FlipConfig c; c.watermark = true;
	Flip f(&g_r, &g_ports, c, Hooks());
	f.ExecFlip(MakeFlip(FlipVariant::Plain));           // id 1 (before the buffer was submitted)
	WaitFlipDoneOp op; op.video_out_handle = 0; op.display_buffer_index = 2;
	op.flip_watermark = f.TakeWatermark();              // 2
	CHECK_EQ(op.flip_watermark, 2u);
	f.ExecFlip(MakeFlip(FlipVariant::Plain));           // id 2: requested after the submission, newer than the wait
	FlipWaitState st;
	CHECK(!f.ExecWaitFlipDone(op, st));                 // id 1 still counts
	// complete id 1 only
	{ auto d = W.deferred; W.deferred.clear(); W.kinds.clear(); d[0].first(d[0].second); /* leave 2nd */ W.deferred.push_back(d[1]); }
	CHECK(f.ExecWaitFlipDone(op, st));                  // id 2 is newer than the watermark: passes
	WaitFlipDoneOp all = op; all.flip_watermark = UINT64_MAX; FlipWaitState s2;
	CHECK(!f.ExecWaitFlipDone(all, s2));                // without a watermark id 2 would block it
	// no port: disabled even when configured
	Reset(); g_ports.flip_next_request_id = nullptr; Flip g(&g_r, &g_ports, c, Hooks()); CHECK_EQ(g.TakeWatermark(), UINT64_MAX);
}

void T_no_renderer() {
	Reset();
	Flip f(nullptr, &g_ports, FlipConfig{}, Hooks());
	CHECK(f.ExecFlip(MakeFlip(FlipVariant::Plain)).status == FlipStatus::NoRenderer); CHECK(W.log.empty());
	Reset(); g_r.defer_priority = nullptr;
	Flip g(&g_r, &g_ports, FlipConfig{}, Hooks());
	CHECK(g.ExecFlip(MakeFlip(FlipVariant::Plain)).status == FlipStatus::NoRenderer);
}

// Two threads: the recorder submits flips and polls WAIT_FLIP_DONE, the completion runner runs the closures. Run under
// -fsanitize=thread (CPFLAGS) to check the pending/complete handshake has no race.
void T_threads() {
	Reset();
	std::atomic<bool> stop{false}; std::atomic<int> completed{0};
	g_r.defer_priority = [](void (*fn)(void*), void* a, DeferKind) { std::lock_guard<std::mutex> l(W.m); W.deferred.push_back({fn, a}); };
	Flip f(&g_r, &g_ports, FlipConfig{}, Hooks());
	std::thread runner([&] {
		while (!stop.load()) {
			std::pair<void (*)(void*), void*> p{nullptr, nullptr};
			{ std::lock_guard<std::mutex> l(W.m); if (!W.deferred.empty()) { p = W.deferred.front(); W.deferred.erase(W.deferred.begin()); } }
			if (p.first) { p.first(p.second); completed++; } else std::this_thread::yield();
		}
	});
	FlipWaitState st; WaitFlipDoneOp op; op.display_buffer_index = 2;
	for (int n = 0; n < 500; n++) {
		f.ExecFlip(MakeFlip(FlipVariant::Plain));
		while (!f.ExecWaitFlipDone(op, st)) std::this_thread::yield();
	}
	stop = true; runner.join();
	CHECK_EQ(completed.load(), 500); CHECK(W.queued_ids.empty());
}
} // namespace

int main() {
	T_decode(); T_plain(); T_label_forms(); T_label_interrupt(); T_plan_table(); T_queue_full(); T_cpu_flip();
	T_wait_flip_done(); T_watermark(); T_no_renderer(); T_threads();
	return Finish("cp_flip_test");
}
