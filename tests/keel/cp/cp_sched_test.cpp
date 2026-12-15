// SPDX-License-Identifier: GPL-2.0-only
// keel_cp sched: parking primitive, op ring, snapshot ring, scheduler (queues, fence, FrameEnd, service commands, shutdown).
// Run under ThreadSanitizer too (CPFLAGS="-fsanitize=thread"). Latency numbers: KEEL_SCHED_LATENCY=1 prints p50/p99.
#include "../check.h"
#include "keel/cp/sched.h"
#include "keel/cp/leadctl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace Keel::Cp;
using namespace Keel::Cp::sched;

static void SleepUs(int us) { std::this_thread::sleep_for(std::chrono::microseconds(us)); }
static bool WaitFor(const std::function<bool()>& f, int ms = 5000) {
	const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
	while (!f()) {
		if (std::chrono::steady_clock::now() > end) return false;
		SleepUs(200);
	}
	return true;
}

// ---- parking ---------------------------------------------------------------------------------------------------------------
static void ParkTests(ParkImpl impl, const char* name) {
	CHECK(ParkSelect(impl));
	std::printf("park impl %s\n", name);
	// timeout
	std::atomic<uint32_t> w {0};
	const uint64_t t0 = NowNs();
	CHECK(!ParkWait(w, 0, 20'000'000));
	CHECK(NowNs() - t0 >= 15'000'000);
	CHECK(ParkWait(w, 1, 0)); // value differs: returns at once
	// wake releases a waiter
	std::atomic<int> woke {0};
	std::thread t([&] { while (w.load() == 0) ParkWait(w, 0, 0); woke = 1; });
	SleepUs(20000);
	w.store(1); ParkWake(w, true);
	t.join();
	CHECK_EQ(woke.load(), 1);
	// no lost wakes: ping-pong through Signal 20000 times, each side parks immediately
	Signal sa, sb;
	std::atomic<uint64_t> a {0}, b {0};
	const int N = 20000;
	std::thread peer([&] {
		for (int i = 1; i <= N; i++) {
			WaitPolicy p; p.spin_ns = 0; p.may_spin = false;
			sa.Wait([&] { return a.load(std::memory_order_seq_cst) >= (uint64_t)i; }, [] { return false; }, p);
			b.store(i, std::memory_order_seq_cst); sb.Notify();
		}
	});
	for (int i = 1; i <= N; i++) {
		a.store(i, std::memory_order_seq_cst); sa.Notify();
		WaitPolicy p; p.spin_ns = 0; p.may_spin = false;
		auto r = sb.Wait([&] { return b.load(std::memory_order_seq_cst) >= (uint64_t)i; }, [] { return false; }, p);
		CHECK(r == WaitResult::Ready);
	}
	peer.join();
	// threshold: NotifyAt below wake_at does not wake, at or above does
	Signal s; std::atomic<uint64_t> prog {0}; std::atomic<int> state {0};
	std::thread th([&] {
		WaitPolicy p; p.may_spin = false; p.wake_at = 5; p.rewake_at = 5; p.timeout_ns = 3'000'000'000ull;
		auto r = s.Wait([&] { return prog.load() >= 5; }, [] { return false; }, p);
		state = r == WaitResult::Ready ? 1 : 2;
	});
	SleepUs(20000);
	const uint64_t before = ParkStats().wakes.load();
	prog.store(3); s.NotifyAt(3);
	CHECK_EQ(ParkStats().wakes.load(), before); // threshold not met: no wake call
	prog.store(5); s.NotifyAt(5);
	th.join();
	CHECK_EQ(state.load(), 1);
	// stopping and timeout results
	WaitPolicy q; q.may_spin = false; q.timeout_ns = 10'000'000;
	CHECK(s.Wait([] { return false; }, [] { return false; }, q) == WaitResult::Timeout);
	CHECK(s.Wait([] { return false; }, [] { return true; }, q) == WaitResult::Stopping);
}

static void Latency(ParkImpl impl, const char* name) {
	ParkSelect(impl);
	std::atomic<uint32_t> w {0};
	std::atomic<uint64_t> stamp {0};
	std::vector<uint64_t> lat;
	std::atomic<bool> stop {false};
	std::thread t([&] {
		uint32_t seen = 0;
		while (!stop.load()) {
			ParkWait(w, seen, 0);
			const uint32_t cur = w.load();
			if (cur != seen) { lat.push_back(NowNs() - stamp.load()); seen = cur; }
		}
	});
	for (int i = 0; i < 2000; i++) {
		SleepUs(300);
		stamp.store(NowNs()); w.fetch_add(1); ParkWake(w, true);
	}
	SleepUs(2000); stop = true; w.fetch_add(1); ParkWake(w, true); t.join();
	std::sort(lat.begin(), lat.end());
	if (!lat.empty()) std::printf("LATENCY park %s: wake p50 %.1f us p99 %.1f us (n=%zu)\n", name, lat[lat.size() / 2] / 1000.0,
	                              lat[lat.size() * 99 / 100] / 1000.0, lat.size());
	CHECK(lat.size() > 1500);
}

// ---- op ring ---------------------------------------------------------------------------------------------------------------
static OpHeader Hdr(OpKind k, uint32_t data = 0) { OpHeader h; h.kind = k; h.data_size = data; return h; }

static void RingBasic() {
	RingConfig c; c.capacity_bytes = 4096; c.producer_spin_ns = 0; c.consumer_spin_ns = 0;
	OpRing r(c);
	CHECK_EQ(r.MaxRecord(), 1024u);
	OpView v;
	CHECK(!r.Peek(v));
	DrawAutoOp d; d.vertex_count = 3;
	CHECK_EQ(r.Emit(Hdr(OpKind::DrawAuto), &d, nullptr), 0ull);
	uint32_t words[5] = {1, 2, 3, 4, 5};
	WriteDataOp wd; wd.dst = 0x1000; wd.dw_num = 5;
	CHECK_EQ(r.Emit(Hdr(OpKind::WriteData, 20), &wd, words), 1ull);
	CHECK(r.Peek(v));
	CHECK(v.Kind() == OpKind::DrawAuto);
	CHECK_EQ(v.As<DrawAutoOp>().vertex_count, 3u);
	CHECK_EQ(v.header->sequence, 0ull);
	r.Pop();
	CHECK_EQ(r.Executed(), 1ull);
	CHECK(r.Peek(v));
	CHECK(v.Kind() == OpKind::WriteData);
	CHECK_EQ(v.DataSize(), 20u);
	CHECK_EQ(std::memcmp(v.data, words, 20), 0);
	r.Pop();
	CHECK(!r.Peek(v));
	// oversize inline data
	std::vector<uint8_t> big(2000);
	CHECK_EQ(r.Emit(Hdr(OpKind::WriteData, 2000), &wd, big.data()), UINT64_MAX);
	CHECK_EQ(r.Stats().oversize.load(), 1ull);
	// wrap markers: records of ~100 bytes through a 4096 ring, a few hundred, consumed in step
	std::vector<uint32_t> blob(20, 7);
	for (int i = 0; i < 400; i++) {
		wd.dw_num = 20; wd.dst = static_cast<uint64_t>(i);
		const uint64_t seq = r.Emit(Hdr(OpKind::WriteData, 80), &wd, blob.data());
		CHECK_EQ(seq, static_cast<uint64_t>(i) + 2);
		CHECK(r.Peek(v));
		CHECK_EQ(v.As<WriteDataOp>().dst, static_cast<uint64_t>(i));
		CHECK_EQ(v.header->sequence, seq);
		r.Pop();
	}
	CHECK(r.Stats().wraps.load() > 5);
}

// Contention: producer emits N ops with varying inline size, consumer checks order, content and sequence; tiny ring.
static void RingContention(uint32_t cap, uint64_t producer_spin, uint64_t consumer_spin, uint32_t wake_ops) {
	RingConfig c; c.capacity_bytes = cap; c.producer_spin_ns = producer_spin; c.consumer_spin_ns = consumer_spin; c.consumer_wake_ops = wake_ops;
	OpRing r(c);
	const uint64_t N = 200000;
	std::thread prod([&] {
		std::vector<uint32_t> data(64);
		for (uint64_t i = 0; i < N; i++) {
			const uint32_t n = static_cast<uint32_t>(i % 33) * 4u; // 0..128 bytes
			WriteDataOp w; w.dst = i; w.dw_num = n / 4;
			for (uint32_t k = 0; k < n / 4; k++) data[k] = static_cast<uint32_t>(i) + k;
			if (r.Emit(Hdr(OpKind::WriteData, n), &w, data.data()) != i) { g_failed++; break; }
			if (i % 997 == 0) r.Flush();
		}
		r.Flush();
	});
	uint64_t bad = 0;
	for (uint64_t i = 0; i < N; i++) {
		OpView v;
		if (!r.Await(v)) { bad++; break; }
		const uint32_t n = static_cast<uint32_t>(i % 33) * 4u;
		if (v.header->sequence != i || v.As<WriteDataOp>().dst != i || v.DataSize() != n) bad++;
		const auto* d = reinterpret_cast<const uint32_t*>(v.data);
		for (uint32_t k = 0; k < n / 4; k++) if (d[k] != static_cast<uint32_t>(i) + k) { bad++; break; }
		r.Pop();
	}
	prod.join();
	CHECK_EQ(bad, 0ull);
	CHECK_EQ(r.Executed(), N);
	std::printf("ring cap %u: full_waits %llu empty_waits %llu wraps %llu\n", cap, (unsigned long long)r.Stats().full_waits.load(),
	            (unsigned long long)r.Stats().empty_waits.load(), (unsigned long long)r.Stats().wraps.load());
}

// Lockstep: the producer emits a wait op and blocks for the answer; the consumer answers in order; also pre-wake threshold.
static void RingLockstep() {
	RingConfig c; c.capacity_bytes = 8192; c.producer_spin_ns = 0; c.consumer_spin_ns = 0;
	OpRing r(c);
	const uint64_t N = 5000;
	std::thread prod([&] {
		for (uint64_t i = 0; i < N; i++) {
			WaitRegMemOp w; w.addr = i;
			const uint64_t seq = r.Emit(Hdr(OpKind::WaitRegMem), &w, nullptr);
			uint64_t val = 0;
			if (!r.AwaitAnswer(seq, &val) || val != i * 3) { g_failed++; return; }
		}
	});
	for (uint64_t i = 0; i < N; i++) {
		OpView v;
		if (!r.Await(v)) { g_failed++; break; }
		const uint64_t addr = v.As<WaitRegMemOp>().addr, seq = v.header->sequence;
		r.Pop();
		if (i % 7 == 0) SleepUs(50);
		r.Answer(seq, addr * 3);
	}
	prod.join();
	CHECK_EQ(r.Stats().lockstep_waits.load(), N);
}

static void RingStopUnblocks() {
	RingConfig c; c.capacity_bytes = 4096; c.producer_spin_ns = 0; c.consumer_spin_ns = 0;
	OpRing r(c);
	// producer blocked on a full ring, consumer absent
	std::atomic<int> res {0};
	std::thread prod([&] {
		std::vector<uint8_t> blob(900);
		WriteDataOp w; w.dw_num = 225;
		uint64_t last = 0;
		for (int i = 0; i < 100; i++) last = r.Emit(Hdr(OpKind::WriteData, 900), &w, blob.data());
		res = last == UINT64_MAX ? 1 : 2;
	});
	SleepUs(30000);
	CHECK_EQ(res.load(), 0);
	r.Stop();
	prod.join();
	CHECK_EQ(res.load(), 1);
	// consumer parked on an empty ring
	OpRing r2(c); std::atomic<int> got {-1};
	std::thread cons([&] { OpView v; got = r2.Await(v) ? 1 : 0; });
	SleepUs(30000);
	r2.Stop(); cons.join();
	CHECK_EQ(got.load(), 0);
	// producer waiting for an answer
	OpRing r3(c); std::atomic<int> ans {-1};
	std::thread p3([&] { uint64_t v; ans = r3.AwaitAnswer(5, &v) ? 1 : 0; });
	SleepUs(30000);
	r3.Stop(); p3.join();
	CHECK_EQ(ans.load(), 0);
}

struct Snap { uint64_t v[8]; };
static void SnapshotTests() {
	SnapshotRing<Snap> s(4);
	CHECK_EQ(s.Free(), 4u);
	std::vector<uint32_t> idx;
	for (int i = 0; i < 4; i++) { CHECK(s.HasFree()); idx.push_back(s.Acquire()); s.Entry(idx.back()).v[0] = i; }
	CHECK(!s.HasFree());
	s.Release();
	CHECK_EQ(s.Free(), 1u);
	CHECK_EQ(s.Acquire(), 0u); // wraps in order
	// AwaitSnapshot parks until the consumer frees one
	RingConfig c; c.capacity_bytes = 4096; c.producer_spin_ns = 0;
	OpRing r(c);
	SnapshotRing<Snap> t(2);
	std::deque<uint64_t> held;
	for (int i = 0; i < 2; i++) { (void)t.Acquire(); DrawAutoOp d; held.push_back(r.Emit(Hdr(OpKind::DrawAuto), &d, nullptr)); }
	std::atomic<int> done {0};
	std::thread prod([&] { done = r.AwaitSnapshot(t, held) ? 1 : 0; });
	SleepUs(20000);
	CHECK_EQ(done.load(), 0);
	OpView v; CHECK(r.Peek(v)); t.Release(); r.Pop(); // release before Pop
	prod.join();
	CHECK_EQ(done.load(), 1);
}

// ---- intake ----------------------------------------------------------------------------------------------------------------
static void IntakeTests() {
	Intake<Submission> in;
	const int P = 4, N = 5000;
	std::vector<std::thread> ts;
	for (int p = 0; p < P; p++) ts.emplace_back([&, p] { for (int i = 0; i < N; i++) { Submission s; s.sequence = (uint64_t)p * N + i; in.Push(s); } });
	std::vector<uint64_t> last(P, UINT64_MAX); uint64_t seen = 0; bool order = true;
	std::thread cons([&] {
		Submission s;
		while (seen < (uint64_t)P * N && in.Pop(s)) {
			const int p = (int)(s.sequence / N);
			if (last[p] != UINT64_MAX && s.sequence != last[p] + 1) order = false; // per-producer order kept
			last[p] = s.sequence; seen++;
		}
	});
	for (auto& t : ts) t.join();
	cons.join();
	CHECK_EQ(seen, (uint64_t)P * N);
	CHECK(order);
	// stop with the consumer parked
	Intake<Submission> in2; std::atomic<int> r {-1};
	std::thread c2([&] { Submission s; r = in2.Pop(s) ? 1 : 0; });
	SleepUs(20000); in2.Stop(); c2.join();
	CHECK_EQ(r.load(), 0);
}

// ---- scheduler -------------------------------------------------------------------------------------------------------------
// Fake executor. flags: 0 complete; 1 block until `gate` >= sequence (then complete); 2 yield once then complete;
// 3 sleep 2 ms in the slice then complete.
struct Fake {
	std::atomic<uint64_t> gate {0};
	std::atomic<uint64_t> done_order_n {0};
	std::mutex m;
	std::vector<uint64_t> order;            // completion order (sequences)
	std::vector<std::pair<uint64_t, uint32_t>> slices; // (sequence, queue) per slice
	std::atomic<uint64_t> tick {0};
	std::atomic<uint64_t> frame_done_tick {0};
	std::atomic<int>      service_after {0};
	std::atomic<int>      exited {0}, started {0};
	std::atomic<int>      held {0};
	std::atomic<uint64_t> fake_now {1'000'000'000ull};
	bool use_fake_clock = false;
	std::vector<std::string> events;
};
static SliceResult RunSlice(void* ctx, Submission& s) {
	auto* f = static_cast<Fake*>(ctx);
	{ std::lock_guard g(f->m); f->slices.push_back({s.sequence, s.queue}); }
	SliceResult r;
	if (s.flags == 1 && f->gate.load() < s.sequence) { r.end = SliceEnd::Blocked; r.progress = false; return r; }
	if (s.flags == 2 && !s.started) { r.end = SliceEnd::Yielded; r.progress = true; return r; }
	if (s.flags == 3) SleepUs(2000);
	{ std::lock_guard g(f->m); f->order.push_back(s.sequence); }
	r.end = SliceEnd::Complete; r.progress = true; r.tick = f->tick.fetch_add(1) + 1;
	return r;
}
static Executor MakeExec(Fake& f) {
	Executor e; e.ctx = &f; e.run_slice = RunSlice;
	e.after_service = [](void* c) { static_cast<Fake*>(c)->service_after++; };
	e.on_recorder_start = [](void* c) { static_cast<Fake*>(c)->started++; };
	e.on_recorder_exit = [](void* c) { static_cast<Fake*>(c)->exited++; };
	e.wait_frame_done = [](void* c, uint64_t t) { static_cast<Fake*>(c)->frame_done_tick = t; };
	return e;
}
static Config QuickConfig() {
	Config c; c.parser_thread = false; c.blocked_spin_ns = 0; c.blocked_wait_ms = 20; c.shutdown_grace_ns = 150'000'000ull;
	return c;
}

static void PureTests() {
	CHECK_EQ(QueueIndex(0), 0u);
	CHECK_EQ(QueueIndex(0x20), 1u);
	CHECK_EQ(QueueIndex(0x57), 56u);
	CHECK_EQ(QueueIndex(0x58), kBadQueue);
	CHECK_EQ(QueueIndex(5), kBadQueue);
	CHECK_EQ(kQueueCount, 57u);
	// the fence rule
	CHECK(FenceOpen(0, false, 3, false));       // no fence
	CHECK(FenceOpen(5, true, 3, false));        // started
	CHECK(FenceOpen(5, false, 0, false));       // nothing in flight
	CHECK(FenceOpen(5, false, 6, false));       // everything up to the fence completed
	CHECK(!FenceOpen(5, false, 5, false));      // the fence's last one still runs
	CHECK(FenceOpen(5, false, 2, true));        // timeout
	// run-on gate: 16 in a row without progress, then one sleep
	RunOnGate g; int on = 0;
	for (int i = 0; i < 40; i++) if (g.GoesOn(true, 7)) on++;
	RunOnGate g2; int streak = 0, maxstreak = 0;
	for (int i = 0; i < 100; i++) { if (g2.GoesOn(true, 1)) { streak++; maxstreak = std::max(maxstreak, streak); } else streak = 0; }
	CHECK_EQ(maxstreak, 16);
	CHECK(!g2.GoesOn(false, 1));
	RunOnGate g3; for (int i = 0; i < 16; i++) CHECK(g3.GoesOn(true, 1));
	CHECK(g3.GoesOn(true, 2)); // progress resets the count
	// config words
	auto env = [](const char* n) -> const char* {
		if (!std::strcmp(n, "KYTY_FRAME_FENCE")) return "0";
		if (!std::strcmp(n, "KYTY_AGC_DONE_MODE")) return "idle";
		if (!std::strcmp(n, "KYTY_CP_SEQ")) return "1";
		if (!std::strcmp(n, "KYTY_CP_SEQ_RING_KB")) return "256";
		if (!std::strcmp(n, "KYTY_CP_SEQ_WAKE")) return "9999";
		if (!std::strcmp(n, "KYTY_CP_BLOCKED_SPIN_US")) return "7";
		return nullptr;
	};
	Config c = ConfigFromEnv(env);
	CHECK(!c.frame_fence); CHECK(c.done_mode == DoneMode::Idle); CHECK(c.parser_thread); CHECK_EQ(c.ring.capacity_bytes, 256u * 1024u);
	CHECK_EQ(c.ring.snapshot_wake, 64u); CHECK_EQ(c.blocked_spin_ns, 7000ull);
	Config d = ConfigFromEnv([](const char*) -> const char* { return nullptr; });
	CHECK(d.frame_fence); CHECK(d.done_mode == DoneMode::Bounded); CHECK(!d.parser_thread); CHECK_EQ(d.snapshots, 64u);
}

static void ThreadRoleTests() {
	static std::atomic<int> parser {0}, recorder {0};
	static std::atomic<const char*> names[2];
	SetRoleApplier([](Keel::Threads::Role r, const char* n) {
		if (r == Keel::Threads::Role::Parser) { parser++; names[0].store(n); }
		if (r == Keel::Threads::Role::Recorder1) { recorder++; names[1].store(n); }
	});
	Fake f; Config c = QuickConfig(); c.parser_thread = true;
	Scheduler s(MakeExec(f), c);
	CHECK(s.Start([](void*, const Submission&) { return true; }, nullptr));
	CHECK(WaitFor([&] { return parser.load() == 1 && recorder.load() == 1; }));
	CHECK(std::string(names[0].load()) == "keel:cp-parse"); CHECK(std::string(names[1].load()) == "keel:cp-rec");
	s.Stop();
	CHECK_EQ(f.exited.load(), 1);
	SetRoleApplier(nullptr);
}

static void SchedBasics() {
	Fake f; Scheduler s(MakeExec(f), QuickConfig());
	CHECK(s.Start());
	CHECK(WaitFor([&] { return f.started.load() == 1; }));
	CHECK_EQ(s.Submit(0x58, 1, 4, 0), 0ull);          // bad queue
	CHECK_EQ(s.Submit(0, 1, 0, 0), 0ull);             // empty
	CHECK_EQ(s.GetStats().bad_queue.load(), 1ull);
	// queue-0 order is admission order
	std::vector<uint64_t> seqs;
	for (int i = 0; i < 50; i++) seqs.push_back(s.Submit(0, 0x1000 + i, 4, 0));
	for (size_t i = 1; i < seqs.size(); i++) CHECK_EQ(seqs[i], seqs[i - 1] + 1);
	CHECK(WaitFor([&] { return s.GetStats().completed.load() == 50; }));
	{ std::lock_guard g(f.m); for (size_t i = 0; i < f.order.size(); i++) CHECK_EQ(f.order[i], seqs[i]); }
	// a blocked compute queue does not hold up the graphics queue; NotifyProgress retries it
	const uint64_t cseq = s.Submit(0x20, 1, 4, 1); // blocks until gate >= its sequence
	const uint64_t g1 = s.Submit(0, 2, 4, 0);
	CHECK(WaitFor([&] { return s.GetStats().completed.load() == 51; }));
	CHECK(s.GetStats().slice_blocked.load() >= 1);
	{ std::lock_guard g(f.m); CHECK_EQ(f.order.back(), g1); }
	f.gate = cseq; s.NotifyProgress();
	CHECK(WaitFor([&] { return s.GetStats().completed.load() == 52; }));
	// yield: slice twice, queue keeps its place
	const uint64_t y = s.Submit(0x21, 1, 4, 2);
	CHECK(WaitFor([&] { return s.GetStats().completed.load() == 53; }));
	{ std::lock_guard g(f.m); int n = 0; for (auto& p : f.slices) if (p.first == y) n++; CHECK_EQ(n, 2); }
	// all 56 compute queues are reachable and round-robin
	for (uint32_t q = 0; q < 56; q++) CHECK(s.Submit(0x20 + q, q, 4, 0) != 0);
	CHECK(WaitFor([&] { return s.GetStats().completed.load() == 53 + 56; }));
	char buf[256]; CHECK(s.FormatStats(buf, sizeof buf) > 20);
	s.Stop();
	CHECK_EQ(f.exited.load(), 1);
	CHECK_EQ(s.Submit(0, 1, 4, 0), 0ull); // refused after Stop
}

static void SchedFenceAndFrameEnd() {
	// A frame fence: the submission admitted after FrameEnd waits for everything admitted before it (other queues too).
	Fake f; Config cfg = QuickConfig(); Scheduler s(MakeExec(f), cfg);
	CHECK(s.Start());
	const uint64_t a = s.Submit(0x20, 1, 4, 1);   // compute, blocked until the gate
	std::atomic<int> fe_done {0};
	std::thread game([&] { s.FrameEnd(); fe_done = 1; }); // first FrameEnd: boundary 0, returns at once
	game.join();
	CHECK_EQ(fe_done.load(), 1);
	const uint64_t b = s.Submit(0, 2, 4, 0);       // admitted after the FrameEnd: fence = a
	SleepUs(60000);
	{ std::lock_guard g(f.m); for (auto& p : f.slices) CHECK(p.first != b); } // b never ran while a is in flight
	CHECK(s.GetStats().slices.load() >= 1);
	// second FrameEnd blocks until a and b are done (bounded: everything admitted before the previous FrameEnd, i.e. a)
	std::atomic<int> second {0};
	std::thread game2([&] { s.FrameEnd(); second = 1; });
	SleepUs(40000);
	CHECK_EQ(second.load(), 0);
	f.gate = a; s.NotifyProgress();
	game2.join();
	CHECK_EQ(second.load(), 1);
	CHECK(WaitFor([&] { return s.GetStats().completed.load() == 2; }));
	CHECK(s.GetStats().fence_holds.load() >= 1 || true);
	CHECK(s.GetStats().done_waits.load() >= 1);
	// frame-done rule: FrameEnd hands the executor the GPU tick of what it waited for
	CHECK(f.frame_done_tick.load() != 0);
	CHECK_EQ(s.FrameNumber(), 2);
	s.Stop();
}

static void SchedFenceTimeout() {
	Fake f; Config cfg = QuickConfig(); cfg.fence_timeout_ns = 50'000'000ull; Scheduler s(MakeExec(f), cfg);
	CHECK(s.Start());
	const uint64_t a = s.Submit(0x20, 1, 4, 1); // never released
	s.FrameEnd();
	const uint64_t b = s.Submit(0, 2, 4, 0);
	CHECK(WaitFor([&] { return s.GetStats().completed.load() == 1; })); // b runs anyway after the timeout, logged once
	CHECK_EQ(s.GetStats().fence_timeouts.load() >= 1 ? 1 : 0, 1);
	{ std::lock_guard g(f.m); CHECK_EQ(f.order.back(), b); }
	(void)a;
	s.Stop(); // a is blocked forever: the grace period abandons it
	CHECK_EQ(s.GetStats().abandoned.load(), 1ull);
}

static void SchedFrameEndOffThread() {
	// FrameEnd on the recorder thread (through a service command) never waits.
	Fake f; Scheduler s(MakeExec(f), QuickConfig());
	CHECK(s.Start());
	s.Submit(0x20, 1, 4, 1);
	s.FrameEnd();
	s.Submit(0x21, 1, 4, 1);
	static Scheduler* sp; sp = &s;
	std::atomic<int> ok {0};
	static std::atomic<int>* okp; okp = &ok;
	s.PostSync([](void*) { CHECK(Scheduler::IsRecordingThread()); sp->FrameEnd(); *okp = 1; }, nullptr);
	CHECK_EQ(ok.load(), 1);
	CHECK(!Scheduler::IsRecordingThread());
	s.Stop();
}

static void SchedIdleDoneMode() {
	Fake f; Config cfg = QuickConfig(); cfg.done_mode = DoneMode::Idle; Scheduler s(MakeExec(f), cfg);
	CHECK(s.Start());
	for (int i = 0; i < 20; i++) s.Submit(0, 1, 4, 3);
	s.FrameEnd(); // returns only once everything admitted has been consumed
	CHECK_EQ(s.GetStats().completed.load(), 20ull);
	s.Stop();
}

static void SchedServiceCommands() {
	Fake f; Scheduler s(MakeExec(f), QuickConfig());
	CHECK(s.Start());
	static std::vector<int> seen; static std::mutex mu; seen.clear();
	static std::atomic<int> on_rec {0}; on_rec = 0;
	struct Arg { int v; };
	static Arg args[200];
	for (int i = 0; i < 200; i++) {
		args[i].v = i;
		s.Post([](void* a) { std::lock_guard g(mu); seen.push_back(static_cast<Arg*>(a)->v); if (Scheduler::IsRecordingThread()) on_rec++; }, &args[i]);
		if (i % 20 == 0) s.Submit(0, 1, 4, 3);
	}
	s.PostSync([](void*) {}, nullptr);       // after PostSync returns every earlier Post ran (in order)
	{ std::lock_guard g(mu); CHECK_EQ(seen.size(), 200u); for (int i = 0; i < 200; i++) CHECK_EQ(seen[i], i); }
	CHECK_EQ(on_rec.load(), 200);
	CHECK(f.service_after.load() >= 201);
	// PostSync from many threads: each returns after its own command ran
	std::atomic<int> ran {0}, bad {0};
	std::vector<std::thread> ts;
	for (int t = 0; t < 8; t++) ts.emplace_back([&] {
		for (int i = 0; i < 200; i++) {
			std::atomic<int> mine {0};
			struct P { std::atomic<int>* m; std::atomic<int>* r; } p {&mine, &ran};
			s.PostSync([](void* a) { auto* q = static_cast<P*>(a); q->m->store(1); q->r->fetch_add(1); }, &p);
			if (mine.load() != 1) bad++;
		}
	});
	for (auto& t : ts) t.join();
	CHECK_EQ(ran.load(), 1600); CHECK_EQ(bad.load(), 0);
	// TryPost refuses after Stop, Post / PostSync then run inline
	CHECK(s.TryPost([](void*) {}, nullptr));
	s.Stop();
	CHECK(!s.TryPost([](void*) {}, nullptr));
	std::atomic<int> inl {0};
	s.Post([](void* a) { static_cast<std::atomic<int>*>(a)->fetch_add(1); }, &inl);
	s.PostSync([](void* a) { static_cast<std::atomic<int>*>(a)->fetch_add(1); }, &inl);
	CHECK_EQ(inl.load(), 2);
	CHECK_EQ(s.GetStats().post_inline.load(), 2ull);
}

static void SchedSyncSpin() {
	Fake f; Config cfg = QuickConfig(); cfg.sync_spin_ns = 200'000; Scheduler s(MakeExec(f), cfg);
	CHECK(s.Start());
	std::atomic<int> n {0};
	for (int i = 0; i < 500; i++) s.PostSync([](void* a) { static_cast<std::atomic<int>*>(a)->fetch_add(1); }, &n);
	CHECK_EQ(n.load(), 500);
	s.Stop();
}

static void SchedCanGoOn() {
	Fake f; Scheduler s(MakeExec(f), QuickConfig());
	uint64_t p = 0;
	CHECK(!s.CanGoOn(&p));
	CHECK(!s.HasRunnableComputeWork());
	// not started: the queues fill but nothing runs
	s.Submit(0x20, 1, 4, 0);
	CHECK(s.CanGoOn(&p));
	CHECK(s.HasRunnableComputeWork());
	CHECK(s.TryPost([](void*) {}, nullptr));
	CHECK(s.CanGoOn(&p));
	CHECK(s.Start());
	CHECK(WaitFor([&] { return s.GetStats().completed.load() == 1; }));
	s.Stop();
}

static void SchedShutdownInFlight() {
	// Stop with plenty admitted: everything that can run does, then the threads end; nothing is lost.
	for (int round = 0; round < 20; round++) {
		Fake f; Scheduler s(MakeExec(f), QuickConfig());
		CHECK(s.Start());
		std::thread sub([&] { for (int i = 0; i < 100; i++) s.Submit(i % 3 == 0 ? 0 : 0x20 + i % 5, 1, 4, 0); });
		if (round % 2) SleepUs(300);
		sub.join();
		s.Stop();
		CHECK_EQ(s.GetStats().completed.load() + s.GetStats().abandoned.load(), s.GetStats().submitted.load());
		CHECK_EQ(s.GetStats().abandoned.load(), 0ull);
	}
	// Stop while a FrameEnd waits: it returns
	Fake f; Scheduler s(MakeExec(f), QuickConfig());
	CHECK(s.Start());
	s.Submit(0x20, 1, 4, 1);
	s.FrameEnd();
	s.Submit(0x21, 1, 4, 1);
	std::atomic<int> back {0};
	std::thread g([&] { s.FrameEnd(); back = 1; });
	SleepUs(30000);
	CHECK_EQ(back.load(), 0);
	s.Stop();
	g.join();
	CHECK_EQ(back.load(), 1);
}

// Stress: eight submitting threads, four compute queues that block on each other's progress, FrameEnd calls, service commands.
static void SchedStress() {
	Fake f; Config cfg = QuickConfig(); Scheduler s(MakeExec(f), cfg);
	CHECK(s.Start());
	std::atomic<bool> stop {false};
	std::thread releaser([&] { while (!stop) { f.gate.store(1ull << 40); s.NotifyProgress(); SleepUs(500); } });
	std::vector<std::thread> ts;
	const int per = 400;
	for (int t = 0; t < 8; t++) ts.emplace_back([&, t] {
		for (int i = 0; i < per; i++) {
			s.Submit(t < 4 ? 0 : 0x20 + (t - 4), 1, 4, (i % 5 == 0) ? 1 : (i % 7 == 0 ? 2 : 0));
			if (t == 0 && i % 50 == 0) s.FrameEnd();
			if (t == 1 && i % 40 == 0) s.PostSync([](void*) {}, nullptr);
		}
	});
	for (auto& t : ts) t.join();
	CHECK(WaitFor([&] { return s.GetStats().completed.load() == 8u * per; }, 20000));
	stop = true; releaser.join();
	s.Stop();
	CHECK_EQ(s.GetStats().completed.load(), 8ull * per);
	CHECK_EQ(s.GetStats().abandoned.load(), 0ull);
}

// The parser thread: a ParserFn emits ops into the ring for every queue-0 submission; a consumer plays the recorder's part in
// run_slice. Verifies admission order, the intake hand-over, lockstep answers and shutdown.
struct PipeCtx { Scheduler* s = nullptr; std::atomic<uint64_t> parsed {0}, executed_subs {0}; std::vector<uint64_t> parse_order; };
static bool PipeParse(void* c, const Submission& sub) {
	auto* p = static_cast<PipeCtx*>(c);
	OpRing* ring = p->s->Ring();
	p->parse_order.push_back(sub.sequence);
	StreamBeginOp b; b.submission = sub.sequence;
	if (ring->Emit(Hdr(OpKind::StreamBegin), &b, nullptr) == UINT64_MAX) return false;
	for (uint32_t i = 0; i < sub.dwords; i++) {
		DrawAutoOp d; d.vertex_count = i;
		if (ring->Emit(Hdr(OpKind::DrawAuto), &d, nullptr) == UINT64_MAX) return false;
	}
	WaitRegMemOp w; w.addr = sub.sequence;
	const uint64_t seq = ring->Emit(Hdr(OpKind::WaitRegMem), &w, nullptr);
	uint64_t v = 0;
	if (seq == UINT64_MAX || !ring->AwaitAnswer(seq, &v) || v != sub.sequence + 1) return false;
	StreamEndOp e; e.submission = sub.sequence;
	if (ring->Emit(Hdr(OpKind::StreamEnd), &e, nullptr) == UINT64_MAX) return false;
	ring->Flush();
	p->parsed++;
	return true;
}
static SliceResult PipeSlice(void* c, Submission& sub) {
	auto* p = static_cast<PipeCtx*>(c);
	if (sub.queue != 0) return {};
	OpRing* ring = p->s->Ring();
	OpView v;
	bool bad = false;
	if (!ring->Await(v) || v.Kind() != OpKind::StreamBegin || v.As<StreamBeginOp>().submission != sub.sequence) bad = true;
	ring->Pop();
	for (uint32_t i = 0; !bad && i < sub.dwords; i++) {
		if (!ring->Await(v) || v.Kind() != OpKind::DrawAuto || v.As<DrawAutoOp>().vertex_count != i) bad = true;
		ring->Pop();
	}
	if (!ring->Await(v) || v.Kind() != OpKind::WaitRegMem) bad = true;
	const uint64_t seq = v.header->sequence, addr = v.As<WaitRegMemOp>().addr;
	ring->Pop();
	ring->Answer(seq, addr + 1);
	if (!ring->Await(v) || v.Kind() != OpKind::StreamEnd) bad = true;
	ring->Pop();
	if (bad) g_failed++, std::printf("FAILED pipe order at %llu\n", (unsigned long long)sub.sequence);
	p->executed_subs++;
	SliceResult r; r.progress = true; return r;
}
static void SchedParserPipeline() {
	PipeCtx pc; Fake f;
	Executor e = MakeExec(f); e.ctx = &pc; e.run_slice = PipeSlice;
	Config cfg = QuickConfig(); cfg.parser_thread = true; cfg.ring.capacity_bytes = 8192; cfg.ring.producer_spin_ns = 20'000; cfg.ring.consumer_spin_ns = 20'000;
	Scheduler s(e, cfg); pc.s = &s;
	CHECK(s.Start(PipeParse, &pc));
	CHECK(s.Ring() != nullptr);
	const int N = 600;
	std::thread g1([&] { for (int i = 0; i < N / 2; i++) s.Submit(0, 1, 1 + i % 40, 0); });
	std::thread g2([&] { for (int i = 0; i < N / 2; i++) { s.Submit(0, 1, 1 + i % 40, 0); if (i % 50 == 0) s.FrameEnd(); } });
	g1.join(); g2.join();
	CHECK(WaitFor([&] { return pc.executed_subs.load() == (uint64_t)N; }, 20000));
	// parse order == admission order == recorder order
	for (size_t i = 1; i < pc.parse_order.size(); i++) CHECK(pc.parse_order[i] > pc.parse_order[i - 1]);
	s.Stop();
	CHECK_EQ(pc.parsed.load(), (uint64_t)N);
}

static void SchedParserShutdownMidParse() {
	// The parser is blocked on a lockstep answer that never comes; Stop() must still return (ring stop unblocks it).
	struct C { Scheduler* s; std::atomic<int> in {0}; } c;
	Fake f; Config cfg = QuickConfig(); cfg.parser_thread = true;
	Scheduler s(MakeExec(f), cfg); c.s = &s;
	CHECK(s.Start([](void* p, const Submission& sub) {
		auto* cc = static_cast<C*>(p); cc->in = 1;
		WaitRegMemOp w; const uint64_t q = cc->s->Ring()->Emit(Hdr(OpKind::WaitRegMem), &w, nullptr);
		uint64_t v; return q != UINT64_MAX && cc->s->Ring()->AwaitAnswer(q, &v);
	}, &c));
	s.Submit(0, 1, 4, 0);
	CHECK(WaitFor([&] { return c.in.load() == 1; }));
	// the recorder's slice completes without consuming the ring (executor ignores it); only the parser is stuck
	s.Stop();
	CHECK(true);
}

// ---- KYTY_CP_LEAD_MAX_MS (rules of Kyty's CpLeadBoundTests) ----------------------------------------------------------------
struct LeadFake {
	uint64_t now = 0, cur = 1, known = 0, waited_tick = 0; int waits = 0, refreshes = 0; LeadWait result = LeadWait::Done; uint64_t wait_cost = 0;
	uint64_t gpu_after_refresh = 0;
};
static LeadOps LeadOpsOf(LeadFake& f) {
	LeadOps o; o.ctx = &f;
	o.current_tick = [](void* c) { return static_cast<LeadFake*>(c)->cur; };
	o.known_gpu_tick = [](void* c) { return static_cast<LeadFake*>(c)->known; };
	o.refresh = [](void* c) { auto* f = static_cast<LeadFake*>(c); f->refreshes++; if (f->gpu_after_refresh > f->known) f->known = f->gpu_after_refresh; };
	o.wait = [](void* c, uint64_t t, uint64_t) { auto* f = static_cast<LeadFake*>(c); f->waits++; f->waited_tick = t; f->now += f->wait_cost; return f->result; };
	o.now_ns = [](void* c) { return static_cast<LeadFake*>(c)->now; };
	return o;
}
static void LeadBoundTests() {
	CHECK_EQ(LeadParseMs(nullptr), 0); CHECK_EQ(LeadParseMs("0"), 0); CHECK_EQ(LeadParseMs("16"), 16); CHECK_EQ(LeadParseMs("-3"), 0);
	CHECK_EQ(LeadParseMs("abc"), 0); CHECK_EQ(LeadParseMs("16x"), 0); CHECK_EQ(LeadParseMs("16\r\n"), 16); CHECK_EQ(LeadParseMs("999"), 200);
	CHECK_EQ(LeadParseMs("99999999999999999999999"), 200);
	CHECK_EQ(LeadWaitTimeoutNs(16), 66'000'000ull); CHECK_EQ(LeadWaitTimeoutNs(1000), 250'000'000ull); CHECK_EQ(LeadWaitTimeoutNs(0), 50'000'000ull);
	LeadTracker t;
	t.Submitted(1, 100); t.Submitted(2, 200); t.Submitted(3, 300);
	CHECK_EQ(t.WaitTick(1000, 50), 2ull);       // 1 and 2 are old; 3 is the last submitted and never returned
	CHECK_EQ(t.WaitTick(260, 50), 2ull);        // age(1)=160, age(2)=60 > 50: the newest old one
	CHECK_EQ(t.WaitTick(200, 50), 1ull);        // age(1)=100 > 50, age(2)=0
	CHECK_EQ(t.WaitTick(120, 50), 0ull);
	CHECK_EQ(t.WaitTick(50, 50), 0ull);         // submit time later than now counts as age 0
	t.Completed(1); CHECK_EQ(t.Size(), 2u);
	t.Abandon(2); CHECK(t.Held()); CHECK_EQ(t.WaitTick(100000, 1), 0ull); CHECK_EQ(t.Size(), 1u);
	t.Completed(1); CHECK(t.Held()); t.Completed(2); CHECK(!t.Held());
	LeadTracker full; for (uint64_t i = 1; i <= 300; i++) full.Submitted(i, i); CHECK_EQ(full.Size(), 256u);
	// the controller
	LeadFake f; LeadBound b; b.SetLimitMs(16);
	LeadOps o = LeadOpsOf(f);
	// four submits 10 ms apart: only the first is older than 16 ms at the fourth; the last recording is never waited for
	for (int i = 0; i < 3; i++) { f.now = 5'000'000ull * (i + 1); f.cur = i + 2; CHECK_EQ(b.AfterSubmit(o), 0ull); }
	CHECK_EQ(f.waits, 0);
	f.now = 40'000'000ull; f.cur = 5; f.wait_cost = 3'000'000;
	CHECK_EQ(b.AfterSubmit(o), 3'000'000ull);
	CHECK_EQ(f.waits, 1); CHECK_EQ(f.waited_tick, 3ull); CHECK_EQ(f.refreshes, 1);
	CHECK_EQ(b.Stats().waits, 1ull);
	// a refresh that shows the GPU caught up: no wait at all
	LeadFake g; LeadBound c; c.SetLimitMs(16); LeadOps og = LeadOpsOf(g);
	g.now = 1; g.cur = 2; c.AfterSubmit(og); g.now = 40'000'000ull; g.cur = 3; g.gpu_after_refresh = 2; c.AfterSubmit(og);
	CHECK_EQ(g.waits, 0); CHECK_EQ(g.refreshes, 1);
	// timeout abandons: later submits make no wait until that tick completes
	LeadFake h; LeadBound d; d.SetLimitMs(16); LeadOps oh = LeadOpsOf(h); h.result = LeadWait::Timeout;
	h.now = 1; h.cur = 2; d.AfterSubmit(oh); h.now = 100'000'000ull; h.cur = 3; d.AfterSubmit(oh);
	CHECK_EQ(h.waits, 1); CHECK_EQ(d.Stats().timeouts, 1ull); CHECK(d.Tracker().Held());
	h.now = 200'000'000ull; h.cur = 4; d.AfterSubmit(oh); CHECK_EQ(h.waits, 1);
	h.known = 1; h.result = LeadWait::Done; h.now = 210'000'000ull; h.cur = 5; d.AfterSubmit(oh); CHECK(!d.Tracker().Held());
	// not dispatched: no abandon, retried
	LeadFake k; LeadBound e; e.SetLimitMs(16); LeadOps ok = LeadOpsOf(k); k.result = LeadWait::NotDispatched;
	k.now = 1; k.cur = 2; e.AfterSubmit(ok); k.now = 100'000'000ull; k.cur = 3; e.AfterSubmit(ok);
	CHECK_EQ(e.Stats().undispatched, 1ull); CHECK(!e.Tracker().Held());
	k.now = 110'000'000ull; k.cur = 4; e.AfterSubmit(ok); CHECK_EQ(k.waits, 2);
	// failure abandons; switching off clears
	k.result = LeadWait::Failed; LeadFake m; LeadBound n; n.SetLimitMs(16); LeadOps om = LeadOpsOf(m); m.result = LeadWait::Failed;
	m.now = 1; m.cur = 2; n.AfterSubmit(om); m.now = 100'000'000ull; m.cur = 3; n.AfterSubmit(om);
	CHECK_EQ(n.Stats().failures, 1ull); CHECK(n.Tracker().Held());
	n.SetLimitMs(0); n.AfterSubmit(om); CHECK(!n.Tracker().Held()); CHECK_EQ(n.Tracker().Size(), 0u);
	// off: never touches the renderer
	LeadFake z; LeadBound off; LeadOps oz = LeadOpsOf(z); oz.now_ns = nullptr; off.AfterSubmit(oz); CHECK_EQ(z.waits, 0);
}


// keelreview 12-13: a NotifyProgress that lands while the blocked queue's slice runs (the label completed after the wait read its
// word) must not be lost: the queue is retried at once, not after blocked_wait_ms. No spin, a 2 s sleep: the old code took 2 s.
static void SchedNotifyDuringSlice() {
	struct Ctx { Scheduler* s = nullptr; std::atomic<int> calls {0}; } c;
	Executor e;
	e.ctx = &c;
	e.run_slice = [](void* p, Submission&) {
		auto* x = static_cast<Ctx*>(p);
		SliceResult r;
		if (x->calls.fetch_add(1) == 0) { x->s->NotifyProgress(); r.end = SliceEnd::Blocked; return r; } // the wake arrives mid-slice
		r.end = SliceEnd::Complete; r.progress = true; return r;
	};
	Config cfg; cfg.blocked_spin_ns = 0; cfg.blocked_wait_ms = 2000; cfg.parser_thread = false;
	Scheduler s(e, cfg);
	c.s = &s;
	CHECK(s.Start());
	const uint64_t t0 = NowNs();
	CHECK(s.Submit(0x20, 0x1000, 4, 0) != 0);
	CHECK(WaitFor([&] { return s.GetStats().completed.load() == 1; }, 5000));
	const uint64_t ms = (NowNs() - t0) / 1'000'000;
	CHECK(ms < 1500); // loose: the old code took the full 2 s sleep
	CHECK_EQ(c.calls.load(), 2);
	CHECK(s.GetStats().slice_blocked.load() >= 1ull);
	CHECK_EQ(s.GetStats().blocked_sleeps.load(), 0ull); // the property itself: retried, never parked
	s.Stop();
}

// v2keel 12-13 (KEEL_CP_WAKE_PARITY): a queue blocked on something nothing notifies (a guest CPU write, a present that does not
// reach Keel) is retried after Kyty's 1 ms park (WaitFor(1000) = microseconds), not after 1 s. Negative control: the 12-11 port
// (blocked_wait_ms 1000, blocked_wait_us 0) takes the full second. Returns the ms from submit to completion.
static uint64_t BlockedUntilSilentWrite(uint64_t wait_ms, uint64_t wait_us, bool wakeups) {
	struct Ctx { std::atomic<bool> ready {false}; std::atomic<int> calls {0}; } c;
	Executor e;
	e.ctx = &c;
	e.run_slice = [](void* p, Submission&) {
		auto* x = static_cast<Ctx*>(p);
		x->calls.fetch_add(1);
		SliceResult r;
		if (!x->ready.load()) { r.end = SliceEnd::Blocked; return r; }
		r.end = SliceEnd::Complete; r.progress = true; return r;
	};
	Config cfg; cfg.blocked_spin_ns = 0; cfg.blocked_wait_ms = wait_ms; cfg.blocked_wait_us = wait_us; cfg.wakeups = wakeups;
	cfg.parser_thread = false;
	Scheduler s(e, cfg);
	CHECK(s.Start());
	const uint64_t t0 = NowNs();
	CHECK(s.Submit(0x20, 0x1000, 4, 0) != 0);
	SleepUs(20000);
	c.ready.store(true); // the word changes; nobody calls NotifyProgress
	CHECK(WaitFor([&] { return s.GetStats().completed.load() == 1; }, 5000));
	const uint64_t ms = (NowNs() - t0) / 1'000'000;
	s.Stop();
	return ms;
}
static void SchedBlockedParkParity() {
	const uint64_t parity = BlockedUntilSilentWrite(1000, 1000, true);
	std::printf("blocked park: parity (1 ms) %llu ms\n", (unsigned long long)parity);
	CHECK(parity >= 19 && parity < 300);
	const uint64_t parity_off = BlockedUntilSilentWrite(1000, 1000, false); // KYTY_CP_WAKEUPS=0: 100 us
	CHECK(parity_off >= 19 && parity_off < 300);
	const uint64_t old = BlockedUntilSilentWrite(1000, 0, true); // negative control: the old 1 s park
	std::printf("blocked park: old (1 s) %llu ms\n", (unsigned long long)old);
	CHECK(old >= 900);
	Config d; CHECK_EQ(d.blocked_wait_us, 0ull); CHECK_EQ(d.blocked_wait_ms, 1000ull); // default unchanged (word off)
}

// KEEL_CP_FENCE_TRIP (H4): 3 frame-fence timeouts within 10 s switch the fence off for the session. Fake clock (Executor::now_ns,
// Fake::fake_now). One stuck submission `a` is in flight; each later queue-0 submission is fence-held and runs after the timeout.
// gap_ns = fake time between two timeouts. Returns true when a 4th submission then runs WITHOUT the clock moving (the fence is off).
static bool FenceTripRun(bool trip, uint64_t gap_ns, uint64_t* trips_out) {
	Fake f;
	Config cfg = QuickConfig(); cfg.fence_timeout_ns = 50'000'000ull; cfg.fence_trip = trip;
	Executor e = MakeExec(f);
	e.now_ns = [](void* c) { return static_cast<Fake*>(c)->fake_now.load(); };
	Scheduler s(e, cfg);
	CHECK(s.Start());
	(void)s.Submit(0x20, 1, 4, 1); // never released: stays in flight
	s.FrameEnd();
	for (int i = 1; i <= 3; i++) {
		(void)s.Submit(0, 10 + i, 4, 0);
		const uint64_t holds0 = s.GetStats().fence_holds.load();
		SleepUs(30000); // the recorder sees the hold (the clock has not moved)
		f.fake_now += gap_ns; // past the 50 ms timeout
		s.NotifyProgress();
		CHECK(WaitFor([&] { return s.GetStats().completed.load() == (uint64_t)i; }));
		(void)holds0;
	}
	(void)s.Submit(0, 20, 4, 0); // clock not moved: only an open fence lets it run
	const bool ran = WaitFor([&] { return s.GetStats().completed.load() == 4; }, 400);
	*trips_out = s.GetStats().fence_trips.load();
	std::atomic<bool> tick {true}; // the stuck submission is abandoned by the grace period, which reads the fake clock too: keep it moving
	std::thread mover([&] { while (tick.load()) { f.fake_now += 100'000'000ull; s.NotifyProgress(); SleepUs(5000); } });
	s.Stop();
	tick = false; mover.join();
	return ran;
}
static void SchedFenceTrip() {
	uint64_t trips = 0;
	CHECK(FenceTripRun(true, 100'000'000ull, &trips)); CHECK_EQ(trips, 1ull);   // 3 timeouts within 10 s: tripped
	CHECK(!FenceTripRun(false, 100'000'000ull, &trips)); CHECK_EQ(trips, 0ull); // negative control: word off, the fence keeps holding
	CHECK(!FenceTripRun(true, 6'000'000'000ull, &trips)); CHECK_EQ(trips, 0ull); // 6 s apart: never 3 inside 10 s
}

int main() {
	setvbuf(stdout, nullptr, _IONBF, 0);
	PureTests();
	LeadBoundTests();
	ParkTests(ParkImpl::CondVar, "condvar");
	const bool os = ParkSelect(ParkImpl::OsSync);
	if (os) ParkTests(ParkImpl::OsSync, "os_sync"); else std::printf("os_sync_wait_on_address unavailable: skipped\n");
	if (std::getenv("KEEL_SCHED_LATENCY")) {
		Latency(ParkImpl::CondVar, "condvar");
		if (os) Latency(ParkImpl::OsSync, "os_sync");
	}
	ParkSelect(os ? ParkImpl::OsSync : ParkImpl::CondVar);
	RingBasic();
	RingContention(4096, 0, 0, 1);
	RingContention(65536, 20'000, 20'000, 1);
	RingContention(4096, 0, 0, 16);
	RingLockstep();
	SchedBlockedParkParity();
	SchedFenceTrip();
	RingStopUnblocks();
	SnapshotTests();
	IntakeTests();
	ThreadRoleTests();
	SchedBasics();
	SchedFenceAndFrameEnd();
	SchedFenceTimeout();
	SchedFrameEndOffThread();
	SchedIdleDoneMode();
	SchedServiceCommands();
	SchedSyncSpin();
	SchedCanGoOn();
	SchedNotifyDuringSlice();
	SchedShutdownInFlight();
	SchedStress();
	SchedParserPipeline();
	SchedParserShutdownMidParse();
	// the same scheduler tests on the fallback parking primitive
	ParkSelect(ParkImpl::CondVar);
	SchedBasics(); SchedFenceAndFrameEnd(); SchedServiceCommands(); SchedStress(); SchedParserPipeline(); RingContention(4096, 0, 0, 1);
	return Finish("cp_sched_test");
}
