// SPDX-License-Identifier: GPL-2.0-only
// Synthetic unit tests for KEEL_CP_LABEL_ORDER=1 and KEEL_CP_WAIT_TRACE=1.
// psm-src: src/keel/cp/labels.cpp
// psm-src: src/keel/cp/waits.cpp
// Build & run:
//   clang++ -std=c++20 -Wall -Wextra -I../.. labels.cpp waits.cpp cp_label_order_trace_test.cpp -o /tmp/cp_label_order_trace_test && /tmp/cp_label_order_trace_test
#include "keel/cp/labels.h"
#include "keel/cp/waits.h"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace Keel::Cp;

int g_checks = 0;
#define CHECK(cond)                                                                                       \
	do {                                                                                                  \
		++g_checks;                                                                                       \
		if (!(cond)) {                                                                                    \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                          \
			std::abort();                                                                                 \
		}                                                                                                 \
	} while (0)

// Exact 5 blocked WAIT_REG_MEM32 packets logged at flip 1021 in rg6_drr_c6 (63_cx_keel_hang.log).
struct LoggedWait {
	uint32_t queue;
	uint32_t w[7];
};
constexpr LoggedWait kLoggedWaits[5] = {
    {0x38, {0xc0053c00, 0x00000015, 0x88000040, 0x00000040, 0x00009781, 0xffffffff, 0x00000019}},
    {0x30, {0xc0053c00, 0x00000015, 0x88000040, 0x00000040, 0x0000977d, 0xffffffff, 0x00000019}},
    {0x20, {0xc0053c00, 0x00000015, 0x88000080, 0x00000040, 0x00002b5b, 0xffffffff, 0x00000019}},
    {0x00, {0xc0053c00, 0x00000115, 0x88000040, 0x00000040, 0x00009776, 0xffffffff, 0x00000019}},
    {0x40, {0xc0053c00, 0x00000015, 0x88000000, 0x00000040, 0x000089b5, 0xffffffff, 0x00000019}},
};

struct ReproOutcome {
	int      passed     = 0;
	uint64_t mem_c      = 0;
	uint64_t inversions = 0;
	uint64_t suppressed = 0;
};

// mode: 0 = no release, 1 = reversed callbacks (later then earlier), 2 = FIFO callbacks, 3 = pending visible only
ReproOutcome RunLoggedWaitRepro(int mode, bool order_writes) {
	constexpr uint64_t A = 0x4088000000ull, B = A + 64, C = A + 128;
	labels::Engine     e(labels::Mode::Auto, false, order_writes);
	auto&              t = e.table();
	std::map<uint64_t, uint64_t> mem {{A, 0x897f}, {B, 0x9774}, {C, 0x2b59}};

	auto complete = [&](labels::LabelId id) {
		auto c = t.Complete(id);
		CHECK(c.found);
		CHECK(c.notify_progress);
		if (c.write_guest) {
			CHECK(c.size == 4);
			mem[c.address] = c.value;
		}
		return c;
	};
	auto rel = [&](uint64_t dst, uint32_t value) { return e.OnEndOfPipe(dst, 4, 14780, value); };

	if (mode != 0) {
		const auto earlier = rel(C, 0x2b59);
		const auto later   = rel(C, 0x2b5b);
		CHECK(later > earlier); // registration sequence: later is newer than earlier
		if (mode == 1) {
			const auto c_later = complete(later);
			CHECK(c_later.write_guest && c_later.wake && c_later.value == 0x2b5b);
			// Between later completion and earlier completion: CP must see 0x2b5b when order_writes=true.
			if (order_writes) {
				uint32_t vis = static_cast<uint32_t>(mem[C]);
				CHECK(!t.CpVisibleValue(C, 4, &vis));
				CHECK(vis == 0x2b5b);
			}
			const auto c_earlier = complete(earlier);
			CHECK(c_earlier.write_guest == !order_writes);
			CHECK(c_earlier.wake == !order_writes);
			CHECK(c_earlier.notify_progress);
		} else if (mode == 2) {
			const auto c_earlier = complete(earlier);
			const auto c_later   = complete(later);
			CHECK(c_earlier.write_guest && c_earlier.wake && c_earlier.value == 0x2b59);
			CHECK(c_later.write_guest && c_later.wake && c_later.value == 0x2b5b);
		}
	}

	bool done[256] {};
	int  count = 0;
	for (int iter = 0; iter < 1024 && count < 5; ++iter) {
		for (const auto& h : kLoggedWaits) {
			if (done[h.queue]) continue;
			waits::WaitInput in;
			in.addr         = (static_cast<uint64_t>(h.w[3]) << 32u) | h.w[2];
			in.ref          = h.w[4];
			in.mask         = h.w[5];
			in.func         = h.w[1] & 7u;
			in.memory       = mem[in.addr];
			in.current_tick = (mode == 3) ? 14780 : 14781;
			const auto ev   = waits::EvalWaitRegMem(t, in);
			if (!ev.passed) continue;
			done[h.queue] = true;
			++count;
			if (h.queue == 0x20) complete(rel(B, 0x9781));
			if (h.queue == 0x00) complete(rel(A, 0x89b5));
		}
	}
	return {count, mem[C], t.OrderInversions(), t.OrderSuppressed()};
}

void TestReversedCallbackRepro() {
	// Reversed callbacks (mode 1): FAILS without KEEL_CP_LABEL_ORDER (0/5), PASSES with it (5/5).
	const auto off = RunLoggedWaitRepro(1, false);
	CHECK(off.passed == 0);
	CHECK(off.mem_c == 0x2b59);
	CHECK(off.inversions == 1);
	CHECK(off.suppressed == 0);

	const auto on = RunLoggedWaitRepro(1, true);
	CHECK(on.passed == 5);
	CHECK(on.mem_c == 0x2b5b);
	CHECK(on.inversions == 1);
	CHECK(on.suppressed == 1);

	// FIFO case (mode 2): unchanged between off and on (both 5/5, 0 inversions, 0 suppressed).
	const auto fifo_off = RunLoggedWaitRepro(2, false);
	const auto fifo_on  = RunLoggedWaitRepro(2, true);
	CHECK(fifo_off.passed == 5 && fifo_on.passed == 5);
	CHECK(fifo_off.mem_c == 0x2b5b && fifo_on.mem_c == 0x2b5b);
	CHECK(fifo_off.inversions == 0 && fifo_on.inversions == 0);
	CHECK(fifo_off.suppressed == 0 && fifo_on.suppressed == 0);

	// Pending visible (mode 3) and no-release (mode 0): unchanged.
	CHECK(RunLoggedWaitRepro(3, false).passed == 5);
	CHECK(RunLoggedWaitRepro(3, true).passed == 5);
	CHECK(RunLoggedWaitRepro(0, false).passed == 0);
	CHECK(RunLoggedWaitRepro(0, true).passed == 0);
}

void TestLabelOrderEdgeCases() {
	constexpr uint64_t A = 0x4088000100ull;

	// 1. Three-way inversions: (3, 2, 1) and (2, 1, 3), plus new label registered after inversion.
	{
		labels::Table t;
		t.SetOrderWrites(true);
		uint32_t mem = 0;
		auto     apply = [&](labels::LabelId id) {
            const auto c = t.Complete(id);
            CHECK(c.found && c.notify_progress);
            if (c.write_guest) mem = static_cast<uint32_t>(c.value);
            return c;
		};
		const auto id1 = t.AddCpWrite(A, 4, 10, 0x101);
		const auto id2 = t.AddCpWrite(A, 4, 10, 0x102);
		const auto id3 = t.AddCpWrite(A, 4, 10, 0x103);
		// EOP deferral: memory is still 0 until completion; CP sees newest (0x103).
		CHECK(mem == 0);
		uint32_t vis = 0;
		CHECK(t.CpVisibleValue(A, 4, &vis) && vis == 0x103);

		CHECK(apply(id3).write_guest);
		CHECK(mem == 0x103);
		// While id1/id2 are still pending, CP must not see stale values.
		vis = mem;
		CHECK(!t.CpVisibleValue(A, 4, &vis));
		CHECK(!t.CpVisibleOverlaps(A, 4));
		CHECK(!apply(id2).write_guest);
		CHECK(mem == 0x103);
		CHECK(!apply(id1).write_guest);
		CHECK(mem == 0x103);
		CHECK(t.OrderSuppressed() == 2);

		// A newer label registered later (id4 > id3) still writes normally.
		const auto id4 = t.AddCpWrite(A, 4, 11, 0x104);
		CHECK(apply(id4).write_guest);
		CHECK(mem == 0x104);
	}

	// 2. Interleaved (2, 1, 3) order: id2 suppresses id1, then id3 writes normally.
	{
		labels::Table t;
		t.SetOrderWrites(true);
		const auto id1 = t.AddCpWrite(A, 4, 10, 1);
		const auto id2 = t.AddCpWrite(A, 4, 10, 2);
		const auto id3 = t.AddCpWrite(A, 4, 10, 3);
		const auto c2  = t.Complete(id2);
		CHECK(c2.write_guest && c2.value == 2);
		const auto c1 = t.Complete(id1);
		CHECK(!c1.write_guest && !c1.wake && c1.notify_progress);
		const auto c3 = t.Complete(id3);
		CHECK(c3.write_guest && c3.wake && c3.value == 3);
	}

	// 3. Partial overlap: older 8-byte [A, A+8) + newer 4-byte [A, A+4) completes first.
	{
		labels::Table t;
		t.SetOrderWrites(true);
		uint64_t mem = 0;
		auto     write_mem = [&](const labels::Completion& c) {
            if (!c.write_guest) return;
            const uint64_t off = c.address - A;
            CHECK(off + c.size <= 8);
            std::memcpy(reinterpret_cast<uint8_t*>(&mem) + off, &c.value, c.size);
		};
		const auto id1 = t.AddCpWrite(A, 8, 10, 0x1122334455667788ull);
		const auto id2 = t.AddCpWrite(A, 4, 10, 0xaabbccddull);
		write_mem(t.Complete(id2));
		CHECK(mem == 0x00000000aabbccddull);
		// CP-visible overlay of older id1 should only overlay high 4 bytes, preserving newer low 4 bytes!
		uint64_t vis = mem;
		CHECK(t.CpVisibleValue(A, 8, &vis));
		CHECK(vis == 0x11223344aabbccddull);
		const auto c1 = t.Complete(id1);
		CHECK(c1.write_guest && c1.address == A + 4 && c1.size == 4 && c1.value == 0x11223344ull);
		write_mem(c1);
		CHECK(mem == 0x11223344aabbccddull);
	}

	// 4. Partial overlap: older 4-byte [A+4, A+8) fully covered by newer 8-byte [A, A+8).
	{
		labels::Table t;
		t.SetOrderWrites(true);
		const auto id1 = t.AddCpWrite(A + 4, 4, 10, 0xdeadbeefull);
		const auto id2 = t.AddCpWrite(A, 8, 10, 0x123456789abcdef0ull);
		const auto c2  = t.Complete(id2);
		CHECK(c2.write_guest && c2.size == 8 && c2.value == 0x123456789abcdef0ull);
		const auto c1 = t.Complete(id1);
		CHECK(!c1.write_guest && !c1.wake && c1.notify_progress);
	}

	// 5. Newer Timeline label completes before older CpWrite: older CpWrite must not overwrite GPU timeline write.
	{
		labels::Table t;
		t.SetOrderWrites(true);
		const auto id_cpu = t.AddCpWrite(A, 4, 10, 0x1111);
		const auto id_gpu = t.AddTimeline(A, 4, 10, 0x2222);
		const auto c_gpu  = t.Complete(id_gpu);
		CHECK(!c_gpu.write_guest && c_gpu.wake);
		const auto c_cpu = t.Complete(id_cpu);
		CHECK(!c_cpu.write_guest && !c_cpu.wake && c_cpu.notify_progress);
	}
}

void TestOffPathByteIdentical() {
	// Default off: both words default false.
	const auto null_get = [](const char*) -> const char* { return nullptr; };
	CHECK(!labels::LabelOrderFromGetter(null_get));
	CHECK(!waits::WaitTraceFromGetter(null_get));
	CHECK(!waits::WaitTraceEnabled());
	CHECK(waits::ActiveWaitTrace() == nullptr);

	// Env parser coverage.
	auto make_get = [](const char* val) {
		static const char* cur = nullptr;
		cur                    = val;
		return [](const char*) -> const char* { return cur; };
	};
	for (const char* off : {"", "0", "n", "no", "N", "f", "false", "off", "OFF"}) {
		CHECK(!labels::LabelOrderFromGetter(make_get(off)));
		CHECK(!waits::WaitTraceFromGetter(make_get(off)));
	}
	for (const char* on : {"1", "y", "yes", "true", "on", "ON"}) {
		CHECK(labels::LabelOrderFromGetter(make_get(on)));
		CHECK(waits::WaitTraceFromGetter(make_get(on)));
	}

	// Off-path Table behaviour matches original semantics exactly (including letting older overwrite on inversion).
	constexpr uint64_t A = 0x4088000200ull;
	labels::Table      t;
	CHECK(!t.OrderWrites());
	const auto id1 = t.AddCpWrite(A, 4, 10, 0x11);
	const auto id2 = t.AddCpWrite(A, 4, 10, 0x22);
	const auto c2  = t.Complete(id2);
	CHECK(c2.found && c2.write_guest && c2.wake && c2.value == 0x22);
	CHECK(t.OrderInversions() == 1);
	// Original behavior when off: older label is still cp_visible and still writes guest memory.
	uint32_t vis = 0;
	CHECK(t.CpVisibleValue(A, 4, &vis) && vis == 0x11);
	const auto c1 = t.Complete(id1);
	CHECK(c1.found && c1.write_guest && c1.wake && c1.value == 0x11);
	CHECK(t.OrderSuppressed() == 0);

	// Existing NoteWaited + DropCpVisible supersede still works identically when off.
	const auto id3 = t.AddCpWrite(A, 4, 11, 0x33);
	t.NoteWaited(A, 4);
	CHECK(t.DropCpVisible(A, 4) == 1);
	CHECK(t.Superseded(id3));
	const auto c3 = t.Complete(id3);
	CHECK(c3.found && !c3.write_guest && !c3.wake && c3.notify_progress);
}

void TestTraceRingWrapAndFields() {
	waits::WaitTraceRing ring(16);
	CHECK(ring.Capacity() == 16);
	CHECK(ring.TotalRecorded() == 0);

	// Write 50 distinct entries (wraps > 3 times) exercising all 18 required fields.
	for (uint64_t i = 1; i <= 50; ++i) {
		waits::WaitTraceEntry e {};
		e.q               = static_cast<uint32_t>(i & 1 ? 0x20 : 0x0);
		e.sub             = 1000 + i;
		e.packet          = i * 3;
		e.op              = (i % 2 == 0) ? waits::WaitTraceOp::LabelComplete : waits::WaitTraceOp::WaitFail;
		e.addr            = 0x4088000000ull + (i & 3u) * 0x40u;
		e.value           = 0x2b00 + i;
		e.ref             = 0x2b5b;
		e.label_id        = 500 + i;
		e.tick            = 14780 + (i % 2);
		e.write_guest     = static_cast<uint8_t>(i & 1u);
		e.owed            = static_cast<uint8_t>((i >> 1u) & 1u);
		e.ask             = static_cast<uint8_t>((i >> 2u) & 1u);
		e.answer          = static_cast<uint8_t>((i % 3u) + 1u);
		e.held            = static_cast<uint8_t>((i >> 3u) & 1u);
		e.carry           = static_cast<uint8_t>((i >> 4u) & 1u);
		e.frame_fence     = 900 + i;
		e.oldest_inflight = 800 + i;
		e.inversions      = i / 10;
		ring.Record(e);
	}
	CHECK(ring.TotalRecorded() == 50);

	waits::WaitTraceEntry snap[32] {};
	const size_t          n = ring.Snapshot(snap, 32);
	CHECK(n == 16);
	for (size_t k = 0; k < n; ++k) {
		const uint64_t i = 35 + k; // last 16 of 1..50 in chronological order
		CHECK(snap[k].seq == i);
		CHECK(snap[k].q == static_cast<uint32_t>(i & 1 ? 0x20 : 0x0));
		CHECK(snap[k].sub == 1000 + i);
		CHECK(snap[k].packet == i * 3);
		CHECK(snap[k].op == ((i % 2 == 0) ? waits::WaitTraceOp::LabelComplete : waits::WaitTraceOp::WaitFail));
		CHECK(snap[k].addr == 0x4088000000ull + (i & 3u) * 0x40u);
		CHECK(snap[k].value == 0x2b00 + i);
		CHECK(snap[k].ref == 0x2b5b);
		CHECK(snap[k].label_id == 500 + i);
		CHECK(snap[k].tick == 14780 + (i % 2));
		CHECK(snap[k].write_guest == static_cast<uint8_t>(i & 1u));
		CHECK(snap[k].owed == static_cast<uint8_t>((i >> 1u) & 1u));
		CHECK(snap[k].ask == static_cast<uint8_t>((i >> 2u) & 1u));
		CHECK(snap[k].answer == static_cast<uint8_t>((i % 3u) + 1u));
		CHECK(snap[k].held == static_cast<uint8_t>((i >> 3u) & 1u));
		CHECK(snap[k].carry == static_cast<uint8_t>((i >> 4u) & 1u));
		CHECK(snap[k].frame_fence == 900 + i);
		CHECK(snap[k].oldest_inflight == 800 + i);
		CHECK(snap[k].inversions == i / 10);
	}

	// Formatting includes all 18 fields.
	char line[512] {};
	CHECK(waits::FormatWaitTraceEntry(snap[15], line, sizeof(line)) > 0);
	const std::string s(line);
	for (const char* key : {"q=", "sub=", "pkt=", "op=", "addr=", "val=", "ref=", "lid=", "tick=", "wg=",
	                        "owed=", "ask=", "ans=", "held=", "carry=", "fence=", "oldest=", "inv="}) {
		CHECK(s.find(key) != std::string::npos);
	}

	// Partial snapshot returns the newest `max_out` entries.
	waits::WaitTraceEntry small[4] {};
	CHECK(ring.Snapshot(small, 4) == 4);
	CHECK(small[0].seq == 47 && small[3].seq == 50);

	// Reset clears the ring cleanly.
	ring.Reset();
	CHECK(ring.TotalRecorded() == 0);
	CHECK(ring.Snapshot(snap, 16) == 0);

	// Enable/Disable toggle & SetActiveWaitTrace.
	waits::SetActiveWaitTrace(&ring);
	CHECK(waits::WaitTraceEnabled() && waits::ActiveWaitTrace() == &ring);
	waits::SetActiveWaitTrace(nullptr);
	CHECK(!waits::WaitTraceEnabled() && waits::ActiveWaitTrace() == nullptr);
	waits::EnableWaitTrace(true);
	CHECK(waits::WaitTraceEnabled() && waits::ActiveWaitTrace() != nullptr);
	waits::EnableWaitTrace(false);
	CHECK(!waits::WaitTraceEnabled() && waits::ActiveWaitTrace() == nullptr);
}

void TestTraceRingConcurrentLockFree() {
	waits::WaitTraceRing ring(256);
	std::atomic<bool>    stop {false};
	constexpr uint64_t   kPerThread = 2000;

	auto writer = [&](uint32_t qid) {
		for (uint64_t i = 1; i <= kPerThread; ++i) {
			waits::WaitTraceEntry e {};
			e.q        = qid;
			e.sub      = i;
			e.packet   = i * 7;
			e.op       = qid == 0 ? waits::WaitTraceOp::WaitFail : waits::WaitTraceOp::LabelComplete;
			e.addr     = 0x4088000000ull + qid;
			e.value    = (static_cast<uint64_t>(qid) << 32u) | i; // invariant checked by reader
			e.label_id = i;
			ring.Record(e);
		}
	};

	std::thread t1(writer, 0x0u);
	std::thread t2(writer, 0x20u);
	std::thread reader([&] {
		waits::WaitTraceEntry snap[256] {};
		while (!stop.load(std::memory_order_acquire)) {
			const size_t n = ring.Snapshot(snap, 256);
			for (size_t i = 0; i < n; ++i) {
				// No torn reads: value must match (q << 32) | sub.
				CHECK(snap[i].value == ((static_cast<uint64_t>(snap[i].q) << 32u) | snap[i].sub));
				if (i > 0) CHECK(snap[i].seq > snap[i - 1].seq);
			}
		}
	});
	t1.join();
	t2.join();
	stop.store(true, std::memory_order_release);
	reader.join();
	CHECK(ring.TotalRecorded() == kPerThread * 2);
}

void TestScanPendingProducers() {
	// Stream combining logged WAIT_REG_MEM32, R_RELEASE_MEM, IT_EVENT_WRITE_EOP, IT_WRITE_DATA, and filler.
	const uint32_t stream[] = {
	    0x80000000u, // Type-2 filler
	    // WAIT_REG_MEM32: addr 0x4088000080, func 5, ref 0x2b5b
	    0xc0053c00u, 0x00000015u, 0x88000080u, 0x00000040u, 0x00002b5bu, 0xffffffffu, 0x00000019u,
	    // R_RELEASE_MEM (from game.err): addr 0x40897534e0, val 0x70b
	    0xc0061060u, 0x06000528u, 0x40010000u, 0x897534e0u, 0x00000040u, 0x0000070bu, 0x00000000u, 0x00000000u,
	    // IT_EVENT_WRITE_EOP: addr 0x4088000080, val 0x2b5b
	    0xc0044700u, 0x0000052fu, 0x88000080u, 0x40000040u, 0x00002b5bu, 0x00000000u,
	    // IT_WRITE_DATA: 1 dword 0x9781 to 0x4088000040
	    0xc0033700u, 0x00000500u, 0x88000040u, 0x00000040u, 0x00009781u,
	};
	waits::PendingPacket out[8] {};
	const size_t         n = waits::ScanPendingProducers(stream, sizeof(stream) / sizeof(stream[0]), out, 8);
	CHECK(n == 4);
	CHECK(out[0].kind == waits::PendingPacketKind::WaitRegMem32 && out[0].addr == 0x4088000080ull && out[0].value == 0x2b5b &&
	      out[0].func == 5);
	CHECK(out[1].kind == waits::PendingPacketKind::ReleaseMem && out[1].addr == 0x40897534e0ull && out[1].value == 0x70b);
	CHECK(out[2].kind == waits::PendingPacketKind::EventWriteEop && out[2].addr == 0x4088000080ull && out[2].value == 0x2b5b);
	CHECK(out[3].kind == waits::PendingPacketKind::WriteData && out[3].addr == 0x4088000040ull && out[3].value == 0x9781);

	// Truncated buffer stops cleanly without out-of-bounds read.
	const uint32_t trunc[] = {0xc0053c00u, 0x15u, 0x88000080u};
	CHECK(waits::ScanPendingProducers(trunc, 3, out, 8) == 0);
}

} // namespace

int main() {
	TestReversedCallbackRepro();
	TestLabelOrderEdgeCases();
	TestOffPathByteIdentical();
	TestTraceRingWrapAndFields();
	TestTraceRingConcurrentLockFree();
	TestScanPendingProducers();
	std::printf("cp_label_order_trace_test: PASS (%d checks)\n", g_checks);
	return 0;
}
