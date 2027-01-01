// SPDX-License-Identifier: GPL-2.0-only
// keel/gmem deferred shadow: the host's query_memory must never be called from inside register / unregister / protect (the runtime
// holds its own table lock there: the b1 start-up stall of KEEL_GMEM=2), only from keel_gmem_shadow_poll. Synthetic data only.
#include "check.h"
#include "gmem_ranges.h"
#include "keel/gmem.h"

#include <atomic>
#include <thread>

using namespace Keel::Gmem;

static Table g_ref;
static thread_local bool t_in_gmem_call = false; // "the host's lock is held": a query from here would deadlock the real runtime
static std::atomic<int> g_queries_inside {0}, g_queries_total {0};

static int RefQuery(void*, uint64_t addr, uint64_t* base, uint64_t* size, uint32_t* flags, const void** alias) {
	g_queries_total++;
	if (t_in_gmem_call) g_queries_inside++;
	uint64_t b;
	const Piece* p;
	if (!g_ref.Find(addr, &b, &p)) return -1;
	*base = b; *size = p->size; *flags = p->flags; *alias = p->alias;
	return 0;
}

static void Reg(uint64_t base, uint64_t size, uint32_t flags, bool also_ref = true) {
	if (also_ref) g_ref.Register(base, size, flags, nullptr, KEEL_GMEM_NO_ARENA, 1, nullptr);
	t_in_gmem_call = true;
	keel_gmem_register(base, size, flags, nullptr, KEEL_GMEM_NO_ARENA);
	t_in_gmem_call = false;
}

static void Setup() {
	g_ref = Table();
	g_queries_inside = g_queries_total = 0;
	keel_gmem_shutdown();
	KeelGmemHost h {};
	h.query_memory = RefQuery;
	keel_gmem_init(&h);
	keel_gmem_shadow_enable(true);
}

int main() {
	// 1. Immediate shadow (the old behaviour) does query from inside the call: that is what deadlocked.
	Setup();
	Reg(0x1000000, 0x10000, 3);
	CHECK(g_queries_inside > 0);

	// 2. Deferred: nothing is asked inside the calls; the poll asks, from outside, and finds 0 differences.
	Setup();
	keel_gmem_shadow_defer(true);
	for (uint64_t i = 0; i < 40; i++) Reg(0x1000000 + i * 0x20000, 0x10000, 3);
	t_in_gmem_call = true;
	keel_gmem_unregister(0x1000000 + 5 * 0x20000, 0x4000);
	t_in_gmem_call = false;
	g_ref.Cut(0x1000000 + 5 * 0x20000, 0x4000, nullptr, 2);
	CHECK_EQ(g_queries_inside.load(), 0);
	CHECK_EQ(g_queries_total.load(), 0);
	const uint64_t c0 = keel_gmem_shadow_checks(); // counters live across shutdown
	keel_gmem_shadow_poll();
	CHECK(g_queries_total > 0);
	CHECK_EQ(g_queries_inside.load(), 0);
	CHECK(keel_gmem_shadow_checks() > c0 + 40);
	const uint64_t bad0 = keel_gmem_shadow_mismatches();
	CHECK_EQ(bad0, uint64_t {0});
	keel_gmem_shadow_poll(); // an empty queue is a no-op
	const uint64_t checked = keel_gmem_shadow_checks();
	keel_gmem_shadow_poll();
	CHECK_EQ(keel_gmem_shadow_checks(), checked);

	// 3. A real difference is still found (after the recheck), and counted once per probe address.
	Reg(0x9000000, 0x4000, 3, false); // ours only
	keel_gmem_shadow_poll();
	const uint64_t bad1 = keel_gmem_shadow_mismatches();
	CHECK(bad1 > bad0);

	// 4. A table that is consistent by the time of the poll (the host's side was changed a moment after ours) is not counted.
	Setup();
	keel_gmem_shadow_defer(true);
	Reg(0x2000000, 0x4000, 3, false);                                 // ours first
	std::thread late([] { g_ref.Register(0x2000000, 0x4000, 3, nullptr, KEEL_GMEM_NO_ARENA, 1, nullptr); }); // host catches up
	late.join();
	keel_gmem_shadow_poll();
	CHECK_EQ(keel_gmem_shadow_mismatches(), bad1);

	// 5. Deferral off again: the next call compares inline.
	keel_gmem_shadow_defer(false);
	const int before = g_queries_total.load();
	Reg(0x3000000, 0x4000, 3);
	CHECK(g_queries_total.load() > before);

	keel_gmem_shutdown();
	return Finish("KeelGmemDefer");
}
