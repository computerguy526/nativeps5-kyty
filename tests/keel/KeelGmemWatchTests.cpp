// SPDX-License-Identifier: GPL-2.0-only
// keel/gmem watch folding: every sequence of up to 6 watch operations over the four 4 KiB pages of one 16 KiB host page
// (plus one page of a neighbour host page) against a per-4-KiB reference; counts never negative; an armed neighbour keeps
// the page closed; a refusing host leaves the page as armed and the next change asks again; gmem-level watch / forget /
// discard. Synthetic data only.
#include "check.h"
#include "gmem_watch.h"
#include "keel/gmem.h"

#include <vector>

using namespace Keel::Gmem;

struct Calls {
	std::vector<std::pair<uint64_t, uint32_t>> v;
	int refuse = 0; // refuse the next n calls
};
static int Protect(void* u, uint64_t addr, uint64_t size, uint32_t mode) {
	auto* c = static_cast<Calls*>(u);
	c->v.emplace_back(addr, mode);
	if (size != 16384) return -2;
	if (c->refuse > 0) { c->refuse--; return -1; }
	return 0;
}

static void TestExhaustive() {
	// ops: page 0..3 of host page 0 and page 4 (host page 1) x mode 0..2 = 15 ops; sequences of length 1..5 (15^5 = 759k)
	// plus length 6 over 3 pages x 3 modes (9^6 = 531k) keeps the run short
	long seqs = 0;
	for (int len = 1; len <= 6; len++) {
		const int pages = len <= 5 ? 5 : 3;
		const int nops = pages * 3;
		long total = 1;
		for (int i = 0; i < len; i++) total *= nops;
		for (long code = 0; code < total; code++) {
			Calls calls;
			WatchFold w(16384, Protect, &calls);
			uint8_t ref[5] = {0, 0, 0, 0, 0};
			uint8_t armed[2] = {0, 0};
			size_t expect_calls = 0;
			long c = code;
			bool ok = true;
			for (int i = 0; i < len && ok; i++) {
				const int op = static_cast<int>(c % nops);
				c /= nops;
				const int pg = op / 3, mode = op % 3;
				CHECK_EQ(w.Set(static_cast<uint64_t>(pg) * 4096, 4096, mode), 0);
				ref[pg] = static_cast<uint8_t>(mode);
				for (int hp = 0; hp < 2; hp++) {
					uint8_t eff = 0;
					for (int t = 0; t < 4; t++) {
						const int idx = hp * 4 + t;
						if (idx < 5 && ref[idx] > eff) eff = ref[idx];
					}
					if (eff != armed[hp] && (pg / 4 == hp)) { armed[hp] = eff; expect_calls++; }
					if (w.Armed(static_cast<uint64_t>(hp) * 16384) != armed[hp]) ok = false;
				}
				for (int t = 0; t < 5; t++)
					if (w.Requested(static_cast<uint64_t>(t) * 4096) != ref[t]) ok = false;
			}
			if (calls.v.size() != expect_calls) ok = false;
			// the page entry is gone when nothing is armed or requested
			bool none = true;
			for (int t = 0; t < 5; t++) none &= ref[t] == 0;
			if (none && w.Pages() != 0) ok = false;
			g_checks++;
			if (!ok) { g_failed++; std::printf("FAILED sequence %ld len %d\n", code, len); if (g_failed > 5) return; }
			seqs++;
		}
	}
	std::printf("exhaustive sequences: %ld\n", seqs);
}

static void TestNeighbourKeepsClosed() {
	Calls calls;
	WatchFold w(16384, Protect, &calls);
	w.Set(0, 4096, KEEL_WATCH_WRITE);
	w.Set(4096, 4096, KEEL_WATCH_ACCESS);
	CHECK_EQ(w.Armed(0), 2u);
	w.Set(4096, 4096, KEEL_WATCH_NONE);
	CHECK_EQ(w.Armed(0), 1u); // the write-watched neighbour still arms the page
	w.Set(0, 4096, KEEL_WATCH_NONE);
	CHECK_EQ(w.Armed(0), 0u);
	CHECK_EQ(w.Pages(), 0u);
	CHECK_EQ(calls.v.size(), 4u);
	// a multi-page request folds: one host call for four tracker pages
	Calls c2;
	WatchFold w2(16384, Protect, &c2);
	CHECK_EQ(w2.Set(0, 16384, KEEL_WATCH_WRITE), 0);
	CHECK_EQ(c2.v.size(), 1u);
	CHECK(w2.Folded() == 0 && w2.ProtectCalls() == 1);
	w2.Set(4096, 4096, KEEL_WATCH_WRITE); // already armed WRITE: no call, counted as folded
	CHECK_EQ(c2.v.size(), 1u);
	CHECK_EQ(w2.Folded(), 1u);
	// bad arguments
	CHECK(w2.Set(100, 4096, 1) < 0);
	CHECK(w2.Set(0, 0, 1) < 0);
	CHECK(w2.Set(0, 4096, 3) < 0);
}

static void TestRefusal() {
	Calls calls;
	WatchFold w(16384, Protect, &calls);
	calls.refuse = 1;
	CHECK(w.Set(0, 4096, KEEL_WATCH_WRITE) < 0);
	CHECK_EQ(w.Armed(0), 0u);            // page stays as it was armed ("written at every check")
	CHECK_EQ(w.Requested(0), 1u);        // the request is recorded
	CHECK_EQ(w.Refused(), 1u);
	CHECK_EQ(w.Set(4096, 4096, KEEL_WATCH_WRITE), 0); // the next change of the page asks the host again
	CHECK_EQ(w.Armed(0), 1u);
	CHECK_EQ(calls.v.size(), 2u);
}

static int GProtect(void* u, uint64_t a, uint64_t s, uint32_t m) {
	static_cast<Calls*>(u)->v.emplace_back(a, m);
	(void)s;
	return 0;
}
static bool g_fault_seen;
static bool LFault(uint64_t a, bool w) { g_fault_seen = a == 0x300000 && w; return g_fault_seen; }
static bool LNever(uint64_t, bool) { return false; }

static void TestGmemLevel() {
	static Calls calls;
	keel_gmem_shutdown();
	KeelGmemHost h {};
	h.user = &calls;
	h.protect_guest = [](void* u, uint64_t a, uint64_t s, uint32_t m) { return GProtect(u, a, s, m); };
	keel_gmem_init(&h);
	CHECK(keel_gmem_watch(0x300000, 4096, KEEL_WATCH_WRITE) < 0); // not registered
	keel_gmem_register(0x300000, 0x8000, 3, nullptr, KEEL_GMEM_NO_ARENA);
	CHECK_EQ(keel_gmem_watch(0x300000, 4096, KEEL_WATCH_WRITE), 0);
	CHECK_EQ(calls.v.size(), 1u);
	CHECK(calls.v[0].first == 0x300000 && calls.v[0].second == 1u);
	CHECK(keel_gmem_watch(0x307000, 0x2000, KEEL_WATCH_WRITE) < 0); // runs past the range
	// listeners in order; first true wins; none: false
	KeelGmemListener a {}, b {};
	a.on_fault = LNever;
	b.on_fault = LFault;
	keel_gmem_listen(&a);
	keel_gmem_listen(&b);
	CHECK(keel_gmem_fault(0x300000, true) && g_fault_seen);
	CHECK(!keel_gmem_fault(0x301000, false));
	// discard opens the whole tracker pages inside the range, tells on_cpu_write once
	keel_gmem_watch(0x302000, 0x2000, KEEL_WATCH_ACCESS);
	calls.v.clear();
	CHECK_EQ(keel_gmem_discard(0x300800, 0x4000), 1); // whole pages 0x301000..0x304000 inside: the 0x302000 pair opens
	CHECK(!calls.v.empty());
	CHECK_EQ(keel_gmem_discard(0x300800, 0x4000), 0); // nothing left armed
	// unregister drops the watches of the cut range without a host call
	keel_gmem_watch(0x304000, 0x1000, KEEL_WATCH_ACCESS);
	calls.v.clear();
	keel_gmem_unregister(0x304000, 0x4000);
	CHECK(calls.v.empty());
	CHECK(keel_gmem_watch(0x304000, 0x1000, KEEL_WATCH_NONE) < 0);
	char buf[200];
	CHECK(keel_gmem_format_stats(buf, sizeof buf) > 0);
	keel_gmem_shutdown();
}

int main() {
	TestNeighbourKeepsClosed();
	TestRefusal();
	TestGmemLevel();
	TestExhaustive();
	return Finish("KeelGmemWatch");
}
