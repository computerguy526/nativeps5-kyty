// SPDX-License-Identifier: GPL-2.0-only
// keel/gmem range table: register over register, partial unregister, flags after protect, generation, lock-free query
// during concurrent register, mapped_span, CPU access around holes, listeners, and 10 k random operations against a
// page-map model (seed printed). Synthetic data only.
#include "check.h"
#include "keel/gmem.h"

#include <atomic>
#include <cstring>
#include <map>
#include <random>
#include <thread>
#include <vector>

static const uint64_t PG = 4096;

static void Fresh() {
	keel_gmem_shutdown();
	KeelGmemHost h {};
	h.host_page = 16384;
	keel_gmem_init(&h);
}

static std::vector<std::string> g_ev;
static void LOnMap(uint64_t a, uint64_t s, uint32_t, uint64_t) { g_ev.push_back("map " + std::to_string(a) + " " + std::to_string(s)); }
static void LOnUnmap(uint64_t a, uint64_t s) { g_ev.push_back("unmap " + std::to_string(a) + " " + std::to_string(s)); }

static void TestBasic() {
	Fresh();
	uint8_t alias1[1], alias2[1];
	CHECK_EQ(keel_gmem_register(0x10000, 0x10000, 3, alias1, KEEL_GMEM_NO_ARENA), 0);
	KeelRange r {};
	CHECK(keel_gmem_query(0x10000, &r) && r.base == 0x10000 && r.size == 0x10000 && r.flags == 3 && r.alias == alias1);
	CHECK(!keel_gmem_query(0xffff, &r) && !keel_gmem_query(0x20000, &r));
	// middle cut: both remainders lose the alias
	const uint64_t g0 = keel_gmem_generation();
	CHECK_EQ(keel_gmem_unregister(0x14000, 0x4000), 0);
	CHECK(keel_gmem_generation() > g0);
	CHECK(keel_gmem_query(0x10000, &r) && r.size == 0x4000 && r.alias == nullptr && r.flags == 3);
	CHECK(!keel_gmem_query(0x14000, &r));
	CHECK(keel_gmem_query(0x18000, &r) && r.base == 0x18000 && r.size == 0x8000 && r.alias == nullptr);
	CHECK_EQ(keel_gmem_mapped_span(0x10000, 0x10000), 0x4000);
	CHECK_EQ(keel_gmem_mapped_span(0x18000, 0x100), 0x100);
	CHECK_EQ(keel_gmem_mapped_span(0x14000, 0x100), 0);
	// register the outer part again with its new alias: same range, same flags -> alias swap, no listener traffic
	g_ev.clear();
	KeelGmemListener l {};
	l.on_map = LOnMap;
	l.on_unmap = LOnUnmap;
	keel_gmem_listen(&l);
	CHECK_EQ(keel_gmem_register(0x10000, 0x4000, 3, alias2, KEEL_GMEM_NO_ARENA), 0);
	CHECK(g_ev.empty());
	CHECK(keel_gmem_query(0x10000, &r) && r.alias == alias2);
	// register over a live range: on_unmap of what it replaces before on_map
	CHECK_EQ(keel_gmem_register(0x18000, 0x4000, 5, nullptr, KEEL_GMEM_NO_ARENA), 0);
	CHECK(g_ev.size() == 2 && g_ev[0] == "unmap " + std::to_string(0x18000) + " " + std::to_string(0x4000) && g_ev[1].rfind("map ", 0) == 0);
	CHECK(keel_gmem_query(0x1c000, &r) && r.base == 0x1c000 && r.size == 0x4000 && r.flags == 3); // remainder keeps its flags
	// size 0 and wrap
	CHECK(keel_gmem_register(0x40000, 0, 1, nullptr, KEEL_GMEM_NO_ARENA) < 0);
	CHECK(keel_gmem_register(UINT64_MAX - 10, 100, 1, nullptr, KEEL_GMEM_NO_ARENA) < 0);
	// protect: only a piece named exactly changes its flags; a hole is refused
	CHECK_EQ(keel_gmem_protect(0x18000, 0x4000, 0x21), 0);
	CHECK(keel_gmem_query(0x18000, &r) && r.flags == 0x21);
	CHECK_EQ(keel_gmem_protect(0x1c000, 0x2000, 0x11), 0); // partial: flags as registered
	CHECK(keel_gmem_query(0x1c000, &r) && r.flags == 3);
	CHECK(keel_gmem_protect(0x14000, 0x1000, 1) < 0);
	CHECK(keel_gmem_protect(0x10000, 0x20000, 1) < 0); // crosses a hole
	// unregister across three ranges
	g_ev.clear();
	CHECK_EQ(keel_gmem_unregister(0x12000, 0x18000), 0);
	CHECK_EQ(g_ev.size(), 3u);
	CHECK(keel_gmem_query(0x10000, &r) && r.size == 0x2000);
	CHECK(!keel_gmem_query(0x1a000, &r) && !keel_gmem_query(0x1c000, &r) && !keel_gmem_query(0x29fff, &r));
	CHECK_EQ(keel_gmem_unregister(0x500000, 0x1000), 0); // nothing there: fine, silent
	keel_gmem_shutdown();
}

// Reads through the alias or the guest view; copies across pieces and holes; writes tell the listeners.
static std::vector<std::pair<uint64_t, uint64_t>> g_cpuw;
static bool LOnCpuWrite(uint64_t a, uint64_t s) { g_cpuw.emplace_back(a, s); return true; }

static void TestAccess() {
	// guest addresses 0x100000.. live in `view` (guest view, bias), the alias is a separate buffer
	std::vector<uint8_t> view(0x30000, 0), alias(0x8000, 0);
	const uint64_t       bias = reinterpret_cast<uint64_t>(view.data()) - 0x100000;
	keel_gmem_shutdown();
	KeelGmemHost h {};
	h.bias = bias;
	keel_gmem_init(&h);
	KeelGmemListener l {};
	l.on_cpu_write = LOnCpuWrite;
	keel_gmem_listen(&l);
	for (size_t i = 0; i < view.size(); i++) view[i] = static_cast<uint8_t>(i * 7);
	for (size_t i = 0; i < alias.size(); i++) alias[i] = static_cast<uint8_t>(0x80 + i);
	keel_gmem_register(0x100000, 0x8000, 3, alias.data(), KEEL_GMEM_NO_ARENA); // aliased
	keel_gmem_register(0x108000, 0x4000, 3, nullptr, KEEL_GMEM_NO_ARENA);      // adjacent, no alias
	keel_gmem_register(0x110000, 0x4000, 3, nullptr, KEEL_GMEM_NO_ARENA);      // after a hole
	CHECK(keel_gmem_read_ptr(0x100010, 16) == alias.data() + 0x10);
	CHECK(keel_gmem_read_ptr(0x108010, 16) == view.data() + 0x8010);
	CHECK(keel_gmem_read_ptr(0x107ff0, 0x20) == nullptr); // crosses two ranges
	CHECK(keel_gmem_read_ptr(0x10c000, 4) == nullptr);    // hole
	CHECK(keel_gmem_read_ptr(0x100000, 0x8001) == nullptr);
	std::vector<uint8_t> out(0x100, 0xee);
	CHECK(keel_gmem_copy_out(0x107f80, out.data(), 0x100)); // across the two ranges
	CHECK(std::memcmp(out.data(), alias.data() + 0x7f80, 0x80) == 0 && std::memcmp(out.data() + 0x80, view.data() + 0x8000, 0x80) == 0);
	std::vector<uint8_t> big(0x8000, 0xee);
	CHECK(!keel_gmem_copy_out(0x10a000, big.data(), 0x8000)); // 0x2000 mapped, 0x4000 hole, 0x2000 mapped
	CHECK(std::memcmp(big.data(), view.data() + 0xa000, 0x2000) == 0);
	bool zero = true;
	for (size_t i = 0x2000; i < 0x6000; i++) zero &= big[i] == 0;
	CHECK(zero); // the hole is zeroed
	CHECK(std::memcmp(big.data() + 0x6000, view.data() + 0x10000, 0x2000) == 0);
	// writes: through the alias for aliased pages, the guest view otherwise, listener told once
	uint8_t src[8] = {1, 2, 3, 4, 5, 6, 7, 8};
	g_cpuw.clear();
	CHECK(keel_gmem_write(0x100100, src, 8));
	CHECK(std::memcmp(alias.data() + 0x100, src, 8) == 0 && view[0x100] == static_cast<uint8_t>(0x100 * 7));
	CHECK(keel_gmem_write(0x108100, src, 8) && std::memcmp(view.data() + 0x8100, src, 8) == 0);
	CHECK(g_cpuw.size() == 2 && g_cpuw[0].first == 0x100100 && g_cpuw[0].second == 8);
	CHECK(!keel_gmem_write(0x10bffc, src, 8)); // runs into the hole: false, the mapped part was written
	CHECK(std::memcmp(view.data() + 0xbffc, src, 4) == 0);
	CHECK(keel_gmem_host(0x100000) == view.data());
	keel_gmem_shutdown();
}

// Readers see a consistent range while a writer re-registers and cuts (run under TSan too).
static void TestConcurrent() {
	Fresh();
	std::atomic<bool> stop {false};
	std::atomic<uint64_t> bad {0}, reads {0};
	keel_gmem_register(0x200000, 0x10000, 3, nullptr, KEEL_GMEM_NO_ARENA);
	std::vector<std::thread> rs;
	for (int t = 0; t < 4; t++) {
		rs.emplace_back([&] {
			KeelRange r;
			while (!stop.load()) {
				if (keel_gmem_query(0x208000, &r)) {
					if (r.base > 0x208000 || r.base + r.size <= 0x208000 || r.size == 0) bad++;
				}
				const uint64_t sp = keel_gmem_mapped_span(0x200000, 0x10000);
				if (sp > 0x10000) bad++;
				reads++;
			}
		});
	}
	std::mt19937_64 rng(7);
	for (int i = 0; i < 20000; i++) {
		const uint64_t off = (rng() % 16) * 0x1000, len = (1 + rng() % 4) * 0x1000;
		if (rng() & 1) keel_gmem_register(0x200000 + off, len, 3, nullptr, KEEL_GMEM_NO_ARENA);
		else keel_gmem_unregister(0x200000 + off, len);
	}
	stop = true;
	for (auto& t: rs) t.join();
	CHECK_EQ(bad.load(), 0u);
	CHECK(reads.load() > 0);
	keel_gmem_shutdown();
}

// Model: per 4 KiB page {id, flags, aliased}. A piece is a maximal run of one id.
struct MPage { uint64_t id = 0; uint32_t flags = 0; bool alias = false; };

static void TestModel(uint64_t seed) {
	Fresh();
	std::mt19937_64 rng(seed);
	const int N = 256;
	std::vector<MPage> m(N);
	uint64_t next_id = 1;
	const uint64_t base = 0x400000;
	static uint8_t aliases[64];
	int bad = 0;
	auto cut_ids = [&](int lo, int hi) { // [lo, hi) removed: remainders on each side get fresh ids and lose the alias
		std::map<uint64_t, bool> seen;
		for (int i = lo; i < hi; i++) if (m[i].id) seen[m[i].id] = true;
		for (auto& [id, _]: seen) {
			uint64_t left = next_id++, right = next_id++;
			for (int i = 0; i < N; i++) {
				if (m[i].id != id) continue;
				if (i >= lo && i < hi) continue;
				m[i].id = i < lo ? left : right;
				m[i].alias = false;
			}
		}
		for (int i = lo; i < hi; i++) m[i] = MPage {};
	};
	for (int step = 0; step < 10000; step++) {
		int lo = static_cast<int>(rng() % N), len = 1 + static_cast<int>(rng() % 12);
		int hi = lo + len > N ? N : lo + len;
		switch (rng() % 3) {
		case 0: {
			const uint32_t fl = 1 + static_cast<uint32_t>(rng() % 7);
			const bool al = rng() & 1;
			// the alias-swap special case: exact same piece, same flags, no alias yet
			bool swap = false;
			if (al && m[lo].id && !m[lo].alias && m[lo].flags == fl) {
				int a = lo, b = lo;
				while (a > 0 && m[a - 1].id == m[lo].id) a--;
				while (b + 1 < N && m[b + 1].id == m[lo].id) b++;
				swap = a == lo && b == hi - 1;
			}
			keel_gmem_register(base + lo * PG, (hi - lo) * PG, fl, al ? aliases : nullptr, KEEL_GMEM_NO_ARENA);
			if (swap) {
				for (int i = lo; i < hi; i++) m[i].alias = true;
			} else {
				cut_ids(lo, hi);
				uint64_t id = next_id++;
				for (int i = lo; i < hi; i++) m[i] = {id, fl, al};
			}
			break;
		}
		case 1:
			keel_gmem_unregister(base + lo * PG, (hi - lo) * PG);
			cut_ids(lo, hi);
			break;
		default: {
			const uint32_t fl = 1 + static_cast<uint32_t>(rng() % 7);
			bool covered = true;
			for (int i = lo; i < hi; i++) covered &= m[i].id != 0;
			const int rc = keel_gmem_protect(base + lo * PG, (hi - lo) * PG, fl);
			if (covered != (rc == 0)) bad++;
			if (covered) { // exact piece only
				int a = lo, b = lo;
				while (a > 0 && m[a - 1].id == m[lo].id) a--;
				while (b + 1 < N && m[b + 1].id == m[lo].id) b++;
				if (a == lo && b == hi - 1) for (int i = lo; i < hi; i++) m[i].flags = fl;
			}
		}
		}
		if (step % 50 == 0 || step == 9999) {
			for (int i = 0; i < N; i++) {
				KeelRange r;
				const bool q = keel_gmem_query(base + i * PG, &r);
				if (q != (m[i].id != 0)) { bad++; continue; }
				if (!q) continue;
				int a = i, b = i;
				while (a > 0 && m[a - 1].id == m[i].id) a--;
				while (b + 1 < N && m[b + 1].id == m[i].id) b++;
				if (r.base != base + a * PG || r.size != static_cast<uint64_t>(b - a + 1) * PG || r.flags != m[i].flags ||
				    (r.alias != nullptr) != m[i].alias)
					bad++;
			}
		}
	}
	if (bad) std::printf("model seed %llu: %d mismatches\n", static_cast<unsigned long long>(seed), bad);
	CHECK_EQ(bad, 0);
	keel_gmem_shutdown();
}

int main() {
	TestBasic();
	TestAccess();
	TestConcurrent();
	for (uint64_t seed: {1ull, 2ull, 3ull, 20261211ull}) {
		std::printf("model seed %llu\n", static_cast<unsigned long long>(seed));
		TestModel(seed);
	}
	return Finish("KeelGmemRanges");
}
