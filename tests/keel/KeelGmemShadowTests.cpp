// SPDX-License-Identifier: GPL-2.0-only
// keel/gmem shadow mode: a reference table (the host's own, fed the same register / unregister / protect calls with the
// runtime's semantics) must agree after every call over a random stream; an injected difference is counted and printed
// (first eight only); read answers are compared one in 64. Synthetic data only.
#include "check.h"
#include "gmem_ranges.h"
#include "keel/gmem.h"

#include <cstring>
#include <random>
#include <vector>

using namespace Keel::Gmem;

static Table g_ref;
static std::vector<uint8_t> g_view;
static uint64_t g_view_base;

static int RefQuery(void*, uint64_t addr, uint64_t* base, uint64_t* size, uint32_t* flags, const void** alias) {
	uint64_t b;
	const Piece* p;
	if (!g_ref.Find(addr, &b, &p)) return -1;
	*base = b;
	*size = p->size;
	*flags = p->flags;
	*alias = p->alias;
	return 0;
}
static bool RefCopy(void*, uint64_t addr, void* dst, uint64_t size) {
	if (addr < g_view_base || addr + size > g_view_base + g_view.size()) return false;
	std::memcpy(dst, g_view.data() + (addr - g_view_base), size);
	return true;
}

static void Setup() {
	g_ref = Table();
	g_view.assign(0x100000, 0);
	g_view_base = 0x1000000;
	keel_gmem_shutdown();
	KeelGmemHost h {};
	h.bias = reinterpret_cast<uint64_t>(g_view.data()) - g_view_base;
	h.query_memory = RefQuery;
	h.ref_copy_out = RefCopy;
	keel_gmem_init(&h);
	keel_gmem_shadow_enable(true);
}

static uint8_t g_al[4];
static uint32_t g_gen = 1;

static void Both(int op, uint64_t base, uint64_t size, uint32_t flags, bool alias) {
	g_gen++;
	switch (op) {
	case 0:
		if (!g_ref.SwapAlias(base, size, flags, alias ? g_al : nullptr, KEEL_GMEM_NO_ARENA, g_gen))
			g_ref.Register(base, size, flags, alias ? g_al : nullptr, KEEL_GMEM_NO_ARENA, g_gen, nullptr);
		keel_gmem_register(base, size, flags, alias ? g_al : nullptr, KEEL_GMEM_NO_ARENA);
		break;
	case 1:
		g_ref.Cut(base, size, nullptr, g_gen);
		keel_gmem_unregister(base, size);
		break;
	default:
		if (g_ref.Covered(base, size)) g_ref.SetFlagsExact(base, size, flags, g_gen);
		keel_gmem_protect(base, size, flags);
	}
}

int main() {
	Setup();
	std::mt19937_64 rng(11);
	bool dbg = false;
	for (int i = 0; i < 20000; i++) {
		const uint64_t base = g_view_base + (rng() % 200) * 4096, size = (1 + rng() % 8) * 4096;
		const int op = static_cast<int>(rng() % 3);
		const uint32_t fl = 1 + static_cast<uint32_t>(rng() % 7);
		const bool al = rng() & 1;
		Both(op, base, size, fl, al);
		if (keel_gmem_shadow_mismatches() != 0 && !dbg) {
			dbg = true;
			std::printf("first mismatch at step %d op %d base %llx size %llx flags %x alias %d\n", i, op, (unsigned long long)base,
			            (unsigned long long)size, fl, al);
		}
	}
	CHECK_EQ(keel_gmem_shadow_mismatches(), 0u);
	CHECK(keel_gmem_shadow_checks() > 20000);

	// reads: 1 in 64 compared; identical bytes -> no mismatch, a divergent reference -> counted
	g_ref.Register(g_view_base + 0x80000, 0x4000, 3, nullptr, KEEL_GMEM_NO_ARENA, 1, nullptr);
	keel_gmem_register(g_view_base + 0x80000, 0x4000, 3, nullptr, KEEL_GMEM_NO_ARENA);
	uint8_t buf[64];
	for (int i = 0; i < 640; i++) keel_gmem_copy_out(g_view_base + 0x80000, buf, 64);
	CHECK_EQ(keel_gmem_shadow_mismatches(), 0u);
	// divergence: the reference's bytes differ from what gmem reads (give the reference its own buffer)
	static std::vector<uint8_t> other(0x100000, 0x55);
	g_view.swap(other); // RefCopy now reads 0x55, gmem still reads the old buffer via bias
	for (int i = 0; i < 640; i++) keel_gmem_copy_out(g_view_base + 0x80000, buf, 64);
	CHECK(keel_gmem_shadow_mismatches() >= 10);
	g_view.swap(other);

	// injected table difference: the reference misses one registration
	const uint64_t before = keel_gmem_shadow_mismatches();
	keel_gmem_register(g_view_base + 0x90000, 0x1000, 3, nullptr, KEEL_GMEM_NO_ARENA); // not in the reference
	CHECK(keel_gmem_shadow_mismatches() > before);
	// and one with different flags
	const uint64_t b2 = keel_gmem_shadow_mismatches();
	g_ref.Register(g_view_base + 0x92000, 0x1000, 3, nullptr, KEEL_GMEM_NO_ARENA, 1, nullptr);
	keel_gmem_register(g_view_base + 0x92000, 0x1000, 5, nullptr, KEEL_GMEM_NO_ARENA);
	CHECK(keel_gmem_shadow_mismatches() > b2);
	char s[200];
	keel_gmem_format_stats(s, sizeof s);
	std::printf("%s\n", s);
	// shadow off: no checks, no changes of answers
	keel_gmem_shadow_enable(false);
	const uint64_t c = keel_gmem_shadow_checks();
	keel_gmem_register(g_view_base + 0x94000, 0x1000, 3, nullptr, KEEL_GMEM_NO_ARENA);
	CHECK_EQ(keel_gmem_shadow_checks(), c);
	keel_gmem_shutdown();
	return Finish("KeelGmemShadow");
}
