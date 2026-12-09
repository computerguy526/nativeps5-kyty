// KYTY_STREAM_COPY_AUDIT (graphics/host_gpu/renderer/cache/streamCopyAudit.h): the pure parts.
// CPU only, synthetic data, no Vulkan device:
//  - the switch value, the overlap rule (touching ranges do not overlap, one byte does);
//  - the unmap ring: serials, "an unmap since" by serial, wrap-around and the Unknown answer when
//    entries newer than the defer were dropped;
//  - Compare: equal strings, one changed byte at each position of a word, a short tail, first/last;
//  - Classify: every branch;
//  - a deferred-copy model (a command processor that defers copies, a recorder that makes them
//    later, a guest that unmaps / re-maps / writes in between): the audit names the race of each
//    scenario and stays silent when nothing raced; three rule mutations are caught.

#include "graphics/host_gpu/renderer/cache/streamCopyAudit.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics::StreamCopyAudit;

int g_checks   = 0;
int g_failures = 0;

void Check(bool condition, const std::string& what) {
	g_checks++;
	if (!condition) {
		std::printf("StreamCopyAuditTests: failed: %s\n", what.c_str());
		g_failures++;
	}
}

void TestParse() {
	Check(!ParseEnabled(nullptr), "unset is off");
	Check(ParseEnabled("1"), "1 is on");
	Check(!ParseEnabled("0"), "0 is off");
	Check(!ParseEnabled(""), "empty is off");
	Check(!ParseEnabled("10"), "10 is off");
	Check(!ParseEnabled("yes"), "yes is off");
}

void TestOverlaps() {
	Check(Overlaps(0x1000, 0x100, 0x10ff, 1), "last byte overlaps");
	Check(!Overlaps(0x1000, 0x100, 0x1100, 0x100), "touching after does not");
	Check(!Overlaps(0x1100, 0x100, 0x1000, 0x100), "touching before does not");
	Check(Overlaps(0x1000, 0x10000, 0x5000, 4), "inside overlaps");
	Check(Overlaps(0x5000, 4, 0x1000, 0x10000), "containing overlaps");
	Check(!Overlaps(0x1000, 0, 0x1000, 0x10), "empty never overlaps");
	Check(!Overlaps(0x1000, 0x10, 0x1000, 0), "empty never overlaps (b)");
}

void TestRing() {
	UnmapRing ring;
	Check(ring.Last() == 0, "empty ring: last 0");
	Check(ring.OverlapSince(0, 0x1000, 0x10) == UnmapRing::Overlap::No, "empty ring: no overlap");
	const auto s1 = ring.Note(0x10000, 0x10000);
	const auto s2 = ring.Note(0x30000, 0x10000);
	Check(s1 == 1 && s2 == 2 && ring.Last() == 2, "serials count from 1");
	Check(ring.OverlapSince(0, 0x10040, 0x40) == UnmapRing::Overlap::Yes, "an unmap since 0");
	Check(ring.OverlapSince(1, 0x10040, 0x40) == UnmapRing::Overlap::No,
	      "the unmap before the defer does not count");
	Check(ring.OverlapSince(1, 0x30000, 4) == UnmapRing::Overlap::Yes, "the newer one counts");
	Check(ring.OverlapSince(2, 0x30000, 4) == UnmapRing::Overlap::No, "nothing since the newest");
	Check(ring.OverlapSince(0, 0x20000, 0x10000) == UnmapRing::Overlap::No,
	      "a range between the two is untouched");
	Check(ring.OverlapSince(5, 0x30000, 4) == UnmapRing::Overlap::No, "since beyond last: no");

	// Wrap: Capacity + 10 unmaps of other ranges after one over the copy.
	UnmapRing wrap;
	const auto since = wrap.Note(0x1000, 0x1000); // before the defer
	const auto hit   = wrap.Note(0x50000, 0x1000);
	for (size_t i = 0; i < UnmapRing::Capacity + 10; i++) {
		(void)wrap.Note(0x100000 + i * 0x10000, 0x10000);
	}
	Check(wrap.Last() == since + 1 + UnmapRing::Capacity + 10, "serials keep counting");
	Check(wrap.OverlapSince(since, 0x50000, 4) == UnmapRing::Overlap::Unknown,
	      "the overlapping unmap was dropped: unknown, not no");
	(void)hit;
	Check(wrap.OverlapSince(wrap.Last() - 5, 0x50000, 4) == UnmapRing::Overlap::No,
	      "recent defer, no kept overlap, nothing dropped since: no");
	const uint64_t kept_addr = 0x100000 + (UnmapRing::Capacity + 9) * 0x10000; // the newest
	Check(wrap.OverlapSince(since, kept_addr + 8, 4) == UnmapRing::Overlap::Yes,
	      "a kept overlapping unmap is yes even when older ones were dropped");
}

void TestCompare() {
	std::vector<uint8_t> a(64), b(64);
	for (size_t i = 0; i < a.size(); i++) {
		a[i] = b[i] = static_cast<uint8_t>(i * 7 + 1);
	}
	Check(Compare(a.data(), b.data(), 64).Same(), "equal strings");
	for (uint64_t pos = 0; pos < 64; pos++) {
		auto c = b;
		c[pos] ^= 0x40;
		const auto d = Compare(a.data(), c.data(), 64);
		Check(d.words == 1 && d.first == pos && d.last == pos,
		      "one changed byte at " + std::to_string(pos));
	}
	auto c = b;
	c[5] ^= 1;
	c[6] ^= 1;
	c[40] ^= 1;
	const auto d = Compare(a.data(), c.data(), 64);
	Check(d.words == 2 && d.first == 5 && d.last == 40, "two words, first 5 last 40");
	// Short tail (size not a multiple of 4).
	std::vector<uint8_t> t1 {1, 2, 3, 4, 5, 6}, t2 {1, 2, 3, 4, 5, 7};
	const auto dt = Compare(t1.data(), t2.data(), 6);
	Check(dt.words == 1 && dt.first == 5 && dt.last == 5, "short tail difference");
	Check(Compare(t1.data(), t1.data(), 6).Same(), "short tail equal");
	Check(Compare(t1.data(), t2.data(), 0).Same(), "empty is the same");
}

void TestClassify() {
	using O = UnmapRing::Overlap;
	Check(Classify(true, false, false, O::Yes) == Kind::CpUnreadable, "no reference first");
	Check(Classify(false, true, true, O::Yes) == Kind::Same, "same bytes are same (even zero)");
	Check(Classify(false, false, true, O::No) == Kind::Zero, "unreadable at the copy: zero");
	Check(Classify(false, false, false, O::Yes) == Kind::Remapped, "unmap since: remapped");
	Check(Classify(false, false, false, O::Unknown) == Kind::Unknown, "dropped: unknown");
	Check(Classify(false, false, false, O::No) == Kind::Written, "no unmap: written");
	Check(std::string(KindName(Kind::Written)) == "written", "kind names");
	Check(std::string(KindName(Kind::Remapped)) == "remapped", "kind names (b)");
}

// ---- a deferred-copy model -------------------------------------------------------------------
// Guest memory = 64 KiB pages mapped to physical blocks; the CP defers copies of small ranges, the
// recorder makes them later; the guest unmaps (page gone), re-maps (another block) or writes.

constexpr uint64_t kPage = 0x10000;

struct Guest {
	std::map<uint64_t, std::vector<uint8_t>> pages; // page base -> bytes (mapped)
	bool Read(uint64_t va, uint8_t* out, uint64_t n) const {
		for (uint64_t i = 0; i < n; i++) {
			auto it = pages.find((va + i) & ~(kPage - 1));
			if (it == pages.end()) {
				return false;
			}
			out[i] = it->second[(va + i) & (kPage - 1)];
		}
		return true;
	}
	void Map(uint64_t base, uint8_t fill) { pages[base] = std::vector<uint8_t>(kPage, fill); }
	void Unmap(uint64_t base) { pages.erase(base); }
	void Write(uint64_t va, uint8_t v) { pages[va & ~(kPage - 1)][va & (kPage - 1)] = v; }
};

struct Pending {
	uint64_t             va = 0, n = 0, serial = 0;
	bool                 cp_unreadable = false;
	std::vector<uint8_t> cp;
};

enum class Mutation { None, IgnoreUnreadable, RingFromZero, CompareFirstWordOnly };

Kind Audit(const Pending& p, const Guest& g, const UnmapRing& ring, Mutation m) {
	std::vector<uint8_t> copied(p.n, 0);
	const bool           unreadable = !g.Read(p.va, copied.data(), p.n);
	if (unreadable) {
		std::fill(copied.begin(), copied.end(), 0);
	}
	Diff d = Compare(p.cp.data(), copied.data(), p.n);
	if (m == Mutation::CompareFirstWordOnly) {
		d = Compare(p.cp.data(), copied.data(), p.n < 4 ? p.n : 4);
	}
	const auto overlap =
	    ring.OverlapSince(m == Mutation::RingFromZero ? ring.Last() : p.serial, p.va, p.n);
	return Classify(p.cp_unreadable, d.Same(),
	                m == Mutation::IgnoreUnreadable ? false : unreadable, overlap);
}

Pending Defer(const Guest& g, const UnmapRing& ring, uint64_t va, uint64_t n) {
	Pending p;
	p.va = va;
	p.n  = n;
	p.cp.resize(n);
	p.cp_unreadable = !g.Read(va, p.cp.data(), n);
	p.serial        = ring.Last();
	return p;
}

enum class Scenario { Quiet, Unmapped, Remapped, Written, OtherPageUnmapped, WriteBeforeDefer };

Kind RunScenario(Scenario s, Mutation m) {
	Guest     g;
	UnmapRing ring;
	g.Map(0x400000, 0x11);
	g.Map(0x410000, 0x22);
	if (s == Scenario::WriteBeforeDefer) {
		g.Write(0x400100, 0x99); // before the CP's draw: part of what the draw must see
	}
	// A 48-byte bone matrix at the end of the first page (the copy that is deferred).
	const Pending p = Defer(g, ring, 0x400100, 48);
	switch (s) {
		case Scenario::Quiet:
		case Scenario::WriteBeforeDefer: break;
		case Scenario::Unmapped:
			(void)ring.Note(0x400000, kPage);
			g.Unmap(0x400000);
			break;
		case Scenario::Remapped:
			(void)ring.Note(0x400000, kPage);
			g.Unmap(0x400000);
			g.Map(0x400000, 0x77); // another physical block at the same address
			break;
		case Scenario::Written: g.Write(0x400128, 0x5a); break; // a guest thread, after the draw
		case Scenario::OtherPageUnmapped:
			(void)ring.Note(0x410000, kPage);
			g.Unmap(0x410000);
			break;
	}
	return Audit(p, g, ring, m);
}

void TestModel() {
	struct Row {
		Scenario    s;
		Kind        expected;
		const char* name;
	};
	const Row rows[] = {
	    {Scenario::Quiet, Kind::Same, "quiet"},
	    {Scenario::WriteBeforeDefer, Kind::Same, "write before the defer"},
	    {Scenario::OtherPageUnmapped, Kind::Same, "another page unmapped"},
	    {Scenario::Unmapped, Kind::Zero, "unmapped before the copy"},
	    {Scenario::Remapped, Kind::Remapped, "re-mapped before the copy"},
	    {Scenario::Written, Kind::Written, "guest write before the copy"},
	};
	for (const auto& r: rows) {
		Check(RunScenario(r.s, Mutation::None) == r.expected,
		      std::string("model: ") + r.name + " -> " + KindName(r.expected));
	}
	// Mutations: each must misname at least one scenario.
	const struct {
		Mutation    m;
		const char* name;
	} mutants[] = {{Mutation::IgnoreUnreadable, "unreadable ignored"},
	               {Mutation::RingFromZero, "ring checked from the newest serial"},
	               {Mutation::CompareFirstWordOnly, "only the first word compared"}};
	for (const auto& mu: mutants) {
		bool caught = false;
		for (const auto& r: rows) {
			caught |= RunScenario(r.s, mu.m) != r.expected;
		}
		Check(caught, std::string("mutant caught: ") + mu.name);
	}

	// Random: many copies, a random guest; "same" exactly when the copied bytes equal the CP's.
	std::mt19937_64 rng(1207);
	int             wrong = 0;
	for (int iter = 0; iter < 2000; iter++) {
		Guest     g;
		UnmapRing ring;
		for (uint64_t b = 0; b < 4; b++) {
			g.Map(0x800000 + b * kPage, static_cast<uint8_t>(rng()));
		}
		const uint64_t va = 0x800000 + (rng() % (4 * kPage - 256));
		const uint64_t n  = 4 + (rng() % 200);
		const Pending  p  = Defer(g, ring, va, n);
		const int      op = static_cast<int>(rng() % 4);
		const uint64_t pb = 0x800000 + (rng() % 4) * kPage;
		bool           touched_by_unmap = false;
		if (op == 1) {
			(void)ring.Note(pb, kPage);
			g.Unmap(pb);
			touched_by_unmap = Overlaps(pb, kPage, va, n);
		} else if (op == 2) {
			(void)ring.Note(pb, kPage);
			g.Unmap(pb);
			g.Map(pb, static_cast<uint8_t>(rng()));
			touched_by_unmap = Overlaps(pb, kPage, va, n);
		} else if (op == 3) {
			g.Write(0x800000 + (rng() % (4 * kPage)), static_cast<uint8_t>(rng()));
		}
		std::vector<uint8_t> now(n);
		const bool           readable = g.Read(va, now.data(), n);
		if (!readable) {
			std::fill(now.begin(), now.end(), 0);
		}
		const bool same = std::memcmp(now.data(), p.cp.data(), n) == 0;
		const Kind k    = Audit(p, g, ring, Mutation::None);
		const Kind want = same          ? Kind::Same
		                  : !readable   ? Kind::Zero
		                  : touched_by_unmap ? Kind::Remapped
		                                     : Kind::Written;
		wrong += k != want ? 1 : 0;
	}
	Check(wrong == 0, "random model: " + std::to_string(wrong) + " misclassified of 2000");
}

} // namespace

int main() {
	TestParse();
	TestOverlaps();
	TestRing();
	TestCompare();
	TestClassify();
	TestModel();
	std::printf("StreamCopyAuditTests: %d checks, %d failures\n", g_checks, g_failures);
	return g_failures == 0 ? 0 : 1;
}
