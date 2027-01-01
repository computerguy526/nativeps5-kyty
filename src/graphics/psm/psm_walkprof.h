// psm: NPS5_PSM_WALKPROF=1 (default off): where a program lookup's time goes (the DRAWPROF laps "prog-ps" / "prog-vs" and
// a dispatch's program step), split into the parts of psm_program.cpp's Get(): building the key, waiting for the program
// lock, finding the source, the runtime, the resource walk (MaterializeResources) and inside it the guest reads, the
// permutation choice, the mip-statistics twin. One line a stage every report (DRAWPROF's cadence, else every 200,000
// lookups). Diagnostic only: it changes no result and no cache key (psm side only, nothing in the recompiler).
//
// The guest reads are timed on every 8th walk of a thread only (two clock reads a read would otherwise weigh on the walk
// it measures); their share of those walks' time is reported, and that share of the walk's mean is the estimate of the
// read cost. Counts (reads, words) are taken on every walk. Pure: tests/psm/psm_walkprof_test.cpp.
#ifndef KYTY_GRAPHICS_PSM_PSM_WALKPROF_H_
#define KYTY_GRAPHICS_PSM_PSM_WALKPROF_H_

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace Libs::Graphics::Psm::WalkProf {

enum class Part : uint8_t { Key, Lock, Source, Runtime, Walk, Perm, Count, Total, Parts };
enum class Stage : uint8_t { Vs, Ps, Cs, Other, Stages };

constexpr uint32_t kSampleEvery = 8;    // reads timed on one walk in this many (per thread)
constexpr uint64_t kFlushEvery  = 1024; // a thread's tally goes into the shared one after this many lookups

[[nodiscard]] inline bool ParseOn(const char* text) {
	return text != nullptr && std::strcmp(text, "1") == 0;
}

struct Tally {
	uint64_t lookups = 0;            // Get() calls that got past the key
	uint64_t walks   = 0;            // ... that walked
	uint64_t ns[static_cast<int>(Part::Parts)] {};
	uint64_t reads = 0, words = 0;   // guest reads of the walks (ReadGuest + TryReadGuest), words they read
	uint64_t sampled_walks = 0, sampled_walk_ns = 0, sampled_read_ns = 0, sampled_reads = 0;
	uint64_t perm_scanned = 0;       // programs compared in the permutation loop
	uint64_t new_perms = 0, failed = 0, blocked = 0;

	void Add(const Tally& o) {
		lookups += o.lookups;
		walks += o.walks;
		for (int i = 0; i < static_cast<int>(Part::Parts); i++) {
			ns[i] += o.ns[i];
		}
		reads += o.reads;
		words += o.words;
		sampled_walks += o.sampled_walks;
		sampled_walk_ns += o.sampled_walk_ns;
		sampled_read_ns += o.sampled_read_ns;
		sampled_reads += o.sampled_reads;
		perm_scanned += o.perm_scanned;
		new_perms += o.new_perms;
		failed += o.failed;
		blocked += o.blocked;
	}
	void Clear() { *this = Tally {}; }

	// Share of the sampled walks' time spent in guest reads, 0..1 (0 without samples).
	[[nodiscard]] double ReadShare() const {
		if (sampled_walk_ns == 0) {
			return 0.0;
		}
		const double share = static_cast<double>(sampled_read_ns) / static_cast<double>(sampled_walk_ns);
		return share > 1.0 ? 1.0 : share;
	}
	// Mean ns of a part per lookup (Walk: per walk).
	[[nodiscard]] double Mean(Part part) const {
		const uint64_t n = part == Part::Walk ? walks : lookups;
		return n == 0 ? 0.0 : static_cast<double>(ns[static_cast<int>(part)]) / static_cast<double>(n);
	}
	// Estimated read ns of a walk: the sampled share of the walk's mean.
	[[nodiscard]] double ReadsMean() const { return Mean(Part::Walk) * ReadShare(); }
	// Mean ns of one guest read, from the sampled walks.
	[[nodiscard]] double NsPerRead() const {
		return sampled_reads == 0 ? 0.0 : static_cast<double>(sampled_read_ns) / static_cast<double>(sampled_reads);
	}
};

[[nodiscard]] inline const char* StageName(Stage stage) {
	switch (stage) {
		case Stage::Vs: return "vs";
		case Stage::Ps: return "ps";
		case Stage::Cs: return "cs";
		default: return "other";
	}
}

// The report line of one stage (without the "[psm] " prefix), or "" when the tally is empty.
[[nodiscard]] inline std::string Format(Stage stage, const Tally& t) {
	if (t.lookups == 0) {
		return {};
	}
	const auto per = [&](uint64_t v, uint64_t n) { return n == 0 ? 0.0 : static_cast<double>(v) / static_cast<double>(n); };
	char       text[640];
	std::snprintf(text, sizeof(text),
	              "walk profile %s: %llu lookups, %llu walks; ns a lookup: total %.0f = key %.0f lock %.0f source %.0f "
	              "runtime %.0f walk %.0f perm %.0f count %.0f | walk %.0f ns a walk, reads ~%.0f (%.0f %%, %.1f reads %.1f "
	              "words a walk, %.0f ns a read) other ~%.0f | perms scanned %.2f, new %llu, failed %llu, blocked %llu",
	              StageName(stage), static_cast<unsigned long long>(t.lookups), static_cast<unsigned long long>(t.walks),
	              t.Mean(Part::Total), t.Mean(Part::Key), t.Mean(Part::Lock), t.Mean(Part::Source), t.Mean(Part::Runtime),
	              per(t.ns[static_cast<int>(Part::Walk)], t.lookups), t.Mean(Part::Perm), t.Mean(Part::Count),
	              t.Mean(Part::Walk), t.ReadsMean(), t.ReadShare() * 100.0, per(t.reads, t.walks), per(t.words, t.walks),
	              t.NsPerRead(), t.Mean(Part::Walk) - t.ReadsMean(), per(t.perm_scanned, t.walks),
	              static_cast<unsigned long long>(t.new_perms), static_cast<unsigned long long>(t.failed),
	              static_cast<unsigned long long>(t.blocked));
	return text;
}

} // namespace Libs::Graphics::Psm::WalkProf

#endif // KYTY_GRAPHICS_PSM_PSM_WALKPROF_H_
