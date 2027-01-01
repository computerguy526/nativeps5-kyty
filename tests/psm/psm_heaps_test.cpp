// psm_heaps.h on synthetic stages: the first touch of a page inside a heap whose base a program is given without any recording
// (the vertex explosion of a skinning kernel that read zeros for one frame). No GPU, no game.
#include "graphics/psm/psm_heaps.h"
#include "graphics/psm/psm_settings.h"
#include "psm_test.h"

#include <map>
#include <vector>

using namespace Libs::Graphics::Psm;

namespace {

constexpr uint64_t MiB  = 1u << 20u;
constexpr uint64_t Heap = 0x5000000000ull; // a 64 KiB aligned base, as a skinning kernel gets in two SRT dwords

struct Table {
	std::map<uint64_t, uint64_t> backed; // address -> bytes asked
	uint32_t                     calls = 0;
	[[nodiscard]] bool Has(uint64_t address) const { return backed.contains(address); }
};

std::vector<uint32_t> Srt(uint64_t base, uint32_t at) {
	std::vector<uint32_t> flat(100, 0x12345u); // other words: not 64 KiB aligned
	flat[at]     = uint32_t(base);
	flat[at + 1] = uint32_t(base >> 32u);
	return flat;
}

uint32_t Run(Heaps::Walker& w, Table& t, const std::vector<uint32_t>& user, const std::vector<uint32_t>& flat, uint64_t gen,
             uint64_t frame, bool mapped = true) {
	return w.Stage(
	    user, 0, flat, gen, frame, [&](uint64_t) { return mapped; },
	    [&](uint64_t a, uint64_t n) {
		    t.backed[a] = n;
		    t.calls++;
	    });
}

} // namespace

// The base is in dwords 93/94 of the flattened SRT and in no user-data pair: only the heap walk finds it. Without the word
// (bytes 0) nothing is put into the table and the first read of its pages is zero.
PSM_TEST(heap_base_in_the_srt_is_walked) {
	Table t;
	Heaps::Walker off(0);
	PSM_EQ(Run(off, t, {}, Srt(Heap, 93), 1, 1), 0u);
	PSM_CHECK(!t.Has(Heap));
	Heaps::Walker on(16 * MiB);
	PSM_EQ(Run(on, t, {}, Srt(Heap, 93), 1, 1), 1u);
	PSM_CHECK(t.Has(Heap));
	PSM_EQ(t.backed[Heap], 16 * MiB);
}

PSM_TEST(user_data_pair_and_srt_pair_both) {
	Table t;
	Heaps::Walker w(16 * MiB);
	std::vector<uint32_t> user = {0x00070000u, 0x30u};
	PSM_EQ(Run(w, t, user, Srt(Heap, 10), 1, 1), 2u);
	PSM_CHECK(t.Has(0x3000070000ull) && t.Has(Heap));
}

// Random dwords are no bases: unaligned, zero high half, past 40 bits, and a base that is not mapped.
PSM_TEST(no_base_no_walk) {
	Table t;
	Heaps::Walker w(16 * MiB);
	PSM_EQ(Run(w, t, {}, std::vector<uint32_t>(64, 0x1234u), 1, 1), 0u);
	PSM_EQ(Run(w, t, {}, Srt(0x20000ull, 4), 1, 1), 0u);       // below 4 GiB
	PSM_EQ(Run(w, t, {}, Srt(0x10000000000ull, 4), 1, 1), 0u); // 2^40
	PSM_EQ(Run(w, t, {}, Srt(Heap, 4), 1, 1, false), 0u);      // not mapped
	PSM_EQ(t.calls, 0u);
}

// Once per mapping change in a later frame: the guest's maps come many times a frame, a walk each time would cost 16 MiB of lookups.
PSM_TEST(walked_once_until_the_mapping_changes) {
	Table t;
	Heaps::Walker w(16 * MiB);
	const auto flat = Srt(Heap, 93);
	PSM_EQ(Run(w, t, {}, flat, 1, 1), 1u);
	PSM_EQ(Run(w, t, {}, flat, 1, 1), 0u);
	PSM_EQ(Run(w, t, {}, flat, 1, 2), 0u); // nothing mapped meanwhile
	PSM_EQ(Run(w, t, {}, flat, 2, 2), 1u); // mapped, a later frame
	PSM_EQ(Run(w, t, {}, flat, 3, 2), 0u); // same frame as the last walk
	PSM_EQ(Run(w, t, {}, flat, 3, 3), 1u);
}

// A heap mapped and used in the same frame, or a page mapped again: the walk is a frame too late, the map is queued.
PSM_TEST(a_map_inside_a_walked_heap_comes_before_the_next_stage) {
	Table t;
	Heaps::Walker w(16 * MiB);
	PSM_CHECK(!w.NoteMap(Heap + 5 * MiB, 0x10000)); // not walked yet: nothing queued
	PSM_EQ(w.Pending([&](uint64_t, uint64_t) { t.calls++; }), 0u);
	PSM_EQ(Run(w, t, {}, Srt(Heap, 93), 1, 1), 1u);
	PSM_CHECK(w.NoteMap(Heap + 5 * MiB, 0x10000));
	PSM_CHECK(!w.NoteMap(Heap + 20 * MiB, 0x10000)); // outside it
	t.calls = 0;
	std::vector<std::pair<uint64_t, uint64_t>> got;
	PSM_EQ(w.Pending([&](uint64_t a, uint64_t n) { got.emplace_back(a, n); }), 1u);
	PSM_CHECK(got.size() == 1 && got[0].first == Heap + 5 * MiB && got[0].second == 0x10000);
	PSM_EQ(w.Pending([&](uint64_t, uint64_t) { t.calls++; }), 0u); // taken once
}

// A page met missing brings its aligned window: the pages around it, which is where the next first touches of one level load are.
PSM_TEST(a_first_touch_brings_its_window) {
	const auto w = Heaps::FaultWindow(0x5001904000ull, 4 * MiB, 16384);
	PSM_EQ(w.size, 4 * MiB);
	PSM_EQ(w.start, 0x5001800000ull);
	PSM_CHECK(w.start <= 0x5001904000ull && 0x5001904000ull < w.start + w.size);
	PSM_EQ(Heaps::FaultWindow(0x5001904000ull, 0, 16384).size, 0ull); // off
	PSM_EQ(Heaps::FaultWindow(0x5001904000ull, 5 * MiB, 16384).size, 4 * MiB); // a power of two
	PSM_EQ(Heaps::FaultWindow(0x5001904000ull, 8000, 16384).size, 16384ull);   // at least a page
	PSM_EQ(Heaps::FaultWindow(1ull << 40, 4 * MiB, 16384).size, 0ull); // past the guest
}

PSM_TEST(first_touches_count_frames) {
	Heaps::FirstTouches f;
	for (const uint64_t frame: {10ull, 10ull, 10ull, 11ull, 15ull, 15ull}) f.Note(frame);
	PSM_EQ(f.pages, 6ull);
	PSM_EQ(f.frames, 3ull);
}

PSM_TEST(the_words) {
	const auto none = Settings::Pointers(nullptr, nullptr, nullptr, nullptr, nullptr);
	PSM_CHECK(!none.Any() && none.heaps == 0 && none.window == 0);
	const auto w = Settings::Pointers(nullptr, nullptr, nullptr, "16384", "4096");
	PSM_EQ(w.heaps, 16 * MiB);
	PSM_EQ(w.window, 4 * MiB);
	PSM_CHECK(w.Any());
	PSM_CHECK(!Settings::Pointers(nullptr, nullptr, nullptr, nullptr, "4096").Any()); // a window alone is Memory's, not a stage's
}

PSM_TEST_MAIN()
