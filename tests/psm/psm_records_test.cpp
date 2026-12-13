// Indirect draws' records (psm_records.h), CPU only: which are known, what they may ask for, what a write does to them.

#include "graphics/psm/psm_records.h"
#include "psm_test.h"

#include <vector>

using namespace Libs::Graphics::Psm::Records;

PSM_TEST(a_record_fits_or_not) {
	Sites::Site site;
	site.indexed  = true;
	site.elements = 600;
	auto       e    = Sites::EntryOf(site);
	const auto fits = [&e](uint32_t count, uint32_t instances, uint32_t first = 0) {
		const uint32_t record[5] {count, instances, first, 0, 0};
		return Fits(e, record);
	};
	PSM_EQ(e.indexed, 1u);
	PSM_CHECK(fits(600, 1) && fits(0, 0) && fits(300, 1, 300) && fits(3, 65536));
	PSM_CHECK(!fits(601, 1) && !fits(600, 1, 1) && !fits(3, 1, 0xffffffffu) && !fits(3, 65537));
	PSM_CHECK(!fits(0xffffffffu, 0xffffffffu) && !fits(0x7fc00000u, 0x7fc00000u) && !fits(0x80000000u, 2));
	PSM_CHECK(!fits(600, 60000)); // 36 M
	// Not indexed: no index buffer bounds it.
	site.indexed = false;
	e            = Sites::EntryOf(site);
	PSM_CHECK(fits(1u << 20u, 1) && !fits((1u << 20u) + 1u, 1) && fits(3, 1, 0xffffffffu));
	// An index buffer of unknown size.
	site = {};
	site.indexed = true;
	e            = Sites::EntryOf(site);
	PSM_CHECK(fits(1u << 20u, 1, 1000) && !fits((1u << 20u) + 1u, 1));
}

PSM_TEST(a_level_starts_behind_a_pause) {
	Start          start;
	constexpr auto Ms = uint64_t {1'000'000};
	uint64_t       now = 5000 * Ms, frame = 100;
	PSM_EQ(start.Draw(frame, now), 101u); // the first one
	PSM_EQ(start.Gap(), 0u);
	for (int i = 0; i < 400; i++) PSM_EQ(start.Draw(++frame, now += 33 * Ms), 101u);
	PSM_EQ(start.Gap(), 33 * Ms);
	// A level's particles are away for a moment, or a frame takes long: no start (what a quarter of a second was taken for).
	for (const uint64_t away: {250u, 700u, 1999u}) PSM_EQ(start.Draw(++frame, now += away * Ms), 101u);
	PSM_EQ(start.Draw(++frame, now += 2000 * Ms), frame + 1u); // a load
	PSM_EQ(start.Gap(), 2000 * Ms);
	const auto started = frame + 1u;
	PSM_EQ(start.Draw(++frame, now += 16 * Ms), started);
	PSM_EQ(start.Draw(frame += 200, now += 5000 * Ms), frame + 1u); // none for long
	// The pause is the caller's to say.
	Start quick(250 * Ms);
	PSM_EQ(quick.Draw(10, now), 11u);
	PSM_EQ(quick.Draw(11, now += 249 * Ms), 11u);
	PSM_EQ(quick.Draw(12, now += 250 * Ms), 13u);
}

PSM_TEST(a_record_is_known_after_eight_right_ones) {
	Sites    sites;
	uint64_t frame = 1000;
	PSM_CHECK(!sites.Known(0x1000, frame));
	PSM_CHECK(sites.Use(0x1000, true, 600, frame) != nullptr);
	for (uint32_t i = 0; i < Sites::Enough; i++) {
		PSM_CHECK(!sites.Known(0x1000, frame));
		sites.Result(0x1000, 300u * (i + 1u), true, ++frame);
	}
	PSM_CHECK(sites.Known(0x1000, frame) && !sites.Known(0x1014, frame));
	// Four times what it had, but not less than a few hundred thousand.
	PSM_EQ(Sites::EntryOf(*sites.Find(0x1000)).total, Sites::LeastTotal);
	sites.Result(0x1000, 1u << 20u, true, ++frame);
	PSM_EQ(Sites::EntryOf(*sites.Find(0x1000)).total, uint64_t {1} << 22u);
	// One over the bounds: not for a while, and not before eight more.
	sites.Result(0x1000, 0xffffffffu, false, ++frame);
	PSM_CHECK(!sites.Known(0x1000, frame));
	PSM_EQ(Sites::EntryOf(*sites.Find(0x1000)).total, Sites::MostTotal);
	const auto wrong = frame;
	for (uint32_t i = 0; i < Sites::Enough; i++) sites.Result(0x1000, 300, true, ++frame);
	PSM_CHECK(!sites.Known(0x1000, frame));
	PSM_CHECK(!sites.Known(0x1000, wrong + Sites::Remembered - 1) && sites.Known(0x1000, wrong + Sites::Remembered));
	// Another kind of draw: from the start.
	PSM_CHECK(sites.Use(0x1000, false, 0, frame) != nullptr && !sites.Known(0x1000, wrong + Sites::Remembered));
}

PSM_TEST(a_write_makes_a_taken_record_old) {
	Sites sites;
	for (const uint64_t at: {0x1000, 0x1020, 0x1040}) sites.Use(at, true, 6, 50)->taken = 51;
	sites.Use(0x1060, false, 0, 10)->taken = 51;
	const auto wrote = [&](uint64_t address, uint64_t size) {
		for (const uint64_t at: {0x1000, 0x1020, 0x1040, 0x1060}) sites.Find(at)->taken = 51;
		std::vector<uint64_t> out;
		sites.Wrote(address, size, 50, [&](uint64_t at) { out.push_back(at); });
		return out;
	};
	using List = std::vector<uint64_t>;
	PSM_CHECK(wrote(0x1000, 0x80) == (List {0x1000, 0x1020, 0x1040})); // the last one is no draw's any more ...
	PSM_EQ(sites.Find(0x1060)->taken, uint64_t {0});                   // ... but is old, too
	PSM_CHECK(wrote(0x1020, 4) == List {0x1020} && sites.Find(0x1000)->taken == 51 && sites.Find(0x1020)->taken == 0);
	PSM_CHECK(wrote(0x1013, 1) == List {0x1000} && wrote(0x1014, 12).empty() && wrote(0x0ff0, 16).empty() && wrote(0x0ff0, 17) == List {0x1000});
	PSM_CHECK(wrote(0x1030, 8) == List {0x1020} && wrote(0x1034, 12).empty());
	PSM_CHECK(wrote(0, 0x1000).empty() && wrote(0x1070, 0x1000).empty() && wrote(0x2000, 16).empty() && wrote(4, 4).empty());
	sites.WroteAnywhere();
	for (const uint64_t at: {0x1000, 0x1020, 0x1040, 0x1060}) PSM_EQ(sites.Find(at)->taken, uint64_t {0});
}

PSM_TEST(a_kernel_is_known_by_its_records) {
	Writers            writers;
	constexpr uint64_t K = 0xcc07, Other = 0xcc08;
	uint64_t           frame = 100;
	PSM_CHECK(!writers.Known(K, frame) && writers.Find(K) == nullptr);
	// Where they are: the draws tell.
	PSM_CHECK(writers.Use(K, 64, true, 600, frame) != nullptr);
	PSM_CHECK(writers.Find(K)->Count(0x220) == 1 && writers.Find(K)->Count(83) == 0 && writers.Find(K)->Count(84) == 1);
	PSM_CHECK(writers.Use(K, 0, true, 900, frame) != nullptr);
	PSM_CHECK(writers.Find(K)->stride == 64 && writers.Find(K)->Count(0x220) == 9);
	(void)writers.Use(K, 32, true, 30, frame);
	PSM_CHECK(writers.Find(K)->stride == 32 && writers.Find(K)->first == 0 && writers.Find(K)->Count(0x220) == 17);
	PSM_CHECK(writers.Find(K)->Count(uint64_t {1} << 16u) == Writers::MostRecords && writers.Find(K)->Count(19) == 0);
	PSM_EQ(writers.Find(K)->Count(0x2680), 308u);
	PSM_EQ(Writers::EntryOf(*writers.Find(K)).elements, 900u);
	// Eight frames, however many records each has.
	for (uint32_t i = 0; i < Enough; i++) {
		PSM_CHECK(!writers.Known(K, frame));
		frame++;
		for (int k = 0; k < 20; k++) writers.Result(K, 300u * (i + 1u), true, frame);
	}
	PSM_CHECK(writers.Known(K, frame) && !writers.Known(Other, frame));
	PSM_EQ(Writers::EntryOf(*writers.Find(K)).total, LeastTotal);
	// One over its bounds.
	writers.Result(K, 0xffffffffu, false, ++frame);
	const auto wrong = frame;
	for (uint32_t i = 0; i < Enough; i++) writers.Result(K, 300, true, ++frame);
	PSM_CHECK(!writers.Known(K, wrong + Remembered - 1) && writers.Known(K, wrong + Remembered));
	// Records of another layout, or of another kind of draw: from the start.
	frame = wrong + Remembered;
	(void)writers.Use(K, 36, true, 600, frame);
	PSM_CHECK(!writers.Known(K, frame) && writers.Find(K)->first == 36 && writers.Find(K)->stride == 0);
	for (uint32_t i = 0; i < Enough; i++) writers.Result(K, 300, true, ++frame);
	PSM_CHECK(writers.Known(K, frame));
	(void)writers.Use(K, 36, false, 0, frame);
	PSM_CHECK(!writers.Known(K, frame) && !writers.Find(K)->indexed && writers.Find(K)->Bytes() == 16);
	// Not too many, and not for ever.
	for (uint64_t i = 1; i < Writers::Most; i++) PSM_CHECK(writers.Use(0x10000 + i, 0, true, 6, frame) != nullptr);
	PSM_CHECK(writers.Use(0x20000, 0, true, 6, frame) == nullptr && writers.Use(K, 36, false, 0, frame) != nullptr);
	writers.Forget(frame + Remembered + 1);
	PSM_EQ(writers.Size(), size_t {0});
}

PSM_TEST(a_record_is_found_in_its_buffer) {
	Buffers                buffers;
	const Buffers::Buffer* b = nullptr;
	PSM_EQ(buffers.Find(0x1000, 16, b), uint64_t {0});
	buffers.Add(0x1000, {.size = 0x220, .key = 1, .frame = 7, .taken = true, .place = 40, .count = 17, .first = 0, .stride = 32});
	PSM_CHECK(buffers.Find(0x1000, 20, b) == 0x1000 && b->key == 1 && b->Index(0) == 0 && b->Index(32) == 1 && b->Index(16 * 32) == 16);
	PSM_CHECK(b->Index(17 * 32) == -1 && b->Index(4) == -1);
	PSM_CHECK(buffers.Find(0x1200, 20, b) == 0x1000 && buffers.Find(0x1210, 20, b) == 0 && buffers.Find(0x0ff0, 16, b) == 0 && buffers.Find(0x1220, 4, b) == 0);
	// Bounded by the largest index buffer known then: a draw with a larger one has no use for it.
	PSM_CHECK(b->Bounds(true, 5000000) && b->Bounds(false, 0));
	Buffers::Buffer bounded = *b;
	bounded.elements        = 600;
	PSM_CHECK(bounded.Bounds(true, 600) && !bounded.Bounds(true, 601) && bounded.Bounds(true, 0) && bounded.Bounds(false, 5000));
	// Somebody else writes there: it is not what was taken.
	buffers.Add(0x2000, {.size = 64, .key = 2, .frame = 7, .taken = true, .place = 60, .count = 1, .first = 8, .stride = 0});
	std::vector<uint64_t> old;
	const auto            note = [&old](uint64_t at) { old.push_back(at); };
	buffers.Wrote(0x121f, 0x100, note);
	PSM_CHECK(old == std::vector<uint64_t> {0x1000});
	buffers.Wrote(0x1000, 4, note); // (it is old already)
	PSM_EQ(old.size(), size_t {1});
	PSM_CHECK(buffers.Find(0x1000, 16, b) == 0x1000 && b->Index(0) == -1);
	PSM_CHECK(buffers.Find(0x2008, 16, b) == 0x2000 && b->Index(8) == 0 && b->Index(0) == -1 && b->Index(28) == -1);
	buffers.Wrote(0x1ff0, 16, note), buffers.Wrote(0x2040, 16, note);
	PSM_EQ(old.size(), size_t {1});
	PSM_CHECK(buffers.Find(0x2008, 16, b) == 0x2000 && b->Index(8) == 0);
	// A dispatch that writes some of it makes a buffer of its own.
	buffers.Add(0x2020, {.size = 64, .key = 3, .frame = 8});
	PSM_CHECK(buffers.Find(0x2008, 16, b) == 0 && buffers.Find(0x2020, 16, b) == 0x2020 && b->key == 3);
	buffers.Add(0x2020, {.size = 32, .key = 4, .frame = 8, .taken = true});
	PSM_CHECK(buffers.Find(0x2020, 16, b) == 0x2020 && b->key == 4 && buffers.Find(0x2040, 16, b) == 0);
	buffers.WroteAnywhere();
	PSM_CHECK(buffers.Find(0x2020, 16, b) == 0x2020 && !b->taken);
	buffers.Forget(8);
	PSM_EQ(buffers.Size(), size_t {2});
	buffers.Forget(9);
	PSM_EQ(buffers.Size(), size_t {1});
}

PSM_TEST(records_are_forgotten_and_bounded_in_number) {
	Sites sites;
	for (uint64_t i = 0; i < Sites::Most; i++) PSM_CHECK(sites.Use(0x1000 + i * 32, true, 6, 100) != nullptr);
	PSM_CHECK(sites.Use(0x900000, true, 6, 100) == nullptr && sites.Use(0x1000, true, 6, 200) != nullptr);
	sites.Forget(100 + Sites::Remembered);
	PSM_EQ(sites.Size(), Sites::Most);
	sites.Forget(101 + Sites::Remembered);
	PSM_EQ(sites.Size(), size_t {1});
	PSM_CHECK(sites.Find(0x1000) != nullptr && sites.Use(0x900000, true, 6, 400) != nullptr);
}

PSM_TEST(the_hold_word_is_bounded) {
	PSM_CHECK(HoldFrames(nullptr) == HoldDefault);
	PSM_CHECK(HoldFrames("") == HoldDefault);
	PSM_CHECK(HoldFrames("abc") == HoldDefault);
	PSM_CHECK(HoldFrames("60x") == HoldDefault);
	PSM_CHECK(HoldFrames("0") == HoldDefault);
	PSM_CHECK(HoldFrames("-5") == HoldDefault);
	PSM_CHECK(HoldFrames("60") == 60);
	PSM_CHECK(HoldFrames("1") == HoldLeast);   // never inside the window where every stall came (3-16 frames)
	PSM_CHECK(HoldFrames("16") == HoldLeast);
	PSM_CHECK(HoldFrames("5000") == HoldDefault); // never longer than before
	PSM_CHECK(HoldFrames("300") == HoldDefault);
}

PSM_TEST(the_hold_reads_on_the_cpu_then_converts_then_lets_go) {
	// Nothing started, no unknown counts: never held.
	PSM_CHECK(!HoldAt(0, 0, 0, 300).waits);
	PSM_CHECK(HoldAt(0, 0, 0, 300).converts);
	PSM_CHECK(!HoldAt(5000, 0, 0, 60).waits);
	// The default is what it was: held 300 frames, converting from the 290th.
	const uint64_t start = 100; // frame 99 started (frame + 1)
	for (uint64_t f = 99; f < 99 + 400; f++) {
		const auto h     = HoldAt(f, 0, start, HoldDefault);
		const auto since = f + 1u - start;
		PSM_CHECK(h.waits == (since < 300));
		PSM_CHECK(h.converts == (since >= 290));
	}
	// A shorter hold: the same shape, from its own end.
	int waited = 0, converted_while_waiting = 0;
	for (uint64_t f = 99; f < 99 + 400; f++) {
		const auto h = HoldAt(f, 0, start, 60);
		waited += h.waits ? 1 : 0;
		converted_while_waiting += h.waits && h.converts ? 1 : 0;
		PSM_CHECK(h.waits || h.converts); // a frame that does not wait always converts
	}
	PSM_CHECK(waited == 60);
	PSM_CHECK(converted_while_waiting == static_cast<int>(HoldLead));
	// The later of the two starts counts; unknown counts restart the hold.
	PSM_CHECK(HoldAt(200, 150, 100, 60).waits);   // 51 frames since the counts
	PSM_CHECK(!HoldAt(220, 150, 100, 60).waits);  // 71
	PSM_CHECK(HoldAt(220, 200, 100, 60).waits);
	// A start that is not yet (a later frame's): no hold, no wrap-around.
	PSM_CHECK(!HoldAt(10, 0, 50, 60).waits);
}

PSM_TEST_MAIN()
