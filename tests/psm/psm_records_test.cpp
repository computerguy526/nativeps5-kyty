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
	for (int i = 0; i < 400; i++) PSM_EQ(start.Draw(++frame, now += 33 * Ms), 101u);
	PSM_EQ(start.Draw(frame, now += 249 * Ms), 101u);
	PSM_EQ(start.Draw(++frame, now += 250 * Ms), frame + 1u); // a load
	const auto started = frame + 1u;
	PSM_EQ(start.Draw(++frame, now += 16 * Ms), started);
	PSM_EQ(start.Draw(frame += 200, now += 5000 * Ms), frame + 1u); // none for long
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

PSM_TEST_MAIN()
