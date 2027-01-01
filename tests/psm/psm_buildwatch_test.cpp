// NPS5_PSM_BUILD_WATCH (psm_buildwatch.h): the registry of Metal compiles in flight.
#include "graphics/psm/psm_buildwatch.h"
#include "psm_test.h"

namespace BW = Libs::Graphics::Psm::BuildWatch;

PSM_TEST(word_parses) {
	PSM_CHECK(BW::ParseOn("1"));
	PSM_CHECK(!BW::ParseOn("0"));
	PSM_CHECK(!BW::ParseOn("2"));
	PSM_CHECK(!BW::ParseOn(""));
	PSM_CHECK(!BW::ParseOn(nullptr));
	PSM_CHECK(BW::ParseMinNs(nullptr) == 5000ull * 1000000u);
	PSM_CHECK(BW::ParseMinNs("") == 5000ull * 1000000u);
	PSM_CHECK(BW::ParseMinNs("250") == 250ull * 1000000u);
	PSM_CHECK(BW::ParseMinNs("0") == 1000000u);
	PSM_CHECK(BW::ParseMinNs("-5") == 1000000u);
}

PSM_TEST(overdue_lists_only_old_open_entries_oldest_first) {
	BW::Registry r;
	const auto a = r.Begin(BW::Kind::Library, 1, 280000, 7, 100, "vs_a");
	const auto b = r.Begin(BW::Kind::RenderPipeline, 2, 0, 8, 50, "vs+ps");
	const auto c = r.Begin(BW::Kind::ComputePipeline, 3, 0, 9, 900, "cs");
	auto late = r.Overdue(1000, 500); // a (900 old) and b (950 old); c only 100
	PSM_CHECK(late.size() == 2);
	PSM_CHECK(late[0].id == b && late[1].id == a);
	PSM_CHECK(late[1].bytes == 280000 && late[1].what == "vs_a" && late[1].thread == 7);
	PSM_CHECK(r.Overdue(1000, 2000).empty());
	PSM_CHECK(r.Overdue(40, 0).empty()); // clock before every start: nothing (no wrap)
	uint64_t ns = 0;
	const auto e = r.End(a, 1600, &ns);
	PSM_CHECK(ns == 1500 && e.id == a && e.kind == BW::Kind::Library);
	PSM_CHECK(r.Open() == 2);
	late = r.Overdue(1000, 500);
	PSM_CHECK(late.size() == 1 && late[0].id == b);
	(void)c;
}

PSM_TEST(end_is_once) {
	BW::Registry r;
	const auto a = r.Begin(BW::Kind::Library, 1, 1, 1, 10);
	uint64_t   ns = 7;
	(void)r.End(a, 30, &ns);
	PSM_CHECK(ns == 20);
	const auto again = r.End(a, 40, &ns);
	PSM_CHECK(ns == 0 && again.id == 0);
	(void)r.End(0, 40, &ns);
	PSM_CHECK(ns == 0 && r.Open() == 0);
}

PSM_TEST(many_threads_balance) {
	BW::Registry r;
	std::vector<std::thread> ts;
	for (int t = 0; t < 8; t++) {
		ts.emplace_back([&r, t] {
			for (int i = 0; i < 2000; i++) {
				const auto id = r.Begin(BW::Kind::Library, i, i, t, i);
				uint64_t   ns = 0;
				(void)r.End(id, i + 5, &ns);
				if (ns != 5) std::abort();
			}
		});
	}
	for (auto& t: ts) t.join();
	PSM_CHECK(r.Open() == 0);
}

PSM_TEST(word_off_begin_is_zero) {
	// negative control: without NPS5_PSM_BUILD_WATCH nothing is registered (the test runs without the word)
	if (!BW::On()) {
		PSM_CHECK(BW::Begin(BW::Kind::Library, 1, 1) == 0);
		PSM_CHECK(BW::The().Open() == 0);
	}
}

PSM_TEST_MAIN()
