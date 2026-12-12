// psm_premap.h: the remembered window list and its queue.
#include "graphics/psm/psm_premap.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::Premap;

PSM_TEST(normalize_aligns_sorts_and_merges) {
	const auto v = Normalize({{0x9000, 0x9100}, {0x1000, 0x2001}, {0x2000, 0x3000}, {5, 5}, {9, 3}}, 0x1000);
	PSM_CHECK(v.size() == 2);
	PSM_CHECK((v[0] == Range {0x1000, 0x3000}));
	PSM_CHECK((v[1] == Range {0x9000, 0xa000}));
	PSM_CHECK(Bytes(v) == 0x2000 + 0x1000);
}

PSM_TEST(normalize_survives_the_end_of_the_address_space) {
	const auto v = Normalize({{UINT64_MAX - 10, UINT64_MAX}, {0x4000, 0x8000}}, 0x4000);
	PSM_CHECK(v.size() == 1);
	PSM_CHECK((v[0] == Range {0x4000, 0x8000}));
}

PSM_TEST(parse_and_format_round_trip) {
	const std::vector<Range> in {{0x100000000, 0x100400000}, {0x200000000, 0x200004000}};
	PSM_CHECK(Parse(Format(in)) == in);
}

PSM_TEST(parse_ignores_junk) {
	const auto v = Parse("# head\n0x10 0x20\nnonsense\n0x30\n0x40 0x50 trailing\n  0x60 0x70  # c\r\n\n100 200\n");
	PSM_CHECK(v.size() == 3);
	PSM_CHECK((v[0] == Range {0x10, 0x20}));
	PSM_CHECK((v[1] == Range {0x60, 0x70}));
	PSM_CHECK((v[2] == Range {100, 200}));
	PSM_CHECK(Parse("").empty());
}

PSM_TEST(queue_cuts_at_piece_borders_in_order) {
	Queue q;
	q.Load({{0x0f00, 0x2100}, {0x5000, 0x5100}}, 0x1000, 3);
	std::vector<Range> got;
	Range              r;
	while (q.Pop(r)) got.push_back(r);
	const std::vector<Range> want {{0x0f00, 0x1000}, {0x1000, 0x2000}, {0x2000, 0x2100}, {0x5000, 0x5100}};
	PSM_CHECK(got == want);
	PSM_CHECK(q.Pending() == 0);
}

PSM_TEST(queue_deferred_pieces_come_back_then_are_given_up) {
	Queue q;
	q.Load({{0, 0x1000}, {0x1000, 0x2000}}, 0x1000, 3);
	Range r;
	PSM_CHECK(q.Pop(r) && r.lo == 0);
	PSM_CHECK(q.Defer(r));
	PSM_CHECK(q.Pop(r) && r.lo == 0x1000); // the fresh one goes first
	PSM_CHECK(q.Pop(r) && r.lo == 0);
	PSM_CHECK(q.Defer(r)); // second time
	PSM_CHECK(q.Pop(r) && r.lo == 0);
	PSM_CHECK(!q.Defer(r)); // third: given up
	PSM_CHECK(q.Pending() == 0);
}

PSM_TEST(queue_defer_of_a_remainder_and_empty_piece) {
	Queue q;
	q.Load({{0, 0x1000}}, 0x1000, 5);
	Range r;
	PSM_CHECK(q.Pop(r));
	PSM_CHECK(!q.Defer({0x800, 0x800})); // nothing left
	PSM_CHECK(q.Defer({0x800, 0x1000}));
	PSM_CHECK(q.PendingBytes() == 0x800);
}

PSM_TEST(queue_load_replaces_and_zero_piece_is_empty) {
	Queue q;
	q.Load({{0, 0x3000}}, 0x1000, 2);
	PSM_CHECK(q.Pending() == 3);
	q.Load({{0, 0x1000}}, 0x1000, 2);
	PSM_CHECK(q.Pending() == 1);
	q.Load({{0, 0x1000}}, 0, 2);
	PSM_CHECK(q.Pending() == 0);
}

PSM_TEST(step_budget_stops_on_bytes_or_time_after_the_first_piece) {
	constexpr StepBudget b {48u << 20u, 1'500'000};
	PSM_CHECK(b.More(0, 0, 0));
	PSM_CHECK(b.More(0, 0, 9'000'000));         // the first piece of a flip, however late
	PSM_CHECK(b.More(3, 1u << 20u, 1'000'000)); // inside both
	PSM_CHECK(!b.More(3, 1u << 20u, 1'500'000)); // time is up
	PSM_CHECK(!b.More(1, 48u << 20u, 10));       // bytes are up
	PSM_CHECK(!b.More(0, 48u << 20u, 0));
	constexpr StepBudget unlimited {16u << 20u, 0}; // no time limit (psm-hitch4's way)
	PSM_CHECK(unlimited.More(60, 0, 90'000'000));
	PSM_CHECK(!(StepBudget {}).More(0, 0, 0)); // off
}

PSM_TEST_MAIN()
