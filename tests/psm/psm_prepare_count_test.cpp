// psm-src: src/graphics/psm/psm_cache.cpp
// psm-flags: -DXXH_INLINE_ALL
// psm_prepare_count.h: a prepare's count with each item once (a journal record without stored text that a list has too), why
// items were not built (one line, a count per reason), and NPS5_PSM_PREPARE_DEDUP's split of the journal. Synthetic records. No GPU.

#include "graphics/psm/psm_prepare_count.h"
#include "psm_test.h"

#include <thread>

using namespace Libs::Graphics::Psm::Cache;
using namespace Libs::Graphics::Psm::Cache::PrepareCount;

namespace {

ShaderRecord Sh(uint64_t n, uint32_t stage = 1) {
	return {n, n * 10, stage, 0, 0};
}
PipelineRecord Pi(uint64_t vs, uint64_t ps, uint32_t state) {
	return {Sh(vs).Key(), ps != 0 ? Sh(ps, 2).Key() : 0, {1, state, 3}};
}
Records::Item ItemOf(const Records& r, const ShaderRecord& s) {
	return {false, r.shader_index.at(s.Key())};
}
Records::Item ItemOf(const Records& r, const PipelineRecord& p) {
	return {true, r.pipeline_index.at(p.Key())};
}

} // namespace

// --- reasons ---

PSM_TEST(reason_drops_the_names_in_front) {
	PSM_CHECK(Reason("vs ba504222d840d3bd: no stored text") == std::string("no stored text"));
	PSM_CHECK(Reason("pipeline of ps 64089e2a44d13557: no stored text") == std::string("no stored text"));
	PSM_CHECK(Reason("pipeline vs 0a6340effde2858a ps c824a4804f6b2ab3: refused by Metal") == std::string("refused by Metal"));
	PSM_CHECK(Reason("pipeline: an unknown stage or state") == std::string("an unknown stage or state"));
	PSM_CHECK(Reason("cs 96f2a4f3a9584cd9: its code is not in the game's files") == std::string("its code is not in the game's files"));
	PSM_CHECK(Reason("stage 0000000000000001: x\nsecond line") == std::string("x"));
	PSM_CHECK(Reason("") == std::string("unknown"));
	PSM_EQ(Reason(std::string(200, 'a')).size(), size_t {96});
}

// --- counted once ---

PSM_TEST(journal_failure_then_list_twin_counts_once) {
	Tally t;
	t.Failed(false, Shader, 7, true, "vs 0000000000000007: no stored text");
	t.Failed(false, Pipeline, 8, true, "pipeline of vs 0000000000000007: no stored text");
	PSM_EQ(t.NotBuilt(), size_t {2});
	PSM_EQ(t.Twice(), size_t {0});
	t.Twin(Shader, 7, true);
	t.Twin(Pipeline, 8, false); // (the list's is not waited for: the first total keeps it)
	PSM_EQ(t.Twice(), size_t {2});
	PSM_EQ(t.Twice(Shader), size_t {1});
	PSM_EQ(t.Twice(Pipeline), size_t {1});
	PSM_EQ(t.TwiceFirst(), size_t {1});
	PSM_EQ(t.NotBuilt(), size_t {0}); // the list builds them: no reason left
}

PSM_TEST(list_twin_then_journal_failure_counts_once) {
	Tally t;
	t.Twin(Kernel, 5, true);
	t.Failed(false, Kernel, 5, true, "cs 0000000000000005: no stored text");
	PSM_EQ(t.Twice(Kernel), size_t {1});
	PSM_EQ(t.TwiceFirst(), size_t {1});
	PSM_EQ(t.NotBuilt(), size_t {0});
}

PSM_TEST(a_shader_and_a_pipeline_of_one_key_are_two) {
	Tally t;
	t.Failed(false, Shader, 9, false, "vs 0000000000000009: no stored text");
	t.Twin(Pipeline, 9, false); // another kind: no match
	PSM_EQ(t.Twice(), size_t {0});
	PSM_EQ(t.NotBuilt(), size_t {1});
}

PSM_TEST(unmatched_failures_stay_with_a_count_per_reason) {
	Tally t;
	for (uint64_t k = 1; k <= 3; k++) t.Failed(true, Pipeline, k, true, "pipeline vs 0000000000000001 ps 0000000000000002: refused by Metal");
	t.Failed(true, Shader, 10, true, "vs 000000000000000a: its code is not in the game's files");
	t.Failed(false, Shader, 11, false, "vs 000000000000000b: no stored text"); // no list has it: no title regresses
	t.Failed(true, Pipeline, 12, true, "pipeline of vs 000000000000000a: its code is not in the game's files");
	t.LeftOut();
	const auto r = t.Reasons();
	PSM_EQ(r.at("list pipeline 'refused by Metal'"), size_t {3});
	PSM_EQ(r.at("list shader 'its code is not in the game's files'"), size_t {1});
	PSM_EQ(r.at("list pipeline 'its code is not in the game's files'"), size_t {1});
	PSM_EQ(r.at("journal shader 'no stored text'"), size_t {1});
	PSM_EQ(t.NotBuilt(), size_t {6});
	const auto line = t.Summary();
	PSM_CHECK(line.rfind("not built: 6 (list pipeline 'refused by Metal' 3, ", 0) == 0); // the most first
	PSM_CHECK(line.find("counted once: 0") != std::string::npos);
	PSM_CHECK(line.find("1 of the list's left out") != std::string::npos);
	t.Clear();
	PSM_CHECK(t.Summary().empty());
}

PSM_TEST(a_list_failure_of_a_twin_is_counted_once_as_the_lists) {
	Tally t;
	t.Failed(false, Shader, 4, true, "vs 0000000000000004: no stored text");
	t.Twin(Shader, 4, true);
	t.Failed(true, Shader, 4, true, "vs 0000000000000004: its code is not in the game's files");
	PSM_EQ(t.Twice(), size_t {1});
	PSM_EQ(t.NotBuilt(), size_t {1});
	PSM_EQ(t.Reasons().count("journal shader 'no stored text'"), size_t {0});
	PSM_EQ(t.Reasons().at("list shader 'its code is not in the game's files'"), size_t {1});
}

PSM_TEST(the_run_of_the_log_counts_honestly) {
	// The shape of the logged run: journal 2547 (of them N without stored text, all the list's too), list adds the rest; 30 refused,
	// 2 unresolved list shaders. 8812 queued, 8494 built -> 8494 of 8812 - N.
	Tally        t;
	const size_t queued = 8812, built = 8494, n = 286;
	for (uint64_t k = 0; k < n; k++) t.Failed(false, k % 2 ? Pipeline : Shader, k, true, "vs 0000000000000001: no stored text");
	for (uint64_t k = 0; k < n; k++) t.Twin(k % 2 ? Pipeline : Shader, k, true);
	for (uint64_t k = 0; k < 30; k++) t.Failed(true, Pipeline, 1000 + k, true, "pipeline vs 0000000000000001 ps 0000000000000002: refused by Metal");
	for (uint64_t k = 0; k < 2; k++) t.Failed(true, Shader, 2000 + k, true, "vs 0000000000000001: its code is not in the game's files");
	PSM_EQ(queued - t.Twice(), size_t {8526});
	PSM_EQ(queued - t.Twice() - built, t.NotBuilt()); // what is not built is all said
}

PSM_TEST(tally_from_many_threads) {
	Tally                    t;
	std::vector<std::thread> threads;
	for (int w = 0; w < 4; w++) {
		threads.emplace_back([&t, w] {
			for (uint64_t k = 0; k < 500; k++) {
				const uint64_t key = w * 1000 + k;
				if (w % 2 == 0) t.Failed(false, Shader, key, true, "vs 0000000000000001: no stored text");
				else t.Twin(Shader, key - 1000, true);
			}
		});
	}
	for (auto& th: threads) th.join();
	PSM_EQ(t.Twice(), size_t {1000}); // keys 0..499 and 2000..2499, each matched once whatever the order
	PSM_EQ(t.NotBuilt(), size_t {0});
}

// --- NPS5_PSM_PREPARE_DEDUP: the journal's split ---

PSM_TEST(unstored_journal_items_are_held_and_covered_ones_left_to_the_list) {
	Records journal;
	for (uint64_t n = 1; n <= 4; n++) journal.Add(Sh(n));
	journal.Add(Sh(5, 2));
	journal.Add(Pi(1, 5, 1)); // stored shaders
	journal.Add(Pi(3, 5, 1)); // vertex 3 has no text
	journal.Add(Pi(4, 0, 1)); // vertex 4 has no text, no pixel stage
	const auto stored = [](const ShaderRecord& s) { return s.guest != 3 && s.guest != 4; };
	const auto items  = PrepareOrder(journal, {});
	const auto split  = HoldUnstored(journal, items, stored);
	PSM_EQ(split.now.size() + split.held.size(), items.size());
	PSM_EQ(split.held.size(), size_t {4}); // shaders 3, 4 and their pipelines
	for (const auto& item: split.held) PSM_CHECK(!Stored(journal, item, stored));
	for (const auto& item: split.now) PSM_CHECK(Stored(journal, item, stored));

	Records list; // has shader 3 and pipeline (3,5) of them, not shader 4 nor pipeline (4,-)
	list.Add(Sh(3));
	list.Add(Sh(5, 2));
	list.Add(Pi(3, 5, 1));
	list.Add(Sh(9));
	const std::vector<Records::Item> listed {ItemOf(list, Sh(3)), ItemOf(list, Pi(3, 5, 1)), ItemOf(list, Sh(9))};
	const auto left = NotCovered(journal, split.held, list, listed);
	PSM_EQ(left.size(), size_t {2});
	PSM_CHECK(!left[0].pipeline && journal.shaders[left[0].index].guest == 4);
	PSM_CHECK(left[1].pipeline && journal.pipelines[left[1].index].Key() == Pi(4, 0, 1).Key());
	PSM_CHECK(InJournal(journal, list, ItemOf(list, Sh(3))));
	PSM_CHECK(InJournal(journal, list, ItemOf(list, Pi(3, 5, 1))));
	PSM_CHECK(!InJournal(journal, list, ItemOf(list, Sh(9))));
}

PSM_TEST(no_list_covers_nothing_and_all_stored_holds_nothing) {
	Records journal;
	journal.Add(Sh(1));
	journal.Add(Pi(1, 0, 1));
	const auto items = PrepareOrder(journal, {});
	PSM_EQ(HoldUnstored(journal, items, [](const ShaderRecord&) { return true; }).held.size(), size_t {0});
	const auto split = HoldUnstored(journal, items, [](const ShaderRecord&) { return false; });
	PSM_EQ(split.held.size(), size_t {2});
	PSM_EQ(NotCovered(journal, split.held, Records {}, {}).size(), size_t {2}); // an empty list: all queued as before
}

PSM_TEST(pipeline_with_missing_shader_in_journal_is_held) {
	Records journal;
	journal.Add(Sh(1));
	journal.Add(Pi(1, 99, 1)); // fragment 99 is not in journal.shader_index (PrepareOrder never queues it; Stored still says no)
	const auto items = PrepareOrder(journal, {});
	PSM_EQ(items.size(), size_t {1});
	const auto always = [](const ShaderRecord&) { return true; };
	PSM_CHECK(Stored(journal, items[0], always));
	PSM_CHECK(!Stored(journal, Records::Item {true, 0}, always));
	const auto split = HoldUnstored(journal, std::vector<Records::Item> {items[0], {true, 0}}, always);
	PSM_EQ(split.now.size(), size_t {1});
	PSM_EQ(split.held.size(), size_t {1});
	PSM_CHECK(split.held[0].pipeline);
}

PSM_TEST(all_twins_resolved_has_zero_not_built_summary) {
	Tally t;
	PSM_CHECK(t.Summary().empty());
	t.Failed(false, Shader, 42, true, "vs 000000000000002a: no stored text");
	t.Twin(Shader, 42, true);
	PSM_EQ(t.NotBuilt(), size_t {0});
	PSM_EQ(t.Twice(), size_t {1});
	const auto line = t.Summary();
	PSM_CHECK(line.rfind("not built: 0; counted once: 1 ", 0) == 0);
}

PSM_TEST_MAIN()
