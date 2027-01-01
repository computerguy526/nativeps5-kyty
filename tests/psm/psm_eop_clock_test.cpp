// psm_eop_clock.h with EopTimestamps::CompletionGroup (the Vulkan path's cbtime arithmetic): the word, the host-time
// conversion, the tick table, and a synthetic frame where the command processor records in 1 ms and the GPU needs
// 25 ms: what a dynamic-resolution controller would measure with record-time clock values (negative control) and with
// psm's cbtime values. Synthetic data only.
#include "graphics/host_gpu/renderer/eopTimestampClock.h"
#include "graphics/psm/psm_eop_clock.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::EopClock;
using Libs::Graphics::EopTimestamps::CompletionGroup;

namespace {
constexpr uint64_t Ms = 100000; // reference-clock ticks (10 ns) in a millisecond
} // namespace

PSM_TEST(eop_word) {
	PSM_CHECK(Choose(nullptr, nullptr) == Choice::Record);
	PSM_CHECK(Choose("1", nullptr) == Choice::CbTime);
	PSM_CHECK(Choose("1", "record") == Choice::CbTime);
	PSM_CHECK(Choose("0", "cbtime") == Choice::CbTimeLeftOut); // the profiles' Vulkan word alone: left out
	PSM_CHECK(Choose(nullptr, "cbtime") == Choice::CbTimeLeftOut);
	PSM_CHECK(Choose(nullptr, "gpu") == Choice::QueriesRefused);
	PSM_CHECK(Choose(nullptr, "busy") == Choice::QueriesRefused);
	PSM_CHECK(Choose(nullptr, "gpu-verify") == Choice::QueriesRefused);
	PSM_CHECK(Choose("", "record") == Choice::Record);
	PSM_CHECK(Choose(nullptr, "nonsense") == Choice::Unknown);
}

PSM_TEST(eop_host_time_to_reference) {
	const uint64_t now_ref = 1000 * 1000 * Ms; // 1000 s
	const double   now_s   = 500.0;
	PSM_CHECK(ToReference(now_ref, now_s, now_s) == now_ref);
	PSM_CHECK(ToReference(now_ref, now_s, now_s - 0.025) == now_ref - 25 * Ms);
	PSM_CHECK(ToReference(now_ref, now_s, now_s - 1.0) == now_ref - 1000 * Ms);
	PSM_CHECK(ToReference(now_ref, now_s, 0.0) == now_ref);        // unknown
	PSM_CHECK(ToReference(now_ref, now_s, now_s + 1.0) == now_ref); // in the future: now
	PSM_CHECK(ToReference(10, now_s, now_s - 1.0) == 0);            // before the clock began
}

PSM_TEST(eop_tick_table) {
	TickTimes t;
	TickTimes::Entry e;
	PSM_CHECK(!t.Find(5, e));
	t.Note(5, 100, 200);
	PSM_CHECK(t.Find(5, e) && e.begin == 100 && e.end == 200);
	t.Note(5, 90, 150); // a second command buffer of the same tick widens it
	PSM_CHECK(t.Find(5, e) && e.begin == 90 && e.end == 200);
	t.Note(5 + TickTimes::Size, 1, 2); // a lap later the slot is the new tick's
	PSM_CHECK(!t.Find(5, e));
	PSM_CHECK(t.Find(5 + TickTimes::Size, e) && e.end == 2);
	PSM_CHECK(!t.Find(0, e));
}

PSM_TEST(eop_group_starts_no_sooner_than_the_gpu) {
	PSM_CHECK(GroupStart(100, 0) == 100);
	PSM_CHECK(GroupStart(100, 150) == 150);
	PSM_CHECK(GroupStart(200, 150) == 200);
	// Idle GPU between the previous buffer's end (10 ms) and this one's start (30 ms): not counted as work.
	const auto with    = CompletionGroup::Make(GroupStart(10 * Ms, 30 * Ms), 5 * Ms, 6 * Ms, 40 * Ms);
	const auto without = CompletionGroup::Make(10 * Ms, 5 * Ms, 6 * Ms, 40 * Ms); // the Vulkan path's view
	PSM_CHECK(with.gpu_end - with.gpu_begin == 10 * Ms);
	PSM_CHECK(without.gpu_end - without.gpu_begin == 30 * Ms);
}

// A frame: the CP records the begin stamp at 0 and the end stamp at +1 ms in one tick; the GPU runs the tick from
// +2 ms to +27 ms. A controller with a 16.67 ms budget compares end - begin.
PSM_TEST(eop_frame_measures_gpu_time_not_record_time) {
	const uint64_t frame0 = 1000 * Ms;
	uint64_t       previous_end = 0;
	for (int f = 0; f < 10; f++) {
		const uint64_t rec_begin = frame0 + static_cast<uint64_t>(f) * 30 * Ms;
		const uint64_t rec_end   = rec_begin + 1 * Ms;
		const uint64_t gpu_begin = rec_begin + 2 * Ms, gpu_end = gpu_begin + 25 * Ms;
		// Negative control (record mode, psm before): the controller sees 1 ms and stays under budget.
		PSM_CHECK(rec_end - rec_begin < 16 * Ms + 67000);
		const auto group = CompletionGroup::Make(GroupStart(previous_end, gpu_begin), rec_begin, rec_end, gpu_end);
		previous_end     = group.gpu_end;
		const auto b = group.Value(rec_begin), e = group.Value(rec_end);
		PSM_CHECK(e - b == 25 * Ms); // the GPU's time: over budget, the controller steps down
		PSM_CHECK(b >= rec_begin && e >= rec_end);
		PSM_CHECK(e > 16 * Ms + 67000 + b);
	}
}

// Values never decrease in recording order across groups, and never precede their record value, even when the
// GPU times are unknown (begin 0, end = observation time) or out of step.
PSM_TEST(eop_values_monotonic) {
	uint64_t previous_end = 0, last = 0;
	uint64_t rec          = 100 * Ms;
	for (int g = 0; g < 200; g++) {
		const uint64_t first = rec, lastr = rec + static_cast<uint64_t>(g % 7) * Ms;
		const uint64_t begin = (g % 5 == 0) ? 0 : rec + static_cast<uint64_t>(g % 3) * Ms;
		const uint64_t end   = (g % 11 == 0) ? rec : rec + static_cast<uint64_t>(g % 13) * Ms; // some end "early"
		const auto     group = CompletionGroup::Make(GroupStart(previous_end, begin), first, lastr, end);
		previous_end         = group.gpu_end;
		for (uint64_t r = first; r <= lastr; r += Ms / 2) {
			const auto v = group.Value(r);
			PSM_CHECK(v >= r);
			PSM_CHECK(v >= last);
			last = v;
		}
		rec = lastr + Ms / 3;
	}
}

PSM_TEST_MAIN()
