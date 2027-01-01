// Window lifetime diagnostic (psm_memlog.h), CPU only: synthetic windows and ticks.

#include "graphics/psm/psm_memlog.h"
#include "psm_test.h"

#include <string>

using namespace Libs::Graphics::Psm::MemLog;

namespace {

WinInfo Window(uint64_t base, uint64_t end, uint64_t made) {
	WinInfo w;
	w.base       = base;
	w.end        = end;
	w.gpu        = 0x1000000;
	w.buffer_gpu = 0x1000000;
	w.buffer_len = end - base;
	w.made       = made;
	return w;
}

bool Has(const std::vector<std::string>& lines, const char* text) {
	for (const auto& l: lines) {
		if (l.find(text) != std::string::npos) return true;
	}
	return false;
}

} // namespace

PSM_TEST(held_done_stays_behind_the_gpu) {
	PSM_CHECK(HeldDone(100, 0) == 100);
	PSM_CHECK(HeldDone(100, 30) == 70);
	PSM_CHECK(HeldDone(10, 30) == 0); // never ahead of tick 0
}

PSM_TEST(free_after_the_last_use_completed_is_no_hole) {
	Log log;
	log.Made(1, Window(0x10000, 0x20000, 5));
	log.Used(1, 7);
	PSM_CHECK(!log.Freed(1, 9, 7, 0)); // tick 7 completed
	PSM_CHECK(log.Holes() == 0);
}

PSM_TEST(free_before_the_last_use_completed_is_a_hole) {
	Log log;
	log.Made(1, Window(0x10000, 0x20000, 5));
	log.Used(1, 7);
	log.SetState(1, State::Retired, 7);
	PSM_CHECK(log.Freed(1, 9, 6, 0)); // tick 7 still on the GPU
	PSM_CHECK(log.Holes() == 1);
	const auto events = log.Last(4);
	PSM_CHECK(!events.empty() && events.back().kind == Ev::Hole);
}

PSM_TEST(dump_lists_the_faulting_ticks_windows_and_their_state) {
	Log log;
	log.Made(1, Window(0x10000, 0x20000, 1));
	log.Made(2, Window(0x40000, 0x50000, 1));
	log.Used(1, 12);
	log.Used(2, 12);
	log.Used(2, 12); // once per tick
	(void)log.Freed(2, 12, 11, 0);
	const auto lines = log.Dump(12, 11, 13, 8);
	PSM_CHECK(Has(lines, "window #1 guest 0x10000-0x20000"));
	PSM_CHECK(Has(lines, "window #2 guest 0x40000-0x50000"));
	PSM_CHECK(Has(lines, "FREED"));
	PSM_CHECK(Has(lines, "holes so far 1"));
	PSM_CHECK(log.TickWindows(12).size() == 2);
	PSM_CHECK(log.TickWindows(12 + Log::TickSlots).empty()); // another tick in the same slot
}

PSM_TEST(a_cut_window_outside_its_buffer_is_flagged) {
	Log log;
	log.Made(1, Window(0x10000, 0x20000, 1));
	log.Moved(1, 0x18000, 0x30000, 0x1008000); // ends past the buffer
	log.Used(1, 3);
	PSM_CHECK(Has(log.Dump(3, 2, 4, 0), "OUTSIDE"));
	log.Moved(1, 0x18000, 0x20000, 0x1008000);
	PSM_CHECK(!Has(log.Dump(3, 2, 4, 0), "OUTSIDE"));
}

PSM_TEST(the_ring_keeps_the_newest_events_in_order) {
	Log log;
	for (uint64_t i = 0; i < Log::RingSize + 10; i++) log.Note(Ev::Make, i, 0, 0, i, 0, i);
	const auto last = log.Last(3);
	PSM_CHECK(last.size() == 3);
	PSM_CHECK(last[0].a == Log::RingSize + 7 && last[2].a == Log::RingSize + 9);
}

PSM_TEST_MAIN()
