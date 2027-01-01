// psm_lead: NPS5_PSM_LEAD_MAX, the bound on how far the open tick runs ahead of the completed one. Synthetic ticks.
#include "graphics/psm/psm_lead.h"
#include "psm_test.h"

#include <deque>

using namespace Libs::Graphics::Psm;

PSM_TEST(parse) {
	PSM_CHECK(ParseLeadMax(nullptr) == 0);
	PSM_CHECK(ParseLeadMax("") == 0);
	PSM_CHECK(ParseLeadMax("x") == 0);
	PSM_CHECK(ParseLeadMax("0") == 0);
	PSM_CHECK(ParseLeadMax("-3") == 0);
	PSM_CHECK(ParseLeadMax("1") == 1);
	PSM_CHECK(ParseLeadMax("4") == 4);
	PSM_CHECK(ParseLeadMax("1000") == LeadMaxLimit);
}

PSM_TEST(off_never_waits) {
	for (uint64_t open = 1; open < 300; open++) {
		PSM_CHECK(LeadWaitTick(open, 0, 0) == 0);
	}
}

PSM_TEST(one_is_serial) {
	// n = 1: every committed tick (open - 1 and older) must complete.
	PSM_CHECK(LeadWaitTick(10, 9, 1) == 0);
	PSM_CHECK(LeadWaitTick(10, 8, 1) == 9);
	PSM_CHECK(LeadWaitTick(10, 0, 1) == 9);
	PSM_CHECK(LeadWaitTick(2, 0, 1) == 1);
	PSM_CHECK(LeadWaitTick(1, 0, 1) == 0); // nothing committed yet
}

PSM_TEST(wait_only_past_bound) {
	PSM_CHECK(LeadWaitTick(10, 6, 4) == 0); // lead 4: within
	PSM_CHECK(LeadWaitTick(10, 5, 4) == 6); // lead 5: wait until lead 4
	PSM_CHECK(LeadWaitTick(10, 9, 2) == 0);
	PSM_CHECK(LeadWaitTick(10, 7, 2) == 8);
	PSM_CHECK(LeadWaitTick(3, 0, 4) == 0); // start: fewer ticks than the bound
	PSM_CHECK(LeadWaitTick(5, 0, 4) == 1);
}

// A CPU that commits a tick per flush and a GPU that completes one tick every `gpu_every` flushes: with the bound
// applied after every flush the lead never exceeds n, and the CPU waits only when it would.
PSM_TEST(simulated_lead_stays_bounded) {
	for (uint64_t n = 1; n <= 8; n++) {
		for (uint64_t gpu_every = 1; gpu_every <= 5; gpu_every++) {
			uint64_t open = 1, completed = 0, waits = 0, max_lead = 0;
			for (uint64_t step = 1; step <= 500; step++) {
				open++; // Flush commits the open tick
				if (step % gpu_every == 0 && completed + 1 < open) {
					completed++;
				}
				if (const auto w = LeadWaitTick(open, completed, n); w != 0) {
					PSM_CHECK(w < open);       // never the open tick: it is not committed
					PSM_CHECK(w > completed);  // only when there is something to wait for
					completed = w;             // Wait(w) returns once it completed
					waits++;
				}
				max_lead = std::max(max_lead, open - completed);
			}
			PSM_CHECK(max_lead <= n);
			if (gpu_every == 1 && n >= 2) {
				PSM_CHECK(waits == 0); // a GPU that keeps up is never waited for (n = 1 is serial: always waits)
			}
		}
	}
}

PSM_TEST_MAIN()
