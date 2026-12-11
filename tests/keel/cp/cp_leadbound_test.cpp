// SPDX-License-Identifier: GPL-2.0-only
// e098f4cf9 "KYTY_CP_LEAD_MAX_MS wait is bounded and never fatal" + 8d3a473af (the bound).
#include "../check.h"
#include "keel/cp/leadbound.h"

using namespace Keel::Cp::leadbound;
static const uint64_t MS = 1'000'000;

static void Parse() {
	CHECK_EQ(ParseMs(nullptr), 0); CHECK_EQ(ParseMs("0"), 0); CHECK_EQ(ParseMs("16"), 16); CHECK_EQ(ParseMs("500"), 200);
	CHECK_EQ(ParseMs("-3"), 0); CHECK_EQ(ParseMs("x"), 0); CHECK_EQ(ParseMs("16 "), 16); CHECK_EQ(ParseMs("16\r"), 16);
	CHECK_EQ(ParseMs("99999999999999999999999"), 200); CHECK_EQ(ParseMs("1x"), 0);
	CHECK_EQ(WaitTimeoutNs(16), 66 * MS); CHECK_EQ(WaitTimeoutNs(500), 250 * MS); CHECK_EQ(WaitTimeoutNs(-1), 50 * MS);
}
static void BoundSelectsNewestOldEnough() {
	Tracker t;
	t.Submitted(1, 0); t.Submitted(2, 10 * MS); t.Submitted(3, 30 * MS);
	CHECK_EQ(t.WaitTick(40 * MS, 16 * MS), 2u);   // 1 and 2 older than 16 ms; 3 is 10 ms old
	CHECK_EQ(t.WaitTick(12 * MS, 16 * MS), 0u);   // nothing old enough
	t.Completed(1);
	CHECK_EQ(t.Size(), 2u);
}
static void LastRecordingNeverWaited() {
	Tracker t;
	t.Submitted(1, 0);
	CHECK_EQ(t.WaitTick(1000 * MS, 16 * MS), 0u); // with one in flight the GPU would run dry
	t.Submitted(2, 1 * MS);
	CHECK_EQ(t.WaitTick(1000 * MS, 16 * MS), 1u);
}
static void AbandonIsBoundedAndNeverFatal() {
	Tracker t;
	t.Submitted(1, 0); t.Submitted(2, 1 * MS); t.Submitted(3, 2 * MS);
	t.Abandon(2);                                   // wait timed out
	CHECK(t.Held());
	CHECK_EQ(t.WaitTick(1000 * MS, 16 * MS), 0u);   // no more waits until it completes: one timeout, not one per submit
	CHECK_EQ(t.Size(), 1u);
	t.Completed(1);
	CHECK(t.Held());
	t.Completed(2);
	CHECK(!t.Held());
	t.Submitted(4, 3 * MS);
	CHECK_EQ(t.WaitTick(1000 * MS, 16 * MS), 3u);
	t.Abandon(0);                                   // tick 0 still holds (clamped to 1)
	CHECK(t.Held());
}
static void RingOverflowAndClockSkew() {
	Tracker t;
	for (uint64_t i = 1; i <= Tracker::kCapacity + 10; i++) t.Submitted(i, i);
	CHECK_EQ(t.Size(), Tracker::kCapacity);
	Tracker u;
	u.Submitted(1, 100 * MS); u.Submitted(2, 101 * MS);
	CHECK_EQ(u.WaitTick(50 * MS, 16 * MS), 0u);     // submit time later than now: age 0
	u.Clear();
	CHECK_EQ(u.Size(), 0u);
}

int main() {
	Parse(); BoundSelectsNewestOldEnough(); LastRecordingNeverWaited(); AbandonIsBoundedAndNeverFatal(); RingOverflowAndClockSkew();
	return Finish("cp_leadbound_test");
}
