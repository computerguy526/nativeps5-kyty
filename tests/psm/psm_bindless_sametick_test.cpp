// psm_bindless_sametick: when a bindless heap's update may be left out in the same tick (NPS5_PSM_BINDLESS_SAME_TICK).
// Synthetic values.
#include "graphics/psm/psm_bindless_sametick.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::BindlessSameTick;

PSM_TEST(word) {
	PSM_CHECK(!Enabled(nullptr));
	PSM_CHECK(!Enabled("0"));
	PSM_CHECK(Enabled("1"));
	PSM_CHECK(Enabled("2"));
	PSM_CHECK(!Enabled("3"));
	PSM_CHECK(ParseMode("1") == 1 && ParseMode("2") == 2 && ParseMode("-1") == 0 && ParseMode(nullptr) == 0);
}

PSM_TEST(skip_only_when_everything_is_the_same) {
	const Seen seen {.tick = 7, .version = 40, .keys = 3, .all = true};
	PSM_CHECK(Skip(seen, 7, 40, 3));
	PSM_CHECK(!Skip(seen, 8, 40, 3));  // a new tick
	PSM_CHECK(!Skip(seen, 7, 41, 3));  // a store into the span
	PSM_CHECK(!Skip(seen, 7, 40, 4));  // a key added or forgotten
	PSM_CHECK(!Skip(seen, 7, 0, 3));   // the span not known
	Seen pending = seen;
	pending.all  = false;
	PSM_CHECK(!Skip(pending, 7, 40, 3)); // a key left pending (budget)
	PSM_CHECK(!Skip(Seen {}, 0, 0, 0)); // never checked
	Seen unknown = seen;
	unknown.version = 0;
	PSM_CHECK(!Skip(unknown, 7, 0, 3));
}

PSM_TEST(span) {
	PSM_CHECK(SpanBytes(0, 0, 32) == 32);
	PSM_CHECK(SpanBytes(10, 12, 64) == 2 * 64 + 32);
	PSM_CHECK(SpanBytes(1, 0, 32) == 0); // no keys
}

PSM_TEST_MAIN()
