// psm_scaler_memo.h: the memo's text and the prewarm pool (NPS5_PSM_SCALER_PREWARM).
#include "graphics/psm/psm_scaler_memo.h"
#include "psm_test.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <thread>

using namespace Libs::Graphics::Psm::ScalerMemo;

namespace {
const Key Astro {1, 115, 252, 115, 115, 1280, 720, 2432, 1368, 0, 0};
Key       Other() {
	Key k = Astro;
	k[7]  = 3840;
	k[8]  = 2160;
	return k;
}
} // namespace

PSM_TEST(text_round_trips) {
	Key k {};
	PSM_CHECK(Parse(Format(Astro), k) && k == Astro);
	PSM_CHECK(Format(Astro) == "psm-scaler-memo 1\n1 115 252 115 115 1280 720 2432 1368 0 0\n");
}

PSM_TEST(bad_text_is_no_key) {
	Key k = Other();
	PSM_CHECK(!Parse("", k));
	PSM_CHECK(!Parse("psm-scaler-memo 2\n1 115 252 115 115 1280 720 2432 1368 0 0\n", k));  // another version
	PSM_CHECK(!Parse("psm-scaler-memo 1\n1 115 252 115 115 1280 720 2432 1368 0\n", k));    // cut
	PSM_CHECK(!Parse("psm-scaler-memo 1\n1 115 252 115 115 1280 720 2432 1368 0 0 7\n", k)); // too long
	PSM_CHECK(!Parse("psm-scaler-memo 1\n2 115 252 115 115 1280 720 2432 1368 0 0\n", k));  // a spatial key
	PSM_CHECK(!Parse("psm-scaler-memo 1\n1 115 252 115 115 1280 720 640 360 0 0\n", k));    // output under input
	PSM_CHECK(!Parse("psm-scaler-memo 1\n1 115 252 115 115 1280 720 99999999 1368 0 0\n", k));
	PSM_CHECK(!Parse("psm-scaler-memo 1\n1 115 252 115 115 -1280 720 2432 1368 0 0\n", k));
	PSM_CHECK(!Parse("psm-scaler-memo 1\n1 0 252 115 115 1280 720 2432 1368 0 0\n", k));    // no format
	PSM_CHECK(!Parse("psm-scaler-memo 1\n1 115 252 115 115 1280 720 2432 1368 2 0\n", k));  // a flag is 0 or 1
	PSM_CHECK(k == Other()); // untouched by every failure
}

PSM_TEST(file_round_trips_and_a_missing_one_is_no_key) {
	const char*       tmp  = std::getenv("TMPDIR");
	const std::string path = std::string(tmp != nullptr ? tmp : "/tmp") + "/psm_scaler_memo_test.txt";
	(void)std::remove(path.c_str());
	Key k {};
	PSM_CHECK(!Load(path, k));
	PSM_CHECK(Save(path, Astro));
	PSM_CHECK(Load(path, k) && k == Astro);
	PSM_CHECK(Save(path, Other()) && Load(path, k) && k == Other()); // rewritten
	Key bad = Astro;
	bad[0]  = 2;
	PSM_CHECK(!Save(path, bad) && Load(path, k) && k == Other()); // a key that is not sane never replaces a good memo
	PSM_CHECK(!Save("", Astro) && !Load("", k));
	(void)std::remove(path.c_str());
}

PSM_TEST(pool_gives_the_made_one_once) {
	Pool<int> p;
	PSM_CHECK(!p.Take(Astro).has_value()); // nothing begun
	PSM_CHECK(p.Begin(Astro));
	PSM_CHECK(!p.Begin(Astro)); // not twice
	PSM_CHECK(p.Finish(7));
	const auto got = p.Take(Astro);
	PSM_CHECK(got.has_value() && *got == 7);
	PSM_CHECK(!p.Take(Astro).has_value()); // once
	PSM_CHECK(p.Hits() == 1 && p.Misses() == 0 && !p.Busy());
}

PSM_TEST(pool_drops_what_was_made_for_another_key) {
	Pool<int> p;
	PSM_CHECK(p.Begin(Astro) && p.Finish(7));
	PSM_CHECK(!p.Take(Other()).has_value());
	PSM_CHECK(!p.Busy() && p.Misses() == 1);
	PSM_CHECK(!p.Take(Astro).has_value()); // let go: not kept for later
	// The other key asked while the helper is still at it: the helper's result is refused when it comes.
	PSM_CHECK(p.Begin(Astro));
	PSM_CHECK(!p.Take(Other()).has_value());
	PSM_CHECK(!p.Finish(9)); // the caller frees it
	PSM_CHECK(!p.Busy() && !p.Take(Astro).has_value());
}

PSM_TEST(pool_failed_helper_is_empty) {
	Pool<int> p;
	PSM_CHECK(p.Begin(Astro));
	PSM_CHECK(!p.Finish(std::nullopt));
	PSM_CHECK(!p.Take(Astro).has_value() && !p.Busy());
	PSM_CHECK(p.Begin(Astro)); // may be begun again
}

PSM_TEST(pool_take_waits_for_the_helper) {
	Pool<int>         p;
	std::atomic<bool> finished {false};
	PSM_CHECK(p.Begin(Astro));
	std::thread helper([&] {
		std::this_thread::sleep_for(std::chrono::milliseconds(60));
		finished = true;
		(void)p.Finish(11);
	});
	const auto got = p.Take(Astro); // never a second scaler of the same key
	PSM_CHECK(finished.load() && got.has_value() && *got == 11);
	PSM_CHECK(p.Waits() == 1);
	helper.join();
}
PSM_TEST_MAIN()

// NPS5_PSM_SCALER_ALSO (speedfill): sizes, kept keys, keys made ahead.
PSM_TEST(also_word_parses_all_or_nothing) {
	const auto two = ParseAlso("1280x720,960x540");
	PSM_CHECK(two.size() == 2 && two[0] == Size(1280, 720) && two[1] == Size(960, 540));
	PSM_CHECK(ParseAlso("1280x720,1280x720").size() == 1); // a repeat counts once
	PSM_CHECK(ParseAlso(nullptr).empty());
	PSM_CHECK(ParseAlso("").empty());
	PSM_CHECK(ParseAlso("1280x720,").empty());   // an empty item
	PSM_CHECK(ParseAlso("1280x720,960").empty()); // no x
	PSM_CHECK(ParseAlso("1280x720,x540").empty());
	PSM_CHECK(ParseAlso("1280x720,96ax540").empty());
	PSM_CHECK(ParseAlso("8x8").empty());          // under 16
	PSM_CHECK(ParseAlso("99999x540").empty());    // over 16384
	PSM_CHECK(ParseAlso("-960x540").empty());
}

PSM_TEST(also_keys_and_kept) {
	const auto also = ParseAlso("1280x720,960x540");
	PSM_CHECK(Kept(Astro, also));
	PSM_CHECK(!Kept(Astro, {}));
	const auto ahead = AlsoKeys(Astro, also);
	PSM_CHECK(ahead.size() == 1);
	Key low = Astro;
	low[5]  = 960;
	low[6]  = 540;
	PSM_CHECK(ahead[0] == low && Kept(low, also));
	const auto back = AlsoKeys(low, also); // a session that starts low makes the high one ahead
	PSM_CHECK(back.size() == 1 && back[0] == Astro);
	Key other = Astro;
	other[5]  = 1920;
	other[6]  = 1080;
	PSM_CHECK(!Kept(other, also) && AlsoKeys(other, also).empty()); // not a listed size: nothing ahead
	Key small = Astro;
	small[7]  = 1000;
	small[8]  = 600; // output smaller than 1280x720: only sane keys come ahead
	Key small_low = small;
	small_low[5] = 960;
	small_low[6] = 540;
	PSM_CHECK(AlsoKeys(small_low, also).empty());
	PSM_CHECK(AlsoKeys(Astro, ParseAlso("1280x720")).empty()); // only its own size
}
