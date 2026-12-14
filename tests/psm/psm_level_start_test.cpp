// When a game goes in a level (psm_level_start.h), CPU only, synthetic frame sequences.

#include "graphics/psm/psm_level_start.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm;

namespace {

struct Seg {
	double   secs;
	uint32_t draws;
	double   dt_ms = 33.3;
	const char* hint = nullptr; // a scene name arrives before the segment
};

struct Run {
	LevelDetector            det;
	LevelDumps               dumps;
	std::vector<LevelEvent>  events;
	std::vector<std::string> saved;
	std::vector<double>      saved_t;
	double                   t = 0;
	uint64_t                 flip = 0;

	void Feed(const std::vector<Seg>& segs) {
		for (const auto& s: segs) {
			if (s.hint != nullptr) det.Hint(s.hint);
			for (double used = 0; used < s.secs;) {
				const double dt = s.dt_ms / 1000.0;
				t += dt;
				used += dt;
				flip++;
				LevelFrame f {t, flip, s.dt_ms, s.draws};
				LevelEvent e;
				if (det.Frame(f, e)) {
					events.push_back(e);
					dumps.Level(e);
				}
				LevelDump d;
				if (dumps.Due(t, flip, d)) saved.push_back(d.file), saved_t.push_back(t);
			}
		}
	}
};

} // namespace

PSM_TEST(menu_then_load_then_level_is_one_event_at_the_first_stable_frame) {
	Run r;
	r.det.Init({});
	r.Feed({{10, 80}, {1, 20, 900}, {6, 10, 33.3}, {20, 1500}}); // menu, load stall, load screen, play
	PSM_EQ(r.events.size(), 1u);
	PSM_CHECK(r.events[0].t > 17.7 && r.events[0].t < 17.95); // the first play frame, not 1 s later
	PSM_CHECK(std::string(r.events[0].source) == "stable-draws");
	PSM_CHECK(r.events[0].detected_t - r.events[0].t >= 1.0);
}

PSM_TEST(a_menu_alone_is_no_level) {
	Run r;
	r.det.Init({});
	r.Feed({{30, 120}});
	PSM_EQ(r.events.size(), 0u);
}

PSM_TEST(a_cutscene_cut_or_pause_inside_a_level_is_not_a_level) {
	Run r;
	r.det.Init({});
	r.Feed({{5, 1500}, {2.5, 40}, {1, 25, 400}, {10, 1500}, {3, 60}, {10, 1500}});
	PSM_EQ(r.events.size(), 1u);
}

PSM_TEST(level_then_load_then_level_is_two_events) {
	Run r;
	r.det.Init({});
	r.Feed({{5, 1500}, {1, 10, 2500}, {8, 20}, {5, 1800}});
	PSM_EQ(r.events.size(), 2u);
	PSM_EQ(r.events[1].index, 2);
	PSM_CHECK(r.events[1].flip > r.events[0].flip);
}

PSM_TEST(a_scene_name_gives_the_name_and_arms_only_on_the_next_name) {
	Run r;
	LevelRule rule;
	r.det.Init(rule);
	r.Feed({{10, 150}, {1, 10, 1200}, {4, 10, 33.3, "path_maker_mana_tree"}, {10, 1500}});
	PSM_EQ(r.events.size(), 1u);
	PSM_CHECK(r.events[0].name == "path_maker_mana_tree");
	PSM_CHECK(std::string(r.events[0].source) == "scene");
	// a long load with no new name inside the level: no second event
	r.Feed({{5, 10, 3000}, {10, 1500}});
	PSM_EQ(r.events.size(), 1u);
	// the next level
	r.Feed({{3, 15, 33.3, "hero_ape_escape"}, {6, 1400}});
	PSM_EQ(r.events.size(), 2u);
	PSM_CHECK(r.events[1].name == "hero_ape_escape");
}

PSM_TEST(a_name_before_any_stable_picture_waits_for_one_and_a_nameless_title_is_never_named) {
	Run r;
	r.det.Init({});
	r.det.SetDefaultName("TNT1_Once_upon_a_time");
	r.Feed({{5, 1500}});
	PSM_EQ(r.events.size(), 1u);
	PSM_CHECK(r.events[0].name == "TNT1_Once_upon_a_time");
}

PSM_TEST(named_rule_never_fires_before_the_first_name) {
	Run r;
	LevelRule rule;
	rule.named = true;
	r.det.Init(rule);
	r.Feed({{20, 2000}});
	PSM_EQ(r.events.size(), 0u);
	r.Feed({{1, 2000, 33.3, "x_level"}, {3, 2000}});
	PSM_EQ(r.events.size(), 1u);
}

PSM_TEST(a_slow_game_below_the_frame_time_limit_still_counts_by_frames) {
	Run r;
	r.det.Init({});
	r.Feed({{20, 1500, 200}}); // 5 fps
	PSM_EQ(r.events.size(), 1u);
}

PSM_TEST(map_argument) {
	PSM_CHECK(MapArg("-noraytracing -1080p -map TNT1_Once_upon_a_time") == "TNT1_Once_upon_a_time");
	PSM_CHECK(MapArg("-map") == "");
	PSM_CHECK(MapArg(nullptr) == "");
	PSM_CHECK(LevelFileName("a b/c") == "a_b_c");
}

PSM_TEST(dumps_at_seconds_after_the_level_start_and_per_level) {
	Run r;
	r.det.Init({});
	r.dumps.Init("+3,+8,+15");
	r.Feed({{12, 80}, {40, 1500}, {1, 10, 3000}, {10, 20}, {40, 1500}});
	PSM_EQ(r.events.size(), 2u);
	PSM_EQ(r.saved.size(), 6u);
	PSM_CHECK(r.saved[0] == "frame_L1_unknown_+3.bmp");
	PSM_CHECK(r.saved[2] == "frame_L1_unknown_+15.bmp");
	PSM_CHECK(r.saved[3] == "frame_L2_unknown_+3.bmp");
	// 3 s after the level start (12 s of menu + 1.0 s to the first play frame...): 
	PSM_CHECK(r.saved_t[0] - r.events[0].t >= 3.0 && r.saved_t[0] - r.events[0].t < 3.1);
}

PSM_TEST(dump_by_flips_filter_and_max) {
	Run r;
	r.det.Init({});
	r.dumps.Init("+f120,+f300,+f400,level=hero_*|mana_tree,max=2");
	r.Feed({{20, 1500, 33.3, "hero_ape_escape"}});
	PSM_EQ(r.saved.size(), 2u);
	PSM_CHECK(r.saved[0] == "frame_L1_hero_ape_escape_+f120.bmp");
	Run q;
	q.det.Init({});
	q.dumps.Init("+1,level=mana_tree");
	q.Feed({{10, 1500, 33.3, "enemy_gorilla"}});
	PSM_EQ(q.events.size(), 1u);
	PSM_EQ(q.saved.size(), 0u); // the level counts, no picture
}

PSM_TEST(nothing_without_a_time) {
	LevelDumps d;
	d.Init(nullptr);
	PSM_CHECK(!d.On());
	d.Init("level=x,max=3");
	PSM_CHECK(!d.On());
	d.Init("+abc,+,+-2");
	PSM_CHECK(!d.On());
}

PSM_TEST(capture_frame_and_its_picture) {
	LevelCapture c;
	c.Init(nullptr);
	PSM_CHECK(!c.On());
	c.Init("+1,+f90");
	PSM_CHECK(c.On());
	LevelEvent e;
	e.index = 1;
	e.name  = "TNT2_Creepy_castle";
	e.t     = 10.0;
	e.flip  = 600;
	std::string pic;
	PSM_CHECK(!c.Tick(9.0, 590, pic) && pic.empty()); // no level yet
	c.Level(e);
	int      armed = 0;
	uint64_t armed_flip[2] {};
	std::vector<std::pair<uint64_t, std::string>> pics;
	for (uint64_t flip = 601; flip < 800; flip++) {
		const double t = 10.0 + static_cast<double>(flip - 600) / 60.0;
		if (c.Tick(t, flip, pic)) {
			PSM_CHECK(armed < 2);
			armed_flip[armed++] = flip;
		}
		if (!pic.empty()) pics.emplace_back(flip, pic);
	}
	PSM_EQ(armed, 2);
	PSM_EQ(armed_flip[0], 660u); // +1 s at 60 a second
	PSM_EQ(armed_flip[1], 690u); // +f90
	PSM_EQ(pics.size(), 2u);
	// The picture is the present after the armed one: the frame whose passes were captured.
	PSM_EQ(pics[0].first, 661u);
	PSM_CHECK(pics[0].second == "capture_L1_TNT2_Creepy_castle_+1.bmp");
	PSM_EQ(pics[1].first, 691u);
	PSM_CHECK(pics[1].second == "capture_L1_TNT2_Creepy_castle_+f90.bmp");
	// The next level: again.
	e.index = 2;
	e.t     = 30.0;
	e.flip  = 1800;
	c.Level(e);
	PSM_CHECK(!c.Tick(30.5, 1830, pic));
	PSM_CHECK(c.Tick(31.0, 1860, pic) && pic.empty());
	PSM_CHECK(!c.Tick(31.02, 1861, pic) && pic == "capture_L2_TNT2_Creepy_castle_+1.bmp");
}

PSM_TEST_MAIN()
