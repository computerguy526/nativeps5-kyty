// What the words of a title profile mean for this renderer (psm_settings.h), CPU only.

#include "graphics/psm/psm_settings.h"
#include "psm_test.h"

#include <iterator>
#include <map>
#include <set>
#include <string>

using namespace Libs::Graphics::Psm::Settings;

// Off unless this renderer's own word turns them on: a profile that has KYTY_BINDLESS=1 changes nothing.
PSM_TEST(bindless_is_off_by_default) {
	PSM_CHECK(!Bindless(nullptr, nullptr));
	PSM_CHECK(!Bindless(nullptr, "1"));
	PSM_CHECK(!Bindless("", "1"));
	PSM_CHECK(!Bindless("0", "1"));
}

PSM_TEST(bindless_own_word) {
	PSM_CHECK(Bindless("1", nullptr));
	PSM_CHECK(Bindless("1", "1"));
	PSM_CHECK(!Bindless("1", "0")); // the title's profile says no
}

// The one switch: "profile" (or BindlessDefault = "profile") follows the title's word.
PSM_TEST(bindless_follows_the_profile) {
	PSM_CHECK(Bindless("profile", "1"));
	PSM_CHECK(!Bindless("profile", "0"));
	PSM_CHECK(!Bindless("profile", nullptr));
	PSM_CHECK(Bindless(nullptr, "1", "profile"));
	PSM_CHECK(!Bindless(nullptr, nullptr, "profile"));
	PSM_CHECK(!Bindless("0", "1", "profile")); // its own word still turns them off
}

// NPS5_PSM_CS_ONE_LANE: not set = the profile's word; "1"/"all", "0", a hash list, '-' denies.
PSM_TEST(cs_one_lane) {
	const uint64_t a = 0x1ee410d969a9880dull, b = 0x4bf3b92602fbe696ull;
	PSM_CHECK(!CsOneLane(nullptr, false, a));
	PSM_CHECK(CsOneLane(nullptr, true, a));
	PSM_CHECK(!CsOneLane("", false, a));
	PSM_CHECK(CsOneLane("1", false, a) && CsOneLane("all", false, b));
	PSM_CHECK(!CsOneLane("0", true, a));
	PSM_CHECK(CsOneLane("1ee410d969a9880d", false, a));
	PSM_CHECK(!CsOneLane("1ee410d969a9880d", false, b)); // a list alone: only those
	PSM_CHECK(!CsOneLane("all,-1ee410d969a9880d", false, a));
	PSM_CHECK(CsOneLane("all,-1ee410d969a9880d", false, b));
	PSM_CHECK(CsOneLane("1ee410d969a9880d,4bf3b92602fbe696", false, b));
}

// NPS5_PSM_PAGE_GROUPS: off unless asked; 1 / on = grouped, verify / 2 = compared; anything else is off.
PSM_TEST(page_groups) {
	PSM_CHECK(ComputePageGroups(nullptr) == PageGroups::Off);
	PSM_CHECK(ComputePageGroups("") == PageGroups::Off);
	PSM_CHECK(ComputePageGroups("0") == PageGroups::Off);
	PSM_CHECK(ComputePageGroups("x") == PageGroups::Off);
	PSM_CHECK(ComputePageGroups("1") == PageGroups::On);
	PSM_CHECK(ComputePageGroups("on") == PageGroups::On);
	PSM_CHECK(ComputePageGroups("verify") == PageGroups::Verify);
	PSM_CHECK(ComputePageGroups("2") == PageGroups::Verify);
	PSM_CHECK(ComputePageGroups("strict") == PageGroups::Strict);
	PSM_CHECK(ComputePageGroups("3") == PageGroups::Strict);
}

// KYTY_PIPELINE_SKIP: 1 (the shared preset) and not set leave the frame's budget in charge.
PSM_TEST(draws_wait_for_pipelines) {
	PSM_EQ(DrawWaitMs(nullptr, nullptr, nullptr), NoFixedWait);
	PSM_EQ(DrawWaitMs(nullptr, "1", "8000"), NoFixedWait);
	PSM_EQ(DrawWaitMs(nullptr, "", "8000"), NoFixedWait);
	PSM_EQ(DrawWaitMs(nullptr, "0", "8000"), int64_t {8000});
	PSM_EQ(DrawWaitMs(nullptr, "0", nullptr), int64_t {-1});
	PSM_EQ(DrawWaitMs(nullptr, "0", "0"), int64_t {-1});
	// The renderer's own word wins.
	PSM_EQ(DrawWaitMs("0", "0", "8000"), int64_t {0});
	PSM_EQ(DrawWaitMs("-1", "1", nullptr), int64_t {-1});
	PSM_EQ(DrawWaitMs("25", "0", "8000"), int64_t {25});
}

PSM_TEST(drawn_images_are_published) {
	PSM_CHECK(!Publish(nullptr, nullptr));
	PSM_CHECK(!Publish(nullptr, "0"));
	PSM_CHECK(!Publish(nullptr, ""));
	PSM_CHECK(Publish(nullptr, "1"));
	PSM_CHECK(Publish(nullptr, "verify"));
	PSM_CHECK(!Publish("0", "1"));
	PSM_CHECK(Publish("1", nullptr));
	PSM_CHECK(Publish("1", "0"));
}

// Off without the words, and each word turns on its own rule only.
PSM_TEST(pointer_words) {
	PSM_CHECK(!Pointers(nullptr, nullptr, nullptr).Any());
	PSM_CHECK(!Pointers("0", "0", "0").Any());
	PSM_CHECK(!Pointers("", "", "").Any());
	const auto bases = Pointers("1", nullptr, nullptr);
	PSM_EQ(bases.bases, uint64_t {48u << 10u});
	PSM_CHECK(bases.draws == 0 && bases.tables == 0);
	const auto draws = Pointers(nullptr, "64", nullptr);
	PSM_EQ(draws.draws, uint64_t {64u << 10u});
	PSM_CHECK(draws.bases == 0 && draws.tables == 0);
	const auto tables = Pointers(nullptr, nullptr, "4096");
	PSM_EQ(tables.tables, uint64_t {4u << 20u});
	PSM_CHECK(tables.bases == 0 && tables.draws == 0);
}

PSM_TEST(pointer_table_bases) {
	const auto found = [](std::vector<uint32_t> user, uint32_t first) {
		std::vector<uint64_t> out;
		ForEachTableBase(user, first, [&](uint64_t a) { out.push_back(a); });
		return out;
	};
	// A pair from an even register on, 64 KiB aligned, above 4 GiB, inside 40 bits.
	PSM_CHECK(found({0x00070000u, 0x30u}, 0) == std::vector<uint64_t> {0x3000070000ull});
	PSM_CHECK(found({0x00070000u, 0x30u}, 1).empty()); // s1:s2 is no pair
	PSM_CHECK(found({5u, 0x00070000u, 0x30u}, 1) == std::vector<uint64_t> {0x3000070000ull});
	PSM_CHECK(found({0x00070100u, 0x30u}, 0).empty());
	PSM_CHECK(found({0x00070000u, 0u}, 0).empty());
	PSM_CHECK(found({0x00070000u, 0x100u}, 0).empty());
	PSM_CHECK(found({0x00070000u}, 0).empty() && found({}, 0).empty());
	PSM_CHECK(found({0x00010000u, 1u, 0x00020000u, 2u}, 8) ==
	          (std::vector<uint64_t> {0x100010000ull, 0x200020000ull}));
}

PSM_TEST(ray_guard_where_the_profile_has_it) {
	PSM_CHECK(!RayGuard(nullptr, nullptr) && !RayGuard("", "0") && !RayGuard("0", "1"));
	PSM_CHECK(RayGuard(nullptr, "1") && RayGuard("1", nullptr) && RayGuard("1", "0"));
	PSM_EQ(RayNodes(nullptr), 0u);
	PSM_EQ(RayNodes(""), 0u);
	PSM_EQ(RayNodes("0"), 0u);
	PSM_EQ(RayNodes("512"), 512u);
	PSM_EQ(RayNodes("-1"), 0u);
	PSM_EQ(RayNodes("99999999"), 65536u);
}

PSM_TEST(fast_sets_what_nobody_set) {
	std::map<std::string, std::string> env;
	const auto get = [&](const char* name) -> const char* {
		const auto it = env.find(name);
		return it == env.end() ? nullptr : it->second.c_str();
	};
	const auto set = [&](const char* name, const char* value) { env[name] = value; };
	ApplyFast(get, set);
	PSM_CHECK(env.empty());
	env["NPS5_PSM_FAST"] = "0";
	ApplyFast(get, set);
	PSM_EQ(env.size(), size_t {1});
	env["NPS5_PSM_FAST"]       = "1";
	env["NPS5_PSM_THREADS"]    = "0";
	env["NPS5_PSM_FLUSH_HOLD"] = "";
	ApplyFast(get, set);
	PSM_EQ(env.size(), 1 + std::size(FastWords));
	PSM_CHECK(env["NPS5_PSM_THREADS"] == "0");
	PSM_CHECK(env["NPS5_PSM_FLUSH_HOLD"] == "3");
	PSM_CHECK(env["NPS5_PSM_DEPTH_FEEDBACK"] == "1");
}

PSM_TEST(flips_are_not_told_at_once_without_the_wait_for_the_frame) {
	const auto is = [](const FrameWords& w, bool done, bool flip_now) { return w.done == done && w.flip_now == flip_now; };
	PSM_CHECK(is(Frames(nullptr, nullptr, nullptr), false, false));
	PSM_CHECK(is(Frames("1", nullptr, nullptr), true, false));
	PSM_CHECK(is(Frames("1", "1", nullptr), true, true));
	PSM_CHECK(is(Frames(nullptr, "1", nullptr), true, true)); // turns it on
	PSM_CHECK(is(Frames("", "1", "0"), true, true));
	PSM_CHECK(is(Frames("0", "1", nullptr), false, false)); // is left out
	PSM_CHECK(is(Frames("0", "1", "3"), true, true)); // the delayed mesh record is never without the wait
	PSM_CHECK(is(Frames(nullptr, "0", "3"), true, false));
	PSM_CHECK(is(Frames(nullptr, nullptr, "3"), true, false));
	PSM_CHECK(is(Frames("0", nullptr, "3"), true, false));
	PSM_CHECK(is(Frames("0", "0", "3"), true, false));
	PSM_CHECK(is(Frames("0", nullptr, "2"), false, false)); // (the other modes read the record on the CPU)
	PSM_CHECK(is(Frames(nullptr, nullptr, "0"), false, false));
}

PSM_TEST(a_safe_delayed_record_needs_the_guard) {
	std::map<std::string, std::string> env;
	const auto get = [&](const char* name) -> const char* {
		const auto it = env.find(name);
		return it == env.end() ? nullptr : it->second.c_str();
	};
	const auto set   = [&](const char* name, const char* value) { env[name] = value; };
	const auto start = [&](std::map<std::string, std::string> words) {
		env = std::move(words);
		(void)ApplyPlay(get, set);
		ApplyMeshSafe(get, set);
	};
	using Words = std::map<std::string, std::string>;
	// Nothing by itself: somebody has to have asked for the mode.
	for (const Words& words: {Words {{"NPS5_PSM_MESH_SAFE", "1"}}, Words {{"NPS5_PSM_MESH_SAFE", "1"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", "0"}},
	                          Words {{"NPS5_PSM_MESH_SAFE", "0"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}}}) {
		start(words);
		PSM_CHECK(env == words);
	}
	start({{"NPS5_PSM_MESH_SAFE", "1"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}, {"NPS5_PSM_GUARD_ON", "1"},
	       {"NPS5_PSM_FRAME_DONE", "0"}, {"NPS5_PSM_DELAYED_ANYWAY", "1"}});
	PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "3" && env["NPS5_PSM_FRAME_DONE"] == "1");
	PSM_CHECK(env["NPS5_PSM_CLAMP_DRAWS"] == "1" && env["NPS5_PSM_DELAYED_ANYWAY"] == "0");
	// Without the guard: the mode is off.
	start({{"NPS5_PSM_MESH_SAFE", "1"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}});
	PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0" && !env.contains("NPS5_PSM_FRAME_DONE"));
	start({{"NPS5_PSM_MESH_SAFE", "1"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}, {"NPS5_PSM_GUARD_ON", "0"}});
	PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0");
	// Only watching: nothing is set, and the mode is off.
	start({{"NPS5_PSM_MESH_SAFE", "2"}, {"NPS5_PSM_GUARD_ON", "1"}, {"NPS5_PSM_FRAME_DONE", "0"}});
	PSM_CHECK(env.size() == 3 && env["NPS5_PSM_FRAME_DONE"] == "0");
	start({{"NPS5_PSM_MESH_SAFE", "2"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", "0"}});
	PSM_CHECK(env.size() == 2);
	for (const char* mode: {"1", "3"}) {
		start({{"NPS5_PSM_MESH_SAFE", "2"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", mode}, {"NPS5_PSM_GUARD_ON", "1"}});
		PSM_CHECK(env.size() == 3 && env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0");
	}
	// Somebody who plays: only with both words, and then with everything that the safe form sets; the wait for the
	// frame cannot be taken out of it.
	start({{"NPS5_PSM_PLAY", "1"}, {"NPS5_PSM_MESH_SAFE", "1"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}, {"NPS5_PSM_FRAME_DONE", "0"},
	       {"NPS5_PSM_DELAYED_ANYWAY", "1"}});
	PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "3" && env["NPS5_PSM_GUARD_ON"] == "1" && env["NPS5_PSM_FRAME_DONE"] == "1");
	PSM_CHECK(env["NPS5_PSM_CLAMP_DRAWS"] == "1" && env["NPS5_PSM_DELAYED_ANYWAY"] == "0");
	for (const Words& words: {Words {{"NPS5_PSM_PLAY", "1"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}},
	                          Words {{"NPS5_PSM_PLAY", "1"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}, {"NPS5_PSM_MESH_SAFE", "0"}},
	                          Words {{"NPS5_PSM_PLAY", "1"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}, {"NPS5_PSM_MESH_SAFE", "2"}},
	                          Words {{"NPS5_PSM_PLAY", "1"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", "1"}, {"NPS5_PSM_MESH_SAFE", "1"}},
	                          Words {{"NPS5_PSM_PLAY", "1"}, {"NPS5_PSM_MESH_SAFE", "1"}}, Words {{"NPS5_PSM_PLAY", "1"}}}) {
		start(words);
		PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0" && !env.contains("NPS5_PSM_CLAMP_DRAWS"));
	}
}

// Whoever plays has the title's list, whatever else is set: every title there is one for.
PSM_TEST(play_uses_the_shipped_list_in_every_title) {
	std::map<std::string, std::string> env;
	std::set<std::string>              files;
	const auto get = [&](const char* name) -> const char* {
		const auto it = env.find(name);
		return it == env.end() ? nullptr : it->second.c_str();
	};
	const auto set    = [&](const char* name, const char* value) { env[name] = value; };
	const auto exists = [&](const std::string& path) { return files.contains(path); };
	std::string why;
	const auto  list = [&](std::map<std::string, std::string> words, const char* library = "/lib") {
		env = std::move(words);
		(void)ApplyPlay(get, set);
		return ListPath(get, exists, library, why);
	};
	for (const char* id: {"PPSA21567", "PPSA01325", "PPSA07631", "PPSA34056", "PPSA19461", "PPSA28997"}) {
		const auto name = std::string(id) + ".kyplst", launcher = std::string("/games/") + id + "/pipelines.kyplst";
		// As the launcher starts the game.
		files = {launcher};
		PSM_CHECK(list({{"NPS5_PSM_PLAY", "1"}, {"NPS5_TITLE_ID", id}, {"KYTY_PIPELINE_LIST", launcher}}) == launcher);
		PSM_CHECK(why.empty());
		// This renderer's own (it has more) goes first, by either name of the title.
		files = {launcher, "/b/" + name, "/lib/psm-lists/" + name};
		for (const char* key: {"NPS5_TITLE_ID", "ASTROHYBRID_CACHE_TITLE_ID"}) {
			PSM_CHECK(list({{"NPS5_PSM_PLAY", "1"}, {key, id}, {"KYTY_PIPELINE_LIST", launcher}, {"NPS5_PSM_LISTS", "/a:/b:/c"}}) == "/b/" + name);
			PSM_CHECK(list({{"NPS5_PSM_PLAY", "1"}, {key, id}, {"KYTY_PIPELINE_LIST", launcher}}) == "/lib/psm-lists/" + name);
		}
		// A test's "the other renderer's list is off".
		PSM_CHECK(list({{"NPS5_PSM_PLAY", "1"}, {"NPS5_TITLE_ID", id}, {"KYTY_PIPELINE_LIST", "0"}, {"NPS5_PSM_LISTS", "/b"}}) == "/b/" + name);
		// None anywhere: that is said.
		files.clear();
		for (const char* word: {"0", "", "/gone.kyplst"}) {
			PSM_CHECK(list({{"NPS5_PSM_PLAY", "1"}, {"NPS5_TITLE_ID", id}, {"KYTY_PIPELINE_LIST", word}, {"NPS5_PSM_LISTS", ":/a::"}}).empty());
			PSM_CHECK(why.find(id) != std::string::npos);
		}
	}
	// Nobody plays, or it was turned off: none, and nothing to say.
	files = {"/l.kyplst"};
	PSM_CHECK(list({{"NPS5_TITLE_ID", "PPSA21567"}, {"KYTY_PIPELINE_LIST", "/l.kyplst"}}).empty() && why.empty());
	PSM_CHECK(list({{"NPS5_PSM_PLAY", "1"}, {"NPS5_PSM_LIST", "0"}, {"KYTY_PIPELINE_LIST", "/l.kyplst"}}).empty() && why.empty());
	// A path is that list.
	PSM_CHECK(list({{"NPS5_PSM_LIST", "/l.kyplst"}, {"KYTY_PIPELINE_LIST", "0"}}) == std::string("/l.kyplst"));
	PSM_CHECK(list({{"NPS5_PSM_LIST", "/m.kyplst"}}).empty() && !why.empty());
	PSM_CHECK(list({{"NPS5_PSM_LIST", "1"}, {"KYTY_PIPELINE_LIST", "/l.kyplst"}}, "") == std::string("/l.kyplst")); // (no title id)
	// What is built is kept from one start to the next.
	(void)list({{"NPS5_PSM_PLAY", "1"}, {"HOME", "/home/user"}});
	PSM_CHECK(env["NPS5_PSM_CACHE_DIR"] == std::string("/home/user/Library/Caches/nps5-psm"));
	PSM_CHECK(env["NPS5_PSM_GUARD_DIR"] == std::string("/home/user/.nps5/psm")); // as without this
	(void)list({{"NPS5_PSM_PLAY", "1"}, {"HOME", "/home/user"}, {"NPS5_PSM_CACHE_DIR", "/mine"}});
	PSM_CHECK(env["NPS5_PSM_CACHE_DIR"] == std::string("/mine"));
	PSM_CHECK(!env.contains("NPS5_PSM_GUARD_DIR"));
	(void)list({{"HOME", "/home/user"}});
	PSM_CHECK(!env.contains("NPS5_PSM_CACHE_DIR"));
}

PSM_TEST(play_is_one_word) {
	std::map<std::string, std::string> env;
	const auto get = [&](const char* name) -> const char* {
		const auto it = env.find(name);
		return it == env.end() ? nullptr : it->second.c_str();
	};
	const auto set   = [&](const char* name, const char* value) { env[name] = value; };
	const auto start = [&](std::map<std::string, std::string> words) {
		env = std::move(words);
		return ApplyPlay(get, set);
	};
	PSM_CHECK(!start({}) && env.empty());
	PSM_CHECK(!start({{"NPS5_PSM_PLAY", "0"}}) && env.size() == 1);
	PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"}}));
	PSM_EQ(env.size(), 1 + std::size(PlayWords) + std::size(PlaySafeWords));
	PSM_CHECK(env["NPS5_PSM_FAST"] == "1" && env["NPS5_PSM_LABELS"] == "auto" && env["NPS5_PSM_GUARD_ON"] == "1");
	PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0" && env["NPS5_PSM_TOUCHED"] == "1");
	// What somebody set stays, but not what makes it safe.
	PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"},
	                 {"NPS5_PSM_LIST", "0"},
	                 {"NPS5_PSM_LINK", ""},
	                 {"NPS5_PSM_GUARD_ON", "0"},
	                 {"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}}));
	PSM_CHECK(env["NPS5_PSM_LIST"] == "0" && env["NPS5_PSM_LINK"] == "1");
	PSM_CHECK(env["NPS5_PSM_GUARD_ON"] == "1" && env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0");
	// A title's own, by either name of it; a word of the profile's goes first.
	for (const char* name: {"NPS5_TITLE_ID", "ASTROHYBRID_CACHE_TITLE_ID"}) {
		PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"}, {name, "PPSA07631"}, {"KYTY_BACK_ADDRESS_BASES_GFX", "64"}}));
		PSM_CHECK(env["NPS5_PSM_BLOCK_VIEWS"] == "1" && env["NPS5_PSM_FRAME_DONE"] == "1");
		PSM_CHECK(env["KYTY_BACK_ADDRESS_BASES"] == "1" && env["KYTY_BACK_ADDRESS_BASES_GFX"] == "64");
	}
	PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"}, {"NPS5_TITLE_ID", "PPSA21567"}}));
	PSM_CHECK(env["NPS5_PSM_FRAME_DONE"] == "1" && env["NPS5_PSM_FLIP_NOW"] == "1");
	PSM_CHECK(env["NPS5_PSM_QUERY_BATCH"] == "1" && env["NPS5_PSM_QUERY_SKIP"] == "1");
	PSM_CHECK(!env.contains("NPS5_PSM_BLOCK_VIEWS") && !env.contains("NPS5_PSM_PACING"));
	// The title whose light cookies are blocks a kernel makes gets the block views; somebody's own "0" stays, and no
	// other title gets them from it.
	PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"}, {"NPS5_TITLE_ID", "PPSA34056"}}) && env["NPS5_PSM_BLOCK_VIEWS"] == "2");
	PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"}, {"NPS5_TITLE_ID", "PPSA07631"}}) && env["NPS5_PSM_BLOCK_VIEWS"] == "1"); // (as before)
	PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"}, {"NPS5_TITLE_ID", "PPSA34056"}, {"NPS5_PSM_BLOCK_VIEWS", "0"}}) && env["NPS5_PSM_BLOCK_VIEWS"] == "0");
	for (const char* other: {"PPSA21567", "PPSA01325", "PPSA19461", "PPSA28997"}) {
		PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"}, {"NPS5_TITLE_ID", other}}) && !env.contains("NPS5_PSM_BLOCK_VIEWS"));
	}
	PSM_CHECK(start({{"NPS5_TITLE_ID", "PPSA34056"}}) == false && !env.contains("NPS5_PSM_BLOCK_VIEWS")); // (not playing: nothing)
	PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"}, {"NPS5_PSM_FRAME_DONE", "0"}}) && env["NPS5_PSM_FRAME_DONE"] == "0");
	PSM_CHECK(!env.contains("NPS5_PSM_FLIP_NOW") && !env.contains("NPS5_PSM_QUERY_BATCH")); // (single titles only)
	PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"}, {"NPS5_TITLE_ID", "PPSA21567"}, {"NPS5_PSM_FLIP_NOW", "0"}}) && env["NPS5_PSM_FLIP_NOW"] == "0");
	// Even frames at the profile's rate.
	PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"}, {"KYTY_PACER", "30"}}) && env["NPS5_PSM_PACING"] == "1");
	PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"}, {"KYTY_PACER", "0"}}) && !env.contains("NPS5_PSM_PACING"));
	PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"}, {"KYTY_PACER", "30"}, {"NPS5_PSM_PACING", "0"}}) && env["NPS5_PSM_PACING"] == "0");
	PSM_CHECK(start({{"NPS5_PSM_PLAY", "1"}, {"KYTY_FPS_LIMIT_MILLI", "auto"}}) && !env.contains("NPS5_PSM_PACING"));
}

// Without a word, and against words: the guard is on and no mesh draw takes a record that nobody has looked at.
PSM_TEST(nothing_runs_without_the_guard) {
	using Words = std::map<std::string, std::string>;
	Words      env;
	const auto get = [&](const char* name) -> const char* {
		const auto it = env.find(name);
		return it == env.end() ? nullptr : it->second.c_str();
	};
	const auto set   = [&](const char* name, const char* value) { env[name] = value; };
	const auto start = [&](Words words) {
		env = std::move(words);
		return Apply(get, set);
	};
	auto ignored = start({});
	PSM_CHECK(env == (Words {{"NPS5_PSM_GUARD_ON", "1"}}) && !ignored.guard && !ignored.mesh);
	(void)start({{"NPS5_PSM_GUARD_ON", ""}});
	PSM_CHECK(env["NPS5_PSM_GUARD_ON"] == "1");
	for (const char* name: {"NPS5_PSM_GUARD_ON", "NPS5_PSM_GUARD", "NPS5_PSM_GUARD_THREAD"}) {
		for (const char* off: {"0", "off"}) {
			ignored = start({{name, off}});
			PSM_CHECK(env[name] == "1" && env["NPS5_PSM_GUARD_ON"] == "1" && ignored.guard);
			ignored = start({{name, off}, {"NPS5_PSM_TESTS", "0"}});
			PSM_CHECK(env[name] == "1" && ignored.guard);
			ignored = start({{name, off}, {"NPS5_PSM_TESTS", "1"}}); // this renderer's own tests
			PSM_CHECK(env[name] == off && !ignored.guard);
		}
		ignored = start({{name, "1"}});
		PSM_CHECK(env[name] == "1" && !ignored.guard);
	}
	PSM_CHECK(!start({{"NPS5_PSM_PLAY", "1"}, {"NPS5_PSM_TESTS", "1"}, {"NPS5_PSM_GUARD_ON", "0"}}).guard);
	PSM_CHECK(env["NPS5_PSM_GUARD_ON"] == "1"); // (playing is no test)
	// The delayed record: only the safe one, and that needs nothing said about the guard now.
	for (const char* safe: {"", "0", "2"}) {
		ignored = start({{"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}, {"NPS5_PSM_MESH_SAFE", safe}, {"NPS5_PSM_TESTS", "1"}});
		PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0" && ignored.mesh && !env.contains("NPS5_PSM_CLAMP_DRAWS"));
	}
	ignored = start({{"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}});
	PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0" && ignored.mesh);
	ignored = start({{"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}, {"NPS5_PSM_MESH_SAFE", "1"}, {"NPS5_PSM_DELAYED_ANYWAY", "1"}});
	PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "3" && !ignored.mesh && env["NPS5_PSM_GUARD_ON"] == "1");
	PSM_CHECK(env["NPS5_PSM_FRAME_DONE"] == "1" && env["NPS5_PSM_CLAMP_DRAWS"] == "1" && env["NPS5_PSM_DELAYED_ANYWAY"] == "0");
	ignored = start({{"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}, {"NPS5_PSM_MESH_SAFE", "1"}, {"NPS5_PSM_GUARD_ON", "0"}, {"NPS5_PSM_TESTS", "1"}});
	PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0"); // not without the guard, in no test either
}

// Everything that playing a title means: a word more or less is a change of what people see.
PSM_TEST(play_words_of_each_title) {
	using Words = std::map<std::string, std::string>;
	const Words everywhere = {
	    {"NPS5_PSM_PLAY", "1"},          {"NPS5_PSM_GUARD_ON", "1"},   {"NPS5_PSM_NATIVE_MESH_INDIRECT", "0"}, {"NPS5_PSM_FAST", "1"},
	    {"NPS5_PSM_LABELS", "auto"},     {"NPS5_PSM_LINK", "1"},       {"NPS5_PSM_BINDLESS", "profile"},       {"NPS5_PSM_LIST", "1"},
	    {"NPS5_PSM_LODSTATS", "1"},      {"NPS5_PSM_FRAME_DONE", "1"}, {"NPS5_PSM_TOUCHED", "1"},              {"KYTY_MACOS_MENUBAR", "1"},
	};
	const Words temporal = {{"NPS5_PSM_FLIP_NOW", "1"}, {"NPS5_PSM_QUERY_BATCH", "1"}, {"NPS5_PSM_QUERY_SKIP", "1"}, {"NPS5_PSM_FLUSH_DRY", "150"},
	                        {"KYTY_METALFX", "temporal"}, {"NPS5_PSM_METALFX_JITTER", "1"}};
	const Words spatial  = {{"NPS5_PSM_FLUSH_DRY", "150"}, {"KYTY_METALFX", "spatial"}, {"KYTY_METALFX_PASS", "67008a703cf06422:input"}, {"KYTY_METALFX_MAX_IN_W", "4096"}};
	const Words virtual_textures = {{"NPS5_PSM_BLOCK_VIEWS", "1"}, {"KYTY_BACK_ADDRESS_BASES", "1"}, {"KYTY_BACK_ADDRESS_BASES_GFX", "1"}};
	const Words heaps = {{"KYTY_DMA_PREFAULT_BASES_KB", "16384"}, {"KYTY_BDA_FAULT_NEIGHBOURS_KB", "4096"}, {"NPS5_PSM_CLEAR_OWN", "1"},
	                     {"NPS5_PSM_NODE_CALL", "1"}, {"NPS5_PSM_BLOCK_VIEWS", "2"}};
	struct Title {
		const char* id;
		Words       own; // (the profile's words, MetalFX's among them, are the launcher's)
	};
	const Title titles[] = {{"PPSA21567", temporal}, {"PPSA01325", spatial}, {"PPSA07631", virtual_textures},
	                        {"PPSA34056", heaps},    {"PPSA19461", {}},      {"PPSA28997", {}}};
	Words      env;
	const auto get = [&](const char* name) -> const char* {
		const auto it = env.find(name);
		return it == env.end() ? nullptr : it->second.c_str();
	};
	const auto set = [&](const char* name, const char* value) { env[name] = value; };
	for (const auto& title: titles) {
		auto want = everywhere;
		want.insert(title.own.begin(), title.own.end());
		want["NPS5_TITLE_ID"] = title.id;
		env                   = {{"NPS5_PSM_PLAY", "1"}, {"NPS5_TITLE_ID", title.id}};
		PSM_CHECK(ApplyPlay(get, set));
		PSM_CHECK(env == want);
		// One word turns MetalFX off, and another scaler that somebody asked for stays.
		for (const char* word: {"off", "spatial"}) {
			want["KYTY_METALFX"] = word;
			env = {{"NPS5_PSM_PLAY", "1"}, {"NPS5_TITLE_ID", title.id}, {"KYTY_METALFX", word}};
			PSM_CHECK(ApplyPlay(get, set));
			PSM_CHECK(env == want);
		}
		// Without the word for playing: nothing of it.
		env = {{"NPS5_TITLE_ID", title.id}};
		PSM_CHECK(!ApplyPlay(get, set) && env.size() == 1);
	}
}

// meshnow K2: mode 4 (the same-frame record) has mode 3's rules: only with NPS5_PSM_MESH_SAFE=1 and the guard, PLAY keeps it
// only then, FRAME_DONE and CLAMP_DRAWS forced, the frame wait never off; ApplySafety refuses it without MESH_SAFE=1.
PSM_TEST(mode4_has_the_safe_form_s_rules) {
	std::map<std::string, std::string> env;
	const auto get = [&](const char* name) -> const char* {
		const auto it = env.find(name);
		return it == env.end() ? nullptr : it->second.c_str();
	};
	const auto set   = [&](const char* name, const char* value) { env[name] = value; };
	const auto start = [&](std::map<std::string, std::string> words) {
		env = std::move(words);
		return Apply(get, set);
	};
	auto ignored = start({{"NPS5_PSM_NATIVE_MESH_INDIRECT", "4"}, {"NPS5_PSM_MESH_SAFE", "1"}, {"NPS5_PSM_FRAME_DONE", "0"}});
	PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "4" && !ignored.mesh && env["NPS5_PSM_FRAME_DONE"] == "1" &&
	          env["NPS5_PSM_CLAMP_DRAWS"] == "1" && env["NPS5_PSM_GUARD_ON"] == "1");
	for (const char* safe: {"0", "2"}) {
		ignored = start({{"NPS5_PSM_NATIVE_MESH_INDIRECT", "4"}, {"NPS5_PSM_MESH_SAFE", safe}});
		PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0" && !env.contains("NPS5_PSM_CLAMP_DRAWS"));
	}
	ignored = start({{"NPS5_PSM_NATIVE_MESH_INDIRECT", "4"}});
	PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0" && ignored.mesh);
	// PLAY keeps it only with both words
	start({{"NPS5_PSM_PLAY", "1"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", "4"}, {"NPS5_PSM_MESH_SAFE", "1"}});
	PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "4" && env["NPS5_PSM_FRAME_DONE"] == "1");
	start({{"NPS5_PSM_PLAY", "1"}, {"NPS5_PSM_NATIVE_MESH_INDIRECT", "4"}});
	PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0");
	// the frame wait cannot be taken out of it (control: mode 0 lets it go)
	const auto waits = [](const char* mode) { return Frames("0", nullptr, mode).done; };
	PSM_CHECK(waits("4") && waits("3") && !waits("0") && !waits(nullptr));
	// the default stays 0, and mode 3's words are as they were
	start({});
	PSM_CHECK(!env.contains("NPS5_PSM_NATIVE_MESH_INDIRECT") || env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0");
	start({{"NPS5_PSM_NATIVE_MESH_INDIRECT", "3"}, {"NPS5_PSM_MESH_SAFE", "1"}});
	PSM_CHECK(env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "3" && env["NPS5_PSM_CLAMP_DRAWS"] == "1");
}

PSM_TEST_MAIN()

// NPS5_PSM_MESH_TURNS: odd windows of 200 presents on, even ones off; without the word always on. =2: the frame-done wait
// stays two presents into the next (even) window.
PSM_TEST(mesh_turn_windows) {
	PSM_CHECK(MeshTurnOn(false, 0) && MeshTurnOn(false, 250));
	PSM_CHECK(!MeshTurnOn(true, 0) && !MeshTurnOn(true, 199));
	PSM_CHECK(MeshTurnOn(true, 200) && MeshTurnOn(true, 399));
	PSM_CHECK(!MeshTurnOn(true, 400));
	PSM_CHECK(MeshTurnOn(true, 7, 0)); // no period: on
	PSM_CHECK(MeshTurnOn(true, 15, 10) && !MeshTurnOn(true, 25, 10));
	PSM_CHECK(FrameDoneTurnOn(false, 0));
	PSM_CHECK(!FrameDoneTurnOn(true, 0) && !FrameDoneTurnOn(true, 1) && !FrameDoneTurnOn(true, 199));
	PSM_CHECK(FrameDoneTurnOn(true, 200) && FrameDoneTurnOn(true, 399));
	PSM_CHECK(FrameDoneTurnOn(true, 400) && FrameDoneTurnOn(true, 401)); // two presents past the window
	PSM_CHECK(!FrameDoneTurnOn(true, 402) && !FrameDoneTurnOn(true, 599));
	for (uint64_t p = 0; p < 2000; p++) { // never a mode-4 present without the wait
		PSM_CHECK(!MeshTurnOn(true, p) || FrameDoneTurnOn(true, p));
	}
}
