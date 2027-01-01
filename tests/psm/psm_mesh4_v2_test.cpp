// psm-flags: -Wno-invalid-offsetof
// Focused unit tests for v2rc3-mesh settings interplay, OFF = UNCHANGED golden defaults,
// playtest 7-word combination with PLAY/ApplyMeshSafe, and Mode 4 MeshSite prove-on-non-empty
// (documenting current empty-record trust behavior + default-off NPS5_PSM_MESH_PROVE_NONZERO=1).
// Pure CPU (builds and runs under tests/psm/run.sh on the full Kyty tree).

#include "graphics/psm/psm_dissolve.h"
#include "graphics/psm/psm_draw_util.h"
#include "graphics/psm/psm_mesh_bypass.h"
#include "graphics/psm/psm_mesh_dissolve.h"
#include "graphics/psm/psm_records.h"
#include "graphics/psm/psm_settings.h"
#include "psm_test.h"

#include <cstdint>
#include <map>
#include <string>

namespace Libs::Graphics::Psm {
void Unsupported(const char*) {}
} // namespace Libs::Graphics::Psm

using namespace Libs::Graphics::Psm;

namespace {

using Words = std::map<std::string, std::string>;

struct EnvHarness {
	Words env;
	const char* Get(const char* name) const {
		const auto it = env.find(name);
		return it == env.end() ? nullptr : it->second.c_str();
	}
	void Set(const char* name, const char* value) { env[name] = value; }
	Settings::Ignored Apply(Words words) {
		env = std::move(words);
		return Settings::Apply([this](const char* n) { return Get(n); },
		                       [this](const char* n, const char* v) { Set(n, v); });
	}
	bool ApplyPlay(Words words) {
		env = std::move(words);
		return Settings::ApplyPlay([this](const char* n) { return Get(n); },
		                           [this](const char* n, const char* v) { Set(n, v); });
	}
	void ApplyMeshSafe(Words words) {
		env = std::move(words);
		Settings::ApplyMeshSafe([this](const char* n) { return Get(n); },
		                        [this](const char* n, const char* v) { Set(n, v); });
	}
};

constexpr uint64_t kMs   = 1'000'000;
constexpr uint64_t kIdle = 2000 * kMs;

constexpr uint32_t kEmptyRecord[10]   = {0, 0, 1, 0, 0, 0, 0, 0, 0, 0};
constexpr uint32_t kNonZeroRecord[10] = {2, 16, 1, 0, 48, 0, 0, 2, 0x1000, 5};

} // namespace

// 1. OFF = UNCHANGED: settings and Mode 4 draw-path decisions with every migrated env word unset.
PSM_TEST(off_settings_and_mode4_defaults_golden) {
	EnvHarness h;

	// Empty env: only NPS5_PSM_GUARD_ON=1 is set; no mesh/dissolve/frame-done/clamp words added.
	auto ignored = h.Apply({});
	PSM_CHECK(!ignored.guard && !ignored.mesh);
	PSM_CHECK(h.env == (Words {{"NPS5_PSM_GUARD_ON", "1"}}));
	PSM_CHECK(!h.env.contains("NPS5_PSM_NATIVE_MESH_INDIRECT"));
	PSM_CHECK(!h.env.contains("NPS5_PSM_FRAME_DONE"));
	PSM_CHECK(!h.env.contains("NPS5_PSM_CLAMP_DRAWS"));
	PSM_CHECK(!h.env.contains("NPS5_PSM_DELAYED_ANYWAY"));

	// Explicit default INDIRECT=0 is unchanged and not flagged as ignored.
	ignored = h.Apply({{"NPS5_PSM_NATIVE_MESH_INDIRECT", "0"}});
	PSM_CHECK(!ignored.guard && !ignored.mesh);
	PSM_CHECK(h.env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0");
	PSM_CHECK(!h.env.contains("NPS5_PSM_CLAMP_DRAWS"));

	// ApplyMeshSafe / MeshSafeAsked with empty env are pure no-ops.
	h.ApplyMeshSafe({});
	PSM_CHECK(h.env.empty());
	PSM_CHECK(!Settings::MeshSafeAsked([&](const char* n) { return h.Get(n); }));

	// PLAY=1 on ASTRO BOT (PPSA21567) with all new words unset keeps INDIRECT=0 and adds no clamp/dissolve words.
	PSM_CHECK(h.ApplyPlay({{"NPS5_PSM_PLAY", "1"}, {"NPS5_TITLE_ID", "PPSA21567"}}));
	PSM_CHECK(h.env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0");
	PSM_CHECK(h.env["NPS5_PSM_GUARD_ON"] == "1");
	PSM_CHECK(h.env["NPS5_PSM_FRAME_DONE"] == "1");
	PSM_CHECK(h.env["NPS5_PSM_FLIP_NOW"] == "1");
	PSM_CHECK(!h.env.contains("NPS5_PSM_CLAMP_DRAWS"));
	PSM_CHECK(!h.env.contains("NPS5_PSM_MESH_SAFE"));
	PSM_CHECK(!h.env.contains("NPS5_PSM_DISSOLVE_STRIDE"));

	// Golden defaults for Frames and DissolveMs.
	const auto fw = Settings::Frames(nullptr, nullptr, nullptr);
	PSM_CHECK(!fw.done && !fw.flip_now);
	const auto fw0 = Settings::Frames(nullptr, nullptr, "0");
	PSM_CHECK(!fw0.done && !fw0.flip_now);
	PSM_CHECK(Settings::DissolveMs(nullptr, nullptr) == 0.0);

	// Golden defaults for Mode 4 proving words and eligibility refusal precedence.
	PSM_EQ(MeshProveDraws(nullptr), 3u);
	PSM_CHECK(!MeshProveNonZero(nullptr));
	PSM_CHECK(MeshEligible(1, 0, 0, false, true, 900) == MeshRefusal::None);
	PSM_CHECK(MeshEligible(1, 0, 0, false, false, 0) == MeshRefusal::None);
	// Precedence: Count > Split > Restart > NoSize.
	PSM_CHECK(MeshEligible(2, 0x100, 4, true, true, 0) == MeshRefusal::Count);
	PSM_CHECK(MeshEligible(1, 0x100, 4, true, true, 0) == MeshRefusal::Count);
	PSM_CHECK(MeshEligible(1, 0, 4, true, true, 0) == MeshRefusal::Split);
	PSM_CHECK(MeshEligible(1, 0, 0, true, true, 0) == MeshRefusal::Restart);
	PSM_CHECK(MeshEligible(1, 0, 0, false, true, 0) == MeshRefusal::NoSize);

	// Golden defaults for SteadyRecord and DirectMeshDraw.
	PSM_CHECK(SteadyRecord(kEmptyRecord, nullptr) == StaleRecord::Nothing);
	PSM_CHECK(SteadyRecord(kEmptyRecord, kEmptyRecord) == StaleRecord::Nothing);
	PSM_CHECK(SteadyRecord(kNonZeroRecord, nullptr) == StaleRecord::Cpu);
	PSM_CHECK(SteadyRecord(kNonZeroRecord, kNonZeroRecord) == StaleRecord::Draw);

	DrawArgs indirect, direct;
	indirect.kind       = DrawArgs::Kind::IndexedIndirect;
	indirect.index_type = 0;
	PSM_CHECK(!DirectMeshDraw(kEmptyRecord, indirect, direct));
	PSM_CHECK(DirectMeshDraw(kNonZeroRecord, indirect, direct));
	PSM_CHECK(direct.kind == DrawArgs::Kind::Indexed);
	PSM_EQ(direct.index_count, 48u);
	PSM_EQ(direct.instance_count, 16u);
	PSM_EQ(direct.index_addr, 0x500001000ull);
	PSM_CHECK(direct.offsets_from_args);
}

// 2. COMBINATION: all 7 playtest words on together + PLAY / PPSA21567 / ApplyMeshSafe interplay.
PSM_TEST(playtest_combo_settings_interplay) {
	const Words playtest_words = {
	    {"NPS5_PSM_NATIVE_MESH_INDIRECT", "4"},
	    {"NPS5_PSM_MESH_SAFE", "1"},
	    {"NPS5_PSM_MESH_PROVE", "3"},
	    {"NPS5_PSM_MESH_BYPASS", "2"},
	    {"NPS5_PSM_DISSOLVE_STRIDE", "4"},
	    {"NPS5_PSM_DISSOLVE_ALWAYS", "1"},
	    {"NPS5_PSM_DISSOLVE_TAIL", "1"},
	};

	EnvHarness h;

	// (a) Playtest words without PLAY, trying to disable FRAME_DONE / enable DELAYED_ANYWAY:
	// ApplyMeshSafe forces FRAME_DONE=1, CLAMP_DRAWS=1, DELAYED_ANYWAY=0, and keeps INDIRECT=4.
	{
		Words w                    = playtest_words;
		w["NPS5_PSM_FRAME_DONE"]    = "0";
		w["NPS5_PSM_DELAYED_ANYWAY"] = "1";
		const auto ignored         = h.Apply(w);
		PSM_CHECK(!ignored.guard && !ignored.mesh);
		PSM_CHECK(h.env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "4");
		PSM_CHECK(h.env["NPS5_PSM_GUARD_ON"] == "1");
		PSM_CHECK(h.env["NPS5_PSM_FRAME_DONE"] == "1");
		PSM_CHECK(h.env["NPS5_PSM_CLAMP_DRAWS"] == "1");
		PSM_CHECK(h.env["NPS5_PSM_DELAYED_ANYWAY"] == "0");
		// All dissolve/bypass/prove words survive untouched.
		PSM_CHECK(h.env["NPS5_PSM_MESH_PROVE"] == "3");
		PSM_CHECK(h.env["NPS5_PSM_MESH_BYPASS"] == "2");
		PSM_CHECK(h.env["NPS5_PSM_DISSOLVE_STRIDE"] == "4");
		PSM_CHECK(h.env["NPS5_PSM_DISSOLVE_ALWAYS"] == "1");
		PSM_CHECK(h.env["NPS5_PSM_DISSOLVE_TAIL"] == "1");
	}

	// (b) Playtest words WITH NPS5_PSM_PLAY=1 and NPS5_TITLE_ID=PPSA21567 (ASTRO BOT):
	// MeshSafeAsked is true -> ApplyPlay keeps INDIRECT=4; ApplyMeshSafe forces safety guards;
	// ApplyPlay + ApplyFast populate ASTRO + Fast words without clobbering any playtest word.
	{
		Words w                    = playtest_words;
		w["NPS5_PSM_PLAY"]         = "1";
		w["NPS5_TITLE_ID"]         = "PPSA21567";
		w["NPS5_PSM_FRAME_DONE"]   = "0";
		const auto ignored         = h.Apply(w);
		PSM_CHECK(!ignored.guard && !ignored.mesh);
		PSM_CHECK(h.env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "4");
		PSM_CHECK(h.env["NPS5_PSM_MESH_SAFE"] == "1");
		PSM_CHECK(h.env["NPS5_PSM_GUARD_ON"] == "1");
		PSM_CHECK(h.env["NPS5_PSM_FRAME_DONE"] == "1");
		PSM_CHECK(h.env["NPS5_PSM_CLAMP_DRAWS"] == "1");
		PSM_CHECK(h.env["NPS5_PSM_DELAYED_ANYWAY"] == "0");
		PSM_CHECK(h.env["NPS5_PSM_FAST"] == "1");
		PSM_CHECK(h.env["NPS5_PSM_FLIP_NOW"] == "1");
		PSM_CHECK(h.env["NPS5_PSM_QUERY_BATCH"] == "1");
		PSM_CHECK(h.env["NPS5_PSM_QUERY_SKIP"] == "1");
		PSM_CHECK(h.env["NPS5_PSM_FLUSH_DRY"] == "150");
		PSM_CHECK(h.env["KYTY_METALFX"] == "temporal");
		PSM_CHECK(h.env["NPS5_PSM_METALFX_JITTER"] == "1");
		PSM_CHECK(h.env["NPS5_PSM_THREADS"] == "2");
		PSM_CHECK(h.env["NPS5_PSM_MESH_RESTART"] == "1");

		// Parsed runtime options from the post-Apply environment match the playtest contract.
		const auto fw = Settings::Frames("0", h.Get("NPS5_PSM_FLIP_NOW"), h.Get("NPS5_PSM_NATIVE_MESH_INDIRECT"));
		PSM_CHECK(fw.done && fw.flip_now);
		PSM_EQ(MeshProveDraws(h.Get("NPS5_PSM_MESH_PROVE")), 3u);
		PSM_CHECK(!MeshProveNonZero(h.Get("NPS5_PSM_MESH_PROVE_NONZERO")));
		PSM_CHECK(ParseMeshBypass(h.Get("NPS5_PSM_MESH_BYPASS")) == MeshBypassMode::Demand);
		const auto opt = Dissolve::Select(
		    h.Get("NPS5_PSM_DISSOLVE"), h.Get("NPS5_PSM_DISSOLVE_LOWRES"), h.Get("NPS5_PSM_DISSOLVE_MS"),
		    h.Get("NPS5_PSM_DISSOLVE_STRIDE"), h.Get("NPS5_PSM_DISSOLVE_SKIP"), h.Get("NPS5_PSM_DISSOLVE_PASSES"),
		    h.Get("NPS5_PSM_DISSOLVE_ALWAYS"), h.Get("NPS5_PSM_DISSOLVE_TAIL"),
		    h.Get("NPS5_PSM_DISSOLVE_TAIL_BUDGET"));
		PSM_CHECK(opt.ms == 12.0 && opt.divisor == 0u && opt.stride == 4u && opt.skip == 1u && opt.passes == 2u &&
		          opt.always && opt.tail_budget == 3000u);
	}

	// (c) Removing MESH_SAFE=1 (or setting 0 or 2) with PLAY=1 forces INDIRECT=0 and skips CLAMP_DRAWS.
	for (const char* bad_safe: {"", "0", "2"}) {
		Words w               = playtest_words;
		w["NPS5_PSM_PLAY"]    = "1";
		w["NPS5_TITLE_ID"]    = "PPSA21567";
		w["NPS5_PSM_MESH_SAFE"] = bad_safe;
		(void)h.Apply(w);
		PSM_CHECK(h.env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0");
		PSM_CHECK(!h.env.contains("NPS5_PSM_CLAMP_DRAWS"));
	}

	// (d) Even under NPS5_PSM_TESTS=1, GUARD_ON=0 forces INDIRECT=0 in ApplyMeshSafe.
	{
		Words w                = playtest_words;
		w["NPS5_PSM_TESTS"]    = "1";
		w["NPS5_PSM_GUARD_ON"] = "0";
		(void)h.Apply(w);
		PSM_CHECK(h.env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0");
		PSM_CHECK(!h.env.contains("NPS5_PSM_CLAMP_DRAWS"));
	}
}

// 3a. MESH PROVE ON EMPTY RECORDS (default behavior documentation):
// With NPS5_PSM_MESH_PROVE_NONZERO unset (default off), a site becomes Trusted after 3 equal compares
// even if every compared record was empty (0 == 0).
PSM_TEST(mesh_prove_empty_records_default_behavior) {
	PSM_CHECK(!MeshRecordNonZero(kEmptyRecord));
	PSM_CHECK(MeshRecordNonZero(kNonZeroRecord));
	PSM_CHECK(!MeshProveNonZero(nullptr));

	MeshSite site;
	uint64_t now = 1 * kMs;
	for (int f = 0; f < 3; ++f, now += 16 * kMs) {
		uint32_t   gen  = 0;
		const auto path = site.Draw(42, 0, now, kIdle, 3, &gen);
		PSM_CHECK(path == MeshPath::Prove);
		// All 3 compares are empty (0 == 0); default require_nonzero == false still trusts the site.
		PSM_CHECK(!site.Result(gen, true, 3, MeshRecordNonZero(kEmptyRecord), false));
	}
	PSM_CHECK(site.state == MeshSite::State::Trusted);
	PSM_CHECK(!site.nonzero_proved);
	PSM_CHECK(site.Draw(42, 0, now, kIdle, 3) == MeshPath::Gpu);
}

// 3b. MESH PROVE ON NON-EMPTY RECORDS (default-off-safe improvement: NPS5_PSM_MESH_PROVE_NONZERO=1):
// Requires at least one non-empty equal compare before transitioning to Trusted.
PSM_TEST(mesh_prove_nonzero_opt_in) {
	// Env parsing: strictly "1" enables; unset/empty/0/malformed all stay off.
	PSM_CHECK(MeshProveNonZero("1"));
	const char* const off_words[] = {nullptr, "", "0", "2", "-1", "true", "yes", "1x", " 1", "1 ", "01"};
	for (const char* w: off_words) {
		PSM_CHECK(!MeshProveNonZero(w));
	}

	// MeshRecordNonZero rejects any zero in groups (out[0]), instances (out[1]), or count (out[4]).
	const uint32_t no_groups[10]    = {0, 16, 1, 0, 48, 0, 0, 2, 0x1000, 5};
	const uint32_t no_instances[10] = {2, 0, 1, 0, 48, 0, 0, 2, 0x1000, 5};
	const uint32_t no_count[10]     = {2, 16, 1, 0, 0, 0, 0, 2, 0x1000, 5};
	PSM_CHECK(!MeshRecordNonZero(no_groups));
	PSM_CHECK(!MeshRecordNonZero(no_instances));
	PSM_CHECK(!MeshRecordNonZero(no_count));
	PSM_CHECK(MeshRecordNonZero(kNonZeroRecord));

	// Case 1: 20 empty equal compares never trust the site; then 1 non-zero equal compare trusts it immediately.
	{
		MeshSite site;
		uint64_t now = 1 * kMs;
		uint32_t gen = 0;
		for (int f = 0; f < 20; ++f, now += 16 * kMs) {
			PSM_CHECK(site.Draw(7, 0, now, kIdle, 3, &gen) == MeshPath::Prove);
			PSM_CHECK(!site.Result(gen, true, 3, false, true));
			PSM_CHECK(site.state == MeshSite::State::Proving);
		}
		PSM_CHECK(!site.nonzero_proved);
		PSM_CHECK(site.Draw(7, 0, now, kIdle, 3, &gen) == MeshPath::Prove);
		PSM_CHECK(!site.Result(gen, true, 3, true, true));
		PSM_CHECK(site.state == MeshSite::State::Trusted);
		PSM_CHECK(site.nonzero_proved);
		PSM_CHECK(site.Draw(7, 0, now + 16 * kMs, kIdle, 3) == MeshPath::Gpu);
	}

	// Case 2: 5 empty equal compares, then the first non-zero record DIFFERS -> immediately Refused
	// (would have silently run wrong on GPU without NPS5_PSM_MESH_PROVE_NONZERO=1).
	{
		MeshSite site;
		uint64_t now = 1 * kMs;
		uint32_t gen = 0;
		for (int f = 0; f < 5; ++f, now += 16 * kMs) {
			PSM_CHECK(site.Draw(7, 0, now, kIdle, 3, &gen) == MeshPath::Prove);
			PSM_CHECK(!site.Result(gen, true, 3, false, true));
		}
		PSM_CHECK(site.Draw(7, 0, now, kIdle, 3, &gen) == MeshPath::Prove);
		PSM_CHECK(site.Result(gen, false, 3, true, true)); // returns true: went Refused
		PSM_CHECK(site.state == MeshSite::State::Refused);
		PSM_CHECK(site.Draw(7, 0, now + 16 * kMs, kIdle, 3) == MeshPath::Cpu);
	}

	// Case 3: Non-zero equal on compare #1, empty equal on #2 and #3 -> still requires all 3 compares,
	// trusts on compare #3.
	{
		MeshSite site;
		uint64_t now = 1 * kMs;
		uint32_t gen = 0;
		PSM_CHECK(site.Draw(7, 0, now, kIdle, 3, &gen) == MeshPath::Prove);
		PSM_CHECK(!site.Result(gen, true, 3, true, true));
		PSM_CHECK(site.state == MeshSite::State::Proving && site.nonzero_proved);

		now += 16 * kMs;
		PSM_CHECK(site.Draw(7, 0, now, kIdle, 3, &gen) == MeshPath::Prove);
		PSM_CHECK(!site.Result(gen, true, 3, false, true));
		PSM_CHECK(site.state == MeshSite::State::Proving);

		now += 16 * kMs;
		PSM_CHECK(site.Draw(7, 0, now, kIdle, 3, &gen) == MeshPath::Prove);
		PSM_CHECK(!site.Result(gen, true, 3, false, true));
		PSM_CHECK(site.state == MeshSite::State::Trusted);
	}

	// Case 4: Input change, writer change, and 2s idle timeout all reset nonzero_proved,
	// and stale generation non-zero results are ignored.
	{
		MeshSite site;
		uint32_t gen = 0;
		for (int f = 0; f < 3; ++f) {
			(void)site.Draw(7, 1, uint64_t(f + 1) * kMs, kIdle, 3, &gen);
			site.Result(gen, true, 3, true, true);
		}
		PSM_CHECK(site.state == MeshSite::State::Trusted);

		// Input change resets nonzero_proved.
		const uint32_t old_gen = gen;
		PSM_CHECK(site.Draw(8, 1, 10 * kMs, kIdle, 3, &gen) == MeshPath::Prove);
		PSM_CHECK(!site.nonzero_proved && gen != old_gen);
		// Stale generation non-zero result must NOT set nonzero_proved.
		PSM_CHECK(!site.Result(old_gen, true, 3, true, true));
		PSM_CHECK(!site.nonzero_proved);
		// 3 empty compares in new generation stay Proving.
		for (int f = 0; f < 3; ++f) {
			(void)site.Draw(8, 1, uint64_t(11 + f) * kMs, kIdle, 3, &gen);
			site.Result(gen, true, 3, false, true);
		}
		PSM_CHECK(site.state == MeshSite::State::Proving);
		// Non-zero compare trusts it, then idle timeout resets nonzero_proved again.
		site.Result(gen, true, 3, true, true);
		PSM_CHECK(site.state == MeshSite::State::Trusted);
		PSM_CHECK(site.Draw(8, 1, 15 * kMs + kIdle, kIdle, 3, &gen) == MeshPath::Prove);
		PSM_CHECK(!site.nonzero_proved);
	}

	// Case 5: prove==0 still trusts immediately; prove==MeshProveAll stays Proving even after non-zero matches;
	// proved saturates at UINT32_MAX without wrapping.
	{
		MeshSite immediate;
		PSM_CHECK(immediate.Draw(7, 0, kMs, kIdle, 0) == MeshPath::Gpu);

		MeshSite watch;
		uint32_t gen = 0;
		for (int f = 0; f < 10; ++f) {
			PSM_CHECK(watch.Draw(7, 0, uint64_t(f + 1) * kMs, kIdle, MeshProveAll, &gen) == MeshPath::Prove);
			watch.Result(gen, true, MeshProveAll, true, true);
		}
		PSM_CHECK(watch.state == MeshSite::State::Proving);

		MeshSite sat;
		(void)sat.Draw(7, 0, kMs, kIdle, 3, &gen);
		sat.proved = UINT32_MAX;
		sat.Result(gen, true, 3, false, true);
		PSM_EQ(sat.proved, UINT32_MAX);
		PSM_CHECK(sat.state == MeshSite::State::Proving);
		sat.Result(gen, true, 3, true, true);
		PSM_CHECK(sat.state == MeshSite::State::Trusted);
	}
}

// 4. Edge cases: malformed env values for Settings and Mode 4 proving.
PSM_TEST(edge_settings_and_mode4_malformed_env) {
	// MeshProveDraws malformed and boundary inputs.
	PSM_EQ(MeshProveDraws("0"), 0u);
	PSM_EQ(MeshProveDraws("1"), 1u);
	PSM_EQ(MeshProveDraws("60"), 60u);
	PSM_EQ(MeshProveDraws("all"), MeshProveAll);
	const char* const bad_prove[] = {nullptr, "", "-1", "61", "99999999999999999999", "3x", "0x3", "all ", "ALL", "junk"};
	for (const char* w: bad_prove) {
		PSM_EQ(MeshProveDraws(w), 3u);
	}

	// Malformed INDIRECT / MESH_SAFE values never accidentally activate mode 3/4 guards or crash.
	EnvHarness h;
	for (const char* bad_ind: {"", "abc", "-1", "5", "99", "99999999999999999999"}) {
		const auto ignored = h.Apply({{"NPS5_PSM_NATIVE_MESH_INDIRECT", bad_ind}, {"NPS5_PSM_MESH_SAFE", "1"}});
		PSM_CHECK(!ignored.mesh);
		PSM_CHECK(!h.env.contains("NPS5_PSM_CLAMP_DRAWS"));
		PSM_CHECK(!Settings::Frames("0", nullptr, bad_ind).done);
	}
	for (const char* bad_safe: {"", "abc", "-1", "3", "99"}) {
		const auto ignored = h.Apply({{"NPS5_PSM_NATIVE_MESH_INDIRECT", "4"}, {"NPS5_PSM_MESH_SAFE", bad_safe}});
		PSM_CHECK(ignored.mesh);
		PSM_CHECK(h.env["NPS5_PSM_NATIVE_MESH_INDIRECT"] == "0");
		PSM_CHECK(!h.env.contains("NPS5_PSM_CLAMP_DRAWS"));
	}
}

PSM_TEST_MAIN()
