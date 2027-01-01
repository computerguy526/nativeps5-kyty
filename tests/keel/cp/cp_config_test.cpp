// SPDX-License-Identifier: GPL-2.0-only
// Config defaults and the live-profile words (design 1.2 as measured by the M0 census). Owner: lead.
#include "../check.h"
#include "keel/cp.h"

#include <cstring>

extern "C" int keel_cp_report(char* out, int size); // the conformance host's door (cp.cpp)

namespace {
struct Kv { const char* k; const char* v; };
const Kv* g_env = nullptr; size_t g_n = 0;
const char* Get(const char* n) { for (size_t i = 0; i < g_n; i++) if (!std::strcmp(g_env[i].k, n)) return g_env[i].v; return nullptr; }
Keel::Cp::Config With(const Kv* kv, size_t n) { g_env = kv; g_n = n; return Keel::Cp::ConfigFromGetter(Get); }
}

int main() {
	using namespace Keel::Cp;
	{ Config c = With(nullptr, 0); // nothing set
		CHECK(c.mode == Mode::Kyty); CHECK(!c.wake_parity); CHECK(!c.fence_trip);
		CHECK(!c.decision_memory); // 0 in every live profile (labels' finding); only the wait journal is live
		CHECK(c.wait_journal); CHECK(c.label_split); CHECK_EQ(c.eop_flush_batch, 64u);
		CHECK(!c.cp_seq_prefetch); CHECK(!c.bad_packet_exit); CHECK_EQ(c.bad_max, 16u); CHECK(c.dump_bad_dir == nullptr);
		CHECK(!c.draw_stage); CHECK(!c.flush_ask); CHECK(!c.slice_drain); CHECK(c.frame_tick); } // KEEL_CP_DRAW_STAGE, KEEL_CP_FLUSH_ASK, KEEL_CP_SLICE_DRAIN: off unless asked for; KEEL_CP_FRAME_TICK: on (a bug fix)
	{ static const Kv kv[] = {{"KEEL_CP_WAKE_PARITY", "1"}};
		Config c = With(kv, 1);
		CHECK(c.wake_parity); CHECK(c.mode == Mode::Kyty);
		CHECK(!c.wait_now); CHECK(!c.draw_stage); CHECK(!c.flush_ask); CHECK(!c.slice_drain);
		CHECK(c.frame_tick); CHECK(c.wait_journal); CHECK(c.label_split); CHECK(!c.stats); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_FRAME_TICK", "0"}}; Config c = With(kv, 2); CHECK(!c.frame_tick); CHECK(!c.stats); CHECK_EQ(c.stats_every, 100u); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_STATS", "1"}}; Config c = With(kv, 2); CHECK(c.stats); CHECK_EQ(c.stats_every, 100u); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_STATS", "0"}}; Config c = With(kv, 2); CHECK(!c.stats); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_SLICE_DRAIN", "1"}}; Config c = With(kv, 2); CHECK(c.slice_drain); CHECK(!c.flush_ask); CHECK(!c.draw_stage); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_SLICE_DRAIN", "0"}}; Config c = With(kv, 2); CHECK(!c.slice_drain); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}}; Config c = With(kv, 1); CHECK(c.flip_hooks); } // KEEL_CP_FLIP_HOOKS: a bug fix, on by default
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_FLIP_HOOKS", "0"}}; Config c = With(kv, 2); CHECK(!c.flip_hooks); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}}; Config c = With(kv, 1); CHECK(c.host_threads); } // KEEL_CP_HOST_THREADS: a bug fix, on by default
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_HOST_THREADS", "0"}}; Config c = With(kv, 2); CHECK(!c.host_threads); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}}; Config c = With(kv, 1); CHECK(c.indirect_threads && !c.bundle_compact && c.pred_clean && c.stream_labels && !c.labels_auto && !c.label_reset); } // KEEL_CP_INDIRECT_THREADS: a bug fix, on by default; KYTY_BUNDLE_COMPACT: the profile's word
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_INDIRECT_THREADS", "0"}, {"KYTY_BUNDLE_COMPACT", "1"}, {"KEEL_CP_PRED_CLEAN", "0"}}; Config c = With(kv, 4); CHECK(!c.indirect_threads && c.bundle_compact && !c.pred_clean); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_STREAM_LABELS", "0"}, {"NPS5_PSM_LABELS", "auto"}, {"NPS5_PSM_LABEL_RESET", "1"}}; Config c = With(kv, 4); CHECK(!c.stream_labels && c.labels_auto && c.label_reset); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"NPS5_PSM_LABELS", "split"}}; Config c = With(kv, 2); CHECK(c.stream_labels && !c.labels_auto); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}}; Config c = With(kv, 1); CHECK(!c.wait_now); } // KEEL_CP_WAIT_NOW: off unless asked for
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_WAIT_NOW", "1"}}; Config c = With(kv, 2); CHECK(c.wait_now); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}}; Config c = With(kv, 1); CHECK(c.wake_parity); CHECK(!c.fence_trip); } // KEEL_CP_WAKE_PARITY: on by default under the Keel CP (H4); KEEL_CP_FENCE_TRIP: off
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_WAKE_PARITY", "0"}}; Config c = With(kv, 2); CHECK(!c.wake_parity); } // the off switch
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_WAKE_PARITY", "off"}}; Config c = With(kv, 2); CHECK(!c.wake_parity); }
	{ static const Kv kv[] = {{"KEEL_CP", "2"}}; Config c = With(kv, 1); CHECK(c.mode == Mode::Shadow); CHECK(!c.wake_parity); } // shadow runs no Keel scheduler: unchanged
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_FENCE_TRIP", "1"}}; Config c = With(kv, 2); CHECK(c.fence_trip); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_FENCE_TRIP", "0"}}; Config c = With(kv, 2); CHECK(!c.fence_trip); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_WAKE_PARITY", "1"}}; Config c = With(kv, 2); CHECK(c.wake_parity); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_FRAME_TICK", "1"}}; Config c = With(kv, 2); CHECK(c.frame_tick); CHECK(!c.flush_ask); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}}; Config c = With(kv, 1); CHECK(c.frame_tick); } // KEEL_CP_FRAME_TICK: on whenever keel_cp runs (USER 12-13)
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_FRAME_TICK", "0"}}; Config c = With(kv, 2); CHECK(!c.frame_tick); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_FRAME_TICK", "off"}}; Config c = With(kv, 2); CHECK(!c.frame_tick); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_FLUSH_ASK", "1"}}; Config c = With(kv, 2); CHECK(c.flush_ask); CHECK(!c.draw_stage); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_DRAW_STAGE", "1"}}; Config c = With(kv, 2); CHECK(c.draw_stage); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_DRAW_STAGE", "0"}}; Config c = With(kv, 2); CHECK(!c.draw_stage); }
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KYTY_PREDICATION_NO_DRAIN", "2"}, {"KYTY_GDS_EOP_MODE", "defer"}, {"KYTY_CP_SEQ_PREFETCH", "1"},
	                          {"KEEL_CP_BAD_PACKET", "exit"}, {"KEEL_CP_BAD_MAX", "3"}, {"KYTY_LOD_STATS_MODE", "gpu"}, {"KYTY_CP_DECISION_MEMORY", "1"}};
		Config c = With(kv, 8);
		CHECK(c.mode == Mode::Keel); CHECK_EQ(c.predication_no_drain, 2u); CHECK_EQ(c.gds_eop_mode, 1u); CHECK_EQ(c.lod_stats_mode, 1u);
		CHECK(!c.cp_seq_prefetch); // retired: prefetch is inert under psm, never turned on
		CHECK(c.bad_packet_exit); CHECK_EQ(c.bad_max, 3u); CHECK(c.decision_memory); }
	{ static const Kv kv[] = {{"KEEL_CP", "2"}, {"KYTY_LABEL_MODE", "off"}}; Config c = With(kv, 2); CHECK(c.mode == Mode::Shadow); CHECK(!c.label_split); }
	{ char b[64]; std::memset(b, 'x', sizeof b); // the harness door: no CP started -> "running=0", return 0; never writes past `size`
		CHECK_EQ(keel_cp_report(b, 64), 0); CHECK(std::strcmp(b, "running=0") == 0);
		char t[4]; std::memset(t, 'x', sizeof t); CHECK_EQ(keel_cp_report(t, 4), 0); CHECK(t[3] == 0); // truncated, terminated
		CHECK_EQ(keel_cp_report(nullptr, 8), 0); CHECK_EQ(keel_cp_report(b, 0), 0); }
	// keelreview 12-13: "off" (any case) turns a word off; on/1/yes stay on; KYTY_LOD_STATS_MODE unset = gpu as Kyty, "zero" = 0
	{ static const Kv kv[] = {{"KEEL_CP", "1"}, {"KEEL_CP_FLIP_HOOKS", "off"}, {"KEEL_CP_PRED_CLEAN", "OFF"}, {"KYTY_CP_WAIT_JOURNAL", "Off"}, {"KEEL_CP_DRAW_STAGE", "on"}, {"KEEL_CP_FLUSH_ASK", "yes"}};
		Config c = With(kv, 6); CHECK(!c.flip_hooks); CHECK(!c.pred_clean); CHECK(!c.wait_journal); CHECK(c.draw_stage); CHECK(c.flush_ask); }
	{ Config c = With(nullptr, 0); CHECK_EQ(c.lod_stats_mode, 1u); CHECK_EQ(Config {}.lod_stats_mode, 1u); } // the struct default agrees with the parser
	{ static const Kv kv[] = {{"KYTY_LOD_STATS_MODE", "zero"}}; Config c = With(kv, 1); CHECK_EQ(c.lod_stats_mode, 0u); }
	return Finish("cp_config_test");
}
