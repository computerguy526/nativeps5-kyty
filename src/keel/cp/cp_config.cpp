// SPDX-License-Identifier: GPL-2.0-only
// keel_cp configuration: every word of design 1.2 as a typed field. Owner: lead.
#include "keel/cp.h"

#include <cstdlib>
#include <cstring>

namespace Keel::Cp {
namespace {
uint32_t U(const char* (*get)(const char*), const char* n, uint32_t def) {
	const char* v = get(n);
	return (v != nullptr && *v != 0) ? static_cast<uint32_t>(std::strtoul(v, nullptr, 0)) : def;
}
bool B(const char* (*get)(const char*), const char* n, bool def) {
	const char* v = get(n);
	if (v == nullptr || *v == 0) return def;
	// Off: 0, n/no, f/false, off (any case). "off" used to read as on (only the first letter was looked at).
	if (v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F') return false;
	if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
	return true;
}
const char* GetEnv(const char* n) { return std::getenv(n); }
} // namespace

Config ConfigFromGetter(const char* (*get)(const char*)) noexcept {
	Config c;
	const char* m = get("KEEL_CP");
	c.mode        = m == nullptr ? Mode::Kyty : (m[0] == '1' ? Mode::Keel : (m[0] == '2' ? Mode::Shadow : Mode::Kyty));
	c.cp_seq              = B(get, "KYTY_CP_SEQ", c.cp_seq);
	c.cp_seq_prefetch     = false; // retired under psm: never acts (needs the draw-prep engine)
	c.seq_ring_kb         = U(get, "KYTY_CP_SEQ_RING_KB", c.seq_ring_kb);
	c.seq_snapshots       = U(get, "KYTY_CP_SEQ_SNAPSHOTS", c.seq_snapshots);
	c.seq_spin_us         = U(get, "KYTY_CP_SEQ_SPIN_US", c.seq_spin_us);
	c.seq_wake            = U(get, "KYTY_CP_SEQ_WAKE", c.seq_wake);
	const char* lm        = get("KYTY_LABEL_MODE");
	c.label_split         = lm == nullptr || std::strcmp(lm, "split") == 0;
	c.split_flips         = B(get, "KYTY_LABEL_SPLIT_FLIPS", c.split_flips);
	c.split_write_data    = B(get, "KYTY_LABEL_SPLIT_WRITE_DATA", c.split_write_data);
	c.wait_journal        = B(get, "KYTY_CP_WAIT_JOURNAL", c.wait_journal);
	c.decision_memory     = B(get, "KYTY_CP_DECISION_MEMORY", c.decision_memory);
	c.eop_flush_batch     = U(get, "KYTY_EOP_FLUSH_BATCH", c.eop_flush_batch);
	c.frame_fence         = B(get, "KYTY_FRAME_FENCE", c.frame_fence);
	c.frame_done          = B(get, "NPS5_PSM_FRAME_DONE", c.frame_done);
	c.agc_done_mode       = U(get, "KYTY_AGC_DONE_MODE", c.agc_done_mode);
	c.run_on              = B(get, "NPS5_PSM_RUN_ON", c.run_on);
	c.flush_hold          = U(get, "NPS5_PSM_FLUSH_HOLD", c.flush_hold);
	c.flush_dry           = B(get, "NPS5_PSM_FLUSH_DRY", c.flush_dry);
	c.lazy_submit         = B(get, "NPS5_PSM_LAZY_SUBMIT", c.lazy_submit);
	c.lead_max_ms         = U(get, "KYTY_CP_LEAD_MAX_MS", c.lead_max_ms);
	c.predication_no_drain = U(get, "KYTY_PREDICATION_NO_DRAIN", c.predication_no_drain);
	const char* gds       = get("KYTY_GDS_EOP_MODE");
	c.gds_eop_mode        = gds != nullptr && std::strcmp(gds, "defer") == 0 ? 1u : 0u;
	const char* lod       = get("KYTY_LOD_STATS_MODE");
	c.lod_stats_mode      = lod == nullptr || *lod == 0 || std::strcmp(lod, "gpu") == 0 ? 1u : 0u; // Kyty LodStatsCounter::Enabled: unset = gpu
	c.indirect_gpu_args   = B(get, "KYTY_INDIRECT_GPU_ARGS", c.indirect_gpu_args);
	c.native_indirect     = B(get, "KYTY_NATIVE_INDIRECT", c.native_indirect);
	c.indirect_runs       = B(get, "KYTY_INDIRECT_RUNS", c.indirect_runs);
	c.indirect_draw_index = B(get, "KYTY_INDIRECT_DRAW_INDEX", c.indirect_draw_index);
	c.bundle_compact      = B(get, "KYTY_BUNDLE_COMPACT", c.bundle_compact);
	c.gfx_slice_draws     = U(get, "KYTY_GFX_SLICE_DRAWS", c.gfx_slice_draws);
	c.draw_stage          = B(get, "KEEL_CP_DRAW_STAGE", c.draw_stage);
	c.flush_ask           = B(get, "KEEL_CP_FLUSH_ASK", c.flush_ask);
	c.slice_drain         = B(get, "KEEL_CP_SLICE_DRAIN", c.slice_drain);
	c.carry_ask           = B(get, "KEEL_CP_CARRY_ASK", c.carry_ask);
	c.query_order         = B(get, "KEEL_CP_QUERY_ORDER", c.query_order);
	c.flip_hooks          = B(get, "KEEL_CP_FLIP_HOOKS", c.flip_hooks);
	c.host_threads        = B(get, "KEEL_CP_HOST_THREADS", c.host_threads);
	c.wait_now            = B(get, "KEEL_CP_WAIT_NOW", c.wait_now);
	c.wake_parity         = B(get, "KEEL_CP_WAKE_PARITY", c.mode == Mode::Keel); // on by default under the Keel CP (v2keel 12-14: Rayman 5.7 -> 29.5 fps); KEEL_CP_WAKE_PARITY=0 is the off switch
	c.fence_trip          = B(get, "KEEL_CP_FENCE_TRIP", c.fence_trip);
	c.wait_ask            = B(get, "KEEL_CP_WAIT_ASK", c.wait_ask);
	c.indirect_threads    = B(get, "KEEL_CP_INDIRECT_THREADS", c.indirect_threads);
	c.pred_clean          = B(get, "KEEL_CP_PRED_CLEAN", c.pred_clean);
	c.stream_labels       = B(get, "KEEL_CP_STREAM_LABELS", c.stream_labels);
	const char* plm       = get("NPS5_PSM_LABELS");
	c.labels_auto         = plm != nullptr && std::strcmp(plm, "auto") == 0;
	c.label_reset         = B(get, "NPS5_PSM_LABEL_RESET", c.label_reset);
	c.frame_tick          = B(get, "KEEL_CP_FRAME_TICK", c.frame_tick);
	c.callee_copy         = B(get, "KEEL_CP_CALLEE_COPY", c.callee_copy);
	const char* bp        = get("KEEL_CP_BAD_PACKET");
	c.bad_packet_exit     = bp != nullptr && std::strcmp(bp, "exit") == 0;
	c.bad_max             = U(get, "KEEL_CP_BAD_MAX", c.bad_max);
	c.dump_bad_dir        = get("KEEL_CP_DUMP_BAD");
	if (c.dump_bad_dir != nullptr && *c.dump_bad_dir == 0) c.dump_bad_dir = nullptr;
	c.stats               = B(get, "KEEL_CP_STATS", false);
	c.signposts           = B(get, "KEEL_SIGNPOSTS", false);
	c.shadow_exit         = B(get, "KEEL_CP_SHADOW_EXIT", false);
	return c;
}

Mode   ModeFromEnvironment() noexcept { return ConfigFromGetter(GetEnv).mode; }
Config ConfigFromEnvironment() noexcept { return ConfigFromGetter(GetEnv); }

} // namespace Keel::Cp
