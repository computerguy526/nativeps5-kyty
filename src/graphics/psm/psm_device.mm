// psmetal: device, queue, the one open command buffer and its encoders, commit, present, perf line.
#include "graphics/dump_io.h"
#include "graphics/psm/psm_merge.h"
#include "graphics/psm/psm_guest_code.h"
#include "graphics/psm/psm_device.h"
#if defined(KEEL_GPU)
#include "keel/cp.h"
#include "keel/stall_monitor.h"
#endif

#include "common/emulatorConfig.h"
#include "common/liveSwitch.h"
#include "graphics/host_gpu/renderer/foliageLever.h"
#include "graphics/host_gpu/renderer/sceneSkip.h"
#include "graphics/presentation/autoCap.h"
#include "keel/host/link.h"
#include "keel/host/signpost.h"
#include "graphics/presentation/pacer.h"
#include "graphics/psm/psm_pacing.h"
#include "graphics/psm/psm_cache_prepare.h"
#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_capture.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_ngg.h"
#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_cputime.h"
#include "graphics/psm/psm_draw.h"
#include "graphics/psm/psm_foliage_counts.h"
#include "graphics/psm/psm_dump.h"
#include "graphics/psm/psm_dump_copy.h"
#include "graphics/psm/psm_dump_times.h"
#include "graphics/psm/psm_level_start.h"
#include <dlfcn.h>
#include <functional>
#include "graphics/psm/psm_present_order.h"
#include "graphics/psm/psm_early.h"
#include "graphics/psm/psm_flightrec.h"
#include "graphics/psm/psm_gputime.h"
#include "graphics/psm/psm_early_census.h"
#include "graphics/psm/psm_fe2verify.h"
#include "graphics/psm/psm_feedback_early.h"
#include "graphics/psm/psm_gapcause.h"
#include "graphics/psm/psm_gputime_hooks.h"
#include "graphics/psm/psm_guard.h"
#include "graphics/psm/psm_pipeline.h"
#include <mach/mach.h>
#include <pthread.h>

#include "graphics/psm/psm_longframe.h"
#include "graphics/psm/psm_optime.h"
#include "graphics/psm/psm_stallsample_run.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_messages.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_plants.h"
#include "graphics/psm/psm_present_shader.h"
#include "graphics/psm/psm_program.h"
#include "graphics/psm/psm_records.h"
#include "graphics/psm/psm_settings.h"
#include "graphics/psm/psm_shader.h"
#include "graphics/psm/psm_stage.h"
#include "graphics/psm/psm_stubs.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"
#include "graphics/psm/psm_target_internal.h"
#include "graphics/psm/psm_texture.h"
#include "graphics/psm/psm_upscale.h"
#include "hybrid/exitReason.h"
#include "kernel/memory.h"
#include "loader/systemContent.h"

#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace Libs::Graphics::Psm {

namespace {

uint64_t NowNs() {
	return AwakeNs();
}

// The guard (psm_guard.h): stall watchdog, error stop, learned deny list. Off only in the tests (Settings::ApplySafety).
bool GuardOn() {
	static const bool on = EnvBool("NPS5_PSM_GUARD_ON", true);
	return on;
}

struct State {
	id<MTLDevice>                device = nil;
	id<MTLCommandQueue>          queue  = nil;
	id<MTLCommandBuffer>         cb     = nil;
	id<MTLRenderCommandEncoder>  render = nil;
	id<MTLComputeCommandEncoder> compute = nil;
	id<MTLBlitCommandEncoder>    blit    = nil;
	CAMetalLayer*                layer   = nil;
	id<MTLRenderPipelineState>   present_pipeline = nil;
	id<MTLRenderPipelineState>   present_pq_pipeline = nil; // an HDR10 display buffer
	PqToSdr                      pq_to_sdr;
	bool                         present_pq = false; // the frame being shown is one
	id<MTLSamplerState>          present_sampler  = nil;
	bool                         ready = false;
	bool                         hooks_sync = true; // psmsync encoder fences
	// perf
	uint64_t presents = 0, last_perf_ns = 0, last_perf_presents = 0;
	uint64_t encode_ns = 0;
	// frame dumps
	int         dump_left = 0, dump_index = 0;
	DumpTimes   dump_times;
	bool        dump_due   = false; // this present's picture is saved (decided once, in PresentTexture)
	bool        dump_saved = false; // NPS5_PSM_DUMP_SHOWN: and was, from the window's picture
	std::string dump_dir;
	// level start (psm_level_start.h): NPS5_PSM_LEVEL_START=1 / NPS5_PSM_DUMP_AFTER_LEVEL
	bool          level_on = false, level_scene_only = false, level_generic_only = false;
	LevelDetector level_det;
	LevelDumps    level_dumps;
	LevelCapture  level_capture; // NPS5_PSM_CAPTURE_AFTER_LEVEL
	std::string   level_scene, level_file; // the scene last seen; this present's level picture name ("" = none)
	double        level_t0 = 0, level_last = 0;
	uint64_t      level_draws = 0;
	// NPS5_PSM_PASS_COMMIT
	std::string pass_note;      // the open compute encoder's dispatch
	uint64_t    pass_draws = 0; // PassDraws() when the open render pass began
};
State    g;
Counters g_counters;

// NPS5_PSM_GPU_TS (psm_gputime.h): GPU time of every encoder of one frame in turns, from counter samples at stage
// boundaries. One sample buffer, made once; one capture in flight at a time; the limits are in GpuTime::Clamp.
struct GpuTs {
	bool                                  tried = false, on = false;
	id<MTLCounterSampleBuffer>            buffer = nil;
	std::unique_ptr<GpuTime::Schedule>    schedule;
	std::shared_ptr<GpuTime::Frame>       frame; // the open capture frame, or null
	std::atomic<bool>                     idle {true};
	uint64_t                              cpu0 = 0, gpu0 = 0, frame_no = 0;
	int64_t                               lines = 3; // captures with a line per encoder
	bool                                  vf = false; // NPS5_PSM_GPU_TS_VF=1 (diagnosis, default off): vertex / fragment split of every render pass
};
GpuTs g_ts;

uint64_t TsUptimeNs() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

// A (cpu ns, gpu tick) pair: the uptime clock read beside the device's own pair.
void TsClocks(uint64_t& cpu_ns, uint64_t& gpu) {
	MTLTimestamp cpu = 0, g0 = 0;
	const uint64_t before = TsUptimeNs();
	[g.device sampleTimestamps:&cpu gpuTimestamp:&g0];
	const uint64_t after = TsUptimeNs();
	cpu_ns = before + (after - before) / 2;
	gpu    = g0;
}

bool TsInit() {
	if (g_ts.tried) {
		return g_ts.on;
	}
	g_ts.tried = true;
	if (!EnvBool("NPS5_PSM_GPU_TS", false) || g.device == nil) {
		return false;
	}
	auto limits = GpuTime::Clamp(EnvInt("NPS5_PSM_GPU_TS_EVERY_MS", 4000), EnvInt("NPS5_PSM_GPU_TS_MAX", GpuTime::MaxCaptures),
	                             EnvInt("NPS5_PSM_GPU_TS_SAMPLES", 2048), EnvInt("NPS5_PSM_GPU_TS_FROM_S", 20));
	GpuTime::SetSkips(limits, std::getenv("NPS5_PSM_GPU_TS_SKIP"));
	g_ts.lines = EnvInt("NPS5_PSM_GPU_TS_LINES", 3);
	g_ts.vf    = EnvBool("NPS5_PSM_GPU_TS_VF", false);
	if (![g.device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
		PSM_LOG("gpu ts: this GPU samples no counters at stage boundaries: off");
		return false;
	}
	id<MTLCounterSet> timestamps = nil;
	for (id<MTLCounterSet> set in g.device.counterSets) {
		if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) {
			timestamps = set;
		}
	}
	if (timestamps == nil || limits.captures == 0) {
		PSM_LOG("gpu ts: no timestamp counter set: off");
		return false;
	}
	MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
	d.counterSet  = timestamps;
	d.storageMode = MTLStorageModeShared;
	d.sampleCount = limits.samples;
	d.label       = @"psm gpu ts";
	NSError* error = nil;
	g_ts.buffer    = [g.device newCounterSampleBufferWithDescriptor:d error:&error];
	if (g_ts.buffer == nil) {
		PSM_LOG("gpu ts: no sample buffer (%s): off", error != nil ? error.localizedDescription.UTF8String : "?");
		return false;
	}
	g_ts.schedule = std::make_unique<GpuTime::Schedule>(limits);
	g_ts.on       = true;
	PSM_LOG("gpu ts: on: one capture every %.1f s from %.0f s, at most %u, %u samples, from encoder %u%s",
	        static_cast<double>(limits.interval_ns) / 1e9, static_cast<double>(limits.from_ns) / 1e9, limits.captures, limits.samples,
	        limits.skip, limits.skip_count > 1 ? " (a list, in turn)" : "");
	return true;
}

void TsAttachRender(MTLRenderPassDescriptor* d, const char* label) {
	if (g_ts.frame == nullptr) {
		return;
	}
	const auto first = g_ts.frame->Add(GpuTime::Kind::Render, label);
	auto*      a     = d.sampleBufferAttachments[0];
	if (first == GpuTime::NoSample) {
		a.sampleBuffer = nil;
		return;
	}
	a.sampleBuffer                = g_ts.buffer;
	a.startOfVertexSampleIndex    = first;
	const bool vf                 = g_ts.vf && g_ts.frame->Encoders().back().vf;
	a.endOfVertexSampleIndex      = vf ? first + 2 : MTLCounterDontSample;
	a.startOfFragmentSampleIndex  = vf ? first + 3 : MTLCounterDontSample;
	a.endOfFragmentSampleIndex    = first + 1;
}
id<MTLComputeCommandEncoder> TsComputeEncoder(id<MTLCommandBuffer> cb, MTLDispatchType type, const char* label) {
	MTLComputePassDescriptor* d = [MTLComputePassDescriptor computePassDescriptor];
	d.dispatchType = type;
	const auto first = g_ts.frame != nullptr ? g_ts.frame->Add(GpuTime::Kind::Compute, label) : GpuTime::NoSample;
	if (first != GpuTime::NoSample) {
		d.sampleBufferAttachments[0].sampleBuffer               = g_ts.buffer;
		d.sampleBufferAttachments[0].startOfEncoderSampleIndex  = first;
		d.sampleBufferAttachments[0].endOfEncoderSampleIndex    = first + 1;
	}
	return [cb computeCommandEncoderWithDescriptor:d];
}
id<MTLBlitCommandEncoder> TsBlitEncoder(id<MTLCommandBuffer> cb, const char* label) {
	MTLBlitPassDescriptor* d = [MTLBlitPassDescriptor blitPassDescriptor];
	const auto first = g_ts.frame != nullptr ? g_ts.frame->Add(GpuTime::Kind::Blit, label) : GpuTime::NoSample;
	if (first != GpuTime::NoSample) {
		d.sampleBufferAttachments[0].sampleBuffer               = g_ts.buffer;
		d.sampleBufferAttachments[0].startOfEncoderSampleIndex  = first;
		d.sampleBufferAttachments[0].endOfEncoderSampleIndex    = first + 1;
	}
	return [cb blitCommandEncoderWithDescriptor:d];
}
void TsNoteDispatch(uint64_t hash, uint64_t groups) {
	if (g_ts.frame != nullptr) {
		g_ts.frame->Dispatch(hash, groups);
	}
}
void TsNoteWork(const char* what) {
	if (g_ts.frame != nullptr) {
		g_ts.frame->Note(what);
	}
}

void TsRelabel(const char* label) {
	if (g_ts.frame != nullptr) {
		g_ts.frame->Relabel(label);
	}
}

void TsSetHooks(bool open) {
	auto& h   = GpuTime::TheHooks();
	h.render  = open ? TsAttachRender : nullptr;
	h.compute = open ? TsComputeEncoder : nullptr;
	h.blit    = open ? TsBlitEncoder : nullptr;
	h.note    = open ? TsNoteWork : nullptr;
	h.dispatch = open ? TsNoteDispatch : nullptr;
	h.relabel  = open ? TsRelabel : nullptr;
}

// The capture frame ends with the command buffer `cb` (the frame's last): its samples are read once it completes.
void TsEnd(id<MTLCommandBuffer> cb) {
	if (g_ts.frame == nullptr) {
		return;
	}
	TsSetHooks(false);
	auto           frame  = std::move(g_ts.frame);
	const uint64_t number = ++g_ts.frame_no, present = g.presents;
	const uint64_t cpu0 = g_ts.cpu0, gpu0 = g_ts.gpu0;
	const bool     lines  = static_cast<int64_t>(number) <= g_ts.lines;
	id<MTLCounterSampleBuffer> buffer = g_ts.buffer;
	if (cb == nil) {
		g_ts.idle.store(true);
		return;
	}
	[cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
		uint64_t cpu1 = 0, gpu1 = 0;
		TsClocks(cpu1, gpu1);
		const double ns_per_tick = GpuTime::NsPerTick(cpu0, gpu0, cpu1, gpu1);
		std::vector<uint64_t> ticks;
		if (frame->Used() != 0 && done.status == MTLCommandBufferStatusCompleted) {
			NSData* data = [buffer resolveCounterRange:NSMakeRange(0, frame->Used())];
			if (data != nil) {
				ticks.resize(data.length / sizeof(uint64_t));
				std::memcpy(ticks.data(), data.bytes, ticks.size() * sizeof(uint64_t));
			}
		}
		const auto r = GpuTime::Attribute(*frame, ticks, ns_per_tick);
		PSM_LOG("gpu ts %llu p%llu: span %.3f ms, busy %.3f ms, gaps %.3f ms, encoders %zu (unsampled %u, bad %u, skipped %u), %.4f ns/tick",
		        static_cast<unsigned long long>(number), static_cast<unsigned long long>(present), r.span_ms, r.busy_ms,
		        r.gaps_ms, r.lines.size(), frame->Unsampled(), r.bad, frame->Skipped(), ns_per_tick);
		for (const auto& [family, v]: r.families) {
			PSM_LOG("gpu ts %llu family: %.3f ms %u x | %s", static_cast<unsigned long long>(number), v.first, v.second,
			        family.c_str());
		}
		for (const auto& [family, v]: r.vf_families) {
			PSM_LOG("gpu ts %llu vf: vertex %.3f ms fragment %.3f ms overlap %.3f ms of took %.3f ms, %u x | %s",
			        static_cast<unsigned long long>(number), v.vert_ms, v.frag_ms, v.overlap_ms, v.took_ms, v.n, family.c_str());
		}
		if (lines) {
			uint32_t i = 0;
			for (const auto& l: r.lines) {
				std::string progs;
				for (const auto& p: l.encoder->progs) {
					char one[80];
					std::snprintf(one, sizeof(one), " %016llx x%llu g%llu", static_cast<unsigned long long>(p[0]),
					              static_cast<unsigned long long>(p[1]), static_cast<unsigned long long>(p[2]));
					if (progs.size() < 600) {
						progs += one;
					}
				}
				char vfs[96] = "";
				if (l.vf) {
					std::snprintf(vfs, sizeof(vfs), " v %.3f f %.3f ov %.3f", l.vert_ms, l.frag_ms, l.overlap_ms);
				}
				PSM_LOG("gpu ts %llu enc %u: %s start %.3f took %.3f alone %.3f gap %.3f%s%s%s | %s%s%s",
				        static_cast<unsigned long long>(number), i++, l.sampled ? "ok" : "--", l.start_ms, l.took_ms,
				        l.alone_ms, l.gap_ms, vfs, l.encoder->note.empty() ? "" : " after ", l.encoder->note.c_str(),
				        l.encoder->label.c_str(), progs.empty() ? "" : " progs", progs.c_str());
			}
		}
		g_ts.idle.store(true);
	}];
}

// After a present: is the next frame a capture frame?
void TsBegin() {
	if (!TsInit() || g_ts.frame != nullptr) {
		return;
	}
	if (!g_ts.schedule->Begin(TsUptimeNs(), g_ts.idle.load())) {
		return;
	}
	g_ts.idle.store(false);
	g_ts.frame = std::make_shared<GpuTime::Frame>(g_ts.schedule->Get().samples,
	                                               g_ts.schedule->Get().SkipFor(g_ts.schedule->Taken()), g_ts.vf);
	TsClocks(g_ts.cpu0, g_ts.gpu0);
	TsSetHooks(true);
}

// GPU busy time: union of [GPUStartTime, GPUEndTime] of completed command buffers.
std::mutex            g_gpu_mutex;
double                g_gpu_last_end = 0;
std::atomic<uint64_t> g_gpu_busy_ns {0};
// Where the GPU had nothing of ours to run, between two of our command buffers: `queued` ones had been
// committed before the one ahead of them ended (the price of a border), `late` ones had not.
struct GpuGaps {
	std::atomic<uint64_t> queued {0}, queued_ns {0}, late {0}, late_ns {0};
};
GpuGaps g_gpu_gaps;
// NPS5_PSM_GAP_CAUSE=1 (psm_gapcause.h): each gap tagged with the commit cause of the buffer that ended it.
GapCause::Table g_gap_cause;
bool            GapCauseOn() {
    static const bool on = EnvBool("NPS5_PSM_GAP_CAUSE", false);
    return on;
}
uint8_t g_gap_prev_cause = 0; // under g_gpu_mutex
std::atomic<uint64_t> g_committed {0}, g_completed {0};
uint64_t              g_cb_serial = 0; // command buffers opened (the recording thread; flight recorder ids)
std::atomic<uint64_t> g_oldest_commit_ns {0};

std::mutex                                g_unsupported_mutex;
std::unordered_map<const char*, uint64_t> g_unsupported;
std::atomic<uint64_t>                     g_unsupported_total {0};

void StartWatchdog() {
	// A backstop behind the guard (psm_guard.h StallTable: gone after 3 s at most).
	const int64_t limit_ms = EnvInt("NPS5_PSM_WATCHDOG_MS", GuardOn() ? 4000 : 15000);
	if (limit_ms <= 0) {
		return;
	}
	std::thread([limit_ms] {
		uint64_t stuck_completed = UINT64_MAX;
		uint64_t stuck_since     = 0;
		for (;;) {
			usleep(500 * 1000);
			const auto committed = g_committed.load();
			const auto completed = g_completed.load();
			if (committed == completed) {
				stuck_completed = UINT64_MAX;
				continue;
			}
			if (completed != stuck_completed) {
				stuck_completed = completed;
				stuck_since     = NowNs();
				continue;
			}
			if (NowNs() - stuck_since > static_cast<uint64_t>(limit_ms) * 1000000ull) {
				std::fprintf(stderr,
				             "[psm] watchdog: GPU made no progress for %lld ms (committed %llu, "
				             "completed %llu); stopping\n",
				             static_cast<long long>(limit_ms),
				             static_cast<unsigned long long>(committed),
				             static_cast<unsigned long long>(completed));
				FatalGpu("the renderer's watchdog: no command buffer completed", Hybrid::ExitReason::Code(Hybrid::ExitReason::Reason::GpuStall));
			}
		}
	}).detach();
}

// ---- stall supervisor (keel/stall.h, KEEL_STALL_WATCH) -------------------------------------------------
#if defined(KEEL_GPU)
namespace {
void StallSample(void*, Keel::Stall::Inputs& in) {
	in.flips         = g_counters.presents.load(std::memory_order_relaxed);
	in.gpu_committed = g_committed.load(std::memory_order_relaxed);
	in.gpu_completed = g_completed.load(std::memory_order_relaxed);
	in.gpu_tick_done = Sync::KnownGpuTick();
	in.open_tick     = Sync::CurrentTick();
	in.work          = Cache::PrepareProgressSignature();
	in.preparing     = Cache::PrepareHoldsGame();
}
void StallSay(void*, const char* line1, const char* line2, const char* line3) {
	Messages::ShowStall(line1, line2, line3);
}
std::string StallExtra(void*) {
	char cp[1024] {};
	(void)Keel::Cp::FormatStats(cp, sizeof(cp));
	char line[256];
	std::snprintf(line, sizeof(line), "renderer: presents %llu, command buffers committed %llu completed %llu, tick %llu known done %llu\n",
	              static_cast<unsigned long long>(g_counters.presents.load()), static_cast<unsigned long long>(g_committed.load()),
	              static_cast<unsigned long long>(g_completed.load()), static_cast<unsigned long long>(Sync::CurrentTick()),
	              static_cast<unsigned long long>(Sync::KnownGpuTick()));
	FlightRec::Trigger("stall"); // KYTY_FLIGHTREC: the rings of the last seconds (asynchronous)
	return std::string(line) + "keel cp: " + cp + "\n";
}
} // namespace

void StartStallWatch() {
	Keel::Stall::Inject::SetFlipCounter(&g_counters.presents);
	Keel::Stall::Providers p;
	p.sample = &StallSample;
	p.say    = &StallSay;
	p.extra  = &StallExtra;
	// stall.txt beside the exit-reason file (NPS5_EXIT_REASON's folder, else the guard's)
	const auto get    = [](const char* name) { return std::getenv(name); };
	const auto reason = Hybrid::ExitReason::Path(get, Hybrid::ExitReason::GuardDir(get));
	std::string dir   = reason;
	if (const auto slash = dir.rfind('/'); slash != std::string::npos) dir.resize(slash);
	else dir.clear();
	(void)Keel::Stall::StartFromEnvironment(p, dir);
}
void StopStallWatch() {
	Keel::Stall::StopWatch();
}
#else
void StartStallWatch() {}
void StopStallWatch() {}
#endif

// ---- pacing (psm_pacing.h) -------------------------------------------------------------------------
// The front end's own words (videoOut.cpp has the same switches and throttles the game by them).
Live::Switch g_limit_milli("KYTY_FPS_LIMIT_MILLI", [](const char* value) -> int64_t {
	if (value != nullptr && std::strcmp(value, "auto") == 0) {
		return -1;
	}
	const auto v = value != nullptr ? std::strtod(value, nullptr) : 0.0;
	return v >= 10.0 && v <= 240.0 ? static_cast<int64_t>(v * 1000.0 + 0.5) : 0;
});
Live::Switch g_limit("KYTY_FPS_LIMIT", [](const char* value) -> int64_t {
	const auto v = value != nullptr ? std::strtol(value, nullptr, 10) : 0;
	return v >= 10 && v <= 240 ? v : 0;
});
Live::Switch g_pacer("KYTY_PACER",
                     [](const char* v) -> int64_t { return ::Pacer::ParseSwitchValue(v); });

// NPS5_PSM_PACING=1 (off until a title ran with it): frames keep the interval of the words; 2: and where they keep
// none, their own (Pacing::Rhythm). Without it each frame is shown as soon as it is done, whatever the words say.
int64_t PacingMode() {
	static const int64_t mode = EnvInt("NPS5_PSM_PACING", 0);
	return mode;
}
bool PacingOn() {
	return PacingMode() != 0;
}
bool PacingOwn() {
	return PacingMode() == 2;
}

// The interval in force, seconds; 0: none. The NUMERIC words only (KYTY_FPS_LIMIT_MILLI, KYTY_FPS_LIMIT, KYTY_PACER=<fps>): the auto
// pacer (KYTY_PACER=1) is the front end's own controller and stays the only one; its interval must not reach this side (laptop pair
// keelpm 2026-12-11: holding frames here on the auto pacer's interval made it step its interval up in a loop, 33 -> 75 ms).
double PaceInterval() {
	if (!PacingOn()) {
		return 0.0;
	}
	Pacing::Words words;
	words.limit_milli = g_limit_milli.Get();
	words.auto_milli =
	    words.limit_milli < 0 ? AutoCap::State().cap_milli.load(std::memory_order_relaxed) : 0;
	words.limit = g_limit.Get();
	words.pacer = g_pacer.Get();
	return Pacing::IntervalOf(words);
}

std::mutex            g_shown_mutex; // of these four
Pacing::ShownStats    g_shown;
Pacing::Rhythm        g_rhythm;
uint64_t              g_held      = 0; // frames that were given a least time since the last line
std::atomic<uint64_t> g_drawable_ns {0}; // waited for drawables since the last line

std::atomic<double> g_last_shown {0.0}; // when the previous frame was on the screen (KEEL_PACE=link)

void NoteShown(double at, double done, double interval) {
	g_last_shown.store(at, std::memory_order_relaxed);
	char     line[200] = "";
	uint64_t held = 0, frames = 0;
	{
		std::lock_guard lock(g_shown_mutex);
		g_rhythm.Shown(done, at);
		g_shown.Add(at, interval);
		if (frames = g_shown.gaps.size(); g_shown.Due(300)) {
			g_shown.Take(line, sizeof(line));
			held   = g_held;
			g_held = 0;
		}
	}
	if (line[0] != 0 && Keel::Host::LinkEnabled()) {
		auto& clock = Keel::Host::LinkClock::Get();
		std::fprintf(stderr, "[psm] keel-link: period %.3f ms, on the grid %u, fell back %u, callbacks %u\n", clock.Period() * 1000.0,
		             clock.Used(), clock.Fallbacks(), clock.Feeds());
	}
	if (line[0] != 0) {
		std::fprintf(stderr, "[psm] pacing: interval %.1f ms, %s, held back at least %llu, drawables waited for %.2f ms a frame\n",
		             interval * 1000.0, line, static_cast<unsigned long long>(held),
		             static_cast<double>(g_drawable_ns.exchange(0)) / 1e6 / static_cast<double>(frames));
	}
}

// Presents, at least `interval` (0: none) after the frame before, or what the frames' own rhythm makes of it.
void Present(id<CAMetalDrawable> drawable, double interval) {
	KEEL_SIGNPOST_INTERVAL(sp, "present");
	// NPS5_PSM_SHOWN=1: the times frames are on the screen are logged, paced or not.
	static const bool log = EnvBool("NPS5_PSM_SHOWN", false);
	const auto        screen = AutoCap::Snapshot();
	double            least  = Pacing::MinimumDuration(interval, screen.refresh_hz);
	if (PacingOwn()) {
		std::lock_guard lock(g_shown_mutex);
		least = std::max(least, g_rhythm.Duration(screen.refresh_hz, screen.adaptive));
		g_held += least > 0.0 ? 1 : 0;
	}
	// KEEL_PACE=link (KEEL_HOST=1): with an interval in force, the frame is aimed at a refresh of the display's own clock
	// (keel/host/link.h); no grid yet (or an adaptive screen) = the path below, unchanged.
	if (Keel::Host::AdaptiveEnabled()) Keel::Host::LinkClock::Get().SetInterval(interval);
	const bool link = Keel::Host::LinkEnabled() && interval > 0.0;
	if (log || PacingOwn() || interval > 0.0) {
		const auto done = std::make_shared<std::atomic<double>>(0.0);
		[g.cb addCompletedHandler:^(id<MTLCommandBuffer> cb) {
			done->store(cb.GPUEndTime);
			std::lock_guard lock(g_shown_mutex);
			g_rhythm.Done(cb.GPUEndTime);
		}];
		[drawable addPresentedHandler:^(id<MTLDrawable> shown) {
			NoteShown(shown.presentedTime, done->load(), interval);
		}];
	}
	// NPS5_PSM_DISPLAY_STALL_MS=<ms> (default 0 = off): a line whenever the picture on the screen stays the same for longer
	// than that (gap between two shown frames' presentedTime; dropped frames, presentedTime 0, are counted, not timed).
	static const double stall_ms = static_cast<double>(EnvInt("NPS5_PSM_DISPLAY_STALL_MS", 0));
	if (stall_ms > 0.0) {
		static std::atomic<double>   last_shown {0.0};
		static std::atomic<uint64_t> dropped {0};
		const uint64_t               present_no = g.presents;
		[drawable addPresentedHandler:^(id<MTLDrawable> shown) {
			const double t = shown.presentedTime;
			if (t <= 0.0) {
				dropped.fetch_add(1, std::memory_order_relaxed);
				return;
			}
			const double before = last_shown.exchange(t, std::memory_order_relaxed);
			if (before > 0.0 && (t - before) * 1000.0 > stall_ms) {
				std::fprintf(stderr, "[psm] display stall: the picture stayed %.0f ms (present %llu, %llu dropped so far)\n",
				             (t - before) * 1000.0, static_cast<unsigned long long>(present_no),
				             static_cast<unsigned long long>(dropped.load(std::memory_order_relaxed)));
			}
		}];
	}
	if (link) {
		const double at = Keel::Host::LinkClock::Get().PresentTime(CACurrentMediaTime(), g_last_shown.load(std::memory_order_relaxed), interval);
		if (at > 0.0) {
			[g.cb presentDrawable:drawable atTime:at];
			return;
		}
	}
	if (least > 0.0) {
		[g.cb presentDrawable:drawable afterMinimumDuration:least];
	} else {
		[g.cb presentDrawable:drawable];
	}
}

// Presents on the refresh while an interval is in force (as NPS5_PSM_VSYNC says, when it is set).
void PaceLayer(CAMetalLayer* layer, double interval) {
	static double previous = -1.0;
	if (interval == previous) {
		return;
	}
	previous                 = interval;
	const bool sync          = EnvBool("NPS5_PSM_VSYNC", interval > 0.0 || PacingOwn());
	layer.displaySyncEnabled = sync;
	const CGSize size        = layer.drawableSize;
	PSM_LOG("pacing: interval %.2f ms%s, vsync %s, %lu drawables of %.0fx%.0f (%.1f MiB)",
	        interval * 1000.0, PacingOwn() ? ", else the frames' own" : interval > 0.0 ? "" : " (none: frames are shown when done)",
	        sync ? "on" : "off", static_cast<unsigned long>(layer.maximumDrawableCount), size.width,
	        size.height,
	        static_cast<double>(layer.maximumDrawableCount) * size.width * size.height * 4.0 / 1048576.0);
}

void BuildPresentPipeline() {
	NSError*       error = nil;
	id<MTLLibrary> lib   = [g.device newLibraryWithSource:@(PresentShaderSource) options:nil error:&error];
	if (lib == nil) {
		PSM_LOG("present shader failed: %s", error.localizedDescription.UTF8String);
		return;
	}
	MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
	desc.vertexFunction               = [lib newFunctionWithName:@"psm_present_vs"];
	desc.fragmentFunction             = [lib newFunctionWithName:@"psm_present_fs"];
	desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
	g.present_pipeline = [g.device newRenderPipelineStateWithDescriptor:desc error:&error];
	if (g.present_pipeline == nil) {
		PSM_LOG("present pipeline failed: %s", error.localizedDescription.UTF8String);
	}
	desc.fragmentFunction = [lib newFunctionWithName:@"psm_present_pq_fs"];
	g.present_pq_pipeline = [g.device newRenderPipelineStateWithDescriptor:desc error:&error];
	if (g.present_pq_pipeline == nil) {
		PSM_LOG("HDR present pipeline failed: %s", error.localizedDescription.UTF8String);
	}
	g.pq_to_sdr = PqToSdrFromEnv();
	MTLSamplerDescriptor* sampler = [MTLSamplerDescriptor new];
	sampler.minFilter             = MTLSamplerMinMagFilterLinear;
	sampler.magFilter             = MTLSamplerMinMagFilterLinear;
	g.present_sampler             = [g.device newSamplerStateWithDescriptor:sampler];
}

// NPS5_PSM_LONG_FRAME_MS: what grew during a frame that took longer (psm_longframe.h).
void LongFrameLine() {
	static const uint64_t threshold_ms = static_cast<uint64_t>(std::max<int64_t>(0, EnvInt("NPS5_PSM_LONG_FRAME_MS", 0)));
	static LongFrame::Tracker tracker(threshold_ms);
	if (!tracker.On()) return;
	OpTime::On().store(true, std::memory_order_relaxed);
	static const int  sample_mode = static_cast<int>(EnvInt("NPS5_PSM_LONG_FRAME_SAMPLE", 0));
	static const bool sampling    = sample_mode != 0;
	if (sampling) {
		StallSampleRun::Start(threshold_ms, &Memory::DescribeAddress, sample_mode);
		StallSampleRun::NoteFrame(NowNs());
	}
	const auto m = Memory::GetStats();
	const auto y = Sync::GetStats();
	static constexpr const char* wait_names[] = {"wait cpuread", "wait cpuwrite", "wait tick", "wait idle", "wait lead",
	                                             "wait upload",  "wait gds",      "wait unmap", "wait shutdown"};
	std::vector<LongFrame::Counter> c {{"window make", m.window_ns}, {"residency commit", m.residency_ns},
	                                   {"fault handling", m.fault_ns}, {"watch arming", m.arm_ns},
	                                   {"progress wait", y.progress_ns}};
	for (int i = 0; i < static_cast<int>(Sync::WaitReason::Count); i++) {
		c.push_back({wait_names[i], y.wait_ns[i]});
	}
	for (int i = 0; i < static_cast<int>(OpTime::Op::Count); i++) {
		c.push_back({OpTime::Name(static_cast<OpTime::Op>(i)), OpTime::Of(static_cast<OpTime::Op>(i)).ns.load(std::memory_order_relaxed)});
	}
	static OpTime::Snapshot made_last;
	const std::string       made = OpTime::Grown(made_last);
	// CPU time of every thread of the process (user + system), named when it has a name; and the process's page faults.
	thread_act_array_t threads = nullptr;
	mach_msg_type_number_t count = 0;
	if (task_threads(mach_task_self(), &threads, &count) == KERN_SUCCESS) {
		for (mach_msg_type_number_t i = 0; i < count; i++) {
			thread_basic_info_data_t info {};
			mach_msg_type_number_t   n = THREAD_BASIC_INFO_COUNT;
			thread_identifier_info_data_t id {};
			mach_msg_type_number_t        idn = THREAD_IDENTIFIER_INFO_COUNT;
			if (thread_info(threads[i], THREAD_BASIC_INFO, reinterpret_cast<thread_info_t>(&info), &n) == KERN_SUCCESS &&
			    thread_info(threads[i], THREAD_IDENTIFIER_INFO, reinterpret_cast<thread_info_t>(&id), &idn) == KERN_SUCCESS) {
				char name[64] = "";
				if (const pthread_t pt = pthread_from_mach_thread_np(threads[i]); pt != nullptr) {
					(void)pthread_getname_np(pt, name, sizeof(name));
				}
				const uint64_t ns = (uint64_t(info.user_time.seconds) + uint64_t(info.system_time.seconds)) * 1'000'000'000ull +
				                    (uint64_t(info.user_time.microseconds) + uint64_t(info.system_time.microseconds)) * 1000ull;
				c.push_back({std::string("cpu ") + (name[0] != 0 ? name : "?") + " #" + std::to_string(id.thread_id), ns});
			}
			mach_port_deallocate(mach_task_self(), threads[i]);
		}
		vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(threads), count * sizeof(thread_t));
	}
	static int32_t last_faults = 0, last_cow = 0;
	std::string    note;
	task_events_info_data_t ev {};
	mach_msg_type_number_t  evn = TASK_EVENTS_INFO_COUNT;
	if (task_info(mach_task_self(), TASK_EVENTS_INFO, reinterpret_cast<task_info_t>(&ev), &evn) == KERN_SUCCESS) {
		note = "page faults +" + std::to_string(ev.faults - last_faults) + " (copy-on-write +" +
		       std::to_string(ev.cow_faults - last_cow) + ")";
		last_faults = ev.faults;
		last_cow    = ev.cow_faults;
	}
	const std::string res = Memory::ResidencyDiag();
	if (!made.empty()) note += (note.empty() ? "" : " | ") + made;
	if (!res.empty()) note += (note.empty() ? "" : " | ") + res;
	const auto line    = tracker.Observe(NowNs(), g.presents, c, note);
	const auto sampled = sampling ? StallSampleRun::Take() : std::string();
	if (!line.empty()) {
		std::fprintf(stderr, "%s%s%s\n", line.c_str(), sampled.empty() ? "" : " | ", sampled.c_str());
	}
}

void PerfLine() {
	const auto now = NowNs();
	if (g.last_perf_ns == 0) {
		g.last_perf_ns       = now;
		g.last_perf_presents = g.presents;
		return;
	}
	const uint32_t frames = static_cast<uint32_t>(g.presents - g.last_perf_presents);
	// 300 presents, or 20 s of fewer (a slow title).
	static const auto every   = static_cast<uint32_t>(EnvInt("NPS5_PSM_PERF_EVERY", 300));
	static const auto seconds = static_cast<uint64_t>(EnvInt("NPS5_PSM_PERF_S", 20));
	if (frames < every && (frames < 10 || seconds == 0 ||
	                       now - g.last_perf_ns < seconds * 1'000'000'000ull)) {
		return;
	}
	const double wall_ms = static_cast<double>(now - g.last_perf_ns) / 1e6 / frames;
	const auto   draw    = TakeDrawCounters();
	static Compute::Stats prev_compute {};
	const auto            compute = Compute::GetStats();
	static PassCounters   prev_pass {};
	const auto            pass = GetPassCounters();
	const double          f    = static_cast<double>(frames);
	const auto commits = g_counters.commits.exchange(0);
	const auto waits   = g_counters.waits.exchange(0);
	static ThreadCpuTime cpu_time; // the command thread shows the frames
	const auto cp_ns   = cpu_time.Take();
	const auto gpu_ns  = g_gpu_busy_ns.exchange(0);
	std::fprintf(stderr,
	             "[psm] perf: fps=%.1f draws=%.1f dispatches=%.1f passes=%.1f commits=%.1f "
	             "waits=%.2f cp_ms=%.2f encode_ms=%.2f gpu_ms=%.2f wall_ms=%.2f skipped=%.1f "
	             "unsupported_draws=%.1f no_target=%.1f pipelines=%llu unsupported_total=%llu "
	             "draw_ms=%.2f dispatch_ms=%.2f left_out=%.1f apart=%.1f\n",
	             1000.0 / wall_ms, draw.draws / f,
	             static_cast<double>(compute.dispatches - prev_compute.dispatches) / f,
	             static_cast<double>(pass.passes - prev_pass.passes) / f, commits / f, waits / f,
	             cp_ns / 1e6 / f, (draw.encode_ns + g.encode_ns) / 1e6 / f, gpu_ns / 1e6 / f,
	             wall_ms, draw.skipped_compiling / f, draw.unsupported / f, draw.no_target / f,
	             static_cast<unsigned long long>(draw.pipelines_created),
	             static_cast<unsigned long long>(g_unsupported_total.load()),
	             draw.encode_ns / 1e6 / f, g.encode_ns / 1e6 / f,
	             (draw.query_only + draw.switched_off) / f, draw.apart / f);
	if (FoliageLever::Active()) { // the lever on psm's draws (psm_foliage_counts.h)
		const auto fc = FoliageCounts::The().Take();
		std::fprintf(stderr,
		             "[psm] foliage: lever draws/f %.1f (feedback store left out %.1f, pinned %.1f, aliased %.1f) of %.1f vertex draws/f; "
		             "listed programs drawn as other stages %.1f/f (nostore rows %.1f/f)\n",
		             fc.effect / f, fc.nostore / f, fc.pinned / f, fc.alias / f, fc.looked / f, fc.other_stage / f,
		             fc.other_nostore / f);
	}
	{
		const auto shaders  = GetShaderCounters();
		const auto programs = GetProgramCounters();
		const auto routes   = Compute::GetThreadsRouteStats();
		std::fprintf(stderr,
		             "[psm] totals: compute dispatches=%llu indirect=%llu (gpu threads %llu; at cp open %llu ptr %llu wait %llu clean %llu) zero=%llu refused=%llu (gpu-side %llu) loop_budget_cut=%llu (gpu-side %llu) "
		             "no_program=%llu no_pipeline=%llu pipelines=%llu | shaders requested=%llu "
		             "ready=%llu failed=%llu pending=%llu disk=%llu | programs translated=%llu "
		             "refused=%llu materialize_failed=%llu | rt_budget_out=%u | gpu_longest_stall=%llums stubs_missing=%llu (calls %llu)\n",
		             (unsigned long long)compute.dispatches, (unsigned long long)compute.indirect,
		             (unsigned long long)compute.gpu_threads, (unsigned long long)routes.open_tick, (unsigned long long)routes.pointer, (unsigned long long)routes.after_wait, (unsigned long long)routes.clean, (unsigned long long)compute.skipped_zero, (unsigned long long)compute.refused,
		             (unsigned long long)compute.gpu_refused, (unsigned long long)compute.budget_cut,
		             (unsigned long long)compute.gpu_budget_cut,
		             (unsigned long long)compute.no_program, (unsigned long long)compute.no_pipeline,
		             (unsigned long long)compute.pipelines_built,
		             (unsigned long long)shaders.requested, (unsigned long long)shaders.ready,
		             (unsigned long long)shaders.failed, (unsigned long long)shaders.pending,
		             (unsigned long long)shaders.disk_hits, (unsigned long long)programs.translated,
		             (unsigned long long)programs.refused,
		             (unsigned long long)programs.materialize_failed,
		             // Kyty's software ray tracing counts lanes that ran out of node budget
		             // (their rays then miss) in GDS dword end-2.
		             Sync::GdsData() != nullptr
		                 ? reinterpret_cast<const uint32_t*>(Sync::GdsData())[16382]
		                 : 0u,
		             (unsigned long long)Guard::LongestStallMs(), (unsigned long long)Stubs::GetCounts().functions,
		             (unsigned long long)Stubs::GetCounts().calls);
		for (const auto& text: Compute::LoopReport(6)) {
			std::fprintf(stderr, "[psm] loops: %s\n", text.c_str());
		}
	}
	std::fprintf(stderr, "[psm] gpu gaps: queued %.1f a frame %.2f ms, late %.1f a frame %.2f ms\n",
	             g_gpu_gaps.queued.exchange(0) / f, g_gpu_gaps.queued_ns.exchange(0) / 1e6 / f,
	             g_gpu_gaps.late.exchange(0) / f, g_gpu_gaps.late_ns.exchange(0) / 1e6 / f);
	if (GapCauseOn()) {
		const std::string report = g_gap_cause.TakeReport(f);
		size_t            at     = 0;
		while (at < report.size()) {
			const size_t end = report.find('\n', at);
			std::fprintf(stderr, "[psm] gap cause: %s\n", report.substr(at, end - at).c_str());
			at = end == std::string::npos ? report.size() : end + 1;
		}
	}
	if (FeedbackEarly::Mode(std::getenv("NPS5_PSM_FEEDBACK_EARLY")) == 2) {
		std::fprintf(stderr, "[psm] feedback early2 (draws a frame): %s\n", EarlyCensus::TheApplied().Take(f).c_str());
		if (const auto verify = Fe2Verify::TakeReport(); !verify.empty()) {
			std::fprintf(stderr, "[psm] fe2 verify: %s\n", verify.c_str());
		}
	}
	if (EnvBool("NPS5_PSM_EARLY_CENSUS", false)) {
		std::fprintf(stderr, "[psm] early census (draws a frame): %s\n", EarlyCensus::The().Take(f).c_str());
	}
	char line[2048];
	if (FormatPassStats(line, sizeof(line), frames) > 0) {
		std::fprintf(stderr, "[psm] pass: %s\n", line);
	}
	if (Sync::FormatStats(line, sizeof(line)) > 0) {
		std::fprintf(stderr, "[psm] sync: %s\n", line);
	}
	if (FormatTextureStats(line, sizeof(line), frames) > 0) {
		std::fprintf(stderr, "[psm] tex: %s\n", line);
	}
	if (FormatBindPlanStats(line, sizeof(line), frames) > 0) {
		std::fprintf(stderr, "[psm] bind plan: %s\n", line);
	}
	if (Memory::FormatStats(line, sizeof(line), frames) > 0) {
		std::fprintf(stderr, "[psm] mem: %s\n", line);
	}
	if (Memory::FormatWatchStats(line, sizeof(line), frames) > 0) {
		std::fprintf(stderr, "[psm] watch: %s\n", line);
	}
	if (Upscale::FormatStats(line, sizeof(line)) > 0) {
		std::fprintf(stderr, "[psm] metalfx: %s\n", line);
	}
	Cache::NoteSkipped(draw.skipped_compiling + (compute.left_out - prev_compute.left_out),
	                   draw.pipeline_wait_ns + (compute.wait_ns - prev_compute.wait_ns));
	Cache::Report();
	prev_compute         = compute;
	prev_pass            = pass;
	g.encode_ns          = 0;
	g.last_perf_ns       = now;
	g.last_perf_presents = g.presents;
}

void SetPresentPipeline(id<MTLRenderCommandEncoder> encoder) {
	if (g.present_pq && g.present_pq_pipeline != nil) {
		[encoder setRenderPipelineState:g.present_pq_pipeline];
		[encoder setFragmentBytes:&g.pq_to_sdr length:sizeof(g.pq_to_sdr) atIndex:0];
	} else {
		[encoder setRenderPipelineState:g.present_pipeline];
	}
}

// NPS5_PSM_DUMP_SHOWN (0, a diagnostic): 1, the saved frames (KYTY_DUMP_FRAMES) are what the present pass drew into the
// window's drawable, copied in the present's own command buffer after that pass: the picture the screen gets, not a
// second read of the display buffer in a later command buffer of its own; 2, both (that second read as srcframe_*.bmp).
// The window's drawables are then not framebuffer-only.
int DumpShownMode() {
	static const int mode = static_cast<int>(std::clamp<int64_t>(EnvInt("NPS5_PSM_DUMP_SHOWN", 0), 0, 2));
	return mode;
}

namespace {
// The scaled copy (psm_dump_copy.h) with the present shader; as_shown: the window's picture, shown as it is.
id<MTLTexture> DumpCopy(id<MTLCommandBuffer> cb, id<MTLTexture> source, uint32_t w, uint32_t h, bool as_shown, bool ordered) {
	const bool pq = !as_shown && g.present_pq && g.present_pq_pipeline != nil;
	return EncodeDumpCopy(g.device, cb, source, w, h, pq ? g.present_pq_pipeline : g.present_pipeline, g.present_sampler,
	                      ordered, pq ? &g.pq_to_sdr : nullptr, pq ? sizeof(g.pq_to_sdr) : 0);
}

// Once `cb` completes: `small` as a top-down BGRA BMP <path>/<name>, and the [kyty-dump] line.
void SaveDumpWhenDone(id<MTLCommandBuffer> cb, id<MTLTexture> small, uint32_t w, uint32_t h, std::string path,
                      std::string name, uint64_t present) {
	[cb addCompletedHandler:^(id<MTLCommandBuffer>) {
		std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * 4);
		[small getBytes:pixels.data()
		    bytesPerRow:w * 4
		     fromRegion:MTLRegionMake2D(0, 0, w, h)
		    mipmapLevel:0];
		uint64_t sum = 0;
		for (size_t i = 0; i < pixels.size(); i += 4) {
			sum += pixels[i] + pixels[i + 1] + pixels[i + 2];
		}
		uint8_t header[54] {};
		const uint32_t size = 54 + w * h * 4;
		header[0] = 'B';
		header[1] = 'M';
		std::memcpy(header + 2, &size, 4);
		const uint32_t offset = 54, dib = 40, bpp_planes = 1u | (32u << 16u);
		const int32_t  width = static_cast<int32_t>(w), height = -static_cast<int32_t>(h);
		std::memcpy(header + 10, &offset, 4);
		std::memcpy(header + 14, &dib, 4);
		std::memcpy(header + 18, &width, 4);
		std::memcpy(header + 22, &height, 4);
		std::memcpy(header + 26, &bpp_planes, 4);
		const std::string file = path + "/" + name;
		// The folder is made first; a file that can not be written says so (DumpIo) and gets no "present ... mean" line.
		if (DumpIo::WriteFile(file, {{header, sizeof(header)}, {pixels.data(), pixels.size()}})) {
			std::fprintf(stderr, "[kyty-dump] %s: present %llu, %ux%u, mean %.2f\n", name.c_str(),
			             static_cast<unsigned long long>(present), w, h,
			             static_cast<double>(sum) / (static_cast<double>(w) * h * 3));
		}
	}];
}

// NPS5_PSM_DUMP_SHOWN: in the present's command buffer, right after the present pass drew `shown` (the drawable).
void DumpShown(id<MTLTexture> shown) {
	g.dump_saved = false;
	if (DumpShownMode() == 0 || !g.dump_due || shown == nil || !g.level_file.empty()) {
		return;
	}
	static const bool full = EnvBool("NPS5_PSM_DUMP_FULL", false);
	const uint32_t    w = full ? static_cast<uint32_t>(shown.width) : 960u, h = full ? static_cast<uint32_t>(shown.height) : 540u;
	id<MTLTexture>    small = DumpCopy(CommandBuffer(), shown, w, h, true, false);
	if (small == nil) {
		return;
	}
	char name[64];
	std::snprintf(name, sizeof(name), "frame_%03d.bmp", g.dump_index);
	SaveDumpWhenDone(CommandBuffer(), small, w, h, g.dump_dir, name, g.presents);
	g.dump_saved = true;
}
} // namespace

// 960x540 top-down BGRA BMP of `source` (read back through a scaled copy); NPS5_PSM_DUMP_FULL=1: of its own size (33 MB
// a picture at 4K).
void DumpFrame(id<MTLTexture> source) {
	// NPS5_PSM_CAPTURE_KEY=1: the '=' key's capture (psm_capture.h) comes first, full size, whatever else is asked for.
	auto&      capture  = Capture();
	const bool captured = CaptureOn() && capture.FrameDue(g.presents);
	const bool last     = CaptureOn() && capture.LastFrame(g.presents);
	if (CaptureOn()) {
		// NPS5_PSM_CAPTURE_AT=<present> (tests): as if '=' had been pressed after that present.
		static const int64_t press_at = EnvInt("NPS5_PSM_CAPTURE_AT", 0);
		if (press_at > 0 && g.presents == static_cast<uint64_t>(press_at)) {
			CaptureKeyPresses().fetch_add(1, std::memory_order_relaxed);
		}
		capture.AfterPresent(g.presents, CaptureKeyPresses().load(std::memory_order_relaxed));
		// The passes of the first NPS5_PSM_CAPTURE_PASSES frames: the frame drawn next is dumped pass by pass (as NPS5_PSM_DUMP_FRAME's).
		// PassesDue had no caller, so a capture only ever wrote its final pictures.
		if (capture.PassesDue(g.presents)) {
			DumpArmFrame();
		}
		if (capture.FrameDue(g.presents + 1) && !captured && !last) {
			PSM_LOG("capture %d: the next %d frames and the passes of the first ones go to %s", capture.Number(),
			        static_cast<int>(EnvInt("NPS5_PSM_CAPTURE_FRAMES", 60)), g.dump_dir.c_str());
			SceneSkip::ShowToast("Capturing " + std::to_string(EnvInt("NPS5_PSM_CAPTURE_FRAMES", 60)) + " frames...",
			                     "capture " + std::to_string(capture.Number()) + " (=)");
		}
	}
	if (last) {
		PSM_LOG("captured: capture %d is saved in %s", capture.Number(), g.dump_dir.c_str());
		std::fprintf(stderr, "[capture] captured (%d) in %s\n", capture.Number(), g.dump_dir.c_str());
		SceneSkip::ShowToast("Capture " + std::to_string(capture.Number()) + " saved", "frames are in the run's .capture folder");
	}
	if (source == nil) {
		return;
	}
	// KYTY_DUMP_FRAMES_TRIGGER=<file> (as the Vulkan swapchain's): the file appeared -> it goes, and the next
	// NPS5_PSM_DUMP_BURST frames are saved (within the KYTY_DUMP_FRAMES budget; from the next present on: this one's is decided in PresentTexture).
	static const char* trigger = std::getenv("KYTY_DUMP_FRAMES_TRIGGER");
	if (trigger != nullptr && *trigger != 0 && access(trigger, F_OK) == 0 && unlink(trigger) == 0) {
		g.dump_times.Arm(static_cast<int>(EnvInt("NPS5_PSM_DUMP_BURST", 20)));
	}
	// NPS5_PSM_DUMP_SHOWN: the frame's picture is the window's (DumpShown); =2 also this read of the display buffer.
	const bool shown_too = !captured && g.dump_saved;
	const bool level_pic = !captured && !g.level_file.empty();
	if (!captured) {
		if (!g.dump_due || (DumpShownMode() == 1 && g.dump_saved)) {
			if (g.dump_due && DumpShownMode() == 1) {
				SurfLogDumped();
				g.dump_index++;
				g.dump_left--;
			}
			return;
		}
	}
	static const bool full_word = EnvBool("NPS5_PSM_DUMP_FULL", false);
	const bool        full      = full_word || captured;
	const uint32_t    w = full ? static_cast<uint32_t>(source.width) : 960u, h = full ? static_cast<uint32_t>(source.height) : 540u;
	id<MTLCommandBuffer> cb    = [g.queue commandBuffer];
	// NPS5_PSM_DUMP_ORDERED=0: the read of the display buffer as before 12-13, in a command buffer that waits for nothing
	// (it could show the buffer's picture of two frames before: the A-B-A "repeated frames" of all-frame captures).
	static const bool ordered = EnvBool("NPS5_PSM_DUMP_ORDERED", true);
	id<MTLTexture>       small = DumpCopy(cb, source, w, h, false, ordered && g.hooks_sync);
	if (small == nil) {
		return;
	}
	SurfLogDumped();
	const int index = captured ? capture.Number() : level_pic ? 0 : g.dump_index++;
	if (!captured && !level_pic) {
		g.dump_left--;
	}
	char name[128];
	if (level_pic) {
		std::snprintf(name, sizeof(name), "%s", g.level_file.c_str()); // NPS5_PSM_DUMP_AFTER_LEVEL: own names and budget
	} else if (captured) {
		std::snprintf(name, sizeof(name), "capture%d_p%06llu.bmp", index, static_cast<unsigned long long>(g.presents));
	} else {
		std::snprintf(name, sizeof(name), shown_too || DumpShownMode() != 0 ? "srcframe_%03d.bmp" : "frame_%03d.bmp", index);
	}
	SaveDumpWhenDone(cb, small, w, h, g.dump_dir, name, g.presents);
	if (Guard::WatchSide(cb, "frame dump")) {
		[cb commit];
	}
}

void AttachCompletion(id<MTLCommandBuffer> cb, const char* cause = "?") {
	g_committed.fetch_add(1);
	const uint8_t cause_id = GapCauseOn() ? g_gap_cause.Intern(cause) : 0;
	const double   committed = CACurrentMediaTime(); // the clock of GPUStartTime
	const uint64_t serial    = g_cb_serial;
	const bool     cause_on_ = GapCauseOn();
	[cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
		const bool failed = done.status == MTLCommandBufferStatusError || done.error != nil || Guard::Injected(done);
		if (Fr::On()) {
			const double gpu = done.GPUEndTime - done.GPUStartTime;
			Fr::Complete(serial, gpu > 0 ? static_cast<uint64_t>(gpu * 1e6) : 0, static_cast<uint64_t>(done.status),
			             done.error != nil ? static_cast<int64_t>(done.error.code) : -1, failed,
			             static_cast<uint64_t>(std::max(0.0, CACurrentMediaTime() - committed) * 1e6));
			if (failed) {
				Fr::ErrorDump();
			}
		}
		if (failed) {
			std::fprintf(stderr, "[psm] cberror: %s\n",
			             done.error != nil ? done.error.description.UTF8String : "status error");
			// Out of memory is tolerated up to 32 times a minute (as the Kyty+KK guard does). With the guard its door
			// decides (once a buffer, whichever handler comes first) and the guard leaves the process with its report.
			static std::atomic<uint32_t> oom_count {0};
			static std::atomic<uint64_t> oom_window_ns {0};
			const auto                   verdict = Guard::OnError(done, "frame (device)");
			bool                         fatal   = verdict == Guard::ErrorVerdict::NotGuarded;
			if (fatal && done.error != nil && done.error.code == MTLCommandBufferErrorOutOfMemory) {
				const auto now = NowNs();
				if (now - oom_window_ns.load() > 60ull * 1000000000ull) {
					oom_window_ns.store(now);
					oom_count.store(0);
				}
				fatal = oom_count.fetch_add(1) >= 32;
			}
			if (fatal && EnvBool("NPS5_PSM_CBERROR_EXIT", true)) {
				const bool oom = done.error != nil && done.error.code == MTLCommandBufferErrorOutOfMemory;
				FatalGpu(done.error != nil ? done.error.localizedDescription.UTF8String : "command buffer error",
				         Hybrid::ExitReason::Code(oom ? Hybrid::ExitReason::Reason::GpuMemory : Hybrid::ExitReason::Reason::GpuError));
			}
		}
		const double start = done.GPUStartTime, end = done.GPUEndTime;
		if (end > start) {
			std::lock_guard lock(g_gpu_mutex);
			if (g_gpu_last_end > 0 && start > g_gpu_last_end) {
				const auto ns = static_cast<uint64_t>((start - g_gpu_last_end) * 1e9);
				if (cause_on_) {
					g_gap_cause.Note(cause_id, g_gap_prev_cause, ns, committed < g_gpu_last_end);
				}
				if (committed < g_gpu_last_end) {
					g_gpu_gaps.queued++;
					g_gpu_gaps.queued_ns += ns;
				} else {
					g_gpu_gaps.late++;
					g_gpu_gaps.late_ns += ns;
				}
			}
			g_gap_prev_cause  = cause_id;
			const double from = start > g_gpu_last_end ? start : g_gpu_last_end;
			if (end > from) {
				g_gpu_busy_ns.fetch_add(static_cast<uint64_t>((end - from) * 1e9));
				g_counters.gpu_busy_ns.fetch_add(static_cast<uint64_t>((end - from) * 1e9), std::memory_order_relaxed);
				g_gpu_last_end = end;
			}
		}
		g_completed.fetch_add(1);
	}];
}

uint64_t PassDraws() {
	const auto counters = GetPassCounters();
	return counters.passes + counters.continued;
}

// NPS5_PSM_PASS_COMMIT=<frames> (off by default, at most 20), from present NPS5_PSM_PASS_COMMIT_AT
// (700; -n: the first frame after one of n draws, a level's start) on: the GPU time of every encoder, from
// command buffer times only (no timestamp queries). After a GPU stall the first "pass-rec" line without its
// "pass-time" is what the GPU hangs in.
// Each encoder gets a command buffer of its own. They stay ONE tick, which the last one carries, so
// labels, waits and the life of upload memory do not change.
bool PassCommit() {
	static const int64_t frames = std::min<int64_t>(EnvInt("NPS5_PSM_PASS_COMMIT", 0), 20);
	if (frames <= 0) {
		return false;
	}
	static int64_t at  = EnvInt("NPS5_PSM_PASS_COMMIT_AT", 700);
	const auto     now = static_cast<int64_t>(g.presents);
	if (at < 0) {
		static int64_t  frame = now;
		static uint64_t before = PassDraws();
		if (now != frame) {
			const auto draws = PassDraws();
			if (draws - before >= static_cast<uint64_t>(-at) * static_cast<uint64_t>(now - frame)) {
				PSM_LOG("pass commit: from frame %lld, after one of %llu draws", static_cast<long long>(now),
				        static_cast<unsigned long long>(draws - before));
				at = now;
			}
			frame  = now;
			before = draws;
		}
	}
	return at >= 0 && now >= at && now < at + frames;
}

void SplitCommandBuffer(std::string label) {
	if (g.cb == nil) {
		return;
	}
	CommitUploads();
	Memory::CommitResidency();
	static uint64_t serial = 0;
	const uint64_t  index  = ++serial;
	const uint64_t  frame  = g.presents;
	const uint64_t  tick   = Sync::CurrentTick();
	// Right after the pass's own NPS5_PSM_PASSLOG / NPS5_PSM_CSLOG line: `index` joins the two.
	PSM_LOG("pass-rec %llu: %s", static_cast<unsigned long long>(index), label.c_str());
	Fr::Commit(g_cb_serial, tick, Fr::CauseSplit);
	[g.cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
		static double first = 0, last = 0;
		const double  start = done.GPUStartTime, end = done.GPUEndTime;
		double        alone = 0, from_first = 0;
		{
			std::lock_guard lock(g_gpu_mutex);
			if (first == 0) {
				first = start;
			}
			alone      = std::max(0.0, end - std::max(start, last));
			last       = std::max(last, end);
			from_first = start - first;
		}
		PSM_LOG("pass-time %llu f%llu t%llu: start %.4f ms, took %.4f ms, alone %.4f ms | %s",
		        static_cast<unsigned long long>(index), static_cast<unsigned long long>(frame),
		        static_cast<unsigned long long>(tick), from_first * 1e3, (end - start) * 1e3,
		        alone * 1e3, label.c_str());
	}];
	AttachCompletion(g.cb, "split");
	if (Guard::Watch(g.cb) || !Guard::Leaving()) {
		{
			OpTime::Scope op(OpTime::Op::CbCommit);
			[g.cb commit];
		}
	}
	g.cb = nil;
	(void)CommandBuffer(); // the tick is still open: waits look for an open command buffer
}

void EndComputeBlit() {
	if (g.compute != nil) {
		Merge::FlushRun("encoder end"); // KYTY_DISPATCH_MERGE: a held run goes into the encoder before it ends
		if (g.hooks_sync) {
			Sync::OnComputeEncoderEnd(g.compute);
		}
		const std::string label = PassCommit() ? g.compute.label.UTF8String : "";
		[g.compute endEncoding];
		g.compute = nil;
		if (!label.empty()) {
			SplitCommandBuffer(label + " " + (g.pass_note.empty() ? "fills" : g.pass_note));
		}
		g.pass_note.clear();
	}
	if (g.blit != nil) {
		if (g.hooks_sync) {
			Sync::OnBlitEncoderEnd(g.blit);
		}
		[g.blit endEncoding];
		g.blit = nil;
		if (PassCommit()) {
			SplitCommandBuffer("blit");
		}
	}
}

} // namespace

void Unsupported(const char* what) {
	g_unsupported_total.fetch_add(1, std::memory_order_relaxed);
	std::lock_guard lock(g_unsupported_mutex);
	const auto      count = ++g_unsupported[what];
	if (count <= 4) {
		std::fprintf(stderr, "[psm] unsupported: %s\n", what);
	}
}
uint64_t UnsupportedTotal() noexcept { return g_unsupported_total.load(std::memory_order_relaxed); }

void FatalGpu(const char* why, int code) {
	namespace Why = Hybrid::ExitReason;
	std::fprintf(stderr, "[psm] fatal: %s\n", why);
	Fr::FatalDump("gpufatal"); // before the guard's report and exit
	if (Guard::Fatal(why)) { // with a guard: its report of what was in flight, the deny entry, exit 88
		sleep(2);            // (another thread is in it already: it leaves, with what it knows)
	}
	const auto get = [](const char* name) { return std::getenv(name); };
	for (const auto reason: {Why::Reason::GpuStall, Why::Reason::GpuError, Why::Reason::GpuMemory}) {
		if (Why::Code(reason) == code) {
			(void)Why::Say(reason, std::string("(no guard) ") + why, Why::Path(get, Why::GuardDir(get)));
		}
	}
	_exit(code);
}

Counters& GetCounters() noexcept { return g_counters; }

id<MTLDevice>       Device() noexcept { return g.device; }
id<MTLCommandQueue> Queue() noexcept { return g.queue; }
CAMetalLayer*       Layer() noexcept { return g.layer; }
bool                DeviceReady() noexcept { return g.ready; }
bool                HasAtomic64() noexcept {
	id<MTLDevice> device = g.device != nil ? g.device : MTLCreateSystemDefaultDevice();
	return [device supportsFamily:MTLGPUFamilyApple9];
}
bool                CommandBufferOpen() noexcept { return g.cb != nil; }

// The window's size (the main thread): the picture's from the next frame on.
static std::atomic<uint64_t> g_window_pixels {0}; // width << 32 | height; 0: as the layer was made

void SetLayerSize(double width, double height, double scale) {
	const double w = std::round(width * scale), h = std::round(height * scale);
	if (!(w >= 1.0 && h >= 1.0 && w <= 16384.0 && h <= 16384.0)) {
		return;
	}
	g_window_pixels.store(static_cast<uint64_t>(w) << 32u | static_cast<uint64_t>(h), std::memory_order_relaxed);
	if (g.layer != nil && g.layer.contentsScale != scale) {
		g.layer.contentsScale = scale; // (the messages' text)
	}
}

static void FollowWindow() {
	static uint64_t followed = 0;
	const auto      pixels   = g_window_pixels.load(std::memory_order_relaxed);
	if (pixels == followed) {
		return;
	}
	followed          = pixels;
	const CGSize size = CGSizeMake(static_cast<double>(pixels >> 32u), static_cast<double>(pixels & 0xffffffffu));
	if (!CGSizeEqualToSize(g.layer.drawableSize, size)) {
		g.layer.drawableSize = size;
		PSM_LOG("window: %.0fx%.0f pixels", size.width, size.height);
	}
}

// psm_seam.mm: sets the layer once the window exists.
void SetLayer(CAMetalLayer* layer) {
	g.layer = layer;
	if (layer != nil) {
		layer.device             = g.device;
		layer.pixelFormat        = MTLPixelFormatBGRA8Unorm;
		layer.framebufferOnly    = DumpShownMode() == 0; // NPS5_PSM_DUMP_SHOWN reads the drawable
		layer.displaySyncEnabled = EnvBool("NPS5_PSM_VSYNC", false);
		// Paced: one on the screen, one waiting for its place, one to draw into.
		const bool paced = PacingOwn() || (PacingOn() && (g_limit_milli.Get() != 0 || g_limit.Get() != 0 || g_pacer.Get() != 0));
		layer.maximumDrawableCount = EnvInt("NPS5_PSM_DRAWABLES", paced ? 3 : 2) >= 3 ? 3 : 2;
		layer.allowsNextDrawableTimeout = YES;
	}
}

// Before anything of this library reads a word.
[[gnu::constructor(101)]] static void ApplyFastWords() {
	const auto get = [](const char* name) { return std::getenv(name); };
	const auto set = [](const char* name, const char* value) { (void)::setenv(name, value, 1); };
	const auto ignored = Settings::Apply(get, set);
	if (ignored.guard) {
		PSM_LOG("NPS5_PSM_GUARD*=0 is for this renderer's own tests: the guard stays on");
	}
	if (ignored.mesh) {
		PSM_LOG("NPS5_PSM_NATIVE_MESH_INDIRECT=3 is ignored without NPS5_PSM_MESH_SAFE=1");
	}
}

// The same for a title whose plants stand still: the words, and the rows of its wind programs.
[[gnu::constructor(101)]] static void ApplyPlants() {
	const auto* title = Plants::Apply([](const char* name) { return std::getenv(name); },
	                                  [](const char* name, const char* value) { (void)::setenv(name, value, 1); });
	if (title != nullptr) {
		Plants::g_title = title->id;
		FoliageLever::SetDefaultRows(Plants::Rows(*title));
	}
}

static void MemExtraForRecorder(FlightRec::MemExtra& e) {
	const auto ds      = LibKernel::Memory::GetDebugStats();
	e.direct_alloc_mb  = ds.direct_allocated >> 20u;
	e.direct_mapped_mb = ds.direct_mapped >> 20u;
	e.flexible_mb      = ds.flexible_used >> 20u;
	e.value            = ds.direct_total >> 20u;
}

void SetupCodegen(); // psm_seam_codegen.cpp (once)

void InitDevice() {
	if (g.ready) {
		return;
	}
	g.device = MTLCreateSystemDefaultDevice();
	if (g.device == nil) {
		FatalGpu("no Metal device");
	}
	g.queue = [g.device newCommandQueueWithMaxCommandBufferCount:512];
	PSM_LOG("device: %s (psmetal direct Metal renderer)%s", g.device.name.UTF8String,
	        EnvBool("NPS5_PSM_FAST", false) ? ", NPS5_PSM_FAST" : "");
	if (EnvBool("NPS5_PSM_PLAY", false)) {
		std::string words;
		for (const char* name: {"NPS5_PSM_GUARD_ON", "NPS5_PSM_NATIVE_MESH_INDIRECT", "NPS5_PSM_LABELS", "NPS5_PSM_LINK", "NPS5_PSM_BINDLESS",
		                        "NPS5_PSM_LIST", "NPS5_PSM_LODSTATS", "NPS5_PSM_FLIP_NOW", "NPS5_PSM_FRAME_DONE", "NPS5_PSM_TOUCHED", "NPS5_PSM_BLOCK_VIEWS",
		                        "NPS5_PSM_PACING", "KYTY_METALFX", "KYTY_METALFX_PASS", "KYTY_SHARPEN", "KYTY_MACOS_MENUBAR"}) {
			if (const char* value = std::getenv(name); value != nullptr && *value != 0) {
				const bool own = std::strncmp(name, "NPS5_PSM_", std::strlen("NPS5_PSM_")) == 0;
				words += std::string(" ") + (own ? name + std::strlen("NPS5_PSM_") : name) + "=" + value;
			}
		}
		PSM_LOG("NPS5_PSM_PLAY:%s", words.c_str());
	}
	if (Plants::g_title != nullptr) {
		const char* steps = std::getenv("KYTY_WIND_STEPS");
		PSM_LOG("plants: %s has no wind sway by default, KYTY_WIND_STEPS=%s", Plants::g_title, steps != nullptr ? steps : "");
	}
	g.hooks_sync = EnvBool("NPS5_PSM_FENCES", true);
	g.dump_left  = static_cast<int>(EnvInt("KYTY_DUMP_FRAMES", 0));
	CaptureOn() = EnvBool("NPS5_PSM_CAPTURE_KEY", false);
	Capture().Configure(static_cast<int>(EnvInt("NPS5_PSM_CAPTURE_FRAMES", 60)), static_cast<int>(EnvInt("NPS5_PSM_CAPTURE_PASSES", 2)));
	if (CaptureOn()) {
		PSM_LOG("capture key: '=' saves the next %lld frames and the passes of %lld of them in %s",
		        static_cast<long long>(EnvInt("NPS5_PSM_CAPTURE_FRAMES", 60)), static_cast<long long>(EnvInt("NPS5_PSM_CAPTURE_PASSES", 2)),
		        std::getenv("KYTY_DUMP_DIR") != nullptr ? std::getenv("KYTY_DUMP_DIR") : ".");
	}
	g.dump_times.Init(std::getenv("NPS5_PSM_DUMP_AT"), static_cast<int>(EnvInt("NPS5_PSM_DUMP_BURST", 20)),
	                  static_cast<int>(EnvInt("KYTY_DUMP_FRAMES_EVERY", 1)));
	{
		// NPS5_PSM_LEVEL_START=1 (off): the level-start line; NPS5_PSM_DUMP_AFTER_LEVEL=+3,+8,+f120,level=<name>,max=<n>
		// (off): pictures after each level start (psm_level_start.h). NPS5_PSM_LEVEL_SOURCE=auto|scene|generic.
		const char* spec = std::getenv("NPS5_PSM_DUMP_AFTER_LEVEL");
		g.level_dumps.Init(spec);
		g.level_capture.Init(std::getenv("NPS5_PSM_CAPTURE_AFTER_LEVEL"));
		g.level_on = EnvBool("NPS5_PSM_LEVEL_START", false) || g.level_dumps.On() || g.level_capture.On();
		if (g.level_on) {
			LevelRule rule;
			rule.min_draws     = static_cast<uint32_t>(std::max<int64_t>(1, EnvInt("NPS5_PSM_LEVEL_MIN_DRAWS", rule.min_draws)));
			rule.stable_frames = static_cast<int>(std::max<int64_t>(1, EnvInt("NPS5_PSM_LEVEL_STABLE_FRAMES", rule.stable_frames)));
			rule.stable_s      = static_cast<double>(EnvInt("NPS5_PSM_LEVEL_STABLE_MS", static_cast<int64_t>(rule.stable_s * 1000))) / 1000.0;
			rule.load_s        = static_cast<double>(EnvInt("NPS5_PSM_LEVEL_LOAD_MS", static_cast<int64_t>(rule.load_s * 1000))) / 1000.0;
			rule.max_dt_ms     = static_cast<double>(EnvInt("NPS5_PSM_LEVEL_MAX_DT_MS", static_cast<int64_t>(rule.max_dt_ms)));
			const char* src    = std::getenv("NPS5_PSM_LEVEL_SOURCE");
			g.level_scene_only   = src != nullptr && std::strcmp(src, "scene") == 0;
			g.level_generic_only = src != nullptr && std::strcmp(src, "generic") == 0;
			rule.named           = g.level_scene_only;
			g.level_det.Init(rule);
			g.level_det.SetDefaultName(MapArg(std::getenv("NPS5_GUEST_ARGS")));
			g.level_t0 = CACurrentMediaTime();
			PSM_LOG("level start: on (source %s), pictures \"%s\"", src != nullptr ? src : "auto", spec != nullptr ? spec : "");
		}
	}
	if (const char* dir = std::getenv("KYTY_DUMP_DIR"); dir != nullptr) {
		g.dump_dir = dir;
	} else {
		g.dump_dir = ".";
	}
	if (!DumpIo::EnsureDir(g.dump_dir)) { // made now: a missing KYTY_DUMP_DIR must not eat the first capture
		std::fprintf(stderr, "[kyty-dump] FAILED to make the dump folder %s: %s\n", g.dump_dir.c_str(), std::strerror(errno));
	}
	if (GuardOn()) {
		Guard::Init(g.device);
		PSM_LOG("guard: on");
	} else {
		PSM_LOG("**** THE GPU GUARD IS OFF (NPS5_PSM_GUARD_ON=0): work that hangs this GPU hangs the machine. For tests only. ****");
	}
	BuildPresentPipeline();

	Memory::Timeline timeline {};
	timeline.current = [] { return Sync::CurrentTick(); };
	timeline.completed = [] { return Sync::KnownGpuTick(); };
	timeline.wait         = [](uint64_t tick) { Sync::Wait(tick, Sync::WaitReason::CpuRead); };
	Memory::SetTimeline(timeline);
	Memory::Init(g.device, g.queue);
	Sync::Initialize();
	Records::Init();
	if (EnvInt("NPS5_PSM_NATIVE_MESH_INDIRECT", 0) == 4) { // meshnow K5: mode 4's kernels before the first frame
		const auto begin = NowNs();
		PrebuildMeshKernels();
		Records::Prebuild();
		PSM_LOG("mesh indirect mode 4: driver kernels built at start (%.1f ms)", static_cast<double>(NowNs() - begin) / 1e6);
	}
	Compute::MarkBuiltinsReady();
	Early::Init();
	TextureInit(g.device, g.queue);
	Upscale::Init();
	std::string cache_dir;
	if (const char* dir = std::getenv("NPS5_PSM_CACHE_DIR"); dir != nullptr) {
		cache_dir = dir;
	} else if (const char* home = std::getenv("HOME"); home != nullptr) {
		cache_dir = std::string(home) + "/Library/Caches/nps5-psm";
	}
	std::string title;
	(void)Loader::SystemContentParamSfoGetString("TITLE_ID", &title);
	// The recompiler's host state before anything translates or keys the program cache: the prepare
	// threads started below do both, and SetupCodegen ran only after InitDevice before (a prepare run's
	// identity then lacked bindless_images/no_vertex_subgroups/no_ps_per_vertex/ps_per_vertex_unpack1/
	// skipbuf, so the next run refused its programs.bin, and its programs were built without that state).
	SetupCodegen();
	Cache::Open(cache_dir, title);
	InitShaders(g.device, cache_dir);
	if (Cache::IsOpen()) { // (before the prepare looks up a stored text: psm_cache.h CodegenAbi, StoreBaseCodegen)
		const auto current = ProgramCodegenTag();
		const auto base    = current == 0 ? 0 : Cache::StoreBaseCodegen(Cache::TitleFile("").parent_path() / "store", current, ProgramFileIdentityAtOpen());
		SetShaderCodegen(Cache::KeyCodegen(base, current), current, base);
	}
	if (Cache::IsOpen()) {
		InitPipelines(cache_dir.c_str());
		Cache::StartPrepare(Compute::PrepareKernel, Cache::PipelineListLoader(), Compute::WarmKernel, GuestCode::PrepareLoader());
	}
	Cache::StartCard();
	StartWatchdog();
	StartStallWatch();
	FlightRec::SetMemExtraProvider(&MemExtraForRecorder); // the 1 Hz EvMemExtra (swapchain.cpp's on the Vulkan path)
	g.ready = true;
}

void ShutdownDevice() {
	if (!g.ready) {
		return;
	}
	StopStallWatch(); // first: shutdown waits are no stall, injected holds return
	Commit("shutdown");
	Cache::StopPrepare();
	DrawShutdown();
	Cache::Close();
	Compute::Shutdown();
	Sync::Shutdown();
	ShutdownShaders();
	g.ready = false;
}

id<MTLCommandBuffer> CommandBuffer() {
	CheckOwner("CommandBuffer");
	if (g.cb == nil) {
		MTLCommandBufferDescriptor* desc = [MTLCommandBufferDescriptor new];
		desc.retainedReferences          = EnvBool("NPS5_PSM_RETAIN", true);
		// NPS5_PSM_CB_DIAG: 1 (on) a GPU error names the encoders that failed; 2 measures what that costs:
		// on and off in turns of 100 frames.
		static const int64_t diag = EnvInt("NPS5_PSM_CB_DIAG", 1);
		desc.errorOptions = diag == 1 || (diag == 2 && (g.presents / 100u) % 2u == 0)
		                        ? MTLCommandBufferErrorOptionEncoderExecutionStatus
		                        : MTLCommandBufferErrorOptionNone;
		g.cb = [g.queue commandBufferWithDescriptor:desc];
		g_cb_serial++;
		BeginCommandBuffer(g.cb);
	}
	return g.cb;
}

static bool g_keep_held = false;

void KeepHeldForNextPass() noexcept { g_keep_held = true; }

id<MTLRenderCommandEncoder> BeginRenderPass(MTLRenderPassDescriptor* descriptor) {
	CheckOwner("BeginRenderPass");
	Merge::FlushRun("pass");
	if (const bool keep = std::exchange(g_keep_held, false); Sync::HoldsDispatches() && !keep) [[unlikely]] { // they waited for the pass before
		(void)ComputeEncoder();
	}
	EndComputeBlit();
	if (g.render != nil) {
		EndRenderPass();
	}
	{
		static uint64_t serial = 0;
		id<MTLTexture>  c0     = descriptor.colorAttachments[0].texture;
		id<MTLTexture>  z      = descriptor.depthAttachment.texture;
		NSString*       label  = [NSString stringWithFormat:@"render %llu p%llu %lux%lu c0fmt %lu z %d",
		                                                   (unsigned long long)++serial,
		                                                   (unsigned long long)g.presents,
		                                                   (unsigned long)(c0 != nil ? c0.width : z.width),
		                                                   (unsigned long)(c0 != nil ? c0.height : z.height),
		                                                   (unsigned long)(c0 != nil ? c0.pixelFormat : 0),
		                                                   z != nil ? 1 : 0];
		g.render       = GpuTime::TsRender(CommandBuffer(), descriptor, label.UTF8String);
		g.render.label = label;
	}
	g_counters.render_passes.fetch_add(1, std::memory_order_relaxed);
	if (Fr::On()) {
		static uint64_t fr_serial = 0;
		uint8_t         codes[10] {};
		uint64_t        count = 0;
		for (uint32_t i = 0; i < 8; i++) {
			MTLRenderPassColorAttachmentDescriptor* a = descriptor.colorAttachments[i];
			if (a.texture != nil) {
				codes[i] = static_cast<uint8_t>(Fr::LoadCode(static_cast<int>(a.loadAction)));
				count++;
			}
		}
		if (descriptor.depthAttachment.texture != nil) {
			codes[8] = static_cast<uint8_t>(Fr::LoadCode(static_cast<int>(descriptor.depthAttachment.loadAction)));
			count++;
		}
		if (descriptor.stencilAttachment.texture != nil) {
			codes[9] = static_cast<uint8_t>(Fr::LoadCode(static_cast<int>(descriptor.stencilAttachment.loadAction)));
			count++;
		}
		id<MTLTexture> c0 = descriptor.colorAttachments[0].texture;
		id<MTLTexture> sz = c0 != nil ? c0 : descriptor.depthAttachment.texture;
		Fr::Encoder(Fr::KindRender, ++fr_serial,
		            Fr::PackSize(c0 != nil ? c0.pixelFormat : 0, sz != nil ? sz.width : 0, sz != nil ? sz.height : 0),
		            Fr::PackLoads(codes, count), g.presents);
	}
	DumpPassBegin(descriptor);
	if (PassCommit()) {
		g.pass_draws = PassDraws();
	}
	if (g.hooks_sync) {
		Sync::OnRenderEncoderBegin(g.render);
	}
	return g.render;
}

void EndRenderPass() {
	CheckOwner("EndRenderPass");
	if (g.render != nil) {
		if (g.hooks_sync) {
			Sync::OnRenderEncoderEnd(g.render);
		}
		const std::string label = PassCommit() ? g.render.label.UTF8String : "";
		[g.render endEncoding];
		g.render = nil;
		DumpPassEnd(g.cb);
		if (!label.empty()) {
			SplitCommandBuffer(label + " draws " + std::to_string(PassDraws() - g.pass_draws));
		}
	}
}

// NPS5_PSM_GPU_TS_SPLIT=1 (default off, needs NPS5_PSM_GPU_TS): in a capture frame every dispatch gets an encoder of its
// own, so the report times each program alone (the frame's overlap between dispatches is lost: the sum is above a normal frame).
bool TsSplit() {
	static const bool on = EnvInt("NPS5_PSM_GPU_TS_SPLIT", 0) != 0;
	return on && g_ts.frame != nullptr;
}

bool PassTimesWanted() noexcept { return PassCommit() || TsSplit(); }

void NoteDispatch(const char* what) {
	EndComputeBlit(); // what is open is not this dispatch
	g.pass_note = what;
}

void EndDispatch() { EndComputeBlit(); }

id<MTLRenderCommandEncoder> RenderEncoder() noexcept { return g.render; }

// NPS5_PSM_CS_WHY=1 (diagnostic, off): who opens the compute encoders, by the function that called ComputeEncoder; the top
// ones are logged every 10,000 encoders.
static void NoteComputeCaller(void* from) {
	static std::unordered_map<void*, uint64_t> counts;
	static uint64_t                            total = 0;
	counts[from]++;
	if (++total % 10000 != 0) {
		return;
	}
	std::vector<std::pair<uint64_t, void*>> top;
	for (const auto& [at, n]: counts) {
		top.push_back({n, at});
	}
	std::ranges::sort(top, std::greater<>());
	std::string line;
	for (size_t i = 0; i < top.size() && i < 8; i++) {
		Dl_info info {};
		const bool known = dladdr(top[i].second, &info) != 0 && info.dli_sname != nullptr;
		line += " " + std::to_string(top[i].first) + "x " + (known ? info.dli_sname : "?") + "+" +
		        std::to_string(known ? static_cast<char*>(top[i].second) - static_cast<char*>(info.dli_saddr) : 0);
	}
	PSM_LOG("cs-why (%llu encoders):%s", static_cast<unsigned long long>(total), line.c_str());
	counts.clear();
}

id<MTLComputeCommandEncoder> OpenComputeEncoder() noexcept { return g.compute; }

id<MTLComputeCommandEncoder> ComputeEncoder() {
	CheckOwner("ComputeEncoder");
	Merge::OnComputeEncoderAsked(); // KYTY_DISPATCH_MERGE: what else asks for the encoder comes behind a held run
	static const bool why = EnvBool("NPS5_PSM_CS_WHY", false);
	void* const       from = why ? __builtin_return_address(0) : nullptr;
	const bool loose = Sync::TakeLoose();
	if (g.compute != nil && Sync::KeepsCompute(loose)) {
		return g.compute;
	}
	if (PassOpen()) {
		EndPass(EndReason::Compute);
	}
	EndRenderPass();
	EndComputeBlit();
	NotePassLog("compute encoder");
	{
		static uint64_t serial = 0;
		NSString*       label  = [NSString stringWithFormat:@"compute %llu p%llu",
		                                                   (unsigned long long)++serial,
		                                                   (unsigned long long)g.presents];
		g.compute       = GpuTime::TsCompute(CommandBuffer(), label.UTF8String,
		                                     Sync::OpenConcurrent() ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial);
		g.compute.label = label;
	}
	g_counters.compute_encoders.fetch_add(1, std::memory_order_relaxed);
	if (why) [[unlikely]] {
		NoteComputeCaller(from);
	}
	if (Fr::On()) {
		static uint64_t fr_serial = 0;
		Fr::Encoder(Fr::KindCompute, ++fr_serial, 0, 0, g.presents);
	}
	if (loose) {
		Sync::BeginsLoose();
	}
	if (g.hooks_sync) {
		Sync::OnComputeEncoderBegin(g.compute);
	}
	return g.compute;
}

id<MTLBlitCommandEncoder> BlitEncoder() {
	CheckOwner("BlitEncoder");
	Merge::FlushRun("blit");
	if (g.blit != nil) {
		return g.blit;
	}
	if (Sync::HoldsDispatches()) [[unlikely]] {
		(void)ComputeEncoder();
	}
	if (PassOpen()) {
		EndPass(EndReason::Blit);
	}
	EndRenderPass();
	EndComputeBlit();
	NotePassLog("blit encoder");
	g.blit = GpuTime::TsBlit(CommandBuffer(), "blit");
	g.blit.label = @"blit";
	g_counters.blit_encoders.fetch_add(1, std::memory_order_relaxed);
	if (Fr::On()) {
		static uint64_t fr_serial = 0;
		Fr::Encoder(Fr::KindBlit, ++fr_serial, 0, 0, g.presents);
	}
	if (g.hooks_sync) {
		Sync::OnBlitEncoderBegin(g.blit);
	}
	return g.blit;
}

void EndEncoders() {
	if (PassOpen()) {
		EndPass(EndReason::Commit);
	}
	if (Sync::HoldsDispatches()) [[unlikely]] {
		(void)ComputeEncoder();
	}
	EndRenderPass();
	EndComputeBlit();
}

uint64_t Commit(const char* cause) {
	CheckOwner("Commit");
	(void)cause;
	if (g.cb == nil) {
		return 0;
	}
	Sync::FlushQueryResults();
	EndEncoders();
	NotePassLog("commit");
	CommitUploads();
	Memory::CommitResidency();
	const uint64_t tick = Sync::OnCommit(g.cb);
	if (Fr::On()) {
		Fr::Commit(g_cb_serial, tick,
		           std::strcmp(cause, "frame") == 0 ? Fr::CauseFrame : std::strcmp(cause, "present") == 0 ? Fr::CausePresent : Fr::CauseOther);
	}
	AttachCompletion(g.cb, cause);
	// Held back while the GPU stalls: a tick that is never committed never completes.
	bool watched = !GuardOn() || Guard::Watch(g.cb);
	while (!watched && Guard::AwaitRecovery()) {
		watched = Guard::Watch(g.cb);
	}
	if (!watched) {
		// The guard has stopped the renderer: nothing more goes to the GPU; the process ends.
		g.cb = nil;
		return tick;
	}
	{
		OpTime::Scope op(OpTime::Op::CbCommit);
		[g.cb commit];
	}
	g.cb = nil;
	g_counters.commits.fetch_add(1, std::memory_order_relaxed);
	return tick;
}

// The scene the runtime says the game is in (nps5_vfs_current_scene), "" without one.
static std::string RuntimeScene() {
	using Fn             = const char* (*)();
	static const auto fn = reinterpret_cast<Fn>(::dlsym(RTLD_DEFAULT, "nps5_vfs_current_scene"));
	std::string       out;
	if (fn != nullptr) {
		if (const char* name = fn(); name != nullptr) {
			for (; *name > ' ' && *name < 127 && out.size() < 64; name++) out += *name;
		}
	}
	return out;
}

// NPS5_PSM_LEVEL_START=1 / NPS5_PSM_DUMP_AFTER_LEVEL=...: once per present; "[psm] level start: <name|?> t=<s> flip=<n>
// source=<signal>" once per level (psm_level_start.h); g.level_file names this present's picture, if one is due.
static void LevelTick() {
	g.level_file.clear();
	if (!g.level_on) return;
	const double now     = CACurrentMediaTime();
	const uint64_t draws = DrawsEncodedTotal();
	LevelFrame     f;
	f.t     = now - g.level_t0;
	f.flip  = g.presents;
	f.dt_ms = g.presents <= 1 ? 0.0 : (now - g.level_last) * 1000.0;
	f.draws = static_cast<uint32_t>(draws - g.level_draws);
	g.level_last  = now;
	g.level_draws = draws;
	if (!g.level_generic_only) {
		if (std::string scene = RuntimeScene(); !scene.empty() && scene != g.level_scene) {
			g.level_scene = scene;
			g.level_det.Hint(scene, "scene");
		}
	}
	LevelEvent e;
	if (g.level_det.Frame(f, e)) {
		std::fprintf(stderr, "[psm] level start: %s t=%.1f flip=%llu source=%s\n", e.name.empty() ? "?" : e.name.c_str(), e.t,
		             static_cast<unsigned long long>(e.flip), e.source);
		g.level_dumps.Level(e);
		g.level_capture.Level(e);
	}
	LevelDump d;
	if (g.level_dumps.Due(f.t, f.flip, d)) g.level_file = d.file;
	if (g.level_capture.On()) {
		// The captured frame's own picture wins over a timed one of the same present.
		std::string picture;
		if (g.level_capture.Tick(f.t, f.flip, picture)) {
			std::fprintf(stderr, "[psm] level capture: the frame after present %llu (t=%.2f)\n", static_cast<unsigned long long>(g.presents), f.t);
			DumpArmFrame();
		}
		if (!picture.empty()) g.level_file = picture;
	}
}

void PresentTexture(id<MTLTexture> texture) {
	NoteTextureUsed(texture);
	g.presents++;
	g_counters.presents.fetch_add(1, std::memory_order_relaxed);
	Cache::NoteFrame(NowNs());
	if (texture != nil) {
		g_counters.picture.store(static_cast<uint64_t>(texture.width) << 32u | texture.height, std::memory_order_relaxed);
	}
	Cache::FollowScene();
	LevelTick();
	g.dump_due   = texture != nil && ((g.dump_left > 0 && g.dump_times.Due(g.presents, CACurrentMediaTime())) || !g.level_file.empty());
	if (texture == nil) g.level_file.clear();
	g.dump_saved = false;
	if (g.layer != nil && g.present_pipeline != nil) {
		@autoreleasepool {
			EndEncoders();
			// The frame's work goes to the GPU before this thread may block for a drawable.
			static const bool split = EnvBool("NPS5_PSM_PRESENT_SPLIT", true);
			// NPS5_PSM_PRESENT_AFTER_FRAME=1 (off): the present waits on the GPU for the frame's last command buffer
			// (psm_present_order.h); the CPU does not wait.
			static FrameGate gate(split && EnvBool("NPS5_PSM_PRESENT_AFTER_FRAME", false) ? g.device : nil);
			gate.FrameEnd(gate.On() ? CommandBuffer() : nil);
			if (split) {
				Commit("frame");
			}
			gate.PresentStart(gate.On() ? CommandBuffer() : nil);
			FollowWindow();
			const auto          asked    = NowNs();
			id<CAMetalDrawable> drawable = [g.layer nextDrawable];
			g_drawable_ns.fetch_add(NowNs() - asked, std::memory_order_relaxed);
			if (drawable != nil) {
				const auto window_w = static_cast<uint32_t>(drawable.texture.width);
				const auto window_h = static_cast<uint32_t>(drawable.texture.height);
				const auto place    = texture == nil || Config::StretchEnabled()
				                          ? PresentRect {0, 0, window_w, window_h}
				                          : FitPicture(texture.width, texture.height, window_w, window_h);
				const bool whole    = place.width == window_w && place.height == window_h;
				// NPS5_PSM_PRESENT_MFX: a buffer shown larger than it is, scaled by MetalFX spatial first (before the pass).
				id<MTLTexture> shown_picture = Upscale::ForPresent(texture, place.width, place.height);
				MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
				pass.colorAttachments[0].texture     = drawable.texture;
				pass.colorAttachments[0].loadAction  =
				    texture != nil && whole ? MTLLoadActionDontCare : MTLLoadActionClear;
				pass.colorAttachments[0].clearColor  = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
				pass.colorAttachments[0].storeAction = MTLStoreActionStore;
				id<MTLRenderCommandEncoder> enc = GpuTime::TsRender(CommandBuffer(), pass, "present");
				if (g.hooks_sync) {
					Sync::OnRenderEncoderBegin(enc);
				}
				if (texture != nil) {
					[enc setViewport:MTLViewport {static_cast<double>(place.x), static_cast<double>(place.y), static_cast<double>(place.width),
					                              static_cast<double>(place.height), 0.0, 1.0}];
					SetPresentPipeline(enc);
					[enc setFragmentTexture:shown_picture atIndex:0];
					[enc setFragmentSamplerState:g.present_sampler atIndex:0];
					[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
				}
				if (g.hooks_sync) {
					Sync::OnRenderEncoderEnd(enc);
				}
				[enc endEncoding];
				DumpShown(drawable.texture);
				const double interval = PaceInterval();
				PaceLayer(g.layer, interval);
				Present(drawable, interval);
			}
		}
	}
	if (g_ts.frame != nullptr) {
		TsEnd(CommandBuffer()); // the frame's last command buffer
	}
	Commit("present");
	Fr::Present(g.presents); // EvPsmFrame + the recorder's present (gap/slow-frame triggers)
	TsBegin();
	Sync::BoundFrames();
	DumpTextureQueue();
	DumpFrame(texture);
	DrawFrameEnd();
	Records::FrameEnd();
	Early::FrameEnd();
	Upscale::FrameEnd();
	Messages::FrameEnd();
	TextureFrameEnd();
	ClearLogFrame();
	Memory::FrameEnd();
	LongFrameLine();
	PerfLine();
}

void PresentGuestBuffer(uint64_t address, uint32_t width, uint32_t height, uint32_t pitch,
                        uint32_t guest_format, bool swap_red_blue, bool hdr) {
	(void)pitch;
	(void)guest_format;
	static const bool convert = PqToSdrEnabled();
	g.present_pq              = hdr && convert;
	static bool said = false;
	if (g.present_pq && !said) {
		said = true;
		PSM_LOG("present: HDR10 display buffer converted to SDR (white %.0f nits, peak %.0f)",
		        g.pq_to_sdr.white_nits, g.pq_to_sdr.peak_nits);
	}
	id<MTLTexture> texture = EnvBool("NPS5_PSM_PRESENT_RAW", false)
	                             ? FindFlipSource(address, width, height)
	                             : DisplayView(address, swap_red_blue);
	if (texture == nil) {
		static bool once = false;
		if (!once) {
			once = true;
			PSM_LOG("present: no rendered surface for display buffer 0x%llx (%ux%u)",
			        static_cast<unsigned long long>(address), width, height);
		}
	}
	PresentTexture(texture);
}

void AddEncodeNs(uint64_t ns) { g.encode_ns += ns; }

} // namespace Libs::Graphics::Psm
