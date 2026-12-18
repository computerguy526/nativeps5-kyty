// psm: Metal render passes: load/store actions, clears, pass merging.

#include "graphics/psm/psm_pass.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_flightrec.h"
#include "graphics/psm/psm_deadrt.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_dissolve_lowres.h"
#include "graphics/psm/psm_dump.h"
#include "graphics/psm/psm_seen.h"
#include "graphics/psm/psm_stage.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target_internal.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

static_assert(static_cast<unsigned>(MTLPixelFormatDepth16Unorm) ==
              Libs::Graphics::Psm::PixelDepth16Unorm);
static_assert(static_cast<unsigned>(MTLPixelFormatDepth32Float) ==
              Libs::Graphics::Psm::PixelDepth32Float);
static_assert(static_cast<unsigned>(MTLPixelFormatStencil8) == Libs::Graphics::Psm::PixelStencil8);

namespace Libs::Graphics::Psm {

namespace {

struct Attached {
	id<MTLTexture> texture = nil;
	uint64_t       address = 0;
	uint32_t       mip     = 0;
	uint32_t       layer   = 0;
	uint32_t       layers  = 0;
	bool           written = false; // by a draw or the pass's clear
	bool           sampled = false; // a draw of this pass samples it
	char           load    = '-';   // pass log: L/C/D
	uint64_t       bytes   = 0;     // tile <-> memory bytes of a load or a store
	uint64_t       flush   = 0;     // depth: g_guest_flush at the last draw that wrote it
	bool           used    = false; // NPS5_PSM_DEADRT: a draw of the pass had it (colour: wrote it)
	bool           read_after = false; // NPS5_PSM_DEADRT: read while the pass was open, after its store
	bool           dead    = false; // NPS5_PSM_DEADRT: its store proved dead (DeadRt::DeadByNext)
};

// The spike window measures whole frames. Only this encoder's fragment interval may
// arm the lever. Each in-flight pass owns its samples until its command buffer finishes.
struct DissolveHistory {
	explicit DissolveHistory(const Dissolve::Options& options): governor(options) {}
	std::mutex mutex;
	Dissolve::Governor governor;
	// Never reuse a sample pair until its completion handler has resolved it.
	std::array<id<MTLCounterSampleBuffer>, 8> free {};
	size_t count = 0;
};

struct DissolvePass {
	std::shared_ptr<DissolveHistory> history;
	id<MTLCounterSampleBuffer> samples = nil;
	MTLTimestamp cpu = 0, gpu = 0;
	uint64_t frame = 0;
	uint32_t instances = 0;
	DissolveIssue issue = nullptr;
	MTLScissorRect scissor {};
	Dissolve::Decision plan;
	Dissolve::LowRes* low = nullptr;
	MTLRenderPassDescriptor* scene = nil;
};

void AttachSamples(MTLRenderPassDescriptor* rp, id<MTLCounterSampleBuffer> samples) {
	auto* a = rp.sampleBufferAttachments[0];
	a.sampleBuffer = samples;
	a.startOfVertexSampleIndex = 0; // vertex start .. fragment end: the whole single-draw pass (fragment-only read ~0.005 ms)
	a.endOfVertexSampleIndex = MTLCounterDontSample;
	a.startOfFragmentSampleIndex = MTLCounterDontSample;
	a.endOfFragmentSampleIndex = 1;
}

std::optional<DissolvePass> TimeDissolve(MTLRenderPassDescriptor* rp, double /*ms*/) {
	id<MTLDevice> device = Device();
	if (![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary] ||
	    rp.sampleBufferAttachments[0].sampleBuffer) return {};
	static auto history = std::make_shared<DissolveHistory>(Dissolve::Config());
	DissolvePass t;
	t.history = history;
	{
		std::lock_guard lock(history->mutex);
		if (history->count) t.samples = std::exchange(history->free[--history->count], nil);
	}
	if (t.samples.device != device) {
		id<MTLCounterSet> timestamps = nil;
		for (id<MTLCounterSet> set in device.counterSets) {
			if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) {
				timestamps = set;
				break;
			}
		}
		if (!timestamps) return {};
		auto* desc = [MTLCounterSampleBufferDescriptor new];
		desc.counterSet = timestamps;
		desc.storageMode = MTLStorageModeShared;
		desc.sampleCount = 2;
		t.samples = [device newCounterSampleBufferWithDescriptor:desc error:nil];
		if (!t.samples) return {};
	}
	t.frame = GetCounters().presents.load(std::memory_order_relaxed);
	[device sampleTimestamps:&t.cpu gpuTimestamp:&t.gpu];
	return t;
}

// Attachments are fixed at encoder creation. Reserve scratch only when already
// hot. The actual draw still waits for the single-draw check in FinishDissolve.
id<MTLRenderCommandEncoder> BeginDissolve(DissolvePass& t, MTLRenderPassDescriptor* scene, uint64_t serial) {
	const auto divisor = Dissolve::Config().divisor;
	if (divisor) {
		{
			std::lock_guard lock(t.history->mutex);
			t.plan = t.history->governor.Plan(t.frame, serial, 1, divisor);
		}
		if (t.plan.divisor) {
			static Dissolve::LowRes cache;
			if (cache.Prepare(scene, divisor)) {
				if (auto down = BeginRenderPass(cache.down)) {
					cache.Reduce(down, scene.depthAttachment.texture);
					EndRenderPass();
					// The reduction may have consumed the original vertex wait.
					Sync::AskVertexWait();
					AttachSamples(cache.particles, t.samples);
					if (auto encoder = BeginRenderPass(cache.particles)) {
						t.low = &cache;
						t.scene = scene;
						return encoder;
					}
				}
			}
			// Unsupported source or failed setup: full draw, no instance cap.
			if (t.plan.engaged) PSM_LOG("dissolve lowres %u unavailable, keeping full size", divisor);
			t.plan = {};
		}
	}
	AttachSamples(scene, t.samples);
	return BeginRenderPass(scene);
}

double ResolveDissolve(id<MTLCounterSampleBuffer> samples, MTLTimestamp cpu, MTLTimestamp gpu) {
	MTLTimestamp end_cpu = 0, end_gpu = 0;
	[samples.device sampleTimestamps:&end_cpu gpuTimestamp:&end_gpu];
	NSData* data = [samples resolveCounterRange:NSMakeRange(0, 2)];
	MTLCounterResultTimestamp pair[2];
	if (data.length != sizeof(pair)) return 0;
	[data getBytes:pair length:sizeof(pair)];
	return Dissolve::FragmentMs({cpu, gpu}, {end_cpu, end_gpu}, pair[0].timestamp, pair[1].timestamp);
}

struct OpenPass {
	std::optional<DissolvePass> dissolve;
	bool       open = false;
	Attached   color[MaxColorTargets];
	Attached   depth;
	Attached   stencil;
	ActivePass active;
	uint32_t   draws = 0;
	// The targets of the draw that began it (pass prediction): their key, and whether a draw used
	// an attachment beyond them.
	uint64_t requested_key = 0;
	PassInfo requested;
	bool     predicted  = false;
	bool     extra_used = false;
};

// Pass prediction (NPS5_PSM_PREDICT, default on): when the pass begun by targets P was followed
// twice, directly, by one whose targets contain P (a depth-only pass then colour + depth, colour
// only then colour + depth), the next pass that P begins attaches the bigger set at once: one pass
// instead of two, no store + load of P between them. Attachments nothing writes are not stored, so
// a wrong guess costs their loads once, and is forgotten.
struct Follow {
	PassInfo next;
	uint64_t next_key = 0;
	uint32_t hits     = 0;
	uint32_t misses   = 0;
};

OpenPass     g_pass;
bool         g_apart = false; // BeginApart: no larger set
PassCounters g_counters;
EndReason    g_pending_reason = EndReason::Other;

std::unordered_map<uint64_t, Follow> g_follow;
// Textures the draw being prepared samples (NoteSampled since the last BeginOrContinue).
__unsafe_unretained id<MTLTexture> g_sampled[32];
uint32_t                           g_sampled_count = 0;
uint64_t     g_serial         = 0;
uint64_t     g_last_key       = 0; // TargetsKey of the pass begun before (pass prediction)
EndReason    g_last_reason    = EndReason::Other; // why it ended
// NoteVertexSplit: TargetsKey -> the present until which such a pass waits from its start.
std::unordered_map<uint64_t, uint64_t> g_vertex_waits;

uint64_t g_guest_flush = 1; // NoteGuestFlush

// NPS5_PSM_DEPTH_FEEDBACK: a draw that samples the depth its own pass writes (soft particles between
// draws that write depth) ends the pass, so that the depth is in memory: every such turn stores and
// loads all targets.
//   0 (default)  always
//   1  only when the guest flushed since the depth was written: without a flush it cannot rely on it
//   2  never: the draw reads the depth of the start of the pass (A CHANGE OF THE PICTURE where a soft
//      particle meets something drawn in the same pass; the depth test itself is right)
//   3  0, 1 and 2 in turns of 200 presents, to measure them in one run
// A pass whose draws sampled the depth first may go on with draws that write it (1 to 3): the former
// read it from memory, which holds the depth of the start of the pass until its end.
int DepthFeedback() {
	static const auto mode = static_cast<int>(EnvInt("NPS5_PSM_DEPTH_FEEDBACK", 0));
	if (mode == 3) [[unlikely]] {
		return static_cast<int>((GetCounters().presents.load(std::memory_order_relaxed) / 200u) % 3u);
	}
	return mode;
}

// NPS5_PSM_MERGE=0: a draw continues a pass only with exactly the pass's targets.
bool MergeSubset() {
	static const bool on = EnvBool("NPS5_PSM_MERGE", true);
	return on;
}

uint64_t AttachmentBytes(const PassInfo& pass, uint32_t bytes_per_element) {
	return uint64_t {pass.width} * pass.height * pass.layers * bytes_per_element *
	       pass.formats.samples;
}

bool SameTarget(const Attached& open, const SurfaceDesc& surface, uint32_t mip, uint32_t layer,
                uint32_t layers, uint32_t pixel_format) {
	id<MTLTexture> t = open.texture;
	return t != nil && open.address == surface.address && open.mip == mip && open.layer == layer &&
	       open.layers == layers && static_cast<uint32_t>(t.pixelFormat) == pixel_format &&
	       t.width >= surface.width && t.height >= surface.height &&
	       t.sampleCount == surface.samples;
}

// Colour targets with DCC/CMASK by texture: a fast clear can be pending when something samples one
// that no draw bound since (MaterializePendingClear).
struct ClearableTarget {
	ColorAttachment color;
	uint32_t        slot = 0;
};
std::unordered_map<const void*, ClearableTarget> g_clearable;
// Depth buffers with HTILE as they were bound last, by the address of the depth and of the stencil
// plane (MaterializeDepthClear).
std::unordered_map<uint64_t, DepthAttachment> g_clearable_depth;

// Whether the open pass can take a draw with these targets; `why` otherwise.
bool CanContinue(const PassInfo& pass, EndReason& why) {
	const auto& open = g_pass;
	why              = EndReason::Targets;
	if (pass.no_targets || open.requested.no_targets) {
		// A draw without targets joins only a pass without any.
		return pass.no_targets && open.requested.no_targets && MergeSubset() &&
		       open.active.width >= pass.width && open.active.height >= pass.height;
	}
	if (open.active.width != pass.width || open.active.height != pass.height ||
	    open.active.layers != pass.layers || open.active.formats.samples != pass.formats.samples) {
		return false;
	}
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		const auto& c = pass.color[slot];
		if (!c.bound) {
			if (open.color[slot].texture != nil && !MergeSubset()) {
				return false;
			}
			continue;
		}
		if (!SameTarget(open.color[slot], c.surface, c.mip, c.base_layer, c.layer_count,
		                c.pixel_format)) {
			return false;
		}
		if (MetaClearPending(c.meta, c.base_layer, c.layer_count) ||
		    SurfaceFillPending(c.surface.address)) {
			why = EndReason::Clear;
			return false;
		}
	}
	const auto& d = pass.depth;
	if (!d.bound) {
		return open.depth.texture == nil || MergeSubset();
	}
	if (!SameTarget(open.depth, d.surface, 0, d.base_layer, d.layer_count, d.pixel_format)) {
		return false;
	}
	if (d.has_stencil && !SameTarget(open.stencil, d.stencil, 0, d.base_layer, d.layer_count,
	                                 PixelStencil8)) {
		return false;
	}
	if (d.depth_clear || d.stencil_clear ||
	    MetaClearPending(d.meta, d.base_layer, d.layer_count) ||
	    SurfaceFillPending(d.surface.address) ||
	    (d.has_stencil && SurfaceFillPending(d.stencil.address))) {
		why = EndReason::Clear;
		return false;
	}
	if ((d.depth_write && open.depth.sampled && DepthFeedback() == 0) ||
	    (d.stencil_write && open.stencil.sampled)) {
		why = EndReason::Feedback;
		return false;
	}
	return true;
}

// NPS5_PSM_META_OVER_FILL: an armed memory fill gave way to the clear that the image's compression data says.
static void NoteMetaOverFill(uint64_t address, const char* how) {
	const auto n = ++MutableTargetCounters().meta_over_fill;
	if (n <= 16 || SurfLogHits(address, 1)) [[unlikely]] {
		PSM_LOG("meta over fill #%llu p%llu: image 0x%llx (%s): its compression data's clear colour, not the armed fill's word",
		        static_cast<unsigned long long>(n),
		        static_cast<unsigned long long>(GetCounters().presents.load(std::memory_order_relaxed)),
		        static_cast<unsigned long long>(address), how);
	}
}

void MarkWritten(Attached& a) {
	if (a.texture != nil && !a.written) {
		a.written = true;
		MarkTargetWritten(a.address);
	}
}

void CountLoad(MTLLoadAction action, uint64_t bytes) {
	switch (action) {
		case MTLLoadActionLoad:
			g_counters.loads++;
			g_counters.load_bytes += bytes;
			break;
		case MTLLoadActionClear: g_counters.clears++; break;
		default: g_counters.dont_care++; break;
	}
}

// NPS5_PSM_STORE_UNWRITTEN=1 stores every attachment (A/B). Load + DontCare of an attachment no
// draw of the pass wrote leaves its memory as it was (what STORE_OP_NONE is on this GPU).
bool StoreUnwritten() {
	static const bool on = EnvBool("NPS5_PSM_STORE_UNWRITTEN", false);
	return on;
}

// NPS5_PSM_DONTCARE=0: a pass whose first draw covers its targets loads them all the same.
bool DontCareLoads() {
	static const bool on = EnvBool("NPS5_PSM_DONTCARE", true);
	return on;
}

// NPS5_PSM_PASSLOG=<frames>: one line per pass for that many frames from present
// NPS5_PSM_PASSLOG_AT (default 1200) on.
bool PassLog() {
	static const int64_t frames = EnvInt("NPS5_PSM_PASSLOG", 0);
	static const int64_t at     = EnvInt("NPS5_PSM_PASSLOG_AT", 1200);
	if (DumpBusy()) [[unlikely]] {
		return true;
	}
	if (frames <= 0) {
		return false;
	}
	const auto now = static_cast<int64_t>(GetCounters().presents.load(std::memory_order_relaxed));
	return now >= at && now < at + frames;
}

// Called before the next draw changes encoder state, or before store actions at EndPass.
void FinishDissolve(uint32_t draws) {
	auto t = std::exchange(g_pass.dissolve, std::nullopt);
	auto& active = g_pass.active;
	const auto serial = active.serial;
	const auto history = t->history;
	const bool measure = draws == 1 && t->issue;
	auto decision = t->plan;
	if (!Dissolve::Config().divisor || !measure) {
		// Invalidate outstanding history on a continuation or a skipped draw.
		std::lock_guard lock(history->mutex);
		decision = history->governor.Plan(t->frame, serial, t->issue ? draws : 0);
	}
	const auto n = decision.Instances(t->instances);
	if (t->issue && (!t->low || measure)) t->issue(active.encoder, decision, t->instances, false);
	const auto samples = t->samples;
	const auto cpu = t->cpu, gpu = t->gpu;
	const bool sample_gpu = measure && !decision.skip;
	const bool log = measure && PassLog();
	if (decision.skip && log) {
		PSM_LOG("dissolve skipped f%llu p%llu", static_cast<unsigned long long>(t->frame),
		        static_cast<unsigned long long>(serial));
	}
	const Dissolve::Sample sample {t->frame, serial, decision.cap, decision.divisor, decision.stride};
	// Register on the particle buffer before changing encoders (pass-commit diagnostics).
	[CommandBuffer() addCompletedHandler:^(id<MTLCommandBuffer> cb) {
		const double ms = sample_gpu && cb.status == MTLCommandBufferStatusCompleted ? ResolveDissolve(samples, cpu, gpu) : 0;
		if (sample_gpu && log) {
			PSM_LOG("dissolve sample f%llu p%llu fragment %.3f ms instances %u capped %d lowres %u stride %u",
			        static_cast<unsigned long long>(sample.frame), static_cast<unsigned long long>(sample.serial),
			        ms, n, sample.capped ? 1 : 0, sample.divisor, sample.stride);
		}
		std::lock_guard lock(history->mutex);
		if (sample_gpu) history->governor.Complete(sample, ms);
		if (history->count < history->free.size()) history->free[history->count++] = samples;
	}];

	if (t->low) {
		// Keep the logical guest attachments for feedback, store actions and the ledger.
		// The encoder owner may call EndPass while switching physical encoders.
		const bool open = std::exchange(g_pass.open, false);
		EndRenderPass();
		if (!measure && t->issue) Sync::AskVertexWait();
		active.encoder = BeginRenderPass(t->scene);
		g_pass.open = open;
		if (!active.encoder) {
			g_pass.open = false;
			Unsupported("dissolve: could not reopen scene");
			return;
		}
		if (measure) {
			[active.encoder setScissorRect:t->scissor];
			t->low->Composite(active.encoder);
		} else {
			// Another draw arrived. Scratch contains no guest work. Replay the
			// original at full size before the incoming draw changes any state.
			active.serial = ++g_serial;
			if (t->issue) t->issue(active.encoder, decision, t->instances, true);
		}
	}
	if (decision.engaged) {
		PSM_LOG("dissolve engaged f%llu p%llu trigger fragment %.3f ms instances %u -> %u lowres %u stride %u skip %u",
		        static_cast<unsigned long long>(t->frame), static_cast<unsigned long long>(serial),
		        decision.ms, t->instances, n, decision.divisor, decision.stride, Dissolve::Config().skip);
	}
}

char LoadName(MTLLoadAction action) {
	return action == MTLLoadActionLoad ? 'L' : action == MTLLoadActionClear ? 'C' : 'D';
}

// NPS5_PSM_STORE_STATS=1 (off): what is stored and then cleared or covered before anything loads,
// samples or shows it (the pass line's "wasted"). By texture, levels and slices together.
bool StoreStats() {
	static const bool on = EnvBool("NPS5_PSM_STORE_STATS", false);
	return on;
}
struct Stored {
	uint64_t bytes = 0;
	bool     used  = true;
};
std::unordered_map<const void*, Stored> g_stored;

const void* StoredKey(id<MTLTexture> texture) {
	id<MTLTexture> parent = texture.parentTexture;
	return (__bridge const void*)(parent != nil ? parent : texture);
}

void NoteLoadAction(id<MTLTexture> texture, MTLLoadAction load) {
	const auto it = g_stored.find(StoredKey(texture));
	if (it == g_stored.end()) {
		return;
	}
	if (load != MTLLoadActionLoad && !it->second.used) {
		g_counters.wasted_stores++;
		g_counters.wasted_bytes += it->second.bytes;
	}
	it->second.used = true;
}

// NPS5_PSM_DEADRT=1 (off): the census of dead stores and unneeded loads (psm_deadrt.h); changes nothing on the
// GPU. NPS5_PSM_DEADRT_ACT=1 (off; implies the census): a store proved dead (DeadRt::DeadByNext) is left out
// (MTLStoreActionDontCare). Both: the pass about to begin is prepared before the open one ends (Begin).
int g_deadrt_test = -1; // tests: 0 off, 1 census, 2 census + act
int DeadRtMode() {
	if (g_deadrt_test >= 0) [[unlikely]] {
		return g_deadrt_test;
	}
	static const int mode = EnvBool("NPS5_PSM_DEADRT_ACT", false) ? 2 : EnvBool("NPS5_PSM_DEADRT", false) ? 1 : 0;
	return mode;
}
DeadRt::Ledger g_ledger;
bool           g_attaching = false; // Begin's AcquireTarget calls: not reads

const void* BaseKey(id<MTLTexture> texture) {
	if (texture == nil) {
		return nullptr;
	}
	id<MTLTexture> parent = texture.parentTexture;
	return (__bridge const void*)(parent != nil ? parent : texture);
}

DeadRt::Sub SubOf(const Attached& a, const ActivePass& active) {
	return {BaseKey(a.texture), a.mip, a.layer, std::max(a.layers, 1u), active.width, active.height};
}

DeadRt::Load LoadOf(char load) {
	return load == 'L' ? DeadRt::Load::Load : load == 'C' ? DeadRt::Load::Clear : DeadRt::Load::DontCare;
}

template <typename F>
void ForAttached(OpenPass& pass, F&& f) {
	for (auto& c: pass.color) {
		if (c.texture != nil) {
			f(c);
		}
	}
	for (auto* plane: {&pass.depth, &pass.stencil}) {
		if (plane->texture != nil) {
			f(*plane);
		}
	}
}

// Something reads `texture` (any piece of it). While the open pass holds it, the read comes after the pass's store.
void DeadRtRead(id<MTLTexture> texture) {
	if (DeadRtMode() == 0 || texture == nil || g_attaching) {
		return;
	}
	const void* key  = BaseKey(texture);
	bool        held = false;
	if (g_pass.open) {
		ForAttached(g_pass, [&](Attached& a) {
			if (BaseKey(a.texture) == key) {
				a.read_after = true;
				held         = true;
			}
		});
	}
	if (!held) {
		g_ledger.Read(key);
	}
}

void StoreActions() {
	id<MTLRenderCommandEncoder> encoder = g_pass.active.encoder;
	const int                   deadrt  = DeadRtMode();
	const int                   reason  = static_cast<int>(g_last_reason);
	// NPS5_PSM_DEADRT_LEARN=<n> (off; with NPS5_PSM_DEADRT_ACT=1): psm_deadrt.h "The learned rule".
	static const bool learn_set = [] {
		g_ledger.SetLearn(static_cast<uint32_t>(std::clamp<int64_t>(EnvInt("NPS5_PSM_DEADRT_LEARN", 0), 0, 100000)));
		if (g_ledger.Learn() != 0) {
			PSM_LOG("deadrt: learned rule on: a piece overwritten before a read %u times in a row is not stored%s", g_ledger.Learn(),
			        DeadRtMode() == 2 ? "" : " (needs NPS5_PSM_DEADRT_ACT=1: off)");
		}
		return true;
	}();
	(void)learn_set;
	const auto action = [&](const Attached& a) {
		if (deadrt != 0) [[unlikely]] {
			if (a.load == 'L') {
				g_ledger.Loaded(a.bytes, !a.used);
			}
			if (a.written || StoreUnwritten()) {
				const auto sub     = SubOf(a, g_pass.active);
				const bool act     = a.dead && deadrt == 2;
				const bool learned = deadrt == 2 && !a.dead && !a.read_after && g_ledger.PredictDead(sub);
				g_ledger.Stored(sub, a.bytes, reason, a.dead, act, learned);
				if (a.read_after) {
					g_ledger.Read(BaseKey(a.texture));
				}
				if (act || learned) {
					return MTLStoreActionDontCare;
				}
			} else if (a.read_after) {
				g_ledger.Read(BaseKey(a.texture));
			}
		}
		if (!a.written && !StoreUnwritten()) {
			g_counters.unstored++;
			return MTLStoreActionDontCare;
		}
		g_counters.store_bytes += a.bytes;
		if (StoreStats()) [[unlikely]] {
			if (g_stored.size() > 4096) {
				g_stored.clear();
			}
			g_stored[StoredKey(a.texture)] = {a.bytes, false};
		}
		return MTLStoreActionStore;
	};
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		if (g_pass.color[slot].texture != nil) {
			[encoder setColorStoreAction:action(g_pass.color[slot]) atIndex:slot];
		}
	}
	if (g_pass.depth.texture != nil) {
		[encoder setDepthStoreAction:action(g_pass.depth)];
	}
	if (g_pass.stencil.texture != nil) {
		[encoder setStencilStoreAction:action(g_pass.stencil)];
	}
}

void LogPass(const char* reason) {
	char       line[640];
	int        used   = 0;
	const auto append = [&](const char* format, auto... args) {
		if (used < static_cast<int>(sizeof(line)) - 1) {
			used += std::max(std::snprintf(line + used, sizeof(line) - static_cast<size_t>(used),
			                               format, args...),
			                 0);
			used = std::min(used, static_cast<int>(sizeof(line)) - 1);
		}
	};
	const auto attachment = [&](const char* name, uint32_t index, const Attached& a) {
		if (a.texture != nil) {
			append(" %s%u=0x%llx.%u.%u:f%u:%c%c", name, index, static_cast<unsigned long long>(a.address),
			       a.mip, a.layer, static_cast<unsigned>(a.texture.pixelFormat), a.load,
			       a.dead ? 'X' : a.written ? 'S' : '-');
		}
	};
	const auto& a = g_pass.active;
	append("pass f%llu #%llu %ux%ux%u s%u draws %u",
	       static_cast<unsigned long long>(GetCounters().presents.load(std::memory_order_relaxed)),
	       static_cast<unsigned long long>(a.serial), a.width, a.height, a.layers,
	       static_cast<unsigned>(a.formats.samples), g_pass.draws);
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		attachment("c", slot, g_pass.color[slot]);
	}
	attachment("d", 0, g_pass.depth);
	attachment("s", 0, g_pass.stencil);
	append(" end=%s", reason);
	PSM_LOG("%s", line);
}

void SetAttachment(MTLRenderPassAttachmentDescriptor* a, id<MTLTexture> texture, uint32_t mip,
                   uint32_t layer, bool volume, MTLLoadAction load) {
	if (StoreStats()) [[unlikely]] {
		NoteLoadAction(texture, load);
	}
	a.texture = texture;
	a.level   = mip;
	if (volume) {
		a.depthPlane = layer;
	} else {
		a.slice = layer;
	}
	a.loadAction = load;
	// Decided when the pass ends (StoreActions): an attachment nothing wrote is not stored.
	a.storeAction = MTLStoreActionUnknown;
}

bool Predict() {
	static const bool on = EnvBool("NPS5_PSM_PREDICT", true);
	return on;
}

uint64_t TargetsKey(const PassInfo& pass) {
	uint64_t   h   = 0xcbf29ce484222325ull;
	const auto mix = [&h](uint64_t v) {
		h = (h ^ v) * 0xff51afd7ed558ccdull;
		h ^= h >> 32u;
	};
	mix(pass.width | (uint64_t {pass.height} << 32u));
	mix(pass.layers | (uint64_t {pass.formats.samples} << 32u));
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		const auto& c = pass.color[slot];
		if (c.bound) {
			mix(c.surface.address);
			mix(slot | (uint64_t {c.mip} << 8u) | (uint64_t {c.base_layer} << 16u) |
			    (uint64_t {c.pixel_format} << 32u));
		}
	}
	if (pass.depth.bound) {
		mix(pass.depth.surface.address + 1u);
		mix(pass.depth.base_layer | (pass.depth.has_stencil ? 1u << 31u : 0u));
	}
	return h;
}

// Every target of `small` is one of `big`, and big has more.
bool Contains(const PassInfo& big, const PassInfo& small) {
	if (big.width != small.width || big.height != small.height || big.layers != small.layers ||
	    big.formats.samples != small.formats.samples) {
		return false;
	}
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		const auto& a = small.color[slot];
		const auto& b = big.color[slot];
		if (a.bound && (!b.bound || a.surface.address != b.surface.address || a.mip != b.mip ||
		                a.base_layer != b.base_layer || a.layer_count != b.layer_count ||
		                a.pixel_format != b.pixel_format)) {
			return false;
		}
	}
	const auto& a = small.depth;
	const auto& b = big.depth;
	if (a.bound && (!b.bound || a.surface.address != b.surface.address ||
	                a.base_layer != b.base_layer || a.layer_count != b.layer_count ||
	                a.pixel_format != b.pixel_format || (a.has_stencil && !b.has_stencil))) {
		return false;
	}
	return big.color_mask != small.color_mask || a.bound != b.bound ||
	       a.has_stencil != b.has_stencil;
}

// `pass` follows the open pass directly.
void Learn(const PassInfo& pass) {
	const auto& open = g_pass;
	if (!Predict() || open.predicted || pass.no_targets || open.requested.no_targets ||
	    !Contains(pass, open.requested) ||
	    (!open.requested.depth.bound && (pass.depth.depth_clear || pass.depth.stencil_clear))) {
		return;
	}
	if (g_follow.size() > 512) {
		g_follow.clear();
	}
	auto&      follow = g_follow[open.requested_key];
	const auto key    = TargetsKey(pass);
	follow.hits       = follow.next_key == key ? follow.hits + 1 : 1;
	follow.next_key   = key;
	follow.next       = pass;
}

// The set to begin for a draw with `pass`: true when it is bigger.
bool PredictPass(const PassInfo& pass, uint64_t key, PassInfo& out) {
	// A full list: what else the draw samples is not known.
	if (!Predict() || pass.full_overwrite || pass.no_targets || g_sampled_count >= 32) {
		return false;
	}
	const auto it = g_follow.find(key);
	if (it == g_follow.end() || it->second.hits < 2 || it->second.misses >= 4 ||
	    !Contains(it->second.next, pass)) {
		return false;
	}
	out                  = it->second.next;
	out.full_overwrite   = false;
	const auto sampled   = [](uint64_t address) {
		id<MTLTexture> texture = FindSurface(address);
		for (uint32_t i = 0; i < g_sampled_count; i++) {
			if (g_sampled[i] == texture) {
				return true;
			}
		}
		return false;
	};
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		if (pass.color[slot].bound) {
			out.color[slot] = pass.color[slot];
		} else if (out.color[slot].bound && sampled(out.color[slot].surface.address)) {
			return false;
		}
	}
	if (pass.depth.bound) {
		const bool stencil = out.depth.has_stencil && !pass.depth.has_stencil;
		const auto plane   = out.depth.stencil;
		out.depth          = pass.depth;
		if (stencil) {
			out.depth.has_stencil = true;
			out.depth.stencil     = plane;
		}
	} else if (out.depth.bound) {
		if (sampled(out.depth.surface.address) ||
		    (out.depth.has_stencil && sampled(out.depth.stencil.address))) {
			return false;
		}
		out.depth.depth_write = out.depth.stencil_write = false;
		out.depth.depth_clear = out.depth.stencil_clear = false;
	}
	return true;
}

bool UsesExtra(const PassInfo& pass, const PassInfo& requested) {
	return (pass.color_mask & ~requested.color_mask) != 0 ||
	       (pass.depth.bound && (!requested.depth.bound ||
	                             (pass.depth.has_stencil && !requested.depth.has_stencil)));
}

// The pass that ends before `next` begins, when it is still open (NPS5_PSM_DEADRT): each attachment it will store
// is proved dead or not (DeadRt::DeadByNext against next's attachments and load actions).
void ProveDead(const OpenPass& next, std::span<const void* const> sampled, bool sampled_complete) {
	std::array<DeadRt::Next, MaxColorTargets + 2> list {};
	size_t                                        count = 0;
	for (const auto* a: {&next.color[0], &next.color[1], &next.color[2], &next.color[3], &next.color[4],
	                     &next.color[5], &next.color[6], &next.color[7], &next.depth, &next.stencil}) {
		if (a->texture != nil) {
			list[count++] = {{BaseKey(a->texture), a->mip, a->layer, std::max(a->layers, 1u), next.active.width,
			                  next.active.height},
			                 LoadOf(a->load)};
		}
	}
	// Dispatches held for the open pass are encoded between the two (BeginRenderPass).
	const bool clean = !Sync::HoldsDispatches();
	ForAttached(g_pass, [&](Attached& a) {
		a.dead = clean && a.written && !a.read_after &&
		         DeadRt::DeadByNext(SubOf(a, g_pass.active), std::span(list.data(), count), sampled, sampled_complete);
	});
}

// end_open: the open pass is still open (NPS5_PSM_DEADRT); it ends with `why` once this pass is prepared, before
// anything of it is marked or encoded. sampled: what the draw that begins it samples.
bool Begin(const PassInfo& pass, bool end_open = false, EndReason why = EndReason::Targets,
           std::span<const void* const> sampled = {}, bool sampled_complete = false, double dissolve_ms = 0) {
	OpenPass       open;
	const uint64_t old_serial = end_open && g_pass.open ? g_pass.active.serial : 0;
	const auto     end_old    = [&]() {
		if (end_open && g_pass.open) {
			EndPass(why);
		}
	};

	// Textures first: creating or replacing one may need another encoder.
	id<MTLTexture> textures[MaxColorTargets] = {};
	bool           fresh[MaxColorTargets]    = {};
	id<MTLTexture> depth                     = nil;
	id<MTLTexture> stencil                   = nil;
	bool           fresh_depth               = false;
	bool           fresh_stencil             = false;
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		const auto& c = pass.color[slot];
		if (c.bound) {
			g_attaching    = true;
			textures[slot] = AcquireTarget(c.surface, &fresh[slot]);
			g_attaching    = false;
			if (textures[slot] == nil) {
				Unsupported("pass: no colour texture");
				end_old();
				return false;
			}
			RegisterMeta(c.meta, c.surface.volume ? c.surface.depth : c.surface.layers);
			NoteTargetSurface(c.surface, c.bytes_per_element);
			if (c.meta.kind != MetaKind::None) {
				if (g_clearable.size() > 512) {
					g_clearable.clear();
				}
				g_clearable[(__bridge const void*)textures[slot]] = {c, slot};
			}
		}
	}
	const auto& d = pass.depth;
	if (d.bound) {
		g_attaching = true;
		depth       = AcquireTarget(d.surface, &fresh_depth);
		if (d.has_stencil) {
			stencil = AcquireTarget(d.stencil, &fresh_stencil);
		}
		g_attaching = false;
		if (depth == nil || (d.has_stencil && stencil == nil)) {
			Unsupported("pass: no depth texture");
			end_old();
			return false;
		}
		RegisterMeta(d.meta, d.surface.layers);
		NoteTargetSurface(d.surface, d.bytes_per_element);
		if (d.has_stencil) {
			NoteTargetSurface(d.stencil, 1);
		}
		if (d.meta.kind != MetaKind::None) {
			if (g_clearable_depth.size() > 512) {
				g_clearable_depth.clear();
			}
			g_clearable_depth[d.surface.address] = d;
			if (d.has_stencil) {
				g_clearable_depth[d.stencil.address] = d;
			}
		}
	}

	MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.renderTargetWidth        = pass.width;
	rp.renderTargetHeight       = pass.height;
	if (pass.layers > 1) {
		rp.renderTargetArrayLength = pass.layers;
	}
	if (pass.color_mask == 0 && !d.bound) {
		rp.defaultRasterSampleCount = pass.formats.samples;
	}
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		const auto& c = pass.color[slot];
		if (!c.bound) {
			continue;
		}
		auto*         a        = rp.colorAttachments[slot];
		double        clear[4] = {};
		bool          cleared  = TakeColorClear(c, clear);
		if (cleared) {
			Fr::Take(c.surface.address, Fr::TakeColorClear, slot, g_serial + 1);
		}
		if (cleared && MetaOverFill()) {
			// The compression data says cleared: that colour is what the target shows, whatever a fill left in its memory.
			double filled[4] = {};
			if (TakeSurfaceFill(c.surface, c.pixel_format, c.mip, c.base_layer, c.layer_count, filled)) {
				NoteMetaOverFill(c.surface.address, "a pass");
			}
		} else if (TakeSurfaceFill(c.surface, c.pixel_format, c.mip, c.base_layer, c.layer_count, clear)) {
			cleared = true;
			Fr::Take(c.surface.address, Fr::TakeSurfaceFill, slot, g_serial + 1);
		}
		MTLLoadAction load     = cleared || fresh[slot] ? MTLLoadActionClear : MTLLoadActionLoad;
		if (load == MTLLoadActionLoad && pass.full_overwrite && DontCareLoads()) {
			load = MTLLoadActionDontCare;
		}
		SetAttachment(a, textures[slot], c.mip, c.base_layer, c.surface.volume, load);
		if (load == MTLLoadActionClear) {
			a.clearColor = MTLClearColorMake(clear[0], clear[1], clear[2], clear[3]);
		}
		auto& o   = open.color[slot];
		o.bytes   = AttachmentBytes(pass, c.bytes_per_element);
		o.load    = LoadName(load);
		CountLoad(load, o.bytes);
		o.texture = textures[slot];
		o.address = c.surface.address;
		o.mip     = c.mip;
		o.layer   = c.base_layer;
		o.layers  = c.layer_count;
		if (load != MTLLoadActionLoad && !end_open) {
			MarkWritten(o);
		}
	}
	if (d.bound) {
		bool       known      = false;
		uint32_t   word       = 0;
		const bool meta_clear = TakeMetaClear(d.meta, d.base_layer, d.layer_count, known, word);
		double     filled[4]  = {};
		const bool fill       = TakeSurfaceFill(d.surface, d.pixel_format, 0, d.base_layer,
		                                        d.layer_count, filled);
		if (meta_clear || fill) {
			Fr::Take(d.surface.address, meta_clear ? Fr::TakeMetaClear : Fr::TakeSurfaceFill, 8, g_serial + 1);
		}
		const bool clear      = d.depth_clear || meta_clear || fresh_depth || fill;
		// The draw's own clear comes after the fill.
		const double depth_value =
		    fill && !d.depth_clear && !meta_clear ? filled[0] : static_cast<double>(d.depth_clear_value);
		const auto load       = clear ? MTLLoadActionClear : MTLLoadActionLoad;
		SetAttachment(rp.depthAttachment, depth, 0, d.base_layer, false, load);
		rp.depthAttachment.clearDepth = std::clamp(depth_value, 0.0, 1.0);
		open.depth.bytes = AttachmentBytes(pass, d.bytes_per_element);
		open.depth.load  = LoadName(load);
		CountLoad(load, open.depth.bytes);
		open.depth.texture = depth;
		open.depth.address = d.surface.address;
		open.depth.layer   = d.base_layer;
		open.depth.layers  = d.layer_count;
		if (clear && !end_open) {
			MarkWritten(open.depth);
		}
		if (d.has_stencil) {
			const bool stencil_fill =
			    TakeSurfaceFill(d.stencil, PixelStencil8, 0, d.base_layer, d.layer_count, filled);
			const bool stencil_own = d.stencil_clear || (meta_clear && d.meta.stencil_compressed);
			const bool stencil_clear = stencil_own || fresh_stencil || stencil_fill;
			const auto stencil_load = stencil_clear ? MTLLoadActionClear : MTLLoadActionLoad;
			SetAttachment(rp.stencilAttachment, stencil, 0, d.base_layer, false, stencil_load);
			rp.stencilAttachment.clearStencil =
			    stencil_fill && !stencil_own ? static_cast<uint32_t>(filled[0]) : d.stencil_clear_value;
			open.stencil.bytes = AttachmentBytes(pass, 1);
			open.stencil.load  = LoadName(stencil_load);
			CountLoad(stencil_load, open.stencil.bytes);
			open.stencil.texture = stencil;
			open.stencil.address = d.stencil.address;
			open.stencil.layer   = d.base_layer;
			open.stencil.layers  = d.layer_count;
			if (stencil_clear && !end_open) {
				MarkWritten(open.stencil);
			}
		}
	}

	// The pass before ends here (NPS5_PSM_DEADRT), knowing what this one does to its attachments.
	open.active.width  = pass.width;
	open.active.height = pass.height;
	if (end_open && g_pass.open && g_pass.active.serial == old_serial) {
		ProveDead(open, sampled, sampled_complete);
	}
	end_old();
	// Cleared or not loaded: written (after the end of the pass before, as when it ended first).
	ForAttached(open, [&](Attached& a) {
		if (a.load != 'L') {
			MarkWritten(a);
		}
		if (DeadRtMode() != 0) [[unlikely]] {
			g_ledger.Attached({BaseKey(a.texture), a.mip, a.layer, std::max(a.layers, 1u), pass.width, pass.height},
			                  LoadOf(a.load));
		}
	});

	id<MTLTexture> seen = Seen::On() ? Seen::PassBegins(pass, d.bound && rp.depthAttachment.loadAction == MTLLoadActionClear) : nil;
	if (seen != nil) {
		auto* a       = rp.colorAttachments[Seen::Slot];
		a.texture     = seen;
		a.loadAction  = MTLLoadActionClear;
		a.clearColor  = MTLClearColorMake(4294967295.0, 0, 0, 0);
		a.storeAction = MTLStoreActionStore;
	}

	if (dissolve_ms > 0 && seen == nil && open.color[0].load == 'L' && open.depth.load == 'L' &&
	    open.stencil.load != 'C') [[unlikely]] {
		open.dissolve = TimeDissolve(rp, dissolve_ms);
	}
	// NPS5_PSM_HOLD_ACROSS: dispatches held for the pass before stay held when nothing this pass attaches is theirs.
	if (Sync::HoldAcross() != 0 && Sync::HoldsDispatches() && !open.dissolve && seen == nil) [[unlikely]] {
		bool clear = true;
		ForAttached(open, [&](Attached& a) {
			clear = clear && Sync::HeldClearOf(BaseKey(a.texture), a.address, std::max<uint64_t>(a.bytes, a.texture.allocatedSize));
		});
		if (clear) {
			KeepHeldForNextPass();
			Sync::NoteHeldAcross();
		}
	}
	id<MTLRenderCommandEncoder> encoder = open.dissolve ? BeginDissolve(*open.dissolve, rp, g_serial + 1) : BeginRenderPass(rp);
	if (encoder == nil) {
		return false;
	}
	open.open              = true;
	auto& active           = open.active;
	active.encoder         = encoder;
	active.serial          = ++g_serial;
	active.new_pass        = true;
	active.formats         = pass.formats;
	if (seen != nil) {
		active.formats.color[Seen::Slot] = MTLPixelFormatR32Uint;
		Seen::PassBegan(active.serial);
	}
	active.color_mask      = pass.color_mask;
	active.width           = pass.width;
	active.height          = pass.height;
	active.layers          = pass.layers;
	active.has_depth       = d.bound;
	active.has_stencil     = d.bound && d.has_stencil;
	g_pass                 = std::move(open);
	g_counters.passes++;
	if (pass.no_targets) {
		g_counters.no_target_passes++;
	}
	return true;
}

void MarkDraw(const PassInfo& pass) {
	g_pass.draws++;
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		if (pass.color[slot].bound && pass.color[slot].write_mask != 0) {
			MarkWritten(g_pass.color[slot]);
			g_pass.color[slot].used = true;
		}
	}
	if (pass.depth.bound) {
		g_pass.depth.used = true;
		g_pass.stencil.used |= pass.depth.has_stencil;
		if (pass.depth.depth_write) {
			MarkWritten(g_pass.depth);
			g_pass.depth.flush = g_guest_flush;
		}
		if (pass.depth.stencil_write) {
			MarkWritten(g_pass.stencil);
		}
		if (pass.depth.depth_write || pass.depth.stencil_write) {
			NoteHtileDrawn(pass.depth.meta); // NPS5_PSM_HTILE_EXPAND
		}
	}
}

// A predicted pass that ends without a draw that used more than its own targets: the guess is forgotten.
void SettlePrediction() {
	if (g_pass.predicted && !g_pass.extra_used) {
		g_counters.mispredicted++;
		auto& follow = g_follow[g_pass.requested_key];
		follow.hits  = 0;
		follow.misses++;
	}
	g_pass.predicted = false;
}

const char* const kEndNames[] = {"targets", "clear",  "feedback", "compute", "blit",
                                 "barrier", "commit", "flip",     "resolve", "other"};
static_assert(sizeof(kEndNames) / sizeof(kEndNames[0]) == static_cast<size_t>(EndReason::Count));
static_assert(static_cast<int>(EndReason::Count) == DeadRt::Reasons);

} // namespace

bool TimingDissolve() {
	return g_pass.dissolve.has_value();
}

uint32_t DissolveDivisor() {
	return g_pass.dissolve ? g_pass.dissolve->plan.divisor : 0;
}

void HoldDissolve(uint32_t instances, DissolveIssue issue, MTLScissorRect scissor) {
	g_pass.dissolve->scissor = scissor;
	g_pass.dissolve->instances = instances;
	g_pass.dissolve->issue = issue;
}

const ActivePass& BeginOrContinue(const PassInfo& pass) {
	return BeginOrContinue(pass, 0);
}

const ActivePass& BeginOrContinue(const PassInfo& pass, double dissolve_ms) {
	CheckOwner("BeginOrContinue");
	EndReason end_why = EndReason::Targets;
	if (g_pass.open) {
		EndReason& why = end_why;
		if (CanContinue(pass, why)) {
			if (g_pass.dissolve) [[unlikely]] {
				FinishDissolve(g_pass.draws + 1);
				if (!g_pass.active.encoder) return g_pass.active;
			}
			g_counters.continued++;
			if (pass.no_targets) {
				g_counters.no_target_draws++;
			} else if (pass.color_mask != g_pass.active.color_mask ||
			    pass.depth.bound != g_pass.active.has_depth) {
				g_counters.merged_subset++;
			}
			g_pass.active.new_pass = false;
			if (g_pass.predicted && !g_pass.extra_used && UsesExtra(pass, g_pass.requested)) {
				g_pass.extra_used = true;
				g_counters.predicted++;
			}
			MarkDraw(pass);
			g_sampled_count = 0;
			return g_pass.active;
		}
		if (why == EndReason::Targets) {
			Learn(pass);
		}
		if (DeadRtMode() == 0) {
			EndPass(why);
		}
	}
	// NPS5_PSM_DEADRT: the open pass ends in Begin, once it is known what this one does to its targets.
	const bool end_open = g_pass.open;
	const void*     sampled_keys[32];
	const uint32_t  sampled_count = end_open ? std::min<uint32_t>(g_sampled_count, 32) : 0;
	const bool      sampled_complete = g_sampled_count < 32;
	for (uint32_t i = 0; i < sampled_count; i++) {
		sampled_keys[i] = BaseKey(g_sampled[i]);
	}
	if (end_open) {
		SettlePrediction(); // as EndPass would have, before this pass is predicted
	}
	// The same targets come back several times a frame; the pass before tells them apart.
	const auto targets   = TargetsKey(pass);
	const auto key       = targets ^ (g_last_key * 0x9e3779b97f4a7c15ull);
	const bool again     = targets == g_last_key;
	g_last_key           = targets;
	static PassInfo planned;
	const bool predicted = !g_apart && PredictPass(pass, key, planned);
	g_sampled_count      = 0;
	if (!g_vertex_waits.empty()) [[unlikely]] {
		if (const auto it = g_vertex_waits.find(targets);
		    it != g_vertex_waits.end() && it->second > GetCounters().presents.load(std::memory_order_relaxed)) {
			Sync::AskVertexWait();
		}
	}
	const auto loaded = g_counters.load_bytes;
	const bool begun  = Begin(predicted ? planned : pass, end_open, end_why, std::span(sampled_keys, sampled_count),
	                          sampled_complete, predicted ? 0 : dissolve_ms);
	if (again) {
		g_counters.again[static_cast<int>(g_last_reason)]++;
		g_counters.again_bytes += g_counters.load_bytes - loaded;
	}
	if (!begun) {
		g_pass = {};
		return g_pass.active;
	}
	if (pass.no_targets) {
		g_counters.no_target_draws++;
	}
	g_pass.requested     = pass;
	g_pass.requested_key = key;
	g_pass.predicted     = predicted;
	MarkDraw(pass);
	return g_pass.active;
}

const ActivePass& BeginApart(const PassInfo& pass) {
	if (g_pass.open) {
		g_pass.extra_used = true; // (a prediction is not to blame)
		EndPass(EndReason::Targets);
	}
	g_apart            = true;
	const auto& active = BeginOrContinue(pass);
	g_apart            = false;
	return active;
}

void EndPass(EndReason reason) {
	CheckOwner("EndPass");
	if (!g_pass.open) {
		g_pending_reason = EndReason::Other;
		return;
	}
	// Closed before the call: the encoder owner may call back.
	g_pass.open = false;
	if (g_pending_reason != EndReason::Other) {
		reason           = g_pending_reason;
		g_pending_reason = EndReason::Other;
	}
	g_counters.ends[static_cast<int>(reason)]++;
	g_last_reason = reason;
	if (PassLog()) [[unlikely]] {
		LogPass(kEndNames[static_cast<int>(reason)]);
	}
	if (g_pass.dissolve) [[unlikely]] FinishDissolve(g_pass.draws);
	if (g_pass.active.encoder) {
		StoreActions();
		EndRenderPass();
	}
	SettlePrediction();
	g_pass = {};
}

void NoteGuestFlush() {
	g_guest_flush++;
}

void NoteVertexSplit(const PassInfo& pass) {
	if (g_vertex_waits.size() > 256) {
		g_vertex_waits.clear();
	}
	g_vertex_waits[TargetsKey(pass)] = GetCounters().presents.load(std::memory_order_relaxed) + 60;
}

void NoteEndReason(EndReason reason) {
	if (g_pass.open) {
		g_pending_reason = reason;
	}
}

bool PassOpen() {
	return g_pass.open;
}

bool OpensPass(const PassInfo& pass) {
	EndReason why = EndReason::Other;
	return !g_pass.open || !CanContinue(pass, why);
}

uint64_t PassSerial() {
	return g_pass.open ? g_pass.active.serial : 0;
}

void NoteDrawEncoded(const PassInfo& pass) {
	// BeginOrContinue marks the targets: its caller encodes a draw.
	(void)pass;
}

// Images that a T# with compression names, by texture. Kernels write them, so no bind as a target takes their clears.
static std::unordered_map<const void*, ColorAttachment> g_clearable_images;

void NoteClearableImage(id<MTLTexture> texture, const ColorAttachment& color) {
	if (texture == nil) {
		return;
	}
	RegisterMeta(color.meta, 1, false);
	if (g_clearable_images.size() > 512) {
		g_clearable_images.clear();
	}
	g_clearable_images[(__bridge const void*)texture] = color;
}

void ForgetClearableImage(id<MTLTexture> texture) {
	g_clearable_images.erase((__bridge const void*)texture);
}

// 0: nothing made; otherwise the address of the image that was cleared.
static uint64_t ClearImage(id<MTLTexture> base) {
	const auto it = g_clearable_images.find((__bridge const void*)base);
	if (it == g_clearable_images.end() || !MetaClearPending(it->second.meta, 0, 1) ||
	    !MetaClearNamesColour(it->second.meta) || (base.usage & MTLTextureUsageRenderTarget) == 0) {
		return 0;
	}
	const auto color = it->second;
	double value[4] = {};
	if (!TakeColorClear(color, value)) {
		return 0;
	}
	EndPass(EndReason::Clear);
	MTLRenderPassDescriptor* rp         = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture      = base;
	rp.colorAttachments[0].loadAction   = MTLLoadActionClear;
	rp.colorAttachments[0].storeAction  = MTLStoreActionStore;
	rp.colorAttachments[0].clearColor   = MTLClearColorMake(value[0], value[1], value[2], value[3]);
	(void)BeginRenderPass(rp);
	EndRenderPass();
	MarkImageWritten(color.surface.address, base);
	MutableTargetCounters().sampled_clears++;
	return color.surface.address;
}

std::string ClearLogImages(uint64_t meta) {
	std::string out;
	char        line[160];
	for (const auto& [texture, color]: g_clearable_images) {
		if (color.meta.address == meta) {
			const bool target = g_clearable.contains(texture);
			std::snprintf(line, sizeof(line), " | image 0x%llx %ux%u %p%s%s", static_cast<unsigned long long>(color.surface.address),
			              color.surface.width, color.surface.height, texture, target ? " also a target" : "",
			              (__bridge const void*)FindSurface(color.surface.address) == texture ? "" : " not the newest");
			out += line;
			if (target && g_clearable[texture].color.meta.address != meta) {
				std::snprintf(line, sizeof(line), " of 0x%llx", static_cast<unsigned long long>(g_clearable[texture].color.meta.address));
				out += line;
			}
		}
	}
	for (const auto& [texture, target]: g_clearable) {
		if (target.color.meta.address == meta) {
			std::snprintf(line, sizeof(line), " | target 0x%llx %ux%u %p%s", static_cast<unsigned long long>(target.color.surface.address),
			              target.color.surface.width, target.color.surface.height, texture,
			              (__bridge const void*)FindSurface(target.color.surface.address) == texture ? "" : " not the newest");
			out += line;
		}
	}
	return out;
}

// A pass that only clears, when a fast clear of this texture is pending.
// NPS5_PSM_CLEAR_OWN=1 (off; on in one title's words): ClearOwnTexture below. It costs a pass of its own each time (Sky: about 1.6
// passes and 1.5 ms a frame more), where it is not needed.
static std::atomic<int> g_clear_own {-1};
static bool ClearOwnOn() {
	int on = g_clear_own.load(std::memory_order_relaxed);
	if (on < 0) {
		on = EnvBool("NPS5_PSM_CLEAR_OWN", false) ? 1 : 0;
		g_clear_own.store(on, std::memory_order_relaxed);
	}
	return on == 1;
}
void SetClearOwnForTest(bool on) noexcept {
	g_clear_own.store(on ? 1 : 0, std::memory_order_relaxed);
}
// The clear of a target's compression data into that very texture, of the target's own size: nothing else is made or found
// (another image was drawn over the target's memory since). False: not this texture's clear.
static bool ClearOwnTexture(id<MTLTexture> base, const ColorAttachment& color) {
	if (base.width != color.surface.width || base.height != color.surface.height || base.sampleCount != 1 ||
	    base.textureType != MTLTextureType2D || base.mipmapLevelCount != 1 ||
	    (base.usage & MTLTextureUsageRenderTarget) == 0 || static_cast<uint32_t>(base.pixelFormat) != color.pixel_format ||
	    !TextureNamesMeta(color.surface.address, base, color.meta.address)) {
		return false;
	}
	double value[4] = {};
	if (!TakeColorClear(color, value)) {
		return false;
	}
	EndPass(EndReason::Clear);
	MTLRenderPassDescriptor* rp        = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture     = base;
	rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	rp.colorAttachments[0].clearColor  = MTLClearColorMake(value[0], value[1], value[2], value[3]);
	(void)BeginRenderPass(rp);
	EndRenderPass();
	MarkImageWritten(color.surface.address, base);
	return true;
}

// Returns the address of the image whose compression data's clear was made into `base` just now (0: none was).
static uint64_t MaterializePendingClear(id<MTLTexture> base) {
	if (!AnyMetaClearPending()) {
		return 0;
	}
	const auto it = g_clearable.find((__bridge const void*)base);
	if (it == g_clearable.end()) {
		return ClearImage(base); // (a target knows the colours that only its registers have)
	}
	const auto color = it->second.color;
	if (!MetaClearPending(color.meta, color.base_layer, color.layer_count)) {
		return 0;
	}
	if (FindSurface(color.surface.address) != base) {
		// Another image was drawn over the memory since (a frame's images in one heap, in turns). The hardware shows this
		// one's clear all the same when its T# names that compression data: into this texture alone, as large as it is.
		// Otherwise the clear stays for whatever the game does next.
		if (ClearOwnOn() && color.layer_count == 1 && color.base_layer == 0 && ClearOwnTexture(base, color)) {
			MutableTargetCounters().sampled_clears++;
			return color.surface.address;
		}
		return 0;
	}
	ClearTarget(color);
	MutableTargetCounters().sampled_clears++;
	return color.surface.address;
}

void MaterializeDepthClear(uint64_t address, id<MTLTexture> depth) {
	MaterializeSurfaceFill(depth);
	if (!AnyMetaClearPending()) {
		return;
	}
	const auto it = g_clearable_depth.find(address);
	if (it == g_clearable_depth.end()) {
		return;
	}
	const auto d = it->second;
	if (!MetaClearPending(d.meta, d.base_layer, d.layer_count)) {
		return;
	}
	// A pass that only takes it.
	PassInfo pass;
	pass.depth               = d;
	pass.depth.depth_write   = false;
	pass.depth.stencil_write = false;
	pass.depth.depth_clear   = false;
	pass.depth.stencil_clear = false;
	pass.width               = d.surface.width;
	pass.height              = d.surface.height;
	pass.layers              = d.layer_count;
	pass.formats.depth       = d.pixel_format;
	pass.formats.stencil     = d.has_stencil ? PixelStencil8 : 0;
	pass.formats.samples     = static_cast<uint8_t>(d.surface.samples);
	pass.formats.layered     = pass.layers > 1 ? 1 : 0;
	(void)BeginOrContinue(pass);
	EndPass(EndReason::Clear);
	MutableTargetCounters().sampled_clears++;
}

void NoteTargetRead(id<MTLTexture> texture) {
	DeadRtRead(texture);
}

void NoteTargetDropped(id<MTLTexture> texture) {
	if (DeadRtMode() != 0 && texture != nil) [[unlikely]] {
		g_ledger.Dropped(BaseKey(texture));
	}
}

void SetDeadRtForTest(int mode) noexcept {
	g_deadrt_test = mode;
	g_ledger      = {};
}

DeadRt::Counts GetDeadRtCounts() {
	return g_ledger.Get();
}

void NoteTextureUsed(id<MTLTexture> texture) {
	DeadRtRead(texture);
	if (texture == nil || !StoreStats()) {
		return;
	}
	if (const auto it = g_stored.find(StoredKey(texture)); it != g_stored.end()) {
		it->second.used = true;
	}
}

void NotePassLog(const char* what) {
	if (PassLog()) [[unlikely]] {
		PSM_LOG("pass f%llu -- %s",
		        static_cast<unsigned long long>(GetCounters().presents.load(std::memory_order_relaxed)), what);
	}
}

void NoteSampled(id<MTLTexture> base) {
	if (base == nil) {
		return;
	}
	if (const auto cleared = MaterializePendingClear(base); cleared != 0 && MetaOverFill()) {
		// The image is read through compression data that says cleared: the clear colour is what it shows. A fill of its
		// memory that is still armed (zeros) would be made over that colour here (psm_target.h MetaOverFill).
		if (DropSurfaceFill(cleared)) {
			NoteMetaOverFill(cleared, "sampled");
		}
	}
	MaterializeSurfaceFill(base);
	Sync::NoteImage((__bridge const void*)base, false);
	if (g_sampled_count < 32) {
		g_sampled[g_sampled_count++] = base;
	}
	NoteTextureUsed(base);
	if (!g_pass.open) {
		return;
	}
	// An attachment can be the sRGB twin view of the texture.
	const auto is = [base](const Attached& a) {
		return a.texture != nil && (a.texture == base || a.texture.parentTexture == base);
	};
	for (const auto& color: g_pass.color) {
		if (is(color)) {
			MutableTargetCounters().feedback_breaks++;
			EndPass(EndReason::Feedback);
			return;
		}
	}
	for (auto* plane: {&g_pass.depth, &g_pass.stencil}) {
		if (is(*plane)) {
			Sync::NeedsPassEnd(); // (a dispatch; a draw is in the pass anyway)
			if (plane->written) {
				const bool depth   = plane == &g_pass.depth;
				const bool flushed = plane->flush != g_guest_flush;
				if (const auto mode = DepthFeedback(); depth && (mode == 2 || (mode == 1 && !flushed))) {
					g_counters.depth_kept++;
					plane->sampled = true;
					continue;
				}
				g_counters.depth_breaks += depth ? 1u : 0u;
				g_counters.depth_flushed += depth && flushed ? 1u : 0u;
				MutableTargetCounters().feedback_breaks++;
				EndPass(EndReason::Feedback);
				return;
			}
			// Read-only in this pass so far: memory holds the current contents.
			plane->sampled = true;
		}
	}
}

PassCounters GetPassCounters() {
	return g_counters;
}

int FormatPassStats(char* out, int size, uint32_t frames) {
	static PassCounters last;
	const auto          now = g_counters;
	const double        f   = std::max(frames, 1u);
	const auto          per = [&](uint64_t a, uint64_t b) { return static_cast<double>(a - b) / f; };
	if (size <= 0) {
		return 0;
	}
	int        used   = 0;
	const auto append = [&](const char* format, auto... args) {
		if (used < size - 1) {
			const int n = std::snprintf(out + used, static_cast<size_t>(size - used), format, args...);
			used        = std::min(used + std::max(n, 0), size - 1);
		}
	};
	out[0] = '\0';
	append("passes %.1f (", per(now.passes, last.passes));
	bool first = true;
	for (int i = 0; i < static_cast<int>(EndReason::Count); i++) {
		if (now.ends[i] != last.ends[i]) {
			append("%s%s %.1f", first ? "" : " ", kEndNames[i], per(now.ends[i], last.ends[i]));
			first = false;
		}
	}
	const uint64_t passes = now.passes - last.passes;
	const uint64_t draws  = passes + now.continued - last.continued;
	append(") draws/pass %.1f subset %.1f pred %.1f/%.1f load_mib=%.1f store_mib=%.1f (l/c/d/ns %.0f/%.0f/%.0f/%.0f)",
	       passes != 0 ? static_cast<double>(draws) / static_cast<double>(passes) : 0.0,
	       per(now.merged_subset, last.merged_subset), per(now.predicted, last.predicted),
	       per(now.mispredicted, last.mispredicted), per(now.load_bytes, last.load_bytes) / 1048576.0,
	       per(now.store_bytes, last.store_bytes) / 1048576.0, per(now.loads, last.loads),
	       per(now.clears, last.clears), per(now.dont_care, last.dont_care),
	       per(now.unstored, last.unstored));
	append(" again %.1f MiB (", per(now.again_bytes, last.again_bytes) / 1048576.0);
	for (int i = 0; i < static_cast<int>(EndReason::Count); i++) {
		if (now.again[i] != last.again[i]) {
			append(" %s %.1f", kEndNames[i], per(now.again[i], last.again[i]));
		}
	}
	append(")");
	append(" depth read back %.1f (flushed %.1f) kept %.1f", per(now.depth_breaks, last.depth_breaks),
	       per(now.depth_flushed, last.depth_flushed), per(now.depth_kept, last.depth_kept));
	if (StoreStats()) {
		append(" wasted %.1f stores %.1f MiB", per(now.wasted_stores, last.wasted_stores),
		       per(now.wasted_bytes, last.wasted_bytes) / 1048576.0);
	}
	if (DeadRtMode() != 0) [[unlikely]] {
		static DeadRt::Counts dl;
		const auto&           dn  = g_ledger.Get();
		const auto            mib = [&](uint64_t a, uint64_t b) { return per(a, b) / 1048576.0; };
		append(" deadrt: stored %.1f MiB (%.1f) dead next %.1f MiB (%.1f) later %.1f MiB (%.1f) live %.1f dropped %.1f open %.1f"
		       " waiting %zu acted %.1f MiB broken %llu; loaded %.1f MiB (%.1f) unused %.1f MiB (%.1f); later by end:",
		       mib(dn.stored_bytes, dl.stored_bytes), per(dn.stores, dl.stores), mib(dn.dead_next_bytes, dl.dead_next_bytes),
		       per(dn.dead_next, dl.dead_next), mib(dn.dead_later_bytes, dl.dead_later_bytes), per(dn.dead_later, dl.dead_later),
		       mib(dn.live_bytes, dl.live_bytes), mib(dn.dropped_bytes, dl.dropped_bytes), mib(dn.open_bytes, dl.open_bytes),
		       g_ledger.Waiting(), mib(dn.acted_bytes, dl.acted_bytes), static_cast<unsigned long long>(dn.broken),
		       mib(dn.load_bytes, dl.load_bytes), per(dn.loads, dl.loads), mib(dn.load_unused_bytes, dl.load_unused_bytes),
		       per(dn.load_unused, dl.load_unused));
		for (int i = 0; i < static_cast<int>(EndReason::Count) && i < DeadRt::Reasons; i++) {
			if (dn.later_by_reason[i] != dl.later_by_reason[i]) {
				append(" %s %.1f", kEndNames[i], mib(dn.later_by_reason[i], dl.later_by_reason[i]));
			}
		}
		append(" next by end:");
		for (int i = 0; i < static_cast<int>(EndReason::Count) && i < DeadRt::Reasons; i++) {
			if (dn.next_by_reason[i] != dl.next_by_reason[i]) {
				append(" %s %.1f", kEndNames[i], mib(dn.next_by_reason[i], dl.next_by_reason[i]));
			}
		}
		if (g_ledger.Learn() != 0 && (dn.learned != dl.learned || dn.learned_broken != dl.learned_broken)) {
			PSM_LOG("deadrt learned: left out %.1f MiB (%.1f stores), broken %llu, banned pieces %llu",
			        mib(dn.learned_bytes, dl.learned_bytes), per(dn.learned, dl.learned),
			        static_cast<unsigned long long>(dn.learned_broken), static_cast<unsigned long long>(dn.banned));
		}
		if (dn.broken != dl.broken) {
			static int said = 0;
			if (said++ < 8) {
				PSM_LOG("deadrt: BROKEN: %llu stores proved dead were read before they were overwritten",
				        static_cast<unsigned long long>(dn.broken - dl.broken));
			}
		}
		dl = dn;
	}
	if (now.no_target_draws != last.no_target_draws) {
		append(" no targets: %.1f passes %.1f draws", per(now.no_target_passes, last.no_target_passes),
		       per(now.no_target_draws, last.no_target_draws));
	}
	last = now;
	return used;
}

} // namespace Libs::Graphics::Psm
