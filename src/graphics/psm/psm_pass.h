#ifndef KYTY_GRAPHICS_PSM_PASS_H_
#define KYTY_GRAPHICS_PSM_PASS_H_

// psm: Metal render passes from PassInfo (psm_target.h): load/store actions, clears, pass merging.

#include "graphics/psm/psm_deadrt.h"
#include "graphics/psm/psm_dissolve.h"
#include "graphics/psm/psm_target.h"

#include <array>
#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm {

// Why a render pass ended (statistics; the perf line prints the split of each frame).
enum class EndReason : uint8_t {
	Targets,  // the next draw has other targets
	Clear,    // the next draw clears a target the pass already drew to
	Feedback, // the next draw samples a target the pass wrote
	Compute,  // a dispatch
	Blit,     // a copy/upload/fill
	Barrier,  // a guest sync point (psmsync)
	Commit,   // command buffer end (tick)
	Flip,
	Resolve,
	Other,
	Count
};

struct ActivePass {
#ifdef __OBJC__
	id<MTLRenderCommandEncoder> encoder = nil; // nil: nothing to draw into, skip the draw
#endif
	uint64_t      serial     = 0;     // unique per Metal pass: state caches of an encoder reset on it
	bool          new_pass   = false; // this call began it
	TargetFormats formats;            // of the whole pass: the pipeline key
	uint32_t      color_mask = 0;     // attached slots
	uint32_t      width      = 0;
	uint32_t      height     = 0;
	uint32_t      layers     = 1;
	bool          has_depth   = false;
	bool          has_stencil = false;
	// Reserved, always false: a clear draw begins a new pass, whose load action clears.
	bool depth_clear_in_draw   = false;
	bool stencil_clear_in_draw = false;

	// Colour write mask (in MTLColorWriteMask order, see PhysicalWriteMask) of `slot` for a draw
	// whose own targets are `pass`: 0 for an attachment the draw does not have.
	[[nodiscard]] uint8_t WriteMask(const PassInfo& pass, uint32_t slot) const {
		return pass.color[slot].bound ? pass.color[slot].write_mask : 0;
	}
};

// Guest component mask (bit 0 = red) -> MTLColorWriteMask (red = 8 ... alpha = 1).
[[nodiscard]] inline constexpr uint32_t MetalWriteMask(uint8_t mask) {
	return ((mask & 1u) << 3u) | ((mask & 2u) << 1u) | ((mask & 4u) >> 1u) | ((mask & 8u) >> 3u);
}

// The encoder for a draw with these targets: the open one when the draw's targets are all
// attachments of it (same texture, level, layer; the rest of the attachments stay bound with write
// mask 0), otherwise a new pass. The reference is valid until the next call.
const ActivePass& BeginOrContinue(const PassInfo& pass);
// A matched first draw may request fragment timestamps. Hold only its final Metal draw
// until a continuation (issue in full) or EndPass (one draw confirmed).
const ActivePass& BeginOrContinue(const PassInfo& pass, double dissolve_ms);
[[nodiscard]] bool TimingDissolve();
#ifdef __OBJC__
using DissolveIssue = void (*)(id<MTLRenderCommandEncoder>, const Dissolve::Decision&, uint32_t instances, bool rebind);
[[nodiscard]] uint32_t DissolveDivisor();
void HoldDissolve(uint32_t instances, DissolveIssue issue, MTLScissorRect scissor);
#endif
// The same in a pass of its own, with the draw's own targets only: the pipeline for the larger set is not
// built yet, the one for this set is.
const ActivePass& BeginApart(const PassInfo& pass);

#ifdef __OBJC__
// NPS5_PSM_FEEDBACK_EARLY_VERIFY (psm_fe2verify.mm): the colour attachments of the open pass (nil: none in that slot), their
// level and first layer.
void OpenColorTargets(__strong id<MTLTexture> (&textures)[MaxColorTargets], uint32_t (&mips)[MaxColorTargets],
                      uint32_t (&layers)[MaxColorTargets]);
#endif
// Ends the open pass, if any. psm_device calls it before any other encoder and before a commit.
void EndPass(EndReason reason);
// Why the pass that ends next will end (psmsync: Barrier before asking for another encoder).
void NoteEndReason(EndReason reason);
[[nodiscard]] bool PassOpen();
// A draw with these targets will open a pass of its own (false: it may still have to).
[[nodiscard]] bool OpensPass(const PassInfo& pass);
[[nodiscard]] uint64_t PassSerial(); // 0: none open
// The open pass is ended because a draw of `pass` needs one whose vertex stages wait
// (Sync::VertexSamples): for a while such a pass waits from its start.
void NoteVertexSplit(const PassInfo& pass);
// The guest flushed what it has drawn so far (psm_sync's barriers), for shaders to read.
void NoteGuestFlush();
// Nothing to do today (BeginOrContinue already marked the draw's targets as written).
void NoteDrawEncoded(const PassInfo& pass);

struct PassCounters {
	uint64_t passes = 0, continued = 0, merged_subset = 0; // draws kept in a pass with more targets
	uint64_t no_target_passes = 0, no_target_draws = 0; // passes without attachments, their draws
	uint64_t predicted = 0, mispredicted = 0;              // passes begun with the next pass's targets
	uint64_t ends[static_cast<int>(EndReason::Count)] {};
	uint64_t loads = 0, clears = 0, dont_care = 0; // attachments by load action
	uint64_t unstored = 0;                         // attachments no draw wrote: not stored
	uint64_t load_bytes = 0, store_bytes = 0;      // attachment bytes (tile memory <-> memory)
	uint64_t clear_draws = 0;                      // depth_clear_in_draw
	// Passes begun with the targets of the one before, by why that one ended; what they load.
	uint64_t again[static_cast<int>(EndReason::Count)] {};
	uint64_t again_bytes = 0;
	uint64_t wasted_stores = 0, wasted_bytes = 0; // NPS5_PSM_STORE_STATS
	// Draws that sample the depth their pass has written: the pass was ended, of those with a guest
	// flush since; it was kept (NPS5_PSM_DEPTH_FEEDBACK).
	uint64_t depth_breaks = 0, depth_flushed = 0, depth_kept = 0;
};
// The pass log (NPS5_PSM_PASSLOG) also names what comes between passes.
void NotePassLog(const char* what);
#ifdef __OBJC__
// Something outside the passes reads the texture (NPS5_PSM_STORE_STATS, NPS5_PSM_DEADRT).
void NoteTextureUsed(id<MTLTexture> texture);
// NPS5_PSM_DEADRT (psm_deadrt.h): psmtex reads a target's texture (a copy, a resolve, a bind, a present) / frees it
// or gives up its contents. Nothing when the census is off.
void NoteTargetRead(id<MTLTexture> texture);
void NoteTargetDropped(id<MTLTexture> texture);
#endif
// Tests: NPS5_PSM_DEADRT as 0 (off), 1 (census) or 2 (census + NPS5_PSM_DEADRT_ACT); clears the census. -1: the words.
void SetDeadRtForTest(int mode) noexcept;
[[nodiscard]] DeadRt::Counts GetDeadRtCounts();
[[nodiscard]] PassCounters GetPassCounters();
// "passes 70 (targets 40 clear 5 compute 20 ...) draws/pass 3.4 load_mib=120 store_mib=180" of the
// difference to the previous call divided by `frames`. NUL-terminated; returns the length.
int FormatPassStats(char* out, int size, uint32_t frames);
// Tests: NPS5_PSM_CLEAR_OWN on or off (psm_pass.mm ClearOwnTexture).
void SetClearOwnForTest(bool on) noexcept;

// Encoders come from psm_device (BeginRenderPass/EndRenderPass). Contract: before psm_device itself
// ends the render encoder (another encoder kind, a commit) it calls EndPass(reason) here, which
// calls its EndRenderPass(). EndRenderPass must not call EndPass.

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_PASS_H_
