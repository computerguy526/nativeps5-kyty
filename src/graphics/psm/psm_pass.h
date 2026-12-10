#ifndef KYTY_GRAPHICS_PSM_PASS_H_
#define KYTY_GRAPHICS_PSM_PASS_H_

// psm: Metal render passes from PassInfo (psm_target.h): load/store actions, clears, pass merging.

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
	// The draw's depth/stencil clear (DB_RENDER_CONTROL) was not made by the pass's load action
	// (the pass was already open): draw it as the hardware does - depth func Always with writes on,
	// viewport znear = zfar = the clear value (stencil: Always/Replace with the clear value).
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

// Ends the open pass, if any. psm_device calls it before any other encoder and before a commit.
void EndPass(EndReason reason);
// Why the pass that ends next will end (psmsync: Barrier before asking for another encoder).
void NoteEndReason(EndReason reason);
[[nodiscard]] bool PassOpen();
[[nodiscard]] uint64_t PassSerial(); // 0: none open
// Per-draw bookkeeping after the encode (marks the draw's targets as written).
void NoteDrawEncoded(const PassInfo& pass);

struct PassCounters {
	uint64_t passes = 0, continued = 0, merged_subset = 0; // draws kept in a pass with more targets
	uint64_t ends[static_cast<int>(EndReason::Count)] {};
	uint64_t loads = 0, clears = 0, dont_care = 0; // attachments by load action
	uint64_t load_bytes = 0, store_bytes = 0;      // attachment bytes (tile memory <-> memory)
	uint64_t clear_draws = 0;                      // depth_clear_in_draw
};
[[nodiscard]] PassCounters GetPassCounters();
// "passes 70 (targets 40 clear 5 compute 20 ...) draws/pass 3.4 load 120 MB store 180 MB" of the
// difference to the previous call divided by `frames`. NUL-terminated; returns the length.
int FormatPassStats(char* out, int size, uint32_t frames);

#ifdef __OBJC__
// The encoder owner (psm_device) sets these at start. Contract: before psm_device itself ends the
// render encoder (another encoder kind, a commit) it calls EndPass(reason), which calls `end`.
struct PassHost {
	// Begins a render encoder on the open command buffer (ends any other encoder first).
	id<MTLRenderCommandEncoder> (*begin)(MTLRenderPassDescriptor* descriptor) = nullptr;
	// Ends the open render encoder.
	void (*end)() = nullptr;
	id<MTLDevice> (*device)()                = nullptr;
	id<MTLBlitCommandEncoder> (*blit)()      = nullptr; // begins/continues a blit encoder
};
void SetPassHost(const PassHost& host);
#endif

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_PASS_H_
