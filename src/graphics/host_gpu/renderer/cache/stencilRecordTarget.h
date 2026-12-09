#pragma once

// KYTY_STENCIL_RECORD_TO_TARGET=1 (default off): a colour-target lookup that lands on a stencil
// association record.
//
// A game samples a depth image's stencil plane as a 1-byte texture (the R8 image made there), and
// the next bind of the depth target takes that image as the plane's association record
// (TextureCache::AssociateStencil: from then on it resolves to the depth image's stencil aspect,
// Image::depth_id). When the game later draws into the same memory as an R8 colour target (a pool
// of targets reuses the plane's memory), the exact-backing lookup returns the record and the
// colour target's acquisition ended the emulator ("color target requires rediscovery before final
// acquisition", FindRenderTarget). KYTY_STENCIL_TARGETS_APART only keeps images that are targets
// already apart at association time; here the image was a texture then.
//
// With the switch the lookup dissolves the association: the image leaves the depth image's records
// (it is a colour image of its own again), the plane's current contents are copied into its colour
// backing first (the depth image's stencil aspect, or with KYTY_PRESERVE_STENCIL the plane's saved
// copy when the depth image holds another plane), and the next bind of the depth target makes a
// record of its own beside it: a converted image is never taken as a record again while the switch
// is on (as KYTY_STENCIL_TARGETS_APART does for targets). Guest bytes newer than the plane (a CPU
// write or a GPU buffer write since the record's last refresh) are uploaded by the target's own
// refresh instead of the copy, as the depth bind would have uploaded them into the stencil aspect.
//
// The decisions are here (pure, CPU-tested: tests/StencilRecordTargetTests.cpp); the texture cache
// supplies the facts and performs the steps (TextureCache::StencilRecordToTarget).

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::StencilRecordTarget {

[[nodiscard]] constexpr bool ParseSwitch(const char* value) {
	return value != nullptr && value[0] == '1';
}

// Test hook: -1 = follow the switch, 0/1 = forced.
inline std::atomic<int>& Override() {
	static std::atomic<int> value {-1};
	return value;
}

[[nodiscard]] inline bool Enabled() {
	static const bool on     = ParseSwitch(std::getenv("KYTY_STENCIL_RECORD_TO_TARGET"));
	const int         forced = Override().load(std::memory_order_relaxed);
	return forced < 0 ? on : forced != 0;
}

// What the texture cache knows when a lookup returned an image.
struct Facts {
	bool gate          = false; // KYTY_STENCIL_RECORD_TO_TARGET
	bool render_target = false; // the lookup is a colour-target binding
	bool record        = false; // the image is a stencil association record (depth_id)
	bool depth_alive   = false; // the record's depth image exists
	// The image's own colour backing can hold the plane: native, 1 byte per texel, single sample,
	// one level and one layer, 2D, fully resident.
	bool plain_r8 = false;
	// The depth image's stencil aspect can be copied out: native, single sample, fully resident,
	// the plane on level 0 of a layer the backing has.
	bool readable_stencil = false;
	// KYTY_PRESERVE_STENCIL: the depth image holds this plane (always true without the switch) ...
	bool plane_held = true;
	// ... or else a saved copy of the plane of the depth image's backing extent exists.
	bool saved_plane = false;
	// A definite CPU write or a GPU buffer write reached the plane's memory since the record's last
	// refresh (the depth bind would have uploaded the guest bytes into the stencil aspect).
	bool guest_newer = false;
};

enum class Plan : uint8_t {
	Keep,        // not this case (switch off, not a colour target, not a record): nothing changes
	CopyHeld,    // dissolve, then copy the depth image's stencil aspect into the image
	CopySaved,   // dissolve, then copy the plane's saved copy (KYTY_PRESERVE_STENCIL) into it
	DetachGuest, // dissolve; the target's refresh uploads the newer guest bytes
	DetachOnly,  // dissolve; nothing to copy from (shapes): the image keeps its own contents
};

[[nodiscard]] constexpr Plan Decide(const Facts& f) {
	if (!f.gate || !f.render_target || !f.record) {
		return Plan::Keep;
	}
	if (f.guest_newer) {
		return Plan::DetachGuest;
	}
	if (!f.depth_alive || !f.plain_r8) {
		return Plan::DetachOnly;
	}
	if (f.plane_held) {
		return f.readable_stencil ? Plan::CopyHeld : Plan::DetachOnly;
	}
	return f.saved_plane ? Plan::CopySaved : Plan::DetachOnly;
}

[[nodiscard]] constexpr const char* Name(Plan plan) {
	switch (plan) {
		case Plan::Keep: return "keep";
		case Plan::CopyHeld: return "stencil copied";
		case Plan::CopySaved: return "saved plane copied";
		case Plan::DetachGuest: return "newer guest bytes";
		case Plan::DetachOnly: return "no copy";
	}
	return "?";
}

// AssociateStencil: an image at the plane's exact range and the depth image's extent is passed
// over as the association record (a record of its own is made beside it) when it is a colour or
// depth target and KYTY_STENCIL_TARGETS_APART is on, or when this switch converted it.
[[nodiscard]] constexpr bool KeepApart(bool targets_apart, bool gate, bool target_usage,
                                       bool converted) {
	return (targets_apart && target_usage) || (gate && converted);
}

// The condition FindRenderTarget exits on (rediscovery needed).
[[nodiscard]] constexpr bool StaleColorTarget(bool registered, bool record, bool needs_rebind) {
	return !registered || record || needs_rebind;
}

struct CopyExtent {
	uint32_t                         width  = 0;
	uint32_t                         height = 0;
	[[nodiscard]] constexpr bool     Empty() const { return width == 0 || height == 0; }
	[[nodiscard]] constexpr uint64_t Bytes() const { return uint64_t {width} * height; }
};

// The texels both backings have (the plane is 1 byte per texel: also the staging bytes).
[[nodiscard]] constexpr CopyExtent Overlap(uint32_t depth_width, uint32_t depth_height,
                                           uint32_t image_width, uint32_t image_height) {
	return {std::min(depth_width, image_width), std::min(depth_height, image_height)};
}

// The order of the steps (the texture cache's Ops; the CPU test drives a fake): Detach first (the
// image stops resolving to the depth image, so the residency refresh before the copy and the
// target's own refresh write its colour backing, not the stencil aspect), then the copy, then the
// mark that keeps it apart.
template <class Ops>
Plan Apply(Ops& ops, const Facts& facts) {
	const auto plan = Decide(facts);
	if (plan == Plan::Keep) {
		return plan;
	}
	ops.Detach();
	switch (plan) {
		case Plan::CopyHeld: ops.CopyHeld(); break;
		case Plan::CopySaved: ops.CopySaved(); break;
		default: break;
	}
	ops.MarkConverted(plan);
	return plan;
}

} // namespace Libs::Graphics::StencilRecordTarget
