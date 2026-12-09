#pragma once

// KYTY_TEXCACHE_OVERLAP_RESOLVE=1 (default off): an equal-address image overlap the texture cache
// used to end the emulator over ("unresolvable equal-address image overlap") is resolved as two
// separate guest layouts.
//
// The case: a lookup finds a cached image at the request's address with the same type, pixel
// format, block extent, block size, tile mode, host level and layer counts, colour transform and
// (host-level) mip layout, but the request's guest range is LARGER. TextureCache::ResolveOverlap
// had no rule for it. The way it happens: the mip clamp (KYTY_CLAMP_MIP_TO_EXTENT) keeps a T# that
// declares more levels than its extent holds at the host's level count, while the guest layout
// (ImageInfo::layout_levels / GuestLevels(), the range size) follows the declared count. Two T#s of
// the same extent at the same address that declare different level counts then have equal host
// descriptions (the host-level mip_layout is computed from the clamped count, so it compares equal)
// but different guest sizes, e.g. a 16x16 8-bit SW_256B texture: 5 levels = 0x500 bytes, 11
// declared levels (clamped to 5) = 0xb00; a 64x64 8-bit SW_4KB one: 7 levels = 0x1000, 11 declared
// = 0x4000. They are different guest layouts: the tiled layout puts the smallest levels first, so
// every level's offset moves with the declared count (16x16 at +0x400 vs +0xa00).
//
// With the switch the request is treated like the existing "separate guest layouts" rule (a
// tile-mode or mip-layout change at the same address): the cached image is retired when it is safe
// to delete (not used for NumFramesBeforeRemoval ticks), otherwise kept as an alias, and the
// request gets an image of its own, initialised from guest memory (or from the bytes the GPU /
// other images own, as for any new image). Neither image's contents are copied into the other
// (their texel layouts differ). Every other overlap keeps its rule; nothing changes while the
// switch is off except that the abort now prints both descriptions first.
//
// The reverse order (the request covers FEWER bytes, the cached image declares more levels) already
// takes the cached image and does not abort; with the switch on it is counted ("reverse" census)
// without changing it.
//
// The decisions are here (pure, CPU-tested: tests/OverlapResolveTests.cpp); the texture cache
// supplies the facts.

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::OverlapResolve {

[[nodiscard]] constexpr bool ParseSwitch(const char* value) {
	return value != nullptr && value[0] == '1';
}

[[nodiscard]] inline bool Enabled() {
	static const bool on = ParseSwitch(std::getenv("KYTY_TEXCACHE_OVERLAP_RESOLVE"));
	return on;
}

// One image description as the equal-address rules see it (ImageInfo's fields as plain values).
struct Desc {
	uint64_t address = 0;
	uint64_t size    = 0; // guest range size (follows the declared level count)
	uint32_t width   = 1;
	uint32_t height  = 1;
	uint32_t depth   = 1;
	uint32_t pitch   = 0;
	uint32_t levels  = 1; // host levels (resources.levels; the mip clamp limits it to the extent)
	uint32_t guest_levels = 1; // ImageInfo::GuestLevels(): the level count the guest layout follows
	uint32_t layers       = 1;
	uint32_t pixel_format = 0; // vk::Format value
	uint32_t guest_format = 0; // Prospero::BufferFormat value
	uint32_t type         = 0; // Prospero::ImageType value
	uint32_t tile         = 0; // Prospero::TileMode value
	uint32_t bytes_per_block = 0;
	uint32_t samples         = 1;
	uint64_t mip0_offset     = 0; // mip_layout[0] (host-level layout)
	uint64_t mip0_size       = 0;
};

enum class Action : uint8_t {
	NotThisCase, // not the unresolvable pair: an earlier overlap rule applies
	Abort,       // switch off: the emulator ends as before
	Separate,    // switch on: separate guest layouts (retire the cached image if safe, the request
	             // gets its own)
};

enum class Cause : uint8_t {
	DeclaredLevels, // same host levels, different declared level count (mip clamp): every level's
	                // offset differs
	Other,          // same host description, a larger guest range for another reason
};

struct Verdict {
	Action action = Action::NotThisCase;
	Cause  cause  = Cause::Other;
};

// The pair ResolveOverlap reaches its unresolvable end with (it has already compared block extent,
// block size, tile mode, mip layout, colour transform and the volume / view / mip-tail rules): same
// address, type and pixel format, and the request covers more bytes than the cached image.
[[nodiscard]] constexpr bool Unresolvable(const Desc& requested, const Desc& cached) {
	return requested.address == cached.address && requested.type == cached.type &&
	       requested.pixel_format == cached.pixel_format && requested.size > cached.size;
}

[[nodiscard]] constexpr Cause CauseOf(const Desc& requested, const Desc& cached) {
	return requested.levels == cached.levels && requested.guest_levels != cached.guest_levels
	           ? Cause::DeclaredLevels
	           : Cause::Other;
}

[[nodiscard]] constexpr Verdict Decide(bool enabled, const Desc& requested, const Desc& cached) {
	if (!Unresolvable(requested, cached)) {
		return {Action::NotThisCase, CauseOf(requested, cached)};
	}
	return {enabled ? Action::Separate : Action::Abort, CauseOf(requested, cached)};
}

// Census only: the same pair in the other order (the request covers fewer bytes and declares a
// different level count for the same host levels); the existing rule hands it the cached image.
[[nodiscard]] constexpr bool ReverseDeclared(const Desc& requested, const Desc& cached) {
	return requested.address == cached.address && requested.type == cached.type &&
	       requested.pixel_format == cached.pixel_format && requested.size < cached.size &&
	       requested.levels == cached.levels && requested.guest_levels != cached.guest_levels;
}

// nps5 rystrobe KYTY_TEXCACHE_FORMAT_SEPARATE=1 (default off): an equal-address request whose pixel
// format differs from the cached image's is handed the cached image as a view when the two formats
// are in one size class (ImageViewOps::FormatsCompatible: R32Uint, B10G11R11Ufloat, RGBA8 and
// A2B10G10R10 are all "32-bit"). A frame graph that reuses transient memory can put a float colour
// target on the bytes a uint image used earlier: the lit scene colour (B10G11R11) of one of two
// per-frame sets then lives on an R32Uint native image (LVD3: every frame of that set black). With
// the switch a WRITING request (colour target or storage image) of another numeric group than the
// cached image gets an image of its own (the same path as a format the size class does not allow);
// reads (sampled textures), same-format and same-group pairs keep the view as before. Groups: float
// (Sfloat, Ufloat), normalised (Unorm, Snorm, Srgb), integer (Uint, Sint).
enum class NumericGroup : uint8_t { Unknown, Float, Norm, Int };

[[nodiscard]] inline bool FormatSeparateEnabled() {
	static const bool on = ParseSwitch(std::getenv("KYTY_TEXCACHE_FORMAT_SEPARATE"));
	return on;
}

// From a format's name (vk::to_string, e.g. "B10G11R11UfloatPack32", "R32Uint", "R8G8B8A8Srgb");
// depth / stencil and unknown names: Unknown (never separated).
[[nodiscard]] inline NumericGroup GroupOfName(const char* name) {
	if (name == nullptr) return NumericGroup::Unknown;
	const auto has = [&](const char* s) { return std::strstr(name, s) != nullptr; };
	if (name[0] == 'D' || name[0] == 'S' || has("Undefined"))
		return NumericGroup::Unknown; // D16Unorm, S8Uint, D32Sfloat..
	// Block-compressed formats (Bc4UnormBlock, Astc..Block, Etc2..Block): a storage write through
	// an uncompressed uint view (GPU block compression, "block-texel-compatible views") must reach
	// the compressed image: never separated.
	if (has("Block")) return NumericGroup::Unknown;
	if (has("Uint") || has("Sint")) return NumericGroup::Int;
	if (has("Sfloat") || has("Ufloat")) return NumericGroup::Float;
	if (has("Unorm") || has("Snorm") || has("Srgb")) return NumericGroup::Norm;
	return NumericGroup::Unknown;
}

// The decision: true = the request must not get the cached image (as a view); it gets an image of
// its own. `alias_bytes` = TextureCache::AliasBytesEnabled(): the two images over the same bytes
// stay coherent only through the alias-bytes ownership rules (without them, e.g.
// KYTY_IMAGE_ALIAS_AGE=ticks, they would diverge): switch on without alias bytes == off. A cached
// video-out image or one with a depth / stencil association is never separated from.
[[nodiscard]] constexpr bool FormatSeparate(bool enabled, bool writes, uint32_t requested_format,
                                            uint32_t cached_format, NumericGroup requested,
                                            NumericGroup cached, bool alias_bytes = true,
                                            bool cached_video_out   = false,
                                            bool cached_depth_assoc = false) {
	return enabled && alias_bytes && writes && !cached_video_out && !cached_depth_assoc &&
	       requested_format != cached_format && requested != NumericGroup::Unknown &&
	       cached != NumericGroup::Unknown && requested != cached;
}

// Log-only census (Fable round 3): a WRITING request of another format but the SAME numeric group
// than the image it gets as a view (B10G11R11 written over an R16G16 float image, RGBA8 over
// A2B10G10R10): the same reuse with another channel layout, kept as a view (not separated), counted
// to see where else it happens.
[[nodiscard]] constexpr bool SameGroupOtherLayout(bool writes, uint32_t requested_format,
                                                  uint32_t cached_format, NumericGroup requested,
                                                  NumericGroup cached) {
	return writes && requested_format != cached_format && requested != NumericGroup::Unknown &&
	       requested == cached;
}

// The same-backing lookup (TextureCache::FindImageWithSameBacking) returns the last match at the
// address, which can be a view-compatible image of another format. With the switch the preference
// is: an image of the request's own format (the one a separated writing lookup made), then one of
// the request's numeric group (a view that FormatSeparate would keep), then the last match as
// before - so a third format at the address does not separate again (one more image each time), and
// every reader sees the image the writer wrote.
enum class Pick : uint8_t { Last, Exact, SameGroup };

[[nodiscard]] constexpr Pick PickSameBacking(bool enabled, bool any_match, bool exact_match,
                                             bool same_group_match) {
	if (!enabled || !any_match) return Pick::Last;
	if (exact_match) return Pick::Exact;
	if (same_group_match) return Pick::SameGroup;
	return Pick::Last;
}

// Log throttle: the first 16 events, then powers of two.
[[nodiscard]] constexpr bool LogThis(uint64_t n) {
	return n != 0 && (n <= 16 || (n & (n - 1)) == 0);
}

[[nodiscard]] constexpr const char* CauseName(Cause cause) {
	return cause == Cause::DeclaredLevels ? "declared-levels" : "other";
}

// "addr=0x... size=0x... 16x16x1 pitch=16 levels=5 guest=11 layers=1 fmt=9 gfmt=1 type=9 tile=1
// bpb=1 samples=1 mip0=0x400+0x100"; returns snprintf's length (the text is cut at n - 1
// characters).
inline int FormatDesc(char* out, size_t n, const Desc& d) {
	return std::snprintf(out, n,
	                     "addr=0x%016" PRIx64 " size=0x%" PRIx64
	                     " %ux%ux%u pitch=%u levels=%u guest=%u layers=%u fmt=%u "
	                     "gfmt=%u type=%u tile=%u bpb=%u samples=%u mip0=0x%" PRIx64 "+0x%" PRIx64,
	                     d.address, d.size, d.width, d.height, d.depth, d.pitch, d.levels,
	                     d.guest_levels, d.layers, d.pixel_format, d.guest_format, d.type, d.tile,
	                     d.bytes_per_block, d.samples, d.mip0_offset, d.mip0_size);
}

} // namespace Libs::Graphics::OverlapResolve
