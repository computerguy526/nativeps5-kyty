#pragma once

// KYTY_STENCIL_SAME_PLANE=1 (default off): two stencil association records of the same plane of one
// depth image act as one.
//
// A depth image's stencil aspect is the native copy of one stencil plane (Image::stencil_holder,
// the record the last depth binding associated: TextureCache::AssociateStencil). The depth image
// can list a second record over exactly the same guest range: an image already at the plane's range
// (a texture the game made there, same extent) is taken as the association while the record made
// earlier for that plane stays in Image::stencil_ids. Both cover the same bytes and both upload
// into the same stencil aspect, but every write to the plane updated only one of them:
//  - a fill of the plane that becomes a stencil clear (ClearImageFromBuffer) commits only one
//  matching record, so a
//    GPU buffer write into the plane made before the fill stays pending on the other one;
//  - the depth binding refreshes the holder only.
// A later refresh of the other record (a read: the stencil sampled through it or through a
// single-sample copy of the depth image, which refreshes every record) then rebuilt the whole
// stencil aspect from guest bytes the clear had superseded: every stencil value the draws wrote
// since the clear was lost. (Seen as an object-class stencil, tested with stencil EQUAL by a
// highlight-mask pass, that was zero in one frame parity only: the parity whose depth image had a
// texture at its plane's range.) On the console the plane memory is the stencil: there is one copy.
//
// With the switch:
//  - (forward) a refresh of a record that is not the holder, where the holder is a record of the
//  same depth image
//    with the same range and stencil subresources, refreshes the holder instead (its own rules
//    decide what to upload, KYTY_STENCIL_WRITE_PARTIAL included) and marks the record in sync
//    (nothing pending: every write into the range marked both records, so what the holder has not
//    taken was superseded). A record that is CPU-dirty while the holder is not keeps the old
//    behaviour (that write would not reach the holder's refresh).
//  - (fill) a stencil clear from a fill of exactly the plane's range commits every record of the
//  cleared depth image
//    with that range and those subresources, not only the first one found.
//
// The decisions are here (pure, CPU-tested: tests/StencilSamePlaneTests.cpp); the texture cache
// supplies the facts.

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::StencilSamePlane {

[[nodiscard]] constexpr bool ParseSwitch(const char* value) {
	return value != nullptr && value[0] == '1';
}

[[nodiscard]] inline bool Enabled() {
	static const bool on = ParseSwitch(std::getenv("KYTY_STENCIL_SAME_PLANE"));
	return on;
}

// A guest range and the stencil subresources (base layer, layer count, level count) a record
// covers.
struct Plane {
	uint64_t address     = 0;
	uint64_t size        = 0;
	uint32_t base_layer  = 0;
	uint32_t layer_count = 0;
	uint32_t level_count = 0;

	[[nodiscard]] constexpr bool operator==(const Plane& other) const {
		return address == other.address && size == other.size && base_layer == other.base_layer &&
		       layer_count == other.layer_count && level_count == other.level_count;
	}
};

// What the texture cache knows when a stencil association record is refreshed.
struct Facts {
	bool gate   = false; // KYTY_STENCIL_SAME_PLANE
	bool record = false; // the refreshed image is a stencil association record (depth_id set)
	bool holder_other =
	    false; // its depth image holds another live, registered record (stencil_holder != this)
	bool  holder_record = false; // that holder is a record of the same depth image (its depth_id)
	Plane plane;                 // the refreshed record's range and subresources
	Plane holder_plane;          // the holder's
	bool  cpu_dirty        = false; // the refreshed record is CPU-dirty
	bool  holder_cpu_dirty = false; // the holder is CPU-dirty
};

// Whether the refresh goes to the holder (and the record is marked in sync) instead of uploading
// into the stencil aspect from its own guest bytes.
[[nodiscard]] constexpr bool Forward(const Facts& f) {
	return f.gate && f.record && f.holder_other && f.holder_record && f.plane.size != 0 &&
	       f.plane == f.holder_plane && (!f.cpu_dirty || f.holder_cpu_dirty);
}

// Whether a record of the depth image a fill just cleared (stencil aspect) takes that clear: the
// fill covered exactly its range and the cleared subresources are its own.
[[nodiscard]] constexpr bool TakesFill(bool gate, bool record_of_cleared, const Plane& record,
                                       const Plane& fill) {
	return gate && record_of_cleared && record.size != 0 && record == fill;
}

} // namespace Libs::Graphics::StencilSamePlane
