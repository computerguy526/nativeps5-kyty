#ifndef KYTY_GRAPHICS_PSM_PSM_DEPTH_USE_H_
#define KYTY_GRAPHICS_PSM_PSM_DEPTH_USE_H_

// psm: whether a draw uses its depth target at all (the same decision as the normal renderer's depthTargetActive.h).
//
// KYTY_DEPTH_COMPRESS_DISABLE_BIND=1: a title fast-clears the HTILE of a depth image (a compute fill: every tile cleared, depth
// 1.0), then draws once with the depth and stencil tests off and DB_RENDER_CONTROL.DEPTH_COMPRESS_DISABLE set, which writes the
// clear value into the depth memory, and later samples that memory as a plain image. With that draw's depth target left unbound
// the pending clear never lands and the image reads 0 (Rayman: the 1x1 stand-in shadow map of levels without sun: "0" for "lit"
// is a white light bar). Off in every other title.
//
// Pure: tests/psm/psm_depth_bind_test.cpp.

namespace Libs::Graphics::Psm {

struct DepthUse {
	bool z_enable               = false; // DB_DEPTH_CONTROL
	bool depth_bounds_enable    = false;
	bool stencil_enable         = false;
	bool depth_clear_enable     = false; // DB_RENDER_CONTROL
	bool stencil_clear_enable   = false;
	bool copy_depth_to_color    = false;
	bool copy_stencil_to_color  = false;
	bool depth_compress_disable = false;
	bool htile_acceleration     = false; // DB_Z_INFO
	bool has_stencil            = false; // DB_STENCIL_INFO names a format
};

[[nodiscard]] constexpr bool DepthTargetUsed(const DepthUse& u, bool compress_disable_bind) noexcept {
	const bool depth = u.z_enable || u.depth_bounds_enable || u.depth_clear_enable || u.copy_depth_to_color ||
	                   (u.depth_compress_disable && u.htile_acceleration && compress_disable_bind);
	const bool stencil = u.has_stencil && (u.stencil_enable || u.stencil_clear_enable || u.copy_stencil_to_color);
	return depth || stencil;
}

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_PSM_DEPTH_USE_H_
