// psm: CB/DB registers -> render targets, fast clears and colour/depth block operations.
// The register rules are those of host_gpu/renderer/{colorRenderTarget,depthRenderTarget}.cpp.

#include "graphics/psm/psm_depth_use.h"

#include <cstdlib>
#include <cstring>

#include "graphics/psm/psm_target.h"
#include "graphics/psm/psm_maskcopy.h"
#include "graphics/psm/psm_metarules.h"
#include "graphics/psm/psm_dump.h"

#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_format.h"
#include "graphics/psm/psm_htile_expand.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target_internal.h"
#include "graphics/psm/psm_texture_limits.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <cmath>
#include <map>

namespace Libs::Graphics::Psm {

// NPS5_PSM_TARGET_LIMITS (psm_texture_limits.h, default off): a target's slice max beyond Metal's array limit is
// clamped to it; a texture descriptor still over a limit is refused instead of aborting the process.
static std::atomic<int> g_target_limits {-1};
bool TargetLimits() {
	int on = g_target_limits.load(std::memory_order_relaxed);
	if (on < 0) {
		on = EnvBool("NPS5_PSM_TARGET_LIMITS", false) ? 1 : 0;
		g_target_limits.store(on, std::memory_order_relaxed);
	}
	return on == 1;
}
void SetTargetLimitsForTest(int on) noexcept {
	g_target_limits.store(on, std::memory_order_relaxed);
}
static std::atomic<uint32_t> g_target_limit_notes {0};
void NoteTargetLimit(uint64_t address, const char* what, uint32_t asked, uint32_t kept) {
	if (g_target_limit_notes.fetch_add(1, std::memory_order_relaxed) < 16) {
		PSM_LOG("target limit #%u: %s target 0x%llx slice max %u -> %u (Metal array limit %u)",
		        g_target_limit_notes.load(std::memory_order_relaxed), what, (unsigned long long)address, asked, kept,
		        TextureLimits::MaxLayers);
	}
}
uint32_t TargetLimitNotesForTest() noexcept {
	return g_target_limit_notes.load(std::memory_order_relaxed);
}


namespace {

TargetCounters g_counters;

uint32_t SampleCount(uint32_t encoded) {
	return encoded <= 3 ? 1u << encoded : 0;
}

bool TargetBound(const HW::RenderTarget& rt) {
	return rt.base.addr != 0 && rt.info.format != Prospero::ChannelLayout::kInvalid;
}

bool DccAlphaOnMsb(const HW::ColorInfo& info) {
	switch (info.format) {
		case Prospero::ChannelLayout::k10_10_10_2:
		case Prospero::ChannelLayout::k10_10_10_2Float:
		case Prospero::ChannelLayout::k5_5_5_1: return true;
		case Prospero::ChannelLayout::k2_10_10_10:
		case Prospero::ChannelLayout::k1_5_5_5: return false;
		default: break;
	}
	const auto components =
	    Prospero::ResolveRenderTargetFormat(info.format, info.channel_type).components;
	if (components == 1) {
		return info.channel_order != Prospero::ChannelOrder::kStandard;
	}
	return components == 3 || info.channel_order == Prospero::ChannelOrder::kStandard ||
	       info.channel_order == Prospero::ChannelOrder::kAlt;
}

// One colour slot. False: not a target (why != nullptr: unsupported).
bool BuildColor(const HW::RenderTarget& rt, uint32_t mask, ColorAttachment& out, const char*& why) {
	out = {};
	if (!TargetBound(rt)) {
		return false;
	}
	const auto format =
	    TargetFormat(rt.info.format, rt.info.channel_type, rt.info.channel_order);
	if (!format.IsValid()) {
		why = "target: colour format";
		return false;
	}
	const auto samples = SampleCount(rt.attrib.num_fragments);
	const auto levels  = rt.attrib2.num_mip_levels + 1u;
	const bool volume  = rt.attrib3.dimension == 2u;
	if (samples == 0 || levels > 16 || rt.attrib3.dimension > 2u ||
	    rt.view.base_array_slice_index > rt.view.last_array_slice_index) {
		why = "target: colour layout";
		return false;
	}
	auto&          s      = out.surface;
	const uint32_t width  = rt.attrib2.width + 1u;
	const uint32_t height = rt.attrib2.height + 1u;
	const uint32_t depth  = volume ? rt.attrib3.depth + 1u : 1u;
	uint32_t       mip    = rt.view.current_mip_level;
	uint32_t       last   = rt.view.last_array_slice_index;
	if (volume) {
		last = std::min(last, std::max(depth >> mip, 1u) - 1u);
	} else if (last >= TextureLimits::MaxLayers && TargetLimits()) {
		const uint32_t asked = last;
		if (!TextureLimits::ClampTargetSlices(rt.view.base_array_slice_index, last)) {
			why = "target: colour layers";
			return false;
		}
		NoteTargetLimit(rt.base.addr, "colour", asked, last);
	}
	const uint32_t first = std::min(rt.view.base_array_slice_index, last);

	s.address = rt.base.addr;
	s.format  = format.guest_format;
	s.tile    = rt.attrib3.tile_mode;
	s.width   = width;
	s.height  = height;
	s.depth   = depth;
	s.volume  = volume;
	s.layers  = volume ? 1u : last + 1u;
	s.levels  = levels;
	s.samples = samples;
	if (mip >= levels) {
		// A surface with one stored level starts every MIP_LEVEL at its base: a surface of that
		// mip's extent there.
		s.width  = std::max(width >> mip, 1u);
		s.height = std::max(height >> mip, 1u);
		s.levels = 1;
		mip      = 0;
	}
	out.bound             = true;
	out.pixel_format      = format.pixel_format;
	out.bytes_per_element = format.bytes;
	out.mip               = mip;
	out.base_layer        = first;
	out.layer_count       = last - first + 1u;
	out.export_mapping    = format.mapping;
	out.write_mask        = static_cast<uint8_t>(format.mapping.ApplyMask(mask & 0xfu));

	const uint32_t slices = volume ? depth : s.layers;
	TileSizeAlign  size {};
	if (rt.info.dcc_compression_enable && rt.dcc_addr.addr != 0) {
		if (TileGetDccSize(width, height, slices, format.bytes, levels, s.tile, size,
		                   rt.attrib.num_fragments)) {
			out.meta = {MetaKind::Dcc, rt.dcc_addr.addr, size.size};
		}
	} else if (rt.info.cmask_fast_clear_enable && rt.cmask.addr != 0 && !volume && levels == 1 &&
	           s.tile == Prospero::TileMode::kRenderTarget) {
		if (TileGetCmaskSize(width, height, slices, size)) {
			out.meta = {MetaKind::Cmask, rt.cmask.addr, size.size};
		}
	}
	out.meta.clear_word0   = rt.clear_word0.word0;
	out.meta.clear_word1   = rt.clear_word1.word1;
	out.meta.dcc_alpha_msb = DccAlphaOnMsb(rt.info);
	return true;
}

// KYTY_DEPTH_COMPRESS_DISABLE_BIND=1 (Rayman, off otherwise): a draw that only expands a cleared HTILE depth image (depth and stencil
// tests off, DEPTH_COMPRESS_DISABLE set) still has its depth target bound, so that the pending fast clear lands. Left out, the
// 1x1 stand-in shadow map of levels without sun is never cleared and a later read gives 0 where it should give "lit" (white
// light bars). The decision is the normal renderer's own (depthTargetActive.h).
bool CompressDisableBind() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_DEPTH_COMPRESS_DISABLE_BIND");
		return v != nullptr && std::strcmp(v, "1") == 0;
	}();
	return on;
}

bool DepthActive(const HW::Context& hw) {
	const auto& z           = hw.GetDepthRenderTarget();
	const auto& rc          = hw.GetRenderControl();
	const auto& dc          = hw.GetDepthControl();
	const bool  has_stencil = z.stencil_info.format != Prospero::StencilFormat::kInvalid;
	const DepthUse use {dc.z_enable,
	                    dc.depth_bounds_enable,
	                    dc.stencil_enable,
	                    rc.depth_clear_enable,
	                    rc.stencil_clear_enable,
	                    rc.copy_depth_to_color,
	                    rc.copy_stencil_to_color,
	                    rc.depth_compress_disable,
	                    z.z_info.htile_acceleration,
	                    has_stencil};
	return DepthTargetUsed(use, CompressDisableBind());
}

bool StencilFaceWrites(uint8_t func, uint8_t mask, uint8_t write_mask, uint8_t fail, uint8_t zpass,
                       uint8_t zfail) {
	constexpr auto keep = static_cast<uint8_t>(Prospero::StencilOp::kKeep);
	(void)func;
	(void)mask;
	return write_mask != 0 && (fail != keep || zpass != keep || zfail != keep);
}

// The depth target the registers describe, at its read (or write) bases.
bool BuildDepth(const HW::Context& hw, bool write_bases, DepthAttachment& out, const char*& why) {
	out           = {};
	const auto& z = hw.GetDepthRenderTarget();
	if (z.z_info.format == Prospero::DepthFormat::kInvalid) {
		// Stencil-only targets: the depth plane is absent.
		if (z.stencil_info.format != Prospero::StencilFormat::kInvalid) {
			why = "target: stencil without depth";
		}
		return false;
	}
	const uint64_t address = write_bases ? z.z_write_base_addr : z.z_read_base_addr;
	const uint64_t stencil_address =
	    write_bases ? z.stencil_write_base_addr : z.stencil_read_base_addr;
	const auto samples = SampleCount(z.z_info.num_samples);
	const bool z16     = z.z_info.format == Prospero::DepthFormat::kZ16;
	if (address == 0 || samples == 0 || !z.size.valid ||
	    (!z16 && z.z_info.format != Prospero::DepthFormat::kZ32F) ||
	    z.depth_view.slice_start > z.depth_view.slice_max) {
		why = "target: depth state";
		return false;
	}
	uint32_t slice_max = z.depth_view.slice_max;
	if (slice_max >= TextureLimits::MaxLayers && TargetLimits()) {
		if (!TextureLimits::ClampTargetSlices(z.depth_view.slice_start, slice_max)) {
			why = "target: depth layers";
			return false;
		}
		NoteTargetLimit(address, "depth", z.depth_view.slice_max, slice_max);
	}
	const auto mip  = z.depth_view.current_mip_level;
	auto&      s    = out.surface;
	s.address       = address;
	s.format        = z16 ? Prospero::BufferFormat::k16UNorm : Prospero::BufferFormat::k32Float;
	s.tile          = Prospero::TileMode::kDepth;
	s.width         = std::max((uint32_t {z.size.x_max} + 1u) >> mip, 1u);
	s.height        = std::max((uint32_t {z.size.y_max} + 1u) >> mip, 1u);
	s.layers        = slice_max + 1u;
	s.samples       = samples;
	s.is_depth      = true;
	if (s.width > 16384 || s.height > 16384) {
		why = "target: depth extent";
		return false;
	}
	out.bound             = true;
	out.pixel_format      = z16 ? PixelDepth16Unorm : PixelDepth32Float;
	out.bytes_per_element = z16 ? 2 : 4;
	out.base_layer        = z.depth_view.slice_start;
	out.layer_count       = slice_max - z.depth_view.slice_start + 1u;
	out.has_stencil =
	    z.stencil_info.format == Prospero::StencilFormat::k8UInt && stencil_address != 0;
	if (out.has_stencil) {
		out.stencil            = s;
		out.stencil.address    = stencil_address;
		out.stencil.format     = Prospero::BufferFormat::k8UInt;
		out.stencil.is_depth   = false;
		out.stencil.is_stencil = true;
	}
	if (z.z_info.htile_acceleration && z.htile_data_base_addr != 0) {
		TileSizeAlign depth_size {};
		TileSizeAlign stencil_size {};
		TileSizeAlign htile_size {};
		if (TileGetDepthSize(s.width, s.height, 0, z.z_info.format, z.stencil_info.format, true,
		                     stencil_size, htile_size, depth_size, z.z_info.num_samples)) {
			out.meta.kind    = MetaKind::Htile;
			out.meta.address = z.htile_data_base_addr;
			out.meta.size    = uint64_t {htile_size.size} * s.layers;
			out.meta.stencil_compressed =
			    out.has_stencil && !z.stencil_info.htile_stencil_disabled;
		}
	}
	return true;
}

void SetExtent(PassInfo& pass, uint32_t width, uint32_t height, uint32_t layers) {
	pass.width  = std::min(pass.width, width);
	pass.height = std::min(pass.height, height);
	pass.layers = std::min(pass.layers, layers);
}

} // namespace

uint64_t TargetFormats::Hash() const {
	uint64_t   h   = 0xcbf29ce484222325ull;
	const auto mix = [&h](uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
	for (uint32_t i = 0; i < MaxColorTargets; i++) {
		mix(color[i] | (uint64_t {export_mapping[i].packed} << 32u));
	}
	mix(depth);
	mix(stencil);
	mix(samples | (uint32_t {layered} << 8u));
	return h;
}

namespace {

// The colour slots the pixel shader's exports reach: SPI_SHADER_COL_FORMAT of export i is not 0
// (an export of format 0 does not exist). KYTY_CB_SHADER_MASK_EXPORTS=1 (as the recompiler):
// export i goes to the i-th slot CB_SHADER_MASK names, otherwise to slot i.
uint32_t ExportedSlots(const HW::ShaderRegisters& sh) {
	static const bool packed = EnvBool("KYTY_CB_SHADER_MASK_EXPORTS", false);
	uint32_t          slots  = 0;
	uint32_t          index  = 0;
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		if (packed && ((sh.m_cbShaderMask >> (slot * 4u)) & 0xfu) == 0) {
			continue;
		}
		if (sh.target_output_mode[packed ? index : slot] != 0) {
			slots |= 1u << slot;
		}
		index++;
	}
	return slots;
}

void ColorExtents(PassInfo& pass) {
	pass.width = pass.height = pass.layers = UINT32_MAX;
	for (const auto& color: pass.color) {
		if (color.bound) {
			SetExtent(pass, std::max(color.surface.width >> color.mip, 1u),
			          std::max(color.surface.height >> color.mip, 1u), color.layer_count);
		}
	}
	if (pass.depth.bound) {
		SetExtent(pass, pass.depth.surface.width, pass.depth.surface.height,
		          pass.depth.layer_count);
	}
}

void DropColor(PassInfo& pass, uint32_t slot) {
	pass.color[slot] = {};
	pass.color_mask &= ~(1u << slot);
	pass.formats.color[slot]          = 0;
	pass.formats.export_mapping[slot] = {};
}

} // namespace

void LimitColorSlots(PassInfo& pass, uint32_t slots) {
	if ((pass.color_mask & ~slots) == 0) {
		return;
	}
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		if ((slots & (1u << slot)) == 0 && pass.color[slot].bound) {
			DropColor(pass, slot);
		}
	}
	if (!pass.Empty()) {
		ColorExtents(pass);
		pass.formats.layered = pass.layers > 1 ? 1 : 0;
	}
}

void BuildPass(const HW::Context& hw, PassInfo& pass) {
	pass               = {};
	const char* why    = nullptr;
	pass.width         = UINT32_MAX;
	pass.height        = UINT32_MAX;
	pass.layers        = UINT32_MAX;
	const auto mode    = hw.GetColorControl().mode;
	// A slot is attached when the registers write it and the shader exports to it: neither the
	// load nor the store of any other slot is needed.
	const uint32_t written  = hw.GetRenderTargetMask() & hw.GetShaderRegisters().m_cbShaderMask;
	const uint32_t exported = ExportedSlots(hw.GetShaderRegisters());
	uint32_t       samples  = 0;
	if (mode != 0) {
		for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
			const uint32_t mask = (written >> (slot * 4u)) & 0xfu;
			if (mask == 0 || (exported & (1u << slot)) == 0) {
				continue;
			}
			auto& color = pass.color[slot];
			// The mask is the register's; the export mask only decides whether it is attached.
			if (!BuildColor(hw.GetRenderTarget(slot), (hw.GetRenderTargetMask() >> (slot * 4u)) & 0xfu,
			                color, why)) {
				continue;
			}
			if (samples != 0 && samples != color.surface.samples) {
				why   = "target: mixed colour sample counts";
				color = {};
				continue;
			}
			samples = color.surface.samples;
			pass.color_mask |= 1u << slot;
			pass.formats.color[slot]          = color.pixel_format;
			pass.formats.export_mapping[slot] = color.export_mapping;
			SetExtent(pass, std::max(color.surface.width >> color.mip, 1u),
			          std::max(color.surface.height >> color.mip, 1u), color.layer_count);
		}
	}
	// One surface in two slots is left to the draw (psmdraw splits it: which slots the program
	// exports to is not known here).
	if (DepthActive(hw) && BuildDepth(hw, false, pass.depth, why)) {
		auto& d = pass.depth;
		if (samples != 0 && samples != d.surface.samples) {
			why = "target: depth and colour sample counts differ";
			d   = {};
		} else {
			const auto& z  = hw.GetDepthRenderTarget();
			const auto& rc = hw.GetRenderControl();
			const auto& dc = hw.GetDepthControl();
			const auto& sc = hw.GetStencilControl();
			const auto& sm = hw.GetStencilMask();
			samples        = d.surface.samples;
			d.depth_clear  = rc.depth_clear_enable;
			d.depth_write  = d.depth_clear ||
			                (dc.z_enable && dc.z_write_enable && !z.depth_view.depth_write_disable);
			d.depth_clear_value   = hw.GetDepthClearValue();
			d.stencil_clear_value = hw.GetStencilClearValue();
			d.stencil_clear =
			    d.has_stencil && rc.stencil_clear_enable && !z.depth_view.stencil_write_disable;
			d.stencil_write =
			    d.stencil_clear ||
			    (d.has_stencil && dc.stencil_enable && !rc.stencil_clear_enable &&
			     !z.depth_view.stencil_write_disable &&
			     (StencilFaceWrites(dc.stencilfunc, sm.stencil_mask, sm.stencil_writemask,
			                        sc.stencil_fail, sc.stencil_zpass, sc.stencil_zfail) ||
			      (dc.backface_enable &&
			       StencilFaceWrites(dc.stencilfunc_bf, sm.stencil_mask_bf, sm.stencil_writemask_bf,
			                         sc.stencil_fail_bf, sc.stencil_zpass_bf,
			                         sc.stencil_zfail_bf))));
			pass.formats.depth = d.pixel_format;
			if (d.has_stencil) {
				pass.formats.stencil = PixelStencil8;
			}
			SetExtent(pass, d.surface.width, d.surface.height, d.layer_count);
		}
	}
	if (pass.color_mask == 0 && !pass.depth.bound) {
		pass.width = pass.height = pass.layers = 1; // UseNoTargets gives it its area
		samples                                = 1;
	}
	pass.formats.samples = static_cast<uint8_t>(std::max(samples, 1u));
	pass.formats.layered = pass.layers > 1 ? 1 : 0;
	if (why != nullptr) {
		g_counters.unsupported++;
		Unsupported(why);
		// The rest of the pass still draws; only a pass with no target left is dropped.
		if (pass.color_mask == 0 && !pass.depth.bound) {
			pass.unsupported = why;
		}
	}
}

bool UseNoTargets(const HW::Context& hw, PassInfo& pass) {
	static const bool enabled = EnvBool("NPS5_PSM_NO_TARGETS", true);
	if (!enabled || pass.unsupported != nullptr || pass.color_mask != 0 || pass.depth.bound) {
		return false;
	}
	// Every fragment lies inside the scissors and the viewport (primitives are clipped to it), so
	// their far corner bounds the area: not 16384 x 16384 tiles for a 128 x 128 draw.
	const auto& v     = hw.GetScreenViewport();
	const auto& vp    = v.viewports[0];
	int         right = std::min({v.screen_scissor_right, v.window_scissor_right,
	                              v.generic_scissor_right});
	int         bottom = std::min({v.screen_scissor_bottom, v.window_scissor_bottom,
	                               v.generic_scissor_bottom});
	if (v.window_offset_x != 0 || v.window_offset_y != 0) {
		right  = v.screen_scissor_right; // the offset moves the other two
		bottom = v.screen_scissor_bottom;
	} else if (hw.GetScanModeControl().vport_scissor_enable) {
		right  = std::min(right, vp.viewport_scissor_right);
		bottom = std::min(bottom, vp.viewport_scissor_bottom);
	}
	const auto far_edge = [](float scale, float offset) {
		const float edge = std::ceil(offset + std::fabs(scale));
		return edge >= 1.0f && edge <= 16384.0f ? static_cast<int>(edge) : 16384;
	};
	right  = std::min(right, far_edge(vp.xscale, vp.xoffset));
	bottom = std::min(bottom, far_edge(vp.yscale, vp.yoffset));

	pass.width           = static_cast<uint32_t>(std::clamp(right, 1, 16384));
	pass.height          = static_cast<uint32_t>(std::clamp(bottom, 1, 16384));
	pass.layers          = 1;
	pass.formats         = {};
	pass.formats.samples = 1;
	pass.no_targets      = true;
	return true;
}

bool FullOverwriteState(const HW::Context& hw, const PassInfo& pass) {
	if (pass.color_mask == 0) {
		return false;
	}
	const auto& dc = hw.GetDepthControl();
	const auto& cc = hw.GetColorControl();
	const auto& sh = hw.GetShaderRegisters();
	if ((dc.z_enable && dc.zfunc != 7) || dc.stencil_enable || dc.depth_bounds_enable ||
	    cc.mode != 1 || cc.op != 0xcc || sh.db_shader_control.shader_kill_enable ||
	    sh.db_shader_control.shader_mask_export_enable || sh.AlphaToMask() ||
	    pass.formats.samples != 1) {
		return false;
	}
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		const auto& c = pass.color[slot];
		if (!c.bound) {
			continue;
		}
		const auto&    rt = hw.GetRenderTarget(slot);
		const uint32_t components =
		    Prospero::ResolveRenderTargetFormat(rt.info.format, rt.info.channel_type).components;
		const uint32_t all = c.export_mapping.IsIdentity() ? (1u << components) - 1u : 0xfu;
		const uint32_t exported = (sh.m_cbShaderMask >> (slot * 4u)) & 0xfu;
		if (hw.GetBlendControl(slot).enable || (c.write_mask & all) != all ||
		    (exported & all) != all || c.layer_count != 1) {
			return false;
		}
	}
	const auto& v      = hw.GetScreenViewport();
	const auto& vp     = v.viewports[0];
	const auto  width  = static_cast<int>(pass.width);
	const auto  height = static_cast<int>(pass.height);
	const auto  covers = [](float scale, float offset, int extent) {
		const float half = std::fabs(scale);
		return offset - half <= 0.5f && offset + half >= static_cast<float>(extent) - 0.5f;
	};
	if (!covers(vp.xscale, vp.xoffset, width) || !covers(vp.yscale, vp.yoffset, height) ||
	    v.clip_rect_rule != 0xffffu || v.window_offset_x != 0 || v.window_offset_y != 0) {
		return false;
	}
	const auto inside = [&](int left, int top, int right, int bottom) {
		return left <= 0 && top <= 0 && right >= width && bottom >= height;
	};
	return inside(v.screen_scissor_left, v.screen_scissor_top, v.screen_scissor_right,
	              v.screen_scissor_bottom) &&
	       inside(v.window_scissor_left, v.window_scissor_top, v.window_scissor_right,
	              v.window_scissor_bottom) &&
	       inside(v.generic_scissor_left, v.generic_scissor_top, v.generic_scissor_right,
	              v.generic_scissor_bottom) &&
	       (!hw.GetScanModeControl().vport_scissor_enable ||
	        inside(vp.viewport_scissor_left, vp.viewport_scissor_top, vp.viewport_scissor_right,
	               vp.viewport_scissor_bottom));
}

// --- metadata ------------------------------------------------------------------------------------

namespace {

struct Fill {
	uint64_t address = 0, size = 0;
	bool     word_known = false;
	uint32_t word       = 0;
};
struct MetaRange {
	uint64_t size   = 0;
	MetaKind kind   = MetaKind::None;
	uint32_t slices = 1;
	uint64_t armed  = 0; // one bit per slice (up to 64) with a pending fast clear
	bool     target = false; // of a render target (not only of an image that a T# names)
	bool     word_known = false;
	uint32_t word       = 0;
	uint32_t fills = 0, taken = 0, missed = 0; // NPS5_PSM_CLEAR_LOG: since the last summary
	uint64_t use_frame = 0;                    // the last frame a pass bound its image (META_DROP_COVERED)
	uint64_t fill_address = 0, fill_size = 0;  // the memory of the last write that armed a clear (META_KIND_KEEP)
	uint64_t fill_bits = 0; // the slices that write armed (this layout): one taken or disarmed since = the memory says more than it
	// NPS5_PSM_META_LAST_WRITE: the newest write that touched the range without covering a slice of its layout (it is
	// another image's compression data by now, of another size); size 0: none since the last write that did cover one.
	Fill part;
};

// By metadata base address. A few dozen entries a title.
std::map<uint64_t, MetaRange> g_meta;
// Fills of memory that is no known metadata yet: the first clear of a target comes before its
// first bind.
std::array<Fill, 64> g_fills;
uint32_t             g_fill_next = 0;
uint32_t             g_armed     = 0; // ranges with a pending clear

uint64_t FrameNumber();
// psm_metarules.h: the Vulkan path's transient-memory rules (default off).
struct MetaRuleWords {
	bool size = false, covered = false, alias = false;
	bool fill_size = false, covered_all = false, fill_supersedes = false; // v2ray 12-14
	MetaRuleWords() { Reload(); }
	void Reload() {
		fill_size       = EnvBool("NPS5_PSM_FILL_SIZE_RULE", false);
		covered_all     = EnvBool("NPS5_PSM_META_DROP_COVERED_ALL", false);
		fill_supersedes = EnvBool("NPS5_PSM_FILL_WRITE_SUPERSEDES", false);
		size    = EnvBool("NPS5_PSM_META_SIZE_RULE", false);
		covered = EnvBool("NPS5_PSM_META_DROP_COVERED", false);
		alias   = EnvBool("NPS5_PSM_ALIAS_WRITE_SUPERSEDES", false);
	}
};
MetaRuleWords& RuleWords() {
	static MetaRuleWords words;
	return words;
}
bool MetaSizeRule() {
	return RuleWords().size;
}
bool MetaDropCovered() {
	return RuleWords().covered || RuleWords().covered_all;
}
// META_DROP_COVERED(_ALL): whether this range is stale under the write (HTILE only unless _ALL).
bool CoveredRangeStale(MetaKind kind, uint64_t address, uint64_t size, uint64_t base, uint64_t use_frame) {
	return RuleWords().covered_all ? MetaRules::CoveredStaleAnyKind(address, size, base, use_frame, FrameNumber())
	                               : MetaRules::CoveredStale(kind == MetaKind::Htile, address, size, base, use_frame,
	                                                         FrameNumber());
}
bool AliasWriteSupersedes() {
	return RuleWords().alias;
}
uint32_t g_meta_dropped = 0; // ranges the two meta rules dropped (log)

void DropMeta(std::map<uint64_t, MetaRange>::iterator it, const char* why, uint64_t address, uint64_t size) {
	if (SurfLogHits(it->first, it->second.size) || g_meta_dropped < 16) [[unlikely]] {
		PSM_LOG("meta rule (%s) p%llu: range 0x%llx %s+0x%llx dropped by the write 0x%llx+0x%llx (bound p%llu)", why,
		        static_cast<unsigned long long>(GetCounters().presents.load(std::memory_order_relaxed)),
		        (unsigned long long)it->first, it->second.kind == MetaKind::Htile ? "HTILE" : it->second.kind == MetaKind::Dcc ? "DCC" : "CMASK",
		        (unsigned long long)it->second.size, (unsigned long long)address, (unsigned long long)size,
		        (unsigned long long)it->second.use_frame);
	}
	g_meta_dropped++;
	if (it->second.armed != 0) {
		g_armed--;
	}
	g_meta.erase(it);
}


uint64_t SliceBits(uint32_t slices) {
	return slices >= 64 ? ~uint64_t {0} : (uint64_t {1} << slices) - 1u;
}

bool UniformBytes(uint32_t word) {
	return word == (word & 0xffu) * 0x01010101u;
}

// Whether a write of `word` over the metadata means "every tile cleared".
bool WordClears(MetaKind kind, bool known, uint32_t word) {
	switch (kind) {
		// Without the word: a write of the whole HTILE is a clear (what Kyty assumes too).
		case MetaKind::Htile: return !known || (word & 0xfu) == 0;
		case MetaKind::Cmask: return known && word == 0;
		case MetaKind::Dcc:
			if (!known || !UniformBytes(word)) {
				return false;
			}
			switch (word & 0xffu) {
				case 0x00:
				case 0x10:
				case 0x20:
				case 0x40:
				case 0x80:
				case 0xc0: return true;
				default: return false;
			}
		default: return false;
	}
}

// NPS5_PSM_CLEAR_LOG=<n> (0): at most n lines about fast clears that nothing took before the next one
// came (an image that keeps what it had), and every 300 frames the clears of each range that had some.
int64_t ClearLog() {
	static const int64_t lines = EnvInt("NPS5_PSM_CLEAR_LOG", 0);
	return lines;
}

void NoteMissedClear(uint64_t base, uint32_t kind, uint32_t word) {
	static int64_t logged = 0;
	if (logged >= ClearLog()) {
		return;
	}
	logged++;
	PSM_LOG("clear missed f%llu: 0x%llx kind %u word %08x%s",
	        static_cast<unsigned long long>(GetCounters().presents.load(std::memory_order_relaxed)),
	        static_cast<unsigned long long>(base), kind, word, ClearLogImages(base).c_str());
}

const char* KindName(MetaKind kind) {
	return kind == MetaKind::Htile ? "HTILE" : kind == MetaKind::Dcc ? "DCC" : kind == MetaKind::Cmask ? "CMASK" : "?";
}

unsigned long long Presents() {
	return static_cast<unsigned long long>(GetCounters().presents.load(std::memory_order_relaxed));
}

// NPS5_PSM_META_KIND_KEEP: a clear kept across a kind change of its range (first 16 lines, and in the surface log window).
void NoteMetaKindKept(uint64_t base, MetaKind from, MetaKind to, uint64_t bits) {
	const auto n = ++g_counters.meta_kind_kept;
	if (n <= 16 || SurfLogHits(base, 1)) [[unlikely]] {
		PSM_LOG("meta kind keep #%llu p%llu: 0x%llx %s -> %s keeps its armed clear (slices %llx)", static_cast<unsigned long long>(n),
		        Presents(), static_cast<unsigned long long>(base), KindName(from), KindName(to),
		        static_cast<unsigned long long>(bits));
	}
}

// Applies a write to one range; true when it changed the range's state.
void ApplyFill(uint64_t base, MetaRange& range, const Fill& fill) {
	const uint64_t armed_before = range.armed;
	struct Said {
		uint64_t base; const MetaRange& range; const Fill& fill; const uint64_t& before;
		~Said() {
			if (SurfLogHits(base, range.size)) [[unlikely]] {
				PSM_LOG("surf p%llu meta fill 0x%llx %s+0x%llx slices %u%s: write 0x%llx+0x%llx word %d %08x, armed %llx -> %llx",
				        Presents(), (unsigned long long)base, KindName(range.kind), (unsigned long long)range.size, range.slices,
				        range.target ? " target" : "", (unsigned long long)fill.address, (unsigned long long)fill.size,
				        fill.word_known ? 1 : 0, fill.word, (unsigned long long)before, (unsigned long long)range.armed);
			}
		}
	} said {base, range, fill, armed_before};
	const uint64_t bits = MetaRules::CoveredSlices(base, range.size, range.slices, fill.address, fill.size);
	if (bits == 0) {
		if (MetaLastWrite() && fill.size != 0 && fill.address < base + range.size && fill.address + fill.size > base) {
			range.part = fill; // (RegisterMeta: what the memory says once it is read as another layout)
		}
		return;
	}
	range.part  = {};
	const bool was = range.armed != 0;
	if (WordClears(range.kind, fill.word_known, fill.word)) {
		range.fills++;
		if ((range.armed & bits) != 0) {
			range.missed++;
			NoteMissedClear(base, static_cast<uint32_t>(range.kind), fill.word);
		}
		range.armed |= bits;
		range.word_known   = fill.word_known;
		range.word         = fill.word;
		range.fill_address = fill.address;
		range.fill_size    = fill.size;
		range.fill_bits    = bits;
	} else {
		range.armed &= ~bits;
	}
	g_armed += (range.armed != 0 ? 1u : 0u) - (was ? 1u : 0u);
}

float HalfToFloat(uint32_t bits) {
	const uint32_t exponent = (bits >> 10u) & 0x1fu;
	const uint32_t mantissa = bits & 0x3ffu;
	float          value    = 0.0f;
	if (exponent == 0x1fu) {
		value = mantissa != 0 ? 0.0f : 65504.0f;
	} else {
		value = std::ldexp(static_cast<float>(exponent != 0 ? mantissa | 0x400u : mantissa),
		                   static_cast<int>(std::max(exponent, 1u)) - 25);
	}
	return (bits & 0x8000u) != 0 ? -value : value;
}

float SmallFloat(uint32_t bits, uint32_t mantissa_bits) {
	const uint32_t mantissa = bits & ((1u << mantissa_bits) - 1u);
	const uint32_t exponent = bits >> mantissa_bits;
	if (exponent == 0x1fu) {
		return 65024.0f;
	}
	const auto m = static_cast<float>(mantissa) / static_cast<float>(1u << mantissa_bits);
	return exponent == 0 ? std::ldexp(m, -14)
	                     : std::ldexp(1.0f + m, static_cast<int>(exponent) - 15);
}

double Unorm(uint64_t value, uint32_t bits) {
	const uint64_t max = (uint64_t {1} << bits) - 1u;
	return static_cast<double>(value & max) / static_cast<double>(max);
}

double Snorm(uint64_t value, uint32_t bits) {
	const auto shifted = static_cast<int64_t>(value << (64u - bits)) >> (64u - bits);
	return std::max(static_cast<double>(shifted) /
	                    static_cast<double>((int64_t {1} << (bits - 1u)) - 1),
	                -1.0);
}

double SrgbToLinearValue(double v) {
	return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
}

double SignedInt(uint64_t value, uint32_t bits) {
	return static_cast<double>(static_cast<int64_t>(value << (64u - bits)) >> (64u - bits));
}

} // namespace

// CB_COLORn_CLEAR_WORD0/1 hold the texel's own bits.
bool DecodeClearWords(Prospero::BufferFormat format, uint32_t word0, uint32_t word1,
                      double out[4]) {
	using F             = Prospero::BufferFormat;
	const uint64_t bits = word0 | (uint64_t {word1} << 32u);
	const auto     part = [&](uint32_t i, uint32_t width) { return bits >> (i * width); };
	out[0] = out[1] = out[2] = 0.0;
	out[3]                   = 1.0;
	const auto fill = [&](uint32_t count, uint32_t width, auto&& convert) {
		for (uint32_t i = 0; i < count; i++) {
			out[i] = convert(part(i, width), width);
		}
		return true;
	};
	const auto uint_value = [](uint64_t v, uint32_t width) {
		return static_cast<double>(width == 64 ? v : v & ((uint64_t {1} << width) - 1u));
	};
	const auto half = [](uint64_t v, uint32_t) {
		return static_cast<double>(HalfToFloat(static_cast<uint32_t>(v & 0xffffu)));
	};
	const auto full = [](uint64_t v, uint32_t) {
		return static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(v)));
	};
	switch (format) {
		case F::k8UNorm: return fill(1, 8, Unorm);
		case F::k8SNorm: return fill(1, 8, Snorm);
		case F::k8UInt: return fill(1, 8, uint_value);
		case F::k8SInt: return fill(1, 8, SignedInt);
		case F::k8Srgb: return fill(1, 8, Unorm);
		case F::k16UNorm: return fill(1, 16, Unorm);
		case F::k16SNorm: return fill(1, 16, Snorm);
		case F::k16UInt: return fill(1, 16, uint_value);
		case F::k16SInt: return fill(1, 16, SignedInt);
		case F::k16Float: return fill(1, 16, half);
		case F::k8_8UNorm:
		case F::k8_8Srgb: return fill(2, 8, Unorm);
		case F::k8_8SNorm: return fill(2, 8, Snorm);
		case F::k8_8UInt: return fill(2, 8, uint_value);
		case F::k8_8SInt: return fill(2, 8, SignedInt);
		case F::k32UInt: return fill(1, 32, uint_value);
		case F::k32SInt: return fill(1, 32, SignedInt);
		case F::k32Float: return fill(1, 32, full);
		case F::k16_16UNorm: return fill(2, 16, Unorm);
		case F::k16_16SNorm: return fill(2, 16, Snorm);
		case F::k16_16UInt: return fill(2, 16, uint_value);
		case F::k16_16SInt: return fill(2, 16, SignedInt);
		case F::k16_16Float: return fill(2, 16, half);
		case F::k8_8_8_8UNorm: return fill(4, 8, Unorm);
		case F::k8_8_8_8SNorm: return fill(4, 8, Snorm);
		case F::k8_8_8_8UInt: return fill(4, 8, uint_value);
		case F::k8_8_8_8SInt: return fill(4, 8, SignedInt);
		case F::k8_8_8_8Srgb:
			fill(4, 8, Unorm);
			for (uint32_t i = 0; i < 3; i++) {
				out[i] = SrgbToLinearValue(out[i]);
			}
			return true;
		case F::k16_16_16_16UNorm: return fill(4, 16, Unorm);
		case F::k16_16_16_16SNorm: return fill(4, 16, Snorm);
		case F::k16_16_16_16UInt: return fill(4, 16, uint_value);
		case F::k16_16_16_16SInt: return fill(4, 16, SignedInt);
		case F::k16_16_16_16Float: return fill(4, 16, half);
		case F::k32_32UInt: return fill(2, 32, uint_value);
		case F::k32_32SInt: return fill(2, 32, SignedInt);
		case F::k32_32Float: return fill(2, 32, full);
		case F::k11_11_10Float:
			out[0] = SmallFloat(word0 & 0x7ffu, 6);
			out[1] = SmallFloat((word0 >> 11u) & 0x7ffu, 6);
			out[2] = SmallFloat(word0 >> 22u, 5);
			return true;
		case F::k10_10_10_2UNorm:
			for (uint32_t i = 0; i < 3; i++) {
				out[i] = Unorm(word0 >> (10u * i), 10);
			}
			out[3] = Unorm(word0 >> 30u, 2);
			return true;
		case F::k32_32_32_32Float:
		case F::k32_32_32_32UInt:
		case F::k32_32_32_32SInt:
			// The two words cannot hold four channels; a black clear is the common one.
			if (bits == 0) {
				out[3] = 0.0;
				return true;
			}
			return false;
		default:
			if (bits == 0) {
				out[3] = 0.0;
				return true;
			}
			return false;
	}
}

bool DecodeDccCode(const SurfaceMeta& meta, Prospero::BufferFormat format, uint8_t code,
                   double out[4]) {
	if (code == 0x20 || code == 0x10) {
		return DecodeClearWords(format, meta.clear_word0, meta.clear_word1, out);
	}
	const double rgb   = (code & 0x80u) != 0 ? 1.0 : 0.0;
	const double alpha = (code & 0x40u) != 0 ? 1.0 : 0.0;
	out[0] = out[1] = out[2] = rgb;
	out[3]                   = alpha;
	if (!meta.dcc_alpha_msb) {
		std::swap(out[0], out[3]);
	}
	return true;
}

namespace {

// The word of a fill whose shader does not tell it: what the range holds now. Guest memory is the
// GPU's own copy and nothing but the game's fills writes metadata here (the colour block's own
// updates do not exist), so these are the bytes of the last fill - the same clear a frame ago.
bool LastFillWord(uint64_t address, uint64_t size, uint32_t& word) {
	const uint64_t begin = (address + 3u) & ~uint64_t {3};
	const uint64_t end   = (address + size) & ~uint64_t {3};
	if (end < begin + 4u) {
		return false;
	}
	bool first = true;
	for (uint32_t i = 0; i < 8; i++) {
		const uint64_t at = begin + ((((end - begin) - 4u) * i / 7u) & ~uint64_t {3});
		uint32_t       v  = 0;
		if (!Memory::Read(at, &v, sizeof(v)) || (!first && v != word)) {
			return false;
		}
		word  = v;
		first = false;
	}
	return true;
}

// NPS5_PSM_META_PEEK=0: an unknown word arms no DCC/CMASK clear.
bool MetaPeek() {
	static const bool on = EnvBool("NPS5_PSM_META_PEEK", true);
	return on;
}

} // namespace

// HTILEs as the depth block leaves them (psm_htile_expand.h).
namespace {

HtileExpand::Tracker& HtileTracker() {
	static auto* tracker = new HtileExpand::Tracker; // recording thread
	return *tracker;
}

uint64_t g_htile_expands = 0;

} // namespace

void NoteMetadataWrite(uint64_t address, uint64_t size, bool word_known, uint32_t word) {
	if (size == 0 || address == 0) {
		return;
	}
	HtileTracker().Written(address, size);
	Fill fill {address, size, word_known, word};
	const Fill told = fill;
	if (SurfLogHits(address, size)) [[unlikely]] {
		PSM_LOG("surf p%llu metadata write 0x%llx+0x%llx word %d %08x", Presents(), (unsigned long long)address,
		        (unsigned long long)size, word_known ? 1 : 0, word);
	}
	if (DumpBusy()) [[unlikely]] {
		PSM_LOG("cslog metadata write 0x%llx+0x%llx word %d %08x meta %d", static_cast<unsigned long long>(address),
		        static_cast<unsigned long long>(size), word_known ? 1 : 0, word, IsMetadataRange(address, size) ? 1 : 0);
	}
	if (!word_known && MetaPeek() && IsMetadataRange(address, size)) {
		uint32_t   last = 0;
		const bool same = LastFillWord(address, size, last);
		static int logged = 0;
		if (logged < 24) {
			logged++;
			PSM_LOG("metadata write 0x%llx+0x%llx: word not known, holds %08x%s",
			        static_cast<unsigned long long>(address), static_cast<unsigned long long>(size),
			        last, same ? "" : " (mixed)");
			for (const auto& [base, range]: g_meta) {
				if (base < address + size && base + range.size > address) {
					PSM_LOG("  metadata there: 0x%llx+0x%llx %s, slices %u, pending %llx",
					        static_cast<unsigned long long>(base),
					        static_cast<unsigned long long>(range.size),
					        range.kind == MetaKind::Htile  ? "HTILE"
					        : range.kind == MetaKind::Dcc  ? "DCC"
					        : range.kind == MetaKind::Cmask ? "CMASK"
					                                        : "?",
					        range.slices, static_cast<unsigned long long>(range.armed));
				}
			}
		}
		if (same) {
			fill.word_known = true;
			fill.word       = last;
			// HTILE: an unknown word is a clear, whatever it held.
			for (auto it = g_meta.begin(); it != g_meta.end() && it->first < address + size; ++it) {
				if (it->second.kind == MetaKind::Htile && it->first + it->second.size > address) {
					fill.word_known = false;
				}
			}
		}
	}
	bool       known = false;
	// Ranges start at their key; a fill can start up to a few MiB below one (one fill over several
	// targets' metadata), and inside one (a slice).
	for (auto it = g_meta.begin(); it != g_meta.end() && it->first < address + size;) {
		if (it->first + it->second.size > address) {
			known = true;
			if (MetaSizeRule() && MetaRules::OversizedAtBase(address, size, it->first, it->second.size)) {
				DropMeta(it++, "size", address, size);
				continue;
			}
			if (MetaDropCovered() && CoveredRangeStale(it->second.kind, address, size, it->first, it->second.use_frame)) {
				DropMeta(it++, "covered", address, size);
				continue;
			}
			// (what a word that is not known may be is a guess for targets: kernels write all kinds of things to the
			// memory of an image that a frame does not use)
			ApplyFill(it->first, it->second, it->second.target ? fill : told);
		}
		++it;
	}
	if (known) {
		g_counters.meta_writes++;
		return;
	}
	// Metadata is small: anything larger is no metadata fill.
	if (word_known && size <= (uint64_t {8} << 20u)) {
		g_fills[g_fill_next++ % g_fills.size()] = fill;
	}
}

uint32_t NoteMetadataCopy(uint64_t address, uint64_t size, uint64_t source, uint32_t mask) {
	if (size == 0 || address == 0 || source == 0) {
		return 0;
	}
	std::vector<uint32_t> words;
	uint32_t              noted = 0;
	for (auto it = g_meta.begin(); it != g_meta.end() && it->first < address + size; ++it) {
		auto& range = it->second;
		if (it->first + range.size <= address) {
			continue;
		}
		const uint32_t slices = std::clamp(range.slices, 1u, 64u);
		const uint64_t slice  = std::max<uint64_t>(range.size / slices, 1);
		for (uint32_t i = 0; i < slices; i++) {
			const uint64_t lo = (std::max(it->first + i * slice, address) + 3u) & ~uint64_t {3};
			const uint64_t hi = std::min(it->first + (i + 1) * slice, address + size) & ~uint64_t {3};
			uint64_t       from = 0;
			if (hi <= lo || !MaskCopy::SourceRun(mask, (lo - address) / 4u, (hi - lo) / 4u, from)) {
				continue;
			}
			words.resize((hi - lo) / 4u);
			if (!Memory::Read(source + from * 4u, words.data(), hi - lo)) {
				continue;
			}
			Fill       fill {lo, hi - lo, true, 0xffffffffu}; // mixed: a copy, no clear
			const bool one = MaskCopy::UniformWord(words, fill.word);
			static const int64_t lines = EnvInt("NPS5_PSM_META_MASKCOPY_LOG", 0);
			if (static int64_t logged = 0; logged < lines) {
				logged++;
				PSM_LOG("metadata copy f%llu: 0x%llx kind %u slice %u/%u: %s %08x, armed %llx",
				        static_cast<unsigned long long>(GetCounters().presents.load(std::memory_order_relaxed)),
				        static_cast<unsigned long long>(it->first), static_cast<unsigned>(range.kind), i, slices,
				        one ? "word" : "mixed, first", one ? fill.word : words[0], static_cast<unsigned long long>(range.armed));
			}
			ApplyFill(it->first, range, fill);
			noted++;
		}
	}
	if (noted != 0) {
		g_counters.meta_writes++;
	}
	return noted;
}

namespace {
std::array<Fill, 128> g_small_fills;
uint32_t              g_small_fill_next = 0;
} // namespace

void NoteSmallFill(uint64_t address, uint64_t size, uint32_t word) {
	if (address != 0 && size != 0 && size <= (uint64_t {1} << 20u)) {
		g_small_fills[g_small_fill_next++ % g_small_fills.size()] = {address, size, true, word};
	}
}

bool LastMetadataFill(uint64_t address, uint64_t size, uint32_t& word) {
	for (uint32_t i = 1; i <= g_small_fills.size(); i++) { // the newest first
		const auto& fill = g_small_fills[(g_small_fill_next - i) % g_small_fills.size()];
		if (fill.size != 0 && fill.address < address + size && fill.address + fill.size > address) {
			word = fill.word;
			return fill.address <= address && fill.address + fill.size >= address + size;
		}
	}
	return false;
}

// --- HTILE as the depth block leaves it (psm_htile_expand.h) -------------------------------------

bool HtileExpandOn() {
	static const bool on = EnvBool("NPS5_PSM_HTILE_EXPAND", false);
	return on;
}

void NoteHtileDrawn(const SurfaceMeta& meta) {
	if (meta.kind == MetaKind::Htile && HtileExpandOn()) [[unlikely]] {
		HtileTracker().Drawn(meta.address, meta.size, meta.stencil_compressed);
	}
}

uint32_t ExpandHtileBeforeUse(uint64_t address, uint64_t size) {
	auto& tracker = HtileTracker();
	if (!tracker.AnyPending()) [[likely]] {
		return 0;
	}
	return tracker.Take(address, size, [](const HtileExpand::Fill& fill) {
		const bool done = Sync::FillOwn(fill.address, fill.size, fill.word);
		if (g_htile_expands++ < 8) {
			PSM_LOG("htile expand: 0x%llx+0x%llx word %08x before a kernel reads it (drawn since its last clear)%s",
			        static_cast<unsigned long long>(fill.address), static_cast<unsigned long long>(fill.size),
			        fill.word, done ? "" : ": NOT MAPPED");
		}
	});
}

uint64_t HtileExpands() {
	return g_htile_expands;
}

bool IsMetadataRange(uint64_t address, uint64_t size) {
	for (const auto& [base, range]: g_meta) {
		if (base >= address + size) {
			return false;
		}
		if (base + range.size > address) {
			return true;
		}
	}
	return false;
}

// --- surface fills -------------------------------------------------------------------------------

namespace {

struct SurfaceFill {
	uint64_t size  = 0; // bytes from the surface's base on
	uint32_t word  = 0;
	uint64_t frame = 0;
};
std::map<uint64_t, SurfaceFill> g_surface_fills; // by surface base
std::map<uint64_t, uint64_t>    g_target_bytes;  // bases of targets -> the least bytes they use
std::map<uint64_t, uint64_t>    g_target_frame;  // bases of targets -> the last frame a pass bound them (FILL_SIZE_RULE)

uint64_t FrameNumber() {
	return GetCounters().presents.load(std::memory_order_relaxed);
}

struct FillFormat {
	uint32_t               pixel_format;
	Prospero::BufferFormat format;
	bool                   is_float = false;
};
constexpr FillFormat kFillFormats[] = {
    {MTLPixelFormatR8Unorm, Prospero::BufferFormat::k8UNorm},
    {MTLPixelFormatR8Snorm, Prospero::BufferFormat::k8SNorm},
    {MTLPixelFormatR8Uint, Prospero::BufferFormat::k8UInt},
    {MTLPixelFormatR8Sint, Prospero::BufferFormat::k8SInt},
    {MTLPixelFormatR16Unorm, Prospero::BufferFormat::k16UNorm},
    {MTLPixelFormatR16Snorm, Prospero::BufferFormat::k16SNorm},
    {MTLPixelFormatR16Uint, Prospero::BufferFormat::k16UInt},
    {MTLPixelFormatR16Sint, Prospero::BufferFormat::k16SInt},
    {MTLPixelFormatR16Float, Prospero::BufferFormat::k16Float, true},
    {MTLPixelFormatRG8Unorm, Prospero::BufferFormat::k8_8UNorm},
    {MTLPixelFormatRG8Snorm, Prospero::BufferFormat::k8_8SNorm},
    {MTLPixelFormatRG8Uint, Prospero::BufferFormat::k8_8UInt},
    {MTLPixelFormatRG8Sint, Prospero::BufferFormat::k8_8SInt},
    {MTLPixelFormatR32Uint, Prospero::BufferFormat::k32UInt},
    {MTLPixelFormatR32Sint, Prospero::BufferFormat::k32SInt},
    {MTLPixelFormatR32Float, Prospero::BufferFormat::k32Float, true},
    {MTLPixelFormatRG16Unorm, Prospero::BufferFormat::k16_16UNorm},
    {MTLPixelFormatRG16Snorm, Prospero::BufferFormat::k16_16SNorm},
    {MTLPixelFormatRG16Uint, Prospero::BufferFormat::k16_16UInt},
    {MTLPixelFormatRG16Sint, Prospero::BufferFormat::k16_16SInt},
    {MTLPixelFormatRG16Float, Prospero::BufferFormat::k16_16Float, true},
    {MTLPixelFormatRGBA8Unorm, Prospero::BufferFormat::k8_8_8_8UNorm},
    {MTLPixelFormatRGBA8Unorm_sRGB, Prospero::BufferFormat::k8_8_8_8Srgb},
    {MTLPixelFormatRGBA8Snorm, Prospero::BufferFormat::k8_8_8_8SNorm},
    {MTLPixelFormatRGBA8Uint, Prospero::BufferFormat::k8_8_8_8UInt},
    {MTLPixelFormatRGBA8Sint, Prospero::BufferFormat::k8_8_8_8SInt},
    {MTLPixelFormatRGB10A2Unorm, Prospero::BufferFormat::k10_10_10_2UNorm},
    {MTLPixelFormatRG11B10Float, Prospero::BufferFormat::k11_11_10Float, true},
    {MTLPixelFormatRG32Uint, Prospero::BufferFormat::k32_32UInt},
    {MTLPixelFormatRG32Sint, Prospero::BufferFormat::k32_32SInt},
    {MTLPixelFormatRG32Float, Prospero::BufferFormat::k32_32Float, true},
    {MTLPixelFormatRGBA16Unorm, Prospero::BufferFormat::k16_16_16_16UNorm},
    {MTLPixelFormatRGBA16Snorm, Prospero::BufferFormat::k16_16_16_16SNorm},
    {MTLPixelFormatRGBA16Uint, Prospero::BufferFormat::k16_16_16_16UInt},
    {MTLPixelFormatRGBA16Sint, Prospero::BufferFormat::k16_16_16_16SInt},
    {MTLPixelFormatRGBA16Float, Prospero::BufferFormat::k16_16_16_16Float, true},
    {MTLPixelFormatRGBA32Uint, Prospero::BufferFormat::k32_32_32_32UInt},
    {MTLPixelFormatRGBA32Sint, Prospero::BufferFormat::k32_32_32_32SInt},
    {MTLPixelFormatRGBA32Float, Prospero::BufferFormat::k32_32_32_32Float, true},
};

uint32_t FillBytes(uint32_t pixel_format) {
	switch (pixel_format) {
		case PixelDepth32Float: return 4;
		case PixelDepth16Unorm: return 2;
		case PixelStencil8: return 1;
		default: break;
	}
	for (const auto& f: kFillFormats) {
		if (f.pixel_format == pixel_format) {
			return Prospero::NumBytesPerElement(f.format);
		}
	}
	return 0;
}

// NPS5_PSM_FILL_OTHERS=0 (1): a fill arms no clear of the targets that lie inside it further on (only of the one at its start).
// NPS5_PSM_FILL_AGE=<frames> (2): how many frames later an armed surface fill is still taken.
// NPS5_PSM_FILL_SUPERSEDE=1 (0): the GPU writing another image over an armed range ends that arm (the fill is not the last writer).
bool FillOthers() {
	static const bool on = EnvBool("NPS5_PSM_FILL_OTHERS", true);
	return on;
}
uint64_t FillAge() {
	static const uint64_t age = static_cast<uint64_t>(std::clamp<int64_t>(EnvInt("NPS5_PSM_FILL_AGE", 2), 0, 2));
	return age;
}

int64_t FillClearMode() {
	static const int64_t mode = EnvInt("NPS5_PSM_FILL_CLEAR", 1);
	return mode;
}

// [least, most] bytes of a one-level one-slice surface of these elements: untiled rows, and whole
// 64 KiB blocks.
void SurfaceBytes(uint64_t width, uint64_t height, uint64_t depth, uint32_t bytes, uint32_t samples,
                  uint64_t& least, uint64_t& most) {
	const uint32_t element = bytes * samples;
	least                  = width * height * depth * element;
	const uint32_t bits    = 16u - static_cast<uint32_t>(std::bit_width(std::max(element, 1u)) - 1);
	const uint64_t block_w = uint64_t {1} << ((bits + 1u) / 2u);
	const uint64_t block_h = uint64_t {1} << (bits / 2u);
	most = ((width + block_w - 1u) & ~(block_w - 1u)) * ((height + block_h - 1u) & ~(block_h - 1u)) *
	       std::max<uint64_t>(depth, 1u) * element;
}

void ArmSurfaceFill(uint64_t base, uint64_t size, uint32_t word) {
	if (SurfLogHits(base, size)) [[unlikely]] {
		PSM_LOG("surf p%llu surface fill ARMED 0x%llx+0x%llx word %08x", Presents(), (unsigned long long)base,
		        (unsigned long long)size, word);
	}
	g_surface_fills[base] = {size, word, FrameNumber()};
	g_counters.fills_armed++;
}

} // namespace

bool DecodeFillWord(uint32_t pixel_format, uint32_t word, double out[4]) {
	const bool halves = (word & 0xffffu) == (word >> 16u);
	out[0] = out[1] = out[2] = out[3] = 0.0;
	switch (pixel_format) {
		case PixelDepth32Float: {
			const auto depth = std::bit_cast<float>(word);
			out[0]           = static_cast<double>(depth);
			return depth >= 0.0f && depth <= 1.0f;
		}
		case PixelDepth16Unorm: out[0] = Unorm(word, 16); return halves;
		case PixelStencil8: out[0] = word & 0xffu; return UniformBytes(word);
		default: break;
	}
	for (const auto& f: kFillFormats) {
		if (f.pixel_format != pixel_format) {
			continue;
		}
		const auto bytes = Prospero::NumBytesPerElement(f.format);
		if ((bytes == 1 && !UniformBytes(word)) || (bytes == 2 && !halves)) {
			return false;
		}
		if (f.is_float) {
			// An infinity or NaN is not kept by a clear.
			const bool wide = f.format == Prospero::BufferFormat::k32Float ||
			                  f.format == Prospero::BufferFormat::k32_32Float || bytes == 16;
			if (f.format == Prospero::BufferFormat::k11_11_10Float) {
				if ((word & 0x7c0u) == 0x7c0u || (word & 0x3e0000u) == 0x3e0000u ||
				    (word & 0xf8000000u) == 0xf8000000u) {
					return false;
				}
			} else if (wide ? (word & 0x7f800000u) == 0x7f800000u
			                : ((word & 0x7c00u) == 0x7c00u || (word & 0x7c000000u) == 0x7c000000u)) {
				return false;
			}
		}
		if (bytes == 16) {
			const double v = f.is_float ? static_cast<double>(std::bit_cast<float>(word))
			                 : f.format == Prospero::BufferFormat::k32_32_32_32SInt
			                     ? static_cast<double>(static_cast<int32_t>(word))
			                     : static_cast<double>(word);
			out[0] = out[1] = out[2] = out[3] = v;
			return true;
		}
		return DecodeClearWords(f.format, word, word, out);
	}
	return false;
}

void NoteTargetSurface(const SurfaceDesc& surface, uint32_t bytes_per_element) {
	uint64_t least = 0;
	uint64_t most  = 0;
	SurfaceBytes(surface.width, surface.height, surface.depth, bytes_per_element, surface.samples,
	             least, most);
	g_target_bytes[surface.address] = least;
	g_target_frame[surface.address] = FrameNumber();
}

static std::atomic<int> g_meta_kind_keep {-1};
bool MetaKindKeep() {
	int on = g_meta_kind_keep.load(std::memory_order_relaxed);
	if (on < 0) {
		on = EnvBool("NPS5_PSM_META_KIND_KEEP", false) ? 1 : 0;
		g_meta_kind_keep.store(on, std::memory_order_relaxed);
	}
	return on == 1;
}
void SetMetaKindKeepForTest(int on) noexcept {
	g_meta_kind_keep.store(on, std::memory_order_relaxed);
}

static std::atomic<int> g_meta_last_write {-1};
bool MetaLastWrite() {
	int on = g_meta_last_write.load(std::memory_order_relaxed);
	if (on < 0) {
		on = EnvBool("NPS5_PSM_META_LAST_WRITE", false) ? 1 : 0;
		g_meta_last_write.store(on, std::memory_order_relaxed);
	}
	return on == 1;
}
void SetMetaLastWriteForTest(int on) noexcept {
	g_meta_last_write.store(on, std::memory_order_relaxed);
}

static std::atomic<int> g_meta_over_fill {-1};
bool MetaOverFill() {
	int on = g_meta_over_fill.load(std::memory_order_relaxed);
	if (on < 0) {
		on = EnvBool("NPS5_PSM_META_OVER_FILL", false) ? 1 : 0;
		g_meta_over_fill.store(on, std::memory_order_relaxed);
	}
	return on == 1;
}
void SetMetaOverFillForTest(int on) noexcept {
	g_meta_over_fill.store(on, std::memory_order_relaxed);
}

bool DropSurfaceFill(uint64_t address) {
	return !g_surface_fills.empty() && g_surface_fills.erase(address) != 0;
}

bool SurfaceFillPending(uint64_t address) {
	return !g_surface_fills.empty() && g_surface_fills.contains(address);
}

bool TakeSurfaceFill(const SurfaceDesc& surface, uint32_t pixel_format, uint32_t mip,
                     uint32_t base_layer, uint32_t layer_count, double out[4]) {
	if (g_surface_fills.empty()) {
		return false;
	}
	const auto it = g_surface_fills.find(surface.address);
	if (it == g_surface_fills.end()) {
		return false;
	}
	const auto fill = it->second;
	g_surface_fills.erase(it);
	if (SurfLogHits(surface.address, fill.size)) [[unlikely]] {
		PSM_LOG("surf p%llu surface fill TAKEN by a pass 0x%llx %ux%u pf %u word %08x armed at p%llu", Presents(),
		        (unsigned long long)surface.address, surface.width, surface.height, pixel_format, fill.word,
		        (unsigned long long)fill.frame);
	}
	uint64_t least = 0;
	uint64_t most  = 0;
	SurfaceBytes(surface.width, surface.height, surface.depth, FillBytes(pixel_format),
	             surface.samples, least, most);
	if (mip != 0 || base_layer != 0 || layer_count != 1 || surface.levels != 1 || surface.volume ||
	    least == 0 || fill.size < least || FrameNumber() - fill.frame > FillAge() ||
	    !DecodeFillWord(pixel_format, fill.word, out)) {
		return false;
	}
	g_counters.fill_clears++;
	return true;
}

static uint32_t g_fill_rule_logs = 0; // NPS5_PSM_FILL_SIZE_RULE log lines

bool ConsumeSurfaceFill(uint64_t address, uint64_t size, uint32_t word) {
	if (FillClearMode() == 0 || address == 0 || size < 4096) {
		return false;
	}
	const auto frame = FrameNumber();
	std::erase_if(g_surface_fills, [&](const auto& e) { return frame - e.second.frame > FillAge(); });
	const uint64_t end    = address + size;
	// NPS5_PSM_FILL_WRITE_SUPERSEDES (v2ray): the older armed fills under this one hold older bytes; it arms again what it
	// arms itself below.
	if (RuleWords().fill_supersedes && !g_surface_fills.empty()) {
		for (auto it = g_surface_fills.begin(); it != g_surface_fills.end();) {
			const auto own    = g_target_bytes.find(it->first);
			const auto extent = own != g_target_bytes.end() && own->second != 0 ? std::min(own->second, it->second.size)
			                                                                    : it->second.size;
			if (MetaRules::FillEndsOlderFill(it->first, extent, address, size)) {
				it = g_surface_fills.erase(it);
				g_counters.fill_rules++;
			} else {
				++it;
			}
		}
	}
	// NPS5_PSM_FILL_SIZE_RULE (v2ray): larger than the compression data at its base = another image's buffer write.
	const bool size_rule = RuleWords().fill_size;
	if (size_rule) {
		const auto meta = g_meta.find(address);
		if (meta != g_meta.end() && MetaRules::OversizedAtBase(address, size, meta->first, meta->second.size)) {
			g_counters.fill_rules++;
			if (g_fill_rule_logs++ < 16) {
				PSM_LOG("fill size rule p%llu: fill 0x%llx+0x%llx over metadata 0x%llx+0x%llx: a buffer write, nothing armed",
				        (unsigned long long)FrameNumber(), (unsigned long long)address, (unsigned long long)size,
				        (unsigned long long)meta->first, (unsigned long long)meta->second.size);
			}
			return false;
		}
	}
	uint32_t       others = 0;
	for (auto it = FillOthers() ? g_target_bytes.upper_bound(address) : g_target_bytes.end();
	     it != g_target_bytes.end() && it->first < end; ++it) {
		if (size_rule) {
			const auto used = g_target_frame.find(it->first);
			if (used != g_target_frame.end() && MetaRules::OtherTargetLive(used->second, frame)) {
				g_counters.fill_rules++;
				continue;
			}
		}
		if (it->second <= end - it->first) {
			ArmSurfaceFill(it->first, end - it->first, word);
			others++;
		}
	}
	id<MTLTexture> texture = FindSurface(address);
	if (texture == nil) {
		return false;
	}
	const auto format = static_cast<uint32_t>(texture.pixelFormat);
	uint64_t   least  = 0;
	uint64_t   most   = 0;
	SurfaceBytes(texture.width, texture.height, texture.depth, FillBytes(format),
	             static_cast<uint32_t>(texture.sampleCount), least, most);
	double value[4];
	if (least == 0 || size < least || texture.mipmapLevelCount != 1 || texture.arrayLength != 1 ||
	    texture.textureType == MTLTextureType3D || (texture.usage & MTLTextureUsageRenderTarget) == 0 ||
	    !DecodeFillWord(format, word, value)) {
		return false;
	}
	// Compression data is there too (a frame that lays its images out anew has another one where the data of one is):
	// the fill is made, for the image with that data. With the size of neither, it is nothing else.
	const bool metadata = IsMetadataRange(address, size);
	if (metadata && size != least && size != most) {
		return false;
	}
	ArmSurfaceFill(address, size, word);
	if (others != 0 || size > most || FillClearMode() == 2 || metadata) {
		return false;
	}
	g_counters.fills_consumed++;
	return true;
}

void SurfLogMeta(const char* why, uint64_t address, uint64_t size) {
	for (const auto& [base, range]: g_meta) {
		if (base < address + size && address < base + range.size) {
			PSM_LOG("  %s: metadata 0x%llx %s+0x%llx slices %u%s armed %llx word %d %08x", why, (unsigned long long)base,
			        KindName(range.kind), (unsigned long long)range.size, range.slices, range.target ? " target" : "",
			        (unsigned long long)range.armed, range.word_known ? 1 : 0, range.word);
		}
	}
	for (const auto& [base, fill]: g_surface_fills) {
		if (base < address + size && address < base + fill.size) {
			PSM_LOG("  %s: surface fill pending 0x%llx+0x%llx word %08x armed p%llu", why, (unsigned long long)base,
			        (unsigned long long)fill.size, fill.word, (unsigned long long)fill.frame);
		}
	}
}

bool FillSupersede() {
	static const bool on = EnvBool("NPS5_PSM_FILL_SUPERSEDE", false);
	return on;
}

uint32_t NoteImageWritten(uint64_t address, uint64_t size) {
	if (size == 0) {
		return 0;
	}
	if (MetaDropCovered()) {
		for (auto it = g_meta.upper_bound(address); it != g_meta.end() && it->first < address + size;) {
			if (CoveredRangeStale(it->second.kind, address, size, it->first, it->second.use_frame)) {
				DropMeta(it++, "covered by an image", address, size);
			} else {
				++it;
			}
		}
	}
	if (g_surface_fills.empty() || !(FillSupersede() || AliasWriteSupersedes())) {
		return 0;
	}
	uint32_t dropped = 0;
	for (auto it = g_surface_fills.begin(); it != g_surface_fills.end();) {
		// The armed surface's own bytes (a base's arm records the whole fill, which covers the others' memory too).
		const auto own    = g_target_bytes.find(it->first);
		const auto extent = own != g_target_bytes.end() && own->second != 0 ? std::min(own->second, it->second.size)
		                                                                    : it->second.size;
		if (MetaRules::FillSuperseded(it->first, extent, address, size)) {
			if (SurfLogHits(it->first, it->second.size)) [[unlikely]] {
				PSM_LOG("surf p%llu surface fill ENDED 0x%llx: image 0x%llx+0x%llx written over it", Presents(),
				        (unsigned long long)it->first, (unsigned long long)address, (unsigned long long)size);
			}
			it = g_surface_fills.erase(it);
			dropped++;
		} else {
			++it;
		}
	}
	return dropped;
}

bool ClearWithFillWord(id<MTLTexture> texture, uint64_t address, uint32_t word) {
	// A render pass clears one level of one slice: an image with more levels or slices would keep stale ones while the
	// caller takes all of it as current (rev-psm 12-13). Those take the bytes instead (the caller's ordered upload).
	if (texture == nil || (texture.usage & MTLTextureUsageRenderTarget) == 0 || texture.sampleCount != 1 ||
	    texture.textureType != MTLTextureType2D || texture.mipmapLevelCount != 1 || texture.arrayLength != 1) {
		return false;
	}
	double     value[4];
	const auto format = static_cast<uint32_t>(texture.pixelFormat);
	if (format == PixelDepth32Float || format == PixelDepth16Unorm || format == PixelStencil8 ||
	    !DecodeFillWord(format, word, value)) {
		return false;
	}
	EndPass(EndReason::Clear);
	MTLRenderPassDescriptor* rp       = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].clearColor  = MTLClearColorMake(value[0], value[1], value[2], value[3]);
	rp.colorAttachments[0].texture     = texture;
	rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	(void)BeginRenderPass(rp);
	EndRenderPass();
	(void)address;
	g_counters.fill_clears++;
	return true;
}

void MaterializeSurfaceFill(id<MTLTexture> base) {
	if (g_surface_fills.empty() || base == nil) {
		return;
	}
	for (auto it = g_surface_fills.begin(); it != g_surface_fills.end(); ++it) {
		if (FindSurface(it->first) != base) {
			continue;
		}
		const auto address = it->first;
		const auto fill    = it->second;
		g_surface_fills.erase(it);
		if (SurfLogHits(address, fill.size)) [[unlikely]] {
			PSM_LOG("surf p%llu surface fill MADE (sampled) 0x%llx word %08x armed at p%llu", Presents(),
			        (unsigned long long)address, fill.word, (unsigned long long)fill.frame);
		}
		double     value[4];
		const auto format = static_cast<uint32_t>(base.pixelFormat);
		if (FrameNumber() - fill.frame > FillAge() || !DecodeFillWord(format, fill.word, value)) {
			return;
		}
		EndPass(EndReason::Clear);
		MTLRenderPassDescriptor*           rp = [MTLRenderPassDescriptor renderPassDescriptor];
		MTLRenderPassAttachmentDescriptor* a  = nil;
		if (format == PixelDepth32Float || format == PixelDepth16Unorm) {
			rp.depthAttachment.clearDepth = value[0];
			a                             = rp.depthAttachment;
		} else if (format == PixelStencil8) {
			rp.stencilAttachment.clearStencil = static_cast<uint32_t>(value[0]);
			a                                 = rp.stencilAttachment;
		} else {
			rp.colorAttachments[0].clearColor =
			    MTLClearColorMake(value[0], value[1], value[2], value[3]);
			a = rp.colorAttachments[0];
		}
		a.texture     = base;
		a.loadAction  = MTLLoadActionClear;
		a.storeAction = MTLStoreActionStore;
		(void)BeginRenderPass(rp);
		EndRenderPass();
		// The texture that was cleared, not the target acquired last at the address: another format's surface of the same
		// memory would become the newest write without holding it (raylive 12-15: a kernel's RG11B10 storage image got the
		// fill, the RGB10A2 target of that place was marked, and the kernel's output was sampled from it - pink noise).
		MarkImageWritten(address, base);
		g_counters.fill_clears++;
		return;
	}
}

void RegisterMeta(const SurfaceMeta& meta, uint32_t slices, bool past) {
	if (meta.kind == MetaKind::None || meta.address == 0 || meta.size == 0) {
		return;
	}
	const auto [it, inserted] = g_meta.try_emplace(meta.address);
	auto& range               = it->second;
	range.target |= past;
	range.use_frame = FrameNumber();
	if (!inserted && range.kind == meta.kind && range.size >= meta.size) {
		return;
	}
	// NPS5_PSM_META_LAST_WRITE: a write newer than the one that armed the range touched it without covering a slice of the
	// old layout (the new image's own clear of its smaller compression data). The memory holds that write now: the old arm
	// is not kept, and the write arms the new layout when its word clears for the new kind.
	const Fill part = MetaLastWrite() && range.kind != meta.kind ? std::exchange(range.part, {}) : Fill {};
	if (range.armed != 0 && range.kind != meta.kind && part.size != 0) {
		range.armed     = 0;
		range.fill_bits = 0;
		g_armed--;
	}
	if (range.armed != 0 && range.kind != meta.kind) {
		// NPS5_PSM_META_KIND_KEEP: the same memory is another image's compression data now (a transient heap lays
		// its images out anew). What that memory says is what the last write left: a clear for the new kind too when
		// the word clears for it and the write covered its slices. Only while every slice that write armed is still armed: a
		// slice taken since (a pass made the clear and drew) or written over since says the memory no longer holds that clear.
		const uint64_t keep =
		    MetaKindKeep() && WordClears(meta.kind, range.word_known, range.word) && range.fill_bits != 0 &&
		            (range.armed & range.fill_bits) == range.fill_bits
		        ? MetaRules::CoveredSlices(meta.address, meta.size, std::max(slices, 1u), range.fill_address, range.fill_size)
		        : 0;
		if (keep != 0) [[unlikely]] {
			NoteMetaKindKept(meta.address, range.kind, meta.kind, keep);
		}
		range.armed     = keep;
		range.fill_bits = keep; // (in the new layout)
		if (keep == 0) {
			g_armed--;
		}
	}
	const MetaKind kind_before = range.kind;
	range.kind   = meta.kind;
	range.size   = meta.size;
	range.slices = std::max(slices, 1u);
	if (part.size != 0 && WordClears(meta.kind, part.word_known, part.word)) {
		const uint64_t bits = MetaRules::CoveredSlices(meta.address, meta.size, range.slices, part.address, part.size);
		if (bits != 0) {
			g_armed += range.armed == 0 ? 1u : 0u;
			range.armed |= bits;
			range.word_known   = part.word_known;
			range.word         = part.word;
			range.fill_address = part.address;
			range.fill_size    = part.size;
			range.fill_bits    = bits;
			const auto n       = ++g_counters.meta_last_write;
			if (n <= 16 || SurfLogHits(meta.address, 1)) [[unlikely]] {
				PSM_LOG("meta last write #%llu p%llu: 0x%llx %s -> %s takes the write 0x%llx+0x%llx word %08x (slices %llx)",
				        static_cast<unsigned long long>(n), Presents(), static_cast<unsigned long long>(meta.address),
				        KindName(kind_before), KindName(meta.kind), static_cast<unsigned long long>(part.address),
				        static_cast<unsigned long long>(part.size), part.word, static_cast<unsigned long long>(bits));
			}
		}
	}
	// The oldest fill first.
	for (uint32_t i = 0; past && i < g_fills.size(); i++) {
		auto& fill = g_fills[(g_fill_next + i) % g_fills.size()];
		if (fill.size != 0 && fill.address < meta.address + meta.size &&
		    fill.address + fill.size > meta.address) {
			ApplyFill(meta.address, range, fill);
		}
	}
}

bool MetaClearPending(const SurfaceMeta& meta, uint32_t base_layer, uint32_t layer_count) {
	if (g_armed == 0 || meta.kind == MetaKind::None) {
		return false;
	}
	const auto it = g_meta.find(meta.address);
	if (it == g_meta.end() || it->second.kind != meta.kind || base_layer >= 64) {
		return false;
	}
	return (it->second.armed & (SliceBits(layer_count) << base_layer)) != 0;
}

bool TakeMetaClear(const SurfaceMeta& meta, uint32_t base_layer, uint32_t layer_count,
                   bool& word_known, uint32_t& word) {
	if (!MetaClearPending(meta, base_layer, layer_count)) {
		return false;
	}
	auto& range = g_meta.find(meta.address)->second;
	word_known  = range.word_known;
	word        = range.word;
	if (SurfLogHits(meta.address, range.size)) [[unlikely]] {
		PSM_LOG("surf p%llu meta clear TAKEN 0x%llx %s layers %u+%u word %d %08x", Presents(), (unsigned long long)meta.address,
		        KindName(range.kind), base_layer, layer_count, word_known ? 1 : 0, word);
	}
	range.armed &= ~(SliceBits(layer_count) << base_layer);
	if (range.armed == 0) {
		g_armed--;
	}
	g_counters.meta_clears++;
	range.taken++;
	if (DumpBusy()) [[unlikely]] {
		PSM_LOG("cslog metadata clear taken 0x%llx kind %u word %08x", static_cast<unsigned long long>(meta.address),
		        static_cast<unsigned>(meta.kind), word);
	}
	return true;
}

bool MetaClearNamesColour(const SurfaceMeta& meta) {
	const auto it = g_meta.find(meta.address);
	return it != g_meta.end() && it->second.word_known && (it->second.word & 0x3fu) == 0;
}

bool TakeColorClear(const ColorAttachment& color, double out[4]) {
	bool     known = false;
	uint32_t word  = 0;
	if (!TakeMetaClear(color.meta, color.base_layer, color.layer_count, known, word)) {
		return false;
	}
	const bool decoded =
	    color.meta.kind == MetaKind::Dcc
	        ? DecodeDccCode(color.meta, color.surface.format, static_cast<uint8_t>(word), out)
	        : DecodeClearWords(color.surface.format, color.meta.clear_word0, color.meta.clear_word1,
	                           out);
	if (!decoded) {
		Unsupported("target: fast clear colour of this format");
	}
	return decoded;
}

bool AnyMetaClearPending() {
	return g_armed != 0;
}

void ClearLogFrame() {
	if (ClearLog() == 0) {
		return;
	}
	static uint64_t frames = 0;
	if (++frames % 300 != 0) {
		return;
	}
	for (auto& [base, range]: g_meta) {
		if (range.fills > 20 && range.kind == MetaKind::Dcc) {
			PSM_LOG("clears f%llu: 0x%llx fills %u taken %u missed %u word %08x%s",
			        static_cast<unsigned long long>(GetCounters().presents.load(std::memory_order_relaxed)),
			        static_cast<unsigned long long>(base), range.fills, range.taken, range.missed, range.word,
			        range.missed != 0 ? ClearLogImages(base).c_str() : "");
		}
		range.fills = range.taken = range.missed = 0;
	}
}

void ClearTarget(const ColorAttachment& color) {
	PassInfo pass;
	pass.color[0]         = color;
	pass.color_mask       = 1u;
	pass.width            = std::max(color.surface.width >> color.mip, 1u);
	pass.height           = std::max(color.surface.height >> color.mip, 1u);
	pass.layers           = color.layer_count;
	pass.formats.color[0] = color.pixel_format;
	pass.formats.samples  = static_cast<uint8_t>(color.surface.samples);
	pass.formats.layered  = pass.layers > 1 ? 1 : 0;
	(void)BeginOrContinue(pass);
	EndPass(EndReason::Clear);
}

// --- colour/depth block operations ---------------------------------------------------------------

namespace {

void Eliminate(const HW::Context& hw) {
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		if (slot != 0 && ((hw.GetRenderTargetMask() >> (slot * 4u)) & 0xfu) == 0) {
			continue;
		}
		ColorAttachment color;
		const char*     why = nullptr;
		if (!BuildColor(hw.GetRenderTarget(slot), 0xf, color, why) ||
		    color.meta.kind == MetaKind::None) {
			continue;
		}
		RegisterMeta(color.meta, color.surface.layers);
		if (!MetaClearPending(color.meta, color.base_layer, color.layer_count)) {
			continue;
		}
		// The target's next pass would take the clear; this makes it visible to anything that
		// samples the target before that.
		ClearTarget(color);
		g_counters.eliminates++;
	}
}

void CopyLayers(id<MTLTexture> src, uint32_t src_slice, uint32_t src_level, id<MTLTexture> dst,
                uint32_t dst_slice, uint32_t dst_level, uint32_t layers) {
	id<MTLBlitCommandEncoder> blit = BlitEncoder();
	const NSUInteger          w    = std::min(std::max<NSUInteger>(src.width >> src_level, 1),
	                                          std::max<NSUInteger>(dst.width >> dst_level, 1));
	const NSUInteger          h    = std::min(std::max<NSUInteger>(src.height >> src_level, 1),
	                                          std::max<NSUInteger>(dst.height >> dst_level, 1));
	for (uint32_t i = 0; i < layers; i++) {
		[blit copyFromTexture:src
		          sourceSlice:src_slice + i
		          sourceLevel:src_level
		         sourceOrigin:MTLOriginMake(0, 0, 0)
		           sourceSize:MTLSizeMake(w, h, 1)
		            toTexture:dst
		     destinationSlice:dst_slice + i
		     destinationLevel:dst_level
		    destinationOrigin:MTLOriginMake(0, 0, 0)];
	}
}

void Resolve(const HW::Context& hw) {
	ColorAttachment src;
	ColorAttachment dst;
	const char*     why = nullptr;
	if (!BuildColor(hw.GetRenderTarget(0), 0xf, src, why) ||
	    !BuildColor(hw.GetRenderTarget(1), 0xf, dst, why)) {
		Unsupported("target: resolve");
		return;
	}
	if (src.surface.address == dst.surface.address && src.mip == dst.mip &&
	    src.base_layer == dst.base_layer) {
		return;
	}
	EndPass(EndReason::Resolve);
	id<MTLTexture> source      = AcquireTarget(src.surface);
	id<MTLTexture> destination = AcquireTarget(dst.surface);
	if (source == nil || destination == nil) {
		return;
	}
	MaterializeSurfaceFill(source);
	MaterializeSurfaceFill(destination);
	g_counters.resolves++;
	if (source.sampleCount <= 1) {
		if (source.pixelFormat != destination.pixelFormat &&
		    !ViewCompatible(static_cast<uint32_t>(source.pixelFormat),
		                    static_cast<uint32_t>(destination.pixelFormat))) {
			Unsupported("target: copy between formats");
			return;
		}
		CopyLayers(source, src.base_layer, src.mip, destination, dst.base_layer, dst.mip, 1);
	} else {
		if (source.pixelFormat != destination.pixelFormat) {
			Unsupported("target: resolve between formats");
			return;
		}
		MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
		auto*                    c  = rp.colorAttachments[0];
		c.texture                   = source;
		c.slice                     = src.base_layer;
		c.resolveTexture            = destination;
		c.resolveSlice              = dst.base_layer;
		c.resolveLevel              = dst.mip;
		c.loadAction                = MTLLoadActionLoad;
		c.storeAction               = MTLStoreActionStoreAndMultisampleResolve;
		(void)BeginRenderPass(rp);
		EndRenderPass();
	}
	MarkTargetWritten(dst.surface.address);
}

bool DepthCopy(const HW::Context& hw) {
	const auto& z        = hw.GetDepthRenderTarget();
	const auto& override = hw.GetDepthRenderOverride();
	if (hw.GetColorControl().mode != 0) {
		return false;
	}
	const bool depth = override.force_z_dirty && override.force_z_valid &&
	                   z.z_info.format != Prospero::DepthFormat::kInvalid &&
	                   z.z_read_base_addr != 0 && z.z_write_base_addr != 0 &&
	                   z.z_read_base_addr != z.z_write_base_addr;
	const bool stencil = override.force_stencil_dirty && override.force_stencil_valid &&
	                     z.stencil_info.format != Prospero::StencilFormat::kInvalid &&
	                     z.stencil_read_base_addr != 0 && z.stencil_write_base_addr != 0 &&
	                     z.stencil_read_base_addr != z.stencil_write_base_addr;
	if (!depth && !stencil) {
		return false;
	}
	DepthAttachment src;
	DepthAttachment dst;
	const char*     why = nullptr;
	if (!BuildDepth(hw, false, src, why) || !BuildDepth(hw, true, dst, why)) {
		Unsupported("target: depth copy");
		return true;
	}
	EndPass(EndReason::Blit);
	g_counters.depth_copies++;
	const auto copy = [&](const SurfaceDesc& from, const SurfaceDesc& to) {
		id<MTLTexture> a = AcquireTarget(from);
		id<MTLTexture> b = AcquireTarget(to);
		if (a != nil && b != nil && a != b && a.pixelFormat == b.pixelFormat) {
			MaterializeSurfaceFill(a);
			MaterializeSurfaceFill(b);
			CopyLayers(a, src.base_layer, 0, b, dst.base_layer, 0, src.layer_count);
			MarkTargetWritten(to.address);
		}
	};
	if (depth) {
		copy(src.surface, dst.surface);
	}
	if (stencil && src.has_stencil && dst.has_stencil) {
		copy(src.stencil, dst.stencil);
	}
	return true;
}

} // namespace

bool ConsumeTargetOp(const HW::Context& hw) {
	// CB_COLOR_CONTROL.MODE
	switch (hw.GetColorControl().mode) {
		case 0: return DepthCopy(hw);
		case 2: // eliminate fast clear
		case 5: // FMASK decompress
		case 6: // DCC decompress
			Eliminate(hw);
			return true;
		case 3:
			if (hw.GetRenderTarget(0).base.addr == 0 || hw.GetRenderTarget(1).base.addr == 0) {
				return false;
			}
			Resolve(hw);
			return true;
		default: return false;
	}
}

id<MTLTexture> FindFlipSource(uint64_t address, uint32_t width, uint32_t height) {
	id<MTLTexture> texture = FindSurface(address);
	if (texture == nil || texture.width < width || texture.height < height) {
		g_counters.flip_misses++;
		// A smaller texture still shows something (dynamic resolution).
	}
	MaterializeSurfaceFill(texture);
	return texture;
}

TargetCounters& MutableTargetCounters() {
	return g_counters;
}

TargetCounters GetTargetCounters() {
	return g_counters;
}

void ResetTargetStateForTests() {
	g_meta.clear();
	g_fills     = {};
	g_fill_next = 0;
	g_small_fills.fill({});
	g_armed     = 0;
	g_counters  = {};
	g_surface_fills.clear();
	g_target_bytes.clear();
	g_target_frame.clear();
	g_fill_rule_logs = 0;
}

void MetaRulesReload() {
	RuleWords().Reload();
}

} // namespace Libs::Graphics::Psm
