// SPDX-License-Identifier: GPL-2.0-only
// Owner: part shadow. The ONLY file (with ports_kyty.cpp) that includes Kyty CP headers: Kyty op -> canonical tuple, the register
// hash (HW:: objects walked field by field, never raw bytes), and the live tap of KEEL_CP=2 (shadow_tap.h).
// Built into keel_gpu only (not in the keel_cp static library).
#include "keel/cp/shadow.h"
#include "keel/cp/shadow_tap.h"
#include "keel/cp/shadow_watch.h"

#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/command_processor/cpOps.h"
#include "graphics/guest_gpu/hardwareContext.h"

#if defined(KEEL_GPU)
#include "keel/diag.h"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <chrono>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace K = Libs::Graphics::CpSeq;
namespace HW = Libs::Graphics::HW;

// ============================================================================================================================
// Register hash: every field of the three register files, in a fixed order, through the same Mix a Keel-side walker uses.
// ============================================================================================================================
namespace Keel::Cp::shadow {
namespace {

struct Hasher {
	uint64_t h = 0;
	uint32_t n = 0;
	void U(uint64_t v) { h = Mix(h, v); ++n; }
	void B(bool v) { U(v ? 1u : 0u); }
	void F(float f) { uint32_t b; std::memcpy(&b, &f, sizeof b); U(b); }
	template <typename E> void En(E e) { U(static_cast<uint64_t>(e)); }
};

void Walk(Hasher& x, const HW::ColorBase& v) { x.U(v.addr); }
void Walk(Hasher& x, const HW::ColorView& v) { x.U(v.base_array_slice_index); x.U(v.last_array_slice_index); x.U(v.current_mip_level); }
void Walk(Hasher& x, const HW::ColorInfo& v) {
	x.B(v.fmask_compression_enable); x.B(v.fmask_data_compression_disable); x.B(v.fmask_one_frag_mode); x.B(v.cmask_fast_clear_enable);
	x.B(v.dcc_compression_enable); x.B(v.blend_clamp); x.B(v.blend_bypass); x.B(v.round_mode); x.En(v.format); x.En(v.channel_type); x.En(v.channel_order);
}
void Walk(Hasher& x, const HW::ColorAttrib& v) { x.B(v.force_dest_alpha_to_one); x.U(v.num_samples); x.U(v.num_fragments); }
void Walk(Hasher& x, const HW::ColorAttrib2& v) { x.U(v.height); x.U(v.width); x.U(v.num_mip_levels); }
void Walk(Hasher& x, const HW::ColorAttrib3& v) { x.U(v.depth); x.En(v.tile_mode); x.U(v.dimension); x.B(v.metadata_pipe_aligned); x.B(v.write_vrs_rate_hint_to_cmask); }
void Walk(Hasher& x, const HW::ColorDccControl& v) {
	x.U(v.max_uncompressed_block_size); x.U(v.max_compressed_block_size); x.U(v.color_transform); x.B(v.dcc_clear_key_enable); x.B(v.overwrite_combiner_disable);
	x.En(v.independent_block_size); x.B(v.data_write_on_dcc_clear_to_reg);
}
void Walk(Hasher& x, const HW::RenderTarget& v) {
	Walk(x, v.base); Walk(x, v.view); Walk(x, v.info); Walk(x, v.attrib); Walk(x, v.attrib2); Walk(x, v.attrib3); Walk(x, v.dcc);
	x.U(v.cmask.addr); x.U(v.fmask.addr); x.U(v.clear_word0.word0); x.U(v.clear_word1.word1); x.U(v.dcc_addr.addr);
}
void Walk(Hasher& x, const HW::DepthRenderTarget& v) {
	x.En(v.z_info.format); x.U(v.z_info.num_samples); x.En(v.z_info.texture_compatibility); x.En(v.z_info.z_compare_base); x.B(v.z_info.htile_acceleration);
	x.B(v.z_info.expclear_enabled); x.B(v.z_info.partially_resident); x.U(v.z_info.max_mip_level);
	x.En(v.stencil_info.format); x.En(v.stencil_info.texture_compatibility); x.B(v.stencil_info.expclear_enabled); x.B(v.stencil_info.htile_stencil_disabled); x.B(v.stencil_info.partially_resident);
	x.U(v.depth_view.slice_start); x.U(v.depth_view.slice_max); x.U(v.depth_view.current_mip_level); x.B(v.depth_view.depth_write_disable); x.B(v.depth_view.stencil_write_disable);
	x.U(v.size.x_max); x.U(v.size.y_max); x.B(v.size.valid);
	x.U(v.z_read_base_addr); x.U(v.stencil_read_base_addr); x.U(v.z_write_base_addr); x.U(v.stencil_write_base_addr); x.U(v.htile_data_base_addr); x.U(v.shading_rate_encoding);
}
void Walk(Hasher& x, const HW::RenderControl& v) {
	x.B(v.depth_clear_enable); x.B(v.stencil_clear_enable); x.B(v.resummarize_enable); x.B(v.stencil_compress_disable); x.B(v.depth_compress_disable);
	x.B(v.copy_depth_to_color); x.B(v.copy_stencil_to_color); x.B(v.copy_centroid); x.U(v.copy_sample);
}
void Walk(Hasher& x, const HW::DepthRenderOverride& v) { x.B(v.force_z_valid); x.B(v.force_z_dirty); x.B(v.force_stencil_valid); x.B(v.force_stencil_dirty); }
void Walk(Hasher& x, const HW::ClipControl& v) {
	x.U(v.user_clip_planes); x.U(v.user_clip_plane_mode); x.B(v.dx_clip_space); x.B(v.vertex_kill_any); x.B(v.min_z_clip_disable); x.B(v.max_z_clip_disable);
	x.B(v.user_clip_plane_negate_y); x.B(v.clip_disable); x.B(v.user_clip_plane_cull_only); x.B(v.cull_on_clipping_error_disable); x.B(v.linear_attribute_clip_enable);
	x.B(v.force_viewport_index_from_vs_enable);
}
void Walk(Hasher& x, const HW::DepthControl& v) {
	x.B(v.stencil_enable); x.B(v.z_enable); x.B(v.z_write_enable); x.B(v.depth_bounds_enable); x.U(v.zfunc); x.B(v.backface_enable); x.U(v.stencilfunc); x.U(v.stencilfunc_bf);
}
void Walk(Hasher& x, const HW::StencilControl& v) { x.U(v.stencil_fail); x.U(v.stencil_zpass); x.U(v.stencil_zfail); x.U(v.stencil_fail_bf); x.U(v.stencil_zpass_bf); x.U(v.stencil_zfail_bf); }
void Walk(Hasher& x, const HW::StencilMask& v) {
	x.U(v.stencil_testval); x.U(v.stencil_mask); x.U(v.stencil_writemask); x.U(v.stencil_opval);
	x.U(v.stencil_testval_bf); x.U(v.stencil_mask_bf); x.U(v.stencil_writemask_bf); x.U(v.stencil_opval_bf);
}
void Walk(Hasher& x, const HW::ModeControl& v) {
	x.B(v.cull_front); x.B(v.cull_back); x.B(v.face); x.U(v.poly_mode); x.U(v.polymode_front_ptype); x.U(v.polymode_back_ptype);
	x.B(v.poly_offset_front_enable); x.B(v.poly_offset_back_enable); x.B(v.vtx_window_offset_enable); x.B(v.provoking_vtx_last); x.B(v.persp_corr_dis);
}
void Walk(Hasher& x, const HW::PolyOffset& v) {
	x.U(static_cast<uint8_t>(v.neg_num_db_bits)); x.B(v.db_is_float_fmt); x.F(v.clamp); x.F(v.front_scale); x.F(v.front_offset); x.F(v.back_scale); x.F(v.back_offset);
}
void Walk(Hasher& x, const HW::BlendControl& v) {
	x.U(v.color_srcblend); x.U(v.color_comb_fcn); x.U(v.color_destblend); x.U(v.alpha_srcblend); x.U(v.alpha_comb_fcn); x.U(v.alpha_destblend); x.B(v.separate_alpha_blend); x.B(v.enable);
}
void Walk(Hasher& x, const HW::BlendColor& v) { x.F(v.red); x.F(v.green); x.F(v.blue); x.F(v.alpha); }
void Walk(Hasher& x, const HW::EqaaControl& v) {
	x.U(v.max_anchor_samples); x.U(v.ps_iter_samples); x.U(v.mask_export_num_samples); x.U(v.alpha_to_mask_num_samples);
	x.B(v.high_quality_intersections); x.B(v.incoherent_eqaa_reads); x.B(v.interpolate_comp_z); x.B(v.static_anchor_associations);
}
void Walk(Hasher& x, const HW::ColorControl& v) { x.U(v.mode); x.U(v.op); }
void Walk(Hasher& x, const HW::ScanModeControl& v) { x.B(v.msaa_enable); x.B(v.vport_scissor_enable); x.B(v.line_stipple_enable); }
void Walk(Hasher& x, const HW::AaSampleControl& v) { x.U(v.centroid_priority); for (uint32_t l: v.locations) x.U(l); }
void Walk(Hasher& x, const HW::AaConfig& v) { x.U(v.msaa_num_samples); x.B(v.aa_mask_centroid_dtmn); x.U(v.max_sample_dist); x.U(v.msaa_exposed_samples); }
void Walk(Hasher& x, const HW::Viewport& v) {
	x.F(v.zmin); x.F(v.zmax); x.F(v.xscale); x.F(v.xoffset); x.F(v.yscale); x.F(v.yoffset); x.F(v.zscale); x.F(v.zoffset);
	x.U(static_cast<uint32_t>(v.viewport_scissor_left)); x.U(static_cast<uint32_t>(v.viewport_scissor_top)); x.U(static_cast<uint32_t>(v.viewport_scissor_right));
	x.U(static_cast<uint32_t>(v.viewport_scissor_bottom)); x.B(v.viewport_scissor_window_offset_enable);
}
void WalkI(Hasher& x, int v) { x.U(static_cast<uint32_t>(v)); }
void Walk(Hasher& x, const HW::ScreenViewport& v) {
	for (const auto& vp: v.viewports) Walk(x, vp);
	x.U(v.transform_control);
	WalkI(x, v.screen_scissor_left); WalkI(x, v.screen_scissor_top); WalkI(x, v.screen_scissor_right); WalkI(x, v.screen_scissor_bottom);
	WalkI(x, v.window_scissor_left); WalkI(x, v.window_scissor_top); WalkI(x, v.window_scissor_right); WalkI(x, v.window_scissor_bottom); x.B(v.window_scissor_window_offset_enable);
	WalkI(x, v.generic_scissor_left); WalkI(x, v.generic_scissor_top); WalkI(x, v.generic_scissor_right); WalkI(x, v.generic_scissor_bottom); x.B(v.generic_scissor_window_offset_enable);
	WalkI(x, v.window_offset_x); WalkI(x, v.window_offset_y); x.U(v.hw_offset_x); x.U(v.hw_offset_y);
	x.F(v.guard_band_horz_clip); x.F(v.guard_band_vert_clip); x.F(v.guard_band_horz_discard); x.F(v.guard_band_vert_discard); x.U(v.clip_rect_rule);
	for (int i = 0; i < 4; i++) { WalkI(x, v.clip_rect_left[i]); WalkI(x, v.clip_rect_top[i]); WalkI(x, v.clip_rect_right[i]); WalkI(x, v.clip_rect_bottom[i]); x.B(v.clip_rect_window_offset_enable[i]); }
}
void Walk(Hasher& x, const HW::DepthShaderControl& v) {
	x.U(v.other_bits); x.U(v.conservative_z_export_value); x.U(v.shader_z_behavior); x.B(v.shader_kill_enable); x.B(v.shader_z_export_enable);
	x.B(v.shader_mask_export_enable); x.B(v.shader_dual_export_enable); x.B(v.shader_execute_on_noop); x.B(v.alpha_to_mask_disable);
}
void Walk(Hasher& x, const HW::ShaderRegisters& v) {
	x.U(v.m_spiVsOutConfig); x.U(v.m_spiShaderPosFormat); x.U(v.m_paClVsOutCntl);
	for (uint32_t p: v.ps_interpolator_settings) x.U(p);
	x.U(v.m_spiShaderIdxFormat); x.U(v.m_geNggSubgrpCntl); x.U(v.m_vgtGsInstanceCnt); x.U(v.m_vgtGsOnchipCntl); x.U(v.m_vgtHosMaxTessLevel); x.U(v.m_vgtHosMinTessLevel);
	x.U(v.m_geMaxOutputPerSubgroup); x.U(v.m_vgtEsgsRingItemsize); x.U(v.m_vgtGsMaxVertOut); x.U(v.m_vgtGsOutPrimType); x.U(v.m_vgtPrimitiveIdEn); x.U(v.m_vgtReuseOff);
	x.U(v.m_vgtTessDistribution); x.U(v.m_vgtLsHsConfig); x.U(v.m_vgtTfParam);
	x.U(v.shader_z_format); for (uint8_t t: v.target_output_mode) x.U(t);
	x.U(v.ps_input_ena); x.U(v.ps_input_addr); x.U(v.ps_in_control); x.U(v.baryc_cntl); x.U(v.m_cbShaderMask); x.U(v.m_paScShaderControl);
	Walk(x, v.db_shader_control); x.B(v.alpha_to_mask_enable);
}
void Walk(Hasher& x, const HW::HsShaderResource1& v) {
	x.U(v.vgprs); x.U(v.priority); x.U(v.float_mode); x.B(v.dx10_clamp); x.B(v.debug_mode); x.B(v.ieee_mode); x.B(v.require_forward_progress);
	x.B(v.threadgroup_configuration); x.U(v.ls_vgpr_component_count); x.B(v.fp16_overflow);
}
void Walk(Hasher& x, const HW::HsShaderResource2& v) { x.B(v.scratch_en); x.U(v.user_sgpr); x.U(v.lds_size); x.U(v.shared_vgprs); }
void Walk(Hasher& x, const HW::GsShaderResource1& v) {
	x.U(v.vgprs); x.U(v.priority); x.U(v.float_mode); x.B(v.dx10_clamp); x.B(v.debug_mode); x.B(v.ieee_mode); x.B(v.cu_group_enable); x.B(v.require_forward_progress);
	x.B(v.threadgroup_configuration); x.U(v.gs_vgpr_component_count); x.B(v.fp16_overflow);
}
void Walk(Hasher& x, const HW::GsShaderResource2& v) { x.B(v.scratch_en); x.U(v.user_sgpr); x.U(v.es_vgpr_component_count); x.B(v.offchip_lds); x.U(v.lds_size); x.U(v.shared_vgprs); }
void Walk(Hasher& x, const HW::PsShaderResource1& v) {
	x.U(v.vgprs); x.U(v.priority); x.U(v.float_mode); x.B(v.dx10_clamp); x.B(v.debug_mode); x.B(v.ieee_mode); x.B(v.cu_group_disable); x.B(v.require_forward_progress); x.B(v.fp16_overflow);
}
void Walk(Hasher& x, const HW::PsShaderResource2& v) { x.B(v.scratch_en); x.U(v.user_sgpr); x.B(v.wave_cnt_en); x.U(v.extra_lds_size); x.U(v.raster_ordered_shading); x.U(v.shared_vgprs); }
void Walk(Hasher& x, const HW::CsStageRegisters& v) {
	x.U(v.data_addr); x.U(v.num_thread_x); x.U(v.num_thread_y); x.U(v.num_thread_z); x.U(v.vgprs); x.U(v.priority); x.U(v.float_mode); x.B(v.dx10_clamp); x.B(v.debug_mode);
	x.B(v.ieee_mode); x.B(v.require_forward_progress); x.B(v.fp16_overflow); x.B(v.threadgroup_configuration); x.U(v.wave_size); x.B(v.scratch_en); x.U(v.user_sgpr);
	x.B(v.tgid_x_en); x.B(v.tgid_y_en); x.B(v.tgid_z_en); x.B(v.tg_size_en); x.U(v.tidig_comp_cnt); x.U(v.lds_size); x.U(v.shared_vgprs);
}
void Walk(Hasher& x, const HW::UserSgprInfo& v) {
	for (int i = 0; i < HW::UserSgprInfo::SGPRS_MAX; i++) { x.U(v.value[i]); x.En(v.type[i]); }
	x.U(v.count);
}

void WalkContext(Hasher& x, const HW::Context& c) {
	for (uint32_t s = 0; s < 8; s++) Walk(x, c.GetRenderTarget(s));
	x.U(c.GetRenderTargetMask());
	Walk(x, c.GetDepthRenderTarget());
	for (uint32_t s = 0; s < 8; s++) Walk(x, c.GetBlendControl(s));
	Walk(x, c.GetColorControl()); Walk(x, c.GetBlendColor());
	Walk(x, c.GetDepthControl()); Walk(x, c.GetRenderControl()); Walk(x, c.GetDepthRenderOverride());
	x.U(c.GetDepthCountControl()); x.F(c.GetDepthBoundsMin()); x.F(c.GetDepthBoundsMax());
	Walk(x, c.GetStencilControl()); Walk(x, c.GetStencilMask());
	x.F(c.GetDepthClearValue()); x.U(c.GetStencilClearValue());
	Walk(x, c.GetScreenViewport()); Walk(x, c.GetClipControl());
	for (uint32_t p: c.GetUserClipPlanes()) x.U(p);
	x.F(c.GetLineWidth()); x.U(c.GetPrimitiveResetIndex()); x.U(c.GetDrawPayloadControl()); x.U(c.GetObjprimIdControl());
	Walk(x, c.GetScanModeControl()); Walk(x, c.GetAaSampleControl()); Walk(x, c.GetAaConfig()); x.U(c.GetAaMask(0)); x.U(c.GetAaMask(1));
	Walk(x, c.GetModeControl()); Walk(x, c.GetPolyOffset()); Walk(x, c.GetEqaaControl());
	x.U(c.GetShaderStages()); Walk(x, c.GetShaderRegisters());
}
void WalkUserConfig(Hasher& x, const HW::UserConfig& u) {
	x.En(u.GetPrimType()); x.U(u.GetIndexOffset()); x.U(u.GetObjectId()); x.U(u.GetPrimitiveResetControl());
	x.U(u.GetGeControl().primitive_group_size); x.U(u.GetGeControl().vertex_group_size);
	x.B(u.GetGeUserVgprEn().vgpr1); x.B(u.GetGeUserVgprEn().vgpr2); x.B(u.GetGeUserVgprEn().vgpr3);
	const auto& oa = u.GetGdsOaState(); x.U(oa.cntl); for (const auto& c: oa.counters) { x.U(c.counter); x.U(c.address); }
	const auto& f = u.GetFsrView();
	for (int a = 0; a < 2; a++) for (int i = 0; i < 4; i++) x.U(f.control_points[a][i]);
	for (int a = 0; a < 2; a++) for (int i = 0; i < 2; i++) x.U(f.alphas[a][i]);
	x.U(f.window[0]); x.U(f.window[1]);
}
void WalkShader(Hasher& x, const HW::Shader& s) {
	const auto& vs = s.GetVs();
	x.U(vs.es_regs.data_addr); x.U(vs.ls_regs.data_addr);
	x.U(vs.hs_regs.data_addr); x.U(vs.hs_regs.user_data_addr); Walk(x, vs.hs_regs.rsrc1); Walk(x, vs.hs_regs.rsrc2);
	x.U(vs.gs_regs.data_addr); x.U(vs.gs_regs.user_data_addr); Walk(x, vs.gs_regs.rsrc1); Walk(x, vs.gs_regs.rsrc2);
	Walk(x, vs.hs_user_sgpr); Walk(x, vs.gs_user_sgpr);
	x.U(static_cast<uint32_t>(vs.start_instance_user_sgpr)); x.B(vs.indirect_vertex_base); x.U(static_cast<uint32_t>(vs.base_vertex_user_sgpr));
	const auto& ps = s.GetPs();
	x.U(ps.ps_regs.data_addr); x.U(ps.ps_regs.user_data_addr); x.U(ps.ps_regs.auxiliary_table_addr); Walk(x, ps.ps_regs.rsrc1); Walk(x, ps.ps_regs.rsrc2); Walk(x, ps.ps_user_sgpr);
	const auto& cs = s.GetCs();
	Walk(x, cs.cs_regs); Walk(x, cs.cs_user_sgpr);
}
} // namespace

RegsDigest HashRegs(const HW::Context& c, const HW::UserConfig& u, const HW::Shader& s) {
	Hasher x;
	WalkContext(x, c); WalkUserConfig(x, u); WalkShader(x, s);
	return {x.h, x.n};
}

} // namespace Keel::Cp::shadow

// keel/trace TraceOptions::regs_hash (render.h: Keel::PsmRegsHash's shape): the step-1 Regs are the HW:: objects.
namespace Keel {
void CpRegsHash(const Regs& r, uint64_t* out_hash, uint64_t* out_n) {
	if (!r.Valid()) { *out_hash = 0; *out_n = 0; return; }
	const auto d = Cp::shadow::HashRegs(*r.ctx, *r.uc, *r.sh);
	*out_hash = d.hash; *out_n = static_cast<uint64_t>(d.fields) * 8u;
}
} // namespace Keel

// ============================================================================================================================
// Kyty op -> canonical tuple
// ============================================================================================================================
namespace Keel::Cp::shadow {

bool MapKytyKind(uint32_t kyty_kind, OpKind* out) {
	const auto k = static_cast<K::OpKind>(kyty_kind);
	switch (k) {
#define M(a) case K::OpKind::a: *out = OpKind::a; return true;
		M(DrawIndex) M(DrawAuto) M(DrawIndirect) M(DrawIndirectMulti) M(DispatchDirect) M(DispatchIndirect) M(EndOfPipe) M(ReleaseMem) M(EventWrite)
		M(WriteData) M(ReferenceClock) M(DmaData) M(LodStats) M(Flip) M(WaitRegMem) M(WaitFlipDone) M(DumpConstRam) M(Predication) M(CondExec) M(Branch)
		M(ReadCheck) M(BundleCompact)
#undef M
		default: return false; // Pssr (Pro mode, no Keel counterpart), transport kinds: not compared
	}
}

bool KytyToTuple(uint32_t kyty_kind, uint64_t packet, uint16_t kyty_flags, const void* payload, const void* data, uint32_t data_size, Tuple* out) {
	const auto kk = static_cast<K::OpKind>(kyty_kind);
	OpKind kind;
	if (!MapKytyKind(kyty_kind, &kind)) return false;
	uint16_t flags = 0;
	(void)kyty_flags;
	switch (kk) {
		case K::OpKind::DrawIndex: {
			const auto& s = *static_cast<const K::DrawIndexOp*>(payload);
			Keel::Cp::DrawIndexOp d{}; d.index_addr = s.index_addr; d.index_count = s.index_count; d.instance_count = s.instance_count; d.index_type_and_size = s.index_type_and_size;
			d.base_vertex = s.base_vertex; d.first_instance = s.first_instance; d.render_target_slice_offset = s.render_target_slice_offset; d.offset_source = s.offset_source;
			if ((s.flags & K::DrawFlagInheritInstances) != 0) flags |= FlagInheritInstances;
			*out = MakeTuple(kind, packet, &d, sizeof d, data, data_size, flags); return true; }
		case K::OpKind::DrawAuto: {
			const auto& s = *static_cast<const K::DrawAutoOp*>(payload);
			Keel::Cp::DrawAutoOp d{}; d.vertex_count = s.vertex_count; d.instance_count = s.instance_count; d.first_vertex = s.first_vertex; d.first_instance = s.first_instance;
			d.offset_source = s.offset_source; d.render_target_slice_offset = s.render_target_slice_offset;
			if ((s.flags & K::DrawFlagInheritInstances) != 0) flags |= FlagInheritInstances;
			*out = MakeTuple(kind, packet, &d, sizeof d, data, data_size, flags); return true; }
		case K::OpKind::DrawIndirect: case K::OpKind::DrawIndirectMulti: {
			const auto& s = *static_cast<const K::DrawIndirectOp*>(payload);
			Keel::Cp::DrawIndirectOp d{}; d.args_base = s.args_base; d.index_base_addr = s.index_base_addr; d.count_addr = s.count_addr; d.data_offset = s.data_offset;
			d.draw_initiator = s.draw_initiator; d.index_buffer_size = s.index_buffer_size; d.index_type_and_size = s.index_type_and_size; d.max_count_or_count = s.max_count_or_count;
			d.stride = s.stride; d.flags = s.flags & (K::IndirectFlagIndexed | K::IndirectFlagSetInstances); d.num_instances = s.num_instances; d.draw_index_sgpr = s.draw_index_sgpr;
			*out = MakeTuple(kind, packet, &d, sizeof d, data, data_size); return true; }
		case K::OpKind::DispatchDirect: {
			const auto& s = *static_cast<const K::DispatchDirectOp*>(payload);
			Keel::Cp::DispatchDirectOp d{}; d.x = s.x; d.y = s.y; d.z = s.z; d.mode = s.mode;
			*out = MakeTuple(kind, packet, &d, sizeof d, data, data_size); return true; }
		case K::OpKind::DispatchIndirect: {
			const auto& s = *static_cast<const K::DispatchIndirectOp*>(payload);
			Keel::Cp::DispatchIndirectOp d{}; d.args_addr = s.args_addr; d.mode = s.mode;
			*out = MakeTuple(kind, packet, &d, sizeof d, data, data_size); return true; }
#define COPY_SAME(KK, KT, ...) case K::OpKind::KK: { const auto& s = *static_cast<const K::KT*>(payload); Keel::Cp::KT d{}; __VA_ARGS__ \
			*out = MakeTuple(kind, packet, &d, sizeof d, data, data_size); return true; }
		COPY_SAME(EndOfPipe, EndOfPipeOp, d.dst = s.dst; d.value = s.value; d.cache_policy = s.cache_policy; d.event_write_dest = s.event_write_dest; d.eop_event_type = s.eop_event_type;
		          d.cache_action = s.cache_action; d.event_index = s.event_index; d.event_write_source = s.event_write_source; d.interrupt_selector = s.interrupt_selector;
		          d.interrupt_context_id = s.interrupt_context_id; d.size = s.size;)
		COPY_SAME(ReleaseMem, ReleaseMemOp, std::memcpy(d.body, s.body, sizeof d.body);)
		COPY_SAME(EventWrite, EventWriteOp, d.address = s.address; d.event_type = s.event_type; d.event_index = s.event_index;)
		COPY_SAME(WriteData, WriteDataOp, d.dst = s.dst; d.dw_num = s.dw_num; d.write_control = s.write_control;)
		COPY_SAME(ReferenceClock, ReferenceClockOp, d.dst = s.dst; d.num_bytes = s.num_bytes;)
		COPY_SAME(DmaData, DmaDataOp, d.dst = s.dst; d.src = s.src; d.num_bytes = s.num_bytes; d.engine = s.engine; d.dst_sel = s.dst_sel; d.dst_cache_policy = s.dst_cache_policy;
		          d.src_sel = s.src_sel; d.src_cache_policy = s.src_cache_policy; d.wait_for_previous = s.wait_for_previous; d.write_confirm = s.write_confirm; d.block_engine = s.block_engine;)
		COPY_SAME(LodStats, LodStatsOp, std::memcpy(d.body, s.body, sizeof d.body);)
		COPY_SAME(Flip, FlipOp, d.flip_arg = s.flip_arg; d.dst = s.dst; d.handle = s.handle; d.index = s.index; d.flip_mode = s.flip_mode; d.variant = s.variant; d.value = s.value;
		          d.eop_event_type = s.eop_event_type; d.cache_action = s.cache_action;)
		COPY_SAME(WaitRegMem, WaitRegMemOp, d.addr = s.addr; d.ref = s.ref; d.mask = s.mask; d.func = s.func; d.poll = s.poll; d.wait_op = s.wait_op; d.size = s.size;)
		COPY_SAME(WaitFlipDone, WaitFlipDoneOp, d.video_out_handle = s.video_out_handle; d.display_buffer_index = s.display_buffer_index; d.flip_watermark = s.flip_watermark;)
		COPY_SAME(DumpConstRam, DumpConstRamOp, d.dst = s.dst; d.offset = s.offset; d.dw_num = s.dw_num;)
		COPY_SAME(Predication, PredicationOp, d.address = s.address; d.condition = s.condition; d.op = s.op; d.wait_op = s.wait_op; d.count_in_dwords = s.count_in_dwords;)
		COPY_SAME(CondExec, CondExecOp, d.address = s.address;)
		COPY_SAME(Branch, BranchOp, d.compare_addr = s.compare_addr; d.mask = s.mask; d.reference = s.reference; d.function = s.function;)
		COPY_SAME(ReadCheck, ReadCheckOp, d.address = s.address; d.size = s.size; d.hash = s.hash;)
		COPY_SAME(BundleCompact, BundleCompactOp, std::memcpy(d.user_data, s.user_data, sizeof d.user_data);)
#undef COPY_SAME
		default: return false;
	}
}

bool KytyToTuple(const K::OpView& v, Tuple* out) {
	return KytyToTuple(static_cast<uint32_t>(v.Kind()), v.header->packet, v.header->flags, v.payload, v.data, v.DataSize(), out);
}

} // namespace Keel::Cp::shadow

// ============================================================================================================================
// The live tap
// ============================================================================================================================
namespace Keel::Cp {

// Friend of CommandProcessor (commandProcessor.h, KEEL_GPU): reads the front state at a stream start.
struct ShadowKytyAccess {
	static void Fill(const Libs::Graphics::CommandProcessor& cp, shadow::KeelFrontStart& s) {
		s.regs.ctx = const_cast<HW::Context*>(&cp.m_ctx); s.regs.uc = const_cast<HW::UserConfig*>(&cp.m_ucfg); s.regs.sh = const_cast<HW::Shader*>(&cp.m_sh_ctx);
		s.saved_regs.ctx = const_cast<HW::Context*>(&cp.m_saved_ctx);
		s.context_state_pushed = cp.m_context_state_pushed;
		s.user_data_marker = static_cast<uint32_t>(cp.m_user_data_marker);
		s.index_type_and_size = cp.m_index_type_and_size; s.index_buffer_size = cp.m_index_buffer_size; s.index_base_addr = cp.m_index_base_addr;
		s.draw_indirect_base = cp.m_draw_indirect_args_base_addr; s.dispatch_indirect_base = cp.m_dispatch_indirect_args_base_addr;
		s.front_num_instances = cp.m_front_num_instances; s.front_instances_known = cp.m_front_instances_known;
		s.predicate_skip = cp.m_predicate_skip; s.de_count = cp.m_de_count; s.ce_count = cp.m_ce_count; s.ce_complete = cp.m_ce_complete;
	}
};

namespace ShadowTap {
namespace {
// The resolver's own guest read (synchronizes GPU-written pages; the plain pointer read faults on armed pages).
bool ReadViaCp(uint64_t addr, uint64_t size, void* dst) { Libs::Graphics::ReadGuestForCp(addr, size, dst); return true; }
} // namespace
namespace detail {
bool g_on =
#if defined(KEEL_GPU)
    Keel::Diag::Shadow::ModeOf("KEEL_CP") == 2;
#else
    false;
#endif
} // namespace detail

namespace {
struct Follow {
	std::unique_ptr<shadow::FrontRef> ref;
	uint64_t                          stream = 0;
	bool                              following = false;
	bool                              skip_next = false; // the next op is the retry of a suspended one
	std::unique_ptr<shadow::Comparator> cmp; // per queue: one stream's stopped state must not silence another's
};
struct State {
	std::mutex mu;
	std::unordered_map<const void*, Follow> streams;
#if defined(KEEL_GPU)
	Keel::Diag::Shadow::Tally tally{"cp"};
#endif
	bool exit_on_mismatch = false, warned_no_front = false, registered_atexit = false;
};
State& S() { static State s; return s; }

void ReportCb(void* ctx, bool match, const std::string& detail) {
#if defined(KEEL_GPU)
	auto* st = static_cast<State*>(ctx);
	if (match) st->tally.Match(); else st->tally.Mismatch(detail);
#else
	(void)ctx; (void)match; (void)detail;
#endif
}
// The watcher thread (shadow_watch.h has the rules), started with the first comparator:
//  - a [keel-shadow] cp line with the first compared items and then every KEEL_CP_SHADOW_LINE_S seconds (default 10, 0: off) while
//    the count moves. A game run ends by a signal, so the atexit report never runs: without these lines a KEEL_CP=2 run that
//    rendered for minutes printed no tally at all. The last line wins (keel_gate.py).
//  - KEEL_CP_SMOKE_STOP=<idle seconds>: fast smoke tier. Once KEEL_CP_SMOKE_MIN (default 50000) items were compared and the count
//    has not moved for the idle time, print the tally and exit 0 (a mismatch exits 3 at once with KEEL_CP_SHADOW_EXIT=1 as before).
void StartWatch(State& st) {
	shadow::WatchRule rule;
	if (const char* e = std::getenv("KEEL_CP_SHADOW_LINE_S"); e != nullptr && *e != 0) rule.line_every = static_cast<uint32_t>(std::max(0, std::atoi(e)));
	if (const char* e = std::getenv("KEEL_CP_SMOKE_STOP"); e != nullptr) rule.smoke_idle = static_cast<uint32_t>(std::max(0, std::atoi(e)));
	if (const char* m = std::getenv("KEEL_CP_SMOKE_MIN"); m != nullptr) rule.smoke_min = std::strtoull(m, nullptr, 10);
	if (rule.line_every == 0 && rule.smoke_idle == 0) return;
	std::thread([&st, rule] {
		shadow::Watch watch(rule);
		for (;;) {
			std::this_thread::sleep_for(std::chrono::seconds(1));
			uint64_t total = 0;
			{
				std::lock_guard<std::mutex> lock(st.mu);
				for (auto& kv: st.streams) if (kv.second.cmp) total += kv.second.cmp->Totals().Compared();
			}
			const auto act = watch.Tick(total);
			if (act.line || act.stop) Report();
			if (act.stop) {
#if defined(KEEL_GPU)
				Keel::Diag::Log("[keel-shadow-detail] cp: smoke stop, " + std::to_string(total) + " compared, idle " + std::to_string(rule.smoke_idle) + " s\n");
#endif
				std::fflush(stdout);
				std::_Exit(0);
			}
		}
	}).detach();
}
shadow::Comparator& Cmp(State& st, Follow& f) {
	if (!f.cmp) {
		f.cmp = std::make_unique<shadow::Comparator>(&ReportCb, &st);
		if (!st.registered_atexit) {
			st.registered_atexit = true;
			const char* e = std::getenv("KEEL_CP_SHADOW_EXIT");
			st.exit_on_mismatch = e != nullptr && e[0] == '1';
			std::atexit([] { Report(); });
			StartWatch(st);
		}
	}
	return *f.cmp;
}
} // namespace

void Report() {
#if defined(KEEL_GPU)
	auto& st = S();
	std::lock_guard<std::mutex> lock(st.mu);
	if (!detail::g_on) return;
	st.tally.Emit();
	uint64_t races = 0; for (auto& kv: st.streams) if (kv.second.cmp) races += kv.second.cmp->Totals().read_divergences;
	if (races != 0) Keel::Diag::Log("[keel-shadow-detail] cp: " + std::to_string(races) + " read divergences (a guest race, not mismatches)\n");
#endif
}

void Begin(const void* key, uint32_t queue, uint64_t stream_id, const Libs::Graphics::CommandProcessor& front_state, const uint32_t* commands, size_t dwords) {
	auto& st = S();
	std::lock_guard<std::mutex> lock(st.mu);
	Follow& f = st.streams[key];
	f.following = false; f.ref.reset();
	const auto factory = shadow::GetFrontRefFactory();
	if (factory == nullptr) {
		if (!st.warned_no_front) {
			st.warned_no_front = true;
#if defined(KEEL_GPU)
			Keel::Diag::Log("[keel-shadow-detail] cp: Keel's front is not built into this library, nothing is compared\n");
#endif
		}
		return;
	}
	f.ref.reset(factory());
	if (!f.ref) return;
	shadow::KeelFrontStart start;
	ShadowKytyAccess::Fill(front_state, start);
	start.guest_read = &ReadViaCp;
	start.queue = queue; start.stream_id = stream_id; start.commands = commands; start.dwords = dwords;
	f.ref->Begin(start);
	f.stream = stream_id; f.following = true;
	Cmp(st, f).BeginStream(stream_id);
}

void Before(const void* key, uint32_t kyty_kind, uint64_t packet, uint16_t kyty_flags, const void* payload, const void* data, uint32_t data_size, const Keel::Regs* regs) {
	auto& st = S();
	std::lock_guard<std::mutex> lock(st.mu);
	auto it = st.streams.find(key);
	if (it == st.streams.end() || !it->second.following) return;
	Follow& f = it->second;
	if (f.skip_next) { f.skip_next = false; return; }
	auto& cmp = Cmp(st, f);
	shadow::Tuple kyty;
	if (!shadow::KytyToTuple(kyty_kind, packet, kyty_flags, payload, data, data_size, &kyty)) return; // transport / out of scope: not followed
	if (cmp.Stopped()) { f.following = false; return; }
	shadow::Tuple got; bool has_regs = false, race = false; shadow::RegsDigest keel_regs; uint64_t dirty = ~0ull;
	const auto step = f.ref->Next(&got, &has_regs, &keel_regs, &dirty, &race);
	if (race) { cmp.ReadDivergence(); f.following = false; return; }
	if (step != shadow::FrontRef::Step::Op) {
		cmp.End(true, false);
		f.following = false;
	} else {
		if (kyty.kind == OpKind::ReadCheck && got.kind == OpKind::ReadCheck) {
			// same read, other bytes: only a guest race explains it (design 6): counted apart
			ReadCheckOp a{}, b{}; std::memcpy(&a, kyty.payload, sizeof a); std::memcpy(&b, got.payload, sizeof b);
			if (a.address == b.address && a.size == b.size && a.hash != b.hash && kyty.packet == got.packet) { cmp.ReadDivergence(); f.following = false; return; }
		}
		const bool ok = cmp.Op(kyty, got);
		if (ok && IsDrawOrDispatch(kyty.kind) && regs != nullptr && regs->Valid()) {
			const auto kyty_regs = shadow::HashRegs(*regs->ctx, *regs->uc, *regs->sh);
			cmp.Regs(packet, kyty_regs, has_regs ? keel_regs : shadow::RegsDigest{0, 0}, dirty);
		}
	}
	if (st.exit_on_mismatch && cmp.AnyMismatch()) {
#if defined(KEEL_GPU)
		st.tally.Emit();
#endif
		std::fflush(stdout);
		std::_Exit(3);
	}
}

void Suspended(const void* key) {
	auto& st = S();
	std::lock_guard<std::mutex> lock(st.mu);
	auto it = st.streams.find(key);
	if (it != st.streams.end() && it->second.following) it->second.skip_next = true;
}

void After(const void* key, uint32_t kyty_kind, bool suspended, uint64_t value) {
	auto& st = S();
	std::lock_guard<std::mutex> lock(st.mu);
	auto it = st.streams.find(key);
	if (it == st.streams.end() || !it->second.following || suspended) return;
	OpKind kind;
	if (!shadow::MapKytyKind(kyty_kind, &kind) || !IsLockstep(kind)) return;
	it->second.ref->Answer(kind, value);
}

void End(const void* key) {
	auto& st = S();
	std::lock_guard<std::mutex> lock(st.mu);
	auto it = st.streams.find(key);
	if (it == st.streams.end() || !it->second.following) return;
	Follow& f = it->second;
	shadow::Tuple got; bool has_regs = false, race = false; shadow::RegsDigest r; uint64_t dirty = 0;
	const auto step = f.ref->Next(&got, &has_regs, &r, &dirty, &race);
	if (!race) Cmp(st, f).End(false, step == shadow::FrontRef::Step::Op);
	f.following = false;
}

} // namespace ShadowTap
} // namespace Keel::Cp
