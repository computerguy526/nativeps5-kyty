// SPDX-License-Identifier: GPL-2.0-only
// Keel AGC: shader family (fuse, primitive state, GS oversubscription, interpolant mapping). Port of the
// matching functions of Kyty's src/libs/agc.cpp (GPL-2.0, Kyty provenance); they work on Kyty's own
// Shader / ShaderRegister structures (graphics/shader/shader.h, never edited here).
#include "keel/agc/macros.h"
#include "keel/agc/shader_family.h"

#include "graphics/shader/shader.h"

#include <cstring>

namespace Keel::Agc {

using namespace ::Libs::Graphics;

static ShaderRegister* find_shader_register(ShaderRegister* regs, uint32_t num_regs,
                                            uint32_t offset, uint32_t occurrence = 0) {
	if (regs == nullptr) {
		return nullptr;
	}

	for (uint32_t i = 0; i < num_regs; i++) {
		if (regs[i].offset != offset) {
			continue;
		}
		if (occurrence == 0) {
			return regs + i;
		}
		occurrence--;
	}

	return nullptr;
}

static void patch_shader_register_address(ShaderRegister* regs, uint32_t num_regs,
                                          uint32_t lo_offset, uint64_t address) {
	auto* lo = find_shader_register(regs, num_regs, lo_offset);
	if (lo == nullptr) {
		return;
	}

	auto* hi = (lo + 1 < regs + num_regs && (lo + 1)->offset == lo_offset + 1u ? lo + 1 : nullptr);
	if (hi == nullptr) {
		return;
	}

	lo->value = static_cast<uint32_t>((address >> 8u) & 0xffffffffu);
	hi->value &= 0xffffff00u;
	hi->value |= static_cast<uint32_t>((address >> 40u) & 0xffu);
}

int AgcGetFusedShaderSize(SizeAlign* dst, const Shader* front,
                                               const Shader* back) {


	KEEL_AGC_NOT_IMPL(dst == nullptr);
	KEEL_AGC_NOT_IMPL(front == nullptr);
	KEEL_AGC_NOT_IMPL(back == nullptr);

	const auto front_type = static_cast<Prospero::ShaderBinaryType>(front->type);
	const auto back_type  = static_cast<Prospero::ShaderBinaryType>(back->type);
	if (!((front_type == Prospero::ShaderBinaryType::kGsFront &&
	       back_type == Prospero::ShaderBinaryType::kGsBack) ||
	      (front_type == Prospero::ShaderBinaryType::kHsFront &&
	       back_type == Prospero::ShaderBinaryType::kHsBack))) {
		return GRAPHICS5_ERROR_INVALID_SHADER_HALVES;
	}

	dst->m_size  = static_cast<uint64_t>(back->num_sh_registers) * sizeof(ShaderRegister);
	dst->m_align = 4;

	return OK;
}

static void merge_shader_register_max_field(ShaderRegister* dst, const ShaderRegister* src,
                                            uint32_t shift, uint32_t mask) {
	const auto dst_field = (dst->value >> shift) & mask;
	const auto src_field = (src->value >> shift) & mask;
	const auto field     = std::max(dst_field, src_field);

	dst->value &= ~(mask << shift);
	dst->value |= field << shift;
}

static int fuse_shader_halves(Shader* fused_result, const Shader* front,
                              const Shader* back, void* scratch_mem,
                              bool recompute_shared_vgprs) {

	KEEL_AGC_NOT_IMPL(fused_result == nullptr);
	KEEL_AGC_NOT_IMPL(front == nullptr);
	KEEL_AGC_NOT_IMPL(back == nullptr);

	const auto front_type = static_cast<Prospero::ShaderBinaryType>(front->type);
	const auto is_gs      = front_type == Prospero::ShaderBinaryType::kGsFront;
	const auto is_hs      = front_type == Prospero::ShaderBinaryType::kHsFront;
	if ((!is_gs && !is_hs) ||
	    (is_gs && back->type != static_cast<uint8_t>(Prospero::ShaderBinaryType::kGsBack)) ||
	    (is_hs && back->type != static_cast<uint8_t>(Prospero::ShaderBinaryType::kHsBack))) {
		return GRAPHICS5_ERROR_INVALID_SHADER_HALVES;
	}

	*fused_result      = *back;
	fused_result->type = static_cast<uint8_t>(is_gs ? Prospero::ShaderBinaryType::kGs
	                                                : Prospero::ShaderBinaryType::kHs);

	const auto back_stages  = Guest::Host(back->specials)->vgt_shader_stages_en.value;
	const auto front_stages = Guest::Host(front->specials)->vgt_shader_stages_en.value;
	const auto mismatch_bit = is_gs ? (1u << 22u) : (1u << 21u);
	if (((front_stages ^ back_stages) & mismatch_bit) != 0) {
		return GRAPHICS5_ERROR_INVALID_SHADER_HALVES;
	}

	if (scratch_mem != nullptr) {
		auto* sh_registers = static_cast<ShaderRegister*>(scratch_mem);
		memcpy(sh_registers, Guest::Host(back->sh_registers),
		       static_cast<size_t>(back->num_sh_registers) * sizeof(ShaderRegister));
		fused_result->sh_registers = Guest::Value(sh_registers);
	}

	auto*      fused_regs      = Guest::Host(fused_result->sh_registers);
	const auto fused_reg_count = static_cast<uint32_t>(fused_result->num_sh_registers);
	const auto front_reg_count = static_cast<uint32_t>(front->num_sh_registers);
	const auto checksum_offset =
	    is_gs ? Pm4::SPI_SHADER_PGM_CHKSUM_GS : Pm4::SPI_SHADER_PGM_CHKSUM_HS;
	for (uint32_t occurrence = 0; occurrence < 2; occurrence++) {
		const auto* src = find_shader_register(Guest::Host(front->sh_registers), front_reg_count,
		                                       checksum_offset, occurrence);
		auto* dst = find_shader_register(fused_regs, fused_reg_count, checksum_offset, occurrence);
		dst->value = src->value;
	}

	const auto  rsrc1_offset = is_gs ? Pm4::SPI_SHADER_PGM_RSRC1_GS : Pm4::SPI_SHADER_PGM_RSRC1_HS;
	const auto  rsrc2_offset = is_gs ? Pm4::SPI_SHADER_PGM_RSRC2_GS : Pm4::SPI_SHADER_PGM_RSRC2_HS;
	const auto* front_rsrc1 =
	    find_shader_register(Guest::Host(front->sh_registers), front_reg_count, rsrc1_offset);
	const auto* front_rsrc2 =
	    find_shader_register(Guest::Host(front->sh_registers), front_reg_count, rsrc2_offset);
	auto* fused_rsrc1 = find_shader_register(fused_regs, fused_reg_count, rsrc1_offset);
	auto* fused_rsrc2 = find_shader_register(fused_regs, fused_reg_count, rsrc2_offset);

	if (recompute_shared_vgprs) {
		const auto front_vgprs = ((front_rsrc1->value & 0x3fu) + 1u) * 4u;
		const auto back_vgprs  = ((fused_rsrc1->value & 0x3fu) + 1u) * 4u;
		const auto front_total = front_vgprs + (front_rsrc2->value >> 28u) * 8u;
		const auto back_total  = back_vgprs + (fused_rsrc2->value >> 28u) * 8u;
		const auto max_total   = std::max(front_total, back_total);
		// sceAgcFuseShaderHalves reallocates shared VGPRs; the older export takes the maximum.
		const auto shared = std::max(front_vgprs, back_vgprs) >= max_total
		                        ? 0u
		                        : (max_total - std::min(front_total, back_total) + 7u) / 64u;
		fused_rsrc2->value = (fused_rsrc2->value & 0x0fffffffu) | ((shared & 0xfu) << 28u);
	} else {
		merge_shader_register_max_field(fused_rsrc2, front_rsrc2, 28, 0x0fu);
	}
	merge_shader_register_max_field(fused_rsrc1, front_rsrc1, 0, 0x3fu);
	if (is_gs) {
		merge_shader_register_max_field(fused_rsrc1, front_rsrc1, 29, 0x03u);
		merge_shader_register_max_field(fused_rsrc2, front_rsrc2, 16, 0x03u);
		fused_rsrc2->value =
		    (fused_rsrc2->value & 0xfffbffffu) | (front_rsrc2->value & 0x00040000u);
	} else {
		merge_shader_register_max_field(fused_rsrc1, front_rsrc1, 28, 0x03u);
	}
	fused_rsrc2->value =
	    (fused_rsrc2->value & 0xf7ffffc1u) | (front_rsrc2->value & 0x0800003eu);

	patch_shader_register_address(fused_regs, fused_reg_count,
	                              is_gs ? Pm4::SPI_SHADER_PGM_LO_ES : Pm4::SPI_SHADER_PGM_LO_LS,
	                              reinterpret_cast<uint64_t>(front->code));
	fused_result->user_data = recompute_shared_vgprs ? nullptr : front->user_data;
	return OK;
}

int AgcFuseShaderHalves_0200(Shader* fused_result, const Shader* front,
                                           const Shader* back, void* scratch_mem) {
	return fuse_shader_halves(fused_result, front, back, scratch_mem, true);
}

int AgcFuseShaderHalves(Shader* fused_result, const Shader* front,
                                      const Shader* back, void* scratch_mem) {
	return fuse_shader_halves(fused_result, front, back, scratch_mem, false);
}

static uint32_t GraphicsPrimitiveTypeToGsOut(uint32_t prim_type) {
	switch (static_cast<Prospero::PrimitiveType>(prim_type)) {
		case Prospero::PrimitiveType::kPointList:
			return static_cast<uint32_t>(Prospero::GsOutputPrimitiveType::kPoints);
		case Prospero::PrimitiveType::kLineList:
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kLineListAdjacency:
		case Prospero::PrimitiveType::kLineStripAdjacency:
		case Prospero::PrimitiveType::kLineLoop:
			return static_cast<uint32_t>(Prospero::GsOutputPrimitiveType::kLines);
		case Prospero::PrimitiveType::kRectList:
			return static_cast<uint32_t>(Prospero::GsOutputPrimitiveType::k2dRectangle);
		case Prospero::PrimitiveType::kRectListLegacy:
			return static_cast<uint32_t>(Prospero::GsOutputPrimitiveType::kRectList);
		default: return static_cast<uint32_t>(Prospero::GsOutputPrimitiveType::kTriangles);
	}
}

int AgcCreatePrimState(ShaderRegister* cx_regs, ShaderRegister* uc_regs,
                                     const Shader* hs, const Shader* gs, uint32_t prim_type) {


	if (cx_regs == nullptr && uc_regs == nullptr) {
		return OK;
	}

	KEEL_AGC_NOT_IMPL(gs == nullptr);

	KEEL_AGC_NOT_IMPL(hs != nullptr && static_cast<Prospero::ShaderBinaryType>(hs->type) !=
	                                          Prospero::ShaderBinaryType::kHs);
	KEEL_AGC_NOT_IMPL(static_cast<Prospero::ShaderBinaryType>(gs->type) !=
	                     Prospero::ShaderBinaryType::kGs);

	if (cx_regs != nullptr) {
		KEEL_AGC_NOT_IMPL(hs != nullptr &&
		                     Guest::Host(hs->specials)->vgt_shader_stages_en.offset !=
		                         Pm4::VGT_SHADER_STAGES_EN);
		KEEL_AGC_NOT_IMPL(hs != nullptr &&
		                     Guest::Host(hs->specials)->vgt_gs_out_prim_type.offset !=
		                         Pm4::VGT_GS_OUT_PRIM_TYPE);
		KEEL_AGC_NOT_IMPL(Guest::Host(gs->specials)->vgt_shader_stages_en.offset !=
		                     Pm4::VGT_SHADER_STAGES_EN);
		KEEL_AGC_NOT_IMPL(Guest::Host(gs->specials)->vgt_gs_out_prim_type.offset !=
		                     Pm4::VGT_GS_OUT_PRIM_TYPE);

		cx_regs[0] = Guest::Host(gs->specials)->vgt_shader_stages_en;
		if ((cx_regs[0].value & 0x20u) != 0) {
			cx_regs[1] = Guest::Host(gs->specials)->vgt_gs_out_prim_type;
		} else {
			cx_regs[1].offset = Pm4::VGT_GS_OUT_PRIM_TYPE;
			cx_regs[1].value  = GraphicsPrimitiveTypeToGsOut(prim_type);
		}

		if (hs != nullptr) {
			cx_regs[0].value |= Guest::Host(hs->specials)->vgt_shader_stages_en.value;
			if ((cx_regs[0].value & 0x20u) == 0) {
				cx_regs[1] = Guest::Host(hs->specials)->vgt_gs_out_prim_type;
			}
		}
	}

	if (uc_regs != nullptr) {
		KEEL_AGC_NOT_IMPL(Guest::Host(gs->specials)->ge_cntl.offset != Pm4::GE_CNTL);
		KEEL_AGC_NOT_IMPL(Guest::Host(gs->specials)->ge_user_vgpr_en.offset !=
		                     Pm4::GE_USER_VGPR_EN);
		KEEL_AGC_NOT_IMPL(hs != nullptr && Guest::Host(hs->specials)->ge_user_vgpr_en.offset !=
		                                          Pm4::GE_USER_VGPR_EN);

		uc_regs[0]        = Guest::Host(gs->specials)->ge_cntl;
		uc_regs[1]        = Guest::Host(gs->specials)->ge_user_vgpr_en;
		uc_regs[2].offset = Pm4::VGT_PRIMITIVE_TYPE;
		uc_regs[2].value  = prim_type;

		if (hs != nullptr) {
			uc_regs[1] = Guest::Host(hs->specials)->ge_user_vgpr_en;
		}
	}

	return OK;
}

int AgcUpdatePrimState(ShaderRegister* cx_regs, ShaderRegister* uc_regs,
                                     uint32_t prim_type) {


	if (cx_regs != nullptr && (cx_regs[0].value & 0x24u) == 0) {
		cx_regs[1].value &= ~0x7u;
		cx_regs[1].value |= GraphicsPrimitiveTypeToGsOut(prim_type);
	}

	if (uc_regs != nullptr) {
		uc_regs[2].value &= ~0x1fu;
		uc_regs[2].value |= prim_type;
	}

	return OK;
}

struct GsOccupancyLimits {
	uint32_t vertex;
	uint32_t export_count;
};

static GsOccupancyLimits get_gs_occupancy_limits(const Shader* gs, uint32_t vertex_capacity,
                                                 uint32_t export_capacity) {
	const auto* onchip   = find_shader_register(Guest::Host(gs->cx_registers), gs->num_cx_registers,
	                                            Pm4::VGT_GS_ONCHIP_CNTL);
	const auto* subgroup = find_shader_register(Guest::Host(gs->cx_registers), gs->num_cx_registers,
	                                            Pm4::GE_NGG_SUBGRP_CNTL);
	const auto* vs_out   = find_shader_register(Guest::Host(gs->cx_registers), gs->num_cx_registers,
	                                            Pm4::SPI_VS_OUT_CONFIG);
	const auto* cl_out   = find_shader_register(Guest::Host(gs->cx_registers), gs->num_cx_registers,
	                                            Pm4::PA_CL_VS_OUT_CNTL);
	const auto* max_output = find_shader_register(
	    Guest::Host(gs->cx_registers), gs->num_cx_registers, Pm4::GE_MAX_OUTPUT_PER_SUBGROUP);

	const uint32_t output_words = ((max_output->value & 0x3ffu) + 31u) >> 5u;
	const uint32_t subgroup_work =
	    ((((onchip->value >> 11u) & 0x7ffu) * (subgroup->value & 0x1ffu)) + 31u) >> 5u;
	uint32_t waves = std::max(subgroup_work, output_words);
	if ((Guest::Host(gs->specials)->vgt_shader_stages_en.value & 0x00400000u) == 0) {
		waves >>= 1u;
	}
	waves = std::max(waves, 1u);

	const uint32_t exports = 1u + ((cl_out->value >> 21u) & 1u) + ((cl_out->value >> 22u) & 1u) +
	                         ((cl_out->value >> 23u) & 1u);
	const uint32_t export_limit = (export_capacity / exports) * 4u;
	const uint32_t vertex_limit = (vs_out->value & 0x80u) != 0
	                                  ? 2048u
	                                  : vertex_capacity / (((vs_out->value >> 2u) & 0xfu) + 1u);

	return {waves * (vertex_limit / output_words), waves * (export_limit / output_words)};
}

int AgcGetGsOversubscription(ShaderRegister* regs, const Shader* gs, uint32_t budget,
                                           float factor) {

	constexpr uint32_t FULL_PC_OVERSUBSCRIPTION = 0x7ffu;
	constexpr uint32_t FULL_SH_OVERSUBSCRIPTION = 0x007f0000u;

	regs[0] = {Pm4::UC_PARAMETER_OVERSUBSCRIPTION, 0u};
	regs[1] = {Pm4::SPI_SHADER_PGM_RSRC4_GS, 0u};

	if (budget == 0u) {
		return OK;
	}
	if (budget == UINT32_MAX) {
		regs[0].value |= FULL_PC_OVERSUBSCRIPTION;
		regs[1].value |= FULL_SH_OVERSUBSCRIPTION;
		return OK;
	}

	const auto base     = get_gs_occupancy_limits(gs, 1024u, 128u);
	const auto expanded = get_gs_occupancy_limits(gs, 2048u, 382u);
	const auto base_min = std::min(base.vertex, base.export_count);
	const auto limit_shift =
	    (Guest::Host(gs->specials)->vgt_shader_stages_en.value & 0x00400000u) != 0 ? 5u : 6u;
	const auto expanded_limit =
	    std::min({expanded.vertex, expanded.export_count, budget >> limit_shift, 1024u});
	const auto headroom = expanded_limit > base_min ? expanded_limit - base_min : 0u;
	const auto target   = static_cast<uint32_t>(
	    std::fma(factor, static_cast<float>(headroom), static_cast<float>(base_min)));

	if (target <= base_min) {
		return OK;
	}
	if (target < base.export_count) {
		const auto range = std::max(expanded.vertex - base.vertex, 1u);
		auto       value = static_cast<uint32_t>(
		    std::min<uint64_t>((static_cast<uint64_t>(target - base.vertex) << 10u) / range, 1024));
		value         = std::max(value, 1u);
		regs[0].value = (regs[0].value & ~FULL_PC_OVERSUBSCRIPTION) |
		                (((value << 1u) - 1u) & FULL_PC_OVERSUBSCRIPTION);
		regs[1].value |= FULL_SH_OVERSUBSCRIPTION;
	} else {
		const auto range = std::max(expanded.export_count - base.export_count, 1u);
		const auto value = static_cast<uint32_t>(std::min<uint64_t>(
		    (static_cast<uint64_t>(target - base.export_count) * 127u) / range, 127));
		regs[0].value |= FULL_PC_OVERSUBSCRIPTION;
		regs[1].value = (regs[1].value & ~FULL_SH_OVERSUBSCRIPTION) | (value << 16u);
	}

	return OK;
}

static uint32_t shader_semantic_word(const ShaderSemantic& semantic) {
	return ((semantic.semantic & 0xffu) << 0u) | ((semantic.hardware_mapping & 0xffu) << 8u) |
	       ((semantic.size_in_elements & 0xfu) << 16u) | ((semantic.is_f16 & 0x3u) << 20u) |
	       ((semantic.is_flat_shaded & 0x1u) << 22u) | ((semantic.is_linear & 0x1u) << 23u) |
	       ((semantic.is_custom & 0x1u) << 24u) | ((semantic.static_vb_index & 0x1u) << 25u) |
	       ((semantic.static_attribute & 0x1u) << 26u) | ((semantic.reserved & 0x1u) << 27u) |
	       ((semantic.default_value & 0x3u) << 28u) | ((semantic.default_value_hi & 0x3u) << 30u);
}

static uint32_t apply_interpolant_default_value(uint32_t value, uint32_t ps_word) {
	value &= ~0x00000300u;
	value |= ((ps_word >> 28u) & 0x3u) << 8u;
	return value;
}

static uint32_t apply_interpolant_default_value_hi(uint32_t value, uint32_t ps_word) {
	value &= ~0x00600000u;
	value |= ((ps_word >> 30u) & 0x3u) << 21u;
	return value;
}

static uint32_t create_interpolant_mapping_value(uint32_t value, uint32_t ps_word,
                                                 uint32_t gs_word) {
	const uint32_t flat_shade =
	    ((ps_word & 0x00400000u) != 0 || (ps_word & 0x01000000u) != 0 ? 0x00000400u : 0u);

	value &= ~0x0000001fu;
	value |= (gs_word >> 8u) & 0x1fu;
	value &= ~0x00000400u;
	value |= flat_shade;

	return apply_interpolant_default_value(value, ps_word);
}

static uint32_t create_interpolant_default_value(uint32_t value, uint32_t ps_word) {
	value &= ~0x0000001fu;
	value &= ~0x00000400u;

	return apply_interpolant_default_value(value, ps_word);
}

static uint32_t create_interpolant_f16_value(uint32_t ps_word, const ShaderSemantic* gs_semantic) {
	uint32_t value = (ps_word << 4u) & 0x03000000u;

	if (gs_semantic == nullptr) {
		value |= 0x00180020u;
	} else {
		const uint32_t common_word = ps_word & shader_semantic_word(*gs_semantic);

		value &= 0xfff7ffdfu;
		value |= (common_word >> 15u) & 0x20u;
		value ^= 0x00080020u;
		value &= ~0x00100000u;
		value |= (~common_word >> 1u) & 0x00100000u;
	}

	return apply_interpolant_default_value_hi(value, ps_word);
}

static uint32_t create_interpolant_non_f16_value(uint32_t              ps_word,
                                                 const ShaderSemantic* gs_semantic) {
	uint32_t value = 0;
	if ((ps_word & 0x01000000u) != 0 || gs_semantic == nullptr) {
		value |= 0x20u;
	}

	return value;
}

static const ShaderSemantic* find_interpolant_output_semantic(const Shader* gs, uint32_t semantic) {
	if (gs == nullptr || gs->output_semantics == nullptr) {
		return nullptr;
	}

	for (uint16_t i = 0; i < gs->num_output_semantics; i++) {
		if (Guest::Host(gs->output_semantics)[i].semantic == semantic) {
			return &Guest::Host(gs->output_semantics)[i];
		}
	}

	return nullptr;
}

static void set_interpolant_register(ShaderRegister* regs, uint32_t index, uint32_t value) {
	regs[index].offset = Pm4::SPI_PS_INPUT_CNTL_0 + index;
	regs[index].value  = value;
}

static void set_identity_interpolant_registers(ShaderRegister* regs, uint32_t first_index) {
	for (uint32_t i = first_index; i < 32u; i++) {
		set_interpolant_register(regs, i, i);
	}
}

int AgcCreateInterpolantMapping(ShaderRegister* regs, const Shader* gs,
                                              const Shader* ps) {


	KEEL_AGC_NOT_IMPL(regs == nullptr);
	KEEL_AGC_NOT_IMPL(ps != nullptr && ps->num_input_semantics != 0 &&
	                     ps->input_semantics == nullptr);

	if (ps == nullptr || ps->num_input_semantics == 0) {
		set_identity_interpolant_registers(regs, 0);
		return OK;
	}

	KEEL_AGC_NOT_IMPL(gs == nullptr);
	KEEL_AGC_NOT_IMPL(gs->num_output_semantics != 0 && gs->output_semantics == nullptr);

	for (uint32_t ps_index = 0; ps_index < ps->num_input_semantics; ps_index++) {
		const auto& ps_semantic = Guest::Host(ps->input_semantics)[ps_index];
		const auto* gs_semantic = find_interpolant_output_semantic(gs, ps_semantic.semantic);
		const auto  ps_word     = shader_semantic_word(ps_semantic);

		auto value =
		    ((ps_word & 0x00300000u) != 0 ? create_interpolant_f16_value(ps_word, gs_semantic)
		                                  : create_interpolant_non_f16_value(ps_word, gs_semantic));
		value = (gs_semantic == nullptr ? create_interpolant_default_value(value, ps_word)
		                                : create_interpolant_mapping_value(
		                                      value, ps_word, shader_semantic_word(*gs_semantic)));

		set_interpolant_register(regs, ps_index, value);
	}

	set_identity_interpolant_registers(regs, ps->num_input_semantics);

	return OK;
}

static uint32_t apply_interpolant_two_bit_field(uint32_t value, uint32_t field,
                                                uint32_t shift) {
	const auto mask = 0x3u << shift;
	return (value & ~mask) | ((field & 0x3u) << shift);
}

static uint32_t apply_interpolant_final_mask(uint32_t flags, uint32_t source,
                                             uint32_t mask) {
	flags = (flags & 0xffffffe0u) | ((mask >> 8u) & 0x1fu);
	flags = (flags & 0xfffffbffu) |
	        ((source & 0x400000u) != 0 ? 0x400u : ((source >> 14u) & 0x400u));
	return flags;
}

int AgcCreateInterpolantMapping2(ShaderRegister* regs, const Shader* gs,
                                               const Shader* ps) {


	KEEL_AGC_NOT_IMPL(regs == nullptr);
	KEEL_AGC_NOT_IMPL(ps != nullptr && ps->num_input_semantics != 0 &&
	                     ps->input_semantics == nullptr);

	if (ps == nullptr || ps->num_input_semantics == 0) {
		set_identity_interpolant_registers(regs, 0);
		return OK;
	}

	KEEL_AGC_NOT_IMPL(gs == nullptr);
	KEEL_AGC_NOT_IMPL(gs->num_output_semantics != 0 && gs->output_semantics == nullptr);

	for (uint32_t i = 0; i < ps->num_input_semantics; i++) {
		const auto source     = shader_semantic_word(Guest::Host(ps->input_semantics)[i]);
		auto       mask_index = static_cast<uint32_t>(gs->num_output_semantics);

		for (uint32_t j = 0; j < gs->num_output_semantics; j++) {
			if (Guest::Host(gs->output_semantics)[j].semantic == static_cast<uint8_t>(source)) {
				mask_index = j;
				break;
			}
		}

		const bool has_mask = mask_index < gs->num_output_semantics;
		const auto mask =
		    has_mask ? shader_semantic_word(Guest::Host(gs->output_semantics)[mask_index]) : 0u;
		const auto mode     = (source >> 20u) & 0x3u;
		auto       flags    = 0u;

		if (mode == 0) {
			flags = (((source >> 24u) & 0x1u) | (has_mask ? 0u : 1u)) << 5u;
			flags = apply_interpolant_two_bit_field(flags, source >> 28u, 8u);
		} else {
			flags = ((source << 4u) & 0x03000000u) + 0x80000u;

			if (mode == 2) {
				flags &= 0xffefffdfu;
				flags |= has_mask ? ((~(mask & source) >> 16u) & 0x20u) : 0x20u;
				flags = apply_interpolant_two_bit_field(flags, source >> 30u, 8u);
				flags = apply_interpolant_two_bit_field(flags, source >> 30u, 21u);
			} else {
				if (has_mask) {
					const auto masked = mask & source;
					flags = (flags & 0xffffffdfu) | ((masked >> 15u) & 0x20u);
					flags ^= 0x20u;
					flags = (flags & 0xffefffffu) | ((~masked >> 1u) & 0x100000u);
					flags = apply_interpolant_two_bit_field(flags, source >> 28u, 8u);
				} else {
					flags |= 0x100020u;
					flags = apply_interpolant_two_bit_field(flags, source >> 28u, 8u);
				}
				flags = apply_interpolant_two_bit_field(flags, source >> 30u, 21u);
			}
		}

		flags = has_mask ? apply_interpolant_final_mask(flags, source, mask)
		                 : (flags & 0xfffffbe0u);
		set_interpolant_register(regs, i, flags);
	}

	if (ps->num_input_semantics < 32u) {
		set_identity_interpolant_registers(regs, ps->num_input_semantics);
	}

	return OK;
}


} // namespace Keel::Agc
