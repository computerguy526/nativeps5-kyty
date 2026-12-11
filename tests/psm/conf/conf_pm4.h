// psmetal conformance: PM4 packets, registers and descriptors of the test cases (PS5 / GFX10.1 layouts).
#pragma once
#include "conf/conf_host.h"
// pm4.h is constants only: its two includes (which need the CMake-generated configuration) are guarded out.
#define KYTY_COMMON_COMMON_H_
#define KYTY_COMMON_ABI_H_
#include <cstdint>
#include <cstdlib>
#include "graphics/guest_gpu/pm4.h"

#include <bit>
#include <initializer_list>

namespace Conf {
namespace Pm4 = Libs::Graphics::Pm4;

struct V4 {
	uint32_t w[4];
};
struct T8 {
	uint32_t w[8];
};
struct S4 {
	uint32_t w[4];
};

// Unified buffer formats (Prospero::BufferFormat).
inline constexpr uint32_t F32_UINT = 20, F32_FLOAT = 22, F8888_UNORM = 56, F32x4_FLOAT = 77, F16x4_FLOAT = 71, F32x2_UINT = 62;

inline V4 BufferSharp(uint64_t a, uint32_t stride, uint32_t records, uint32_t format) {
	return {{static_cast<uint32_t>(a), static_cast<uint32_t>((a >> 32u) & 0xffffu) | (stride << 16u), records,
	         0xfacu | (format << 12u) | (1u << 24u)}};
}
inline T8 TextureSharp(uint64_t a, uint32_t w, uint32_t h, uint32_t format, uint32_t tile, uint32_t dst_sel = 0xfacu) {
	T8 t {};
	t.w[0] = static_cast<uint32_t>(a >> 8u);
	t.w[1] = static_cast<uint32_t>((a >> 40u) & 0xffu) | (format << 20u) | (((w - 1u) & 3u) << 30u);
	t.w[2] = ((w - 1u) >> 2u) | ((h - 1u) << 14u);
	t.w[3] = dst_sel | (tile << 20u) | (9u << 28u);
	return t;
}
inline S4 SamplerSharp(bool linear) {
	return {{2u | (2u << 3u) | (2u << 6u), 0xfff000u, linear ? (1u << 20u) | (1u << 22u) : 0u, 0}};
}

struct Cmd {
	std::vector<uint32_t> w;

	void Packet(uint32_t op, std::initializer_list<uint32_t> body, uint32_t low = 0) {
		w.push_back(0xc0000000u | ((static_cast<uint32_t>(body.size()) - 1u) << 16u) | (op << 8u) | low);
		w.insert(w.end(), body);
	}
	void Set(uint32_t op, uint32_t reg, const uint32_t* v, size_t n) {
		w.push_back(0xc0000000u | (static_cast<uint32_t>(n) << 16u) | (op << 8u));
		w.push_back(reg);
		w.insert(w.end(), v, v + n);
	}
	void Cx(uint32_t reg, uint32_t v) { Set(Pm4::IT_SET_CONTEXT_REG, reg, &v, 1); }
	void Cx(uint32_t reg, float v) { Cx(reg, std::bit_cast<uint32_t>(v)); }
	void Sh(uint32_t reg, uint32_t v) { Set(Pm4::IT_SET_SH_REG, reg, &v, 1); }
	void Uc(uint32_t reg, uint32_t v) { Set(Pm4::IT_SET_UCONFIG_REG, reg, &v, 1); }

	void UserData(uint32_t reg, const std::vector<uint32_t>& v) {
		for (size_t i = 0; i < v.size(); i++) Sh(reg + static_cast<uint32_t>(i), v[i]);
	}

	// Every register a plain draw needs: no depth, no blending, colour target masks off.
	void DrawDefaults() {
		Cx(Pm4::PA_SC_SCREEN_SCISSOR_TL, 0u);
		Cx(Pm4::PA_SC_SCREEN_SCISSOR_BR, 0x40004000u);
		Cx(Pm4::PA_SC_WINDOW_OFFSET, 0u);
		Cx(Pm4::PA_SC_WINDOW_SCISSOR_TL, 0x80000000u);
		Cx(Pm4::PA_SC_WINDOW_SCISSOR_BR, 0x40004000u);
		Cx(Pm4::PA_SC_GENERIC_SCISSOR_TL, 0x80000000u);
		Cx(Pm4::PA_SC_GENERIC_SCISSOR_BR, 0x40004000u);
		Cx(Pm4::PA_SC_MODE_CNTL_0, 2u); // VPORT_SCISSOR_ENABLE
		Cx(Pm4::PA_SC_MODE_CNTL_1, 0u);
		Cx(Pm4::PA_CL_VTE_CNTL, 0x43fu);
		Cx(Pm4::PA_CL_CLIP_CNTL, 1u << 19u); // DX clip space
		Cx(Pm4::PA_CL_VS_OUT_CNTL, 0u);
		Cx(Pm4::PA_SU_SC_MODE_CNTL, 0u);
		Cx(Pm4::PA_SU_VTX_CNTL, 5u);
		Cx(Pm4::PA_SC_AA_CONFIG, 0u);
		Cx(Pm4::PA_SC_AA_MASK_X0Y0_X1Y0, 0xffffffffu);
		Cx(Pm4::PA_SC_AA_MASK_X0Y1_X1Y1, 0xffffffffu);
		Cx(Pm4::CB_COLOR_CONTROL, (1u << 4u) | (0xccu << 16u));
		Cx(Pm4::CB_TARGET_MASK, 0u);
		Cx(Pm4::CB_SHADER_MASK, 0xffffffffu);
		for (uint32_t i = 0; i < 8; i++) Cx(Pm4::CB_BLEND0_CONTROL + i, 0u);
		for (uint32_t i = 0; i < 8; i++) Cx(Pm4::CB_COLOR0_BASE + i * 15u, 0u), Cx(Pm4::CB_COLOR0_INFO + i * 15u, 0u);
		Cx(Pm4::DB_RENDER_CONTROL, 0u);
		Cx(Pm4::DB_DEPTH_CONTROL, 0u);
		Cx(Pm4::DB_STENCIL_CONTROL, 0u);
		Cx(Pm4::DB_Z_INFO, 0u);
		Cx(Pm4::DB_STENCIL_INFO, 0u);
		Cx(Pm4::DB_SHADER_CONTROL, 1u << 4u); // Z_ORDER early then late
		Cx(Pm4::DB_RENDER_OVERRIDE, 0u);
		Cx(Pm4::DB_RENDER_OVERRIDE2, 0u);
		Cx(Pm4::SPI_SHADER_POS_FORMAT, 4u);
		Cx(Pm4::SPI_SHADER_Z_FORMAT, 0u);
		Cx(Pm4::SPI_SHADER_COL_FORMAT, 0x99999999u); // 32_ABGR
		Cx(Pm4::SPI_VS_OUT_CONFIG, 0u);
		Cx(Pm4::SPI_PS_INPUT_ENA, 2u); // persp centre
		Cx(Pm4::SPI_PS_INPUT_ADDR, 2u);
		Cx(Pm4::SPI_PS_IN_CONTROL, 1u);
		Cx(Pm4::SPI_PS_INPUT_CNTL_0, 0u);
		Cx(Pm4::SPI_BARYC_CNTL, 0u);
		Cx(Pm4::VGT_SHADER_STAGES_EN, 0x2000u | (2u << 3u)); // PRIMGEN_EN, ES = real
		Cx(Pm4::VGT_GS_OUT_PRIM_TYPE, 2u);
		Cx(Pm4::VGT_GS_MAX_VERT_OUT, 3u);
		Cx(Pm4::GE_NGG_SUBGRP_CNTL, 1u);
		Cx(Pm4::GE_MAX_OUTPUT_PER_SUBGROUP, 0x40u);
		Uc(Pm4::GE_CNTL, 0x80u | (0x80u << 9u));
		Uc(Pm4::GE_INDX_OFFSET, 0u);
		Uc(Pm4::VGT_PRIMITIVE_TYPE, 4u); // triangle list
		w.insert(w.end(), {0xc0002f00u, 1u});
	}

	// Viewport and scissor over w x h; y_up: PS5/D3D direction (NDC +1 = row 0).
	void Viewport(float w_, float h_, bool y_up = true, float znear = 0.0f, float zfar = 1.0f) {
		Cx(Pm4::PA_CL_VPORT_XSCALE, w_ * 0.5f);
		Cx(Pm4::PA_CL_VPORT_XOFFSET, w_ * 0.5f);
		Cx(Pm4::PA_CL_VPORT_YSCALE, (y_up ? -0.5f : 0.5f) * h_);
		Cx(Pm4::PA_CL_VPORT_YOFFSET, h_ * 0.5f);
		Cx(Pm4::PA_CL_VPORT_ZSCALE, zfar - znear);
		Cx(Pm4::PA_CL_VPORT_ZOFFSET, znear);
		Cx(Pm4::PA_SC_VPORT_ZMIN_0, 0.0f);
		Cx(Pm4::PA_SC_VPORT_ZMAX_0, 1.0f);
		Scissor(0, 0, static_cast<uint32_t>(w_), static_cast<uint32_t>(h_));
	}
	void Scissor(uint32_t x, uint32_t y, uint32_t w_, uint32_t h_) {
		Cx(Pm4::PA_SC_VPORT_SCISSOR_0_TL, 0x80000000u | x | (y << 16u));
		Cx(Pm4::PA_SC_VPORT_SCISSOR_0_BR, (x + w_) | ((y + h_) << 16u));
	}

	struct Target {
		uint64_t address = 0;
		uint32_t w = 0, h = 0;
		uint32_t layout = 10, type = 0, swap = 0; // ChannelLayout, ChannelType, ChannelOrder
		uint32_t format = F8888_UNORM;            // the T# of the same bytes
		uint32_t tile   = 0x1b;                   // render target
		uint32_t bpe    = 4;
	};
	void Color(uint32_t slot, const Target& t, uint32_t info_extra = 0) {
		const uint32_t o = slot * 15u;
		Cx(Pm4::CB_COLOR0_BASE + o, static_cast<uint32_t>(t.address >> 8u));
		Cx(Pm4::CB_COLOR0_BASE_EXT + slot, static_cast<uint32_t>((t.address >> 40u) & 0xffu));
		Cx(Pm4::CB_COLOR0_VIEW + o, 0u);
		Cx(Pm4::CB_COLOR0_INFO + o, (t.layout << 2u) | (t.type << 8u) | (t.swap << 11u) | info_extra);
		Cx(Pm4::CB_COLOR0_ATTRIB + o, 0u);
		Cx(Pm4::CB_COLOR0_DCC_CONTROL + o, 0u);
		Cx(Pm4::CB_COLOR0_ATTRIB2 + slot, (t.h - 1u) | ((t.w - 1u) << 14u));
		Cx(Pm4::CB_COLOR0_ATTRIB3 + slot, (t.tile << 14u) | (1u << 24u));
	}
	// Z32 float depth, no HTILE. func: 0 never, 1 less, 2 equal, 3 less-equal, 4 greater, 6 greater-equal, 7 always.
	void Depth(uint64_t address, uint32_t w_, uint32_t h_, uint32_t func, bool write, bool clear = false, float value = 0) {
		Cx(Pm4::DB_Z_INFO, 3u | (0x18u << 4u));
		Cx(Pm4::DB_Z_READ_BASE, static_cast<uint32_t>(address >> 8u));
		Cx(Pm4::DB_Z_READ_BASE_HI, static_cast<uint32_t>((address >> 40u) & 0xffu));
		Cx(Pm4::DB_Z_WRITE_BASE, static_cast<uint32_t>(address >> 8u));
		Cx(Pm4::DB_Z_WRITE_BASE_HI, static_cast<uint32_t>((address >> 40u) & 0xffu));
		Cx(Pm4::DB_DEPTH_SIZE_XY, (w_ - 1u) | ((h_ - 1u) << 16u));
		Cx(Pm4::DB_DEPTH_VIEW, 0u);
		Cx(Pm4::DB_DEPTH_CLEAR, value);
		Cx(Pm4::DB_RENDER_CONTROL, clear ? 1u : 0u);
		Cx(Pm4::DB_DEPTH_CONTROL, (1u << 1u) | (write ? 1u << 2u : 0u) | (func << 4u));
	}

	void Vs(uint64_t code, const std::vector<uint32_t>& user) {
		Sh(Pm4::SPI_SHADER_PGM_LO_ES, static_cast<uint32_t>(code >> 8u));
		Sh(Pm4::SPI_SHADER_PGM_HI_ES, static_cast<uint32_t>((code >> 40u) & 0xffu));
		Sh(Pm4::SPI_SHADER_PGM_LO_GS, static_cast<uint32_t>(code >> 8u));
		Sh(Pm4::SPI_SHADER_PGM_HI_GS, static_cast<uint32_t>((code >> 40u) & 0xffu));
		Sh(Pm4::SPI_SHADER_PGM_RSRC1_GS, 3u | (0xc0u << 12u) | (1u << 21u));
		Sh(Pm4::SPI_SHADER_PGM_RSRC2_GS, static_cast<uint32_t>(user.size()) << 1u);
		UserData(Pm4::SPI_SHADER_USER_DATA_GS_0, user);
	}
	// The last vertex shader as a native NGG program: lds dwords (multiple of 128), a subgroup's primitives and vertices.
	void Ngg(uint32_t user_count, uint32_t lds_dwords, uint32_t primitives, uint32_t vertices) {
		Sh(Pm4::SPI_SHADER_PGM_RSRC2_GS, (user_count << 1u) | ((lds_dwords / 128u) << 19u));
		Cx(Pm4::GE_MAX_OUTPUT_PER_SUBGROUP, vertices);
		Cx(Pm4::VGT_GS_MAX_VERT_OUT, 3u);
		Uc(Pm4::GE_CNTL, primitives | (vertices << 9u));
	}
	void Ps(uint64_t code, const std::vector<uint32_t>& user) {
		Sh(Pm4::SPI_SHADER_PGM_LO_PS, static_cast<uint32_t>(code >> 8u));
		Sh(Pm4::SPI_SHADER_PGM_HI_PS, static_cast<uint32_t>((code >> 40u) & 0xffu));
		Sh(Pm4::SPI_SHADER_PGM_RSRC1_PS, 3u | (0xc0u << 12u) | (1u << 21u));
		Sh(Pm4::SPI_SHADER_PGM_RSRC2_PS, static_cast<uint32_t>(user.size()) << 1u);
		UserData(Pm4::SPI_SHADER_USER_DATA_PS_0, user);
	}
	void Cs(uint64_t code, const std::vector<uint32_t>& user, uint32_t x, uint32_t y, uint32_t z, uint32_t groups) {
		Sh(Pm4::COMPUTE_PGM_LO, static_cast<uint32_t>(code >> 8u));
		Sh(Pm4::COMPUTE_PGM_HI, static_cast<uint32_t>((code >> 40u) & 0xffu));
		Sh(Pm4::COMPUTE_PGM_RSRC1, 3u | (0xc0u << 12u) | (1u << 21u));
		// groups: how many of the group ids (x, y, z) the program receives; thread ids x, y (z).
		Sh(Pm4::COMPUTE_PGM_RSRC2, (static_cast<uint32_t>(user.size()) << 1u) | (((1u << groups) - 1u) << 7u) | (1u << 11u));
		Sh(Pm4::COMPUTE_NUM_THREAD_X, x);
		Sh(Pm4::COMPUTE_NUM_THREAD_Y, y);
		Sh(Pm4::COMPUTE_NUM_THREAD_Z, z);
		UserData(Pm4::COMPUTE_USER_DATA_0, user);
	}
	void Dispatch(uint32_t x, uint32_t y, uint32_t z) { Packet(Pm4::IT_DISPATCH_DIRECT, {x, y, z, 1u}); }
	void DrawAuto(uint32_t n) { Packet(Pm4::IT_DRAW_INDEX_AUTO, {n, 2u}); }
	void Instances(uint32_t n) { w.insert(w.end(), {0xc0002f00u, n}); }
	// index_type 0: 16 bit, 1: 32 bit.
	void DrawIndexed(uint64_t indices, uint32_t n, uint32_t index_type) {
		w.insert(w.end(), {0xc0002a00u, index_type});
		Packet(Pm4::IT_DRAW_INDEX_2, {n, static_cast<uint32_t>(indices), static_cast<uint32_t>(indices >> 32u), n, 0u});
	}
	void IndexBase(uint64_t indices, uint32_t count, uint32_t index_type) {
		w.insert(w.end(), {0xc0002a00u, index_type});
		Packet(Pm4::IT_INDEX_BASE, {static_cast<uint32_t>(indices), static_cast<uint32_t>(indices >> 32u)});
		Packet(Pm4::IT_INDEX_BUFFER_SIZE, {count});
	}
	void DrawIndexOffset(uint32_t offset, uint32_t n, uint32_t max) { Packet(Pm4::IT_DRAW_INDEX_OFFSET_2, {max, offset, n, 0u}); }
	// The record at args (a multiple of 8) + offset; vertex/instance offsets go to the GS user SGPRs vtx and inst (-1: none).
	void DrawIndirect(uint64_t args, bool indexed, int vtx = -1, int inst = -1, uint32_t offset = 0) {
		Packet(Pm4::IT_SET_BASE, {1u, static_cast<uint32_t>(args), static_cast<uint32_t>(args >> 32u)});
		const uint32_t nop = Pm4::SH_NOP, base = Pm4::SPI_SHADER_USER_DATA_GS_0;
		Packet(indexed ? Pm4::IT_DRAW_INDEX_INDIRECT : Pm4::IT_DRAW_INDIRECT,
		       {offset, vtx < 0 ? nop : base + static_cast<uint32_t>(vtx), inst < 0 ? nop : base + static_cast<uint32_t>(inst),
		        indexed ? 0u : 2u});
	}
	void DispatchIndirect(uint64_t args) {
		Packet(Pm4::IT_SET_BASE, {1u, static_cast<uint32_t>(args), static_cast<uint32_t>(args >> 32u)}, 2u);
		Packet(Pm4::IT_DISPATCH_INDIRECT, {0u, 1u});
	}
	// A guest sync point: CB/DB write back, all shader stages idle, caches invalidated.
	void Barrier() {
		Packet(Pm4::IT_EVENT_WRITE, {0x16u});
		Packet(Pm4::IT_EVENT_WRITE, {0x10u | (4u << 8u)});
		Packet(Pm4::IT_EVENT_WRITE, {0x07u | (4u << 8u)});
		Packet(Pm4::IT_ACQUIRE_MEM, {0u, 0xffffffffu, 0xffu, 0u, 0u, 10u, 0x3f0u});
	}
	void Label(uint64_t address, uint32_t value) {
		Packet(0x49u, {0x14u | (5u << 8u) | (0x3f0u << 12u), 1u << 29u, static_cast<uint32_t>(address),
		               static_cast<uint32_t>(address >> 32u), value, 0u, 0u});
	}
	void WriteData(uint64_t address, std::initializer_list<uint32_t> v) {
		w.push_back(0xc0000000u | ((2u + static_cast<uint32_t>(v.size())) << 16u) | (Pm4::IT_WRITE_DATA << 8u));
		w.insert(w.end(), {(2u << 8u) | (1u << 20u), static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32u)});
		w.insert(w.end(), v);
	}
	void Dma(uint32_t control, uint64_t src, uint64_t dst, uint32_t bytes) {
		Packet(Pm4::IT_DMA_DATA, {control, static_cast<uint32_t>(src), static_cast<uint32_t>(src >> 32u),
		                          static_cast<uint32_t>(dst), static_cast<uint32_t>(dst >> 32u), bytes});
	}
	// src_sel 2 = data, 0 = memory address; dst_sel 0 = memory. CP_SYNC.
	void DmaFill(uint64_t dst, uint32_t value, uint32_t bytes) { Dma((2u << 29u) | (1u << 31u), value, dst, bytes); }
	void DmaCopy(uint64_t dst, uint64_t src, uint32_t bytes) { Dma(1u << 31u, src, dst, bytes); }
};

inline std::vector<uint32_t> Words(std::initializer_list<std::vector<uint32_t>> parts) {
	std::vector<uint32_t> out;
	for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
	return out;
}
inline std::vector<uint32_t> W(const V4& v) { return {v.w, v.w + 4}; }
inline std::vector<uint32_t> W(const S4& v) { return {v.w, v.w + 4}; }
inline std::vector<uint32_t> W(const T8& v) { return {v.w, v.w + 8}; }
inline std::vector<uint32_t> W(std::initializer_list<float> v) {
	std::vector<uint32_t> out;
	for (float f : v) out.push_back(std::bit_cast<uint32_t>(f));
	return out;
}

} // namespace Conf
