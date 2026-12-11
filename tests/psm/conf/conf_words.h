// psmetal conformance: the streams conf_words_test.mm (words on) and conf_words_off_test.mm (off) share.
#pragma once
#include "conf/conf_case.h"

namespace Conf {

inline void CopyWords(Cmd& c, uint64_t src, uint64_t dst, uint32_t n) {
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(src, 4, n, F32_UINT)), W(BufferSharp(dst, 4, n, F32_UINT)), {0u}}), 64, 1, 1, 1);
	c.Dispatch((n + 63) / 64, 1, 1);
}

// The memory of a 64x32 target in words: one 64 KiB block.
inline constexpr uint32_t SurfaceWords = 65536 / 4;

// Draws a 64x32 image (left half green, right half orange), copies its memory word by word over another image's and
// gives that one back.
inline Image CopyDrawn(Format f, const char* record) {
	const auto a = NewTarget(64, 32, f), b = NewTarget(64, 32, f);
	Cmd        c = Begin(a);
	Fill(c, {{1, 0.5f, 0, 1}});
	c.Viewport(32, 32);
	Fill(c, {{0, 1, 0, 1}});
	c.Barrier();
	CopyWords(c, a.address, b.address, SurfaceWords);
	return Render(c, b, record);
}

// The words of a 32-bit uint image, through cs_uint_image_to_buffer.
inline uint64_t UintOut(Cmd& c, uint64_t image, uint32_t w, uint32_t h, uint32_t tile) {
	const uint64_t out = Alloc(uint64_t {w} * h * 4u, 256);
	c.Barrier();
	c.Cs(CONF_CS(cs_uint_image_to_buffer), Words({W(TextureSharp(image, w, h, F32_UINT, tile)), W(BufferSharp(out, 4, w * h, F32_UINT)), {w}}), 8, 8, 1, 2);
	c.Dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1);
	return out;
}

// Draws to `t` from here on.
inline void Draw(Cmd& c, const Cmd::Target& t) {
	c.DrawDefaults();
	c.Color(0, t);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	c.Viewport(static_cast<float>(t.w), static_cast<float>(t.h));
}

// A square block-compressed texture of `size` texels.
inline Cmd::Target BlockTexture(uint64_t a, uint32_t size, uint32_t format) {
	Cmd::Target t;
	t.address = a, t.w = size, t.h = size, t.format = format, t.tile = 0x09;
	return t;
}
// Every block of it gets these words, through a storage image of one texel a block.
inline void WriteBlocks(Cmd& c, uint64_t a, uint32_t size, uint32_t uint_format, const std::vector<uint32_t>& block) {
	c.Cs(CONF_CS(cs_image_fill), Words({W(TextureSharp(a, size / 4, size / 4, uint_format, 0x09)), block}), 8, 8, 1, 2);
	c.Dispatch(size / 32, size / 32, 1);
	c.Barrier();
}
// cs_table_copy   s[0:1] address of a pointer, s[4:7] V# dst (stride 4), s8 group id (64 threads): dst[i] = pointer[i]
//   s_load_dwordx2 s[10:11], s[0:1], 0 ; s_lshl_b32 s12, s8, 6 ; v_add_nc_u32 v0, s12, v0 ; v_lshlrev_b32 v1, 2, v0
//   global_load_dword v4, v1, s[10:11] ; buffer_store_dword v4, v0, s[4:7], 0 idxen ; s_endpgm
inline constexpr uint32_t cs_table_copy[] = {0xf4040280u, 0xfa000000u, 0x8f0c8608u, 0x4a00000cu, 0x34020082u, 0xdc308000u,
                                             0x040a0001u, 0xe0702000u, 0x80010400u, 0xbf810000u, 0xbf9f0000u, 0xbf9f0000u,
                                             0xbf9f0000u, 0xbf9f0000u};

// The sum of 64 words (1 each) at `at`, in memory mapped just now that no draw or dispatch was given yet, read by ONE
// dispatch through a pointer: one it loads from a table, or one in its user data. 0: the program did not see them.
inline uint32_t ReadThroughPointer(uint64_t at, bool from_table) {
	PSM_CHECK(MapExtra(at, 65536));
	for (uint32_t i = 0; i < 64; i++) static_cast<uint32_t*>(Extra(at))[i] = 1;
	CpuWrote(at, 256);
	const uint32_t              pointer[4] = {static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u), 0, 0};
	const uint64_t              out = Alloc(256, 256), table = Upload(pointer, sizeof pointer, 256);
	const auto                  dst = W(BufferSharp(out, 4, 64, F32_UINT));
	const std::vector<uint32_t> none {0u, 0u};
	Cmd                         c;
	if (from_table) {
		const std::vector<uint32_t> address {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u)};
		c.Cs(Shader(0, cs_table_copy, std::size(cs_table_copy)), Words({address, none, dst}), 64, 1, 1, 1);
	} else {
		c.Cs(CONF_CS(cs_global_copy), Words({{pointer[0], pointer[1]}, none, dst, {0u}}), 64, 1, 1, 1);
	}
	c.Dispatch(1, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, 256);
	uint32_t sum = 0;
	for (uint32_t i = 0; i < 64; i++) sum += HostAs<uint32_t>(out)[i];
	return sum;
}

// Two separate quads as ONE strip with a restart marker between them, through a mesh shader (NGG).
inline Image StripWithRestart(const char* record) {
	const auto t = NewTarget(80, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	std::vector<Vertex> v;
	for (const float x : {-0.4f, 0.6f}) {
		for (int i = 0; i < 4; i++) v.push_back({{x + (i & 1) * 0.2f, (i & 2) != 0 ? -1.0f : 1.0f, 0, 1}, {1, 1, 0, 1}});
	}
	v.resize(256, v[0]);
	v[255] = {{0.1f, 1, 0, 1}, {1, 1, 0, 1}}; // what the marker names, taken for an index
	const uint8_t idx[] = {0, 1, 2, 3, 0xff, 4, 5, 6, 7};
	const auto    user = VertexSharp(Upload(v.data(), v.size() * sizeof(Vertex)), static_cast<uint32_t>(v.size()));
	c.Uc(Pm4::VGT_PRIMITIVE_TYPE, 6u);
	c.Uc(Pm4::GE_MULTI_PRIM_IB_RESET_EN, 1u);
	c.Vs(CONF_VS(vs_ngg), user);
	c.Ngg(static_cast<uint32_t>(user.size()), 256, 16, 48);
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawIndexed(Upload(idx, sizeof idx), 9, 2); // 8-bit indices
	c.Uc(Pm4::GE_MULTI_PRIM_IB_RESET_EN, 0u);
	return Render(c, t, record);
}

// EVENT_WRITE_EOS, "store GDS": the counter a program left there goes to memory behind it; what is put there afterwards
// does not. Gives the value that arrived (0xdead: none).
inline uint32_t GdsAtEndOfPipe() {
	const uint64_t dst = Alloc(64, 256, 0);
	*HostAs<uint32_t>(dst) = 0xdeadu;
	CpuWrote(dst, 4);
	Cmd c;
	c.Dma((2u << 29u) | (1u << 20u) | (1u << 31u), 5, 0, 4); // GDS dword 0 = 5
	c.Cs(CONF_CS(cs_gds), {}, 64, 1, 1, 1);
	c.Dispatch(4, 1, 1); // + 256
	c.Barrier();
	c.w.insert(c.w.end(), {0xc0034802u, 0x2fu | (6u << 8u), static_cast<uint32_t>(dst), static_cast<uint32_t>(dst >> 32u) | (1u << 29u), 1u << 16u});
	c.Dma((2u << 29u) | (1u << 20u) | (1u << 31u), 9, 0, 4);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(dst, 4);
	return *HostAs<uint32_t>(dst);
}

// Sampled before (empty memory) and after the write; gives the second image back.
inline Image Blocks(uint32_t size, uint32_t format, uint32_t uint_format, const std::vector<uint32_t>& block, const char* record) {
	const uint64_t a = Alloc(8u << 20u, 65536);
	Cmd            c, d;
	(void)Render(c, BlockTexture(a, size, format), record);
	WriteBlocks(d, a, size, uint_format, block);
	return Render(d, BlockTexture(a, size, format), record);
}

} // namespace Conf
