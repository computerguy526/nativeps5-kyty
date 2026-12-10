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
// Sampled before (empty memory) and after the write; gives the second image back.
inline Image Blocks(uint32_t size, uint32_t format, uint32_t uint_format, const std::vector<uint32_t>& block, const char* record) {
	const uint64_t a = Alloc(8u << 20u, 65536);
	Cmd            c, d;
	(void)Render(c, BlockTexture(a, size, format), record);
	WriteBlocks(d, a, size, uint_format, block);
	return Render(d, BlockTexture(a, size, format), record);
}

} // namespace Conf
