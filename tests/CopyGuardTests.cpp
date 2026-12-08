// KYTY_COPY_GUARD (renderer/copyGuardLogic.h, pure): bounds rules of transfer regions. Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/CopyGuardTests.cpp -o /tmp/cgt && /tmp/cgt
// CMake target: copy_guard_tests. SYNTHETIC values only (sizes shaped like the Metal validation reports of a Rayman RT
// run, no game data).
#include "graphics/host_gpu/renderer/copyGuardLogic.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

using namespace Libs::Graphics::CopyGuardLogic;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

static Image Rgba8(uint32_t w, uint32_t h, uint32_t levels = 1, uint32_t layers = 1) {
	Image i;
	i.width = w, i.height = h, i.levels = levels, i.layers = layers;
	i.block_bytes = 4;
	return i;
}
static Region Full(uint32_t w, uint32_t h, uint32_t aspect = AspectColor) {
	Region r;
	r.aspect_bits = aspect;
	r.w = w, r.h = h, r.d = 1;
	return r;
}

int main() {
	// 1. The reported shape: 1,762,560 bytes of texels into a 131,072-byte buffer -> buffer overrun; the same into a
	//    buffer that holds them exactly -> fine; one byte short -> overrun.
	{
		const auto img = Rgba8(816, 540);
		const auto r   = Full(816, 540);
		CHECK(BufferEnd(r, img) == 1762560u);
		CHECK(CheckBufferImage(r, 131072, img) == Violation::BufferOverrun);
		CHECK(CheckBufferImage(r, 1762560, img) == Violation::None);
		CHECK(CheckBufferImage(r, 1762559, img) == Violation::BufferOverrun);
		CHECK(CheckBufferImage(r, 0, img) == Violation::None); // unknown buffer: image side only
		Region off = r;
		off.buffer_offset = 4;
		CHECK(CheckBufferImage(off, 1762560, img) == Violation::BufferOverrun);
		CHECK(CheckBufferImage(off, 1762564, img) == Violation::None);
	}
	// 2. Row length / image height: rows of 1024 texels, 2 rows of 800 -> (1024 + 800) * 4.
	{
		const auto img = Rgba8(1024, 64);
		Region     r   = Full(800, 2);
		r.row_length   = 1024;
		CHECK(BufferEnd(r, img) == (1024u + 800u) * 4u);
		CHECK(CheckBufferImage(r, 7296, img) == Violation::None);
		CHECK(CheckBufferImage(r, 7295, img) == Violation::BufferOverrun);
		// Two layers of 4 rows with image height 8: ((1 * 8) + 3) * 16 + 16 blocks of 4 bytes.
		const auto arr = Rgba8(16, 16, 1, 2);
		Region     a   = Full(16, 4);
		a.layer_count  = 2;
		a.image_height = 8;
		CHECK(BufferEnd(a, arr) == (((1u * 8u) + 3u) * 16u + 16u) * 4u);
		CHECK(CheckBufferImage(a, 768, arr) == Violation::None);
		a.layer_count = 3; // more layers than the image has
		CHECK(CheckBufferImage(a, 0, arr) == Violation::ImageOutside);
	}
	// 3. Block-compressed small mips (BC 4x4 blocks of 16 bytes): a 4x4 extent into a 2x2 level leaves the level;
	//    the 2x2 extent is right and takes one block; the clamp (fix mode) turns the first into the second.
	{
		Image bc;
		bc.width = 64, bc.height = 64, bc.levels = 7, bc.block_w = 4, bc.block_h = 4, bc.block_bytes = 16;
		Region r = Full(4, 4);
		r.level  = 5; // 64 >> 5 = 2
		CHECK(LevelSize(64, 5) == 2u && LevelSize(64, 9) == 1u && LevelSize(64, 40) == 1u);
		CHECK(CheckBufferImage(r, 0, bc) == Violation::ImageOutside);
		Region ok = Full(2, 2);
		ok.level  = 5;
		CHECK(CheckBufferImage(ok, 16, bc) == Violation::None);
		CHECK(BufferEnd(ok, bc) == 16u && BufferEnd(r, bc) == 16u); // same buffer bytes before and after the clamp
		Region c = r;
		CHECK(ClampToLevel(c, 16, bc) && c.w == 2u && c.h == 2u && c.d == 1u);
		CHECK(CheckBufferImage(c, 16, bc) == Violation::None);
		// Not clampable: the offset is outside the level, or the buffer is short even after the clamp.
		Region far = r;
		far.x      = 2;
		CHECK(!ClampToLevel(far, 16, bc) && far.w == 4u);
		Region shortbuf = r;
		CHECK(!ClampToLevel(shortbuf, 15, bc) && shortbuf.w == 4u);
		// A valid region is not touched by the clamp.
		Region valid = ok;
		CHECK(!ClampToLevel(valid, 16, bc) && valid.w == 2u);
		// Level past the chain / bad level.
		Region lv = ok;
		lv.level  = 7;
		CHECK(CheckBufferImage(lv, 0, bc) == Violation::ImageOutside);
	}
	// 4. Depth + stencil formats: exactly one aspect per region (Vulkan); depth = 4 bytes, stencil = 1 byte.
	{
		Image ds;
		ds.width = 64, ds.height = 32, ds.depth_stencil = true;
		Region both = Full(64, 32, AspectDepth | AspectStencil);
		CHECK(CheckBufferImage(both, 0, ds) == Violation::AspectMask);
		Image depth = ds;
		depth.block_bytes = 4;
		Region d          = Full(64, 32, AspectDepth);
		CHECK(CheckBufferImage(d, 64u * 32u * 4u, depth) == Violation::None);
		CHECK(CheckBufferImage(d, 64u * 32u * 4u - 1u, depth) == Violation::BufferOverrun);
		Image stencil = ds;
		stencil.block_bytes = 1;
		Region s            = Full(64, 32, AspectStencil);
		CHECK(CheckBufferImage(s, 64u * 32u, stencil) == Violation::None);
		// No aspect at all is wrong for any format; colour aspect on a colour image is fine.
		CHECK(CheckBufferImage(Full(8, 8, 0), 0, Rgba8(8, 8)) == Violation::AspectMask);
		CHECK(CheckBufferImage(Full(8, 8, AspectColor), 256, Rgba8(8, 8)) == Violation::None);
	}
	// 5. Negative offsets, offset + extent past the level, empty extents.
	{
		const auto img = Rgba8(32, 32);
		Region     r   = Full(8, 8);
		r.x            = -1;
		CHECK(CheckBufferImage(r, 0, img) == Violation::ImageOutside);
		r.x = 25;
		CHECK(CheckBufferImage(r, 0, img) == Violation::ImageOutside);
		r.x = 24;
		CHECK(CheckBufferImage(r, 256, img) == Violation::None);
		Region e = Full(0, 8);
		CHECK(BufferEnd(e, img) == 0u && CheckBufferImage(e, 1, img) == Violation::None);
		Image unknown = img;
		unknown.block_bytes = 0; // block size unknown: no buffer check
		CHECK(CheckBufferImage(Full(32, 32), 1, unknown) == Violation::None);
	}
	// 6. Buffer copies: the reported read-back (1,762,560 bytes out of 131,072) and its mirror.
	{
		CHECK(CheckBufferCopy(0, 0, 1762560, 131072, 4u << 20) == Violation::SourceOverrun);
		CHECK(CheckBufferCopy(0, 0, 1762560, 4u << 20, 131072) == Violation::TargetOverrun);
		CHECK(CheckBufferCopy(0, 0, 131072, 131072, 131072) == Violation::None);
		CHECK(CheckBufferCopy(1, 0, 131072, 131072, 131072) == Violation::SourceOverrun);
		CHECK(CheckBufferCopy(0, 1, 131072, 131072, 131072) == Violation::TargetOverrun);
		CHECK(CheckBufferCopy(200000, 0, 1, 131072, 0) == Violation::SourceOverrun);           // offset past the end
		CHECK(CheckBufferCopy(8, 0, UINT64_MAX - 4, 131072, 0) == Violation::SourceOverrun); // no wrap-around
		CHECK(CheckBufferCopy(0, 0, 1762560, 0, 0) == Violation::None);                        // both unknown
	}
	// 7. Names.
	{
		CHECK(std::strcmp(ViolationName(Violation::BufferOverrun), "buffer-overrun") == 0);
		CHECK(std::strcmp(ViolationName(Violation::AspectMask), "aspect-mask") == 0);
		CHECK(std::strcmp(ViolationName(Violation::Count), "?") == 0);
	}
	std::printf("CopyGuardTests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
