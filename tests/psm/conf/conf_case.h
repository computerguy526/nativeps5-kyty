// psmetal conformance: shared helpers of the cases (targets, readback of a target through a compute copy, checks).
#pragma once
#include "psm_test.h"
#include "conf/conf_pm4.h"
#include "conf/conf_shaders.h"

#include <iterator>
#include <string>

namespace Conf {

#define CONF_START()                                                                               \
	do {                                                                                           \
		if (!Start()) {                                                                            \
			PsmTest::Skipped() = true;                                                             \
			return;                                                                                \
		}                                                                                          \
	} while (0)

#define CONF_CS(name) ::Conf::Shader(0, ::Conf::Sh::name, std::size(::Conf::Sh::name))
#define CONF_PS(name) ::Conf::Shader(1, ::Conf::Sh::name, std::size(::Conf::Sh::name))
#define CONF_VS(name) ::Conf::Shader(2, ::Conf::Sh::name, std::size(::Conf::Sh::name))

struct V4f {
	float v[4];
};

struct Image {
	uint32_t           w = 0, h = 0;
	std::vector<float> px;
	[[nodiscard]] const float* At(uint32_t x, uint32_t y) const { return &px[(size_t {y} * w + x) * 4u]; }
};

struct Format {
	uint32_t layout, type, swap, format, bpe;
};
inline constexpr Format Rgba8 {10, 0, 0, F8888_UNORM, 4};
inline constexpr Format Rgba16F {12, 7, 0, F16x4_FLOAT, 8};

inline Cmd::Target NewTarget(uint32_t w, uint32_t h, Format f = Rgba8) {
	Cmd::Target t;
	t.w = w, t.h = h;
	t.layout = f.layout, t.type = f.type, t.swap = f.swap, t.format = f.format, t.bpe = f.bpe;
	// 64 KiB blocks: 128x128 (4 bytes), 128x64 (8 bytes).
	const uint64_t pw = (w + 127u) & ~127u, ph = (h + 127u) & ~127u;
	t.address = Alloc(pw * ph * f.bpe, 65536);
	return t;
}

// Appends: wait for the draws, copy `t` to a float buffer with a compute shader. Returns the buffer.
inline uint64_t CopyOut(Cmd& c, const Cmd::Target& t, uint32_t dst_sel = 0xfacu) {
	const uint64_t dst = Alloc(uint64_t {t.w} * t.h * 16u, 256);
	c.Barrier();
	c.Cs(CONF_CS(cs_image_to_buffer),
	     Words({W(TextureSharp(t.address, t.w, t.h, t.format, t.tile, dst_sel)),
	            W(BufferSharp(dst, 16, t.w * t.h, F32x4_FLOAT)),
	            {t.w}}),
	     8, 8, 1, 2);
	c.Dispatch((t.w + 7u) / 8u, (t.h + 7u) / 8u, 1);
	return dst;
}
// After the submit completed: the copied bytes.
inline Image Fetch(uint64_t buffer, uint32_t w, uint32_t h, const char* record = nullptr) {
	Image          img {w, h, std::vector<float>(size_t {w} * h * 4u)};
	const uint64_t bytes = uint64_t {w} * h * 16u;
	CpuReads(buffer, bytes);
	std::memcpy(img.px.data(), Host(buffer), bytes);
	if (record != nullptr) Record(record, img.px.data(), bytes);
	return img;
}
// The whole thing: adds the copy, submits, waits, fetches.
inline Image Render(Cmd& c, const Cmd::Target& t, const char* record) {
	const uint64_t buffer = CopyOut(c, t);
	PsmTest::Checks()++;
	if (!SubmitAndWait(c.w)) PsmTest::Fail(record, 0, "no completion label in 5 s");
	return Fetch(buffer, t.w, t.h, record);
}

inline std::string PixelText(const float* p) {
	char b[96];
	std::snprintf(b, sizeof b, "(%.4f %.4f %.4f %.4f)", p[0], p[1], p[2], p[3]);
	return b;
}
inline bool NearPixel(const float* p, V4f e, float eps) {
	for (int i = 0; i < 4; i++) {
		if (!(std::fabs(p[i] - e.v[i]) <= eps)) return false;
	}
	return true;
}
inline void ExpectAt(const char* file, int line, const Image& img, uint32_t x, uint32_t y, V4f e, float eps = 0.003f) {
	PsmTest::Checks()++;
	const float* p = img.At(x, y);
	if (NearPixel(p, e, eps)) return;
	char b[256];
	std::snprintf(b, sizeof b, "pixel (%u,%u) is %s, expected %s", x, y, PixelText(p).c_str(), PixelText(e.v).c_str());
	PsmTest::Fail(file, line, b);
}
// Every pixel of [x0,x1) x [y0,y1); reports the first wrong one and how many are.
inline void ExpectRect(const char* file, int line, const Image& img, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                       V4f e, float eps = 0.003f) {
	PsmTest::Checks()++;
	uint32_t bad = 0, bx = 0, by = 0;
	for (uint32_t y = y0; y < y1; y++) {
		for (uint32_t x = x0; x < x1; x++) {
			if (!NearPixel(img.At(x, y), e, eps)) {
				if (bad++ == 0) bx = x, by = y;
			}
		}
	}
	if (bad == 0) return;
	char b[256];
	std::snprintf(b, sizeof b, "%u of %u pixels wrong, first (%u,%u) is %s, expected %s", bad, (x1 - x0) * (y1 - y0), bx,
	              by, PixelText(img.At(bx, by)).c_str(), PixelText(e.v).c_str());
	PsmTest::Fail(file, line, b);
}
#define EXPECT_PX(img, x, y, ...) ::Conf::ExpectAt(__FILE__, __LINE__, img, x, y, ::Conf::V4f __VA_ARGS__)
#define EXPECT_RECT(img, x0, y0, x1, y1, ...)                                                      \
	::Conf::ExpectRect(__FILE__, __LINE__, img, x0, y0, x1, y1, ::Conf::V4f __VA_ARGS__)
#define EXPECT_ALL(img, ...)                                                                       \
	do {                                                                                           \
		const ::Conf::Image& conf_img = (img);                                                     \
		::Conf::ExpectRect(__FILE__, __LINE__, conf_img, 0, 0, conf_img.w, conf_img.h,             \
		                   ::Conf::V4f __VA_ARGS__);                                               \
	} while (0)

// A full-target draw of one colour.
inline void Fill(Cmd& c, V4f colour, float z = 0.0f) {
	c.Vs(CONF_VS(vs_full), W({z}));
	c.Ps(CONF_PS(ps_color), W({colour.v[0], colour.v[1], colour.v[2], colour.v[3]}));
	c.DrawAuto(3);
}

// CONF_BUSY=<n>: everything that is waited for comes behind n slow dispatches of another submission. A case alone finds
// an idle GPU, where the library does much on the CPU and at once; in a game the GPU is a frame or more behind.
inline const bool g_busy_work = [] {
	if (std::getenv("CONF_BUSY") == nullptr) return false;
	BusyWork = [] {
		static const uint64_t slow = Alloc(4096 * 64 * 4, 65536);
		Cmd                   c;
		c.Cs(CONF_CS(cs_loop), W(BufferSharp(slow, 4, 4096 * 64, F32_UINT)), 64, 1, 1, 1);
		for (int i = std::atoi(std::getenv("CONF_BUSY")); i > 0; i--) c.Dispatch(4096, 1, 1);
		return c.w;
	};
	return true;
}();

struct Vertex {
	float pos[4];
	float attr[4];
};
inline uint64_t Vertices(std::initializer_list<Vertex> v) { return Upload(v.begin(), v.size() * sizeof(Vertex), 256); }
inline std::vector<uint32_t> VertexSharp(uint64_t a, uint32_t n, float step = 0.0f) {
	return Words({W(BufferSharp(a, 32, n, F32x4_FLOAT)), W({step})});
}
// Two triangles (a list) covering the NDC rectangle; attr = uv (0,0 at left/top).
inline uint64_t Quad(float x0, float y0, float x1, float y1, float z = 0.0f) {
	const Vertex a {{x0, y1, z, 1}, {0, 0, 0, 1}}, b {{x1, y1, z, 1}, {1, 0, 0, 1}}, d {{x0, y0, z, 1}, {0, 1, 0, 1}},
	    e {{x1, y0, z, 1}, {1, 1, 0, 1}};
	return Vertices({a, b, d, d, b, e});
}

// One colour target bound, full viewport.
inline Cmd Begin(const Cmd::Target& t) {
	Cmd c;
	c.DrawDefaults();
	c.Color(0, t);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	c.Viewport(static_cast<float>(t.w), static_cast<float>(t.h));
	return c;
}

} // namespace Conf
