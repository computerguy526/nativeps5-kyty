// psm-src: tests/psm/conf/conf_host.mm
// A whole frame as an engine draws it, many times over: shadow map, G-buffer (2 targets + reverse Z depth), a lighting
// compute pass (descriptors from a table in memory), a blended pass tested against the depth buffer, a half-size blur
// target, a HUD layer cleared through its memory and blended, and a composite into the display buffer. The CPU writes
// each frame's vertices and tables into a ring of three slots while the GPU still draws older frames. Every frame's
// picture is checked: a hazard, a stale binding or a lost clear shows up as a wrong frame.
#include "conf/conf_case.h"

#include <algorithm>
#include <utility>
using namespace Conf;

namespace {

constexpr uint32_t W_ = 320, H_ = 180;

struct FrameTargets {
	uint64_t    shadow = 0, depth = 0;
	Cmd::Target albedo, normal, hdr, half, hud, display;
};
FrameTargets NewTargets() {
	FrameTargets f;
	f.shadow  = Alloc(256 * 256 * 4, 65536);
	f.depth   = Alloc(384 * 256 * 4, 65536);
	f.albedo  = NewTarget(W_, H_);
	f.normal  = NewTarget(W_, H_, Rgba16F);
	f.hdr     = NewTarget(W_, H_, Rgba16F);
	f.half    = NewTarget(W_ / 2, H_ / 2, Rgba16F);
	f.hud     = NewTarget(W_, H_, Rgba16F);
	f.display = NewTarget(W_, H_);
	return f;
}
// The frame's object: its place and colour.
struct Look {
	uint32_t x0, x1; // pixels
	float    r, g, b;
};
Look LookOf(uint32_t frame) {
	const uint32_t x = 8 * (frame % 24);
	return {x, x + 64, static_cast<float>(frame % 5) / 4, static_cast<float>(frame % 7) / 6, static_cast<float>(frame % 3) / 2};
}
float NdcX(uint32_t px) { return 2.0f * static_cast<float>(px) / W_ - 1; }
float NdcY(uint32_t py) { return 1 - 2.0f * static_cast<float>(py) / H_; }

constexpr uint64_t SlotBytes = 65536;
struct SlotLayout {
	uint64_t vertices, light, composite; // guest addresses inside of the slot
};
SlotLayout WriteSlot(uint64_t slot, const FrameTargets& f, const Look& look) {
	SlotLayout  s {slot, slot + 4096, slot + 8192};
	const float x0 = NdcX(look.x0), x1 = NdcX(look.x1), y0 = NdcY(140), y1 = NdcY(40);
	const Vertex v[6] = {{{x0, y1, 0.6f, 1}, {}}, {{x1, y1, 0.6f, 1}, {}}, {{x0, y0, 0.6f, 1}, {}}, {{x0, y0, 0.6f, 1}, {}}, {{x1, y1, 0.6f, 1}, {}}, {{x1, y0, 0.6f, 1}, {}}};
	std::memcpy(Host(s.vertices), v, sizeof v);
	const auto light = Words({W(TextureSharp(f.albedo.address, W_, H_, f.albedo.format, f.albedo.tile)), W(TextureSharp(f.normal.address, W_, H_, f.normal.format, f.normal.tile)),
	                          W(TextureSharp(f.shadow, 256, 256, F32_FLOAT, 0x18)), W(TextureSharp(f.hdr.address, W_, H_, f.hdr.format, f.hdr.tile))});
	std::memcpy(Host(s.light), light.data(), light.size() * 4);
	const auto composite = Words({W(TextureSharp(f.hdr.address, W_, H_, f.hdr.format, f.hdr.tile)), W(TextureSharp(f.half.address, W_ / 2, H_ / 2, f.half.format, f.half.tile)),
	                              W(TextureSharp(f.hud.address, W_, H_, f.hud.format, f.hud.tile)), W(SamplerSharp(false)), W(SamplerSharp(true))});
	std::memcpy(Host(s.composite), composite.data(), composite.size() * 4);
	CpuWrote(slot, SlotBytes);
	return s;
}
std::vector<uint32_t> Pointer(uint64_t a) { return {static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32u)}; }

uint64_t g_quad = 0; // full screen, attr = uv

void Frame(Cmd& c, const FrameTargets& f, const SlotLayout& s, const Look& look) {
	if (g_quad == 0) g_quad = Quad(-1, -1, 1, 1);
	// The HUD layer starts at (0, 0, 0, 1): a fill of its memory.
	const uint32_t words = 384 * 256 * 2; // the surface with its padding: 3 x 4 blocks of 128 x 64 pixels
	c.Cs(CONF_CS(cs_fill_sdk), Words({W(BufferSharp(f.hud.address, 4, words, F32_UINT)), {0u, 0x3c000000u, 0u, 0x3c000000u, words}}), 64, 1, 1, 1);
	c.Dispatch(words / 64, 1, 1);
	// Shadow map: 0.3 in the left half, 1 elsewhere.
	c.DrawDefaults();
	c.Viewport(256, 256);
	c.Depth(f.shadow, 256, 256, 7, true, true, 1.0f);
	Fill(c, {{0, 0, 0, 0}}, 1.0f);
	c.Depth(f.shadow, 256, 256, 1, true);
	c.Scissor(0, 0, 128, 256);
	Fill(c, {{0, 0, 0, 0}}, 0.3f);
	// G-buffer.
	c.Viewport(W_, H_);
	c.Color(0, f.albedo);
	c.Color(1, f.normal);
	c.Cx(Pm4::CB_TARGET_MASK, 0xffu);
	c.Depth(f.depth, W_, H_, 7, true, true, 0.0f);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_mrt2), W({0.2f, 0.2f, 0.2f, 1, 0, 0, 1, 0}));
	c.DrawAuto(3);
	c.Depth(f.depth, W_, H_, 4, true); // greater
	c.Vs(CONF_VS(vs_pull), VertexSharp(s.vertices, 6));
	c.Ps(CONF_PS(ps_mrt2), W({look.r, look.g, look.b, 1, 0, 0, 0.5f, 0}));
	c.DrawAuto(6);
	c.Barrier();
	// Lighting.
	c.Cs(CONF_CS(cs_light), Pointer(s.light), 8, 8, 1, 2);
	c.Dispatch(W_ / 8, (H_ + 7) / 8, 1);
	c.Barrier();
	// Transparency over the background only (z 0.3 is behind the object's 0.6).
	c.DrawDefaults();
	c.Viewport(W_, H_);
	c.Color(0, f.hdr);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	c.Depth(f.depth, W_, H_, 4, false);
	c.Cx(Pm4::CB_BLEND0_CONTROL, 4u | (5u << 8u) | (1u << 30u));
	Fill(c, {{0, 0, 0.5f, 0.5f}}, 0.3f);
	c.Barrier();
	// Half size copy.
	c.DrawDefaults();
	c.Viewport(W_ / 2, H_ / 2);
	c.Color(0, f.half);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	c.Vs(CONF_VS(vs_pull), VertexSharp(g_quad, 6));
	c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(f.hdr.address, W_, H_, f.hdr.format, f.hdr.tile)), W(SamplerSharp(true))}));
	c.DrawAuto(6);
	c.Barrier();
	// HUD: an opaque bar over the top 20 rows, a half transparent one over the last 20.
	c.Viewport(W_, H_);
	c.Color(0, f.hud);
	c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (5u << 8u) | (0u << 16u) | (5u << 24u) | (1u << 29u) | (1u << 30u));
	c.Scissor(0, 0, W_, 20);
	Fill(c, {{0.5f, 0.5f, 0, 1}});
	c.Scissor(0, 160, W_, 20);
	Fill(c, {{0.25f, 0, 0, 0.5f}});
	c.Barrier();
	// Composite.
	c.DrawDefaults();
	c.Viewport(W_, H_);
	c.Color(0, f.display);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	c.Vs(CONF_VS(vs_pull), VertexSharp(g_quad, 6));
	c.Ps(CONF_PS(ps_composite), Pointer(s.composite));
	c.DrawAuto(6);
}

// What the composite must hold at a pixel (away from edges).
V4f Expected(const Look& look, uint32_t x, uint32_t y) {
	const bool  object = x >= look.x0 && x < look.x1 && y >= 40 && y < 140;
	const float shadow = x < W_ / 2 ? 0.3f : 1.0f, lift = object ? 0.05f : 0.1f;
	float       c[3] = {(object ? look.r : 0.2f) * shadow + lift, (object ? look.g : 0.2f) * shadow + lift, (object ? look.b : 0.2f) * shadow + lift};
	if (!object) c[0] *= 0.5f, c[1] *= 0.5f, c[2] = c[2] * 0.5f + 0.25f;
	for (auto& v : c) v *= 1.25f;
	if (y < 20) return {{0.5f, 0.5f, 0, 1}};
	if (y >= 160) c[0] = c[0] * 0.5f + 0.25f, c[1] *= 0.5f, c[2] *= 0.5f;
	for (auto& v : c) v = std::fmin(v, 1.0f);
	return {{c[0], c[1], c[2], 1}};
}
int WrongPixels(const Image& img, const Look& look, uint32_t frame) {
	int bad = 0;
	for (const uint32_t y : {6u, 30u, 60u, 90u, 130u, 150u, 170u}) {
		for (uint32_t x = 4; x < W_; x += 6) {
			const auto near = [&](uint32_t e) { return x + 3 > e && x < e + 3; };
			if (near(look.x0) || near(look.x1) || near(W_ / 2)) continue;
			const auto e = Expected(look, x, y);
			if (NearPixel(img.At(x, y), e, 0.01f)) continue;
			if (bad++ == 0) std::fprintf(stderr, "     frame %u pixel (%u,%u) is %s, expected %s\n", frame, x, y, PixelText(img.At(x, y)).c_str(), PixelText(e.v).c_str());
		}
	}
	return bad;
}

// One frame nobody looks at: the targets of the checked frames have been used before (a compute clear of memory that no
// target has used yet is a case of its own, clear_memory_rgba16f).
void WarmUp(const FrameTargets& f) {
	const auto look = LookOf(0);
	Cmd        c;
	Frame(c, f, WriteSlot(Alloc(SlotBytes, 65536), f, look), look);
	PSM_CHECK(SubmitAndWait(c.w));
}

} // namespace

PSM_TEST(frame_single) {
	CONF_START();
	const auto f    = NewTargets();
	const auto look = LookOf(3);
	WarmUp(f);
	for (uint32_t k = 0; k < 2; k++) {
		Cmd c;
		Frame(c, f, WriteSlot(Alloc(SlotBytes, 65536), f, look), look);
		const auto img = Render(c, f.display, "frame_single");
		PSM_EQ(WrongPixels(img, look, k), 0);
	}
}

// 90 frames, up to three under way at once.
PSM_TEST(frame_ring) {
	CONF_START();
	const auto            f = NewTargets();
	WarmUp(f);
	const uint64_t        ring = Alloc(SlotBytes * 3, 65536), label = Alloc(8, 8);
	constexpr uint32_t    Frames = 90;
	std::vector<uint64_t> out;
	for (uint32_t i = 0; i < 3; i++) out.push_back(Alloc(uint64_t {W_} * H_ * 16, 256));
	int  bad_frames = 0;
	const auto check = [&](uint32_t frame) {
		const auto img = Fetch(out[frame % 3], W_, H_, frame == Frames - 1 ? "frame_ring" : nullptr);
		if (WrongPixels(img, LookOf(frame), frame) != 0) bad_frames++;
	};
	for (uint32_t n = 0; n < Frames; n++) {
		if (n >= 3) {
			// Slot n % 3 and its output are free once frame n - 3 is done.
			bool done = false;
			for (int i = 0; i < 100000 && !done; i++) {
				done = *HostAs<volatile uint32_t>(label) >= n - 2;
				if (!done) usleep(50);
			}
			PSM_CHECK(done);
			if (!done) return;
			check(n - 3);
		}
		const auto look = LookOf(n);
		Cmd        c;
		Frame(c, f, WriteSlot(ring + (n % 3) * SlotBytes, f, look), look);
		c.Barrier();
		c.Cs(CONF_CS(cs_image_to_buffer), Words({W(TextureSharp(f.display.address, W_, H_, f.display.format, f.display.tile)), W(BufferSharp(out[n % 3], 16, W_ * H_, F32x4_FLOAT)), {W_}}), 8, 8, 1, 2);
		c.Dispatch(W_ / 8, (H_ + 7) / 8, 1);
		c.Label(label, n + 1);
		Submit(c.w);
	}
	PSM_CHECK(SubmitAndWait({}));
	for (uint32_t n = Frames - 3; n < Frames; n++) check(n);
	PSM_EQ(bad_frames, 0);
}

// The same frame cut into many small submits (one per pass would be usual), with labels in between.
PSM_TEST(frame_split_submits) {
	CONF_START();
	const auto f = NewTargets();
	WarmUp(f);
	int        bad = 0;
	for (uint32_t n = 0; n < 12; n++) {
		const auto look = LookOf(n * 5);
		Cmd        c;
		Frame(c, f, WriteSlot(Alloc(SlotBytes, 65536), f, look), look);
		// Cut at the sync points: every EVENT_WRITE 0x16 starts a new submit.
		std::vector<uint32_t> part;
		for (size_t i = 0; i < c.w.size();) {
			const size_t size = ((c.w[i] >> 16u) & 0x3fffu) + 2u;
			if (c.w[i] == (0xc0000000u | (Pm4::IT_EVENT_WRITE << 8u)) && c.w[i + 1] == 0x16u && !part.empty()) {
				Submit(part);
				part.clear();
			}
			part.insert(part.end(), c.w.begin() + static_cast<long>(i), c.w.begin() + static_cast<long>(i + size));
			i += size;
		}
		Cmd last;
		last.w = part;
		bad += WrongPixels(Render(last, f.display, "frame_split_submits"), look, n);
	}
	PSM_EQ(bad, 0);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
