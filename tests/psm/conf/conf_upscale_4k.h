#ifndef PSM_CONF_UPSCALE_4K_H_
#define PSM_CONF_UPSCALE_4K_H_

// NPS5_PSM_METALFX_4K (psm_upscale_logic.h FullMode): a title that draws its scene at 256x144, scales it to 512x288 by a pass
// of its own (which MetalFX replaces), works on that, and brings it to a screen of 768x432, with a HUD on top.
#include "conf/conf_case.h"

namespace Conf {

struct FullTitle {
	static constexpr uint32_t InW = 256, InH = 144, OutW = 512, OutH = 288, ScreenW = 768, ScreenH = 432;

	Cmd::Target motion, out, post, hud, screen;
	uint64_t    depth = 0, logo = 0, quad = 0, number = 0;

	FullTitle() {
		motion = NewTarget(InW, InH, Format {5, 7, 0, 29, 4});
		out    = NewTarget(OutW, OutH, Rgba16F);
		post   = NewTarget(OutW, OutH, Rgba16F);
		hud    = NewTarget(ScreenW, ScreenH, Rgba8);
		screen = NewTarget(ScreenW, ScreenH, Rgba8);
		depth  = Alloc(384 * 256 * 4, 65536);
		quad   = Quad(-1, -1, 1, 1);
		const std::vector<uint32_t> px(size_t {OutW} * OutH, 0xff00ff00u);
		logo = Upload(px.data(), px.size() * 4, 65536);
	}
	void Textured(Cmd& c, const Cmd::Target& to, const std::vector<uint32_t>& sharps) {
		c.Barrier();
		c.DrawDefaults();
		c.Viewport(to.w, to.h);
		c.Color(0, to);
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		c.Vs(CONF_VS(vs_pull), VertexSharp(quad, 6));
		c.Ps(CONF_PS(ps_tex), sharps);
		c.DrawAuto(6);
	}
	// One frame: the left half of the scene dark grey, the right one white; the picture that ends up on the screen.
	void Frame(Cmd& c) {
		std::vector<uint32_t> px(size_t {InW} * InH);
		for (size_t i = 0; i < px.size(); i++) px[i] = i % InW < InW / 2 ? 0xff404040u : 0xffffffffu;
		const uint64_t scene = Upload(px.data(), px.size() * 4, 65536);
		uint32_t       constants[16] {};
		constants[4] = OutW, constants[5] = OutH, constants[6] = InW, constants[7] = InH, constants[11] = static_cast<uint32_t>(++number), constants[13] = 1;
		const uint64_t cb = Upload(constants, sizeof(constants), 256);
		// The scene's motion vectors and depth.
		Cmd m = Begin(motion);
		m.Depth(depth, InW, InH, 7, true, true, 0.5f);
		Fill(m, {{0, 0, 0, 0}}, 0.5f);
		c.w.insert(c.w.end(), m.w.begin(), m.w.end());
		// Its upscale pass: green, if it is drawn.
		c.Barrier();
		c.DrawDefaults();
		c.Viewport(OutW, OutH);
		c.Color(0, out);
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		c.Vs(CONF_VS(vs_full), W({0.0f}));
		c.Ps(CONF_PS(ps_upscale), Words({W(BufferSharp(cb, 16, 4, F32x4_FLOAT)), W(TextureSharp(motion.address, InW, InH, motion.format, motion.tile)),
		                                 W(TextureSharp(scene, InW, InH, F8888_UNORM, 0)), W(SamplerSharp(false))}));
		c.DrawAuto(3);
		// Its effects: a copy, and a red rectangle.
		Textured(c, post, Words({W(TextureSharp(out.address, OutW, OutH, out.format, out.tile)), W(SamplerSharp(false))}));
		c.Scissor(32, 100, 96, 80);
		Fill(c, {{1, 0, 0, 1}});
		// Something else on a target of the screen's size, with an image of the picture's size that isn't the picture.
		Textured(c, hud, Words({W(TextureSharp(logo, OutW, OutH, F8888_UNORM, 0)), W(SamplerSharp(true))}));
		// The screen; on top, the HUD.
		Textured(c, screen, Words({W(TextureSharp(post.address, OutW, OutH, post.format, post.tile)), W(SamplerSharp(true))}));
		c.Scissor(20, 20, 41, 21);
		Fill(c, {{1, 1, 0, 1}});
	}
};

inline uint64_t FullPictures() {
	static const auto fn = reinterpret_cast<uint64_t (*)()>(Symbol("_ZN4Libs8Graphics3Psm7Upscale9CountFullEv"));
	PSM_CHECK(fn != nullptr);
	return fn != nullptr ? fn() : 0;
}

// `first`: how many frames it takes until the screen's size is known.
inline void CheckFull(const char* name, uint32_t first) {
	constexpr uint32_t Frames = 6, ScreenW = FullTitle::ScreenW, ScreenH = FullTitle::ScreenH;
	FullTitle          t;
	const auto         before = FullPictures();
	Image              screen;
	for (uint32_t n = 0; n < Frames; n++) {
		Cmd c;
		t.Frame(c);
		screen = Render(c, t.screen, (std::string(name) + "_" + std::to_string(n)).c_str());
	}
	Cmd        c;
	const auto out = Render(c, t.out, nullptr);
	if (NearPixel(out.At(40, 70), {{0, 1, 0, 1}}, 0.01f)) { // this GPU has no MetalFX: the pass itself
		PsmTest::Skipped() = true;
		return;
	}
	PSM_EQ(FullPictures() - before, uint64_t {Frames - first});
	constexpr V4f Dark {{0.251f, 0.251f, 0.251f, 1}}, White {{1, 1, 1, 1}};
	// What the effects were given: the scene, at their size.
	ExpectRect(__FILE__, __LINE__, out, 8, 8, FullTitle::OutW / 2 - 16, FullTitle::OutH - 8, Dark, 0.03f);
	ExpectRect(__FILE__, __LINE__, out, FullTitle::OutW / 2 + 16, 8, FullTitle::OutW - 8, FullTitle::OutH - 8, White, 0.03f);
	// The screen: the scene, the effects' rectangle (32..128 x 100..180 of 512x288), the HUD to the pixel.
	ExpectRect(__FILE__, __LINE__, screen, 4, 290, ScreenW / 2 - 24, ScreenH - 4, Dark, 0.03f);
	ExpectRect(__FILE__, __LINE__, screen, ScreenW / 2 + 24, 4, ScreenW - 4, ScreenH - 4, White, 0.03f);
	ExpectRect(__FILE__, __LINE__, screen, 48 + 6, 150 + 6, 192 - 6, 270 - 6, {{1, 0, 0, 1}}, 0.03f);
	ExpectRect(__FILE__, __LINE__, screen, 192 + 6, 150, 192 + 60, 270, Dark, 0.03f);
	ExpectRect(__FILE__, __LINE__, screen, 20, 20, 61, 41, {{1, 1, 0, 1}});
	ExpectRect(__FILE__, __LINE__, screen, 61, 20, 70, 41, Dark, 0.03f);
	ExpectRect(__FILE__, __LINE__, screen, 10, 41, 70, 50, Dark, 0.03f);
	// And what had nothing to do with it.
	const auto hud = Render(c = {}, t.hud, nullptr);
	ExpectRect(__FILE__, __LINE__, hud, 0, 0, ScreenW, ScreenH, {{0, 1, 0, 1}});
}

} // namespace Conf

#endif // PSM_CONF_UPSCALE_4K_H_
