// psmetal conformance: KYTY_METALFX=temporal in place of a title's own upscale pass (psm_upscale.h): the test program
// ps_upscale binds what such a pass binds (motion, scene) and draws green; the scene's depth is the one the motion
// vectors were drawn with. Own process: the words are read once.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cstdlib>
using namespace Conf;

static const bool g_env = [] {
	setenv("KYTY_METALFX", "temporal", 1);
	setenv("KYTY_METALFX_PASS", "78763e11c67e87f0:1019", 1);
	return true;
}();

namespace {

constexpr uint32_t InW = 256, InH = 144, OutW = 512, OutH = 288;
constexpr Format   Rg16F {5, 7, 0, 29, 4};

struct Targets {
	Cmd::Target motion, out;
	uint64_t    depth;
};

// One frame: the motion vectors (none) and the depth, then the upscale pass over a scene whose left `edge` pixels are
// dark grey and the rest white.
Image Frame(const Targets& t, uint32_t number, uint32_t edge, bool with_depth, const char* name, bool cut = false) {
	std::vector<uint32_t> px(size_t {InW} * InH);
	for (size_t i = 0; i < px.size(); i++) px[i] = i % InW < edge ? 0xff404040u : 0xffffffffu;
	const uint64_t scene = Upload(px.data(), px.size() * 4, 65536);
	uint32_t       constants[16] {};
	constants[4] = OutW, constants[5] = OutH, constants[6] = InW, constants[7] = InH, constants[10] = cut ? 1 : 0, constants[11] = number, constants[13] = 1;
	const uint64_t cb = Upload(constants, sizeof(constants), 256);
	Cmd            c  = Begin(t.motion);
	if (with_depth) c.Depth(t.depth, InW, InH, 7, true, true, 0.5f);
	Fill(c, {{0, 0, 0, 0}}, 0.5f);
	c.Barrier();
	c.DrawDefaults();
	c.Viewport(OutW, OutH);
	c.Color(0, t.out);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_upscale), Words({W(BufferSharp(cb, 16, 4, F32x4_FLOAT)), W(TextureSharp(t.motion.address, InW, InH, t.motion.format, t.motion.tile)),
	                                 W(TextureSharp(scene, InW, InH, F8888_UNORM, 0)), W(SamplerSharp(false))}));
	c.DrawAuto(3);
	return Render(c, t.out, name);
}
Targets New() {
	Targets t;
	t.motion = NewTarget(InW, InH, Rg16F);
	t.out    = NewTarget(OutW, OutH, Rgba16F);
	t.depth  = Alloc(384 * 256 * 4, 65536);
	return t;
}

} // namespace

// Motion vectors drawn without a depth buffer: which depth is the scene's is not known, the pass draws.
PSM_TEST(upscale_temporal_needs_the_depth) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	EXPECT_ALL(Frame(New(), 1, InW / 2, false, "upscale_temporal_no_depth"), {{0, 1, 0, 1}});
}

// The scene, scaled, over several frames; a cut (the frame number jumps) shows the new picture at once.
PSM_TEST(upscale_temporal_replaces_the_pass) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const auto t = New();
	Image      img;
	for (uint32_t n = 1; n <= 6; n++) img = Frame(t, n, InW / 2, true, ("upscale_temporal_" + std::to_string(n)).c_str());
	if (NearPixel(img.At(40, 70), {{0, 1, 0, 1}}, 0.01f)) { // this GPU has no MetalFX: the pass itself
		PsmTest::Skipped() = true;
		return;
	}
	EXPECT_RECT(img, 8, 8, OutW / 2 - 16, OutH - 8, {{0.251f, 0.251f, 0.251f, 1}}, 0.03f);
	EXPECT_RECT(img, OutW / 2 + 16, 8, OutW - 8, OutH - 8, {{1, 1, 1, 1}}, 0.03f);
	img = Frame(t, 100, InW / 4, true, "upscale_temporal_cut");
	EXPECT_RECT(img, 8, 8, OutW / 4 - 16, OutH - 8, {{0.251f, 0.251f, 0.251f, 1}}, 0.03f);
	EXPECT_RECT(img, OutW / 4 + 16, 8, OutW - 8, OutH - 8, {{1, 1, 1, 1}}, 0.03f);
}

// A cut whose frame number follows the one before: the title says it in another word.
PSM_TEST(upscale_temporal_takes_the_titles_cut) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const auto t = New();
	Image      img;
	for (uint32_t n = 1; n <= 20; n++) img = Frame(t, n, InW / 2, true, nullptr);
	if (NearPixel(img.At(40, 70), {{0, 1, 0, 1}}, 0.01f)) {
		PsmTest::Skipped() = true;
		return;
	}
	img = Frame(t, 21, InW / 4, true, "upscale_temporal_titles_cut", true);
	EXPECT_RECT(img, 8, 8, OutW / 4 - 16, OutH - 8, {{0.251f, 0.251f, 0.251f, 1}}, 0.03f);
	EXPECT_RECT(img, OutW / 4 + 16, 8, OutW - 8, OutH - 8, {{1, 1, 1, 1}}, 0.03f);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
