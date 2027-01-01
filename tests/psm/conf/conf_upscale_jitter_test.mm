// psmetal conformance: NPS5_PSM_METALFX_JITTER=1 (psm_upscale_logic.h SceneJitter): of a still scene of stripes about as fine as
// its pixels, temporal MetalFX makes a picture close to the one drawn at the picture's size. Without the word, or told the
// wrong way round, it doesn't. Own process: the words are read once. Auto exposure off: with MetalFX measuring the exposure of
// this nearly black scene itself (the default since psm-mfxae) the same stripes come out at 9.4 and 14.2 dB, which says
// nothing about the jitter.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cmath>
#include <cstdlib>
#include <vector>
using namespace Conf;

static const bool g_env = [] {
	setenv("KYTY_METALFX", "temporal", 1);
	setenv("KYTY_METALFX_PASS", "78763e11c67e87f0:1019", 1);
	setenv("NPS5_PSM_METALFX_JITTER", "1", 0);
	setenv("KYTY_METALFX_AUTO_EXPOSURE", "0", 1);
	return true;
}();

namespace {

constexpr uint32_t InW = 256, InH = 144, OutW = 512, OutH = 288, Fine = 3; // Fine x Fine samples of the picture it should be

// Stripes, 1.5 pixels of the scene wide, 4.1 apart, grey on black: slightly slanted ones that go up on the left half, and that
// go across on the right one. One list of triangles.
uint64_t Stripes(uint32_t& count) {
	std::vector<Vertex> v;
	const auto          at = [](float x, float y) { // in pixels of the scene
        return Vertex {{x * 2.0f / InW - 1.0f, 1.0f - y * 2.0f / InH, 0.5f, 1}, {0.8f, 0.8f, 0.8f, 1}};
	};
	const auto quad = [&](Vertex a, Vertex b, Vertex c, Vertex d) {
		for (const auto& p : {a, b, c, c, b, d}) v.push_back(p);
	};
	for (float x = 4.0f; x < 112.0f; x += 4.1f) quad(at(x, 4), at(x + 1.5f, 4), at(x + 9.0f, 140), at(x + 10.5f, 140));
	for (float y = 4.0f; y < 130.0f; y += 4.1f) quad(at(134, y), at(250, y + 9.0f), at(134, y + 1.5f), at(250, y + 10.5f));
	count = static_cast<uint32_t>(v.size());
	return Upload(v.data(), v.size() * sizeof(Vertex), 256);
}

double Psnr(const Image& img, const std::vector<float>& truth, uint32_t left, uint32_t right) {
	double   sum = 0;
	uint32_t n   = 0;
	for (uint32_t y = 16; y < OutH - 16; y++) {
		for (uint32_t x = left; x < right; x++, n++) {
			const double d = static_cast<double>(img.At(x, y)[0]) - static_cast<double>(truth[size_t {y} * OutW + x]);
			sum += d * d;
		}
	}
	return -10.0 * std::log10(sum / n);
}

} // namespace

PSM_TEST(upscale_jitter_resolves_what_is_fine) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	uint32_t       count   = 0;
	const uint64_t stripes = Stripes(count), depth = Alloc(384 * 256 * 4, 65536);
	const auto     motion = NewTarget(InW, InH, Format {5, 7, 0, 29, 4}), scene = NewTarget(InW, InH, Rgba16F), out = NewTarget(OutW, OutH, Rgba16F);
	const auto     draw = [&](Cmd& c) {
        c.Vs(CONF_VS(vs_pull), VertexSharp(stripes, count));
        c.Ps(CONF_PS(ps_attr), {0u});
        c.DrawAuto(count);
	};
	// What it should be.
	std::vector<float> truth(size_t {OutW} * OutH);
	{
		const auto large = NewTarget(OutW * Fine, OutH * Fine, Rgba16F);
		Cmd        c     = Begin(large);
		Fill(c, {{0, 0, 0, 1}});
		draw(c);
		const auto img = Render(c, large, nullptr);
		for (uint32_t y = 0; y < OutH * Fine; y++) {
			for (uint32_t x = 0; x < OutW * Fine; x++) truth[size_t {y / Fine} * OutW + x / Fine] += img.At(x, y)[0] / (Fine * Fine);
		}
	}
	Image img;
	for (uint32_t n = 1; n <= 96; n++) {
		uint32_t constants[16] {};
		constants[4] = OutW, constants[5] = OutH, constants[6] = InW, constants[7] = InH, constants[11] = n, constants[13] = 1;
		const uint64_t cb = Upload(constants, sizeof(constants), 256);
		Cmd            c  = Begin(motion);
		c.Depth(depth, InW, InH, 7, true, true, 0.5f);
		Fill(c, {{0, 0, 0, 0}}, 0.5f);
		c.Barrier();
		c.DrawDefaults();
		c.Viewport(InW, InH);
		c.Color(0, scene);
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		Fill(c, {{0, 0, 0, 1}});
		c.Depth(depth, InW, InH, 7, false);
		draw(c);
		c.Barrier();
		c.DrawDefaults();
		c.Viewport(OutW, OutH);
		c.Color(0, out);
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		c.Vs(CONF_VS(vs_full), W({0.0f}));
		c.Ps(CONF_PS(ps_upscale), Words({W(BufferSharp(cb, 16, 4, F32x4_FLOAT)), W(TextureSharp(motion.address, InW, InH, motion.format, motion.tile)),
		                                 W(TextureSharp(scene.address, InW, InH, scene.format, scene.tile)), W(SamplerSharp(false))}));
		c.DrawAuto(3);
		if (n < 96) {
			PSM_CHECK(SubmitAndWait(c.w));
		} else {
			img = Render(c, out, "upscale_jitter");
		}
	}
	if (NearPixel(img.At(40, 70), {{0, 1, 0, 1}}, 0.01f)) { // this GPU has no MetalFX: the pass itself
		PsmTest::Skipped() = true;
		return;
	}
	const double up = Psnr(img, truth, 16, OutW / 2 - 16), across = Psnr(img, truth, OutW / 2 + 16, OutW - 16);
	std::fprintf(stderr, "     upscale_jitter: %.1f dB, %.1f dB\n", up, across);
	// (MetalFX alone, these stripes: 19.5 and 18.0; not jittered 13.4 and 13.3; told the wrong way round 10.0, or 9.7 in the
	// one direction where it is wrong.)
	PSM_CHECK(up > 16.0);
	PSM_CHECK(across > 16.0);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
