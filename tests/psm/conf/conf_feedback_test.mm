// psm-src: tests/psm/conf/conf_host.mm
// Draws that sample the depth buffer they are tested against, between draws that write it (soft particles in a forward
// pass): NPS5_PSM_DEPTH_FEEDBACK. The particles do not use the depth test, so what they read is what shows.
#include "conf/conf_case.h"
#include <cstdlib>
using namespace Conf;

namespace {

constexpr uint32_t W_ = 64, H_ = 64;
constexpr uint32_t DepthSelect = 4u | (4u << 3u) | (4u << 6u) | (1u << 9u);
constexpr uint32_t Additive    = 1u | (1u << 8u) | (1u << 30u);

// The wall (depth 0.6, in front of the particles' 0.3) covers x < 32. In each of four bands a particle over the whole
// width, then a box (green, depth 0.6) at x >= 48 of the next band.
Image Run(const char* name, bool flush) {
	const auto     target = NewTarget(W_, H_);
	const uint64_t depth  = Alloc(128 * 128 * 4, 65536);
	Cmd            c;
	c.DrawDefaults();
	c.Viewport(W_, H_);
	c.Color(0, NewTarget(W_, H_)); // another pass than the particles'
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	c.Depth(depth, W_, H_, 7, true);
	Fill(c, {{0, 0, 0, 1}}, 0.0f);
	c.Scissor(0, 0, 32, H_);
	Fill(c, {{0, 0, 0, 1}}, 0.6f);
	c.Barrier();
	c.DrawDefaults();
	c.Viewport(W_, H_);
	c.Color(0, target);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	c.Depth(depth, W_, H_, 7, false);
	Fill(c, {{0, 0, 0, 1}});
	c.Cx(Pm4::CB_TARGET_MASK, 0x7u);
	c.Cx(Pm4::CB_BLEND0_CONTROL, Additive);
	c.Cx(Pm4::SPI_PS_INPUT_ENA, 0x302u);
	c.Cx(Pm4::SPI_PS_INPUT_ADDR, 0x302u);
	for (uint32_t band = 0; band < 4; band++) {
		c.Scissor(0, band * 16, W_, 16);
		c.Depth(depth, W_, H_, 7, false);
		c.Cx(Pm4::DB_DEPTH_VIEW, (1u << 24u) | (1u << 25u));
		c.Vs(CONF_VS(vs_full), W({0.3f}));
		c.Ps(CONF_PS(ps_soft), Words({W(TextureSharp(depth, W_, H_, F32_FLOAT, 0x18, DepthSelect)),
		                              W(SamplerSharp(false)), W({0.3f, 1.0f / W_, 1.0f / H_})}));
		c.DrawAuto(3);
		if (flush) {
			c.Barrier();
		}
		if (band < 3) {
			c.Scissor(48, band * 16 + 16, 16, 16);
			c.Depth(depth, W_, H_, 6, true);
			Fill(c, {{0, 0.5f, 0, 0}}, 0.6f);
			if (flush) {
				c.Barrier();
			}
		}
	}
	return Render(c, target, name);
}

// Wherever no draw of the same stretch wrote depth.
void CheckRest(const Image& img) {
	EXPECT_RECT(img, 0, 0, 32, H_, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 32, 0, 48, H_, {{0.5f, 0, 0, 1}});
	EXPECT_RECT(img, 48, 0, W_, 16, {{0.5f, 0, 0, 1}});
}

bool Exact() {
	const char* mode = std::getenv("NPS5_PSM_DEPTH_FEEDBACK");
	return mode == nullptr || mode[0] < '2';
}

} // namespace

// The guest waits for the depth before each particle: it must be there.
PSM_TEST(depth_feedback_flushed) {
	CONF_START();
	const auto img = Run("depth_feedback_flushed", true);
	CheckRest(img);
	if (Exact()) {
		EXPECT_RECT(img, 48, 16, W_, H_, {{0, 0.5f, 0, 1}});
	}
}
// It does not wait: the particle may see the depth of before, everything else is the same.
PSM_TEST(depth_feedback_not_flushed) {
	CONF_START();
	CheckRest(Run("depth_feedback_not_flushed", false));
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
