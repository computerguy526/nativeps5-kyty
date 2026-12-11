// psm-src: tests/psm/conf/conf_host.mm
// Particles at a quarter of the size, as an engine draws them: the scene's depth goes into a small image, a draw without
// a colour target exports that as the small depth buffer, soft particles are blended into a small colour target (they
// test against the small depth buffer and sample it), and the result goes over the scene: scene * a + rgb. Several frames
// in a row with the wall somewhere else, the small targets' memory used again for another image at the end of each. Or a
// kernel writes the small depth buffer's memory itself, as an image of plain numbers.
#include "conf/conf_case.h"
using namespace Conf;

namespace {

constexpr uint32_t W_ = 256, H_ = 128, w_ = W_ / 4, h_ = H_ / 4;
constexpr uint32_t DepthSelect = 4u | (4u << 3u) | (4u << 6u) | (1u << 9u);
constexpr Format   R32F {4, 7, 0, F32_FLOAT, 4};

struct Targets {
	Cmd::Target scene, source, particles, later;
	uint64_t    depth;
	uint64_t    quad;
};

// The wall (depth 0.6, in front of the particles' 0.3) covers x < wall of the small image; reverse Z.

// By a kernel: the depth buffer's memory as a storage image.
void KernelDepth(Cmd& c, const Targets& t, uint32_t wall) {
	const auto fill = [&](float value, uint32_t width) {
		c.Cs(CONF_CS(cs_image_fill), Words({W(TextureSharp(t.depth, w_, h_, F32_FLOAT, 0x18)), W({value, 0, 0, 0})}), 8, 8, 1, 2);
		c.Dispatch(width / 8, h_ / 8, 1);
		c.Barrier();
	};
	fill(0.1f, w_);
	fill(0.6f, wall);
}
// By draws: an image of the depth, then a draw without a colour target that exports it.
void DrawDepth(Cmd& c, const Targets& t, uint32_t wall) {
	// The small image of the scene's depth.
	c.DrawDefaults();
	c.Viewport(w_, h_);
	c.Color(0, t.source);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	Fill(c, {{0.1f, 0, 0, 0}});
	c.Scissor(0, 0, wall, h_);
	Fill(c, {{0.6f, 0, 0, 0}});
	c.Barrier();
	// The small depth buffer: no colour target, the pixel shader exports the depth.
	c.DrawDefaults();
	c.Viewport(w_, h_);
	c.Depth(t.depth, w_, h_, 7, true);
	c.Cx(Pm4::CB_SHADER_MASK, 0u);
	c.Cx(Pm4::SPI_SHADER_COL_FORMAT, 0u);
	c.Cx(Pm4::SPI_SHADER_Z_FORMAT, 1u);
	c.Cx(Pm4::DB_SHADER_CONTROL, 1u); // Z_EXPORT_ENABLE
	c.Cx(Pm4::SPI_PS_INPUT_ENA, 0x302u);
	c.Cx(Pm4::SPI_PS_INPUT_ADDR, 0x302u);
	c.Vs(CONF_VS(vs_full), W({1.0f}));
	c.Ps(CONF_PS(ps_copy_depth), W(TextureSharp(t.source.address, w_, h_, t.source.format, t.source.tile)));
	c.DrawAuto(3);
	c.Barrier();
}

void Frame(Cmd& c, const Targets& t, uint32_t wall, bool sample_attached, bool reuse, bool kernel) {
	if (kernel) {
		KernelDepth(c, t, wall);
	} else {
		DrawDepth(c, t, wall);
	}
	// The particles: nothing yet (0, 0, 0, 1), then one over the whole target.
	c.DrawDefaults();
	c.Viewport(w_, h_);
	c.Color(0, t.particles);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	Fill(c, {{0, 0, 0, 1}});
	c.Depth(t.depth, w_, h_, 6, false); // greater-equal
	c.Cx(Pm4::DB_DEPTH_VIEW, (1u << 24u) | (1u << 25u));
	c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (5u << 8u) | (0u << 16u) | (5u << 24u) | (1u << 29u) | (1u << 30u));
	if (kernel) { // by the depth test alone: a shader that samples the kernel's image would hide a wrong one
		Fill(c, {{0.5f, 0, 0, 0.5f}}, 0.3f);
	} else {
		c.Cx(Pm4::SPI_PS_INPUT_ENA, 0x302u);
		c.Cx(Pm4::SPI_PS_INPUT_ADDR, 0x302u);
		c.Vs(CONF_VS(vs_full), W({0.3f}));
		const auto depth = sample_attached ? TextureSharp(t.depth, w_, h_, F32_FLOAT, 0x18, DepthSelect)
		                                   : TextureSharp(t.source.address, w_, h_, t.source.format, t.source.tile);
		c.Ps(CONF_PS(ps_soft), Words({W(depth), W(SamplerSharp(false)), W({0.3f, 1.0f / w_, 1.0f / h_})}));
		c.DrawAuto(3);
	}
	c.Barrier();
	// Over the scene: rgb + scene * a, alpha kept.
	c.DrawDefaults();
	c.Viewport(W_, H_);
	c.Color(0, t.scene);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	Fill(c, {{0.2f, 0.4f, 0.6f, 1}});
	c.Cx(Pm4::CB_TARGET_MASK, 0x7u);
	c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (4u << 8u) | (0u << 16u) | (1u << 24u) | (1u << 29u) | (1u << 30u));
	c.Vs(CONF_VS(vs_pull), VertexSharp(t.quad, 6));
	c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(t.particles.address, w_, h_, t.particles.format, t.particles.tile)), W(SamplerSharp(false))}));
	c.DrawAuto(6);
	c.Barrier();
	if (reuse) { // the frame's last image, over the small depth buffer's memory
		c.DrawDefaults();
		c.Viewport(static_cast<float>(t.later.w), static_cast<float>(t.later.h));
		c.Color(0, t.later);
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		Fill(c, {{1, 1, 1, 1}});
		c.Barrier();
	}
}

void Run(const char* name, bool sample_attached, bool reuse, bool kernel = false) {
	Targets t;
	t.scene     = NewTarget(W_, H_);
	t.source    = NewTarget(w_, h_, R32F);
	t.particles = NewTarget(w_, h_, Rgba16F);
	t.depth     = Alloc(256 * 256 * 4, 65536);
	t.later     = NewTarget(200, 200);
	t.later.address = t.depth;
	t.quad      = Quad(-1, -1, 1, 1);
	for (uint32_t frame = 0; frame < 4; frame++) {
		const uint32_t wall = 16 + 8 * frame; // of 64
		Cmd            c;
		Frame(c, t, wall, sample_attached, reuse, kernel);
		const auto img = Render(c, t.scene, (std::string(name) + std::to_string(frame)).c_str());
		EXPECT_RECT(img, 0, 0, wall * 4, H_, {{0.2f, 0.4f, 0.6f, 1}});
		EXPECT_RECT(img, wall * 4, 0, W_, H_, {{0.6f, 0.2f, 0.3f, 1}});
	}
}

} // namespace

PSM_TEST(lowres_particles) {
	CONF_START();
	Run("lowres_particles", false, false);
}
PSM_TEST(lowres_particles_sample_their_depth) {
	CONF_START();
	Run("lowres_particles_sample_their_depth", true, false);
}
PSM_TEST(lowres_particles_memory_reused) {
	CONF_START();
	Run("lowres_particles_memory_reused", true, true);
}

// The depth buffer's contents come from a kernel (R32F over Z32F).
PSM_TEST(lowres_depth_by_a_kernel) {
	CONF_START();
	Run("lowres_depth_by_a_kernel", true, false, true);
}
PSM_TEST(lowres_depth_by_a_kernel_memory_reused) {
	CONF_START();
	Run("lowres_depth_by_a_kernel_memory_reused", true, true, true);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) {
	setenv("NPS5_PSM_DEPTH_FROM_IMAGE", "1", 0); // off by default; the library reads it once
	return Conf::RunMain(argc, argv, Body);
}
