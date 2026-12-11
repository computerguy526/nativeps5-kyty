// psmetal conformance: a draw whose pipeline is not built yet is left out of a frame only where that leaves no hole
// (psm_draw_util.h StandsAlone). A target of 1280x720 that is drawn every frame: smaller ones wait for everything. Own
// process: the suite waits for everything that is built (NPS5_PSM_PIPE_WAIT_MS=-1), here nothing may wait that need not.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cstdlib>
using namespace Conf;

static const bool g_env = [] {
	unsetenv("NPS5_PSM_PIPE_WAIT_MS");
	unsetenv("KYTY_PIPELINE_SKIP");
	setenv("NPS5_PSM_PIPE_BUDGET_MS", "0", 1);
	return true;
}();

// A flip: a frame of the library's.
static bool Flip() {
	static int handle = 0;
	static Cmd::Target buffer;
	if (handle == 0) {
		buffer.w = 320, buffer.h = 180, buffer.type = 6, buffer.format = 130;
		buffer.address           = Alloc(1024 * 1024, 65536);
		const uint64_t attribute = Alloc(128, 16), list = Alloc(64, 16);
		*HostAs<uint64_t>(list)  = buffer.address;
		CpuWrote(list, 64);
		using Open     = int (*)(int, int, int, const void*);
		using SetAttr  = void (*)(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, uint32_t, uint64_t);
		using Register = int (*)(int, int, int, uint64_t, int, uint64_t, int, uint64_t);
		const auto open = reinterpret_cast<Open>(Entry("VideoOutOpen"));
		const auto attr = reinterpret_cast<SetAttr>(Entry("VideoOutSetBufferAttribute2"));
		const auto reg  = reinterpret_cast<Register>(Entry("VideoOutRegisterBuffers2"));
		if (open == nullptr || attr == nullptr || reg == nullptr) return false;
		handle = open(255, 0, 0, nullptr);
		if (handle <= 0) return false;
		attr(attribute, 0x8000000022000000ull, 0, buffer.w, buffer.h, 0, 0, 0);
		if (reg(handle, 0, 0, list, 1, attribute, 0, 0) != 0) return false;
	}
	static uint32_t k = 0;
	Cmd             c = Begin(buffer);
	Fill(c, {{0, 0, 1, 1}});
	c.Barrier();
	c.w.insert(c.w.end(), {0xc004105cu, static_cast<uint32_t>(handle), 0u, 1u, k++, 0u});
	return SubmitAndWait(c.w);
}

namespace {

constexpr uint32_t W720 = 1280, H720 = 720;

// The target and its depth, after some frames that drew to them: what may be left out of one, is.
struct Scene {
	Cmd::Target target;
	uint64_t    depth = 0;

	Cmd Frame() const {
		Cmd c = Begin(target);
		c.Depth(depth, W720, H720, 7, true, true, 1.0f);
		Fill(c, {{0, 0, 0, 1}}, 1.0f);
		return c;
	}
	// At each of these places, whether the picture has the colour.
	bool Has(Cmd& c, V4f colour, const char* name) const {
		const auto img = Render(c, target, name);
		bool       all = true;
		for (const auto [x, y] : {std::pair {600u, 340u}, {640u, 360u}, {680u, 380u}}) all = all && NearPixel(img.At(x, y), colour, 0.01f);
		return all;
	}
};

Scene& Drawn() {
	static Scene scene = [] {
		Scene s {NewTarget(W720, H720), Alloc(1280 * 768 * 4, 65536)};
		for (uint32_t k = 0; k < 8; k++) {
			Cmd c = s.Frame();
			PSM_CHECK(SubmitAndWait(c.w) && Flip());
		}
		return s;
	}();
	return scene;
}

} // namespace

// A depth pre-pass, and the colour pass behind it with a program that was never drawn before.
PSM_TEST(leftout_not_behind_a_prepass) {
	CONF_START();
	PSM_CHECK(g_env);
	const auto& scene = Drawn();
	Cmd         c     = scene.Frame();
	const auto  user  = Words({W(BufferSharp(Quad(-0.5f, -0.5f, 0.5f, 0.5f, 0.4f), 32, 6, F32x4_FLOAT)), W({0.9553f, 0.2955f})});
	c.Cx(Pm4::CB_TARGET_MASK, 0u);
	c.Depth(scene.depth, W720, H720, 1, true);
	c.Vs(CONF_VS(vs_rotate), user);
	c.Ps(CONF_PS(ps_color), W({1, 0, 0, 1}));
	c.DrawAuto(6);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	c.Depth(scene.depth, W720, H720, 2, false); // equal
	c.Vs(CONF_VS(vs_rotate2), user);
	c.Ps(CONF_PS(ps_color), W({0, 1, 0, 1}));
	c.DrawAuto(6);
	PSM_CHECK(scene.Has(c, {{0, 1, 0, 1}}, "leftout_not_behind_a_prepass"));
	PSM_CHECK(Flip());
}

// A pass over the whole picture, without depth.
PSM_TEST(leftout_not_a_whole_picture) {
	CONF_START();
	const auto& scene = Drawn();
	Cmd         c     = scene.Frame();
	c.Cx(Pm4::DB_Z_INFO, 0u);
	c.Cx(Pm4::DB_DEPTH_CONTROL, 0u);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
	c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(Alloc(64 * 64 * 4, 256, 0xff), 64, 64, F8888_UNORM, 0)), W(SamplerSharp(true))}));
	c.DrawAuto(6);
	PSM_CHECK(scene.Has(c, {{1, 1, 1, 1}}, "leftout_not_a_whole_picture"));
	PSM_CHECK(Flip());
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
