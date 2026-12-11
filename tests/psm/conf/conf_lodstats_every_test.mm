// psmetal conformance: NPS5_PSM_LODSTATS_EVERY=4 (psm_lodstats.h): the draws of two frames in four count what they sample,
// and every report says what those found. Own process: it needs frames, and the switch is read once.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cstdlib>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_LODSTATS", "1", 1);
	setenv("KYTY_LOD_STATS_MODE", "gpu", 1);
	setenv("NPS5_PSM_LODSTATS_EVERY", "4", 1);
	return true;
}();

constexpr uint32_t ReportBytes = 64 + 256 * 8, Reset = 1u << 19u;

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

// 256 x 256 with all its levels, with that counter.
static T8 Texture(uint32_t counter) {
	static const uint64_t a = Alloc(1u << 20u, 65536, 0x55);
	auto                  t = TextureSharp(a, 256, 256, F8888_UNORM, 0x09);
	t.w[3] |= 8u << 16u;
	t.w[5] = 8u << 4u | 1u << 25u;
	t.w[6] = counter;
	return t;
}
static uint32_t Level(uint64_t report, uint32_t id) { return static_cast<uint32_t>(HostAs<uint64_t>(report)[8 + id] >> 56u) & 0xfu; }

// Two textures, each with a report of its own in every frame; from frame 20 on the first is another one.
PSM_TEST(lodstats_every_few_frames) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	const auto t = NewTarget(48, 48);
	uint32_t   wrong = 0, late = 0;
	for (uint32_t k = 0; k < 40; k++) {
		const uint64_t a = Alloc(ReportBytes, 256), b = Alloc(ReportBytes, 256);
		Cmd            c = Begin(t);
		c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
		c.Ps(CONF_PS(ps_tex), Words({W(Texture(k < 20 ? 5 : 6)), W(SamplerSharp(true))}));
		c.DrawAuto(6);
		for (const auto r : {a, b}) {
			c.Packet(0x8eu, {ReportBytes, static_cast<uint32_t>(r), static_cast<uint32_t>(r >> 32u), Reset});
			c.Ps(CONF_PS(ps_tex), Words({W(Texture(9)), W(SamplerSharp(true))}));
			if (r == a) c.DrawAuto(6);
		}
		PSM_CHECK(SubmitAndWait(c.w));
		for (const auto r : {a, b}) CpuReads(r, ReportBytes);
		PSM_EQ(*HostAs<uint32_t>(a), 1u); // complete
		if (k >= 6) { // (the first frames may be ones that do not count)
			wrong += Level(b, 9) != 2 || Level(a, 9) != 15 || Level(b, 5) != 15;
			if (k < 20) wrong += Level(a, 5) != 2 || Level(a, 6) != 15;
			else if (k >= 25) wrong += Level(a, 6) != 2 || Level(a, 5) != 15;
			else late += Level(a, 6) != 2;
		}
		PSM_CHECK(Flip());
	}
	PSM_EQ(wrong, 0u);
	PSM_CHECK(late <= 4); // the new texture is known after four frames at the latest
	Cmd d;
	const auto img = Render(d, t, "lodstats_every_few_frames");
	EXPECT_ALL(img, {{85 / 255.0f, 85 / 255.0f, 85 / 255.0f, 85 / 255.0f}});
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
