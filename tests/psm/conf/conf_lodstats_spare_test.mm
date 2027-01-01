// psmetal conformance: a draw whose counting pixel program (psm_lodstats.h) is not built yet is drawn with the plain one:
// the picture is there at once, the counts come later. Own process: the suite waits for everything that is built
// (NPS5_PSM_PIPE_WAIT_MS=-1), and here nobody waits for that program. The switches are read once.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cstdlib>
#include <unistd.h>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_LODSTATS", "1", 1);
	setenv("KYTY_LOD_STATS_MODE", "gpu", 1);
	setenv("NPS5_PSM_PIPE_WAIT_MS", "10000", 1); // (the plain program's pipeline)
	return true;
}();

constexpr uint32_t ReportBytes = 64 + 256 * 8, Reset = 1u << 19u;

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

PSM_TEST(lodstats_counts_once_it_is_built) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	uint32_t counted = 0, wrong = 0;
	for (uint32_t k = 0; k < 800 && counted < 3; k++) {
		const auto     t = NewTarget(48, 48);
		const uint64_t r = Alloc(ReportBytes, 256);
		Cmd            c = Begin(t);
		c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
		c.Ps(CONF_PS(ps_tex), Words({W(Texture(5)), W(SamplerSharp(true))}));
		c.DrawAuto(6);
		c.Packet(0x8eu, {ReportBytes, static_cast<uint32_t>(r), static_cast<uint32_t>(r >> 32u), Reset});
		if (k == 0 || counted == 2) { // the first picture, and one that is counted
			const auto img = Render(c, t, k == 0 ? "lodstats_not_yet" : "lodstats_by_now");
			EXPECT_ALL(img, {{85 / 255.0f, 85 / 255.0f, 85 / 255.0f, 85 / 255.0f}});
		} else {
			PSM_CHECK(SubmitAndWait(c.w));
		}
		CpuReads(r, ReportBytes);
		PSM_EQ(*HostAs<uint32_t>(r), 1u); // complete
		if (Level(r, 5) == 2) {
			counted++;
		} else { // not yet, and never again once it was
			wrong += Level(r, 5) != 15 || counted != 0;
			usleep(5000);
		}
	}
	PSM_EQ(counted, 3u);
	PSM_EQ(wrong, 0u);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
