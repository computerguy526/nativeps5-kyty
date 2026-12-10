// psmetal conformance: the foliage lever (psm_foliage.h) on a made-up vertex program with a feedback store. The
// program's identity is XXH3-64 of its words in conf_shaders.h (as in conf_fills_test.mm). Own process: the lever
// reads its table at the start.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>
using namespace Conf;

static const bool g_env = [] {
	const char*       t    = std::getenv("TMPDIR");
	const std::string path = std::string(t != nullptr ? t : "/tmp") + "/foliage-" + std::to_string(getpid()) + ".tsv";
	std::ofstream(path) << "fast\t*\tbf1483c604429941\t-\tnostore\n"; // vs_counted
	setenv("KYTY_FOLIAGE_FILE", path.c_str(), 1);
	setenv("KYTY_FOLIAGE_START", "still=0,fast=1", 1);
	return true;
}();

// One triangle with the program; what it added to the counter for its vertices. The picture must be there.
static uint32_t Counted(uint64_t program, const char* record) {
	const auto     t       = NewTarget(32, 32);
	const uint64_t counter = Alloc(256, 256);
	*HostAs<uint32_t>(counter) = 0;
	CpuWrote(counter, 4);
	Cmd c = Begin(t);
	c.Vs(program, W(BufferSharp(counter, 4, 16, F32_UINT)));
	c.Ps(CONF_PS(ps_color), W({0.25f, 0.5f, 0.75f, 1.0f}));
	c.DrawAuto(3);
	EXPECT_ALL(Render(c, t, record), {{0.25f, 0.5f, 0.75f, 1}});
	CpuReads(counter, 4);
	return *HostAs<uint32_t>(counter);
}

// The lever acts from the game's first flip on: one, of an empty buffer.
static bool Flip() {
	constexpr uint32_t W = 1280, H = 720;
	const uint64_t     buffer = Alloc(1408ull * 768 * 4, 65536), attribute = Alloc(128, 16), list = Alloc(64, 16);
	HostAs<uint64_t>(list)[0] = buffer;
	CpuWrote(list, 64);
	using Open     = int (*)(int, int, int, const void*);
	using SetAttr  = void (*)(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, uint32_t, uint64_t);
	using Register = int (*)(int, int, int, uint64_t, int, uint64_t, int, uint64_t);
	const auto open = reinterpret_cast<Open>(Entry("VideoOutOpen"));
	const auto attr = reinterpret_cast<SetAttr>(Entry("VideoOutSetBufferAttribute2"));
	const auto reg  = reinterpret_cast<Register>(Entry("VideoOutRegisterBuffers2"));
	if (open == nullptr || attr == nullptr || reg == nullptr) return false;
	const int handle = open(255, 0, 0, nullptr);
	attr(attribute, 0x8000000022000000ull, 0, W, H, 0, 0, 0);
	if (handle <= 0 || reg(handle, 0, 0, list, 1, attribute, 0, 0) != 0) return false;
	Cmd::Target t;
	t.w = W, t.h = H, t.type = 6, t.format = 130, t.address = buffer;
	Cmd c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	c.Barrier();
	c.w.insert(c.w.end(), {0xc004105cu, static_cast<uint32_t>(handle), 0u, 1u, 0u, 0u});
	return SubmitAndWait(c.w);
}

// The listed program loses its store and keeps its picture; another one keeps both.
PSM_TEST(foliage_no_feedback_store) {
	CONF_START();
	PSM_CHECK(g_env);
	PSM_EQ(Counted(CONF_VS(vs_counted), "foliage_before"), 3u);
	PSM_CHECK(Flip());
	PSM_EQ(Counted(CONF_VS(vs_counted), "foliage_listed"), 0u);
	PSM_EQ(Counted(CONF_VS(vs_counted_too), "foliage_other"), 3u);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
