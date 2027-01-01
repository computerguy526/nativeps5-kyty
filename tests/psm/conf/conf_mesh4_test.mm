// psm-src: tests/psm/conf/conf_host.mm
// NPS5_PSM_NATIVE_MESH_INDIRECT=4 (meshdesign 12-13, the same-frame record): an indirect mesh draw whose record a kernel
// writes in the same frame, different every frame, draws what that frame's record says, as mode 0 does: through the
// proof (the first NPS5_PSM_MESH_PROVE draws of the site, on the CPU path) and after it (the GPU path). Own process: the
// words are read once. NPS5_CONF_MESH_MODE=3 NPS5_PSM_MESH_STEADY=0 NPS5_PSM_MESH_HOLD=32 in the environment: the negative
// control (mode 3 draws an older frame's record once its hold is over: this case fails there).
#include "conf/conf_records.h"

#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_PLAY", "0", 1);
	const char* mode = std::getenv("NPS5_CONF_MESH_MODE");
	setenv("NPS5_PSM_NATIVE_MESH_INDIRECT", mode != nullptr && *mode != 0 ? mode : "4", 1);
	setenv("NPS5_PSM_MESH_SAFE", "1", 1);
	setenv("NPS5_PSM_GUARD_ON", "1", 1);
	setenv("NPS5_PSM_MESH_START_MS", "250", 1);
	setenv("NPS5_PSM_LABELS", "auto", 0);
	return true;
}();

namespace {
// A kernel writes the words: the GPU reads them, nobody on the CPU has.
uint64_t ByGpu(Cmd& c, const std::vector<uint32_t>& words) {
	const auto     count = static_cast<uint32_t>(words.size());
	const uint64_t from = Upload(words.data(), count * 4u), to = Alloc(count * 4u, 256);
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(from, 4, count, F32_UINT)), W(BufferSharp(to, 4, count, F32_UINT)), {0u}}), 64, 1, 1, 1);
	c.Dispatch((count + 63u) / 64u, 1, 1);
	c.Barrier();
	return to;
}
// 0: nothing (an empty record), 1: the left quad (red), 2: the right quad (yellow).
void MeshFrame(const char* name, int what, uint64_t vertices, uint64_t indices, bool same_place, uint64_t& place) {
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	const std::vector<uint32_t> record = what == 0 ? std::vector<uint32_t> {0, 1, 3, 0, 0}
	                                     : what == 1 ? std::vector<uint32_t> {6, 1, 3, 0, 0}
	                                                 : std::vector<uint32_t> {6, 1, 3, 4, 0};
	if (same_place && place != 0) { // the game's ring: the same address every frame, written by its kernel
		const uint64_t from = Upload(record.data(), 20);
		c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(from, 4, 5, F32_UINT)), W(BufferSharp(place, 4, 5, F32_UINT)), {0u}}), 64, 1, 1, 1);
		c.Dispatch(1, 1, 1);
		c.Barrier();
	} else {
		place = ByGpu(c, record);
	}
	const auto user = VertexSharp(vertices, 8, 0.0f);
	c.Vs(CONF_VS(vs_ngg), user);
	c.Ngg(static_cast<uint32_t>(user.size()), 256, 16, 48);
	c.Ps(CONF_PS(ps_attr), {0u});
	c.IndexBase(indices, 9, 0);
	c.DrawIndirect(place, true);
	const auto img = Render(c, t, name);
	EXPECT_RECT(img, 21, 2, 30, 30, {{what == 1 ? 1.0f : 0.0f, 0, 0, 1}});
	EXPECT_RECT(img, 40, 2, 49, 30, {{what == 2 ? 1.0f : 0.0f, what == 2 ? 1.0f : 0.0f, 0, 1}});
	EXPECT_RECT(img, 54, 0, 64, 32, {{0, 0, 0, 1}});
}
} // namespace

// The record changes every frame (born, moving, empty, back), at the same address: every frame's picture is that frame's.
PSM_TEST(mesh_record_same_frame) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	std::vector<Vertex> v;
	for (uint32_t k = 0; k < 2; k++) {
		const float x0 = k == 0 ? -0.4f : 0.2f, x1 = x0 + 0.4f;
		for (const auto& [x, y] : {std::pair<float, float> {x0, 1}, {x1, 1}, {x0, -1}, {x1, -1}}) v.push_back({{x, y, 0, 1}, {1, static_cast<float>(k), 0, 1}});
	}
	const uint16_t idx[]    = {7, 7, 7, 0, 1, 2, 2, 1, 3};
	const uint64_t vertices = Upload(v.data(), v.size() * sizeof(Vertex)), indices = Upload(idx, sizeof idx);
	static const int seq[]  = {1, 2, 0, 2, 1, 1, 0, 0, 2, 1, 2, 0, 1, 2, 2, 0, 1, 0, 2, 1};
	uint64_t         place  = 0;
	for (int round = 0; round < 3; round++) { // 60 frames: past mode 3's hold (NPS5_PSM_MESH_HOLD=32 in the control)
		for (const int what : seq) {
			MeshFrame("mesh_record_same_frame", what, vertices, indices, true, place);
			PSM_CHECK(Flip());
			if (PsmTest::Failures() > 6) break;
		}
	}
	// A pause longer than NPS5_PSM_MESH_START_MS: the site proves itself again, the pictures stay right.
	std::this_thread::sleep_for(std::chrono::milliseconds(400));
	for (const int what : seq) {
		MeshFrame("mesh_record_same_frame", what, vertices, indices, true, place);
		PSM_CHECK(Flip());
		if (PsmTest::Failures() > 6) break;
	}
}

// A record whose first index + count is past the index buffer draws nothing in mode 4, and the next frame is right.
PSM_TEST(mesh_record_first_past_the_buffer) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const char* mode = std::getenv("NPS5_PSM_NATIVE_MESH_INDIRECT");
	if (mode == nullptr || std::strcmp(mode, "4") != 0) { PsmTest::Skipped() = true; return; }
	std::vector<Vertex> v;
	for (const auto& [x, y] : {std::pair<float, float> {-0.4f, 1}, {0, 1}, {-0.4f, -1}, {0, -1}}) v.push_back({{x, y, 0, 1}, {1, 0, 0, 1}});
	const uint16_t idx[]    = {0, 1, 2, 2, 1, 3, 0, 0, 0};
	const uint64_t vertices = Upload(v.data(), v.size() * sizeof(Vertex)), indices = Upload(idx, sizeof idx);
	for (int frame = 0; frame < 8; frame++) { // trusted after three
		const auto t = NewTarget(64, 32);
		Cmd        c = Begin(t);
		Fill(c, {{0, 0, 0, 1}});
		const bool                  past   = frame >= 5 && (frame & 1) != 0;
		const std::vector<uint32_t> record = past ? std::vector<uint32_t> {6, 1, 6, 0, 0} : std::vector<uint32_t> {6, 1, 0, 0, 0};
		const uint64_t              r      = ByGpu(c, record);
		const auto                  user   = VertexSharp(vertices, 4, 0.0f);
		c.Vs(CONF_VS(vs_ngg), user);
		c.Ngg(static_cast<uint32_t>(user.size()), 256, 16, 48);
		c.Ps(CONF_PS(ps_attr), {0u});
		c.IndexBase(indices, 9, 0);
		c.DrawIndirect(r, true);
		const auto img = Render(c, t, "mesh_record_first_past_the_buffer");
		if (frame >= 3) { // (while proving it is the CPU path's picture, as mode 0)
			EXPECT_RECT(img, 21, 2, 30, 30, {{past ? 0.0f : 1.0f, 0, 0, 1}});
		}
		PSM_CHECK(Flip());
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
