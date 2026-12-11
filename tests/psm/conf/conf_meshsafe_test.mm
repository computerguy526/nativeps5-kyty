// psm-src: tests/psm/conf/conf_host.mm
// NPS5_PSM_MESH_SAFE=1 (psm_records.h): the counts of draws that only the GPU reads are taken into memory of the renderer's
// behind the kernel that wrote them, and bounded: whatever the game's memory holds, the GPU is done soon, and what is right
// is drawn. Own process: the words are read once. NPS5_PSM_MESH_SAFE=0 in the environment: what it is like without (the
// GPU is busy for seconds, or the guard ends the process).
#include "conf/conf_records.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_PLAY", "0", 1); // (it forbids the mode below)
	setenv("NPS5_PSM_NATIVE_MESH_INDIRECT", "3", 1);
	const char* safe = std::getenv("NPS5_PSM_MESH_SAFE");
	setenv("NPS5_PSM_MESH_SAFE", safe != nullptr && std::strcmp(safe, "0") == 0 ? "0" : "1", 1);
	setenv("NPS5_PSM_GUARD_ON", "1", 1);
	setenv("NPS5_PSM_LABELS", "auto", 0);
	return true;
}();

// Counts that are too large in every way, between two that are right; seen for the first time, and known for a while.
PSM_TEST(safe_counts) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	// (All of them are too many also where the CPU reads them, which it can when the kernel is done by then.)
	const std::vector<Counts> bad {{3, 1, 0, 0},   {Huge, 1, 0, 0}, {3, 1100000, 0, 0},    {All, All, All, All}, {NotANumber, NotANumber, NotANumber, 0},
	                               {One, 1, 0, 0}, {3, All, 0, 0},  {0x80000000u, 2, 0, 0}, {1000000, 60000, 0, 0}, {3, 1, 0, 0}};
	for (const uint32_t stride: {16u, 20u, 32u}) {
		const Records r(stride, static_cast<uint32_t>(bad.size()), false);
		bool          slow = false;
		PSM_EQ(Frame(r, bad, slow, "safe_counts"), 1u | 1u << 9u);
		PSM_EQ(Frame(r, bad, slow), 1u | 1u << 9u);
		for (int frame = 0; frame < 12; frame++) {
			PSM_EQ(Frame(r, std::vector<Counts>(bad.size(), Counts {3, 1, 0, 0}), slow), 0x3ffu);
			PSM_CHECK(Flip());
		}
		PSM_EQ(Frame(r, bad, slow), 1u | 1u << 9u);
		PSM_CHECK(Flip());
		PSM_EQ(Frame(r, std::vector<Counts>(bad.size(), Counts {3, 1, 0, 0}), slow), 0x3ffu);
		PSM_CHECK(!slow);
	}
}

// Indices: no more than the index buffer has (6), wherever they start.
PSM_TEST(safe_indices) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const Records r(20, 8, true);
	bool          slow = false;
	const std::vector<Counts> records {{6, 1, 0, 0, 0}, {7, 1, 0, 0, 0}, {6, 1, 1, 0, 0}, {3, 1, 3, 0, 0}, {3, 1, All, 0, 0},
	                                   {NotANumber, 1, 0, 0, 0}, {Huge, 1, 0, 0, 0}, {3, 2, 0, 0, 0}};
	for (int frame = 0; frame < 3; frame++) {
		PSM_EQ(Frame(r, records, slow, frame == 0 ? "safe_indices" : nullptr), 1u | 1u << 3u | 1u << 7u);
	}
	PSM_CHECK(!slow);
}

// What a kernel writes counts from frame to frame, and what it writes last.
PSM_TEST(safe_counts_are_the_newest) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const Records r(20, 4, true);
	bool          slow = false;
	const Counts  on {3, 1, 0, 0, 0}, off {3, 0, 0, 0, 0};
	for (uint32_t frame = 0; frame < 20; frame++) {
		std::vector<Counts> records;
		for (uint32_t k = 0; k < 4; k++) records.push_back((frame >> k & 1u) != 0 ? on : off);
		PSM_EQ(Frame(r, records, slow), frame & 15u);
		if (frame % 3 == 2) PSM_CHECK(Flip());
	}
	// Twice in one frame, with a draw in between.
	static const auto t = NewTarget(16 * Wide, High);
	Cmd               c = Begin(t);
	Fill(c, Black);
	r.ByKernel(c, {on, off, on, off});
	r.Draw(c);
	r.ByKernel(c, {off, off, off, on});
	r.ByKernel(c, {off, on, off, off});
	r.Draw(c);
	PSM_EQ(Columns(Render(c, t, "safe_counts_are_the_newest"), 4), 7u);
}

// The game writes other things over the record before the GPU has drawn with it: the draw has what the kernel wrote.
PSM_TEST(safe_counts_overwritten_early) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const Records r(20, 2, true);
	bool          slow = false;
	const std::vector<Counts> right {{3, 1, 0, 0, 0}, {6, 2, 0, 0, 0}};
	PSM_EQ(Frame(r, right, slow), 3u); // (now its place is known)
	static const uint64_t busy = Alloc(4096 * 64 * 4, 65536);
	const auto            work = [](Cmd& c, int rounds) {
		c.Cs(CONF_CS(cs_loop), W(BufferSharp(busy, 4, 4096 * 64, F32_UINT)), 64, 1, 1, 1);
		for (int i = 0; i < rounds; i++) {
			c.Dispatch(65535, 1, 1);
			c.Barrier();
		}
	};
	int rounds = 1; // some 400 ms
	for (; rounds < 4096; rounds *= 2) {
		Cmd c;
		work(c, rounds);
		const auto start = Ms();
		PSM_CHECK(SubmitAndWait(c.w, 20000));
		if (const double took = Ms() - start; took > 100) {
			rounds = std::max(1, static_cast<int>(rounds * 400 / took));
			break;
		}
	}
	static const auto t = NewTarget(16 * Wide, High);
	Cmd               first = Begin(t);
	Fill(first, Black);
	work(first, rounds); // (the kernel is not done when the draws are recorded: the GPU reads the records)
	r.ByKernel(first, right);
	Cmd c = Begin(t); // (a submission of its own: the CPU sees the end of the first one)
	work(c, rounds);
	r.Draw(c);
	c.Barrier();
	const uint64_t copy = CopyOut(c, t);
	auto* const    host = HostAs<volatile uint32_t>(r.at);
	for (uint32_t i = 0; i < 10; i++) host[i] = 0;
	Submit(first.w);
	Submit(c.w);
	for (const double end = Ms() + 4000; host[5] != 6 && Ms() < end;) std::this_thread::sleep_for(std::chrono::microseconds(200));
	PSM_EQ(host[5], 6u); // the kernel has run, the draws have not
	for (uint32_t i = 0; i < 10; i++) host[i] = i % 5 < 2 ? Huge : All;
	Cmd end;
	PSM_CHECK(SubmitAndWait(end.w, 20000));
	PSM_EQ(Columns(Fetch(copy, t.w, t.h), 2), 3u);
	PSM_EQ(HostAs<uint32_t>(r.at)[0], Huge); // (it was the game that wrote last)
}

// A kernel that counts visible things into fifteen draws, as many as a number in the frame's memory says: the kernel of two
// freezes by its argument layout (32 bytes: count, instances, first, base, first instance, -, items, -).
PSM_TEST(safe_culling_kernel) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	constexpr uint32_t Count = 15;
	const Records      r(32, Count, true);
	const auto         t = NewTarget(16 * Wide, High);
	bool               slow = false;
	const auto         frame = [&](const std::vector<uint32_t>& items, const char* name) {
		std::vector<Counts> records;
		for (uint32_t k = 0; k < Count; k++) records.push_back({3, 0, 0, 0, 0, 0, items[k % items.size()], 0});
		const auto start = Ms();
		Cmd        c     = Begin(t);
		Fill(c, Black);
		r.ByKernel(c, records);
		c.Cs(CONF_CS(cs_cull), W(BufferSharp(r.at, 4, Count * 8, F32_UINT)), 64, 1, 1, 1);
		c.Dispatch(Count, 1, 1);
		c.Barrier();
		r.Draw(c);
		const auto img = Render(c, t, name);
		slow |= Ms() - start > 3000;
		return Columns(img, Count);
	};
	PSM_EQ(frame({1, 0, 100, 5000}, "safe_culling_kernel"), 0x5ddd & 0x7fffu); // (two in four of them more than none)
	PSM_EQ(frame({All, NotANumber, 40000000, 1}, nullptr), 0x888u);
	for (int i = 0; i < 12; i++) {
		PSM_EQ(frame({1, 2, 300}, nullptr), 0x7fffu);
		PSM_CHECK(Flip());
	}
	PSM_EQ(frame({All, NotANumber, 40000000, 1}, nullptr), 0x888u);
	PSM_CHECK(Flip());
	PSM_EQ(frame({1, 2, 300}, nullptr), 0x7fffu);
	PSM_CHECK(!slow);
}

// What it is for: a frame's indirect mesh draw waits for the GPU while the frame draws with records that are not known, and
// in a level's first 300 frames; after that it does not, and draws all the same.
PSM_TEST(safe_mesh_record_waits_no_more) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const auto counters = reinterpret_cast<const std::atomic<uint64_t>* (*)()>(Symbol("_ZN4Libs8Graphics3Psm11GetCountersEv"));
	PSM_CHECK(counters != nullptr);
	if (counters == nullptr) return;
	const auto          t = NewTarget(64, 32), other = NewTarget(4 * Wide, High);
	const Records       draws(20, 4, true), mesh(20, 1, true);
	std::vector<Vertex> v;
	for (const auto& [x, y] : {std::pair<float, float> {-0.4f, 1}, {1, 1}, {-0.4f, -1}, {1, -1}}) v.push_back({{x, y, 0, 1}, {1, 0, 0, 1}});
	const uint16_t idx[]  = {0, 1, 2, 2, 1, 3};
	const uint64_t list   = Upload(idx, sizeof idx);
	const auto     user   = VertexSharp(Upload(v.data(), v.size() * sizeof(Vertex)), 4, 0.0f);
	const auto     frame  = [&] { // the waits of one
		const auto before = counters()[1].load();
		Cmd        c      = Begin(other);
		Fill(c, Black);
		draws.ByKernel(c, {{3, 1, 0, 0, 0}, {6, 1, 0, 0, 0}, {3, 2, 0, 0, 0}, {3, 1, 3, 0, 0}});
		draws.Draw(c);
		mesh.ByKernel(c, {{6, 1, 0, 0, 0}});
		c.DrawDefaults();
		c.Color(0, t);
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		c.Viewport(64, 32);
		Fill(c, Black);
		c.Vs(CONF_VS(vs_ngg), user);
		c.Ngg(static_cast<uint32_t>(user.size()), 256, 16, 48);
		c.Ps(CONF_PS(ps_attr), {0u});
		c.IndexBase(list, 6, 0);
		c.DrawIndirect(mesh.at, true);
		const auto img = Render(c, t, nullptr);
		EXPECT_RECT(img, 20, 4, 60, 28, {{1, 0, 0, 1}});
		const auto waits = counters()[1].load() - before;
		PSM_CHECK(Flip());
		return waits;
	};
	uint64_t early = 0, late = 0, again = 0;
	for (int i = 0; i < 8; i++) early += frame() != 0;
	for (int i = 0; i < 330; i++) (void)frame();
	for (int i = 0; i < 8; i++) late += frame() != 0;
	PSM_CHECK(early >= 6); // (the kernel can be done by then)
	PSM_EQ(late, uint64_t {0});
	// A pause, as where a level is loaded: from the start.
	std::this_thread::sleep_for(std::chrono::milliseconds(400));
	for (int i = 0; i < 8; i++) again += frame() != 0;
	PSM_CHECK(again >= 6);
	late = 0;
	for (int i = 0; i < 330; i++) (void)frame();
	for (int i = 0; i < 8; i++) late += frame() != 0;
	PSM_EQ(late, uint64_t {0});
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
