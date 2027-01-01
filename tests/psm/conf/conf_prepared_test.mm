// psm-src: tests/psm/conf/conf_host.mm
// NPS5_PSM_THREADS=3 (psm_stage.h): a draw's tables in the game's memory are read later than its packets, on a thread of their
// own. What the packets and the game then write there is not for that draw: a WRITE_DATA behind it, what the game does once
// a label has told it that the draw is done, or once sceAgcSuspendPoint has come back. Own process: the words are read once.
#include "conf/conf_case.h"

#include <cstdlib>
#include <vector>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_THREADS", "3", 0);
	setenv("NPS5_PSM_LABELS", "auto", 0);
	setenv("NPS5_PSM_FRAME_DONE", "0", 1); // (so that the suspend point does not wait for the GPU)
	setenv("NPS5_PSM_FLIP_NOW", "0", 1);
	return true;
}();

namespace {

constexpr uint32_t Cells = 64, Side = 8; // a row of them

// The V#s of a full-screen quad of one colour: what a vertex table holds.
std::vector<uint32_t> Table(V4f colour) {
	std::vector<Vertex> v;
	for (const auto& [x, y] : {std::pair<float, float> {-1, -1}, {1, -1}, {-1, 1}, {-1, 1}, {1, -1}, {1, 1}}) v.push_back({{x, y, 0, 1}, {colour.v[0], colour.v[1], colour.v[2], colour.v[3]}});
	const uint64_t at = Upload(v.data(), v.size() * sizeof(Vertex));
	return Words({W(BufferSharp(at, 32, 6, F32x4_FLOAT)), W(BufferSharp(at + 16, 32, 6, F32x4_FLOAT))});
}
const std::vector<uint32_t>& Colours(uint32_t i) {
	static const std::vector<uint32_t> two[] = {Table({{1, 0, 0, 1}}), Table({{0, 1, 0, 1}})};
	return two[i & 1u];
}
V4f Colour(uint32_t i) {
	static constexpr V4f two[] = {{{1, 0, 0, 1}}, {{0, 1, 0, 1}}};
	return two[i & 1u];
}

void Put(uint64_t table, const std::vector<uint32_t>& words) {
	std::memcpy(HostAs<uint32_t>(table), words.data(), words.size() * 4u);
	CpuWrote(table, words.size() * 4u);
}
void Spoil(uint64_t table) { Put(table, std::vector<uint32_t>(8, 0xffffffffu)); }

// `draws` draws into cell i with that table.
void Draws(Cmd& c, uint64_t table, uint32_t i, uint32_t draws) {
	static const uint32_t attribs[] = {0u | (311u << 5u), 1u | (311u << 5u)};
	static const uint64_t at        = Upload(attribs, sizeof attribs);
	static const uint64_t vs        = VertexTableShader(Sh::vs_table, std::size(Sh::vs_table), 0, 2, {0, 12});
	c.Scissor(i * Side, 0, Side, Side);
	c.Vs(vs, {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u), static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u)});
	c.Ps(CONF_PS(ps_attr), {0u});
	for (uint32_t k = 0; k < draws; k++) c.DrawAuto(6);
}
auto Row() { return NewTarget(Cells * Side, Side); }
void        Check(const Image& img) {
	uint32_t wrong = 0;
	for (uint32_t i = 0; i < Cells; i++) wrong += NearPixel(img.At(i * Side + Side / 2, Side / 2), Colour(i), 0.01f) ? 0 : 1;
	PSM_EQ(wrong, 0u);
}

void Suspend() {
	using Fn             = int (*)();
	static const auto fn = reinterpret_cast<Fn>(Entry("AgcSuspendPoint"));
	PSM_CHECK(fn != nullptr);
	if (fn != nullptr) (void)fn(), (void)fn(); // (the end of the submission before)
}

} // namespace

// The packets write the table anew before each draw: a pixel program's (a vertex table that packets write is read before they
// are done, with any number of threads).
PSM_TEST(prepared_between_writes) {
	CONF_START();
	PSM_CHECK(g_env);
	const auto     t     = Row();
	const uint64_t table = Alloc(64, 256), colours[] = {Upload(Colour(0).v, 16), Upload(Colour(1).v, 16)};
	Cmd            c     = Begin(t);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_cbuf_table), {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u)});
	for (uint32_t i = 0; i < Cells; i++) {
		const auto w = W(BufferSharp(colours[i & 1u], 16, 1, F32x4_FLOAT));
		c.WriteData(table, {w[0], w[1], w[2], w[3]});
		c.Barrier();
		c.Scissor(i * Side, 0, Side, Side);
		for (int k = 0; k < 3; k++) c.DrawAuto(3);
	}
	Check(Render(c, t, "prepared_between_writes"));
}

// The game uses the table for something else as soon as the label is there.
PSM_TEST(prepared_before_their_label) {
	CONF_START();
	const auto     t     = Row();
	const uint64_t table = Alloc(64, 256);
	for (uint32_t round = 0; round < 4; round++) {
		for (uint32_t i = 0; i < Cells; i++) {
			Put(table, Colours(i));
			Cmd c = Begin(t);
			Draws(c, table, i, 90);
			PSM_CHECK(SubmitAndWait(c.w));
			Spoil(table);
		}
	}
	Cmd c = Begin(t);
	Check(Render(c, t, "prepared_before_their_label"));
}

// ... or the suspend point has come back, while the GPU has not begun with the draws.
PSM_TEST(prepared_before_the_suspend_point) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	static const uint64_t busy  = Alloc(4096 * 64 * 4, 65536);
	const auto            t     = Row();
	const uint64_t        table = Alloc(64, 256);
	for (uint32_t i = 0; i < Cells; i++) {
		Put(table, Colours(i));
		Cmd c = Begin(t);
		if (i % 8 == 0) { // some milliseconds
			c.Cs(CONF_CS(cs_loop), W(BufferSharp(busy, 4, 4096 * 64, F32_UINT)), 64, 1, 1, 1);
			for (int k = 0; k < 60; k++) c.Dispatch(4096, 1, 1), c.Barrier();
		}
		Draws(c, table, i, 60);
		Submit(c.w);
		Suspend();
		Spoil(table);
	}
	Cmd c = Begin(t);
	Check(Render(c, t, "prepared_before_the_suspend_point"));
}

// What the CP thread reads between the draws (their vertex tables, the labels of wait packets) doesn't make it wait until
// the draws before are prepared, though some of them store (elsewhere).
PSM_TEST(prepared_beside_what_stores) {
	CONF_START();
	const auto waits = reinterpret_cast<uint64_t (*)()>(Symbol("_ZN4Libs8Graphics3Psm17CountPrepareWaitsEv"));
	if (!IsPsm() || waits == nullptr) { PsmTest::Skipped() = true; return; }
	const auto     t      = Row();
	const uint64_t stored = Alloc(64, 256), label = Alloc(8, 256);
	const auto     before = waits();
	Cmd            c      = Begin(t);
	for (uint32_t i = 0; i < Cells; i++) {
		c.Scissor(i * Side, 0, Side, Side);
		c.Vs(CONF_VS(vs_counted), W(BufferSharp(stored, 4, 1, F32_UINT)));
		c.Ps(CONF_PS(ps_color), W({0, 0, 1, 1}));
		c.DrawAuto(3);
		c.Label(label, i + 1);
		c.w.insert(c.w.end(), {0xc0053c00u, 0x13u, static_cast<uint32_t>(label), static_cast<uint32_t>(label >> 32u), i + 1, 0xffffffffu, 10u});
		Draws(c, Upload(Colours(i).data(), Colours(i).size() * 4, 64), i, 10);
	}
	PSM_CHECK(SubmitAndWait(c.w, 20000));
	PSM_CHECK(waits() - before < 8);
	Cmd r = Begin(t);
	Check(Render(r, t, "prepared_beside_what_stores"));
}

// The packets wait for what a draw's own vertex shader stores, where no draw has stored before and where the last one did.
PSM_TEST(prepared_wait_for_a_stored_word) {
	CONF_START();
	const auto t = Row();
	for (uint32_t round = 0; round < 2; round++) {
		Cmd c = Begin(t);
		for (uint32_t i = 0; i < Cells; i++) {
			static std::vector<uint64_t> words(Cells);
			if (round == 0) words[i] = Alloc(64, 256);
			c.Scissor(i * Side, 0, Side, Side);
			c.Vs(CONF_VS(vs_counted), W(BufferSharp(words[i], 4, 1, F32_UINT)));
			c.Ps(CONF_PS(ps_color), W({0, 0, 1, 1}));
			for (uint32_t k = 0; k < 20; k++) c.DrawAuto(3);
			c.w.insert(c.w.end(), {0xc0053c00u, 0x15u, static_cast<uint32_t>(words[i]), static_cast<uint32_t>(words[i] >> 32u), (round + 1) * 60u, 0xffffffffu, 10u});
			Draws(c, Upload(Colours(i).data(), Colours(i).size() * 4, 64), i, 3);
		}
		PSM_CHECK(SubmitAndWait(c.w, 20000));
		Cmd r = Begin(t);
		Check(Render(r, t, "prepared_wait_for_a_stored_word"));
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
