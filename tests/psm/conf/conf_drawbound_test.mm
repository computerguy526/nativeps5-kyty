// psm-src: tests/psm/conf/conf_host.mm
// Draws with counts that the GPU reads from the game's memory. NPS5_PSM_CLAMP_DRAWS: a record with absurd ones draws
// nothing. NPS5_PSM_NATIVE_MESH_INDIRECT=3: where such draws are, an indirect mesh draw waits for its record as without it.
// Own process: the words are read once.
#include "conf/conf_case.h"

#include <cstdlib>
#include <vector>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_CLAMP_DRAWS", "1", 0);
	setenv("NPS5_PSM_NATIVE_MESH_INDIRECT", "3", 0);
	setenv("NPS5_PSM_MESH_SAFE", "1", 0); // (that mode is 0 without it)
	return true;
}();

namespace {

constexpr uint32_t Columns = 4, Wide = 16;
constexpr V4f      Colours[Columns] = {{{1, 0, 0, 1}}, {{0, 1, 0, 1}}, {{0, 0, 1, 1}}, {{1, 1, 0, 1}}};

// A kernel writes the words: the GPU reads them, nobody on the CPU has.
uint64_t ByGpu(Cmd& c, const std::vector<uint32_t>& words) {
	const auto     count = static_cast<uint32_t>(words.size());
	const uint64_t from = Upload(words.data(), count * 4u), to = Alloc(count * 4u, 256);
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(from, 4, count, F32_UINT)), W(BufferSharp(to, 4, count, F32_UINT)), {0u}}), 64, 1, 1, 1);
	c.Dispatch((count + 63u) / 64u, 1, 1);
	c.Barrier();
	return to;
}

// Column k of the target is filled by the indirect draw of record k, `stride` bytes after the one before it.
Image Draws(const char* name, const std::vector<std::vector<uint32_t>>& records, uint32_t stride) {
	const auto t = NewTarget(Columns * Wide, 16);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	std::vector<uint32_t> words(records.size() * stride / 4u, 0x7f7f7f7fu);
	for (size_t k = 0; k < records.size(); k++) std::copy(records[k].begin(), records[k].end(), words.begin() + static_cast<long>(k * stride / 4u));
	const uint64_t at = ByGpu(c, words);
	for (uint32_t k = 0; k < records.size(); k++) {
		c.Scissor(k * Wide, 0, Wide, 16);
		c.Vs(CONF_VS(vs_full), W({0.0f}));
		c.Ps(CONF_PS(ps_color), W({Colours[k].v[0], Colours[k].v[1], Colours[k].v[2], Colours[k].v[3]}));
		c.DrawIndirect(at, false, -1, -1, k * stride);
	}
	c.Scissor(0, 0, Columns * Wide, 16);
	return Render(c, t, name);
}

void Column(const char* file, int line, const Image& img, uint32_t k, bool drawn) {
	ExpectRect(file, line, img, k * Wide, 0, (k + 1) * Wide, 16, drawn ? Colours[k] : V4f {{0, 0, 0, 1}});
}

} // namespace

// Right, too many vertices, too many instances, right; records of 16, 20 and 32 bytes. (Without a bound the second alone
// keeps the GPU for more than five seconds.)
static void Bounded(uint32_t stride) {
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	// (Too many also for a draw whose record the CPU reads: the kernel can be done by then, as after a first pipeline's
	// compile. The bound of the GPU's records to the word: psm_ngg_test.)
	const auto img = Draws("drawn_records_are_bounded", {{3, 1, 0, 0}, {(1u << 24u) + 3u, 1, 0, 0}, {3, (1u << 20u) + 1u, 0, 0}, {3, 1, 0, 0}}, stride);
	Column(__FILE__, __LINE__, img, 0, true);
	Column(__FILE__, __LINE__, img, 1, false);
	Column(__FILE__, __LINE__, img, 2, false);
	Column(__FILE__, __LINE__, img, 3, true);
}
PSM_TEST(drawn_records_bounded_16) {
	CONF_START();
	Bounded(16);
}
PSM_TEST(drawn_records_bounded_20) {
	CONF_START();
	Bounded(20);
}
PSM_TEST(drawn_records_bounded_32) {
	CONF_START();
	Bounded(32);
}

// Right ones all draw, and none draws none.
PSM_TEST(drawn_records_that_are_right) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	for (const uint32_t stride: {16u, 20u, 32u}) {
		const auto img = Draws("drawn_records_that_are_right", {{3, 1, 0, 0}, {0, 1, 0, 0}, {3, 0, 0, 0}, {3, 2, 0, 0}}, stride);
		Column(__FILE__, __LINE__, img, 0, true);
		Column(__FILE__, __LINE__, img, 1, false);
		Column(__FILE__, __LINE__, img, 2, false);
		Column(__FILE__, __LINE__, img, 3, true);
	}
}

// A record that is written again between two draws of it: each draw has its own.
PSM_TEST(drawn_records_written_again) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const auto     t  = NewTarget(Columns * Wide, 16);
	const uint64_t to = Alloc(64, 256);
	Cmd            c  = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	for (uint32_t k = 0; k < Columns; k++) {
		const uint32_t record[] = {(k & 1) == 0 ? 3u : 0u, 1, 0, 0};
		c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(Upload(record, sizeof record), 4, 4, F32_UINT)), W(BufferSharp(to, 4, 4, F32_UINT)), {0u}}), 64, 1, 1, 1);
		c.Dispatch(1, 1, 1);
		c.Barrier();
		c.Scissor(k * Wide, 0, Wide, 16);
		c.Vs(CONF_VS(vs_full), W({0.0f}));
		c.Ps(CONF_PS(ps_color), W({Colours[k].v[0], Colours[k].v[1], Colours[k].v[2], Colours[k].v[3]}));
		c.DrawIndirect(to, false);
		c.Barrier();
	}
	c.Scissor(0, 0, Columns * Wide, 16);
	const auto img = Render(c, t, "drawn_records_written_again");
	for (uint32_t k = 0; k < Columns; k++) Column(__FILE__, __LINE__, img, k, (k & 1) == 0);
}

// An indirect mesh draw after a draw with counts of the GPU's: its own record is waited for (mode 3 alone would draw nothing
// the first time).
PSM_TEST(mesh_record_is_waited_for) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	const uint64_t none = ByGpu(c, {3, 0, 0, 0});
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_color), W({0, 0, 1, 1}));
	c.DrawIndirect(none, false);
	std::vector<Vertex> v;
	for (const auto& [x, y] : {std::pair<float, float> {-0.4f, 1}, {1, 1}, {-0.4f, -1}, {1, -1}}) v.push_back({{x, y, 0, 1}, {1, 0, 0, 1}}); // (left of -0.5 it draws none)
	const uint16_t idx[]  = {0, 1, 2, 2, 1, 3};
	const uint64_t record = ByGpu(c, {6, 1, 0, 0, 0});
	const auto     user   = VertexSharp(Upload(v.data(), v.size() * sizeof(Vertex)), 4, 0.0f);
	c.Vs(CONF_VS(vs_ngg), user);
	c.Ngg(static_cast<uint32_t>(user.size()), 256, 16, 48);
	c.Ps(CONF_PS(ps_attr), {0u});
	c.IndexBase(Upload(idx, sizeof idx), 6, 0);
	c.DrawIndirect(record, true);
	const auto img = Render(c, t, "mesh_record_is_waited_for");
	EXPECT_RECT(img, 20, 4, 60, 28, {{1, 0, 0, 1}});
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
