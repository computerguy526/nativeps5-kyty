// psm-src: tests/psm/conf/conf_host.mm
// Occlusion queries as a game's own culling uses them: each query's 256 bytes are cleared with WRITE_DATA, EVENT_WRITE
// puts the begin and the end counters in, and a kernel of the same frame counts the pixels that passed. The queries are
// answered without the GPU ("visible"): the answer must be what the kernel reads, not the clear before it.
// Own process: the word is read once.
#include "conf/conf_case.h"

#include <cstdlib>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_QUERY_ORDER", "1", 0);
	return true;
}();

namespace {

constexpr uint32_t Queries = 40, Block = 256;

void Clear(Cmd& c, uint64_t block) {
	c.w.push_back(0xc0000000u | ((2u + Block / 4u) << 16u) | (Pm4::IT_WRITE_DATA << 8u));
	c.w.insert(c.w.end(), {(2u << 8u) | (1u << 20u), static_cast<uint32_t>(block), static_cast<uint32_t>(block >> 32u)});
	c.w.insert(c.w.end(), Block / 4u, 0u);
}
void Counters(Cmd& c, uint64_t address) {
	c.Packet(Pm4::IT_EVENT_WRITE, {0x39u | (1u << 8u), static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32u)});
}
void Query(Cmd& c, uint64_t block) {
	Clear(c, block);
	Counters(c, block);
	Counters(c, block + 8);
}
// The kernel: the queries' dwords as the GPU sees them now.
uint64_t Read(Cmd& c, uint64_t blocks) {
	const uint32_t n   = Queries * Block / 4u;
	const uint64_t out = Alloc(n * 4u, 256);
	c.Barrier();
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(blocks, 4, n, F32_UINT)), W(BufferSharp(out, 4, n, F32_UINT)), {0u}}), 64, 1, 1, 1);
	c.Dispatch(n / 64u, 1, 1);
	c.Barrier();
	return out;
}
// How many queries count pixels on every one of the 16 pairs.
uint32_t Visible(uint64_t out) {
	CpuReads(out, Queries * Block);
	const auto* v = HostAs<uint64_t>(out);
	uint32_t    n = 0;
	for (uint32_t q = 0; q < Queries; q++) {
		bool all = true;
		for (uint32_t db = 0; db < 16; db++) {
			const uint64_t begin = v[q * 32u + db * 2u], end = v[q * 32u + db * 2u + 1u];
			all = all && (begin >> 63u) != 0 && (end >> 63u) != 0 && end > begin;
		}
		n += all ? 1u : 0u;
	}
	return n;
}
// Work of the frame, recorded before the queries.
Cmd Busy() {
	const auto t = NewTarget(64, 64);
	Cmd        c = Begin(t);
	Fill(c, {{1, 0, 0, 1}});
	return c;
}

} // namespace

PSM_TEST(query_answers_after_their_clear) {
	CONF_START();
	PSM_CHECK(g_env);
	const uint64_t blocks = Alloc(Queries * Block, 256);
	Cmd            c      = Busy();
	for (uint32_t q = 0; q < Queries; q++) Query(c, blocks + q * Block);
	const uint64_t out = Read(c, blocks);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(Visible(out), Queries);
}

// The same blocks, frame after frame, the frames queued behind one another.
PSM_TEST(query_answers_of_every_frame) {
	CONF_START();
	const uint64_t blocks = Alloc(Queries * Block, 256);
	uint64_t       out[4];
	Cmd            c = Busy();
	for (auto& o : out) {
		for (uint32_t q = 0; q < Queries; q++) Query(c, blocks + q * Block);
		o = Read(c, blocks);
	}
	PSM_CHECK(SubmitAndWait(c.w));
	for (const auto o : out) PSM_EQ(Visible(o), Queries);
}

// Cleared again and not asked again: nothing is visible. And the bytes behind a block are nobody's but their owner's (the
// end counters start 8 bytes into it).
PSM_TEST(query_cleared_stays_cleared) {
	CONF_START();
	const uint64_t blocks = Alloc(Queries * Block + 64, 256);
	*HostAs<uint64_t>(blocks + Queries * Block) = 0x1122334455667788ull;
	CpuWrote(blocks + Queries * Block, 8);
	Cmd c = Busy();
	for (uint32_t q = 0; q < Queries; q++) Query(c, blocks + q * Block);
	const uint64_t first = Read(c, blocks);
	for (uint32_t q = 0; q < Queries; q++) Clear(c, blocks + q * Block);
	const uint64_t second = Read(c, blocks);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(Visible(first), Queries);
	PSM_EQ(Visible(second), 0u);
	CpuReads(blocks + Queries * Block, 8);
	PSM_EQ(*HostAs<uint64_t>(blocks + Queries * Block), 0x1122334455667788ull);
}

// Without anything recorded, the command processor does it all itself; a query is not lost there either.
PSM_TEST(query_answers_alone) {
	CONF_START();
	const uint64_t blocks = Alloc(Queries * Block, 256);
	Cmd            c;
	for (uint32_t q = 0; q < Queries; q++) Query(c, blocks + q * Block);
	const uint64_t out = Read(c, blocks);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(Visible(out), Queries);
}

// Draws between the queries: the events do not wait for the thread that records those (NPS5_PSM_THREADS=2). Passes begin
// and end meanwhile. Each answer is given many times over: what it touches must not be the other thread's.
PSM_TEST(query_answers_between_draws) {
	CONF_START();
	const uint64_t blocks = Alloc(Queries * Block, 256), v = Quad(-1, -1, 1, 1), w = Alloc(6 * 32, 256);
	const auto     t = NewTarget(64, 64), other = NewTarget(64, 64);
	for (uint32_t round = 0; round < 6; round++) {
		Cmd c = Begin(t);
		c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(v, 4, 48, F32_UINT)), W(BufferSharp(w, 4, 48, F32_UINT)), {0u}}), 64, 1, 1, 1);
		c.Dispatch(1, 1, 1);
		c.Barrier();
		for (uint32_t q = 0; q < Queries; q++) Clear(c, blocks + q * Block);
		const auto draws = [&](uint32_t q) {
			c.DrawDefaults();
			c.Viewport(64, 64);
			c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
			for (uint32_t i = 0; i < 6; i++) {
				c.Color(0, (q + i) % 2u == 0 ? other : t);
				c.Vs(CONF_VS(vs_pull), VertexSharp(w, 6));
				c.Ps(CONF_PS(ps_color), W({0.0f, 1.0f, 0.0f, 1.0f}));
				c.DrawAuto(6);
			}
		};
		for (uint32_t q = 0; q < Queries; q++) {
			draws(q);
			for (int i = 0; i < 100; i++) Counters(c, blocks + q * Block);
			draws(q);
			for (int i = 0; i < 100; i++) Counters(c, blocks + q * Block + 8);
		}
		const uint64_t out = Read(c, blocks);
		PSM_CHECK(SubmitAndWait(c.w));
		PSM_EQ(Visible(out), Queries);
		Cmd d;
		EXPECT_ALL(Render(d, t, "query_between_draws"), {{0, 1, 0, 1}});
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
