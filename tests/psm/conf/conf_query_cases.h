// Occlusion queries as a game's own culling uses them: each query's 256 bytes are cleared with WRITE_DATA, EVENT_WRITE
// puts the begin and the end counters in, and a kernel of the same frame counts the pixels that passed. The queries are
// answered without the GPU ("visible"): the answer must be what the kernel reads, not the clear before it.
// The cases of conf_query_test.mm and conf_query_batch_test.mm: processes of their own, the words are read once.
#include "conf/conf_case.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_QUERY_ORDER", "1", 0);
	setenv("NPS5_PSM_THREADS", "2", 0);
	setenv("NPS5_PSM_OWNER_CHECK", "2", 0); // the process ends where the packets' thread touches what the stage uses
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

void answers_after_their_clear() {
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
void answers_of_every_frame() {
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
void cleared_stays_cleared() {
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
void answers_alone() {
	CONF_START();
	const uint64_t blocks = Alloc(Queries * Block, 256);
	Cmd            c;
	for (uint32_t q = 0; q < Queries; q++) Query(c, blocks + q * Block);
	const uint64_t out = Read(c, blocks);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(Visible(out), Queries);
}

// A level's frame: each query is cleared, then its boxes are drawn between its two counters, with other draws, labels
// and submits nobody waits for in between, and the clears and counters of other queries. Some queries are cleared and
// not asked. Run with NPS5_PSM_THREADS=2 NPS5_PSM_OWNER_CHECK=2 it dies where the packets' thread touches what the draw
// stage is using.
void answers_between_draws() {
	CONF_START();
	uint32_t   state = 0x1234567u;
	const auto rng   = [&](uint32_t n) {
		state ^= state << 13u;
		state ^= state >> 17u;
		state ^= state << 5u;
		return state % n;
	};
	const uint64_t blocks = Alloc(Queries * Block, 256);
	const uint64_t label  = Alloc(8, 8);
	const auto     t = NewTarget(64, 64), u = NewTarget(64, 64);
	Cmd            c = Begin(t);
	struct Expect { uint64_t out; uint32_t visible; };
	std::vector<Expect> expects;
	const auto draws = [&] {
		for (uint32_t i = rng(5); i != 0; i--) Fill(c, {{float(rng(256)) / 255.0f, 0.5f, 0.25f, 1}});
	};
	for (uint32_t frame = 0; frame < 24; frame++) {
		struct Step { uint8_t step; bool asked; };
		std::vector<Step> steps(Queries);
		for (auto& s : steps) s = {0, rng(8) != 0};
		uint32_t left = Queries, visible = 0;
		for (const auto& s : steps) visible += s.asked ? 1u : 0u;
		while (left != 0) {
			const uint32_t q = rng(Queries);
			auto&          s = steps[q];
			if (s.step == 3) continue;
			const uint64_t block = blocks + q * Block;
			if (s.step == 0) Clear(c, block);
			else if (s.asked) Counters(c, s.step == 1 ? block : block + 8);
			s.step++;
			if (s.step == 3) left--;
			draws();
			switch (rng(40)) {
				case 0: c.Label(label, frame * 1000u + q + 1u); break;
				case 1: // a submit nobody waits for
					c.Label(label, frame * 1000u + q + 1u);
					Submit(c.w);
					c = Begin(t);
					break;
				case 2: c.Barrier(); c.Color(0, u); break;
				case 3: c.Barrier(); c.Color(0, t); break;
				default: break;
			}
		}
		expects.push_back({Read(c, blocks), visible});
	}
	PSM_CHECK(SubmitAndWait(c.w));
	for (const auto& e : expects) PSM_EQ(Visible(e.out), e.visible);
}

// The blocks do not begin on 256 bytes: each ends in the next one's first. Frame after frame, some queries not asked (a
// clear is then all that is left), other memory around them, and a write of a part of one that is no clear.
void answers_of_unaligned_blocks() {
	CONF_START();
	const uint64_t memory = Alloc((Queries + 2) * Block, 256), blocks = memory + 64;
	const auto     fence  = [&](uint64_t at) { *HostAs<uint64_t>(at) = 0x1122334455667788ull; };
	fence(blocks - 8), fence(blocks + Queries * Block);
	CpuWrote(memory, (Queries + 2) * Block);
	uint64_t out[6];
	Cmd      c = Busy();
	for (uint32_t frame = 0; frame < 6; frame++) {
		for (uint32_t q = 0; q < Queries; q++) {
			Clear(c, blocks + q * Block);
			if (q % 6u == frame) continue;
			Counters(c, blocks + q * Block);
			Counters(c, blocks + q * Block + 8);
		}
		if (frame == 5) c.Packet(Pm4::IT_WRITE_DATA, {(2u << 8u) | (1u << 20u), static_cast<uint32_t>(blocks + 8), static_cast<uint32_t>(blocks >> 32u), 0u, 0u});
		out[frame] = Read(c, blocks);
	}
	PSM_CHECK(SubmitAndWait(c.w));
	for (uint32_t frame = 0; frame < 6; frame++) {
		const uint32_t unasked = (Queries - frame + 5u) / 6u;
		PSM_EQ(Visible(out[frame]), Queries - unasked - (frame == 5 ? 1u : 0u));
	}
	CpuReads(memory, (Queries + 2) * Block);
	PSM_EQ(*HostAs<uint64_t>(blocks - 8), 0x1122334455667788ull);
	PSM_EQ(*HostAs<uint64_t>(blocks + Queries * Block), 0x1122334455667788ull);
}

// More queries than one kernel writes, every frame.
void thousands() {
	CONF_START();
	constexpr uint32_t Many = 5000;
	const uint64_t     blocks = Alloc(Many * Block, 256);
	uint64_t           out[3];
	Cmd                c = Busy();
	for (auto& o : out) {
		for (uint32_t q = 0; q < Many; q++) Query(c, blocks + q * Block);
		o = Read(c, blocks + (Many - Queries) * Block);
	}
	const auto begin = std::chrono::steady_clock::now();
	PSM_CHECK(SubmitAndWait(c.w));
	std::fprintf(stderr, "     3 x %u queries: %.1f ms\n", Many,
	             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
	for (const auto o : out) PSM_EQ(Visible(o), Queries);
}

} // namespace
