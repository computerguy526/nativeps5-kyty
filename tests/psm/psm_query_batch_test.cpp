// The memory of occlusion queries as they leave it (psm_query_batch.h), CPU only: against a plain memory.

#include "graphics/psm/psm_query_batch.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm;

namespace {

constexpr uint64_t Base = 0x500000000ull, Bytes = 64 * 256, Gpu = 0x9000000000ull;

struct Gpus {
	uint64_t at[QueryBatch::MostPieces];
	explicit Gpus(uint64_t address) {
		for (uint32_t i = 0; i < QueryBatch::MostPieces; i++) at[i] = Gpu + (QueryBatch::FirstPiece(address) + i) * 256u;
	}
};

// The kernel (psm_sync.mm psm_query_pieces) on `memory` (of [Base, +Bytes)).
void Run(const QueryBatch::Taken& taken, std::vector<uint32_t>& memory) {
	for (size_t i = 0; i < taken.pieces.size(); i++) {
		const auto& p = taken.pieces[i];
		PSM_EQ(p.address - Gpu, taken.guests[i]);
		for (uint32_t k = 0; k < 64; k++) {
			if ((p.mask >> k & 1u) != 0) memory.at((taken.guests[i] - Base) / 4u + k) = p.data[k];
		}
	}
}

uint32_t g_state = 0x2545f491u;
uint32_t Rng(uint32_t n) {
	g_state ^= g_state << 13u, g_state ^= g_state >> 17u, g_state ^= g_state << 5u;
	return g_state % n;
}

} // namespace

PSM_TEST(clears_and_counts_in_any_order) {
	for (uint32_t round = 0; round < 200; round++) {
		std::vector<uint32_t> expected(Bytes / 4u), memory;
		for (auto& w: expected) w = Rng(~0u);
		memory = expected;
		QueryBatch batch;
		const bool aligned = Rng(2) != 0;
		for (uint32_t step = 0; step < 100; step++) {
			const uint64_t block = Rng(60) * 256u + (aligned ? 0u : 4u * Rng(64) & ~1u);
			if (Rng(3) == 0) {
				batch.Write(Base + block, 256, nullptr, Gpus(Base + block).at);
				std::memset(expected.data() + block / 4u, 0, 256);
			} else {
				const uint64_t at    = block / 8u * 8u + Rng(2) * 8u;
				const uint64_t value = uint64_t {1} << 63u | Rng(~0u);
				batch.Count(Base + at, 16, value, Gpus(Base + at).at);
				for (uint32_t i = 0; i < 16; i++) std::memcpy(expected.data() + (at + i * 16u) / 4u, &value, 8);
			}
		}
		const auto taken = batch.Take();
		PSM_CHECK(batch.Empty() && !taken.pieces.empty());
		Run(taken, memory);
		PSM_CHECK(memory == expected);
		// What it says it writes is what it writes, or lies between two such dwords.
		std::vector<uint8_t> said(Bytes / 4u);
		uint64_t             last = 0;
		taken.ForEachRange([&](uint64_t address, uint64_t bytes) {
			PSM_CHECK(address >= last && address >= Base && address + bytes <= Base + Bytes && bytes != 0);
			last = address + bytes;
			for (uint64_t d = 0; d < bytes; d += 4u) said[(address - Base + d) / 4u] = 1;
		});
		for (size_t i = 0; i < taken.pieces.size(); i++) {
			for (uint32_t k = 0; k < 64; k++) {
				if ((taken.pieces[i].mask >> k & 1u) != 0) PSM_CHECK(said[(taken.guests[i] - Base) / 4u + k] != 0);
			}
		}
	}
}

PSM_TEST(a_row_of_queries_is_one_range) {
	QueryBatch batch;
	uint32_t   ranges = 0;
	for (uint32_t q = 0; q < 50; q++) {
		const uint64_t block = Base + 64 + q * 256u; // not on the pieces' borders
		PSM_CHECK(!batch.Touches(block + 192, 64)); // (the next piece)
		batch.Write(block, 256, nullptr, Gpus(block).at);
		PSM_CHECK(batch.Covers(block, 256) && batch.Covers(block + 8, 248) && !batch.Covers(block + 8, 256));
		batch.Count(block, 16, 1, Gpus(block).at);
		batch.Count(block + 8, 16, 2, Gpus(block + 8).at);
	}
	PSM_EQ(batch.Size(), size_t {51});
	batch.Take().ForEachRange([&](uint64_t address, uint64_t bytes) {
		ranges++;
		PSM_CHECK(address == Base + 64 && bytes == 50 * 256u);
	});
	PSM_EQ(ranges, 1u);
	PSM_CHECK(!batch.Touches(Base, Bytes));
}

// An end count's last qword ends with its block: the label behind the block is not touched.
PSM_TEST(the_dwords_behind_a_block) {
	QueryBatch batch;
	batch.Count(Base + 8, 16, ~uint64_t {0}, Gpus(Base + 8).at);
	uint64_t end = 0;
	batch.Take().ForEachRange([&](uint64_t address, uint64_t bytes) { end = address + bytes; });
	PSM_EQ(end, Base + 256);
	batch.Count(Base, 16, ~uint64_t {0}, Gpus(Base).at);
	batch.Take().ForEachRange([&](uint64_t address, uint64_t bytes) { end = address + bytes; });
	PSM_EQ(end, Base + 248);
}

PSM_TEST_MAIN()
