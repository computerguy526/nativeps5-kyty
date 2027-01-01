// psm-src: tests/psm/conf/conf_host.mm
// KYTY_DMA_PREFAULT_BASES_KB and KYTY_BDA_FAULT_NEIGHBOURS_KB (psm_heaps.h): what ONE dispatch reads through a pointer, far
// behind it, in memory that no shader was given yet. Own process: the words are read once. CONF_HEAPS=0 in the environment:
// without them (the cases fail: such a read gives 0).
#include "conf/conf_words.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>
using namespace Conf;

static const bool g_env = [] {
	const char* word = std::getenv("CONF_HEAPS");
	const bool  on   = word == nullptr || std::strcmp(word, "0") != 0;
	setenv("KYTY_DMA_PREFAULT_BASES_KB", on ? "16384" : "0", 1);
	setenv("KYTY_BDA_FAULT_NEIGHBOURS_KB", on ? "4096" : "0", 1);
	for (const char* other: {"KYTY_BACK_ADDRESS_BASES", "KYTY_BACK_ADDRESS_BASES_GFX", "KYTY_DMA_PREFAULT_EXTENT_KB"}) unsetenv(other);
	return true;
}();

namespace {

constexpr uint64_t Heap = ExtraBase + (8ull << 30u), Mapping = 65536;

// 64 KiB of ones.
void Map(uint64_t at) {
	PSM_CHECK(MapExtra(at, Mapping));
	for (uint32_t i = 0; i < Mapping / 4; i++) static_cast<uint32_t*>(Extra(at))[i] = 1;
	CpuWrote(at, Mapping);
}

// The sum of the 64 words `offset` bytes behind the pointer, as a dispatch sees them (64: right). table: it loads the pointer.
uint32_t Read(uint64_t pointer, uint64_t offset, bool table) {
	const auto                  groups = static_cast<uint32_t>(offset / 256 + 1);
	const uint32_t              words[4] = {static_cast<uint32_t>(pointer), static_cast<uint32_t>(pointer >> 32u), 0, 0};
	const uint64_t              out = Alloc(groups * 256, 256);
	const auto                  dst = W(BufferSharp(out, 4, groups * 64, F32_UINT));
	const std::vector<uint32_t> none {0u, 0u};
	Cmd                         c;
	if (table) {
		const uint64_t              at = Upload(words, sizeof words, 256);
		const std::vector<uint32_t> address {static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u)};
		c.Cs(Shader(0, cs_table_copy, std::size(cs_table_copy)), Words({address, none, dst}), 64, 1, 1, 1);
	} else {
		c.Cs(CONF_CS(cs_global_copy), Words({{words[0], words[1]}, none, dst, {0u}}), 64, 1, 1, 1);
	}
	c.Dispatch(groups, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, groups * 256);
	uint32_t sum = 0;
	for (uint32_t i = 0; i < 64; i++) sum += HostAs<uint32_t>(out)[(groups - 1) * 64 + i];
	return sum;
}

} // namespace

// The base of a heap that is mapped piece by piece, and the program looks far behind it.
PSM_TEST(heaps_behind_a_hole) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	Map(Heap);
	Map(Heap + (2u << 20u));
	PSM_EQ(Read(Heap, 2u << 20u, true), 64u);
}

// A piece that is mapped after the heap was walked, read at once.
PSM_TEST(heaps_piece_mapped_later) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const uint64_t heap = Heap + (1ull << 30u);
	Map(heap);
	PSM_EQ(Read(heap, 0, true), 64u);
	Map(heap + (4u << 20u));
	PSM_EQ(Read(heap, 4u << 20u, true), 64u);
}

// A base among the program's user data.
PSM_TEST(heaps_base_in_user_data) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const uint64_t heap = Heap + (2ull << 30u);
	Map(heap);
	Map(heap + (1u << 20u));
	PSM_EQ(Read(heap, 1u << 20u, false), 64u);
}

// A pointer that is no base: the first read finds nothing, but then what is around it is there.
PSM_TEST(heaps_first_touch_brings_its_window) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const uint64_t heap = Heap + (3ull << 30u);
	Map(heap);
	Map(heap + (1u << 20u));
	(void)Read(heap + 0x4000, 0, false);
	std::this_thread::sleep_for(std::chrono::milliseconds(20)); // (missing pages are looked for every 2 ms at most)
	PSM_EQ(Read(heap + 0x4000, 0, false), 64u);
	PSM_EQ(Read(heap + (1u << 20u) + 0x4000, 0, false), 64u);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
