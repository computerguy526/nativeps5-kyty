// nps5 ryindirect: unit tests of KYTY_INDIRECT_GPU_ARGS (renderer/indirectGpuArgs.h) on synthetic
// data, no GPU. CMake target: indirect_gpu_args_tests.
//
// The model: guest memory (the backing), the buffer cache's GPU copy of the same bytes, the
// cache's GPU-dirty state and the sticky GPU-touched marks. A producer kernel stores (2,2,0) into
// a 4-record argument block, a classifier adds the tile count of each list to z with atomics, and
// four indirect consumers read the records (x=2, y=2, z=tiles; each takes its list entry from
// workgroup id z).
#include "graphics/guest_gpu/command_processor/indirectBase.h"
#include "graphics/host_gpu/renderer/indirectGpuArgs.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace Libs::Graphics;
using IndirectGpuArgs::Source;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                \
	do {                                                        \
		g_checks++;                                             \
		if (!(c)) {                                             \
			g_failed++;                                         \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c); \
		}                                                       \
	} while (0)

namespace {

constexpr uint64_t kBase   = 0x5000a1f700ull; // a 64-byte argument block (4 records of 16 bytes)
constexpr uint64_t kRecord = 16u;

struct Record {
	uint32_t x = 0, y = 0, z = 0, pad = 0;
};

// One guest range with its backing (CPU) copy and GPU copy, a byte-exact dirty flag per record
// and the sticky marks (the process-wide 1 KiB map the switch keeps).
struct Model {
	std::array<Record, 4> backing {};
	std::array<Record, 4> gpu {};
	std::array<bool, 4>   dirty {};

	// The 1x1x1 init kernel: a GPU store of (2,2,0) into every record.
	void Init() {
		for (uint32_t i = 0; i < 4; i++) {
			gpu[i]   = {2, 2, 0, 0};
			dirty[i] = true;
		}
		GpuTouched::g_indirect_args_pages.Mark(kBase, kBase + 4 * kRecord);
	}
	// The classifier: z += tiles[i] with atomics.
	void Classify(const std::array<uint32_t, 4>& tiles) {
		for (uint32_t i = 0; i < 4; i++) {
			gpu[i].z += tiles[i];
			dirty[i] = true;
		}
		GpuTouched::g_indirect_args_pages.Mark(kBase, kBase + 4 * kRecord);
	}
	// A download whose copy was taken while the records still held their (2,2,0) (queued before
	// the atomics landed, or a readback of an earlier frame): the dirty state is gone, the backing
	// holds the stale count. This is the state the title showed: "clean", backing 2x2x0.
	void StalePublish() {
		for (uint32_t i = 0; i < 4; i++) {
			backing[i] = {2, 2, 0, 0};
			dirty[i]   = false;
		}
	}
	// A correct download: the backing gets the GPU's bytes.
	void Publish() {
		for (uint32_t i = 0; i < 4; i++) {
			backing[i] = gpu[i];
			dirty[i]   = false;
		}
	}
	// The renderer's decision for record i: skipped (true) or dispatched with the GPU's count.
	struct Outcome {
		bool     skipped = false;
		uint32_t groups_z = 0; // what vkCmdDispatchIndirect consumes when dispatched
	};
	Outcome Dispatch(bool gate, uint32_t i) const {
		const uint64_t address = kBase + i * kRecord;
		const bool     clean   = !dirty[i];
		const bool     touched = IndirectGpuArgs::ArgsGpuTouched(address, 12);
		const auto     source  = IndirectGpuArgs::ChooseSource(gate, clean, touched);
		const auto&    b       = backing[i];
		Outcome        o;
		o.skipped  = IndirectGpuArgs::SkipEmpty(source, source == Source::Backing, b.x, b.y, b.z);
		o.groups_z = o.skipped ? 0 : gpu[i].z;
		return o;
	}
};

void ProducerConsumerChecks() {
	GpuTouched::g_indirect_args_pages.ResetForTest();
	Model m;
	const std::array<uint32_t, 4> tiles {1200, 310, 45, 7};

	// Ordered producer, dirty state intact: both modes dispatch with the GPU's counts.
	m.Init();
	m.Classify(tiles);
	for (uint32_t i = 0; i < 4; i++) {
		CHECK(!m.Dispatch(false, i).skipped && m.Dispatch(false, i).groups_z == tiles[i]);
		CHECK(!m.Dispatch(true, i).skipped && m.Dispatch(true, i).groups_z == tiles[i]);
	}

	// The title's state: reported clean, backing 2x2x0, GPU (2,2,N). Today (gate off) the
	// skip-empty decision drops every lighting dispatch; with the gate the GPU's count runs.
	m.StalePublish();
	for (uint32_t i = 0; i < 4; i++) {
		CHECK(m.Dispatch(false, i).skipped);
		const auto o = m.Dispatch(true, i);
		CHECK(!o.skipped && o.groups_z == tiles[i]);
	}

	// A frame with an empty list: z = 0 on the GPU, the dispatch runs with zero groups (the GPU
	// does nothing), not skipped from the backing.
	m.Init();
	m.Classify({0, 0, 3, 0});
	m.StalePublish();
	CHECK(!m.Dispatch(true, 0).skipped && m.Dispatch(true, 0).groups_z == 0);
	CHECK(!m.Dispatch(true, 2).skipped && m.Dispatch(true, 2).groups_z == 3);

	// A correct publication: the gate still prefers the GPU (same counts); gate off reads the
	// backing, which now agrees.
	m.Init();
	m.Classify(tiles);
	m.Publish();
	CHECK(!m.Dispatch(false, 1).skipped && m.Dispatch(false, 1).groups_z == tiles[1]);
	CHECK(!m.Dispatch(true, 1).skipped && m.Dispatch(true, 1).groups_z == tiles[1]);
}

void CpuWrittenArgsChecks() {
	GpuTouched::g_indirect_args_pages.ResetForTest();
	// A record only the CPU writes (never GPU-touched) with a zero count: still skipped with the
	// gate (the perf path of KYTY_SKIP_EMPTY_INDIRECT stays for CPU-written records).
	CHECK(IndirectGpuArgs::ChooseSource(true, true, false) == Source::Backing);
	CHECK(IndirectGpuArgs::SkipEmpty(Source::Backing, true, 0, 1, 1));
	CHECK(!IndirectGpuArgs::SkipEmpty(Source::Backing, true, 2, 2, 5));
	CHECK(!IndirectGpuArgs::SkipEmpty(Source::Backing, false, 0, 0, 0)); // unreadable: no skip
	CHECK(!IndirectGpuArgs::SkipEmpty(Source::Gpu, true, 0, 0, 0));
	// Not clean: the GPU decides in both modes.
	CHECK(IndirectGpuArgs::ChooseSource(false, false, false) == Source::Gpu);
	CHECK(IndirectGpuArgs::ChooseSource(true, false, true) == Source::Gpu);
	// Clean but touched: only the gate refuses the backing.
	CHECK(IndirectGpuArgs::ChooseSource(false, true, true) == Source::Backing);
	CHECK(IndirectGpuArgs::ChooseSource(true, true, true) == Source::Gpu);
}

void StickyMarkChecks() {
	GpuTouched::g_indirect_args_pages.ResetForTest();
	// A neighbouring CPU-written record 1 KiB away stays untouched; the GPU-written block's
	// records (and a record overlapping its last byte) are touched.
	GpuTouched::g_indirect_args_pages.Mark(kBase, kBase + 64);
	CHECK(IndirectGpuArgs::ArgsGpuTouched(kBase + 0x30, 12));
	CHECK(IndirectGpuArgs::ArgsGpuTouched(kBase - 8, 12));
	const uint64_t other_kib = (kBase & ~0x3ffull) + 0x400u;
	CHECK(!IndirectGpuArgs::ArgsGpuTouched(other_kib + 0x20, 12));
	// Sticky: a later CPU write or publication does not clear it (no API to clear but the test's).
	CHECK(IndirectGpuArgs::ArgsGpuTouched(kBase, 12));
	GpuTouched::g_indirect_args_pages.ResetForTest();
	CHECK(!IndirectGpuArgs::ArgsGpuTouched(kBase, 12));
}

// The argument address: SET_BASE in one command buffer, DISPATCH_INDIRECT in a later one (the CP
// resets between them and keeps the base), offsets at the documented 16-byte record stride.
void BaseScopeChecks() {
	IndirectBase::State cp;
	// Command buffer 1: SET_BASE (dispatch, shader_type 1) to the block's page.
	const uint64_t block_base = kBase & ~0xfffull;
	cp.Set(1u, IndirectBase::DecodeSetBaseAddr(static_cast<uint32_t>(block_base),
	                                           static_cast<uint32_t>(block_base >> 32u)));
	CHECK(cp.dispatch_base == block_base);
	// Command buffer 2: the CP reset at its first submission keeps the base.
	cp.OnReset();
	CHECK(IndirectBase::BaseUsable(cp.dispatch_base));
	// DISPATCH_INDIRECT data offsets 0x700, 0x710, 0x720, 0x730 address the four records.
	for (uint32_t i = 0; i < 4; i++) {
		const uint64_t args = cp.dispatch_base + 0x700u + i * kRecord;
		CHECK(args == kBase + i * kRecord);
		// The record lies inside the producer's 64-byte binding, not in the neighbouring struct
		// that follows it.
		CHECK(args >= kBase && args + 12 <= kBase + 64);
	}
	// The neighbouring struct (a float4 table right after the block) is never what a record at
	// these offsets reads.
	const uint64_t neighbour = kBase + 64;
	for (uint32_t i = 0; i < 4; i++) {
		CHECK(cp.dispatch_base + 0x700u + i * kRecord + 12 <= neighbour);
	}
	// A draw SET_BASE in between does not move the dispatch base.
	cp.Set(0u, 0x5000100000ull);
	CHECK(cp.dispatch_base == block_base);
	// The 64-bit inline form (0xc0021600) carries the full address; no base involved.
	const uint32_t w0 = static_cast<uint32_t>(kBase), w1 = static_cast<uint32_t>(kBase >> 32u);
	CHECK((w0 | (static_cast<uint64_t>(w1) << 32u)) == kBase);
}

// KYTY_DISPATCH_OVERLAP with the gate: the producer pair is never overlapped.
void OverlapChainChecks() {
	using Hazard::Range;
	IndirectGpuArgs::OverlapChain chain;
	int                           cb = 0, other_cb = 0;
	const void*                   buffer = &cb;

	// init kernel (writes the block), opens a chain.
	const std::vector<Range> init {{0, kBase, kBase + 64, true}};
	CHECK(chain.MustBreak(buffer, init, true)); // no chain yet in this buffer: nothing to join
	chain.Note(buffer, false, init, true);
	// classifier: atomics on the same block (write) + reads the tile image + writes four lists.
	const std::vector<Range> classify {{0, kBase, kBase + 64, true},
	                                   {0, 0x5100000000ull, 0x5100000000ull + 0xe100, false},
	                                   {0, 0x5000b00000ull, 0x5000b00000ull + 36720, true}};
	CHECK(chain.MustBreak(buffer, classify, true)); // WAW on the block: keep the barrier
	chain.Note(buffer, false, classify, true);      // (the break started a new chain)
	// A direct reader of a list right after the classifier: RAW.
	const std::vector<Range> reader {{0, 0x5000b00000ull, 0x5000b00000ull + 64, false}};
	CHECK(chain.MustBreak(buffer, reader, true));
	// An unrelated dispatch (disjoint ranges): may overlap.
	const std::vector<Range> unrelated {{0, 0x5200000000ull, 0x5200000000ull + 0x1000, true},
	                                    {0, 0x5200100000ull, 0x5200100000ull + 0x1000, false}};
	CHECK(!chain.MustBreak(buffer, unrelated, true));
	chain.Note(buffer, true, unrelated, true);
	CHECK(chain.Size() == 5);
	// Imprecise access (BDA, bindless): never overlapped.
	CHECK(chain.MustBreak(buffer, unrelated, false));
	// After an imprecise dispatch joins, the chain is poisoned: everything breaks.
	chain.Note(buffer, true, unrelated, false);
	const std::vector<Range> far {{0, 0x10000000ull, 0x10001000ull, false}};
	CHECK(chain.MustBreak(buffer, far, true));
	chain.Note(buffer, false, far, true); // new chain
	CHECK(!chain.MustBreak(buffer, unrelated, true));
	// Another command buffer: no knowledge of its chain, never overlapped.
	CHECK(chain.MustBreak(&other_cb, unrelated, true));
	// WAR: a writer of bytes the chain only read.
	IndirectGpuArgs::OverlapChain war;
	const std::vector<Range> read_only {{0, 0x5000, 0x6000, false}};
	war.Note(buffer, false, read_only, true);
	const std::vector<Range> writer {{0, 0x5800, 0x5900, true}};
	CHECK(war.MustBreak(buffer, writer, true));
	const std::vector<Range> reader2 {{0, 0x5800, 0x5900, false}};
	CHECK(!war.MustBreak(buffer, reader2, true)); // read after read
}

void WriterLogChecks() {
	IndirectGpuArgs::WriterLog log;
	auto o1 = log.Next();
	log.Note({0x1111000000000a11ull, kBase, kBase + 64, o1, 775, false}); // init
	auto o2 = log.Next();
	log.Note({0x2222000000000c1aull, kBase, kBase + 64, o2, 775, true}); // classifier atomics
	log.Note({0x2222000000000c1aull, 0x5000b00000ull, 0x5000b00000ull + 36720, o2, 775, false});
	auto o3 = log.Next();
	log.Note({0x1111ull, kBase + 64, kBase + 128, o3, 775, false}); // the neighbour only
	std::array<IndirectGpuArgs::Writer, 4> out {};
	const auto n = log.Find(kBase + 0x20, 12, out);
	CHECK(n == 2);
	CHECK(out[0].hash == 0x2222000000000c1aull && out[0].atomic); // newest first
	CHECK(out[1].hash == 0x1111000000000a11ull && !out[1].atomic);
	// A record past the block: only the neighbour's writer.
	CHECK(log.Find(kBase + 64, 12, out) == 1 && out[0].hash == 0x1111ull);
	// Ring wrap: the oldest entries go.
	for (size_t i = 0; i < IndirectGpuArgs::WriterLog::Capacity; i++) {
		log.Note({0x2222ull, 0x1000, 0x2000, log.Next(), 776, false});
	}
	CHECK(log.Find(kBase, 12, out) == 0);
	CHECK(log.Find(0x1800, 4, out) == 4); // capped by out.size()

	// The line names the GPU writers and the backing state.
	IndirectGpuArgs::Writer writers[2] = {
	    {0x2222000000000c1aull, kBase, kBase + 64, 10, 775, true},
	    {0x1111000000000a11ull, kBase, kBase + 64, 9, 775, false}};
	IndirectGpuArgs::LineInfo info;
	info.hash        = 0x3333000000000117ull;
	info.args        = kBase;
	info.backing[0]  = 2;
	info.backing[1]  = 2;
	info.backing_ok  = true;
	info.clean       = true;
	info.gpu_touched = true;
	info.ordinal     = 12;
	info.writers     = writers;
	const auto line  = IndirectGpuArgs::FormatLine(info);
	CHECK(line.find("[ryind] CS 0x3333000000000117") == 0);
	CHECK(line.find("backing 2x2x0 clean touched") != std::string::npos);
	CHECK(line.find("w[atomic 0x2222000000000c1a 0x5000a1f700+0x40 f775 -2 host 0x0+0x0 tick 0 q0]") != std::string::npos);
	CHECK(line.find("w[0x1111000000000a11") != std::string::npos);
	const uint32_t slot[8] = {2, 2, 1200, 0, 2, 2, 1200, 0};
	CHECK(IndirectGpuArgs::FormatGpu(slot) == " gpu 2x2x1200");
	info.writers = {};
	CHECK(IndirectGpuArgs::FormatLine(info).find("writers none") != std::string::npos);

	// Host identity: the consumer reads host buffer 0xb0 at 0x700; a writer bound to the same
	// buffer at the block's offset is the same memory, another buffer is an alias.
	IndirectGpuArgs::Writer same {0x2222000000000c1aull, kBase, kBase + 64, 10, 775, true,
	                              0xb0, 0x700, 41, false};
	IndirectGpuArgs::Writer alias {0x2222000000000c1aull, kBase, kBase + 64, 10, 775, true,
	                               0xc0, 0x700, 41, true};
	IndirectGpuArgs::Writer shifted {0x2222000000000c1aull, kBase, kBase + 64, 10, 775, true,
	                                 0xb0, 0x740, 41, false};
	info.host        = 0xb0;
	info.host_offset = 0x700 + 0x20;
	info.args        = kBase + 0x20;
	info.tick        = 42;
	info.gpu_tick    = 40;
	info.writers     = std::span<const IndirectGpuArgs::Writer>(&same, 1);
	auto l2          = IndirectGpuArgs::FormatLine(info);
	CHECK(l2.find(" host 0xb0+0x720 tick 42 done 40 q0") != std::string::npos);
	CHECK(l2.find("ALIAS") == std::string::npos && l2.find("OFFDIFF") == std::string::npos);
	info.writers = std::span<const IndirectGpuArgs::Writer>(&alias, 1);
	l2           = IndirectGpuArgs::FormatLine(info);
	CHECK(l2.find("host 0xc0+0x700 tick 41 q1 ALIAS]") != std::string::npos);
	info.writers = std::span<const IndirectGpuArgs::Writer>(&shifted, 1);
	CHECK(IndirectGpuArgs::FormatLine(info).find(" OFFDIFF]") != std::string::npos);
	const uint32_t block[16] = {2, 2, 9, 0, 2, 2, 0, 0, 2, 2, 49, 0, 2, 2, 1113, 0};
	CHECK(IndirectGpuArgs::FormatWords(block, 16) == "2,2,9,0,2,2,0,0,2,2,49,0,2,2,1113,0");
}

void ProbeRangeChecks() {
	GpuTouched::ProbeRanges probes;
	CHECK(!probes.Active() && probes.Find(0, ~0ull) == 0);
	CHECK(probes.Add(kBase + 0x30));  // block kBase
	CHECK(!probes.Add(kBase + 0x10)); // same block
	CHECK(probes.Active());
	CHECK(probes.Find(kBase + 0x38, kBase + 0x44) == kBase);
	CHECK(probes.Find(kBase - 0x100, kBase) == 0);     // ends right before the block
	CHECK(probes.Find(kBase + 0x40, kBase + 0x80) == 0); // the neighbouring struct
	CHECK(probes.Find(kBase - 0x1000, kBase + 0x1000) == kBase); // a page-wide upload
	for (uint64_t i = 1; i < GpuTouched::ProbeRanges::Capacity; i++) {
		CHECK(probes.Add(0x7000000000ull + i * 0x1000));
	}
	CHECK(!probes.Add(0x7100000000ull)); // full
	CHECK(probes.Find(0x7000000000ull + 5 * 0x1000, 0x7000000000ull + 5 * 0x1000 + 4) ==
	      0x7000000000ull + 5 * 0x1000);
}

void LogFilterChecks() {
	auto f = IndirectGpuArgs::LogFilter::Parse(nullptr, nullptr);
	CHECK(!f.Active() && !f.Wants(1));
	f = IndirectGpuArgs::LogFilter::Parse("3333000000000117,0x4444000000000117,,0", "8");
	CHECK(f.Active() && !f.all && f.hashes.size() == 2);
	CHECK(f.Wants(0x3333000000000117ull) && f.Wants(0x4444000000000117ull) && !f.Wants(0x1234));
	CHECK(f.limit == 8 && f.ShouldPrint(7) && !f.ShouldPrint(8) && f.ShouldPrint(256));
	f = IndirectGpuArgs::LogFilter::Parse("all", nullptr);
	CHECK(f.Active() && f.Wants(42) && f.limit == 48);
	f = IndirectGpuArgs::LogFilter::Parse("0", "");
	CHECK(!f.Active());
}

// Producer barrier + upload keep registry: a consumer registers its record block, a producer
// write marks it, and a later page upload of a stale backing leaves the block's bytes out.
void ArgsBlockChecks() {
	GpuTouched::ArgsBlocks blocks;
	CHECK(!blocks.Active());
	CHECK(blocks.Register(kBase + 0x20)); // consumer of record 2
	CHECK(!blocks.Register(kBase));       // same block
	CHECK(blocks.Active());
	// The init (stores) and the classifier (atomics) write the block at tick 588.
	CHECK(blocks.NoteWrite(kBase, kBase + 64, 588) == 1);
	CHECK(blocks.NoteWrite(0x5000b00000ull, 0x5000b08f70ull, 588) == 0); // a list: not a block
	std::array<uint64_t, 8> out {};
	// A 16 KiB page upload over the block at tick 595 (before the lighting): the block is recent.
	const uint64_t page = kBase & ~0x3fffull;
	CHECK(blocks.Recent(page, page + 0x4000, 595, 1024, out) == 1 && out[0] == kBase);
	// Long after the last producer write (no producer any more): uploads go through again.
	CHECK(blocks.Recent(page, page + 0x4000, 588 + 2000, 1024, out) == 0);
	// Not yet written by a producer: nothing kept.
	GpuTouched::ArgsBlocks fresh;
	(void)fresh.Register(kBase);
	CHECK(fresh.Recent(page, page + 0x4000, 10, 1024, out) == 0);
	// A tick before the write (an older recording): not kept.
	CHECK(blocks.Recent(page, page + 0x4000, 500, 1024, out) == 0);

	// The split: the page minus the 64-byte block, in two pieces.
	std::vector<std::pair<uint64_t, uint64_t>> parts;
	const uint64_t one[1] = {kBase};
	auto collect = [&](uint64_t a, uint64_t b) { parts.emplace_back(a, b); };
	CHECK(GpuTouched::SplitAroundBlocks(page, page + 0x4000, one, 1, collect) == 64);
	CHECK(parts.size() == 2 && parts[0] == std::make_pair(page, kBase) &&
	      parts[1] == std::make_pair(kBase + 64, page + 0x4000));
	// A copy that starts inside the block, one that is the block, one that misses it.
	parts.clear();
	CHECK(GpuTouched::SplitAroundBlocks(kBase + 0x20, kBase + 0x100, one, 1, collect) == 0x20);
	CHECK(parts.size() == 1 && parts[0] == std::make_pair(kBase + 64, kBase + 0x100));
	parts.clear();
	CHECK(GpuTouched::SplitAroundBlocks(kBase, kBase + 64, one, 1, collect) == 64 && parts.empty());
	parts.clear();
	CHECK(GpuTouched::SplitAroundBlocks(kBase + 64, kBase + 128, one, 1, collect) == 0);
	CHECK(parts.size() == 1 && parts[0] == std::make_pair(kBase + 64, kBase + 128));
	// Two adjacent blocks.
	parts.clear();
	const uint64_t two[2] = {kBase, kBase + 64};
	CHECK(GpuTouched::SplitAroundBlocks(page, page + 0x4000, two, 2, collect) == 128);
	CHECK(parts.size() == 2 && parts[1].first == kBase + 128);

	// The model: GPU (2,2,N) after the producer, a page upload of the stale (2,2,0) backing before
	// the consumer. Without the keep the consumer reads 0; with it, N.
	std::array<uint32_t, 16> gpu {2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 327, 0, 2, 2, 0, 0};
	const std::array<uint32_t, 16> backing {2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0};
	auto upload = [&](bool keep) {
		auto copy = gpu;
		std::array<uint64_t, 8> recent {};
		const auto n = keep ? blocks.Recent(page, page + 0x4000, 595, 1024, recent) : 0;
		(void)GpuTouched::SplitAroundBlocks(page, page + 0x4000, recent.data(), n,
		                                    [&](uint64_t a, uint64_t b) {
			                                    for (uint64_t x = std::max(a, kBase);
			                                         x < std::min(b, kBase + 64); x += 4) {
				                                    copy[(x - kBase) / 4] = backing[(x - kBase) / 4];
			                                    }
		                                    });
		return copy[10];
	};
	CHECK(upload(false) == 0);
	CHECK(upload(true) == 327);
}

} // namespace

int main() {
	ProducerConsumerChecks();
	CpuWrittenArgsChecks();
	StickyMarkChecks();
	BaseScopeChecks();
	OverlapChainChecks();
	WriterLogChecks();
	LogFilterChecks();
	ProbeRangeChecks();
	ArgsBlockChecks();
	std::printf("indirect_gpu_args_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
