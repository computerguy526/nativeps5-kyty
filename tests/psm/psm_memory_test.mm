// psm-src: tests/psm/psm_dispcap_stub.mm
// psm-src: tests/psm/psm_ptrcap_stub.cpp
// psm_memory.mm on synthetic memory: an arena laid out like the runtime's (host = guest + bias, holes,
// separately mapped neighbours), a store trap that calls HandleFault, and real GPU compute over it.
// No game, no other kyty code (psm_memory.mm is part of this translation unit).
#define PSM_MEMORY_TESTS 1
#include "graphics/psm/psm_memory.mm"
#include "psm_test.h"

#include <signal.h>
#include <thread>

namespace Guest {
uint64_t g_bias = 0;
uint64_t (*g_call_guest)(uint64_t, const uint64_t*) = nullptr;
} // namespace Guest

namespace M = Libs::Graphics::Psm::Memory;

namespace {

#define CHECK PSM_CHECK

constexpr uint64_t MB   = 1u << 20u;
constexpr uint64_t Base = 0x200000000ull;

std::atomic<uint64_t> g_tick {1}, g_done {0};
std::atomic<int>      g_traps {0}, g_waits {0};
bool                  g_trap_fail = false;

void Trap(int sig, siginfo_t* info, void*) {
	const auto host = reinterpret_cast<uint64_t>(info->si_addr);
	g_traps++;
	if (g_traps < 10000000 && host >= Guest::g_bias && M::HandleFault(host - Guest::g_bias, true)) return;
	signal(sig, SIG_DFL);
}

void MapGuest(uint64_t guest, uint64_t size, bool announce = true) {
	void* p = mmap(Guest::Ptr<void>(guest), size, PROT_READ | PROT_WRITE,
	               MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
	CHECK(p != MAP_FAILED);
	if (announce) M::OnMap(guest, size);
}
void UnmapGuest(uint64_t guest, uint64_t size) {
	M::OnUnmap(guest, size);
	CHECK(mmap(Guest::Ptr<void>(guest), size, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) !=
	      MAP_FAILED);
}

uint64_t Footprint() {
	task_vm_info_data_t    info {};
	mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
	task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &n);
	return info.phys_footprint;
}

NSString* const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct CopyArgs { device const uint* src; device uint* dst; uint words; };
kernel void copy(constant CopyArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
	if (i < a.words) a.dst[i] = a.src[i];
}
// Kyty's get_bda_pointer().
struct BdaArgs { device const ulong* table; device atomic_uint* faults; ulong guest; device uint* out; };
kernel void bda(constant BdaArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
	ulong address = a.guest + ulong(i) * 4096;
	uint  page    = uint(address >> 14);
	ulong base    = a.table[page];
	uint  value   = 0xdeadu;
	if (base == 0) {
		atomic_fetch_or_explicit(&a.faults[page >> 5], 1u << (page & 31), memory_order_relaxed);
	} else {
		value = *reinterpret_cast<device const uint*>(base + (address & 16383));
	}
	a.out[i] = value;
}
)";

id<MTLCommandBuffer> g_open; // a command buffer being recorded (StaleWords)
void CommitOpen() {
	const uint64_t tick = g_tick.fetch_add(1);
	if (g_open != nil) {
		M::CommitResidency();
		[g_open commit];
		[g_open waitUntilCompleted];
		CHECK(g_open.status == MTLCommandBufferStatusCompleted);
		g_open = nil;
	}
	g_done = tick;
}

struct Gpu {
	id<MTLDevice>               device;
	id<MTLCommandQueue>         queue;
	id<MTLComputePipelineState> copy, bda;

	void Run(id<MTLComputePipelineState> pipeline, const void* args, uint64_t bytes, uint64_t threads) {
		const auto up = M::Upload(args, bytes, 16);
		M::CommitResidency();
		id<MTLCommandBuffer>         cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
		[e setComputePipelineState:pipeline];
		[e setBuffer:up.buffer offset:up.offset atIndex:0];
		[e dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e endEncoding];
		const uint64_t tick = g_tick.fetch_add(1);
		[cb commit];
		[cb waitUntilCompleted];
		CHECK(cb.status == MTLCommandBufferStatusCompleted);
		g_done = tick;
	}
	void Copy(uint64_t src, uint64_t dst, uint64_t bytes) {
		const auto a = M::Resolve(src, bytes), b = M::Resolve(dst, bytes, M::Access::Write);
		CHECK(a && b && a.size == bytes && b.size == bytes);
		struct {
			uint64_t src, dst;
			uint32_t words, pad;
		} args {a.gpu_address, b.gpu_address, uint32_t(bytes / 4), 0};
		Run(copy, &args, sizeof(args), bytes / 4);
	}
	void Bda(uint64_t guest, uint32_t count, uint32_t* out, uint64_t out_guest) {
		id<MTLBuffer> table = M::BdaPageTable(), faults = M::BdaFaultBuffer();
		struct {
			uint64_t table, faults, guest, out;
		} args {table.gpuAddress, faults.gpuAddress, guest, M::Resolve(out_guest, count * 4, M::Access::Write).gpu_address};
		Run(bda, &args, sizeof(args), count);
		std::memcpy(out, Guest::Ptr<void>(out_guest), count * 4);
	}
};

uint32_t* Words(uint64_t guest) {
	return Guest::Ptr<uint32_t>(guest);
}
void Fill(uint64_t guest, uint64_t bytes, uint32_t seed) {
	for (uint64_t i = 0; i < bytes / 4; i++) Words(guest)[i] = seed + uint32_t(i);
}
bool Is(uint64_t guest, uint64_t bytes, uint32_t seed) {
	for (uint64_t i = 0; i < bytes / 4; i++) {
		if (Words(guest)[i] != seed + uint32_t(i)) return false;
	}
	return true;
}

// Mapped runs, clamping and which ranges share a window.
void TestResolve() {
	CHECK(!M::IsMapped(Base, 1));
	CHECK(!M::Resolve(Base, 4));
	CHECK(!M::Resolve(0, 4));
	CHECK(!M::Resolve(Base, 0));
	MapGuest(Base, 40 * MB);
	MapGuest(Base + 40 * MB, 8 * MB); // a neighbour mapped on its own
	MapGuest(Base + 50 * MB, 6 * MB); // after a 2 MiB hole
	CHECK(M::GetStats().mapped_ranges == 2);
	CHECK(M::IsMapped(Base + 39 * MB, 2 * MB));
	CHECK(!M::IsMapped(Base + 47 * MB, 2 * MB));
	CHECK(M::MappedSpan(Base + 47 * MB, 8 * MB) == MB);

	const auto a = M::Resolve(Base + 64, 1024);
	CHECK(a && a.size == 1024);
	CHECK(a.gpu_address == a.buffer.gpuAddress + a.offset);
	const auto b = M::Resolve(Base + 16 * MB - 1024, 1024); // same 16 MiB window
	CHECK(b.buffer == a.buffer && b.gpu_address - a.gpu_address == 16 * MB - 1024 - 64);
	CHECK(M::GpuAddress(Base + 64) == a.gpu_address);
	const auto made = M::GetStats().windows_made;
	(void)M::Resolve(Base + 4096, 8 * MB);
	CHECK(M::GetStats().windows_made == made); // cached
	const auto c = M::Resolve(Base + 15 * MB, 4 * MB); // over a window border
	CHECK(c && c.size == 4 * MB && c.offset + c.size <= c.buffer.length);
	// one buffer for each page: the window over the border replaced the one before it
	CHECK(M::Resolve(Base + 64, 1024).gpu_address + 15 * MB - 64 == c.gpu_address);
	CHECK(M::Resolve(Base + 18 * MB, 16).buffer == c.buffer);
	CHECK(a.buffer.length != 0 && a.buffer != c.buffer); // still there for the open tick
	const auto c2 = M::Resolve(Base + 15 * MB + 4096, 3 * MB);
	CHECK(c2.buffer == c.buffer);
	const auto d = M::Resolve(Base + 38 * MB, 6 * MB); // over two separate mappings
	CHECK(d && d.size == 6 * MB);
	const auto e = M::Resolve(Base + 46 * MB, 64 * MB); // runs into the hole: cut
	CHECK(e && e.size == 2 * MB);
	CHECK(e.offset + e.size <= e.buffer.length);
	CHECK(!M::Resolve(Base + 49 * MB, 16)); // in the hole
	const auto f = M::Resolve(Base + 50 * MB, 16);
	CHECK(f && f.size == 16);
	CHECK(M::GpuAddress(Base + 49 * MB) == 0);
	CHECK(M::Null() && M::Null().gpu_address != 0);
}

// Every page has one buffer, whatever ranges were asked for and in what order.
void TestOneBuffer(Gpu& gpu) {
	const uint64_t at = Base + (uint64_t {12} << 30u), bytes = 512 * MB;
	MapGuest(at, 200 * MB);
	MapGuest(at + 200 * MB, 56 * MB); // same run, another mapping
	MapGuest(at + 260 * MB, bytes - 260 * MB);
	uint64_t seed = 12345;
	const auto next = [&] { return seed = seed * 6364136223846793005ull + 1442695040888963407ull, seed >> 33u; };
	struct Range {
		uint64_t address, size;
	};
	std::vector<Range> ranges;
	for (int i = 0; i < 400; i++) {
		const uint64_t size = i % 10 == 0 ? 1 + next() % (20 * MB) : 1 + next() % 65536;
		ranges.push_back({at + next() % (bytes - 1), size});
		(void)M::Resolve(ranges.back().address, size);
		if (i % 50 == 0) {
			(void)M::BdaPageTable();
			g_done = g_tick.fetch_add(1);
			M::FrameEnd();
		}
		if (i == 200) { // a hole comes and goes
			UnmapGuest(at + 100 * MB, 3 * MB);
			MapGuest(at + 100 * MB, 3 * MB);
		}
	}
	(void)M::BdaPageTable();
	bool same = true, inside = true, table = true;
	for (const auto& r: ranges) (void)M::Resolve(r.address, r.size);
	M::FlushPendingBda(); // NPS5_PSM_WINDOW_BATCH=1: the table gets the new windows here
	const auto made = M::GetStats().windows_made;
	for (const auto& r: ranges) {
		const auto ref = M::Resolve(r.address, r.size);
		if (!ref) continue; // in the hole
		inside &= ref.offset + ref.size <= ref.buffer.length;
		same &= M::GpuAddress(r.address) == ref.gpu_address &&
		        M::GpuAddress(r.address + ref.size - 1) == ref.gpu_address + ref.size - 1;
		const uint64_t page = r.address >> 14u;
		table &= M::g_bda_table[page] == M::GpuAddress(page << 14u);
	}
	CHECK(same && inside && table);
	CHECK(M::GetStats().windows_made == made); // settled
	CHECK(M::GetStats().alias_ranges == 0 && M::GetStats().window_merges > 0);
	uint64_t end = 0;
	bool     apart = true;
	for (const auto& [base, w]: M::g_windows) {
		apart &= base == w->base && base >= end && w->end > base;
		end = w->end;
	}
	CHECK(apart);
	for (uint64_t p = at >> 14u; p < (at + bytes) >> 14u; p++) {
		const uint64_t entry = M::g_bda_table[p];
		table &= entry == 0 || entry == M::GpuAddress(p << 14u);
	}
	CHECK(table);
	// Written as part of a range over a border, read through a range inside one window and through
	// a pointer: the newest bytes, every time (two buffers over the pages would read old ones).
	if (gpu.copy == nil) return;
	const uint64_t src = Base + 22 * MB, out = Base + 24 * MB, over = at + 16 * MB - 65536;
	bool           fresh = true;
	for (uint32_t i = 0; i < 40; i++) {
		Fill(src, 131072, i * 100000);
		gpu.Copy(src, over, 131072);
		gpu.Copy(over + 65536, out, 4096);
		fresh &= Is(out, 4096, i * 100000 + 16384);
		uint32_t v[2] {};
		gpu.Bda(over + 65536, 1, v, out + 65536);
		fresh &= v[0] == i * 100000 + 16384;
	}
	CHECK(fresh);
	UnmapGuest(at, 256 * MB);
	UnmapGuest(at + 260 * MB, bytes - 260 * MB);
}

// NPS5_PSM_WINDOW_BATCH: a burst of new windows costs one residency commit, enters the table at the
// next CommitResidency, and a window replaced before that never enters it.
void TestBatchPublish(Gpu& gpu) {
	const uint64_t at = Base + (uint64_t {20} << 30u);
	MapGuest(at, 400 * MB);
	(void)M::BdaPageTable(); // the table is live
	M::SetBatchPublish(true);
	const auto before = M::GetStats();
	for (int i = 0; i < 8; i++) (void)M::Resolve(at + uint64_t(i) * 20 * MB + 64, 256);
	const auto mid = M::GetStats();
	CHECK(mid.windows_made - before.windows_made == 8);
	CHECK(mid.residency_commits - before.residency_commits == 0);
	uint32_t missing = 0;
	for (int i = 0; i < 8; i++) missing += M::g_bda_table[(at + uint64_t(i) * 20 * MB + 64) >> 14u] == 0;
	CHECK(missing == 8);
	// One of them is replaced by a larger window before the flush.
	(void)M::Resolve(at + 100 * MB, 30 * MB);
	M::CommitResidency();
	const auto after = M::GetStats();
	CHECK(after.residency_commits - mid.residency_commits <= 2);
	CHECK(after.window_flushes - before.window_flushes == 1);
	bool table = true;
	for (const auto& [base, w]: M::g_windows) {
		if (base < at || base >= at + 400 * MB) continue;
		table &= !w->pending;
		for (uint64_t a = base; a < w->end; a += 4 * MB) table &= M::g_bda_table[a >> 14u] == M::GpuAddress(a);
	}
	CHECK(table);
	CHECK(M::g_bda_pending.empty());
	// Still right for the GPU.
	if (gpu.bda != nil) {
		uint32_t v[2] {};
		Words(at + 64)[0] = 4242;
		gpu.Bda(at + 64, 1, v, Base + 5 * MB);
		CHECK(v[0] == 4242);
	}
	// A window the fault scan of CommitResidency makes is in the table when that commit's work runs.
	if (gpu.bda != nil) {
		const uint64_t far = Base + (uint64_t {30} << 30u), out = Base + 5 * MB;
		MapGuest(far, 16 * MB);
		uint32_t v[2] {};
		gpu.Bda(far, 1, v, out);
		CHECK(v[0] == 0xdead); // untouched when it was looked at
		Words(far)[0] = 91;
		g_done        = g_tick.fetch_add(1);
		std::this_thread::sleep_for(std::chrono::milliseconds(20)); // (the scan runs every 2 ms at most)
		M::CommitResidency();
		CHECK(M::g_bda_table[far >> 14u] != 0);
		gpu.Bda(far, 1, v, out);
		CHECK(v[0] == 91);
		UnmapGuest(far, 16 * MB);
	}
	M::SetBatchPublish(false);
	UnmapGuest(at, 400 * MB);
}

// DescribeAddress (the stall sampler's naming of a register value).
void TestDescribe() {
	const uint64_t at = Base + (uint64_t {28} << 30u);
	MapGuest(at, 64 * MB);
	Fill(at, 8 * MB, 3);
	const auto ref = M::Resolve(at + 2 * MB, 4096);
	CHECK(ref);
	const std::string in_window = M::DescribeAddress(at + 2 * MB);
	CHECK(in_window.find("in win 0x") != std::string::npos);
	const std::string view = M::DescribeAddress(reinterpret_cast<uint64_t>(ref.buffer.contents) + ref.offset);
	CHECK(view.find("view of win 0x") != std::string::npos);
	const std::string gap = M::DescribeAddress(at + 60 * MB); // mapped, no window made over it
	CHECK(gap.find("mapped") != std::string::npos || gap.find("in win") != std::string::npos);
	CHECK(M::DescribeAddress(0).empty());
	CHECK(M::DescribeAddress(uint64_t {1} << 50u).empty());
	UnmapGuest(at, 64 * MB);
}

uint64_t WindowBytesIn(uint64_t lo, uint64_t hi);
void     WriteList(const std::string& path, const std::vector<std::pair<uint64_t, uint64_t>>& v);

bool ListCovers(const std::vector<Libs::Graphics::Psm::Premap::Range>& list, uint64_t lo, uint64_t hi) {
	for (const auto& r: list) {
		if (r.lo <= lo && r.hi >= hi) return true;
	}
	return false;
}

// NPS5_PSM_PREMAP_ALL (entryhitch): a window the session made and lost again (idle) is still in the list it writes; windows
// the list makes ahead stay through the grace. Negative controls: the same without ALL / without grace.
void TestPremapAll() {
	const std::string path = std::string(std::getenv("TMPDIR") != nullptr ? std::getenv("TMPDIR") : "/tmp") + "/psm_premap_all_test.txt";
	const uint64_t    at   = Base + (uint64_t {44} << 30u);
	const auto        old_frames = M::g_resident_frames;
	const auto        old_budget = M::g_resident_budget;
	MapGuest(at, 64 * MB);
	Fill(at, 64 * MB, 9);
	for (const bool all: {false, true}) {
		WriteList(path, {});
		M::g_premap_all   = all;
		M::g_premap_grace = 0;
		M::SetPremap(path.c_str(), 16, 3072);
		M::g_resident_frames = 4;
		M::g_resident_budget = 0;
		CHECK(M::Resolve(at + 1 * MB, 4096)); // a window the game's draw asked for (a streaming burst)
		CHECK(WindowBytesIn(at, at + 2 * MB) != 0);
		for (int i = 0; i < 12; i++) M::FrameEnd(); // idle: evicted
		CHECK(WindowBytesIn(at, at + 2 * MB) == 0);
		const auto list = M::PremapCollect();
		CHECK(ListCovers(list, at + 1 * MB, at + 1 * MB + 4096) == all); // ALL keeps it; without ALL it is lost
	}
	// Grace: the list makes [at+16 MB, +32 MB) ahead; with grace 100 it outlives 4 idle flips, without grace it does not.
	for (const uint64_t grace: {uint64_t {0}, uint64_t {100}}) {
		for (int i = 0; i < 12; i++) M::FrameEnd(); // nothing left from before
		WriteList(path, {{at + 16 * MB, at + 32 * MB}});
		M::g_premap_all   = true;
		M::g_premap_grace = grace;
		M::SetPremap(path.c_str(), 16, 3072);
		M::g_resident_frames = 4;
		M::FrameEnd(); // made here
		bool made = WindowBytesIn(at + 16 * MB, at + 32 * MB) == 16 * MB;
		for (int i = 0; i < 3 && !made; i++) {
			M::FrameEnd();
			made = WindowBytesIn(at + 16 * MB, at + 32 * MB) == 16 * MB;
		}
		CHECK(made);
		for (int i = 0; i < 12; i++) M::FrameEnd();
		CHECK((WindowBytesIn(at + 16 * MB, at + 32 * MB) != 0) == (grace != 0));
		for (int i = 0; i < 120 && WindowBytesIn(at + 16 * MB, at + 32 * MB) != 0; i++) M::FrameEnd();
		CHECK(WindowBytesIn(at + 16 * MB, at + 32 * MB) == 0); // after the grace it is idle like any other
	}
	M::SetPremap(nullptr, 16, 3072);
	M::g_premap_all      = false;
	M::g_premap_grace    = 0;
	M::g_resident_frames = old_frames;
	M::g_resident_budget = old_budget;
	(void)std::remove(path.c_str());
	UnmapGuest(at, 64 * MB);
}

// NPS5_PSM_PREMAP: windows made at the flips from a remembered list.
uint64_t WindowBytesIn(uint64_t lo, uint64_t hi) {
	uint64_t n = 0;
	for (const auto& [base, w]: M::g_windows) {
		if (!w->alias && base < hi && w->end > lo) n += std::min(w->end, hi) - std::max(base, lo);
	}
	return n;
}

void WriteList(const std::string& path, const std::vector<std::pair<uint64_t, uint64_t>>& v) {
	FILE* f = std::fopen(path.c_str(), "w");
	for (const auto& [lo, hi]: v) std::fprintf(f, "0x%llx 0x%llx\n", lo, hi);
	std::fclose(f);
}

void TestPremap(Gpu& gpu) {
	const std::string path = std::string(std::getenv("TMPDIR") != nullptr ? std::getenv("TMPDIR") : "/tmp") + "/psm_premap_test.txt";
	const uint64_t at = Base + (uint64_t {40} << 30u);
	MapGuest(at, 96 * MB);
	Fill(at, 64 * MB, 7); // the game wrote the first 64 MB; the rest is untouched
	WriteList(path, {{at, at + 96 * MB}});
	// Paced: no flip makes more than its share, and untouched memory gets no window.
	M::SetPremap(path.c_str(), 16, 3072);
	CHECK(WindowBytesIn(at, at + 96 * MB) == 0);
	uint64_t biggest = 0, last = 0;
	for (int i = 0; i < 12; i++) {
		M::FrameEnd();
		const uint64_t now = WindowBytesIn(at, at + 96 * MB);
		biggest = std::max(biggest, now - last);
		last    = now;
	}
	CHECK(biggest <= 16 * MB);
	CHECK(last >= 64 * MB - 16 * MB); // (a touched piece may hold an untouched tail)
	CHECK(WindowBytesIn(at + 80 * MB, at + 96 * MB) == 0);
	CHECK(M::GetStats().premap_bytes >= 48 * MB);
	// What was made reads what the game wrote.
	if (gpu.bda != nil) {
		(void)M::BdaPageTable();
		M::CommitResidency();
		uint32_t v[2] {};
		gpu.Bda(at + 4096, 1, v, Base + 5 * MB);
		CHECK(v[0] == 7 + 1024);
	}
	// The game keeps writing while the flips make windows.
	std::atomic<bool> stop {false};
	std::thread       writer([&] {
		       for (uint32_t i = 0; !stop.load(); i++) Words(at + 32 * MB)[i % 4096] = 99 + i;
	});
	M::SetPremap(path.c_str(), 8, 3072);
	for (int i = 0; i < 20; i++) M::FrameEnd();
	stop = true;
	writer.join();
	CHECK(M::Resolve(at + 32 * MB, 4096).buffer != nil);
	// A budget stops it: the cap in all.
	const uint64_t at2 = at + (uint64_t {1} << 30u);
	MapGuest(at2, 64 * MB);
	Fill(at2, 64 * MB, 3);
	WriteList(path, {{at2, at2 + 64 * MB}});
	const uint64_t before = M::GetStats().premap_bytes;
	M::SetPremap(path.c_str(), 64, 20);
	for (int i = 0; i < 8; i++) M::FrameEnd();
	CHECK(M::GetStats().premap_bytes - before <= 20 * MB);
	CHECK(WindowBytesIn(at2, at2 + 64 * MB) <= 20 * MB);
	// Memory that is not there yet waits for the game, then is made.
	const uint64_t late = at + (uint64_t {2} << 30u);
	WriteList(path, {{late, late + 16 * MB}});
	M::SetPremap(path.c_str(), 16, 3072);
	for (int i = 0; i < 4; i++) M::FrameEnd();
	CHECK(WindowBytesIn(late, late + 16 * MB) == 0);
	MapGuest(late, 16 * MB);
	Fill(late, 16 * MB, 5);
	M::FrameEnd();
	CHECK(WindowBytesIn(late, late + 16 * MB) == 16 * MB);
	// A piece that has a window already costs nothing.
	const uint64_t made = M::GetStats().premap_bytes;
	M::SetPremap(path.c_str(), 16, 3072);
	M::FrameEnd();
	CHECK(M::GetStats().premap_bytes == made);
	// The list written again holds the old ranges and the windows now.
	WriteList(path, {{at2, at2 + 16 * MB}});
	M::SetPremap(path.c_str(), 16, 3072);
	const auto keep = M::PremapCollect();
	bool has_late = false, has_old = false;
	for (const auto& r: keep) {
		has_late |= r.lo <= late && r.hi >= late + 16 * MB;
		has_old |= r.lo <= at2 && r.hi >= at2 + 16 * MB;
	}
	CHECK(has_late && has_old);
	M::PremapWrite(keep);
	std::string text;
	if (FILE* f = std::fopen(path.c_str(), "r")) {
		char b[4096];
		for (size_t n; (n = std::fread(b, 1, sizeof(b), f)) > 0;) text.append(b, n);
		std::fclose(f);
	}
	CHECK(Libs::Graphics::Psm::Premap::Parse(text) == keep);
	// Off: no list, no windows.
	M::SetPremap(nullptr, 16, 3072);
	CHECK(M::g_premap_queue.Pending() == 0);
	(void)std::remove(path.c_str());
	UnmapGuest(late, 16 * MB);
	UnmapGuest(at2, 64 * MB);
	UnmapGuest(at, 96 * MB);
}

// psmconf's case: one command buffer writes the 64 KiB before a window border, then reads a range
// over the border that had no window. Returns the words read old.
uint32_t StaleWords(Gpu& gpu, uint64_t border, bool ordered) {
	MapGuest(border - 32 * MB, 64 * MB);
	const uint64_t src = Base + 22 * MB, out = Base + 24 * MB, a = border - 65536, b = border - 131072;
	Fill(src, 65536, 5000000);
	Fill(b, 262144, 1);
	(void)M::Resolve(border - 20 * MB, 16), (void)M::Resolve(border + 20 * MB, 16);
	g_done = g_tick.load() - 1;
	const auto encode = [&](uint64_t from, uint64_t to, uint64_t bytes) {
		struct {
			uint64_t src, dst;
			uint32_t words, pad;
		} args {from, to, uint32_t(bytes / 4), 0};
		const auto up = M::Upload(&args, sizeof(args), 16);
		M::CommitResidency();
		if (g_open == nil) g_open = [gpu.queue commandBuffer];
		id<MTLComputeCommandEncoder> e = [g_open computeCommandEncoder];
		[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
		[e setComputePipelineState:gpu.copy];
		[e setBuffer:up.buffer offset:up.offset atIndex:0];
		[e dispatchThreads:MTLSizeMake(bytes / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e endEncoding];
	};
	// the first dispatch reads A too, so that its lines are there
	encode(M::Resolve(a, 65536).gpu_address, M::Resolve(out + MB, 65536, M::Access::Write).gpu_address, 65536);
	encode(M::Resolve(src, 65536).gpu_address, M::Resolve(a, 65536, M::Access::Write).gpu_address, 65536);
	const auto over = ordered ? M::ResolveOrdered(b, 262144) : M::Resolve(b, 262144);
	CHECK(over && over.size == 262144);
	encode(over.gpu_address + 65536, M::Resolve(out, 65536, M::Access::Write).gpu_address, 65536);
	CommitOpen();
	uint32_t stale = 0;
	for (uint32_t i = 0; i < 16384; i++) stale += Words(out)[i] != 5000000 + i;
	UnmapGuest(border - 32 * MB, 64 * MB);
	g_done = g_tick.fetch_add(1);
	M::FrameEnd();
	return stale;
}

void TestOrdered(Gpu& gpu) {
	const uint64_t at = Base + (uint64_t {16} << 30u);
	// Waits only for pages that change buffer while they are being written.
	MapGuest(at, 64 * MB);
	g_done = g_tick.load() - 1;
	CHECK(M::Resolve(at, 16) && M::Resolve(at + 16 * MB, 16));
	M::MarkGpuWritten(at + 8 * MB, 4096);
	int waits = g_waits;
	CHECK(M::ResolveOrdered(at + 16 * MB - 65536, 131072)); // other pages: they stay behind
	CHECK(g_waits == waits && M::GpuAddress(at + 8 * MB) + 8 * MB - 65536 != M::GpuAddress(at + 16 * MB - 65536));
	CHECK(M::ResolveOrdered(at + 8 * MB, 4096)); // no change of buffer
	CHECK(g_waits == waits);
	CHECK(M::ResolveOrdered(at + 8 * MB, 12 * MB)); // these pages
	CHECK(g_waits == waits + 1);
	CHECK(M::GpuWriteTickAny(at, 16) == 0);
	M::MarkGpuWrittenAnywhere();
	CHECK(M::GpuWriteTick(at, 16) == 0); // the ranges asked for by every draw do not know it
	CHECK(M::GpuWriteTickAny(at, 16) == g_tick && M::GetStats().blind_queries > 0);
	waits = g_waits;
	CHECK(M::ResolveOrdered(at + 15 * MB, 20 * MB));
	CHECK(g_waits == waits + 1);
	CHECK(M::GpuWriteTickAny(at, 16) == 0); // completed by the wait
	CHECK(M::ResolveOrdered(at + 40 * MB, 4096) && !M::Resolve(at + 40 * MB, 4096).alias); // nothing had these
	CHECK(g_waits == waits + 1);
	UnmapGuest(at, 64 * MB);
	g_done = g_tick.fetch_add(1);
	M::FrameEnd();
	// A plain Resolve never waits; whoever used it can ask once whether pages moved under writes.
	MapGuest(at, 64 * MB);
	CHECK(M::Resolve(at, 16) && M::Resolve(at + 16 * MB, 16));
	(void)M::TakeUnorderedTick();
	CHECK(M::ResolveOrdered(at + 16 * MB - 65536, 65536) && M::TakeUnorderedTick() == 0);
	M::MarkGpuWritten(at + 16 * MB - 65536, 131072);
	waits = g_waits;
	CHECK(M::Resolve(at + 16 * MB - 65536, 131072) && g_waits == waits);
	CHECK(M::TakeUnorderedTick() == g_tick);
	CHECK(M::TakeUnorderedTick() == 0);
	CHECK(M::Resolve(at + 16 * MB - 65536, 131072) && M::TakeUnorderedTick() == 0); // it has its buffer now
	UnmapGuest(at, 64 * MB);
	g_done = g_tick.fetch_add(1);
	M::FrameEnd();
	if (gpu.copy == nil) return;
	uint32_t plain = 0, ordered = 0;
	for (int i = 0; i < 8; i++) {
		plain += StaleWords(gpu, at + 64 * MB + uint64_t(i) * 64 * MB, false);
		ordered += StaleWords(gpu, at + 1024 * MB + uint64_t(i) * 64 * MB, true);
	}
	std::printf("old words over a fresh border, of %d: Resolve %u, ResolveOrdered %u\n", 8 * 16384, plain, ordered);
	CHECK(ordered == 0);
	CHECK(M::GetStats().alias_ranges == 0);
}

// A large window gives up the pages of a range over its border, once; then they join.
void TestCut() {
	const uint64_t at = Base + (uint64_t {14} << 30u);
	MapGuest(at, 400 * MB);
	const auto big = M::Resolve(at, 160 * MB);
	CHECK(big && big.size == 160 * MB);
	const auto cuts = M::GetStats().windows_cut;
	const auto over = M::Resolve(at + 159 * MB, 4 * MB);
	CHECK(over && over.size == 4 * MB && M::GetStats().windows_cut == cuts + 1);
	CHECK(M::GpuAddress(at + 100 * MB) == big.gpu_address + 100 * MB); // the rest is as it was
	CHECK(M::GpuAddress(at + 159 * MB) == over.gpu_address);
	const auto made = M::GetStats().windows_made;
	CHECK(M::Resolve(at + 10 * MB, 100 * MB).gpu_address == big.gpu_address + 10 * MB);
	CHECK(M::Resolve(at + 160 * MB, MB).gpu_address == over.gpu_address + MB);
	CHECK(M::GetStats().windows_made == made);
	const auto mid = M::Resolve(at + 320 * MB - MB, 2 * MB);
	(void)mid;
	// both ranges again and again: they end up in one window
	for (int i = 0; i < 4; i++) {
		CHECK(M::Resolve(at, 160 * MB).size == 160 * MB);
		CHECK(M::Resolve(at + 159 * MB, 4 * MB).size == 4 * MB);
	}
	const auto settled = M::GetStats().windows_made;
	const auto whole   = M::Resolve(at, 160 * MB);
	CHECK(M::Resolve(at + 159 * MB, 4 * MB).gpu_address == whole.gpu_address + 159 * MB);
	CHECK(M::GetStats().windows_made == settled);
	// cut in the middle: both ends keep their buffer
	const auto wide = M::Resolve(at + 200 * MB, 180 * MB);
	CHECK(wide.size == 180 * MB);
	UnmapGuest(at, 400 * MB);
	CHECK(M::GpuAddress(at + 5 * MB) == 0);
	g_done = g_tick.fetch_add(1);
	const auto before = M::GetStats().residency_count;
	M::FrameEnd(); // out of the page table
	g_done = g_tick.fetch_add(1);
	M::FrameEnd(); // and, once nobody can have read it there, gone
	CHECK(M::GetStats().residency_count < before && M::GetStats().retired_bytes == 0);
	CHECK(M::GetStats().alias_ranges == 0);
}

// Windows nothing resolves leave, a shader pointer brings its one back, and that one stays.
void TestEviction(Gpu& gpu) {
	const uint64_t at = Base + (uint64_t {15} << 30u), out = Base + 5 * MB;
	MapGuest(at, 64 * MB);
	Words(at)[0] = 555, Words(at + 32 * MB)[0] = 777;
	CHECK(M::Resolve(at, 16) && M::Resolve(at + 32 * MB, 16));
	const auto frames = [&](int n, uint64_t keep) {
		for (int i = 0; i < n; i++) {
			if (keep != 0) (void)M::Resolve(keep, 16);
			g_done = g_tick.fetch_add(1);
			M::CommitResidency();
			M::FrameEnd();
		}
	};
	uint32_t v[2] {};
	(void)M::BdaPageTable();
	const auto evicted = M::GetStats().windows_evicted, bytes = M::GetStats().window_bytes;
	frames(130, at + 32 * MB);
	CHECK(M::GetStats().windows_evicted > evicted && M::GetStats().window_bytes < bytes);
	CHECK(M::g_bda_table[at >> 14u] == 0 && M::g_bda_table[(at + 32 * MB) >> 14u] != 0);
	if (gpu.copy != nil) {
		gpu.Bda(at + 32 * MB, 1, v, out); // in use: never left
		CHECK(v[0] == 777);
		gpu.Bda(at, 1, v, out);
		CHECK(v[0] == 0xdead); // missing this once
		M::FrameEnd();
		gpu.Bda(at, 1, v, out);
		CHECK(v[0] == 555);
		frames(260, 0);
		gpu.Bda(at, 1, v, out);
		CHECK(v[0] == 555); // it stayed
	}
	CHECK(M::Resolve(at + 32 * MB, 16)); // comes back when it is asked for
	UnmapGuest(at, 64 * MB);
}

void TestGpuCopy(Gpu& gpu) {
	Fill(Base + MB, MB, 1000);
	gpu.Copy(Base + MB, Base + 3 * MB, MB);
	CHECK(Is(Base + 3 * MB, MB, 1000));
	// over the window border, and over the two mappings
	Fill(Base + 15 * MB, 2 * MB, 77);
	gpu.Copy(Base + 15 * MB, Base + 39 * MB, 2 * MB);
	CHECK(Is(Base + 39 * MB, 2 * MB, 77));
	// CPU writes after the window exists are what the GPU sees, and the other way round
	Fill(Base + MB, MB, 5);
	gpu.Copy(Base + MB, Base + 50 * MB, MB);
	CHECK(Is(Base + 50 * MB, MB, 5));
	CHECK(!M::IsGpuWritten(Base + 50 * MB, MB)); // completed
	M::MarkGpuWritten(Base + 50 * MB, 4096);     // the open tick
	CHECK(M::IsGpuWritten(Base + 50 * MB + 4092, 4));
	CHECK(!M::IsGpuWritten(Base + 50 * MB + 4096, 4));
	const int waits = g_waits;
	CHECK(!M::ReadbackRange(Base + 50 * MB + 4096, 16));
	CHECK(M::ReadbackRange(Base + 50 * MB, 16));
	CHECK(g_waits == waits + 1);
	CHECK(!M::ReadbackRange(Base + 50 * MB, 16));
}

// The lock-free answers of GpuWriteTick never hide a pending write.
void TestPendingWrites() {
	const uint64_t at = Base + (uint64_t {3} << 30u);
	g_done            = g_tick.load() - 1;
	CHECK(M::GpuWriteTick(at, 4096) == 0);
	const uint64_t t1 = g_tick;
	M::MarkGpuWritten(at + 1000, 24);                      // tick t1
	M::MarkGpuWritten(at + 63 * MB + MB - 8, 2 * MB + 16); // over filter words
	g_tick = t1 + 1;
	M::MarkGpuWritten(at + 1000, 24); // the same range again, tick t1 + 1
	M::MarkGpuWritten(at + 300 * MB, 4);
	CHECK(M::GpuWriteTick(at + 1023, 1) == t1 + 1);
	CHECK(M::GpuWriteTick(at + 1024, 1) == 0);
	CHECK(M::GpuWriteTick(at + 999, 1) == 0 && M::GpuWriteTick(at, 4096) == t1 + 1);
	CHECK(M::GpuWriteTick(at + 64 * MB - 8, 1) == t1 && M::GpuWriteTick(at + 66 * MB + 7, 1) == t1);
	CHECK(M::GpuWriteTick(at + 66 * MB + 8, MB) == 0);
	CHECK(M::GpuWriteTick(at + 65 * MB, 4) == t1);
	CHECK(M::GpuWriteTick(at + 300 * MB + (uint64_t {1} << 30u), 4) == 0); // same filter bit, other memory
	CHECK(M::GpuWriteTick(at, uint64_t {4} << 30u) == t1 + 1);              // wider than the filter
	g_done = t1; // the first tick completed: only its writes go
	CHECK(M::GpuWriteTick(at + 65 * MB, 4) == 0);
	CHECK(M::GpuWriteTick(at + 1000, 4) == t1 + 1 && M::GpuWriteTick(at + 300 * MB, 4) == t1 + 1);
	g_done = t1 + 1;
	CHECK(M::GpuWriteTick(at, uint64_t {4} << 30u) == 0);
	// a write wider than the filter
	g_tick = t1 + 2;
	M::MarkGpuWritten(at, uint64_t {2} << 30u);
	CHECK(M::GpuWriteTick(at + 1777 * MB, 4) == t1 + 2 && M::GpuWriteTick(at - MB, 4) == 0);
	g_done = t1 + 2;
	g_tick = t1 + 3;
	// many writes of one open tick, at random places: each is found, its neighbours are not
	bool good = true;
	for (uint64_t i = 0; i < 2000; i++) M::MarkGpuWritten(at + i * 1234568, 64);
	for (uint64_t i = 0; i < 2000; i++) {
		good &= M::GpuWriteTick(at + i * 1234568 + 60, 4) == t1 + 3;
		good &= M::GpuWriteTick(at + i * 1234568 + 64, 4) == 0;
	}
	CHECK(good);
	const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	uint64_t       sum   = 0;
	g_done               = t1 + 3;
	g_tick               = t1 + 4;
	for (uint64_t i = 0; i < 200; i++) M::MarkGpuWritten(at + i * 65536, 64); // 13 MiB of writes
	for (uint64_t i = 0; i < 100000; i++) sum += M::GpuWriteTick(Base + (i % 512) * 4096, 64);
	std::printf("pending writes: %.1f ns a query with 200 pending (%llu)\n",
	            double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e5, sum);
	CHECK(sum == 0);
	g_done = t1 + 4;
	g_tick = t1 + 5;
}

void TestVersions(Gpu& gpu) {
	const uint64_t t = Base + 8 * MB;
	Fill(t, MB, 3);
	const auto v0 = M::Version(t, MB), e0 = M::Epoch();
	CHECK(v0 != 0 && M::Version(t, MB) == v0 && M::PeekVersion(t, MB) == v0);
	const int traps = g_traps;
	Words(t + 300000)[0] = 42; // a trapped store
	CHECK(g_traps == traps + 1);
	CHECK(Words(t + 300000)[0] == 42);
	CHECK(M::Epoch() != e0);
	const auto v1 = M::Version(t, MB);
	CHECK(v1 > v0);
	// Before the range is armed again a second store does not trap; after Version() it does.
	Words(t + 300004)[0] = 43;
	CHECK(g_traps == traps + 2);
	const auto v2 = M::Version(t, MB);
	CHECK(v2 > v1);
	Words(t + MB)[0] = 1; // just behind the range: its page is not watched
	CHECK(g_traps == traps + 2);
	CHECK(M::PeekVersion(t, MB) == v2);
	// Reads do not trap.
	CHECK(Words(t + 16384)[0] == 3 + 4096);
	CHECK(g_traps == traps + 2);
	// A lone store leaves the neighbour pages alone; a walk over 1 MiB faults a few times only.
	(void)M::Version(t, MB);
	const auto next = M::PeekVersion(t + 8 * 16384, 16384);
	Words(t + 7 * 16384)[5] = 9;
	CHECK(M::PeekVersion(t + 8 * 16384, 16384) == next);
	(void)M::Version(t, MB);
	const int before = g_traps;
	for (uint64_t o = 0; o < MB; o += 4096) Words(t + o)[1] = 9;
	CHECK(g_traps - before >= 2 && g_traps - before <= 12);
	// GPU writes: into a watched (read-only) guest page, no trap, version advances.
	const auto v3 = M::Version(t, MB);
	Fill(Base + MB, MB, 900);
	const int quiet = g_traps;
	gpu.Copy(Base + MB, t, MB);
	CHECK(g_traps == quiet);
	CHECK(M::Version(t, MB) > v3);
	CHECK(Is(t, MB, 900));
	// The GPU reads a watched range.
	gpu.Copy(t, Base + 20 * MB, MB);
	CHECK(Is(Base + 20 * MB, MB, 900));
	// A window made while its pages are watched still lets the GPU write.
	MapGuest(Base + 128 * MB, 16 * MB);
	(void)M::Version(Base + 128 * MB, MB);
	gpu.Copy(t, Base + 128 * MB, MB);
	CHECK(Is(Base + 128 * MB, MB, 900));
	// Writes around the trap.
	const auto v4 = M::Version(t, MB);
	CHECK(M::NoteCpuWrite(t + 4096, 16));
	CHECK(M::Version(t, MB) > v4);
	const uint32_t word = 0x1234;
	const auto     v5   = M::Version(t, MB);
	CHECK(M::Write(t + 128, &word, 4));
	CHECK(M::Version(t, MB) > v5);
	uint32_t back = 0;
	CHECK(M::Read(t + 128, &back, 4) && back == word);
	CHECK(!M::Read(Base + 48 * MB - 4, (uint64_t[1]) {}, 8));
	CHECK(!M::Write(Base + 48 * MB, &word, 4));
	CHECK(!M::NoteCpuWrite(Base + 30 * MB, MB)); // never watched
}

void TestUnmap(Gpu& gpu) {
	const uint64_t r = Base + 256 * MB;
	MapGuest(r, 32 * MB);
	Fill(r, MB, 11);
	gpu.Copy(r, Base + 4 * MB, MB);
	CHECK(Is(Base + 4 * MB, MB, 11));
	const auto v       = M::Version(r, MB);
	const auto windows = M::GetStats().windows;
	const auto old     = M::Resolve(r, 16);
	UnmapGuest(r, 16 * MB);
	CHECK(M::GetStats().windows < windows);
	CHECK(!M::Resolve(r, 16));
	CHECK(!M::IsMapped(r, 16) && M::IsMapped(r + 16 * MB, 16 * MB));
	CHECK(M::Resolve(r + 16 * MB, 16));
	CHECK(old.buffer.length != 0); // still alive: its tick is open
	MapGuest(r, 16 * MB);          // new memory at the same address
	Fill(r, MB, 2222);             // not trapped any more
	CHECK(M::Version(r, MB) > v);
	gpu.Copy(r, Base + 4 * MB, MB);
	CHECK(Is(Base + 4 * MB, MB, 2222));
	const auto residents = M::GetStats().residency_count;
	M::FrameEnd();
	CHECK(M::GetStats().residency_count < residents); // the retired windows left
	// a hole in the middle of a mapping
	UnmapGuest(r + 4 * MB, 4 * MB);
	CHECK(M::Resolve(r + 3 * MB, 4 * MB).size == MB);
	CHECK(M::Resolve(r + 8 * MB, MB).size == MB);
	gpu.Copy(r, r + 8 * MB, MB);
	CHECK(Is(r + 8 * MB, MB, 2222));
}

void TestBda(Gpu& gpu) {
	const uint64_t out = Base + 5 * MB;
	uint32_t       v[64] {};
	for (int i = 0; i < 64; i++) Words(Base + 2 * MB + uint64_t(i) * 4096)[0] = 100 + uint32_t(i);
	gpu.Bda(Base + 2 * MB, 64, v, out);
	bool good = true;
	for (int i = 0; i < 64; i++) good &= v[i] == 100 + uint32_t(i);
	CHECK(good);
	// A mapping in another 4 GiB of addresses: touched later, found through the fault bitmap.
	const uint64_t far = Base + (uint64_t {9} << 30u);
	MapGuest(far, 16 * MB);
	gpu.Bda(far, 4, v, out);
	CHECK(v[0] == 0xdead); // untouched when it was looked at
	Words(far)[0] = 77;
	M::FrameEnd();
	CHECK(M::GetStats().bda_faults >= 1);
	gpu.Bda(far, 1, v, out);
	CHECK(v[0] == 77);
	// Guest addresses that are not mapped stay missing, anywhere in the 40 bits.
	gpu.Bda(Base + 49 * MB, 1, v, out);
	CHECK(v[0] == 0xdead);
	gpu.Bda(0xFFFFFF0000ull, 1, v, out);
	CHECK(v[0] == 0xdead);
	M::FrameEnd();
	const auto frame = [] {
		g_done = g_tick.fetch_add(1);
		M::FrameEnd();
	};
	// Unmapped: gone from the table, but not before what was recorded until now has completed.
	UnmapGuest(far, 16 * MB);
	CHECK(M::g_bda_table[far >> 14u] != 0);
	frame();
	CHECK(M::g_bda_table[far >> 14u] == 0);
	gpu.Bda(far, 1, v, out);
	CHECK(v[0] == 0xdead);
	// Part of a 16 MiB piece unmapped: the rest stays visible all the time.
	UnmapGuest(Base + 12 * MB, MB);
	CHECK(M::g_bda_table[(Base + 2 * MB) >> 14u] != 0);
	gpu.Bda(Base + 2 * MB, 1, v, out);
	CHECK(v[0] == 100);
	frame();
	gpu.Bda(Base + 2 * MB, 1, v, out);
	CHECK(v[0] == 100);
	gpu.Bda(Base + 12 * MB, 1, v, out);
	CHECK(v[0] == 0xdead);
}

void TestUpload(Gpu& gpu) {
	const uint32_t data[4] = {1, 2, 3, 4};
	const auto     a = M::Upload(data, sizeof(data), 256), b = M::Upload(data, sizeof(data), 256);
	CHECK(a.cpu != nullptr && a.offset % 256 == 0 && b.offset % 256 == 0 && a.offset != b.offset);
	CHECK(b.gpu_address - a.gpu_address == b.offset - a.offset);
	const auto big = M::Alloc(6 * MB);
	CHECK(big.buffer.length >= 6 * MB);
	// 100 MB through the ring with every tick completed: a few chunks only.
	const auto chunks = M::GetStats().upload_chunks;
	for (int i = 0; i < 100; i++) {
		(void)M::Alloc(MB);
		g_done = g_tick.fetch_add(1);
	}
	CHECK(M::GetStats().upload_chunks - chunks <= 4);
	// nothing completes: chunks are not reused
	std::vector<uint64_t> seen;
	for (int i = 0; i < 8; i++) {
		const auto r = M::Alloc(4 * MB);
		CHECK(std::find(seen.begin(), seen.end(), r.gpu_address) == seen.end());
		seen.push_back(r.gpu_address);
	}
	// Residency: no change, no commit.
	M::CommitResidency();
	const auto commits = M::GetStats().residency_commits;
	for (int i = 0; i < 10; i++) {
		(void)M::Resolve(Base + 64, 1024);
		M::CommitResidency();
	}
	CHECK(M::GetStats().residency_commits == commits);
	(void)gpu;
}

// Guest threads map, unmap and store while the recording thread resolves and asks for versions.
void TestThreads() {
	std::atomic<bool>     stop {false};
	std::atomic<uint64_t> stores {0}, maps {0};
	const uint64_t        a = Base + 1024 * MB, b = Base + 1280 * MB;
	MapGuest(a, 32 * MB);
	std::vector<std::thread> threads;
	for (int t = 0; t < 2; t++) {
		threads.emplace_back([&, t] {
			for (uint64_t i = 0; !stop; i++) {
				Words(a + ((i * 7919 + uint64_t(t) * 4096) * 64) % (32 * MB))[0] = uint32_t(i);
				stores++;
			}
		});
	}
	threads.emplace_back([&] {
		for (uint64_t i = 0; !stop; i++) {
			const uint64_t at = b + (i % 4) * 8 * MB, bytes = (1 + i % 3) * MB;
			MapGuest(at, bytes);
			Words(at)[0] = 1;
			UnmapGuest(at, bytes);
			maps++;
		}
	});
	uint64_t       sum = 0, last = 0, frames = 0;
	const uint64_t end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + 700000000ull;
	while (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) < end) {
		for (int i = 0; i < 64; i++) {
			const auto v = M::Version(a, 32 * MB);
			if (v < last) g_trap_fail = true;
			last = v;
			const auto r = M::Resolve(b + uint64_t(i) * MB / 2, 4096);
			sum += r.gpu_address + M::Resolve(a + uint64_t(i) * 65536, MB, M::Access::Write).size;
		}
		(void)M::BdaPageTable();
		M::CommitResidency();
		g_done = g_tick.fetch_add(1);
		M::FrameEnd();
		frames++;
	}
	stop = true;
	for (auto& t: threads) t.join();
	CHECK(!g_trap_fail);
	CHECK(stores > 1000 && maps > 10 && frames > 2);
	std::printf("threads: %llu stores, %llu maps, %llu frames, %d traps (%llu)\n", stores.load(), maps.load(),
	            frames, g_traps.load(), sum & 1u);
	UnmapGuest(a, 32 * MB);
}

void Speed() {
	const uint64_t n     = 1000000;
	uint64_t       sum   = 0;
	uint64_t       start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	for (uint64_t i = 0; i < n; i++) sum += M::Resolve(Base + (i * 4096) % (8 * MB), 256).gpu_address;
	const double resolve = double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / double(n);
	start                = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	for (uint64_t i = 0; i < 1000; i++) sum += M::Version(Base, 8 * MB);
	const double version = double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1000.0;
	start                = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	for (uint64_t i = 0; i < n; i++) sum += M::IsMapped(Base + (i * 4096) % (8 * MB), 16) ? 1 : 0;
	const double mapped = double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / double(n);
	start               = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	for (uint64_t i = 0; i < n; i++) sum += M::Alloc(64).gpu_address;
	const double alloc = double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / double(n);
	std::printf("speed: resolve %.1f ns, upload alloc %.1f ns, is mapped %.1f ns, version of 8 MiB %.0f ns (%llu)\n",
	            resolve, alloc, mapped, version, sum & 1u);
}

// What a residency-set commit costs when one small buffer joined.
void ResidencySpeed(const char* what, M::ResidencyClass cls) {
	std::vector<id<MTLBuffer>> buffers;
	uint64_t                   sum = 0;
	for (int i = 0; i < 32; i++) {
		id<MTLBuffer> b = [M::g_device newBufferWithLength:16384 options:MTLResourceStorageModeShared];
		buffers.push_back(b);
		M::AddResident(b, cls);
		const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
		M::CommitResidency();
		sum += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
	}
	std::printf("residency commit, one buffer joins, %s: %.1f us\n", what, double(sum) / 32e3);
	for (auto b: buffers) M::RemoveResident(b);
	g_done = g_tick.fetch_add(1);
	const uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	M::FrameEnd();
	std::printf("  32 leave: %.1f us\n", double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) * 1e-3);
}

// NPS5_PSM_RESOLVE_WINDOWED: a remembered window answers while it stays, whatever other windows do;
// the global rule (NPS5_PSM_QUICK_RESOLVE) gives it up at every change anywhere. Mode 2 checks each answer.
void TestWindowed() {
	namespace MM = Libs::Graphics::Psm::Memory;
	const uint64_t at = Base + (uint64_t {20} << 30u);
	MapGuest(at, 64 * MB);
	MapGuest(at + 128 * MB, 1024 * MB); // somewhere else: windows made there are "other windows"
	MM::g_resolve_windowed_bits.store(20); // entries of 1 MiB: ranges below apart by more are apart in the table
	const auto stats = [] { return M::GetStats(); };
	uint64_t   churns = 0;
	const auto churn  = [&](uint64_t) { // other windows change: two windows there, then a range over their border
		const uint64_t o = at + 128 * MB + (2 * churns++ + 1) * 16 * MB;
		(void)M::Resolve(o - 8 * MB, 64);
		(void)M::Resolve(o + 8 * MB, 64);
		(void)M::Resolve(o - MB, 2 * MB);
	};
	const auto run = [&](int windowed, bool quick) {
		MM::g_resolve_windowed.store(windowed);
		MM::g_quick_resolve.store(quick);
		M::FrameEnd();
		const auto a = M::Resolve(at + 4096, 256); // remembered
		CHECK(a && a.size == 256);
		auto before = stats();
		const auto b = M::Resolve(at + 8192, 512);
		CHECK(b.buffer == a.buffer && b.gpu_address == a.gpu_address + 4096);
		CHECK(stats().quick_hits == before.quick_hits + 1);
		before = stats();
		const auto changes = MM::g_window_changes.load();
		churn(1);
		CHECK(MM::g_window_changes.load() != changes); // the churn did change windows
		const auto c = M::Resolve(at + 4096, 256);
		CHECK(c.buffer == a.buffer && c.gpu_address == a.gpu_address);
		return std::pair {stats().quick_hits - before.quick_hits, stats().quick_void_global - before.quick_void_global};
	};
	// The global rule: the churn voids it (negative control).
	const auto [global_hits, global_void] = run(0, true);
	CHECK(global_hits == 0 && global_void == 1);
	// Per window: it still answers.
	const auto [window_hits, window_void] = run(1, false);
	CHECK(window_hits == 1 && window_void == 0);
	// Its own window changes: no answer, and the next one is the new window's.
	{
		const auto a     = M::Resolve(at + 4096, 256);
		auto       before = stats();
		const auto over  = M::Resolve(at + 16 * MB - MB, 2 * MB); // over the border: the window goes
		CHECK(over && over.size == 2 * MB);
		const auto b = M::Resolve(at + 4096, 256);
		CHECK(stats().quick_void_window == before.quick_void_window + 1);
		CHECK(b.gpu_address + 16 * MB - MB - 4096 == over.gpu_address); // one buffer for the pages now
		(void)a;
		before = stats();
		CHECK(M::Resolve(at + 4096, 256).gpu_address == b.gpu_address);
		CHECK(stats().quick_hits == before.quick_hits + 1);
		// A new flip: asked once more under the lock (the window is seen in use: EvictIdle).
		M::FrameEnd();
		before = stats();
		CHECK(M::Resolve(at + 4096, 256).gpu_address == b.gpu_address);
		CHECK(stats().quick_flip == before.quick_flip + 1 && stats().quick_hits == before.quick_hits);
	}
	// A range past the window's end, and one not mapped: never answered from the entry.
	{
		const auto before = stats();
		const auto whole  = M::Resolve(at, 64 * MB);
		CHECK(whole && whole.size == 64 * MB);
		CHECK(!M::Resolve(at + 70 * MB, 16));
		CHECK(stats().quick_hits == before.quick_hits);
	}
	// Mode 2: every answer checked against the lock, through churn here and there.
	MM::g_resolve_windowed.store(2);
	{
		const auto before = stats();
		for (uint64_t i = 0; i < 200; i++) {
			(void)M::Resolve(at + (i % 7) * 4096, 64);
			(void)M::Resolve(at + 32 * MB + (i % 5) * 4096, 64);
			if (i % 10 == 3) churn(1 + i % 3);
			if (i % 50 == 7) (void)M::Resolve(at + 48 * MB - MB, 2 * MB); // own windows change too
		}
		CHECK(stats().quick_shadow > before.quick_shadow + 100);
		CHECK(stats().quick_wrong == before.quick_wrong);
		// Negative control: a window that goes without its generation moving is caught.
		const uint64_t n = at + 256 * MB;
		MapGuest(n, 64 * MB);
		const auto old = M::Resolve(n + 4096, 64);
		CHECK(M::Resolve(n + 4096, 64).gpu_address == old.gpu_address); // remembered
		MM::g_test_no_gen_bump = true;
		const auto wrong = stats().quick_wrong;
		UnmapGuest(n, 64 * MB); // the window goes (its buffer stays for the open tick)
		MapGuest(n, 64 * MB);
		const auto now = M::Resolve(n + 4096, 64); // the entry still claims it: the lock answers another buffer
		MM::g_test_no_gen_bump = false;
		CHECK(now && now.buffer != old.buffer); // the lock's answer was used
		CHECK(stats().quick_wrong == wrong + 1);
		// The same with the generation moving: no answer from the entry, nothing wrong.
		const auto again = M::Resolve(n + 4096, 64);
		UnmapGuest(n, 64 * MB);
		MapGuest(n, 64 * MB);
		const auto shadowed = stats().quick_shadow;
		CHECK(M::Resolve(n + 4096, 64).buffer != again.buffer);
		CHECK(stats().quick_wrong == wrong + 1 && stats().quick_shadow == shadowed);
		UnmapGuest(n, 64 * MB);
	}
	MM::g_resolve_windowed.store(0);
	MM::g_resolve_windowed_bits.store(20);
	MM::g_quick_resolve.store(false);
	UnmapGuest(at, 64 * MB);
	UnmapGuest(at + 128 * MB, 1024 * MB);
}

// NPS5_PSM_WRITE_NOTE_ONCE's reader record: a read of versions of a range after a note's serial began turns
// a repeat of that note down; reads elsewhere and reads before do not; a wide read turns everything down.
void TestNoteReads() {
	namespace MM = Libs::Graphics::Psm::Memory;
	const uint64_t at = Base + (uint64_t {24} << 30u);
	MapGuest(at, 64 * MB);
	MM::g_note_once.store(1);
	(void)M::Version(at, 4096);                          // before the note
	const auto n = M::BeginWriteNote();
	CHECK(!M::VersionsReadSince(at, 4096, n));
	(void)M::PeekVersion(at + 32 * MB, 4096);            // another 4 MiB
	CHECK(!M::VersionsReadSince(at, 4096, n));
	(void)M::Stamp(at + 1024, 16);                       // the same 4 MiB: negative control
	CHECK(M::VersionsReadSince(at, 4096, n));
	const auto n2 = M::BeginWriteNote();
	CHECK(!M::VersionsReadSince(at, 4096, n2));
	std::vector<uint64_t> pages;
	M::PageVersions(at + 4 * MB - 4096, 8192, pages);    // over the border into this range's region
	CHECK(M::VersionsReadSince(at + 4 * MB, 4096, n2) && M::VersionsReadSince(at, 4096, n2));
	const auto n3 = M::BeginWriteNote();
	(void)M::PeekVersion(at + 40 * MB, 1024 * MB);       // wide: everything counts as read
	CHECK(M::VersionsReadSince(at, 4096, n3));
	CHECK(M::VersionsReadSince(at, 512 * MB, M::BeginWriteNote())); // a note this wide never repeats
	MM::g_note_once.store(0);
	UnmapGuest(at, 64 * MB);
}

} // namespace

PSM_TEST(guest_memory) {
	constexpr uint64_t arena = uint64_t {32} << 30u;
	void* p = mmap(nullptr, arena, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
	PSM_CHECK(p != MAP_FAILED);
	Guest::g_bias = reinterpret_cast<uint64_t>(p) - Base;
	struct sigaction sa {};
	sa.sa_sigaction = Trap;
	sa.sa_flags     = SA_SIGINFO;
	sigaction(SIGBUS, &sa, nullptr);
	sigaction(SIGSEGV, &sa, nullptr);

	Gpu gpu;
	gpu.device = PsmTest::Device();
	if (gpu.device == nil) return;
	gpu.queue          = PsmTest::Queue();
	NSError*       error = nil;
	id<MTLLibrary> lib   = PsmTest::Library(kSource);
	if (lib == nil) return;
	gpu.copy = [gpu.device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"copy"] error:&error];
	gpu.bda  = [gpu.device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bda"] error:&error];

	M::SetTimeline({[] { return g_tick.load(); }, [] { return g_done.load(); },
	                [](uint64_t tick) {
		                g_waits++;
		                if (g_open != nil) return CommitOpen();
		                if (g_tick.load() <= tick) g_tick = tick + 1;
		                g_done = tick;
	                }});
	M::Init(gpu.device, gpu.queue);
	const auto start = Footprint();
	TestResolve();
	TestGpuCopy(gpu);
	TestPendingWrites();
	TestVersions(gpu);
	TestUnmap(gpu);
	const auto before_bda = Footprint();
	ResidencySpeed("static, without the BDA table", M::ResidencyClass::Static);
	TestBda(gpu);
	const auto after_bda = Footprint();
	ResidencySpeed("static, with the BDA table", M::ResidencyClass::Static);
	ResidencySpeed("dynamic", M::ResidencyClass::Dynamic);
	TestOneBuffer(gpu);
	TestCut();
	TestBatchPublish(gpu);
	TestDescribe();
	TestPremap(gpu);
	TestPremapAll();
	TestOrdered(gpu);
	TestEviction(gpu);
	TestUpload(gpu);
	TestThreads();
	TestWindowed();
	TestNoteReads();
	Speed();
	char line[1024];
	M::FormatStats(line, sizeof(line), 1);
	std::printf("%s\nfootprint: start %llu MB, before bda %llu MB, after %llu MB; device %llu MB\n", line,
	            start >> 20u, before_bda >> 20u, after_bda >> 20u,
	            uint64_t(gpu.device.currentAllocatedSize) >> 20u);
	M::Shutdown();
}

PSM_TEST_MAIN()
