// SPDX-License-Identifier: GPL-2.0-only
// ptr_ab: offline timing and exactness of the kernels that read guest pointers on captured REAL inputs (keel-gmem, design
// section 5.3). Input: an NPS5_PSM_PTRCAP capture (psm_ptrcap_format.h) and the MSL texts NPS5_PSM_MSL_DUMP wrote in the same
// run (<stage>_<key16>.metal). Programs per kernel:
//   A   today's text over the captured layout T (windows + page table)
//   A'  A again (the A/A noise)
//   B_K the text with K affine segments (psm_segptr.h) over layout S: one arena buffer holding every captured page in table
//       entry order, segments = the K largest runs that are consecutive in guest address and in the arena
//   C   the ceiling: ONE segment covering [lowest, highest] captured guest page (layout made affine in the harness; n/a when
//       that span exceeds maxBufferLength)
// Every program runs the same dispatches on the same image; every page written is compared to A's byte for byte. Time is the
// minimum GPU time of N rounds of the kernel's captured dispatches (A and A' interleaved with the others). A page the kernel
// reads that the image lacks sets a fault bit: such a kernel is reported and dropped from the result.
//
//   ptr_ab --cap FILE --msl DIR [--rounds 15] [--k 1,2,4] [--kernels key,key] [--max-dispatches 4] [--tsv FILE]
//   ptr_ab --selftest                 a synthetic capture and kernel, every check of the harness
//   clang++ -std=c++20 -O1 -fobjc-arc -Isrc -framework Metal -framework Foundation tests/psm/val/ptr_ab.mm \
//       src/graphics/psm/psm_ptrcap_format.cpp src/graphics/psm/psm_segptr.cpp -lcompression -o ptr_ab
// Game data stays in local files: never in git, never on b1/b2 unless the shader-content rule covers it.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "graphics/psm/psm_ptrcap_format.h"
#include "graphics/psm/psm_segptr.h"

#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace Libs::Graphics::Psm;
using namespace Libs::Graphics::Psm::PtrCap;

namespace {

constexpr uint64_t Page = PageBytes;
constexpr uint64_t TableEntries = 1ull << 26;
constexpr uint32_t DispatchBudgetIndex = 5, PushIndex = 1;
int g_checks = 0, g_failed = 0;
struct TempDir {
	std::string path;
	TempDir() {
		std::string t = (std::filesystem::temp_directory_path() / "ptrabXXXXXX").string();
		path          = ::mkdtemp(t.data());
	}
	~TempDir() { std::error_code ec; std::filesystem::remove_all(path, ec); }
};
#define CHECKV(c)                                                                  \
	do {                                                                           \
		g_checks++;                                                                \
		if (!(c)) { g_failed++; std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c); } \
	} while (0)

struct Reloc { uint64_t old_lo, new_lo; }; // one 16 KiB page
struct Seg { uint64_t lo, span, gpu; };

// One layout of the captured image on the GPU.
struct Layout {
	std::string               name;
	std::vector<id<MTLBuffer>> bufs;      // everything that must be resident
	id<MTLBuffer>             table = nil, fault = nil;
	std::vector<uint8_t*>     page_ptr;   // per captured page (index as in Capture::pages): where its bytes live now
	std::vector<Reloc>        relocs;     // sorted by old_lo, per page
	std::vector<Seg>          segs;       // published segments (S, C)
	bool                      ok = true;
	std::string               why;
	uint64_t Reloc1(uint64_t v) const {
		const uint64_t base = v & ~(Page - 1);
		auto it = std::lower_bound(relocs.begin(), relocs.end(), base, [](const Reloc& r, uint64_t b) { return r.old_lo < b; });
		if (it == relocs.end() || it->old_lo != base) return 0;
		return it->new_lo + (v & (Page - 1));
	}
};

struct Image {
	const Capture* cap;
	id<MTLDevice> dev;
	std::vector<size_t> order; // page indices sorted by table entry
};

void FillPage(uint8_t* dst, const PageRec& p) {
	if (p.zero) std::memset(dst, 0, Page); else std::memcpy(dst, p.data.data(), Page);
}

id<MTLBuffer> Shared(id<MTLDevice> d, uint64_t n) {
	return [d newBufferWithLength:n options:MTLResourceStorageModeShared];
}

// Writes the table entries and fault buffer of a freshly built layout.
void Finish(Layout& L, const Capture& c, id<MTLDevice> d, const std::vector<uint64_t>& new_entry) {
	L.table = Shared(d, (TableEntries + SegmentMax * SegmentWords) * 8);
	L.fault = Shared(d, TableEntries / 8 + 4096);
	if (!L.table || !L.fault) { L.ok = false; L.why = "table buffers"; return; }
	auto* t = static_cast<uint64_t*>(L.table.contents);
	for (size_t i = 0; i < c.pages.size(); i++) t[c.pages[i].guest >> 14] = new_entry[i];
	for (size_t k = 0; k < L.segs.size() && k < SegmentMax; k++) {
		t[SegmentBlockIndex + k * SegmentWords + 0] = L.segs[k].lo;
		t[SegmentBlockIndex + k * SegmentWords + 1] = L.segs[k].span;
		t[SegmentBlockIndex + k * SegmentWords + 2] = L.segs[k].gpu;
	}
	L.bufs.push_back(L.table);
	L.bufs.push_back(L.fault);
}

// T: the capture's own window structure: runs of pages with consecutive table entries are one buffer each.
Layout BuildT(const Capture& c, id<MTLDevice> d) {
	Layout L;
	L.name = "T";
	std::vector<size_t> ord(c.pages.size());
	for (size_t i = 0; i < ord.size(); i++) ord[i] = i;
	std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return c.pages[a].entry < c.pages[b].entry; });
	L.page_ptr.assign(c.pages.size(), nullptr);
	std::vector<uint64_t> new_entry(c.pages.size(), 0);
	for (size_t i = 0; i < ord.size();) {
		size_t j = i + 1;
		const uint64_t e0 = c.pages[ord[i]].entry & ~(Page - 1);
		while (j < ord.size() && (c.pages[ord[j]].entry & ~(Page - 1)) == e0 + (j - i) * Page) j++;
		const uint64_t bytes = (j - i) * Page;
		id<MTLBuffer> b = Shared(d, bytes + 65536); // padded: reads past a run stay inside the allocation
		if (!b) { L.ok = false; L.why = "window buffer"; return L; }
		std::memset(b.contents, 0, bytes + 65536);
		L.bufs.push_back(b);
		for (size_t k = i; k < j; k++) {
			uint8_t* at = static_cast<uint8_t*>(b.contents) + (k - i) * Page;
			L.page_ptr[ord[k]] = at;
			const uint64_t ngpu = b.gpuAddress + (k - i) * Page;
			new_entry[ord[k]] = ngpu | (c.pages[ord[k]].entry & (Page - 1));
			L.relocs.push_back({c.pages[ord[k]].entry & ~(Page - 1), ngpu});
		}
		i = j;
	}
	std::sort(L.relocs.begin(), L.relocs.end(), [](const Reloc& a, const Reloc& b) { return a.old_lo < b.old_lo; });
	Finish(L, c, d, new_entry);
	return L;
}

// S: one arena buffer, pages in table-entry order; segments = runs consecutive in guest address and in the arena.
Layout BuildS(const Capture& c, id<MTLDevice> d, uint32_t k) {
	Layout L;
	L.name = "S";
	std::vector<size_t> ord(c.pages.size());
	for (size_t i = 0; i < ord.size(); i++) ord[i] = i;
	std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return c.pages[a].entry < c.pages[b].entry; });
	const uint64_t bytes = c.pages.size() * Page;
	if (bytes + 65536 > d.maxBufferLength) { L.ok = false; L.why = "arena larger than maxBufferLength"; return L; }
	id<MTLBuffer> arena = Shared(d, bytes + 65536);
	if (!arena) { L.ok = false; L.why = "arena buffer"; return L; }
	std::memset(arena.contents, 0, bytes + 65536);
	L.bufs.push_back(arena);
	L.page_ptr.assign(c.pages.size(), nullptr);
	std::vector<uint64_t> new_entry(c.pages.size(), 0);
	for (size_t i = 0; i < ord.size(); i++) {
		L.page_ptr[ord[i]] = static_cast<uint8_t*>(arena.contents) + i * Page;
		const uint64_t ngpu = arena.gpuAddress + i * Page;
		new_entry[ord[i]] = ngpu | (c.pages[ord[i]].entry & (Page - 1));
		L.relocs.push_back({c.pages[ord[i]].entry & ~(Page - 1), ngpu});
	}
	std::sort(L.relocs.begin(), L.relocs.end(), [](const Reloc& a, const Reloc& b) { return a.old_lo < b.old_lo; });
	// segments: consecutive in the arena (i, i+1) and in guest address
	std::vector<Seg> all;
	for (size_t i = 0; i < ord.size();) {
		size_t j = i + 1;
		while (j < ord.size() && c.pages[ord[j]].guest == c.pages[ord[i]].guest + (j - i) * Page) j++;
		all.push_back({c.pages[ord[i]].guest, (j - i) * Page, arena.gpuAddress + i * Page});
		i = j;
	}
	std::sort(all.begin(), all.end(), [](const Seg& a, const Seg& b) { return a.span > b.span; });
	if (all.size() > k) all.resize(k);
	L.segs = all;
	Finish(L, c, d, new_entry);
	return L;
}

// C: one segment over the whole captured guest span (when a buffer can hold it).
Layout BuildC(const Capture& c, id<MTLDevice> d) {
	Layout L;
	L.name = "C";
	if (c.pages.empty()) { L.ok = false; L.why = "no pages"; return L; }
	uint64_t lo = ~0ull, hi = 0;
	for (const auto& p: c.pages) { lo = std::min(lo, p.guest); hi = std::max(hi, p.guest + Page); }
	const uint64_t span = hi - lo;
	if (span + 65536 > d.maxBufferLength) {
		L.ok = false;
		char w[96];
		std::snprintf(w, sizeof w, "span %.1f GiB > maxBufferLength", static_cast<double>(span) / (1ull << 30));
		L.why = w;
		return L;
	}
	void* mem = mmap(nullptr, (span + 65536 + 16383) & ~16383ull, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
	if (mem == MAP_FAILED) { L.ok = false; L.why = "mmap"; return L; }
	id<MTLBuffer> arena = [d newBufferWithBytesNoCopy:mem length:(span + 65536 + 16383) & ~16383ull options:MTLResourceStorageModeShared deallocator:nil];
	if (!arena) { L.ok = false; L.why = "no-copy buffer"; return L; }
	L.bufs.push_back(arena);
	L.page_ptr.assign(c.pages.size(), nullptr);
	std::vector<uint64_t> new_entry(c.pages.size(), 0);
	for (size_t i = 0; i < c.pages.size(); i++) {
		L.page_ptr[i] = static_cast<uint8_t*>(mem) + (c.pages[i].guest - lo);
		const uint64_t ngpu = arena.gpuAddress + (c.pages[i].guest - lo);
		new_entry[i] = ngpu | (c.pages[i].entry & (Page - 1));
		L.relocs.push_back({c.pages[i].entry & ~(Page - 1), ngpu});
	}
	std::sort(L.relocs.begin(), L.relocs.end(), [](const Reloc& a, const Reloc& b) { return a.old_lo < b.old_lo; });
	L.segs.push_back({lo, span, arena.gpuAddress});
	Finish(L, c, d, new_entry);
	return L;
}

void Reset(Layout& L, const Capture& c) {
	for (size_t i = 0; i < c.pages.size(); i++) FillPage(L.page_ptr[i], c.pages[i]);
	std::memset(L.fault.contents, 0, L.fault.length);
}
bool AnyFault(const Layout& L) {
	const auto* w = static_cast<const uint64_t*>(L.fault.contents);
	for (uint64_t i = 0; i < L.fault.length / 8; i++) if (w[i] != 0) return true;
	return false;
}

struct Program {
	std::string       name;
	id<MTLComputePipelineState> pso = nil;
	std::string       error;
};
Program Compile(id<MTLDevice> d, const std::string& name, const std::string& text) {
	Program p;
	p.name = name;
	NSError* err = nil;
	MTLCompileOptions* o = [MTLCompileOptions new];
	id<MTLLibrary> lib = [d newLibraryWithSource:@(text.c_str()) options:o error:&err];
	if (!lib) { p.error = err.localizedDescription.UTF8String; return p; }
	id<MTLFunction> f = [lib newFunctionWithName:@"main0"];
	if (!f) { p.error = "no main0"; return p; }
	p.pso = [d newComputePipelineStateWithFunction:f error:&err];
	if (!p.pso) p.error = err.localizedDescription.UTF8String;
	return p;
}

// Relocated argument block of a dispatch for layout L; `n` words changed.
std::vector<uint8_t> Relocate(const DispatchRec& dr, const Capture& c, const Layout& L, uint32_t* n) {
	std::vector<uint8_t> a = dr.args;
	*n = 0;
	for (size_t o = 0; o + 8 <= a.size(); o += 8) {
		uint64_t v;
		std::memcpy(&v, &a[o], 8);
		uint64_t nv = 0;
		if (v == 0) continue;
		const uint64_t tbytes = (TableEntries + SegmentMax * SegmentWords) * 8, fbytes = L.fault.length;
		const bool in_t = v >= c.table.table_gpu && v < c.table.table_gpu + tbytes;
		const bool in_f = v >= c.table.fault_gpu && v < c.table.fault_gpu + fbytes;
		// the one whose start is nearer (buffers of the original run may sit back to back)
		if (in_t && (!in_f || c.table.table_gpu >= c.table.fault_gpu)) nv = L.table.gpuAddress + (v - c.table.table_gpu);
		else if (in_f) nv = L.fault.gpuAddress + (v - c.table.fault_gpu);
		else nv = L.Reloc1(v);
		if (nv != 0) { std::memcpy(&a[o], &nv, 8); (*n)++; }
	}
	return a;
}

// Runs the captured dispatches of one kernel; returns the GPU ms (command buffer) or -1.
double Run(id<MTLDevice> d, id<MTLCommandQueue> q, const Program& prog, Layout& L, const Capture& c, const std::vector<const DispatchRec*>& ds,
           uint32_t* relocated) {
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	[e setComputePipelineState:prog.pso];
	for (id<MTLBuffer> b: L.bufs) [e useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	std::vector<id<MTLBuffer>> keep;
	for (const DispatchRec* dr: ds) {
		uint32_t n = 0;
		auto args = Relocate(*dr, c, L, &n);
		if (relocated) *relocated = n;
		id<MTLBuffer> ab = [d newBufferWithBytes:args.data() length:std::max<size_t>(args.size(), 16) options:MTLResourceStorageModeShared];
		keep.push_back(ab);
		[e setBuffer:ab offset:0 atIndex:0];
		if (!dr->push.empty()) [e setBytes:dr->push.data() length:dr->push.size() * 4 atIndex:PushIndex];
		const uint32_t rec[4] = {0, 0, 0, 0xffffffffu};
		[e setBytes:rec length:16 atIndex:DispatchBudgetIndex];
		[e dispatchThreadgroups:MTLSizeMake(dr->groups[0], dr->groups[1], dr->groups[2])
		  threadsPerThreadgroup:MTLSizeMake(dr->threads[0], dr->threads[1], dr->threads[2])];
	}
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	if (cb.status != MTLCommandBufferStatusCompleted) return -1;
	return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

struct Options {
	std::string cap, msl, tsv;
	int rounds = 15;
	std::vector<uint32_t> ks {1, 2, 4};
	std::set<uint64_t> kernels;
	size_t max_dispatches = 4;
};

struct Result { // one row per kernel
	uint64_t key = 0;
	std::string status;
	double a = -1, a2 = -1, b[3] = {-1, -1, -1}, c = -1;
	uint32_t pages_differ = 0, relocated = 0, segs_used = 0;
	bool dropped = false;
};

// Runs every program of one kernel; fills r. A is the reference.
Result Measure(id<MTLDevice> d, id<MTLCommandQueue> q, const Capture& c, const ModuleRec& m, const std::string& text, Layout& T,
               Layout& C, std::vector<Layout>& S, const Options& o) {
	Result r;
	r.key = m.key;
	std::vector<const DispatchRec*> ds;
	for (const auto& dr: c.dispatches) if (dr.key == m.key && ds.size() < o.max_dispatches) ds.push_back(&dr);
	if (ds.empty()) { r.status = "no dispatches"; return r; }
	Program pa = Compile(d, "A", text);
	if (!pa.pso) { r.status = "A does not compile: " + pa.error; return r; }
	// reference run + fault check
	Reset(T, c);
	if (Run(d, q, pa, T, c, ds, &r.relocated) < 0) { r.status = "A failed on the GPU"; return r; }
	if (AnyFault(T)) { r.status = "dropped: reads a page the image lacks"; r.dropped = true; return r; }
	// A's output image is kept as the reference by copying into S[0]-like scratch: a second T for comparison
	Layout Tref = BuildT(c, d);
	for (size_t i = 0; i < c.pages.size(); i++) std::memcpy(Tref.page_ptr[i], T.page_ptr[i], Page);
	const bool wrote = [&] {
		for (size_t i = 0; i < c.pages.size(); i++) {
			if (c.pages[i].zero ? std::any_of(T.page_ptr[i], T.page_ptr[i] + Page, [](uint8_t x) { return x != 0; })
			                    : std::memcmp(T.page_ptr[i], c.pages[i].data.data(), Page) != 0)
				return true;
		}
		return false;
	}();
	// the other programs
	struct Variant { std::string name; Program prog; Layout* layout; };
	std::vector<Variant> vs;
	vs.push_back({"A2", pa, &T});
	for (size_t i = 0; i < S.size(); i++) {
		std::string seg = text;
		if (!MslSegmentPointers(seg, o.ks[i])) { r.status = "segment pass refused this text (no get_bda_pointer of the expected form)"; return r; }
		vs.push_back({"B" + std::to_string(o.ks[i]), Compile(d, "B", seg), &S[i]});
	}
	if (C.ok) {
		std::string seg = text;
		MslSegmentPointers(seg, 1);
		vs.push_back({"C", Compile(d, "C", seg), &C});
	}
	for (auto& v: vs) if (!v.prog.pso) { r.status = v.name + " does not compile: " + v.prog.error; return r; }
	// exactness: each variant's written pages equal A's
	for (auto& v: vs) {
		Reset(*v.layout, c);
		uint32_t rel = 0;
		if (Run(d, q, v.prog, *v.layout, c, ds, &rel) < 0) { r.status = v.name + " failed on the GPU"; return r; }
		if (v.name != "A2" && AnyFault(*v.layout)) r.pages_differ += 1u << 20; // a fault the reference did not have
		for (size_t i = 0; i < c.pages.size(); i++) {
			if (std::memcmp(v.layout->page_ptr[i], Tref.page_ptr[i], Page) != 0) {
				r.pages_differ++;
				if (std::getenv("PTR_AB_VERBOSE")) std::fprintf(stderr, "  %s: page %zu (guest %llx) differs\n", v.name.c_str(), i, (unsigned long long)c.pages[i].guest);
			}
		}
	}
	// timing: interleaved rounds, minimum
	std::map<std::string, double> best;
	auto upd = [&](const std::string& n, double ms) { if (ms >= 0 && (!best.count(n) || ms < best[n])) best[n] = ms; };
	for (int round = 0; round < o.rounds; round++) {
		if (wrote) Reset(T, c);
		upd("A", Run(d, q, pa, T, c, ds, nullptr));
		for (auto& v: vs) {
			if (wrote) Reset(*v.layout, c);
			upd(v.name, Run(d, q, v.prog, *v.layout, c, ds, nullptr));
		}
	}
	r.a = best["A"];
	r.a2 = best["A2"];
	for (size_t i = 0; i < S.size() && i < 3; i++) r.b[i] = best["B" + std::to_string(o.ks[i])];
	if (C.ok) r.c = best["C"];
	r.segs_used = static_cast<uint32_t>(S.empty() ? 0 : S.back().segs.size());
	r.status = r.pages_differ == 0 ? "ok" : "MISMATCH";
	return r;
}

void Print(const std::vector<Result>& rs, const Options& o, const Layout& C, FILE* out) {
	std::fprintf(out, "kernel\tstatus\tA_ms\tAA_ms\t");
	for (auto k: o.ks) std::fprintf(out, "B%u_ms\t", k);
	std::fprintf(out, "C_ms\tpages_differ\trelocated_words\tsegments\n");
	for (const auto& r: rs) {
		std::fprintf(out, "%016llx\t%s\t%.3f\t%.3f\t", static_cast<unsigned long long>(r.key), r.status.c_str(), r.a, r.a2);
		for (size_t i = 0; i < o.ks.size(); i++) std::fprintf(out, "%.3f\t", r.b[i]);
		if (C.ok) std::fprintf(out, "%.3f\t", r.c); else std::fprintf(out, "n/a (%s)\t", C.why.c_str());
		std::fprintf(out, "%u\t%u\t%u\n", r.pages_differ, r.relocated, r.segs_used);
	}
}

std::string FindMsl(const std::string& dir, uint64_t key) {
	char suffix[40];
	std::snprintf(suffix, sizeof suffix, "_%016llx.metal", static_cast<unsigned long long>(key));
	for (const auto& e: std::filesystem::directory_iterator(dir)) {
		const std::string n = e.path().filename().string();
		if (n.size() > std::strlen(suffix) && n.compare(n.size() - std::strlen(suffix), std::string::npos, suffix) == 0) {
			std::ifstream in(e.path(), std::ios::binary);
			return std::string(std::istreambuf_iterator<char>(in), {});
		}
	}
	return {};
}

std::vector<Result> RunAll(const Capture& c, const std::string& msl_dir, const Options& o, id<MTLDevice> d, Layout& Cout) {
	id<MTLCommandQueue> q = [d newCommandQueue];
	Layout T = BuildT(c, d);
	Layout C = BuildC(c, d);
	std::vector<Layout> S;
	for (auto k: o.ks) S.push_back(BuildS(c, d, k));
	std::vector<Result> rs;
	if (!T.ok) { Result r; r.status = "layout T: " + T.why; rs.push_back(r); return rs; }
	for (const auto& s: S) if (!s.ok) { Result r; r.status = "layout S: " + s.why; rs.push_back(r); return rs; }
	for (const auto& m: c.modules) {
		if (!o.kernels.empty() && !o.kernels.count(m.key)) continue;
		const std::string text = FindMsl(msl_dir, m.key);
		if (text.empty()) { Result r; r.key = m.key; r.status = "no MSL text in --msl"; rs.push_back(r); continue; }
		rs.push_back(Measure(d, q, c, m, text, T, C, S, o));
	}
	Cout = std::move(C);
	return rs;
}

// ---- self-test: a synthetic capture and kernel -------------------------------------------------------------------------
const char* kSynthMsl =
    "#include <metal_stdlib>\nusing namespace metal;\n"
    "struct T\n{\n    ulong _m0[1];\n};\nstruct F\n{\n    uint _m0[1];\n};\n"
    "struct Set\n{\n    device T* bda_pagetable [[id(0)]];\n    device F* fault_buffer [[id(1)]];\n    device ulong* start [[id(2)]];\n"
    "    device ulong* out [[id(3)]];\n};\n"
    "static inline ulong get_bda_pointer(ulong a, device T& t, device F& f)\n{\n"
    "    const bool in_table = (a >> 14ul) < 67108864ul;\n"
    "    const ulong p = in_table ? t._m0[a >> 14ul] : 0ul;\n"
    "    if (p == 0ul && in_table) atomic_fetch_or_explicit((device atomic_uint*)&f._m0[a >> 19ul], 1u << (uint(a >> 14ul) & 31u), memory_order_relaxed);\n"
    "    return p == 0ul ? 0ul : p + (a & 16383ul);\n}\n"
    "kernel void main0(constant Set& spvDescriptorSet0 [[buffer(0)]], constant uint* push [[buffer(1)]], uint id [[thread_position_in_grid]])\n{\n"
    "    ulong cur = spvDescriptorSet0.start[id];\n    ulong sum = 0ul;\n"
    "    for (uint i = 0u; i < 8u; i++)\n    {\n"
    "        ulong p = get_bda_pointer(cur, (*spvDescriptorSet0.bda_pagetable), (*spvDescriptorSet0.fault_buffer));\n"
    "        if (p == 0ul) break;\n"
    "        ulong next = *(device ulong*)p;\n"
    "        sum += next & 0xffffull;\n"
    "        cur = next >> 16ul;\n"
    "    }\n"
    "    ulong q = get_bda_pointer(as_type<ulong>(uint2(push[0], push[1])) + ulong(id) * 8ul, (*spvDescriptorSet0.bda_pagetable), (*spvDescriptorSet0.fault_buffer));\n"
    "    if (q != 0ul) *(device ulong*)q = sum + id;\n"
    "    spvDescriptorSet0.out[id] = sum;\n}\n";

int SelfTest() {
	@autoreleasepool {
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		if (!d) { std::printf("no Metal device\n"); return 2; }
		std::mt19937_64 rng(2026);
		// Image: 3 guest-contiguous clusters of 48 pages whose table entries sit in separate, interleaved window runs, one
		// stray page, one page that stays zero. Each page's 16-byte records are pointers (guest << 16 | payload) into the clusters.
		const uint64_t gbase[3] = {0x1000000000ull, 0x1004000000ull, 0x1008000000ull};
		Capture c;
		c.table = {0x500000000ull, 0x520000000ull, 0, 0};
		struct P { uint64_t guest; };
		std::vector<P> plist;
		for (int k = 0; k < 3; k++) for (int i = 0; i < 48; i++) plist.push_back({gbase[k] + uint64_t(i) * Page});
		plist.push_back({0x1010000000ull});
		// entries: window runs of 16 pages, shuffled between clusters
		std::vector<size_t> idx(plist.size());
		for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
		std::vector<std::vector<size_t>> chunks;
		for (size_t i = 0; i < idx.size(); i += 16) chunks.emplace_back(idx.begin() + i, idx.begin() + std::min(idx.size(), i + 16));
		std::shuffle(chunks.begin(), chunks.end(), rng);
		uint64_t entry = 0x600000000ull;
		std::vector<uint64_t> ent(plist.size());
		for (auto& ch: chunks) { for (size_t i: ch) { ent[i] = entry; entry += Page; } entry += 7 * Page; }
		std::vector<uint64_t> starts_page; // pages holding the start pointers: first page of cluster 0
		for (size_t i = 0; i < plist.size(); i++) {
			PageRec p;
			p.guest = plist[i].guest;
			p.entry = ent[i];
			p.data.assign(Page, 0);
			for (size_t o = 0; o < Page; o += 8) {
				const uint64_t tgt = gbase[rng() % 3] + (rng() % 48) * Page + (rng() % (Page / 8)) * 8;
				const uint64_t v = (tgt << 16) | (rng() & 0xffff);
				std::memcpy(&p.data[o], &v, 8);
			}
			c.pages.push_back(std::move(p));
		}
		// the stray page keeps pointers that point at itself; the zero page is the last of cluster 2
		c.pages.back().zero = true; // the stray page: all zero, only stores land there
		c.pages.back().data.clear();
		ModuleRec m;
		m.key = 0xabc0def012345678ull;
		c.modules.push_back(m);
		// argument block: table, fault, start array, out array (start/out live in the stray page's guest range: use cluster 0 page 1/2)
		const uint64_t start_g = gbase[0] + Page, out_g = gbase[0] + 2 * Page;
		const uint64_t start_gpu = (ent[1] & ~(Page - 1)), out_gpu = (ent[plist.size() - 1] & ~(Page - 1)) + 8192; // out: the stray page, never read
		for (int i = 0; i < 64; i++) { // thread i's start pointer, valid guest addresses
			const uint64_t g = gbase[i % 3] + (rng() % 48) * Page + (rng() % (Page / 8)) * 8;
			std::memcpy(&c.pages[1].data[i * 8], &g, 8);
		}
		(void)start_g; (void)out_g;
		DispatchRec dr;
		dr.key = m.key;
		dr.groups[0] = 1; dr.groups[1] = 1; dr.groups[2] = 1;
		dr.threads[0] = 64; dr.threads[1] = 1; dr.threads[2] = 1;
		uint64_t words[4] = {c.table.table_gpu, c.table.fault_gpu, start_gpu, out_gpu};
		dr.push = {uint32_t(0x1010000000ull), uint32_t(0x1010000000ull >> 32)}; // the stray page: stores go there, no thread reads it
		dr.args.resize(32);
		std::memcpy(dr.args.data(), words, 32);
		c.dispatches.push_back(dr);

		TempDir dir;
		const std::string file = dir.path + "/synth.ptrcap";
		{
			Writer w;
			CHECKV(w.Open(file));
			CHECKV(w.Module(m));
			CHECKV(w.Table(c.table));
			for (const auto& p: c.pages) CHECKV(w.Page(p.guest, p.entry, p.zero ? std::vector<uint8_t>(Page, 0).data() : p.data.data()));
			CHECKV(w.Dispatch(dr));
			CHECKV(w.Close());
		}
		Capture back;
		std::string err;
		CHECKV(Read(file, back, err));
		CHECKV(back.pages.size() == c.pages.size() && back.dispatches.size() == 1);
		std::filesystem::create_directories(dir.path + "/msl");
		{
			char name[64];
			std::snprintf(name, sizeof name, "/msl/compute_%016llx.metal", static_cast<unsigned long long>(m.key));
			std::ofstream(dir.path + name) << kSynthMsl;
		}
		Options o;
		o.rounds = 3;
		o.ks = {1, 2, 4};
		Layout C;
		auto rs = RunAll(back, dir.path + "/msl", o, d, C);
		CHECKV(rs.size() == 1);
		if (rs.size() == 1) {
			const Result& r = rs[0];
			std::printf("status %s A %.3f AA %.3f B1 %.3f B2 %.3f B4 %.3f C %.3f differ %u relocated %u segs %u\n", r.status.c_str(), r.a, r.a2, r.b[0], r.b[1], r.b[2], r.c, r.pages_differ, r.relocated, r.segs_used);
			CHECKV(r.status == "ok");
			CHECKV(r.pages_differ == 0);
			CHECKV(r.relocated >= 4);   // table, fault buffer, two page pointers
			CHECKV(r.a > 0 && r.a2 > 0 && r.b[0] > 0 && r.b[2] > 0);
			CHECKV(C.ok && C.segs.size() == 1);
		}
		// the layouts: S makes the three clusters affine (K=4 publishes 4: 3 clusters + the stray page's)
		{
			Layout S4 = BuildS(back, d, 64);
			CHECKV(S4.ok && S4.segs.size() >= 4 && S4.segs.size() <= 64);
			uint64_t total = 0;
			for (const auto& s: S4.segs) total += s.span;
			// the zero page is a record of the table (comp_len 0) and part of its cluster's run
			CHECKV(total == back.pages.size() * Page);
			Layout S1 = BuildS(back, d, 1);
			CHECKV(S1.segs.size() == 1 && S1.segs[0].span >= 16 * Page);
			Layout T = BuildT(back, d);
			CHECKV(T.ok && T.bufs.size() >= 2 + 3); // table, fault, at least three window runs
			// relocation: a word inside a captured page maps into its new buffer, an unknown word stays 0
			CHECKV(T.Reloc1(back.pages[5].entry + 24) != 0 && (T.Reloc1(back.pages[5].entry + 24) & 16383) == 24);
			CHECKV(T.Reloc1(0x7777777700ull) == 0);
		}
		// a kernel that reads a page the image lacks is dropped: remove a cluster-1 page record
		{
			Capture missing = back;
			missing.pages.erase(missing.pages.begin() + 48 + 5, missing.pages.begin() + 48 + 35);
			Layout C2;
			auto r2 = RunAll(missing, dir.path + "/msl", o, d, C2);
			CHECKV(r2.size() == 1 && r2[0].dropped);
		}
		// a text without get_bda_pointer is reported, not run as B
		{
			std::ofstream(dir.path + "/msl/compute_" + [&] { char b[20]; std::snprintf(b, sizeof b, "%016llx", (unsigned long long)m.key); return std::string(b); }() + ".metal")
			    << "#include <metal_stdlib>\nusing namespace metal;\nkernel void main0(device uint* o [[buffer(0)]], uint id [[thread_position_in_grid]]) { o[id] = id; }\n";
			Layout C3;
			auto r3 = RunAll(back, dir.path + "/msl", o, d, C3);
			CHECKV(r3.size() == 1 && r3[0].status.find("segment pass refused") != std::string::npos);
		}
	}
	std::printf("ptr_ab selftest: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
	Options o;
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
		if (a == "--selftest") return SelfTest();
		else if (a == "--cap") o.cap = next();
		else if (a == "--msl") o.msl = next();
		else if (a == "--tsv") o.tsv = next();
		else if (a == "--rounds") o.rounds = std::max(1, atoi(next().c_str()));
		else if (a == "--max-dispatches") o.max_dispatches = static_cast<size_t>(std::max(1, atoi(next().c_str())));
		else if (a == "--k") {
			o.ks.clear();
			std::stringstream ss(next());
			for (std::string t; std::getline(ss, t, ',');) o.ks.push_back(static_cast<uint32_t>(std::clamp(atoi(t.c_str()), 1, static_cast<int>(SegmentMax))));
		} else if (a == "--kernels") {
			std::stringstream ss(next());
			for (std::string t; std::getline(ss, t, ',');) o.kernels.insert(std::strtoull(t.c_str(), nullptr, 16));
		}
	}
	if (o.cap.empty() || o.msl.empty()) {
		std::fprintf(stderr, "usage: ptr_ab --cap FILE --msl DIR [--rounds N] [--k 1,2,4] [--kernels hex,hex] [--max-dispatches N] [--tsv FILE] | --selftest\n");
		return 2;
	}
	@autoreleasepool {
		Capture c;
		std::string err;
		bool partial = false;
		if (!Read(o.cap, c, err, &partial)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
		if (partial) std::fprintf(stderr, "note: the capture is truncated; using what was read\n");
		std::fprintf(stderr, "capture: %zu modules, %zu pages, %zu dispatches\n", c.modules.size(), c.pages.size(), c.dispatches.size());
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		Layout C;
		auto rs = RunAll(c, o.msl, o, d, C);
		Print(rs, o, C, stdout);
		if (!o.tsv.empty()) {
			FILE* f = std::fopen(o.tsv.c_str(), "w");
			if (f) { Print(rs, o, C, f); std::fclose(f); }
		}
		for (const auto& r: rs) if (r.status == "MISMATCH") return 1;
	}
	return 0;
}
