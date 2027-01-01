// SPDX-License-Identifier: GPL-2.0-only
// NPS5_PSM_DISPCAP capture file (psm_dispcap.h): the exact state before and after chosen dispatches, for
// tests/psm/val/cs_replay.mm. Same record framing as psm_ptrcap_format.h (PTRCAP01 files are untouched and keep their own
// reader). Local files of a run (game content), never in git. Little endian.
//
//   header   "DISPCAP1" u32 version(1) u32 page_bytes(16384)
//   record   u32 kind, u32 0, u64 payload_bytes, payload
//     1 MODULE   u64 hash (the guest shader hash), u64 key, u64 spirv_digest, u32 flags, u32 workgroup[3], u32 words, SPIR-V words
//     2 DISPATCH u32 seq, u64 hash, u64 present, u32 index (the dispatch's number in the captured frame, every kernel counted),
//                u32 groups[3], u32 threads[3] (the dispatch_threads_num shader data),
//                u32 indirect, u32 lds_dwords, u32 budget[4] (the [[buffer(5)]] record the game bound), u32 push_dwords, push
//     3 BIND     u32 seq, u32 count, count x {u32 kind (IR::DescriptorBindingKind), u32 element, u32 what (BindWhat), u32 flags,
//                u64 guest, u64 bytes, u32 aux[16]}       (buffers: aux = V#; images: T#; samplers: SamplerFields)
//     4 PAGE     u32 seq, u32 phase, u64 guest (16 KiB aligned), u32 comp_len (0: a zero page), u32 raw_len, data (LZFSE, raw
//                when comp_len == raw_len). The guest memory a dispatch may touch: PRE = a page whose bytes are new since the last
//                record of that page in this file; POST = a page the dispatch changed. State of a page before dispatch s = its
//                newest record with (seq < s) or (seq == s and phase PRE).
//     5 IMAGE    u32 seq, u32 phase, u32 bind (index in the dispatch's BIND list), u32 type (MTLTextureType), u32 format
//                (MTLPixelFormat), u32 w, h, d, mips, slices (array length x faces), u32 usage, u32 row_align 0, u64 raw_len,
//                u32 comp_len, data: every level, every slice, rows tightly packed (TexelBlockBytes)
//     6 BLOCK    u32 seq, u32 phase, u32 bind, u32 bytes, data       (uploads: shader data, flattened SRT; GDS)
//     7 TABLE    u32 seq, u32 count, count x {u64 guest page, u64 entry low bits}  (the BDA table entries a BDA dispatch had)
//     8 NOTE     u32 seq, text
#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm::DispCap {

inline constexpr uint32_t PageBytes = 16384;
enum class Kind : uint32_t { Module = 1, Dispatch = 2, Bind = 3, Page = 4, Image = 5, Block = 6, Table = 7, Note = 8 };
enum class Phase : uint32_t { Pre = 0, Post = 1 };

// What a binding element resolved to.
enum class BindWhat : uint32_t {
	Null    = 0, // a null buffer (Memory::Null) or anything not captured: a zeroed 64 KiB buffer in the replay
	Buffer  = 1, // guest memory [guest, +bytes) (guest = the V# base rounded down to 4; bytes = the size the shader is told)
	Upload  = 2, // BLOCK bytes (shader data, flattened SRT)
	Gds     = 3, // BLOCK bytes (the GDS buffer)
	Table   = 4, // the BDA page table
	Fault   = 5, // the BDA fault bitmap
	Lds     = 6, // LDS in a device buffer: `bytes` of scratch
	Image   = 7, // IMAGE record(s); flags & BindWritten: written
	Sampler = 8, // aux = SamplerFields
	Plain   = 9, // another psm buffer (bytes as BLOCK when it could be read)
};
inline constexpr uint32_t BindWritten = 1;

// MTLSamplerDescriptor fields (values of the Metal enums), so the replay builds the same sampler.
struct SamplerFields {
	uint32_t min = 0, mag = 0, mip = 0, s = 0, t = 0, r = 0, aniso = 1, normalized = 1, compare = 0, border = 0, reduction = 0;
	float    lod_min = 0, lod_max = 0, lod_bias = 0;
	void     ToAux(uint32_t aux[16]) const;
	void     FromAux(const uint32_t aux[16]);
};

struct ModuleRec {
	uint64_t              hash = 0, key = 0, spirv_digest = 0;
	uint32_t              flags = 0, workgroup[3] = {1, 1, 1};
	std::vector<uint32_t> spirv;
};
struct DispatchRec {
	uint32_t              seq = 0;
	uint64_t              hash = 0, present = 0;
	uint32_t              index = 0;
	uint32_t              groups[3] = {}, threads[3] = {};
	uint32_t              indirect = 0, lds_dwords = 0;
	uint32_t              budget[4] = {0, 0, 0, 0xffffffffu};
	std::vector<uint32_t> push;
};
struct BindEntry {
	uint32_t kind = 0, element = 0;
	BindWhat what = BindWhat::Null;
	uint32_t flags = 0;
	uint64_t guest = 0, bytes = 0;
	uint32_t aux[16] = {};
};
struct BindRec {
	uint32_t               seq = 0;
	std::vector<BindEntry> entries;
};
struct PageRec {
	uint32_t             seq = 0;
	Phase                phase = Phase::Pre;
	uint64_t             guest = 0;
	bool                 zero = false;
	std::vector<uint8_t> data; // PageBytes, empty when zero
};
struct ImageRec {
	uint32_t             seq = 0;
	Phase                phase = Phase::Pre;
	uint32_t             bind = 0, type = 0, format = 0, w = 0, h = 0, d = 0, mips = 0, slices = 0, usage = 0;
	std::vector<uint8_t> data;
};
struct BlockRec {
	uint32_t             seq = 0;
	Phase                phase = Phase::Pre;
	uint32_t             bind = 0;
	std::vector<uint8_t> data;
};
struct TableRec {
	uint32_t                                  seq = 0;
	std::vector<std::pair<uint64_t, uint64_t>> entries; // guest page address, entry & (PageBytes - 1)
};
struct NoteRec {
	uint32_t    seq = 0;
	std::string text;
};
struct Capture {
	std::vector<ModuleRec>   modules;
	std::vector<DispatchRec> dispatches;
	std::vector<BindRec>     binds;
	std::vector<PageRec>     pages;
	std::vector<ImageRec>    images;
	std::vector<BlockRec>    blocks;
	std::vector<TableRec>    tables;
	std::vector<NoteRec>     notes;

	[[nodiscard]] const ModuleRec* Module(uint64_t hash) const;
	[[nodiscard]] const BindRec*   Bind(uint32_t seq) const;
	[[nodiscard]] const TableRec*  Table(uint32_t seq) const;
	// Guest memory before (post = false) or after dispatch `seq`: page address -> index into `pages` (state as the header says).
	void PageState(uint32_t seq, bool post, std::vector<std::pair<uint64_t, size_t>>& out) const;
	[[nodiscard]] const ImageRec* FindImage(uint32_t seq, uint32_t bind, Phase phase) const;
	[[nodiscard]] const BlockRec* FindBlock(uint32_t seq, uint32_t bind, Phase phase) const;
};

class Writer {
public:
	~Writer() { Close(); }
	bool     Open(const std::string& path);
	bool     Module(const ModuleRec& m);
	bool     Dispatch(const DispatchRec& d);
	bool     Bind(const BindRec& b);
	bool     Page(uint32_t seq, Phase phase, uint64_t guest, const uint8_t* bytes); // PageBytes
	bool     Image(const ImageRec& i);
	bool     Block(const BlockRec& b);
	bool     Table(const TableRec& t);
	bool     Note(uint32_t seq, const std::string& text);
	bool     Close();
	uint64_t Bytes() const { return bytes_; }

private:
	bool  Record(Kind kind, const std::vector<uint8_t>& payload);
	void* f_     = nullptr;
	uint64_t bytes_ = 0;
};

// Reads a whole capture. False and `error` on a foreign or corrupt file; a truncated tail keeps what was read (`partial`).
bool Read(const std::string& path, Capture& out, std::string& error, bool* partial = nullptr);

// ---- pure helpers of the capture (unit-tested) ----

// NPS5_PSM_DISPCAP_KERNELS: "<hash>[:n][,...]" (16 hex digits or fewer; n default `fallback`). Bad items are skipped.
std::vector<std::pair<uint64_t, uint32_t>> ParseKernels(const char* text, uint32_t fallback);
// NPS5_PSM_DISPCAP_AT: "<present>[,...]".
std::set<uint64_t> ParsePresents(const char* text);
// PICK=spread: the k-th dispatch of a kernel (0-based, in frame order) is taken when it falls on the spread grid of `want`
// samples over an expected `expected` dispatches (the previous frame's count; 0 = unknown: the first `want`).
[[nodiscard]] bool SpreadPick(uint32_t k, uint32_t want, uint32_t expected);
// 64-bit digest of one page (FNV-1a over 8-byte words): unchanged digest = unchanged page for the delta records.
[[nodiscard]] uint64_t PageDigest(const uint8_t* bytes);
// Bytes of one row of `w` texels of an MTLPixelFormat (block-compressed: one row of 4x4 blocks), 0 when unknown; `rows`: rows
// of h (blocks for compressed formats).
[[nodiscard]] uint32_t RowBytes(uint32_t format, uint32_t w);
[[nodiscard]] uint32_t Rows(uint32_t format, uint32_t h);

} // namespace Libs::Graphics::Psm::DispCap
