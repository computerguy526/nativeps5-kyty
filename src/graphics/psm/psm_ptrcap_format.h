// SPDX-License-Identifier: GPL-2.0-only
// NPS5_PSM_PTRCAP capture file (keel-gmem, design section 5.3): the inputs of the kernels that read guest pointers, for
// tests/psm/val/ptr_ab.mm. Local files of a run, never in git. Little endian.
//
//   header   "PTRCAP01" u32 version(1) u32 page_bytes(16384)
//   record   u32 kind, u32 0, u64 payload_bytes, payload
//     1 MODULE   u64 key, u64 spirv_digest, u32 flags, u32 name_len, name   (the MSL text: NPS5_PSM_MSL_DUMP's <stage>_<key>.metal)
//     2 TABLE    u64 table_gpu, u64 fault_gpu, u64 entries, u64 mapped_pages_total    (the buffers the argument blocks name)
//     3 PAGE     u64 guest_page, u64 table_entry, u32 comp_len (0: a zero page), u32 raw_len, data (LZFSE; raw when comp_len == raw_len)
//     4 DISPATCH u64 key, u32 seq, u32 groups[3], u32 threads[3], u32 push_dwords, u32 args_len, u64 args_gpu, push dwords, args bytes
//     5 SEGMENTS u32 count, {u64 guest_lo, u64 span, u64 arena_off}*count   (census, optional: what A2 would publish)
// A page record is every page of the pointer table at the end of the captured frame (zero pages dropped: they are records
// with comp_len 0 so the table entry still exists). The argument block of a dispatch holds GPU addresses (windows, the table,
// the fault buffer): the replay relocates every 8-byte word that lies in a captured page's GPU range or names the table or
// the fault buffer.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace Libs::Graphics::Psm::PtrCap {

inline constexpr uint32_t PageBytes = 16384;
enum class Kind : uint32_t { Module = 1, Table = 2, Page = 3, Dispatch = 4, Segments = 5 };

struct ModuleRec {
	uint64_t    key = 0, spirv = 0;
	uint32_t    flags = 0;
	std::string name;
};
struct TableRec {
	uint64_t table_gpu = 0, fault_gpu = 0, entries = 0, mapped_pages = 0;
};
struct PageRec {
	uint64_t             guest = 0, entry = 0;
	bool                 zero = false;
	std::vector<uint8_t> data; // PageBytes, empty when zero
};
struct DispatchRec {
	uint64_t              key = 0;
	uint32_t              seq = 0, groups[3] = {}, threads[3] = {};
	uint64_t              args_gpu = 0;
	std::vector<uint32_t> push;
	std::vector<uint8_t>  args;
};
struct SegmentRec {
	uint64_t lo = 0, span = 0, arena_off = 0;
};
struct Capture {
	std::vector<ModuleRec>   modules;
	TableRec                 table;
	std::vector<PageRec>     pages;
	std::vector<DispatchRec> dispatches;
	std::vector<SegmentRec>  segments;
};

class Writer {
public:
	~Writer() { Close(); }
	bool     Open(const std::string& path);
	bool     Module(const ModuleRec& m);
	bool     Table(const TableRec& t);
	bool     Page(uint64_t guest, uint64_t entry, const uint8_t* bytes); // 16 KiB; an all-zero page is stored as zero
	bool     Dispatch(const DispatchRec& d);
	bool     Segments(const std::vector<SegmentRec>& s);
	bool     Close();
	uint64_t Bytes() const { return bytes_; }

private:
	bool Record(Kind kind, const std::vector<uint8_t>& payload);
	void* f_     = nullptr;
	uint64_t bytes_ = 0;
};

// Reads a whole capture. False and `error` on a truncated or foreign file (a truncated tail keeps what was read: `partial`).
bool Read(const std::string& path, Capture& out, std::string& error, bool* partial = nullptr);

} // namespace Libs::Graphics::Psm::PtrCap
