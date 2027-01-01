#ifndef KYTY_GRAPHICS_PSM_PSM_MERGE_H_
#define KYTY_GRAPHICS_PSM_PSM_MERGE_H_

// psm: KYTY_DISPATCH_MERGE=<hash list> (default off; a title's profile row, after a cs_replay proof on a real capture).
// Runs of consecutive dispatches of one listed kernel become one dispatch of G groups (G = the sum of the run's group
// counts): merged group g does what group (gx,gy,gz) of the run's dispatch i did. The table has one entry per merged group:
// dispatch i's argument block, its push constants and the group id (gx,gy,gz) it had there. The kernel reads its entry at
// its merged group id (ShaderFlagMergedGroups: MslMergeGroups below) and its gl_WorkGroupID from the entry. wolvk5 widened
// this from single-group dispatches (K2) to any direct dispatch of at most MostGroups groups.
//
// Only for kernels whose dispatches do not depend on each other (wolverine-kernels-2026-12-19.md, "Brief H: bad108":
// each one writes 16 bytes of its own record; cs_replay --chain proved it on the capture). At run time a dispatch joins
// the run only when it has the run's pipeline, is direct, fits the table, has no images/bindless/LDS buffer/loop budget, and
// none of its bound buffer ranges overlaps a range of the run's earlier dispatches with a write on either side
// (RangeUnion). Anything else that reaches the renderer (another dispatch, a draw, a barrier, a label, a wait, a CPU
// read on the recording thread, a new encoder, a commit) encodes the run first.
//
// The pure parts (hash list, run ranges, table layout, the MSL rewrite) are here, unit-tested in
// tests/psm/psm_merge_test.cpp; the run itself is in psm_compute.mm.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace Libs::Graphics::Psm::Merge {

inline constexpr uint32_t MostDispatches = 512;  // dispatches in one merged dispatch (push blocks of the table)
inline constexpr uint32_t MostGroups     = 512;  // groups in one merged dispatch (entries of the table)
inline constexpr uint32_t PushBytes      = 128;  // IR::PushData (PushConstantBytes)
// {u64 argument block GPU address, u64 push constants GPU address, u32 group id x, y, z, u32 0}
inline constexpr uint32_t EntryBytes     = 32;

[[nodiscard]] constexpr uint64_t GroupCount(const uint32_t groups[3]) {
	return uint64_t {groups[0]} * groups[1] * groups[2];
}

// "h,h,..." (hex, 0x optional, up to 16 digits; ',' ';' ':' or spaces between). Sorted, no duplicates; bad items skipped.
[[nodiscard]] inline std::vector<uint64_t> ParseHashes(const char* text) {
	std::vector<uint64_t> out;
	if (text == nullptr) return out;
	const char* p = text;
	while (*p != '\0') {
		while (*p != '\0' && std::strchr(",;: \t", *p) != nullptr) p++;
		const char* item = p;
		while (*p != '\0' && std::strchr(",;: \t", *p) == nullptr) p++;
		const char* end = p;
		if (end - item > 2 && item[0] == '0' && (item[1] == 'x' || item[1] == 'X')) item += 2;
		if (item == end || end - item > 16) continue;
		uint64_t v    = 0;
		bool     good = true;
		for (const char* c = item; c < end && good; c++) {
			const int x = std::tolower(static_cast<unsigned char>(*c));
			good        = std::isxdigit(x) != 0;
			v           = (v << 4u) | static_cast<uint64_t>(x <= '9' ? x - '0' : x - 'a' + 10);
		}
		if (good && v != 0) out.push_back(v);
	}
	std::sort(out.begin(), out.end());
	out.erase(std::unique(out.begin(), out.end()), out.end());
	return out;
}

[[nodiscard]] inline bool Listed(const std::vector<uint64_t>& sorted, uint64_t hash) {
	return std::binary_search(sorted.begin(), sorted.end(), hash);
}

// Union of byte ranges [begin, end): overlapping and touching ranges are one.
class RangeUnion {
public:
	void Clear() { m_.clear(); }
	[[nodiscard]] bool Empty() const { return m_.empty(); }
	[[nodiscard]] size_t Pieces() const { return m_.size(); }
	[[nodiscard]] bool Overlaps(uint64_t begin, uint64_t end) const {
		if (begin >= end || m_.empty()) return false;
		auto it = m_.upper_bound(begin); // first piece starting after begin
		if (it != m_.begin() && std::prev(it)->second > begin) return true;
		return it != m_.end() && it->first < end;
	}
	void Add(uint64_t begin, uint64_t end) {
		if (begin >= end) return;
		auto it = m_.upper_bound(begin);
		if (it != m_.begin() && std::prev(it)->second >= begin) {
			--it;
			begin = it->first;
			end   = std::max(end, it->second);
			it    = m_.erase(it);
		}
		while (it != m_.end() && it->first <= end) {
			end = std::max(end, it->second);
			it  = m_.erase(it);
		}
		m_.emplace(begin, end);
	}

private:
	std::map<uint64_t, uint64_t> m_;
};

struct Range {
	uint64_t begin = 0, end = 0;
	bool     write = false;
};

// The bound buffer ranges of the run's dispatches so far.
class RunRanges {
public:
	void Clear() {
		all_.Clear();
		writes_.Clear();
	}
	// A dispatch with these ranges may join: none of its writes meets anything of the run, none of its reads a write of it.
	[[nodiscard]] bool Fits(const std::vector<Range>& ranges) const {
		for (const auto& r: ranges) {
			if (r.write ? all_.Overlaps(r.begin, r.end) : writes_.Overlaps(r.begin, r.end)) return false;
		}
		return true;
	}
	void Add(const std::vector<Range>& ranges) {
		for (const auto& r: ranges) {
			all_.Add(r.begin, r.end);
			if (r.write) writes_.Add(r.begin, r.end);
		}
	}
	// A CPU-side access of [begin, end) needs the run encoded first: a read meets a write of the run, a write meets anything of it.
	[[nodiscard]] bool Meets(uint64_t begin, uint64_t end, bool write) const {
		return write ? all_.Overlaps(begin, end) : writes_.Overlaps(begin, end);
	}

private:
	RangeUnion all_, writes_;
};

// What decides that a dispatch may be part of a run (besides its ranges).
struct Shape {
	uint64_t    hash     = 0;
	const void* pipeline = nullptr; // the kernel (pipeline state) it runs
	uint32_t    groups[3] = {0, 0, 0}; // its own group counts (1..MostGroups groups in all)
	bool        direct    = false;
	bool        plain     = false; // no images, bindless, LDS buffer, loop budget, capture, timing, dump...
	bool        merged_ready = false; // the merged kernel is built
};

enum class Step : uint8_t {
	Serial,     // not mergeable: encode the run (if any) and this dispatch as usual
	Start,      // (no run, or the run was encoded first:) begins a run
	Join,       // joins the open run
	CutStart,   // encode the run, then begin a new one with this dispatch
};
enum class Cut : uint8_t { Other, Shape, Ranges, Full, Count };

// One dispatch offered to the run. `run_size` 0: none open. `run_groups`: the open run's groups so far.
// `run_pipeline`: the open run's.
[[nodiscard]] inline Step Decide(const Shape& s, bool listed, size_t run_size, uint64_t run_groups, const void* run_pipeline, bool ranges_fit,
                                 Cut* why) {
	const uint64_t groups = GroupCount(s.groups);
	const bool     fits   = groups >= 1 && groups <= MostGroups;
	if (!listed || !s.direct || !fits || !s.plain || !s.merged_ready || s.pipeline == nullptr) {
		if (why != nullptr) *why = Cut::Other;
		return Step::Serial;
	}
	if (run_size == 0) return Step::Start;
	if (run_pipeline != s.pipeline) {
		if (why != nullptr) *why = Cut::Shape;
		return Step::CutStart;
	}
	if (run_size >= MostDispatches || run_groups + groups > MostGroups) {
		if (why != nullptr) *why = Cut::Full;
		return Step::CutStart;
	}
	if (!ranges_fit) {
		if (why != nullptr) *why = Cut::Ranges;
		return Step::CutStart;
	}
	return Step::Join;
}

// ---- the table ----
// [entries: capacity x 32 bytes, one per merged group] [push blocks: capacity x 128 bytes, one per dispatch]. One
// allocation (16-byte aligned) with capacity = max(MostGroups, MostDispatches).
inline constexpr uint32_t TableCapacity = MostGroups > MostDispatches ? MostGroups : MostDispatches;
[[nodiscard]] constexpr uint64_t PushBase(uint32_t capacity) { return uint64_t {capacity} * EntryBytes; }
[[nodiscard]] constexpr uint64_t TableBytes(uint32_t capacity) { return PushBase(capacity) + uint64_t {capacity} * PushBytes; }

// Writes dispatch `i` (push block i) of a table at `cpu` (GPU address `gpu`) and its groups as entries first_entry..
// first_entry + GroupCount(groups) - 1 (x fastest, then y, then z): its argument block (0: none), its push constants (null:
// none; the entry's push address is still that of its zeroed block) and each group's own id. Returns the entries written
// (0: they would not fit the capacity; nothing written).
inline uint32_t PackDispatch(void* cpu, uint64_t gpu, uint32_t capacity, uint32_t i, uint32_t first_entry, uint64_t args_gpu,
                             const uint32_t* push, uint32_t push_dwords, const uint32_t groups[3]) {
	const uint64_t n = GroupCount(groups);
	if (i >= capacity || n == 0 || first_entry + n > capacity) return 0;
	auto*          base     = static_cast<uint8_t*>(cpu);
	const uint64_t push_off = PushBase(capacity) + uint64_t {i} * PushBytes;
	std::memset(base + push_off, 0, PushBytes);
	if (push != nullptr) std::memcpy(base + push_off, push, std::min<uint32_t>(push_dwords * 4u, PushBytes));
	uint32_t e = first_entry;
	for (uint32_t z = 0; z < groups[2]; z++) {
		for (uint32_t y = 0; y < groups[1]; y++) {
			for (uint32_t x = 0; x < groups[0]; x++, e++) {
				const uint64_t ptrs[2] = {args_gpu, gpu + push_off};
				const uint32_t id[4]   = {x, y, z, 0};
				std::memcpy(base + uint64_t {e} * EntryBytes, ptrs, sizeof(ptrs));
				std::memcpy(base + uint64_t {e} * EntryBytes + 16, id, sizeof(id));
			}
		}
	}
	return static_cast<uint32_t>(n);
}

// A single-group dispatch i as entry i (K2's form).
inline void PackEntry(void* cpu, uint64_t gpu, uint32_t capacity, uint32_t i, uint64_t args_gpu, const uint32_t* push, uint32_t push_dwords) {
	const uint32_t one[3] = {1, 1, 1};
	(void)PackDispatch(cpu, gpu, capacity, i, i, args_gpu, push, push_dwords, one);
}

// ---- the kernel (MSL text of SPIRV-Cross, psm's ABI: psm_spirv.h) ----
// kernel void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]], ..., constant T& push [[buffer(1)]],
//                   uint3 gl_WorkGroupID [[threadgroup_position_in_grid]], ...)
// becomes
// struct PsmMergeEntry { constant spvDescriptorSetBuffer0* args; constant T* push; uint4 group; };
// kernel void main0(constant PsmMergeEntry* psm_merge [[buffer(0)]], ..., uint3 psm_merge_group [[threadgroup_position_in_grid]], ...)
// { constant spvDescriptorSetBuffer0& spvDescriptorSet0 = *psm_merge[psm_merge_group.x].args;
//   constant T& push = *psm_merge[psm_merge_group.x].push; const uint3 gl_WorkGroupID = psm_merge[psm_merge_group.x].group.xyz; ...
// Refused (false, `why`): no main0; a parameter it cannot take per dispatch or that tells the grid (the group count,
// a grid position, the loop budget record [[buffer(5)]], a loop count [[buffer(2)]], bindless [[buffer(6..14)]]).
namespace Detail {
inline std::vector<std::string> SplitParams(const std::string& list) {
	std::vector<std::string> out;
	int                      depth = 0;
	std::string              cur;
	for (size_t i = 0; i < list.size(); i++) {
		const char c = list[i];
		if (c == '(' || c == '[' || c == '<') depth++;
		if (c == ')' || c == ']' || c == '>') depth--;
		if (c == ',' && depth == 0) {
			out.push_back(cur);
			cur.clear();
			continue;
		}
		cur += c;
	}
	if (!cur.empty()) out.push_back(cur);
	for (auto& p: out) {
		const auto a = p.find_first_not_of(' ');
		const auto b = p.find_last_not_of(' ');
		p            = a == std::string::npos ? std::string() : p.substr(a, b - a + 1);
	}
	return out;
}
inline int BufferIndex(const std::string& param) {
	const auto at = param.find("[[buffer(");
	return at == std::string::npos ? -1 : std::atoi(param.c_str() + at + 9);
}
// "constant T& name [[...]]" -> T, name. False: another form.
inline bool RefParam(const std::string& param, std::string& type, std::string& name) {
	if (param.rfind("constant ", 0) != 0) return false;
	const auto amp = param.find('&');
	const auto att = param.find(" [[");
	if (amp == std::string::npos || att == std::string::npos || amp > att) return false;
	type = param.substr(9, amp - 9);
	name = param.substr(amp + 1, att - amp - 1);
	while (!type.empty() && type.back() == ' ') type.pop_back();
	while (!name.empty() && name.front() == ' ') name.erase(0, 1);
	return !type.empty() && !name.empty() && name.find(' ') == std::string::npos;
}
} // namespace Detail

inline bool MslMergeGroups(std::string& msl, std::string* why) {
	const auto fail = [&](const char* w) {
		if (why != nullptr) *why = w;
		return false;
	};
	const std::string head = "kernel void main0(";
	const auto        at   = msl.find(head);
	if (at == std::string::npos) return fail("no kernel main0");
	const auto open = at + head.size();
	int        depth = 1;
	size_t     close = open;
	for (; close < msl.size() && depth > 0; close++) {
		if (msl[close] == '(') depth++;
		if (msl[close] == ')') depth--;
	}
	if (depth != 0) return fail("unbalanced parameter list");
	close--; // at ')'
	const auto body = msl.find('{', close);
	if (body == std::string::npos) return fail("no body");
	auto        params = Detail::SplitParams(msl.substr(open, close - open));
	std::string args_type, args_name, push_type, push_name, group_name;
	std::vector<std::string> kept;
	for (const auto& p: params) {
		for (const char* grid: {"[[threadgroups_per_grid]]", "[[thread_position_in_grid]]", "[[threads_per_grid]]", "[[thread_index_in_grid]]",
		                        "[[grid_origin]]", "[[grid_size]]", "[[dispatch_threads_per_threadgroup]]"}) {
			if (p.find(grid) != std::string::npos) return fail("reads the grid");
		}
		const int b = Detail::BufferIndex(p);
		if (b == 0) {
			if (!Detail::RefParam(p, args_type, args_name)) return fail("argument buffer parameter of another form");
			continue;
		}
		if (b == 1) {
			if (!Detail::RefParam(p, push_type, push_name)) return fail("push constant parameter of another form");
			continue;
		}
		if (b == 2 || b == 5 || (b >= 6 && b <= 14) || b >= 16) return fail("a per-dispatch buffer it cannot take from the table");
		if (p.find("[[threadgroup_position_in_grid]]") != std::string::npos) {
			const auto sp = p.find(' ');
			const auto att = p.find(" [[");
			if (p.rfind("uint3 ", 0) != 0 || sp == std::string::npos || att == std::string::npos) return fail("group id of another form");
			group_name = p.substr(sp + 1, att - sp - 1);
			continue;
		}
		kept.push_back(p);
	}
	if (msl.find("psm_merge") != std::string::npos) return fail("merged already");
	const std::string args_t = args_type.empty() ? "uchar" : args_type;
	const std::string push_t = push_type.empty() ? "uchar" : push_type;
	std::string list = "constant PsmMergeEntry* psm_merge [[buffer(0)]]";
	for (const auto& p: kept) list += ", " + p;
	list += ", uint3 psm_merge_group [[threadgroup_position_in_grid]]";
	std::string prologue = "\n";
	if (!args_name.empty()) prologue += "    constant " + args_t + "& " + args_name + " = *psm_merge[psm_merge_group.x].args;\n";
	if (!push_name.empty()) prologue += "    constant " + push_t + "& " + push_name + " = *psm_merge[psm_merge_group.x].push;\n";
	if (!group_name.empty()) prologue += "    const uint3 " + group_name + " = psm_merge[psm_merge_group.x].group.xyz;\n";
	const std::string entry =
	    "struct PsmMergeEntry\n{\n    constant " + args_t + "* args;\n    constant " + push_t + "* push;\n    uint4 group;\n};\n\n";
	std::string out;
	out.reserve(msl.size() + 512);
	out += msl.substr(0, at);
	out += entry;
	out += head + list + ")";
	out += msl.substr(close + 1, body + 1 - (close + 1));
	out += prologue;
	out += msl.substr(body + 1);
	msl = std::move(out);
	return true;
}

// ---- runtime (psm_compute.mm; the binder notes the bound buffer ranges of a dispatch that may join) ----
[[nodiscard]] bool Noting() noexcept;
void NoteBuffer(uint64_t base, uint64_t bytes, bool written);
// Encodes the open run (recording thread; a no-op on any other thread or when none is open).
void FlushRun(const char* cause);
// FlushRun from places that know no cause (psm_device encoder hooks, the Keel table).
void FlushRunAny();
// NPS5_PSM_MERGE_CP_RANGES (default 1; 0 = FlushRun as before): a CP-side guest access (the Keel CP's on_cpu_read /
// note_cpu_write / handle_fault) encodes the open run only when [address, address + size) meets the run's ranges (RunRanges::Meets);
// otherwise the run stays open ("kept <cause>" on the dispatch merge line). The Keel CP reads guest words before almost every
// dispatch, which ended every run (Wolverine w16k1: 0 of 524000 runs merged, GPU 107 ms vs 55).
void FlushRunIfMeets(uint64_t address, uint64_t size, bool write, const char* cause);
// ComputeEncoder() asks: the run is encoded first unless the run's own dispatch asks.
void OnComputeEncoderAsked();

} // namespace Libs::Graphics::Psm::Merge

#endif // KYTY_GRAPHICS_PSM_PSM_MERGE_H_
