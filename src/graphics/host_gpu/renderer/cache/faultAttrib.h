#pragma once

// KYTY_FAULT_ATTRIB=<n> (diagnostic, default off; nps5 ryvx3): names the likely READER of every
// first-touch device-address fault. A shader's global (device-address) load of a guest page that
// no cached buffer covers reads zero and only records the page in the fault buffer
// (FaultManager: "Accessed non-GPU cached memory at <page>"); the page gets a buffer for the next
// frame, but the frame that read it drew with zeros (vertex explosions on a level's first load).
// The fault buffer does not say which program read the page. This diagnostic keeps, for every
// draw / dispatch stage that reads guest memory (ShaderInfo::uses_dma), the 64-bit pointer
// candidates it was given: its user-data register pairs, the flattened-SRT address bases the
// recompiler found (ShaderInfo::address_bases) and every other dword pair of its flattened SRT
// that looks like a guest pointer. A fault page is then matched against the pointers at most
// KYTY_FAULT_ATTRIB_REACH_KB (default 2048) below it that were noted around the fault scan that
// found it; the nearest few (distinct programs) are printed to stderr with the scan's frame:
//   [faultattr] scan <w> frame <f> page 0x<page>: VS 0x<hash> (ps 0x<hash>) srt-base[a:b] 0x<ptr>
//   +0x<off>; ...
// n = 1: at most 4096 lines; n > 1: at most n lines. Lines go to stderr so they interleave with
// the [kyty-dump] frame-dump lines (event frames map to the faults printed next to them).
//
// The matching is pure (CPU-tested: tests/FaultAttribTests.cpp); the hooks are
// PrefaultDmaPointers (descriptors.cpp: every DMA-reading draw stage and dispatch),
// FaultManager::ProcessFaultBuffer (scan windows + the report) and RenderContext (frame number).

#include <array>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics::FaultAttrib {

enum class Source : uint8_t {
	UserData = 0, // a user-data register pair s[index:index+1]
	SrtBase  = 1, // a flattened-SRT address base the recompiler recorded, slots [index:index+1]
	SrtPair  = 2, // any other flattened-SRT dword pair [index:index+1] that looks like a pointer
};

struct Candidate {
	uint64_t pointer = 0;
	uint64_t hash    = 0; // the program that was given the pointer
	uint64_t partner = 0; // the draw's other stage (the pixel program of a vertex stage); 0: none
	uint32_t stage   = 0; // ShaderType value (1 VS, 2 PS, 4 CS, ...)
	uint32_t window  = 0; // fault-scan window the stage was noted in
	uint16_t index   = 0; // user-data register / SRT dword of the low half
	Source   source  = Source::UserData;
};

// A guest pointer candidate from two consecutive dwords: dword aligned, inside the 40-bit guest
// space and above 4 GiB (the high dword 1..0xff; guest GPU memory is mapped above 4 GiB).
[[nodiscard]] constexpr bool LooksLikePointer(uint32_t low, uint32_t high) noexcept {
	return (low & 3u) == 0 && high >= 1u && high <= 0xffu;
}

template <class F>
void ScanPairs(std::span<const uint32_t> words, F&& note) {
	for (size_t i = 0; i + 1u < words.size(); i++) {
		if (LooksLikePointer(words[i], words[i + 1u])) {
			note(static_cast<uint32_t>(i), uint64_t {words[i]} | (uint64_t {words[i + 1u]} << 32u));
		}
	}
}

[[nodiscard]] inline const char* StageName(uint32_t stage) noexcept {
	static constexpr const char* Names[] = {"??", "VS", "PS", "FS", "CS", "MS", "LS", "HS", "DS"};
	return stage < sizeof(Names) / sizeof(Names[0]) ? Names[stage] : "??";
}

// The pointers noted per (pointer, program); the latest note of a key wins. Bounded: past
// max_entries, entries older than `keep` windows are dropped (all of them if none is that old).
class Table {
public:
	explicit Table(size_t max_entries = size_t {1} << 18u, uint32_t keep = 4)
	    : m_max(max_entries), m_keep(keep) {}

	void Note(const Candidate& c) {
		m_entries[{c.pointer, c.hash}] = c;
		if (m_entries.size() > m_max) {
			Prune(c.window);
		}
	}

	// Candidates for a fault on [page, page + page_size): pointers p < page + page_size with
	// page + page_size - p <= reach, noted in a window within `slack` of `window`; nearest first
	// (distance = page - p, 0 for a pointer inside the page), one per program and stage, at most
	// `max`.
	[[nodiscard]] std::vector<Candidate> Find(uint64_t page, uint64_t page_size, uint64_t reach,
	                                          uint32_t window, uint32_t slack, size_t max) const {
		std::vector<Candidate> out;
		if (max == 0 || page_size == 0 || page > UINT64_MAX - page_size) {
			return out;
		}
		const uint64_t end = page + page_size;
		const uint64_t low = end > reach ? end - reach : 0;
		auto           it  = m_entries.lower_bound({end, 0});
		while (it != m_entries.begin()) {
			--it;
			const auto& c = it->second;
			if (c.pointer < low) {
				break;
			}
			const uint32_t lo_window = window > slack ? window - slack : 0;
			if (c.window < lo_window || c.window > window + slack) {
				continue;
			}
			bool repeated = false;
			for (const auto& o: out) {
				repeated |= o.hash == c.hash && o.stage == c.stage;
			}
			if (repeated) {
				continue;
			}
			out.push_back(c);
			if (out.size() >= max) {
				break;
			}
		}
		return out;
	}

	[[nodiscard]] size_t Size() const noexcept { return m_entries.size(); }

private:
	void Prune(uint32_t window) {
		for (auto it = m_entries.begin(); it != m_entries.end();) {
			it = it->second.window + m_keep < window ? m_entries.erase(it) : std::next(it);
		}
		if (m_entries.size() > m_max) {
			m_entries.clear();
		}
	}

	std::map<std::pair<uint64_t, uint64_t>, Candidate> m_entries;
	size_t                                             m_max;
	uint32_t                                           m_keep;
};

// One stage's candidates: user-data pairs, then SRT pairs, then the recorded SRT bases (a base's
// SrtBase note replaces the SrtPair note of the same pointer).
inline void NoteStage(Table& table, uint64_t hash, uint32_t stage, uint64_t partner,
                      uint32_t window, uint32_t user_data_base, std::span<const uint32_t> user,
                      std::span<const uint32_t>                flat,
                      std::span<const std::array<uint32_t, 2>> bases) {
	auto note = [&](Source source, uint32_t index, uint64_t pointer) {
		Candidate c;
		c.pointer = pointer;
		c.hash    = hash;
		c.partner = partner;
		c.stage   = stage;
		c.window  = window;
		c.index   = static_cast<uint16_t>(index);
		c.source  = source;
		table.Note(c);
	};
	ScanPairs(user, [&](uint32_t i, uint64_t p) { note(Source::UserData, user_data_base + i, p); });
	ScanPairs(flat, [&](uint32_t i, uint64_t p) { note(Source::SrtPair, i, p); });
	for (const auto& [lo, hi]: bases) {
		if (lo >= flat.size() || hi >= flat.size()) continue;
		const uint64_t p = uint64_t {flat[lo]} | (uint64_t {flat[hi]} << 32u);
		if (p != 0) note(Source::SrtBase, lo, p);
	}
}

[[nodiscard]] inline std::string Describe(const Candidate& c, uint64_t page) {
	char        text[192];
	const char* kind = c.source == Source::UserData  ? "ud s"
	                   : c.source == Source::SrtBase ? "srt-base"
	                                                 : "srt";
	const auto  off  = page >= c.pointer ? page - c.pointer : 0;
	if (c.partner != 0) {
		std::snprintf(
		    text, sizeof(text),
		    "%s 0x%016" PRIx64 " (with 0x%016" PRIx64 ") %s[%u:%u] 0x%010" PRIx64 " +0x%" PRIx64,
		    StageName(c.stage), c.hash, c.partner, kind, c.index, c.index + 1u, c.pointer, off);
	} else {
		std::snprintf(text, sizeof(text),
		              "%s 0x%016" PRIx64 " %s[%u:%u] 0x%010" PRIx64 " +0x%" PRIx64,
		              StageName(c.stage), c.hash, kind, c.index, c.index + 1u, c.pointer, off);
	}
	return text;
}

// ---- process-wide state (the hooks) ----

[[nodiscard]] inline uint32_t LineBudget() {
	static const uint32_t budget = [] {
		const char* value = std::getenv("KYTY_FAULT_ATTRIB");
		if (value == nullptr || *value == '\0') return 0u;
		const auto n = std::strtoul(value, nullptr, 10);
		return n == 0 ? 0u : n == 1 ? 4096u : static_cast<uint32_t>(n);
	}();
	return budget;
}

[[nodiscard]] inline bool Enabled() {
	return LineBudget() != 0;
}

[[nodiscard]] inline uint64_t ReachBytes() {
	static const uint64_t reach = [] {
		const char* value = std::getenv("KYTY_FAULT_ATTRIB_REACH_KB");
		const auto  kb =
		    value != nullptr && *value != '\0' ? std::strtoull(value, nullptr, 10) : 2048ull;
		return (kb == 0 ? 2048ull : kb) << 10u;
	}();
	return reach;
}

struct State {
	std::mutex            mutex;
	Table                 table;
	uint32_t              window = 0; // guarded by mutex
	std::atomic<uint64_t> frame {0};
	std::atomic<uint32_t> lines {0};
	// the other stage of the draw being prepared (PrepareGraphicsBindings; GPU thread)
	uint64_t partner = 0;
};

[[nodiscard]] inline State& Global() {
	static State state;
	return state;
}

inline void NoteFrame(uint64_t frame) {
	Global().frame.store(frame, std::memory_order_relaxed);
}

// Called where the fault buffer is scanned: the scan covers the stages noted in this window.
[[nodiscard]] inline uint32_t BeginScan() {
	auto&            s = Global();
	std::scoped_lock lock(s.mutex);
	return s.window++;
}

inline void NoteRuntimeStage(uint64_t hash, uint32_t stage, uint32_t user_data_base,
                             std::span<const uint32_t> user, std::span<const uint32_t> flat,
                             std::span<const std::array<uint32_t, 2>> bases) {
	auto&            s = Global();
	std::scoped_lock lock(s.mutex);
	NoteStage(s.table, hash, stage, s.partner, s.window, user_data_base, user, flat, bases);
}

inline void ReportFault(uint64_t page, uint64_t page_size, uint32_t scan) {
	auto& s = Global();
	if (s.lines.fetch_add(1, std::memory_order_relaxed) >= LineBudget()) {
		return;
	}
	std::vector<Candidate> found;
	{
		std::scoped_lock lock(s.mutex);
		found = s.table.Find(page, page_size, ReachBytes(), scan, 2, 4);
	}
	std::string text;
	for (const auto& c: found) {
		text += text.empty() ? "" : "; ";
		text += Describe(c, page);
	}
	std::fprintf(stderr, "[faultattr] scan %u frame %" PRIu64 " page 0x%010" PRIx64 ": %s\n", scan,
	             s.frame.load(std::memory_order_relaxed), page,
	             found.empty() ? "no pointer candidate within reach (second-level pointer?)"
	                           : text.c_str());
}

} // namespace Libs::Graphics::FaultAttrib
