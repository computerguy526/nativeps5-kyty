#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_LODSTATS_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_LODSTATS_H_

// psmetal: the mip statistics behind GET_LOD_STATS (which mip level of a texture the frame sampled;
// a game streams its textures by them). NPS5_PSM_LODSTATS=1 turns them on (default off: no report is
// written, as a game without data sees it). The report's layout and the counting rule are the shared
// ones (host_gpu/renderer/lodStatsReport.h), the pixel programs the recompiler's instrumented ones,
// used only by draws of a texture whose T# has a counter.
//
// The GPU never copies or clears the counters: they live in a ring of shared buffers. A report takes
// the buffer the draws so far counted into out of use and gives the next draws an empty one, in the
// middle of a pass if need be; when the tick has completed, the CPU writes the report from it.

#include "graphics/host_gpu/renderer/lodStatsReport.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <span>

namespace Libs::Graphics::Psm::LodStats {

namespace Format = LodStatsReport;

inline constexpr uint32_t Words        = Format::Entries * 2u; // finest levels, then counts
inline constexpr uint32_t CounterBytes = Words * sizeof(uint32_t);

// A texture of the draw has a counter (T# MIP_STATS_CNT_EN), so its instrumented program is wanted.
[[nodiscard]] inline bool AnyCounter(std::span<const ShaderRecompiler::IR::DescriptorValue> images) {
	for (const auto& image: images) {
		if (((image.dwords[5] >> 25u) & 1u) != 0) {
			return true;
		}
	}
	return false;
}

// The shader's field of one image: view_first is the guest level that the bound view's level 0 shows
// (BASE_LEVEL, MIN_LOD and the levels the texture leaves out), so that levels are the guest's own.
[[nodiscard]] inline uint32_t Field(const uint32_t* words, uint32_t view_first, bool count_clamped) {
	const auto field = Format::ImageField(words, true, count_clamped);
	return (field & Format::NoCounterFlag) != 0
	           ? field
	           : (field & ~0xf00u) | (view_first < 15u ? view_first : 15u) << 8u;
}

// GET_LOD_STATS's control word: bit 19 report and reset, bit 18 force a reset.
[[nodiscard]] inline bool Resets(uint32_t control) {
	return ((control >> 18u) & 3u) != 0;
}

class CounterRing {
public:
	static constexpr uint32_t Slots     = 32;
	static constexpr uint32_t SlotBytes = 4096;
	static constexpr uint32_t Bytes     = Slots * SlotBytes;
	static_assert(CounterBytes <= SlotBytes);

	// memory: Bytes of CPU-visible memory.
	void Init(void* memory) {
		m_memory = static_cast<uint8_t*>(memory);
		for (uint32_t i = 0; i < Slots; i++) {
			Clear(Counters(i));
			m_busy[i].store(i == 0, std::memory_order_relaxed);
		}
		Clear(m_kept.data());
		m_current = 0;
	}
	// Recording thread. The slot draws count into.
	[[nodiscard]] uint32_t Current() const { return m_current; }
	// Recording thread, at a report: the slot of the draws so far, which no later draw counts into.
	// -1: the GPU still has every other one (they go on counting into this one).
	int Take() {
		const uint32_t next = (m_current + 1u) % Slots;
		if (m_busy[next].load(std::memory_order_acquire)) {
			return -1;
		}
		m_busy[next].store(true, std::memory_order_relaxed);
		const auto taken = m_current;
		m_current        = next;
		return static_cast<int>(taken);
	}
	// In the order of Take(), when the GPU is done with the slot (one thread at a time): the report
	// (Format::ReportSize bytes) since the last reset, then the slot is free again.
	void Finish(uint32_t slot, bool reset, uint8_t* report) {
		auto* words = Counters(slot);
		for (uint32_t i = 0; i < Format::Entries; i++) {
			m_kept[i] = std::min(m_kept[i], words[i]);
			m_kept[Format::Entries + i] += words[Format::Entries + i];
		}
		(void)Format::PackReport(m_kept.data(), report);
		if (reset) {
			Clear(m_kept.data());
		}
		Clear(words);
		m_busy[slot].store(false, std::memory_order_release);
	}
	// The same for a slot that only a part of its draws counted into: what they counted is dropped.
	void Discard(uint32_t slot, bool reset) {
		if (reset) {
			Clear(m_kept.data());
		}
		Clear(Counters(slot));
		m_busy[slot].store(false, std::memory_order_release);
	}
	[[nodiscard]] uint32_t* Counters(uint32_t slot) const {
		return reinterpret_cast<uint32_t*>(m_memory + size_t {slot} * SlotBytes);
	}

private:
	static void Clear(uint32_t* words) {
		std::memset(words, 0xff, Format::Entries * sizeof(uint32_t)); // Format::Unsampled
		std::memset(words + Format::Entries, 0, Format::Entries * sizeof(uint32_t));
	}

	uint8_t*                             m_memory  = nullptr;
	uint32_t                             m_current = 0;
	std::array<std::atomic<bool>, Slots> m_busy {};
	std::array<uint32_t, Words>          m_kept {}; // counted since the last reset (Finish)
};

// Reports of draws that all counted, for the reports of draws that did not (NPS5_PSM_LODSTATS_EVERY). A game that asks
// several times a frame gets them again in their order. One thread at a time.
class Repeats {
public:
	using Report = std::array<uint8_t, Format::ReportSize>;
	// The report of draws that counted.
	void Keep(const Report& report) {
		if (m_repeats) { // the first of a new stretch
			m_repeats = false;
			m_size    = 0;
			m_next    = 0;
		}
		m_reports[m_size % m_reports.size()] = report;
		m_size                               = m_size + 1u < m_reports.size() ? m_size + 1u : static_cast<uint32_t>(m_reports.size());
	}
	// The one to write instead. Null: none was kept yet.
	const Report* Next() {
		if (m_size == 0) {
			return nullptr;
		}
		m_repeats = true;
		return &m_reports[m_next++ % m_size];
	}

private:
	std::array<Report, 8> m_reports {};
	uint32_t              m_size = 0, m_next = 0;
	bool                  m_repeats = false;
};
// Whether the draws of this frame count: two frames in every `every` do, so that at least one report is whole.
[[nodiscard]] constexpr bool CountsIn(uint64_t frame, uint32_t every) {
	return every <= 2u || frame % every < 2u;
}

[[nodiscard]] bool Enabled() noexcept; // NPS5_PSM_LODSTATS=1 and KYTY_LOD_STATS_MODE=gpu (read once)
// NPS5_PSM_LODSTATS_EVERY=<n> (default 1: every frame): the draws of two frames in every n count, and the reports of the
// others say what those found. A pixel program that counts stores to memory, and behind one that does the GPU shades
// what is hidden, too. Not counting: the draw uses its plain program, which is noted. (A draw whose counting program is
// not built yet uses the plain one as well, and is not noted: the reports of all the others go on.)
[[nodiscard]] bool Counting() noexcept;
void               NoteLeftOut() noexcept;
// NPS5_PSM_LODSTATS_WAIT=1 (off): draws wait for their counting program, and the first one for those of a list. (The
// test suites' NPS5_PSM_PIPE_WAIT_MS=-1 too.)
[[nodiscard]] bool Waits() noexcept;
[[nodiscard]] bool CountClamped() noexcept; // KYTY_LOD_STATS_COUNT (read once)
// The counters of the draw being recorded: CounterBytes at this GPU address.
[[nodiscard]] uint64_t CounterAddress();

} // namespace Libs::Graphics::Psm::LodStats

namespace Libs::Graphics::Psm {
// GET_LOD_STATS at this point of the stream (destination: guest address of the report or 0, size, the packet's control dword):
// LodStatsCounter::Report forwards here; Keel::Renderer::lod_report too.
void LodReport(uint64_t destination, uint32_t size, uint32_t control);
} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_LODSTATS_H_
