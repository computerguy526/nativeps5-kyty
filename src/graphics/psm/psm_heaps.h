#ifndef KYTY_GRAPHICS_PSM_PSM_HEAPS_H_
#define KYTY_GRAPHICS_PSM_PSM_HEAPS_H_

// psm: heaps a program is handed the base of, and the first touch of a page inside one.
//
// A shader that reads guest memory through a pointer meets a page nothing has put into the page table as zeros: for the frame
// that first uses it (a level's first use of some data), and whatever is made from them is wrong for that frame. A skinning
// kernel given zeros writes vertices at the origin or at nonsense: one frame of a vertex explosion. The normal renderer cured
// it twice: a table behind a user-data pointer (KYTY_DMA_PREFAULT_EXTENT_KB, psm has it), and the heap a kernel indexes deep
// into from a base in its flattened SRT, which the recompiler never recorded, with second-level pointers in what it loads
// (KYTY_DMA_PREFAULT_BASES_KB and KYTY_BDA_FAULT_NEIGHBOURS_KB). This is the second pair, the decisions only: which bases of a
// stage are heaps, when one is walked, which mappings made later inside a walked heap are made resident before the next
// stage, and the window around a first touch. The page table is the caller's (Memory::BackPointer).
//
// What it costs: pages of guest memory that were mapped already become resident for the GPU (psm copies nothing: it is the
// same physical memory), at most `bytes` behind each distinct base once per mapping change; the normal renderer measured
// 60-125 MiB of buffers a level for 16 MiB bases.
//
// Pure: tests/psm/psm_heaps_test.cpp.

#include "graphics/host_gpu/renderer/cache/dmaPrefaultBases.h"

#include <cstdint>
#include <mutex>
#include <span>
#include <vector>

namespace Libs::Graphics::Psm::Heaps {

namespace Pf = Libs::Graphics::DmaPrefaultBases;

// What the stage's pointers are in the order they are walked: user-data pairs, then every pair of the flattened SRT.
class Walker {
public:
	explicit Walker(uint64_t bytes = 0): m_bytes(bytes) {}
	void     SetBytes(uint64_t bytes) { m_bytes = bytes; }
	[[nodiscard]] uint64_t Bytes() const noexcept { return m_bytes; }

	// is_mapped(address): the page is in a mapping. back(address, bytes): puts [address, +bytes) into the page table.
	// Walks every base of the stage that is mapped and has not been walked since the mapping generation changed in an earlier
	// frame. Returns the number of bases walked.
	template <typename Mapped, typename Back>
	uint32_t Stage(std::span<const uint32_t> user, uint32_t user_data_base, std::span<const uint32_t> flat, uint64_t generation,
	               uint64_t frame, Mapped&& is_mapped, Back&& back) {
		if (m_bytes == 0) return 0;
		static thread_local std::vector<Pf::Base> found;
		Pf::CandidatesInto(user, user_data_base, flat, found);
		uint32_t walked = 0;
		for (const auto& base: found) {
			if (!is_mapped(base.address)) continue;
			{
				const std::scoped_lock lock(m_lock);
				if (!m_memo.ShouldWalk(base.address, generation, frame)) continue;
				m_spans.Register(base.address, m_bytes);
			}
			back(base.address, m_bytes);
			walked++;
		}
		return walked;
	}

	// A new mapping: queued when it lies inside a heap that was walked.
	bool NoteMap(uint64_t address, uint64_t size) {
		const std::scoped_lock lock(m_lock);
		return m_spans.NoteMap(address, size);
	}
	// Mappings made inside walked heaps since the last call, made resident before the next stage reads (a heap mapped and used
	// in the same frame; a page remapped).
	template <typename Back>
	uint32_t Pending(Back&& back) {
		std::vector<Pf::HeapSpans::Range> ranges;
		{
			const std::scoped_lock lock(m_lock);
			if (!m_spans.HasPending()) return 0;
			ranges = m_spans.TakePending();
		}
		for (const auto& r: ranges) back(r.start, r.size);
		return static_cast<uint32_t>(ranges.size());
	}

private:
	uint64_t                 m_bytes = 0;
	Pf::Memo                 m_memo;
	std::mutex               m_lock; // stages come from several threads, NoteMap from the guest's map calls
	Pf::HeapSpans            m_spans;
};

// The window made resident around a first touch of `address`: the naturally aligned power of two of at most `bytes`, at least a
// page. {0, 0}: off or past the guest.
[[nodiscard]] constexpr Pf::Window FaultWindow(uint64_t address, uint64_t bytes, uint64_t page) noexcept {
	return Pf::NeighbourWindow(address, bytes, page);
}

// Counts of first touches for the log: "first touches N (M frames) in S s".
struct FirstTouches {
	uint64_t pages = 0, frames = 0, last_frame = UINT64_MAX;
	void     Note(uint64_t frame) {
		pages++;
		if (frame != last_frame) {
			last_frame = frame;
			frames++;
		}
	}
};

} // namespace Libs::Graphics::Psm::Heaps

#endif // KYTY_GRAPHICS_PSM_PSM_HEAPS_H_
