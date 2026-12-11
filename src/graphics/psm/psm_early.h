#ifndef KYTY_GRAPHICS_PSM_PSM_EARLY_H_
#define KYTY_GRAPHICS_PSM_PSM_EARLY_H_

// psm: does the game write over memory that the GPU has yet to read? NPS5_PSM_EARLY_CHECK=1 (off, a diagnostic: a thread
// that looks every half a millisecond).
//
// The GPU reads the game's memory where it is, when it gets there. A game that is told too early that a frame is done
// (NPS5_PSM_FRAME_DONE=0), or that gets ahead since nothing waits, writes the next frame's constants, counts and matrices
// over those: what the GPU then makes of them is arbitrary, up to a draw that takes seconds.
//  - Some of the small buffers that draws and dispatches read are remembered with their first bytes, as they are recorded.
//    Not those that the GPU itself has yet to write.
//  - One that has other bytes while the GPU is not done with its command buffer was written over early. (A lower bound:
//    the bytes that nobody looked at, and the last half a millisecond, are missed.)
// One line every 300 frames: "early: ...".

#include <cstdint>
#include <cstring>
#include <vector>

namespace Libs::Graphics::Psm::Early {

inline constexpr uint32_t Bytes    = 64;      // of a buffer
inline constexpr uint64_t Largest  = 1u << 16u; // buffer
inline constexpr uint64_t OneIn    = 8;       // reads
inline constexpr size_t   Most     = 1024;    // at a time

struct Read {
	uint64_t address = 0, tick = 0, frame = 0;
	uint32_t size    = 0; // at most Bytes
	bool     other   = false; // had other bytes when the watch looked last
	uint8_t  bytes[Bytes] {};
};
struct Write {
	uint64_t address = 0, size = 0;
};

// The reads that are watched. One thread.
class Watch {
public:
	struct Counts {
		uint64_t seen    = 0;                   // until the GPU was done
		uint64_t early   = 0, age[3] {};        // of those: written over before; in the frame that recorded them, one later, later
		uint64_t gpu     = 0;                   // given up: the GPU writes there
		uint64_t dropped = 0;                   // given up: too many
		uint64_t address = 0;                   // the last early one, and its first different word
		uint32_t was = 0, is = 0;
	};

	void Add(const Read& read) {
		if (m_reads.size() < Most) {
			m_reads.push_back(read);
		} else {
			m_counts.dropped++;
		}
	}
	// The GPU writes there (recorded, not done).
	void GpuWrites(const Write& w) {
		m_counts.gpu += std::erase_if(m_reads, [&](const Read& r) { return r.address < w.address + w.size && w.address < r.address + r.size; });
	}
	void GpuWritesAnywhere() {
		m_counts.gpu += m_reads.size();
		m_reads.clear();
	}
	// done(tick): the GPU is done with it; load(address, out, size): memory, false: not there. What is different twice in a
	// row (so that a write of the GPU's that was recorded meanwhile is known) while the GPU is not done was written early.
	template <typename Done, typename Load>
	void Look(uint64_t frame, Done&& done, Load&& load) {
		std::erase_if(m_reads, [&](Read& r) {
			uint8_t    now[Bytes];
			const bool there = load(r.address, now, r.size);
			const bool other = !there || std::memcmp(now, r.bytes, r.size) != 0;
			if (done(r.tick)) { // (asked after the bytes were read)
				m_counts.seen++;
				return true;
			}
			if (!other || !r.other) {
				r.other = other;
				return false;
			}
			m_counts.seen++;
			m_counts.early++;
			m_counts.age[frame <= r.frame ? 0 : frame == r.frame + 1u ? 1 : 2]++;
			m_counts.address = r.address;
			for (uint32_t i = 0; there && i + 4u <= r.size; i += 4u) {
				if (std::memcmp(now + i, r.bytes + i, 4) != 0) {
					m_counts.address = r.address + i;
					std::memcpy(&m_counts.was, r.bytes + i, 4);
					std::memcpy(&m_counts.is, now + i, 4);
					break;
				}
			}
			return true;
		});
	}
	[[nodiscard]] const Counts& Get() const { return m_counts; }

private:
	std::vector<Read> m_reads;
	Counts            m_counts;
};

// --- psm_early.mm -----------------------------------------------------------------------------------------------
void Init(); // behind Sync::Initialize
void FrameEnd();
// Of all so far (tests): those that were written over early, those that were watched to the end.
uint64_t CountEarly() noexcept;
uint64_t CountSeen() noexcept;

} // namespace Libs::Graphics::Psm::Early

#endif // KYTY_GRAPHICS_PSM_PSM_EARLY_H_
