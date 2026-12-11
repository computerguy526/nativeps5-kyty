#ifndef KYTY_GRAPHICS_PSM_PSM_RECORDS_H_
#define KYTY_GRAPHICS_PSM_PSM_RECORDS_H_

// psm: the counts of indirect draws that a kernel of the game wrote and that only the GPU reads, made safe:
// NPS5_PSM_MESH_SAFE=1 (off), only together with NPS5_PSM_NATIVE_MESH_INDIRECT=3 (psm_settings.h ApplyMeshSafe).
//
// Nothing bounds such a record, and the game may write other things to its memory: one garbage record keeps the GPU
// busy for seconds. So:
//  - Right behind the dispatch that wrote it, or where that is not known yet, right before the draw (which ends the
//    open pass), a kernel of ours takes the record into memory of ours and bounds it. The draw reads only that.
//  - Bounds: the draw's index buffer, 65,536 instances, four times the most that the record ever had, and a total for
//    all of them in a frame. What is over them draws nothing and is counted.
//  - A record is known once it was right in eight frames. While a frame draws with one that is not, the delayed mesh
//    record is read on the CPU, as without it (psm_draw.mm DelayedMeshDraw).
//  - So it is in a level's first 300 frames (Start): both stalls that there were came right behind a level's load.
// What this does not bound: how many pixels a draw covers.
// NPS5_PSM_MESH_SAFE=2: only watches, with the mesh record read on the CPU (NPS5_PSM_NATIVE_MESH_INDIRECT=0, which it sets):
// the records are looked at behind the dispatches that wrote them, and counted; every draw reads the game's own record,
// whatever it holds, and no pass is ended for it. No other word is set.

#include <algorithm>
#include <cstdint>
#include <map>

namespace Libs::Graphics::Psm::Records {

// What the kernel is told of one record.
struct Entry {
	uint64_t address = 0;                   // where it is for the GPU
	uint64_t total   = 0;                   // vertices x instances, at most
	uint32_t vertices = 0, instances = 0;   // at most
	uint32_t indexed  = 0;                  // five dwords, else four
	uint32_t elements = UINT32_MAX;         // of the index buffer
};
static_assert(sizeof(Entry) == 32);

// The kernel's arithmetic. record: vertices, instances, first index (or vertex), ...
[[nodiscard]] constexpr bool Fits(const Entry& e, const uint32_t record[5]) {
	return record[0] <= e.vertices && record[1] <= e.instances && uint64_t {record[0]} * record[1] <= e.total &&
	       (e.indexed == 0 || uint64_t {record[2]} + record[0] <= e.elements);
}

// The records that draws use, by their guest addresses. One thread at a time.
class Sites {
public:
	static constexpr size_t   Most       = 1024;
	static constexpr uint32_t Enough     = 8;   // right results
	static constexpr uint64_t Remembered = 300; // frames
	static constexpr uint64_t MostTotal = uint64_t {1} << 24u, LeastTotal = uint64_t {1} << 18u;

	struct Site {
		bool     indexed  = false;
		uint32_t elements = 0; // of its index buffer; 0: not known
		uint64_t most     = 0; // vertices x instances of its right results
		uint32_t right    = 0; // how many of those there were
		uint64_t used     = 0; // frame
		uint64_t wrong    = 0; // frame + 1 of the last result over its bounds; 0: none
		uint64_t taken    = 0; // frame + 1 in which it was taken and not written since; 0: not
		uint32_t place    = 0; // where, then
		[[nodiscard]] uint32_t Bytes() const { return indexed ? 20u : 16u; }
	};

	// A draw reads the record at `address`. Null: too many of them.
	Site* Use(uint64_t address, bool indexed, uint32_t elements, uint64_t frame) {
		auto it = m_sites.find(address);
		if (it == m_sites.end()) {
			if (m_sites.size() >= Most) {
				return nullptr;
			}
			it = m_sites.emplace(address, Site {}).first;
		} else if (it->second.indexed != indexed) {
			it->second = Site {}; // another draw's
		}
		auto& site    = it->second;
		site.indexed  = indexed;
		site.elements = std::max(site.elements, elements);
		site.used     = frame;
		return &site;
	}
	[[nodiscard]] Site* Find(uint64_t address) {
		const auto it = m_sites.find(address);
		return it != m_sites.end() ? &it->second : nullptr;
	}
	// The GPU writes [address, +size): f(address) for the records in it that the last two frames drew with.
	template <typename F>
	void Wrote(uint64_t address, uint64_t size, uint64_t frame, F&& f) {
		for (auto it = m_sites.lower_bound(address >= 20u ? address - 19u : 0u); it != m_sites.end() && it->first < address + size; ++it) {
			if (it->first + it->second.Bytes() <= address) {
				continue;
			}
			it->second.taken = 0;
			if (it->second.used + 2u > frame) {
				f(it->first);
			}
		}
	}
	// ... or somewhere, nobody knows where.
	void WroteAnywhere() {
		for (auto& [address, site]: m_sites) {
			site.taken = 0;
		}
	}
	[[nodiscard]] static Entry EntryOf(const Site& site) {
		Entry e;
		e.vertices  = site.indexed && site.elements != 0 ? std::min(site.elements, 1u << 24u) : 1u << 20u;
		e.instances = 1u << 16u;
		e.total     = site.right >= Enough ? std::clamp(site.most * 4u, LeastTotal, MostTotal) : MostTotal;
		e.indexed   = site.indexed ? 1 : 0;
		e.elements  = site.elements != 0 ? site.elements : UINT32_MAX;
		return e;
	}
	// What a taken record was: vertices x instances; whether it fitted.
	void Result(uint64_t address, uint64_t total, bool fitted, uint64_t frame) {
		auto* site = Find(address);
		if (site == nullptr) {
			return;
		}
		if (!fitted) {
			site->right = 0;
			site->wrong = frame + 1u;
			return;
		}
		site->most = std::max(site->most, total);
		site->right++;
	}
	[[nodiscard]] bool Known(uint64_t address, uint64_t frame) const {
		const auto it = m_sites.find(address);
		return it != m_sites.end() && it->second.right >= Enough && (it->second.wrong == 0 || frame + 1u >= it->second.wrong + Remembered);
	}
	void Forget(uint64_t frame) {
		std::erase_if(m_sites, [frame](const auto& s) { return s.second.used + Remembered < frame; });
	}
	[[nodiscard]] size_t Size() const { return m_sites.size(); }
	[[nodiscard]] size_t CountKnown(uint64_t frame) const {
		return static_cast<size_t>(std::ranges::count_if(m_sites, [&](const auto& s) { return Known(s.first, frame); }));
	}

private:
	std::map<uint64_t, Site> m_sites;
};

// When a level has started, by the frames' mesh draws: at the first one, and at one that comes a quarter of a second or
// more behind the one before it (a load).
class Start {
public:
	static constexpr uint64_t Pause = 250'000'000; // ns
	// A mesh draw in `frame` at `now`. The frame + 1 of the last start.
	uint64_t Draw(uint64_t frame, uint64_t now) {
		if (m_started == 0 || now >= m_last + Pause) {
			m_started = frame + 1u;
		}
		m_last = now;
		return m_started;
	}

private:
	uint64_t m_started = 0, m_last = 0;
};

// --- psm_records.mm ---------------------------------------------------------------------------------------------
inline constexpr uint32_t FrameTotal   = (1u << 26u) / 16u; // vertices x instances of all draws of a frame, in 16s
inline constexpr uint32_t RecordStride = 32;                // of the taken ones

[[nodiscard]] bool On() noexcept;          // draws read the taken records
[[nodiscard]] bool OnlyWatches() noexcept; // they do not
void               Init();
// Any thread: all `count` records of a draw, `stride` bytes apart, are known.
[[nodiscard]] bool Known(uint64_t address, uint32_t count, uint64_t stride);
// The recording thread. Behind a dispatch, in its encoder: takes the records it wrote.
void AfterDispatch();
void FrameEnd();

// Where a draw's `count` records are in memory of ours, RecordStride apart.
struct Place {
	void*    buffer = nullptr; // id<MTLBuffer>, kept; null: not (the draw must not be made)
	uint64_t offset = 0;
	uint64_t encoder = 0; // the one that writes them (Sync::EncoderSerial)
};
// elements: of the draw's index buffer, 0: not known. May end the open pass.
[[nodiscard]] Place ForDraw(uint64_t address, uint32_t count, uint64_t stride, bool indexed, uint32_t elements);
// OnlyWatches(): a draw is about to be recorded that reads these from the game's memory.
void WatchDraw(uint64_t address, uint32_t count, uint64_t stride, bool indexed, uint32_t elements);
uint64_t CountOver() noexcept; // records over their bounds so far (tests)

} // namespace Libs::Graphics::Psm::Records

#endif // KYTY_GRAPHICS_PSM_PSM_RECORDS_H_
