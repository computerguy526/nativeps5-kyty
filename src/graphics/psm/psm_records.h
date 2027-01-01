#ifndef KYTY_GRAPHICS_PSM_PSM_RECORDS_H_
#define KYTY_GRAPHICS_PSM_PSM_RECORDS_H_

// psm: the counts of indirect draws that a kernel of the game wrote and that only the GPU reads, made safe:
// NPS5_PSM_MESH_SAFE=1 (off), only together with NPS5_PSM_NATIVE_MESH_INDIRECT=3 (psm_settings.h ApplyMeshSafe).
//
// Nothing bounds such a record, and the game may write other things to its memory: one garbage record keeps the GPU
// busy for seconds. So:
//  - Right behind the dispatch that wrote it, or where that is not known yet, right before the draw (which ends the
//    open pass), a kernel of ours takes the record into memory of ours and bounds it. The draw reads only that.
//  - Such records are mostly in the frame's own memory: the next frame has them somewhere else. So what is known is
//    known of the kernel that writes them (Writers): where in its buffer they are, and how large they get. All records of
//    such a buffer are taken behind the dispatch, before a draw has asked for one.
//  - Bounds: the largest index buffer that this kernel's draws had, 65,536 instances, four times the most that a record
//    of its ever had, and a total for all of them in a frame. What is over them draws nothing and is counted.
//  - A kernel is known once the records of its that draws used were right in eight frames. While a frame draws with a
//    record that was not taken, or whose kernel is not known, the delayed mesh record is read on the CPU, as without it
//    (psm_draw.mm DelayedMeshDraw). A record that no dispatch wrote through a binding is known by its address (Sites).
//  - So it is in a level's first 300 frames (Start): every stall that there was came 3 to 16 frames behind a level's first
//    delayed record.
// What this does not bound: how many pixels a draw covers.
// NPS5_PSM_MESH_SAFE=2: only watches, with the mesh record read on the CPU (NPS5_PSM_NATIVE_MESH_INDIRECT=0, which it sets):
// the records are looked at behind the dispatches that wrote them, and counted; every draw reads the game's own record,
// whatever it holds, and no pass is ended for it. No other word is set.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <numeric>
#include <unordered_map>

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

inline constexpr uint32_t Enough     = 8;   // right results
inline constexpr uint64_t Remembered = 300; // frames
inline constexpr uint64_t MostTotal = uint64_t {1} << 24u, LeastTotal = uint64_t {1} << 18u;

// elements: of the index buffer, 0: not known; most: vertices x instances of the results that were right so far.
[[nodiscard]] inline Entry EntryOf(bool indexed, uint32_t elements, uint32_t right, uint64_t most) {
	Entry e;
	e.vertices  = indexed && elements != 0 ? std::min(elements, 1u << 24u) : 1u << 20u;
	e.instances = 1u << 16u;
	e.total     = right >= Enough ? std::clamp(most * 4u, LeastTotal, MostTotal) : MostTotal;
	e.indexed   = indexed ? 1 : 0;
	e.elements  = elements != 0 ? elements : UINT32_MAX;
	return e;
}

// The records that draws use, by their guest addresses. One thread at a time.
class Sites {
public:
	static constexpr size_t   Most       = 1024;
	static constexpr uint32_t Enough     = Records::Enough;
	static constexpr uint64_t Remembered = Records::Remembered;
	static constexpr uint64_t MostTotal = Records::MostTotal, LeastTotal = Records::LeastTotal;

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
	[[nodiscard]] static Entry EntryOf(const Site& site) { return Records::EntryOf(site.indexed, site.elements, site.right, site.most); }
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

// The kernels that write the records of draws. A key: the kernel and the binding that it writes them through. One thread at
// a time.
class Writers {
public:
	static constexpr size_t   Most          = 256;
	static constexpr uint32_t MostRecords   = 1024; // of a buffer
	static constexpr uint64_t LargestBuffer = uint64_t {1} << 16u;

	struct Writer {
		uint32_t first = 0, stride = 0; // where its records are in a buffer, in bytes; no stride: there is one
		bool     indexed     = false;
		uint32_t elements    = 0; // of the largest index buffer; 0: not known
		uint64_t most        = 0; // vertices x instances of its right results
		uint32_t right       = 0; // frames with right results
		uint64_t right_frame = 0; // frame + 1 of the last one
		uint64_t wrong       = 0; // frame + 1 of the last result over its bounds; 0: none
		uint64_t used        = 0; // frame
		[[nodiscard]] uint32_t Bytes() const { return indexed ? 20u : 16u; }
		// How many records a buffer of `size` bytes has.
		[[nodiscard]] uint32_t Count(uint64_t size) const {
			if (size < uint64_t {first} + Bytes()) {
				return 0;
			}
			return stride == 0 ? 1u : static_cast<uint32_t>(std::min<uint64_t>((size - first - Bytes()) / stride + 1u, MostRecords));
		}
	};

	// A draw uses a record at `offset` of a buffer that this kernel wrote. Null: too many kernels.
	Writer* Use(uint64_t key, uint32_t offset, bool indexed, uint32_t elements, uint64_t frame) {
		auto it = m_writers.find(key);
		if (it == m_writers.end()) {
			if (m_writers.size() >= Most) {
				return nullptr;
			}
			it               = m_writers.emplace(key, Writer {}).first;
			it->second.first = offset;
		}
		auto& w = it->second;
		const auto again = [&] { // other records than they were: from the start
			const auto wrong = w.wrong;
			w                = Writer {};
			w.first          = offset;
			w.wrong          = wrong;
		};
		if (w.used != 0 && w.indexed != indexed) {
			again();
		}
		w.indexed = indexed;
		if (offset != w.first) {
			const auto stride = std::gcd(w.stride, offset > w.first ? offset - w.first : w.first - offset);
			if (stride < w.Bytes()) {
				again();
				w.indexed = indexed;
			} else {
				w.stride = stride;
				w.first  = offset % stride;
			}
		}
		w.elements = std::max(w.elements, elements);
		w.used     = frame;
		return &w;
	}
	[[nodiscard]] const Writer* Find(uint64_t key) const {
		const auto it = m_writers.find(key);
		return it != m_writers.end() ? &it->second : nullptr;
	}
	// A record of its that a draw used.
	void Result(uint64_t key, uint64_t total, bool fitted, uint64_t frame) {
		const auto it = m_writers.find(key);
		if (it == m_writers.end()) {
			return;
		}
		auto& w = it->second;
		if (!fitted) {
			w.right = 0;
			w.wrong = std::max(w.wrong, frame + 1u);
			return;
		}
		w.most = std::max(w.most, total);
		if (w.right_frame != frame + 1u) {
			w.right_frame = frame + 1u;
			w.right++;
		}
	}
	[[nodiscard]] bool Known(uint64_t key, uint64_t frame) const {
		const auto* w = Find(key);
		return w != nullptr && w->right >= Enough && (w->wrong == 0 || frame + 1u >= w->wrong + Remembered);
	}
	[[nodiscard]] static Entry EntryOf(const Writer& w) { return Records::EntryOf(w.indexed, w.elements, w.right, w.most); }
	void Forget(uint64_t frame) {
		std::erase_if(m_writers, [frame](const auto& w) { return w.second.used + Remembered < frame; });
	}
	[[nodiscard]] size_t Size() const { return m_writers.size(); }
	[[nodiscard]] size_t CountKnown(uint64_t frame) const {
		return static_cast<size_t>(std::ranges::count_if(m_writers, [&](const auto& w) { return Known(w.first, frame); }));
	}

private:
	std::unordered_map<uint64_t, Writer> m_writers;
};

// The buffers that dispatches have written, in this frame and the one before. One thread at a time.
class Buffers {
public:
	struct Buffer {
		uint64_t size = 0, key = 0, frame = 0;
		bool     taken = false; // its records, and nothing has written there since
		uint32_t place = 0, count = 0, first = 0, stride = 0; // where, then (Writers::Writer)
		uint32_t elements = 0; // of the index buffer that bounds them; 0: none does
		uint64_t kernel = 0, written_at = 0, written = 0; // for the log: what wrote it; what has written there since, bytes
		// Whether a draw with an index buffer of so many may use them: no larger one was known.
		[[nodiscard]] bool Bounds(bool indexed, uint32_t count) const { return !indexed || elements == 0 || count <= elements; }
		// Which of the taken records is at `offset`; -1: none.
		[[nodiscard]] int Index(uint64_t offset) const {
			if (!taken || offset < first) {
				return -1;
			}
			const auto at = offset - first;
			if (stride == 0) {
				return at == 0 ? 0 : -1;
			}
			return at % stride == 0 && at / stride < count ? static_cast<int>(at / stride) : -1;
		}
	};
	// What was written before where this one is, is gone.
	void Add(uint64_t address, const Buffer& buffer) {
		Each(address, buffer.size, [this](auto it) { return m_buffers.erase(it); });
		m_buffers[address] = buffer;
	}
	// Something else writes [address, +size), or somewhere. f(a buffer's address): what was taken of it is old now.
	template <typename F>
	void Wrote(uint64_t address, uint64_t size, F&& f) {
		Each(address, size, [&](auto it) {
			auto& buffer = it->second;
			if (buffer.taken) {
				buffer.written_at = address;
				buffer.written    = size;
				f(it->first);
			}
			buffer.taken = false;
			return std::next(it);
		});
	}
	void WroteAnywhere() {
		for (auto& [address, buffer]: m_buffers) {
			buffer.taken = false;
		}
	}
	// The one that all of [address, +bytes) is in: its own address, or 0.
	uint64_t Find(uint64_t address, uint32_t bytes, const Buffer*& buffer) const {
		auto it = m_buffers.upper_bound(address);
		if (it == m_buffers.begin()) {
			return 0;
		}
		--it;
		buffer = &it->second;
		return address + bytes <= it->first + it->second.size ? it->first : 0;
	}
	void Forget(uint64_t frame) {
		std::erase_if(m_buffers, [frame](const auto& b) { return b.second.frame + 1u < frame; });
	}
	[[nodiscard]] size_t Size() const { return m_buffers.size(); }

private:
	template <typename F>
	void Each(uint64_t address, uint64_t size, F&& f) { // (none is larger than Writers::LargestBuffer, and they lie apart)
		auto it = m_buffers.upper_bound(address);
		if (it != m_buffers.begin() && std::prev(it)->first + std::prev(it)->second.size > address) {
			--it;
		}
		while (it != m_buffers.end() && it->first < address + size) {
			it = f(it);
		}
	}
	std::map<uint64_t, Buffer> m_buffers; // by address
};

// When a level has started, by the frames' mesh draws: at the first one, and at one that comes two seconds or more behind
// the one before it (a load). NPS5_PSM_MESH_START_MS says how long. It was a quarter of a second: a level's particles are
// away for that long many times a minute (four false starts in 100 s of one level, each 300 frames with the wait).
class Start {
public:
	static constexpr uint64_t Pause = 2'000'000'000; // ns
	explicit Start(uint64_t pause = Pause): m_pause(pause) {}
	// A mesh draw in `frame` at `now`. The frame + 1 of the last start.
	uint64_t Draw(uint64_t frame, uint64_t now) {
		m_gap = m_started == 0 ? 0 : now - m_last;
		if (m_started == 0 || now >= m_last + m_pause) {
			m_started = frame + 1u;
		}
		m_last = now;
		return m_started;
	}
	// How long before the last draw there was none, ns (0: it was the first).
	[[nodiscard]] uint64_t Gap() const { return m_gap; }

private:
	uint64_t m_pause, m_started = 0, m_last = 0, m_gap = 0;
};

// How long the delayed mesh record is read on the CPU (as with NPS5_PSM_NATIVE_MESH_INDIRECT=0) behind a level's start
// (Start) or behind a frame that drew with counts of a kernel that is not known yet (psm_draw.mm g_native_counts_frame),
// in frames. NPS5_PSM_MESH_HOLD=<frames> (meshsafe 12-13; default 300, as before). Fewer is the safe form's one
// remaining cost: each held frame stands still for the mid-frame wait (5-14 ms in ASTRO's Sky, mana tree, aloy), a level
// start holds 300-670 of them. Never fewer than HoldLeast: every stall of the mode came 3 to 16 frames behind a level's
// first delayed record (all of them without the frame wait, which the mode now always has: meshind 12-12).
inline constexpr uint64_t HoldDefault = 300, HoldLeast = 32;
inline constexpr uint64_t HoldLead    = 10; // frames before its end the hold starts converting again (a result is there then)
[[nodiscard]] inline uint64_t HoldFrames(const char* word) {
	if (word == nullptr || *word == '\0') {
		return HoldDefault;
	}
	char*      end   = nullptr;
	const auto value = std::strtoll(word, &end, 0);
	if (end == word || *end != '\0' || value <= 0) {
		return HoldDefault;
	}
	return std::clamp<uint64_t>(static_cast<uint64_t>(value), HoldLeast, HoldDefault);
}
// Frame `frame`; counts, started: frame + 1 of the last frame with an unknown kernel's counts / of the last level start
// (0: none). waits: the record is read on the CPU; converts: its conversion is recorded (so a result is there when the
// hold ends).
struct Hold {
	bool waits = false, converts = true;
};
[[nodiscard]] constexpr Hold HoldAt(uint64_t frame, uint64_t counts, uint64_t started, uint64_t hold) {
	const uint64_t from = std::max(counts, started);
	if (from == 0 || from > frame + 1u) {
		return {};
	}
	const uint64_t since = frame + 1u - from;
	const bool     waits = since < hold;
	return {waits, !waits || since + HoldLead >= hold};
}

// --- psm_records.mm ---------------------------------------------------------------------------------------------
inline constexpr uint32_t FrameTotal   = (1u << 26u) / 16u; // vertices x instances of all draws of a frame, in 16s
inline constexpr uint32_t RecordStride = 32;                // of the taken ones

[[nodiscard]] bool On() noexcept;          // draws read the taken records
[[nodiscard]] bool OnlyWatches() noexcept; // they do not
void               Init();
void               Prebuild(); // meshnow K5: psm_take_records built now
// Any thread: all `count` records of a draw, `stride` bytes apart, are known. elements: of its index buffer.
[[nodiscard]] bool Known(uint64_t address, uint32_t count, uint64_t stride, bool indexed, uint32_t elements);
// The recording thread. A dispatch: before its resources are bound, for each buffer it may write, and behind it, in its
// encoder, where the records it wrote are taken; and once more those of other dispatches that it has written over.
void BeginDispatch() noexcept;
void NoteBuffer(uint32_t binding, uint64_t address, uint64_t size);
void AfterDispatch(uint64_t kernel);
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
// So far (tests): draws' records over their bounds; draws whose record had been taken behind its dispatch; frames in which
// nothing would have had to wait.
uint64_t CountOver() noexcept;
uint64_t CountTaken() noexcept;
uint64_t CountFree() noexcept;

} // namespace Libs::Graphics::Psm::Records

#endif // KYTY_GRAPHICS_PSM_PSM_RECORDS_H_
