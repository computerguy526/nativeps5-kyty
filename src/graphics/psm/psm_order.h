#ifndef KYTY_GRAPHICS_PSM_ORDER_H_
#define KYTY_GRAPHICS_PSM_ORDER_H_

// psm: which encoder last wrote a piece of guest memory (psm_sync, NPS5_PSM_VERTEX_WAIT=3). No Metal in here.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <vector>

namespace Libs::Graphics::Psm {

// Encoders are numbered as they begin. Every 4 KiB page (modulo 1 GiB) holds the number of the newest encoder
// that wrote into it. It errs towards newer ones only: pages 1 GiB apart share a number.
class WriteMarks {
public:
	static constexpr uint32_t PageBits = 12;
	static constexpr uint64_t Slots    = uint64_t {1} << 18u;
	static constexpr uint64_t Most     = uint64_t {64} << 20u; // a larger range counts as everything

	// [lo, hi) is written by encoder `mark`.
	void Note(uint64_t lo, uint64_t hi, uint64_t mark) {
		if (hi <= lo) {
			return;
		}
		m_generation++;
		if (hi - lo > Most) {
			m_wide = std::max(m_wide, mark);
			return;
		}
		for (uint64_t page = lo >> PageBits; page <= (hi - 1) >> PageBits; page++) {
			auto& slot = m_pages[page % Slots];
			slot       = std::max(slot, static_cast<uint32_t>(mark));
		}
	}
	// Somewhere, nobody knows where.
	void NoteAnywhere(uint64_t mark) {
		m_wide = std::max(m_wide, mark);
		m_generation++;
	}

	// The newest encoder that may have written part of [lo, hi); 0: none has.
	[[nodiscard]] uint64_t Newest(uint64_t lo, uint64_t hi) {
		if (hi <= lo) {
			return 0;
		}
		// Draws bind the same ranges again and again.
		auto& known = m_known[((lo >> 4u) ^ (lo >> 13u) ^ hi) % m_known.size()];
		if (known.lo == lo && known.hi == hi && known.generation == m_generation) {
			return known.mark;
		}
		uint64_t mark = m_wide;
		if (hi - lo > Most) {
			mark = UINT64_MAX;
		} else {
			for (uint64_t page = lo >> PageBits; page <= (hi - 1) >> PageBits; page++) {
				mark = std::max<uint64_t>(mark, m_pages[page % Slots]);
			}
		}
		known = {lo, hi, m_generation, mark};
		return mark;
	}

private:
	struct Known {
		uint64_t lo = 0, hi = 0, generation = 0, mark = 0;
	};
	std::vector<uint32_t>   m_pages = std::vector<uint32_t>(Slots);
	std::array<Known, 1024> m_known {};
	uint64_t                m_wide = 0, m_generation = 1;
};

// The writes noted for an encoder that may not have begun yet: a dispatch's resources are resolved first. Each
// counts for the encoder it was noted for and for those that begin until it is settled (the dispatch is encoded), or
// until three have begun.
class PendingWrites {
public:
	void Add(uint64_t lo, uint64_t hi, uint64_t mark, WriteMarks& marks) {
		marks.Note(lo, hi, mark);
		m_writes.push_back({lo, hi, mark, 0});
	}
	// Encoder `mark` began.
	void Began(uint64_t mark, WriteMarks& marks) {
		for (auto& w: m_writes) {
			if (w.mark < mark) {
				marks.Note(w.lo, w.hi, mark);
				w.mark = mark;
			}
			w.age++;
		}
		std::erase_if(m_writes, [](const Write& w) { return w.age >= 3; });
	}
	// What was noted is recorded in encoder `mark`.
	void Settle(uint64_t mark, WriteMarks& marks) {
		for (const auto& w: m_writes) {
			if (w.mark < mark) {
				marks.Note(w.lo, w.hi, mark);
			}
		}
		m_writes.clear();
	}
	[[nodiscard]] size_t Size() const noexcept { return m_writes.size(); }

private:
	struct Write {
		uint64_t lo, hi, mark;
		uint32_t age;
	};
	std::vector<Write> m_writes;
};

// What one render pass's vertex stages wait for: encoder numbers, each behind all smaller ones.
class VertexOrder {
public:
	static constexpr uint64_t Fences = 256; // encoder n's fence is n % Fences

	void Begin(uint64_t pass) {
		m_pass  = pass;
		m_waits = 0;
	}
	// A draw of the pass reads what encoder `mark` wrote; all up to `done` are complete. The encoder whose fence to
	// wait for, 0: none is needed. (A mark that is not before the pass, or not known, is the newest before it.)
	[[nodiscard]] uint64_t Needs(uint64_t mark, uint64_t done) {
		mark = std::min(mark, m_pass - 1u);
		if (mark <= m_waits || mark <= done) {
			return 0;
		}
		// Its fence is in use again already: the oldest one that is not.
		mark = m_pass >= Fences ? std::max(mark, m_pass - Fences + 1u) : mark;
		if (mark <= m_waits) {
			return 0;
		}
		m_waits = mark;
		return mark;
	}
	[[nodiscard]] uint64_t Waits() const noexcept { return m_waits; }

private:
	uint64_t m_pass = 0, m_waits = 0;
};

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_ORDER_H_
