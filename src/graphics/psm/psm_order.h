#ifndef KYTY_GRAPHICS_PSM_ORDER_H_
#define KYTY_GRAPHICS_PSM_ORDER_H_

// psm: which encoder last touched a piece of guest memory, and which encoders another one waits for (psm_sync,
// NPS5_PSM_VERTEX_WAIT=3, NPS5_PSM_COMPUTE_WAIT=1). No Metal in here.
//
// Encoders are numbered as they begin. Most are strict: they end behind everything begun before them, so waiting
// for one is waiting for all before it. A loose one, a compute encoder that waits only for what it needs, says
// nothing of the strict ones before it; it is behind the loose ones before it. A strict one is behind those, too.

#include "graphics/psm/psm.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace Libs::Graphics::Psm {

// NPS5_PSM_WAIT_ORDER=1 (default off): a wait of the stream that the command processor passed on a label whose GPU
// work has not completed (NPS5_PSM_LABELS=auto/split: the label's pending value) orders what follows it. On the console
// the work before the label has finished when the wait passes; here it is only recorded, and a render pass's vertex
// stages wait for nothing they are not told of: they run while the kernels recorded before the wait still do, and read
// through pointers what those kernels write (lists, skinned vertices, per-draw records of fresh memory): offsets that
// nothing wrote yet, a GPU address fault. With completion labels the command processor itself waited there.
// The rule: every pass begun after such a wait has all its stages wait for all encoders before it, until the GPU has
// completed the encoders that were recorded when the wait passed. Encoders are numbered as they begin, from 1.
struct WaitOrder {
	uint64_t mark = 0; // the newest encoder recorded before a passed wait's successors (0: none)

	// The first pass after a passed wait begins as `encoder`.
	void Passed(uint64_t encoder) noexcept { mark = std::max(mark, encoder == 0 ? 0 : encoder - 1u); }
	// Whether a pass that begins now waits with all its stages; done: the newest encoder the GPU has completed.
	[[nodiscard]] bool Needs(uint64_t done) const noexcept { return mark > done; }
};

// The newest strict and the newest loose encoder of some, 0: none.
struct Mark {
	uint64_t strict = 0, loose = 0;

	void Take(const Mark& other) {
		strict = std::max(strict, other.strict);
		loose  = std::max(loose, other.loose);
	}
	[[nodiscard]] bool Any() const noexcept { return strict != 0 || loose != 0; }
	bool operator==(const Mark&) const = default;
};
inline constexpr uint64_t AnyEncoder = UINT64_MAX; // Mark::strict: not known which

// Every 4 KiB page (modulo 1 GiB) holds the newest encoder noted for it. It errs towards newer ones only: pages
// 1 GiB apart share a number.
class WriteMarks {
public:
	static constexpr uint32_t PageBits = 12;
	static constexpr uint64_t Slots    = uint64_t {1} << 18u;
	static constexpr uint64_t Most     = uint64_t {64} << 20u; // a larger range counts as everything

	explicit WriteMarks(bool hierarchy = EnvBool("NPS5_PSM_WRITEMARKS_HIER", false))
	    : m_groups(hierarchy ? GroupCount : 0) {}

	// [lo, hi) is touched by encoder `mark`.
	void Note(uint64_t lo, uint64_t hi, uint64_t mark, bool loose = false) {
		if (hi <= lo) {
			return;
		}
		auto& noted = m_noted[((lo >> 4u) ^ (lo >> 13u) ^ hi) % m_noted.size()];
		if (noted.lo == lo && noted.hi == hi && noted.mark == mark && noted.loose == loose) {
			return;
		}
		noted = {lo, hi, mark, loose};
		m_generation++;
		if (hi - lo > Most) {
			(loose ? m_wide.loose : m_wide.strict) = std::max(loose ? m_wide.loose : m_wide.strict, mark);
			return;
		}
		const auto value = static_cast<uint32_t>(mark << 1u) | (loose ? 1u : 0u);
		for (uint64_t page = lo >> PageBits; page <= (hi - 1) >> PageBits; page++) {
			auto& slot = m_pages[page % Slots];
			slot       = std::max(slot, value);
		}
		if (!m_groups.empty()) {
			const auto last = ((hi - 1) >> PageBits) / GroupPages;
			for (auto g = (lo >> PageBits) / GroupPages; g <= last; g++) {
				m_groups[g % GroupCount].dirty = true;
			}
		}
	}
	// Somewhere, nobody knows where.
	void NoteAnywhere(uint64_t mark) {
		if (mark > m_wide.strict) {
			m_wide.strict = mark;
			m_generation++;
		}
	}

	// The newest encoders that may have touched part of [lo, hi).
	[[nodiscard]] Mark Newest(uint64_t lo, uint64_t hi) { return Ask(lo, hi).mark; }
	// Every page of it has been noted before.
	[[nodiscard]] bool Known(uint64_t lo, uint64_t hi) { return Ask(lo, hi).all; }

private:
	struct Known_ {
		uint64_t lo = 0, hi = 0, generation = 0;
		Mark     mark;
		bool     all = false;
	};
	struct Noted {
		uint64_t lo = 0, hi = 0, mark = 0;
		bool     loose = false;
	};

	// Each aligned 256 KiB group summarizes exactly the same aliased page slots as Scan.
	// A strict write can remove the last loose mark (and vice versa), so rebuild touched
	// groups from the winning page values on demand. Untouched groups start empty.
	static constexpr uint64_t GroupPages = 64, GroupCount = Slots / GroupPages;
	struct Group {
		uint32_t strict = 0, loose = 0; // page values have 31 bits of serial
		bool     all = false, dirty = false;
	};

	void Scan(uint64_t first, uint64_t end, Mark& marks, bool& all) const {
		for (auto page = first; page < end; page++) {
			const auto value = m_pages[page % Slots];
			auto&      mark  = (value & 1u) != 0 ? marks.loose : marks.strict;
			mark             = std::max<uint64_t>(mark, value >> 1u);
			all &= value != 0;
		}
	}

	const Known_& Ask(uint64_t lo, uint64_t hi) {
		// Draws bind the same ranges again and again.
		auto& known = m_known[((lo >> 4u) ^ (lo >> 13u) ^ hi) % m_known.size()];
		if (known.lo == lo && known.hi == hi && known.generation == m_generation) {
			return known;
		}
		known = {lo, hi, m_generation, hi > lo ? m_wide : Mark {}, true};
		if (hi <= lo) {
			return known;
		}
		if (hi - lo > Most) {
			known.mark.strict = AnyEncoder;
			known.all         = false;
			return known;
		}
		auto       page = lo >> PageBits;
		const auto end  = ((hi - 1) >> PageBits) + 1u;
		if (!m_groups.empty() && end - page >= GroupPages) {
			const auto aligned = (page + GroupPages - 1) / GroupPages * GroupPages;
			Scan(page, aligned, known.mark, known.all);
			for (page = aligned; page + GroupPages <= end; page += GroupPages) {
				auto& group = m_groups[(page % Slots) / GroupPages];
				if (group.dirty) {
					Mark marks;
					bool all = true;
					Scan(page, page + GroupPages, marks, all);
					group = {static_cast<uint32_t>(marks.strict), static_cast<uint32_t>(marks.loose), all, false};
				}
				known.mark.Take({group.strict, group.loose});
				known.all &= group.all;
			}
		}
		Scan(page, end, known.mark, known.all);
		return known;
	}

	std::vector<uint32_t>    m_pages = std::vector<uint32_t>(Slots); // mark << 1 | loose
	std::vector<Group>       m_groups;
	std::array<Known_, 1024> m_known {};
	std::array<Noted, 1024>  m_noted {};
	Mark                     m_wide;
	uint64_t                 m_generation = 1;
};

// The writes noted for an encoder that may not have begun yet: a draw's or a dispatch's resources are resolved
// first. Each counts for the encoder it was noted for and for those that begin until it is settled (the draw or
// the dispatch is encoded), or until three have begun.
class PendingWrites {
public:
	void Add(uint64_t lo, uint64_t hi, uint64_t mark, bool loose, WriteMarks& marks) {
		marks.Note(lo, hi, mark, loose);
		m_writes.push_back({lo, hi, mark, 0});
	}
	// Encoder `mark` began.
	void Began(uint64_t mark, bool loose, WriteMarks& marks) {
		for (auto& w: m_writes) {
			if (w.mark < mark) {
				marks.Note(w.lo, w.hi, mark, loose);
				w.mark = mark;
			}
			w.age++;
		}
		std::erase_if(m_writes, [](const Write& w) { return w.age >= 3; });
	}
	// What was noted is recorded in encoder `mark`.
	void Settle(uint64_t mark, bool loose, WriteMarks& marks) {
		for (const auto& w: m_writes) {
			if (w.mark < mark) {
				marks.Note(w.lo, w.hi, mark, loose);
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

// What one encoder (a pass's vertex stages, a loose compute encoder) waits for.
class EncoderOrder {
public:
	static constexpr uint64_t Fences = 256; // encoder n's fence is n % Fences

	// The encoder is `self`; it waits for loose encoder `behind` and those before that one already.
	void Begin(uint64_t self, uint64_t behind = 0) {
		m_self   = self;
		m_strict = 0;
		m_loose  = behind;
	}
	// The fences to wait for: 0, none; AnyEncoder as the strict one: everything begun before it.
	using Waits = Mark;
	// It uses what the encoders of `mark` touched; all up to `done` are complete.
	[[nodiscard]] Waits Needs(const Mark& mark, uint64_t done) {
		Waits out;
		if (mark.strict > done && std::min(mark.strict, m_self - 1u) > m_strict) {
			if (mark.strict >= m_self || m_self - mark.strict >= Fences) {
				return All(); // not known, or its fence is another encoder's by now
			}
			out.strict = m_strict = mark.strict;
			m_loose    = std::max(m_loose, m_strict);
		}
		if (mark.loose < m_self && mark.loose > m_loose && mark.loose > done) {
			if (m_self - mark.loose >= Fences) {
				return All();
			}
			out.loose = m_loose = mark.loose;
		}
		return out;
	}
	[[nodiscard]] uint64_t Strict() const noexcept { return m_strict; }

private:
	Waits All() {
		m_strict = m_loose = m_self - 1u;
		return {AnyEncoder, 0};
	}

	uint64_t m_self = 0, m_strict = 0, m_loose = 0;
};

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_ORDER_H_
