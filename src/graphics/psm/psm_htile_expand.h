#ifndef KYTY_GRAPHICS_PSM_PSM_HTILE_EXPAND_H_
#define KYTY_GRAPHICS_PSM_PSM_HTILE_EXPAND_H_

// psm: what the depth block leaves in a depth target's HTILE, for kernels that read it.
//
// On the console every draw that writes depth or stencil also updates the target's HTILE, so after
// a depth pass no tile it touched still says "cleared". Some engines read those words from compute:
// UE5's Nanite depth export (SAROS PPSA07631) takes a tile whose HTILE zmask is 0 as "cleared, the
// scene depth is the clear value" and writes Nanite's depth over it. psm draws into a Metal depth
// texture and never writes HTILE, so after the game's HTILE clear fill the words stay "cleared"
// through the whole depth pre-pass: the export ignores what the pre-pass drew (the player
// character), its shading mask hands those pixels to the Nanite shading bins and the character is
// painted over by the wall behind it.
//
// NPS5_PSM_HTILE_EXPAND=1 (default off; the SAROS profile sets it): after a draw wrote depth or
// stencil of a target with HTILE, the first dispatch that binds a buffer over that HTILE gets it
// filled with the "expanded" word first (every tile uncompressed, full depth range: the reader
// takes the depth texels themselves). That is a state the hardware can be in for any contents, so
// it is never wrong for a reader, only less compressed. A later game write of the HTILE (its clear
// fill, a copy) makes it the game's again until the next draw.
//
// Header only, no Metal (tests/psm/psm_htile_expand_test.cpp).

#include <cstdint>
#include <map>

namespace Libs::Graphics::Psm::HtileExpand {

// The words Mesa's radv initialises an expanded HTILE with (radv_get_htile_initial_value):
//   depth only:        |31 18 max Z|17 4 min Z|3 0 ZMask|      = 0xfffc000f
//   depth and stencil: |31 12 Z range|9 8 SMem|7 6 SR1|5 4 SR0|3 0 ZMask| = 0xfffff3ff
[[nodiscard]] constexpr uint32_t ExpandedWord(bool stencil_in_htile) noexcept {
	return stencil_in_htile ? 0xfffff3ffu : 0xfffc000fu;
}

struct Fill {
	uint64_t address = 0;
	uint64_t size    = 0;
	uint32_t word    = 0;
};

class Tracker {
public:
	static constexpr size_t MaxRanges = 256;

	// A draw wrote depth or stencil of the target whose HTILE is [address, +size).
	void Drawn(uint64_t address, uint64_t size, bool stencil_in_htile) {
		if (address == 0 || size == 0 || (size & 3u) != 0) {
			return;
		}
		if (m_ranges.size() >= MaxRanges && !m_ranges.contains(address)) {
			m_ranges.clear(); // (a title has a few dozen depth targets)
		}
		auto& range   = m_ranges[address];
		range.size    = size;
		range.word    = ExpandedWord(stencil_in_htile);
		range.pending = true;
		m_pending     = true;
	}

	// The game wrote [address, +size) (a fill, a copy): the HTILEs it touches hold what it wrote.
	void Written(uint64_t address, uint64_t size) {
		if (!m_pending || size == 0) {
			return;
		}
		ForOverlap(address, size, [](uint64_t, Range& range) { range.pending = false; });
		Recount();
	}

	// A dispatch binds [address, +size): calls fill(Fill) for each HTILE it overlaps that a draw
	// wrote since the game last wrote it, which is then no longer pending. Returns their number.
	template <typename F>
	uint32_t Take(uint64_t address, uint64_t size, F&& fill) {
		if (!m_pending || size == 0) {
			return 0;
		}
		uint32_t taken = 0;
		ForOverlap(address, size, [&](uint64_t base, Range& range) {
			if (range.pending) {
				range.pending = false;
				taken++;
				fill(Fill {base, range.size, range.word});
			}
		});
		if (taken != 0) {
			Recount();
		}
		return taken;
	}

	[[nodiscard]] bool AnyPending() const noexcept { return m_pending; }
	[[nodiscard]] bool Pending(uint64_t address) const {
		const auto it = m_ranges.find(address);
		return it != m_ranges.end() && it->second.pending;
	}

private:
	struct Range {
		uint64_t size    = 0;
		uint32_t word    = 0;
		bool     pending = false;
	};

	template <typename F>
	void ForOverlap(uint64_t address, uint64_t size, F&& f) {
		const uint64_t end = address + size < address ? UINT64_MAX : address + size;
		for (auto& [base, range]: m_ranges) {
			if (base >= end) {
				break;
			}
			if (base + range.size > address) {
				f(base, range);
			}
		}
	}

	void Recount() {
		m_pending = false;
		for (const auto& [base, range]: m_ranges) {
			m_pending |= range.pending;
		}
	}

	std::map<uint64_t, Range> m_ranges;
	bool                      m_pending = false;
};

} // namespace Libs::Graphics::Psm::HtileExpand

#endif // KYTY_GRAPHICS_PSM_PSM_HTILE_EXPAND_H_
