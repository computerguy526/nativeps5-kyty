#ifndef KYTY_GRAPHICS_PSM_DEADRT_H_
#define KYTY_GRAPHICS_PSM_DEADRT_H_

// psm: dead render-target stores and unneeded loads (NPS5_PSM_DEADRT, NPS5_PSM_DEADRT_ACT; psm_pass.mm).
// No Metal in here: textures are opaque pointers (the allocation: a view's parentTexture), unit tested on
// the CPU (tests/psm/psm_deadrt_test.cpp).
//
// A pass stores an attachment (tile memory -> the texture) when a draw wrote it. That store is DEAD when the
// texture's piece is overwritten (a pass that clears it or does not load it, over at least the stored area)
// before anything reads it. Two answers:
//   proof at the end of the pass (DeadByNext, the only one the acting mode uses): the pass that begins right
//     after it, with nothing encoded in between, attaches the same piece of the same texture with a load action
//     other than Load over at least its area, nothing of the new pass loads an overlapping piece, and the draw
//     that begins it samples none of the old pass's textures. Any doubt = live.
//   census (the Ledger, count only): the fate of every store as it comes, however far ahead: overwritten
//     (dead later), read first (live), texture freed (dropped), or not known yet (open). "Read" is everything
//     but a pass that overwrites: a load, a sample, a copy, a present, a publish to memory, a resolve.
// The ledger also checks the proof: a store proved dead whose texture is read before the overwrite is a
// broken proof (`broken`, must stay 0; in the acting mode such a read gets a wrong picture).
//
// Loads: a loaded attachment that no draw of the pass used (colour: written; depth/stencil: a draw had it)
// is `load_unused` (count only: at the start of a pass the draws to come are not known).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::Psm::DeadRt {

enum class Load : uint8_t { Load, Clear, DontCare };

// The piece of a texture a pass attaches: one level, a range of slices (or depth planes), the render area
// from (0, 0).
struct Sub {
	const void* texture = nullptr;
	uint32_t    level   = 0;
	uint32_t    layer   = 0;
	uint32_t    layers  = 1;
	uint32_t    width   = 0;
	uint32_t    height  = 0;

	[[nodiscard]] bool Overlaps(const Sub& o) const {
		return texture != nullptr && texture == o.texture && level == o.level && layer < o.layer + o.layers &&
		       o.layer < layer + layers;
	}
	// Every texel of `o` is in this piece.
	[[nodiscard]] bool Covers(const Sub& o) const {
		return texture != nullptr && texture == o.texture && level == o.level && layer <= o.layer &&
		       uint64_t {layer} + layers >= uint64_t {o.layer} + o.layers && width >= o.width &&
		       height >= o.height;
	}
};

struct Next {
	Sub  sub;
	Load load = Load::Load;
};

// The proof at the end of a pass (see the top). `next`: every attachment of the pass about to begin, with its
// final load action. `sampled`: the textures the draw that begins it samples; `sampled_complete` false when
// that list overflowed (then nothing is dead).
[[nodiscard]] inline bool DeadByNext(const Sub& stored, std::span<const Next> next,
                                     std::span<const void* const> sampled, bool sampled_complete) {
	if (stored.texture == nullptr || !sampled_complete) {
		return false;
	}
	if (std::find(sampled.begin(), sampled.end(), stored.texture) != sampled.end()) {
		return false;
	}
	bool covered = false;
	for (const auto& n: next) {
		if (!n.sub.Overlaps(stored)) {
			continue;
		}
		if (n.load == Load::Load) {
			return false;
		}
		covered |= n.sub.Covers(stored);
	}
	return covered;
}

// Why a pass ended, as psm_pass.h EndReason (an index below Reasons).
inline constexpr int Reasons = 10;

struct Counts {
	uint64_t stores = 0, stored_bytes = 0;
	uint64_t dead_next = 0, dead_next_bytes = 0;   // proved at the end of the pass
	uint64_t dead_later = 0, dead_later_bytes = 0; // overwritten before a read, further ahead
	uint64_t dropped = 0, dropped_bytes = 0;       // the texture was freed first
	uint64_t live = 0, live_bytes = 0;             // read first
	uint64_t open = 0, open_bytes = 0;             // given up on (too many waiting)
	uint64_t loads = 0, load_bytes = 0;            // attachments loaded
	uint64_t load_unused = 0, load_unused_bytes = 0;
	uint64_t acted = 0, acted_bytes = 0; // stores left out (NPS5_PSM_DEADRT_ACT)
	uint64_t broken = 0;                 // a store proved dead was read before it was overwritten
	uint64_t later_by_reason[Reasons] {}; // dead_later bytes by why the storing pass ended
	uint64_t next_by_reason[Reasons] {};  // dead_next bytes by the same
};

// The census of where stores go (count only; it changes nothing).
class Ledger {
public:
	static constexpr size_t MaxWaiting = 8192;

	// A pass that ends stores `sub` (`bytes`). proved: DeadByNext said so; acted: and the store was left out.
	void Stored(const Sub& sub, uint64_t bytes, int reason, bool proved, bool acted) {
		reason = std::clamp(reason, 0, Reasons - 1);
		c_.stores++;
		c_.stored_bytes += bytes;
		// What waits on an overlapping piece was not read since (a load would have settled it).
		auto& list = waiting_[sub.texture];
		for (size_t i = 0; i < list.size();) {
			if (list[i].sub.Overlaps(sub)) {
				Settle(list[i], sub.Covers(list[i].sub) ? Fate::Dead : Fate::Live);
				list[i] = list.back();
				list.pop_back();
			} else {
				i++;
			}
		}
		if (proved) {
			c_.dead_next++;
			c_.dead_next_bytes += bytes;
			c_.next_by_reason[reason] += bytes;
		}
		if (acted) {
			c_.acted++;
			c_.acted_bytes += bytes;
		}
		list.push_back({sub, bytes, static_cast<uint8_t>(reason), proved});
		if (++count_ > MaxWaiting) {
			GiveUp();
		}
	}
	// A pass begins with `sub` attached, loaded as `load`.
	void Attached(const Sub& sub, Load load) {
		const auto it = waiting_.find(sub.texture);
		if (it == waiting_.end()) {
			return;
		}
		auto& list = it->second;
		for (size_t i = 0; i < list.size();) {
			auto& w = list[i];
			if (!w.sub.Overlaps(sub)) {
				i++;
				continue;
			}
			if (load == Load::Load) {
				Settle(w, Fate::Live);
			} else if (sub.Covers(w.sub)) {
				Settle(w, Fate::Dead);
			} else {
				i++; // a part of it overwritten: the rest may still be read
				continue;
			}
			list[i] = list.back();
			list.pop_back();
		}
	}
	// Anything else that reads the texture (any piece of it).
	void Read(const void* texture) { SettleAll(texture, Fate::Live); }
	// The texture is freed or its contents given up.
	void Dropped(const void* texture) { SettleAll(texture, Fate::Dropped); }
	// At the end of a pass, for an attachment it loaded.
	void Loaded(uint64_t bytes, bool unused) {
		c_.loads++;
		c_.load_bytes += bytes;
		if (unused) {
			c_.load_unused++;
			c_.load_unused_bytes += bytes;
		}
	}

	[[nodiscard]] const Counts& Get() const { return c_; }
	[[nodiscard]] size_t Waiting() const { return count_; }

private:
	enum class Fate : uint8_t { Dead, Live, Dropped, Open };
	struct Wait {
		Sub      sub;
		uint64_t bytes  = 0;
		uint8_t  reason = 0;
		bool     proved = false;
	};

	void Settle(const Wait& w, Fate fate) {
		count_--;
		if (w.proved) {
			// Counted as dead at the end of its pass; it must not be read before it is overwritten.
			c_.broken += fate == Fate::Live ? 1u : 0u;
			return;
		}
		switch (fate) {
			case Fate::Dead:
				c_.dead_later++;
				c_.dead_later_bytes += w.bytes;
				c_.later_by_reason[w.reason] += w.bytes;
				break;
			case Fate::Live:
				c_.live++;
				c_.live_bytes += w.bytes;
				break;
			case Fate::Dropped:
				c_.dropped++;
				c_.dropped_bytes += w.bytes;
				break;
			case Fate::Open:
				c_.open++;
				c_.open_bytes += w.bytes;
				break;
		}
	}
	void SettleAll(const void* texture, Fate fate) {
		const auto it = waiting_.find(texture);
		if (it == waiting_.end()) {
			return;
		}
		for (const auto& w: it->second) {
			Settle(w, fate);
		}
		waiting_.erase(it);
	}
	void GiveUp() {
		for (auto& [texture, list]: waiting_) {
			for (const auto& w: list) {
				if (w.proved) {
					count_--; // (counted already)
				} else {
					Settle(w, Fate::Open);
				}
			}
		}
		waiting_.clear();
		count_ = 0;
	}

	std::unordered_map<const void*, std::vector<Wait>> waiting_;
	size_t                                             count_ = 0;
	Counts                                             c_;
};

} // namespace Libs::Graphics::Psm::DeadRt

#endif // KYTY_GRAPHICS_PSM_DEADRT_H_
