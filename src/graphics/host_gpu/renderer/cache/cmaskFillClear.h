#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_CMASKFILLCLEAR_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_CMASKFILLCLEAR_H_

// nps5 layerclr: KYTY_CMASK_FILL_CLEAR=1 (default off, read once, renderer only): the game's CMASK
// fill of a colour target is a real colour clear of the host image, also where the CMASK bytes lie
// in memory that other images cover.
//
// A colour target bound with CMASK fast clears (CB_COLORn_INFO.FAST_CLEAR, no DCC) reads every
// CMASK tile whose code is 0 as the CLEAR_WORD colour. Kyty applies that at the bind
// (TextureCache::MaterializeCmaskClear): when all CMASK bytes of a slice are 0, the host image
// slice is cleared. It refuses ("aliased") a slice whose CMASK bytes another image also covers,
// since those bytes may be that image's texels. Engines with a transient memory pool (one memory
// block reused by several targets within a frame) place a target's CMASK inside other targets'
// memory, so every bind is refused: the target is never cleared and keeps whatever the host image
// held (an older surface of the same memory, reinterpreted), and its draws blend onto that.
//
// With the switch, an aliased slice is decided by the recorded GPU fills instead of the bytes: when
// the uniform fills the game recorded since the last decision (BufferCache known fills: a
// uniform-fill dispatch or FillBuffer, forgotten on any later write the buffer cache sees) cover
// ALL of the slice's CMASK bytes with the cleared word, the slice is cleared to the CLEAR_WORD
// colour and that part of the fills is consumed (forgotten), so a later bind in the same frame does
// not clear what the draws wrote meanwhile; the game's next fill clears again. The CMASK bytes are
// not written (other images own them). Partial fills, other words, or no fill: no clear (the
// refusal as before).
// Also with the switch: the CMASK base of such a target is registered as colour metadata (as
// KYTY_CMASK_MSAA does) and a write-only fill of it that also matched a depth target's HTILE key
// still runs (it is not consumed as an HTILE clear), so the fill leaves its bytes and its record.
//
// Header only (no Vulkan objects), unit tested without a GPU (tests/CmaskFillClearTests.cpp).

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace Libs::Graphics::CmaskFillClear {

// "1..." on; unset and everything else off.
[[nodiscard]] constexpr bool Enabled(const char* value) noexcept {
	return value != nullptr && value[0] == '1';
}

// The CMASK word whose 4-bit tile codes are all 0 = every tile fast-cleared (the only word the
// bind path accepts as a clear; 0xFFFFFFFF = every tile expanded).
inline constexpr uint32_t ClearedWord = 0u;

enum class Outcome : uint8_t {
	Refused,    // switch off: the aliased slice stays refused (behaviour before)
	NoFill,     // no recorded fills cover all of the slice's CMASK bytes (none, partial, mixed
	            // words, or consumed by an earlier bind)
	NotCleared, // the fills' word is not the cleared word
	Clear,      // clear the slice to the CLEAR_WORD colour and consume the fills over it
};

[[nodiscard]] constexpr const char* Name(Outcome outcome) noexcept {
	switch (outcome) {
		case Outcome::Refused: return "refused";
		case Outcome::NoFill: return "no-fill";
		case Outcome::NotCleared: return "not-cleared";
		case Outcome::Clear: return "clear";
	}
	return "?";
}

// An aliased CMASK slice. covering: the word of the recorded fills covering all of the slice's
// CMASK bytes when they agree (BufferCache::KnownFill), nullopt otherwise.
[[nodiscard]] constexpr Outcome AliasedSlice(bool                    enabled,
                                             std::optional<uint32_t> covering) noexcept {
	if (!enabled) {
		return Outcome::Refused;
	}
	if (!covering) {
		return Outcome::NoFill;
	}
	return *covering == ClearedWord ? Outcome::Clear : Outcome::NotCleared;
}

// BufferCache::TakeKnownFill: whether the fills over the range are consumed (forgotten). Only
// fills that cover the whole range with `want` are; anything else stays recorded as it was.
[[nodiscard]] constexpr bool Takes(std::optional<uint32_t> covering, uint32_t want) noexcept {
	return covering.has_value() && *covering == want;
}

// MetadataNoop (KYTY_DRAW_SEQUENCE_FAST): an aliased slice is a provable no-op only without the
// switch. With it a later fill changes the decision, which the page versions do not show.
[[nodiscard]] constexpr bool AliasedSliceProvable(bool enabled) noexcept {
	return !enabled;
}

// TextureCache::MaterializeCmaskClear: whether the target's CMASK base goes into the colour
// metadata registry (m_color_metas, TextureCache::IsColorMeta).
[[nodiscard]] constexpr bool RegistersColorMeta(bool cmask_msaa, bool fill_clear,
                                                bool range_valid) noexcept {
	return range_valid && (cmask_msaa || fill_clear);
}

// RenderExecutor::UpdateComputeMetaClears: a write-only fill recorded as a metadata clear (its base
// is an HTILE key) still runs when the base is also a colour target's CMASK.
[[nodiscard]] constexpr bool KeepsFillDispatch(bool cmask_msaa, bool fill_clear, bool meta_cleared,
                                               bool color_meta) noexcept {
	return meta_cleared && color_meta && (cmask_msaa || fill_clear);
}

// The CMASK bytes of bound slice `slice` (0-based from the view's first layer) of a target whose
// CMASK of `size` bytes holds `layers` equal slices; metadata_base_layer: the image layer the view
// starts at. {0, 0} when the shape does not divide (the caller refuses the whole target before).
struct SliceBytes {
	uint64_t address = 0;
	uint64_t size    = 0;
};
[[nodiscard]] constexpr SliceBytes Slice(uint64_t base, uint64_t size, uint32_t layers,
                                         uint32_t metadata_base_layer, uint32_t slice) noexcept {
	if (layers == 0 || size % layers != 0 || metadata_base_layer + slice >= layers) {
		return {};
	}
	const auto slice_size = size / layers;
	return {base + slice_size * (metadata_base_layer + slice), slice_size};
}

// A model of BufferCache's recorded fills with the same semantics (RecordKnownFill: forget what the
// new fill overlaps, then record it, at most 64 kept; KnownFill: the agreeing word of adjacent
// fills covering the whole range; ForgetKnownFills: keep the parts outside a write), plus
// TakeKnownFill. Used by the tests to run fill / bind / draw sequences through the decisions above.
struct FillTable {
	struct Fill {
		uint64_t address = 0;
		uint64_t size    = 0;
		uint32_t value   = 0;
	};
	std::vector<Fill> fills;

	void Forget(uint64_t address, uint64_t size) {
		const uint64_t    end = address + size;
		std::vector<Fill> kept;
		for (const auto& fill: fills) {
			const uint64_t fill_end = fill.address + fill.size;
			if (end <= fill.address || fill_end <= address) {
				kept.push_back(fill);
				continue;
			}
			if (fill.address < address) {
				kept.push_back({fill.address, address - fill.address, fill.value});
			}
			if (end < fill_end) {
				kept.push_back({end, fill_end - end, fill.value});
			}
		}
		fills.swap(kept);
	}
	void Record(uint64_t address, uint64_t size, uint32_t value) {
		if (size == 0) {
			return;
		}
		Forget(address, size);
		if (fills.size() >= 64) {
			fills.erase(fills.begin());
		}
		fills.push_back({address, size, value});
	}
	[[nodiscard]] std::optional<uint32_t> Covering(uint64_t address, uint64_t size) const {
		const uint64_t          end    = address + size;
		uint64_t                cursor = address;
		std::optional<uint32_t> value;
		while (cursor < end) {
			const auto covering = std::find_if(fills.begin(), fills.end(), [cursor](const Fill& f) {
				return cursor >= f.address && cursor < f.address + f.size;
			});
			if (covering == fills.end() || (value && *value != covering->value)) {
				return std::nullopt;
			}
			value  = covering->value;
			cursor = covering->address + covering->size;
		}
		return value;
	}
	// BufferCache::TakeKnownFill.
	std::optional<uint32_t> Take(uint64_t address, uint64_t size, uint32_t want) {
		if (size == 0) {
			return std::nullopt;
		}
		const auto known = Covering(address, size);
		if (Takes(known, want)) {
			Forget(address, size);
		}
		return known;
	}
};

} // namespace Libs::Graphics::CmaskFillClear

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_CMASKFILLCLEAR_H_
