#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_HTILESLICECLEAR_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_HTILESLICECLEAR_H_

// nps5 rylight5: the decisions of KYTY_HTILE_SLICE_CLEAR=1 (TextureCache::ClearMetaRange; adapted
// from Erlou93/KytyPS5-Yotei FIX_HTILE_SLICE_CLEAR), pure and CPU-tested
// (tests/HtileSliceClearTests.cpp). No behaviour of its own: TextureCache holds the lock, the log
// line and the generation bump.
//
// A layered depth target has one HTILE of layers * slice_size bytes. A game that refreshes one
// layer of a shadow array per update clears that layer by filling its HTILE bytes only (a compute
// fill or a CP fill at base + layer * slice_size) and then draws into the layer with no clear
// draw. A fill
//  - at the HTILE base that covers whole layers but not all of them clears the first
//    size / slice_size layers (the others keep their state);
//  - at the HTILE base of any other size (or of a target whose layer size is not known) clears
//    every layer, as ClearMeta does;
//  - at a layer boundary inside the HTILE, covering whole layers that lie inside it, clears those
//    layers; the caller keeps the write itself (only a clear at the base is consumed);
//  - anywhere else is no clear.

#include <cstddef>
#include <cstdint>
#include <iterator>

namespace Libs::Graphics::HtileSliceClear {

// "1..." on; unset and everything else off (ClearMetaRange is then ClearMeta(address)).
[[nodiscard]] constexpr bool Enabled(const char* value) noexcept {
	return value != nullptr && value[0] == '1';
}

// One layer's HTILE bytes, from a depth target bound with `bound_layers` layers and an HTILE of
// `htile_size` bytes: only a binding of all layers of the image at the image's own address tells
// it. 0 = this binding does not tell.
[[nodiscard]] constexpr uint64_t SliceSizeFromBinding(uint32_t bound_layers, uint32_t image_layers,
                                                      bool     same_address,
                                                      uint64_t htile_size) noexcept {
	if (bound_layers <= 1 || bound_layers != image_layers || !same_address || htile_size == 0 ||
	    htile_size % bound_layers != 0) {
		return 0;
	}
	return htile_size / bound_layers;
}

enum class Kind : uint8_t {
	None,   // no metadata entry is cleared
	All,    // every layer (clear at the base; ClearMeta)
	Layers, // layers [first, first + count)
};

struct Decision {
	Kind     kind    = Kind::None;
	uint32_t first   = 0;
	uint32_t count   = 0;
	bool     at_base = false; // the return value of ClearMetaRange: the caller may consume it
};

// A clear of `size` bytes at the base of an HTILE entry.
[[nodiscard]] constexpr Decision AtBase(bool is_htile, uint64_t slice_size, uint32_t layers,
                                        uint64_t size) noexcept {
	if (is_htile && slice_size != 0 && layers > 1 && size != 0 && size % slice_size == 0 &&
	    size / slice_size < layers) {
		return {Kind::Layers, 0, static_cast<uint32_t>(size / slice_size), true};
	}
	return {Kind::All, 0, 0, true};
}

// A clear of `size` bytes at `offset` > 0 from the base of the nearest entry below the address.
[[nodiscard]] constexpr Decision Inside(bool is_htile, uint64_t slice_size, uint32_t layers,
                                        uint64_t offset, uint64_t size) noexcept {
	if (!is_htile || slice_size == 0 || layers <= 1 || offset == 0) {
		return {};
	}
	const uint64_t total = slice_size * layers;
	if (offset >= total || offset % slice_size != 0 || size == 0 || size % slice_size != 0 ||
	    size > total - offset) {
		return {};
	}
	return {Kind::Layers, static_cast<uint32_t>(offset / slice_size),
	        static_cast<uint32_t>(size / slice_size), false};
}

struct Outcome {
	Decision decision;
	uint64_t base   = 0; // the entry's address (kind != None)
	uint32_t layers = 0;
};

// The whole of ClearMetaRange with the switch on, over an ordered map address -> entry with the
// members slice_size, layers and clear_mask (set(i), set(), size()); is_htile(entry) tells an HTILE
// entry. The entry at `address` exactly, else the nearest entry below it. Sets the mask bits.
template <typename Map, typename IsHtile>
[[nodiscard]] Outcome ClearRange(Map& metas, uint64_t address, uint64_t size, IsHtile&& is_htile) {
	const auto set = [](auto& meta, uint32_t first, uint32_t count) {
		for (uint64_t s = first;
		     s < static_cast<uint64_t>(first) + count && s < meta.clear_mask.size(); s++) {
			meta.clear_mask.set(static_cast<size_t>(s));
		}
	};
	if (const auto found = metas.find(address); found != metas.end()) {
		auto&      meta = found->second;
		const auto d    = AtBase(is_htile(meta), meta.slice_size, meta.layers, size);
		if (d.kind == Kind::Layers) {
			set(meta, d.first, d.count);
		} else {
			meta.clear_mask.set();
		}
		return {d, found->first, meta.layers};
	}
	auto inside = metas.upper_bound(address);
	if (inside == metas.begin()) {
		return {};
	}
	--inside;
	auto&      meta = inside->second;
	const auto d =
	    Inside(is_htile(meta), meta.slice_size, meta.layers, address - inside->first, size);
	if (d.kind == Kind::None) {
		return {};
	}
	set(meta, d.first, d.count);
	return {d, inside->first, meta.layers};
}

} // namespace Libs::Graphics::HtileSliceClear

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_HTILESLICECLEAR_H_
