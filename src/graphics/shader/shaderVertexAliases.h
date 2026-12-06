#ifndef GRAPHICS_SHADER_SHADERVERTEXALIASES_H_
#define GRAPHICS_SHADER_SHADERVERTEXALIASES_H_

#include "graphics/shader/shader.h"

#include <bit>
#include <cstdint>
#include <span>

// nps5: shader journals and pipeline lists store a vertex input info without its PS parameter
// aliases (ShaderStoredInputInfoSize), but the source's static key holds them: the 0x7A11A5 tag,
// the mask and one word per aliased destination (BuildStageStaticKey), a field alias's field codes
// in the word's upper bits (KYTY_PS_PER_VERTEX=unpack). A replay that clears the aliases derives
// another key and never builds the alias variant, so the first draw compiles it. This reads them
// back.

namespace Libs::Graphics {

// Restores param_alias_mask / param_alias_source of a stored vertex input info from the static key
// recorded with it. True when the key has no aliases (mask cleared) or well-formed ones; false when
// the alias words are malformed (the info is left without aliases).
[[nodiscard]] inline bool ShaderRestoreVertexAliases(ShaderVertexInputInfo&    info,
                                                     std::span<const uint32_t> static_key) {
	info.param_alias_mask = 0;
	info.param_alias_source.fill(0);
	// The words before the tag, as BuildStageStaticKey writes them.
	size_t at = 8u + (info.lds_size_dwords != 0 ? 1u : 0u) + (info.user_clip_planes != 0 ? 1u : 0u);
	if (at >= static_key.size() || static_key[at] != 0x7A11A5u) return true;
	if (at + 2 > static_key.size()) return false;
	const uint32_t mask  = static_key[at + 1];
	const auto     count = static_cast<size_t>(std::popcount(mask));
	if (mask == 0 || at + 2 + count > static_key.size()) return false;
	at += 2;
	for (uint32_t destination = 0; destination < 32u; ++destination) {
		if ((mask & (1u << destination)) != 0)
			info.param_alias_source[destination] = static_key[at++];
	}
	info.param_alias_mask = mask;
	return true;
}

// nps5 foliage still / fast wind: the const-buffer pins and the wind ops are not in the stored
// bytes either (they follow ShaderStoredInputInfoSize), but a variant's static key holds them
// (BuildStageStaticKey: one 0x7A1n0000 | offset word per pin, then the value; one 0x3D1B0000 |
// ops << 8 | n word, then n alias pairs). A replay that leaves them out derives the stock key and
// skips the recorded variant (journal) or folds it onto the stock program (list), so the first
// draw in that state compiles it. Reads them back; call after ShaderRestoreVertexAliases. True when
// the key has none (fields cleared) or well-formed ones; false when they are malformed (cleared).
[[nodiscard]] inline bool ShaderRestoreFoliageWords(ShaderVertexInputInfo&    info,
                                                    std::span<const uint32_t> static_key) {
	const auto clear = [&] {
		info.cb_pin_count = 0;
		info.cb_pin_value = 0;
		for (auto& o: info.cb_pin_offsets)
			o = 0;
		info.wind_ops         = 0;
		info.wind_alias_count = 0;
		for (uint32_t i = 0; i < 4; i++) {
			info.wind_alias_dst[i] = 0;
			info.wind_alias_src[i] = 0;
		}
	};
	clear();
	size_t at = 8u + (info.lds_size_dwords != 0 ? 1u : 0u) + (info.user_clip_planes != 0 ? 1u : 0u);
	if (at < static_key.size() && static_key[at] == 0x7A11A5u) {
		if (at + 2 > static_key.size()) return false;
		at += 2u + static_cast<size_t>(std::popcount(static_key[at + 1]));
	}
	if (at < static_key.size() && (static_key[at] & 0xffff0000u) == 0x1B5E0000u) at++;
	if (at < static_key.size() && (static_key[at] & 0xfff00000u) == 0x7A100000u) {
		const uint32_t n = (static_key[at] >> 16u) & 0xfu;
		if (n == 0 || n > 4 || at + n + 1 > static_key.size()) return false;
		for (uint32_t i = 0; i < n; i++) {
			const uint32_t w = static_key[at + i];
			if ((w & 0xfff00000u) != 0x7A100000u || ((w >> 16u) & 0xfu) != n) {
				clear();
				return false;
			}
			info.cb_pin_offsets[i] = static_cast<uint16_t>(w & 0xffffu);
		}
		info.cb_pin_count = n;
		info.cb_pin_value = static_key[at + n];
		at += n + 1;
	}
	if (at < static_key.size() && (static_key[at] & 0xffff0000u) == 0x3D1B0000u) {
		const uint32_t w   = static_key[at];
		const uint32_t ops = (w >> 8u) & 0xfu;
		const uint32_t n   = w & 0xfu;
		if (ops == 0 || n > 4 || (n != 0 && (ops & kWindOpAlias) == 0) ||
		    at + 1 + n > static_key.size()) {
			clear();
			return false;
		}
		info.wind_ops         = ops;
		info.wind_alias_count = n;
		for (uint32_t i = 0; i < n; i++) {
			info.wind_alias_dst[i] = static_cast<uint8_t>(static_key[at + 1 + i] & 0xffu);
			info.wind_alias_src[i] = static_cast<uint8_t>((static_key[at + 1 + i] >> 8u) & 0xffu);
		}
	}
	return true;
}

} // namespace Libs::Graphics

#endif
