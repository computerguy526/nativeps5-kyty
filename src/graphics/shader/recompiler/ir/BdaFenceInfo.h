#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_BDAFENCEINFO_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_BDAFENCEINFO_H_

#include <cstdint>
#include <span>
#include <vector>

// KYTY_BDA_FENCE (nps5 rysettle design E): what the renderer needs at record time about a
// BDA-writing program's V# fence slice (ir/passes/BdaWriteSlice.h), stored in ShaderInfo::bda_fence
// as plain words so the persistent program cache keeps it (ProgramCodec writes it only while
// KYTY_BDA_FENCE is on: the codegen fingerprint differs then anyway), and the witness entry layout
// the generated code writes into the fault buffer (BufferCache::BDA_FENCE_WITNESS_WORD).
// Header only: the recompiler encodes, the renderer (renderer/cache/bdaFence.h) decodes.
namespace Libs::Graphics::ShaderRecompiler::IR::BdaFence {

// Witness entry: 8 dwords. [0] tag, [1] address / byte offset low, [2] address high / binding,
// [3] number of values, [4..7] values. A V# entry holds the four words in [4..7].
enum class EntryKind : uint32_t {
	Address = 0, // guest dwords at the 64-bit address [2]:[1] (dword aligned)
	// A scalar buffer load (S_BUFFER_LOAD): base and offset are aligned on their own, the dword is
	// at (V# base & ~3) + (offset [1] & ~3) of dense binding [2].
	BoundScalar = 1,
	// A vector buffer load: dword k at ((V# base + offset [1]) & ~3) + 4 k of dense binding [2].
	Bound  = 2,
	Vsharp = 3, // the four words of V# source [0] & 0xffff
};
constexpr uint32_t EntryWords = 8;

[[nodiscard]] constexpr uint32_t Tag(EntryKind kind, uint32_t site) {
	return (static_cast<uint32_t>(kind) << 24u) | (site & 0xffffu);
}
[[nodiscard]] constexpr EntryKind TagKind(uint32_t tag) {
	return static_cast<EntryKind>((tag >> 24u) & 0xffu);
}
[[nodiscard]] constexpr uint32_t TagSite(uint32_t tag) {
	return tag & 0xffffu;
}

// One V# source's static store facts (the F3 extent rule).
struct SourceFacts {
	bool     index_dynamic   = false; // some store's index operand is not the constant 0
	bool     soffset_unknown = false; // some store's SOFFSET is not a constant
	uint32_t soffset_max     = 0;
	uint32_t payload         = 4;

	bool operator==(const SourceFacts&) const = default;
};

struct Info {
	bool                     eligible       = false;
	uint32_t                 why            = 0; // BdaSliceWhy
	uint64_t                 user_data_mask = 0;
	bool                     user_data_high = false; // compare every user data word
	bool                     srt_dynamic    = false; // compare the whole flattened SRT
	bool                     builtins       = false; // compare the dispatch size
	std::vector<SourceFacts> sources;
	// Per witness load site (EntryKind Address / Bound); for Bound the dense binding.
	std::vector<uint32_t> site_bindings; // UINT32_MAX for address sites
	std::vector<uint32_t> srt_flat;      // flattened-SRT dword offsets the slice reads

	bool operator==(const Info&) const = default;
};

constexpr uint32_t Magic = 0xbf0e0001u;

[[nodiscard]] inline std::vector<uint32_t> Encode(const Info& info) {
	std::vector<uint32_t> w;
	w.push_back(Magic);
	w.push_back((info.eligible ? 1u : 0u) | (info.user_data_high ? 2u : 0u) |
	            (info.srt_dynamic ? 4u : 0u) | (info.builtins ? 8u : 0u) | (info.why << 8u));
	w.push_back(static_cast<uint32_t>(info.user_data_mask));
	w.push_back(static_cast<uint32_t>(info.user_data_mask >> 32u));
	w.push_back(static_cast<uint32_t>(info.sources.size()));
	w.push_back(static_cast<uint32_t>(info.site_bindings.size()));
	w.push_back(static_cast<uint32_t>(info.srt_flat.size()));
	for (const auto& s: info.sources) {
		w.push_back((s.index_dynamic ? 1u : 0u) | (s.soffset_unknown ? 2u : 0u));
		w.push_back(s.soffset_max);
		w.push_back(s.payload);
	}
	w.insert(w.end(), info.site_bindings.begin(), info.site_bindings.end());
	w.insert(w.end(), info.srt_flat.begin(), info.srt_flat.end());
	return w;
}

// False for an empty or malformed word list (then the program has no fence: settle synchronously).
[[nodiscard]] inline bool Decode(std::span<const uint32_t> w, Info& info) {
	info = {};
	if (w.size() < 7u || w[0] != Magic) return false;
	info.eligible          = (w[1] & 1u) != 0;
	info.user_data_high    = (w[1] & 2u) != 0;
	info.srt_dynamic       = (w[1] & 4u) != 0;
	info.builtins          = (w[1] & 8u) != 0;
	info.why               = w[1] >> 8u;
	info.user_data_mask    = w[2] | (static_cast<uint64_t>(w[3]) << 32u);
	const uint64_t sources = w[4], sites = w[5], srt = w[6];
	if (w.size() != 7u + sources * 3u + sites + srt || sources > 0xffffu || sites > 0xffffu)
		return false;
	size_t i = 7;
	for (uint64_t s = 0; s < sources; s++, i += 3) {
		info.sources.push_back({.index_dynamic   = (w[i] & 1u) != 0,
		                        .soffset_unknown = (w[i] & 2u) != 0,
		                        .soffset_max     = w[i + 1],
		                        .payload         = w[i + 2]});
	}
	info.site_bindings.assign(w.begin() + static_cast<std::ptrdiff_t>(i),
	                          w.begin() + static_cast<std::ptrdiff_t>(i + sites));
	i += sites;
	info.srt_flat.assign(w.begin() + static_cast<std::ptrdiff_t>(i), w.end());
	return true;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR::BdaFence

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_BDAFENCEINFO_H_ */
