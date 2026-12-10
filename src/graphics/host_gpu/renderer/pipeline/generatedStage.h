#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_GENERATEDSTAGE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_GENERATEDSTAGE_H_

#include "graphics/shader/rectListShader.h"

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace Libs::Graphics::GeneratedStage {

// KYTY_JOURNAL_GENERATED_STAGES (default off; after the GTA lane's gta-b8 switch of that name): the
// tessellation pair a RECTLIST draw gets (rectListShader.h) is no guest program, so its modules had
// no content hash and no permutation identity, and a rect-list pipeline had no journal key: never
// journaled, never in a list, compiled in play after every prepare (PPSA19461 ingame6: 2 Metal
// pipelines on the first run after a fresh prepare). Its SPIR-V is a pure function of the
// parameter list (RectListParameter), so the stage is named by that recipe instead of by code:
//  - module identity (journal records, ShaderModuleRegistry): first = Marker | payload bits 0..31,
//    second = payload bits 32..94 (the bindings word; generated stages have no descriptors);
//  - list stage (PipelineList::Stage): permutation = ListStageFlag | payload bits 0..30, bindings =
//    payload bits 31..94 (a permutation index never has the top bit);
//  - payload: bits 0..1 the stage (1 control, 2 evaluation), bits 2..5 the parameter count (at most
//    MaxParameters), then 11 bits per parameter: input location (5), output location (5), flat (1);
//    bits CheckAt..CheckAt+15 a check of the rest; every other bit zero. The check makes an
//    ordinary identity that happens to carry the marker fail to read as a recipe.
// A recipe that does not fit (more parameters, a location above 31) is not encoded: such a
// pipeline stays unkeyed as before. The loader regenerates the module from the recipe
// (pipelineCache.cpp AcquireGeneratedStage); nothing translator- or GPU-specific is stored.
enum class Kind : uint32_t { RectListControl = 1, RectListEvaluation = 2 };
inline constexpr uint32_t MaxParameters = 6;
inline constexpr uint32_t CheckAt       = 78;             // after 6 + 6 * 11 = 72 parameter bits
inline constexpr uint64_t Marker = 0x5245435400000000ull; // "RECT" in the identity's top half
inline constexpr uint32_t ListStageFlag = 0x80000000u;

struct Recipe {
	Kind                           kind = Kind::RectListControl;
	std::vector<RectListParameter> parameters;
	bool                           operator==(const Recipe&) const = default;
};

namespace Detail {
using Bits = std::array<uint64_t, 2>; // 128 payload bits, low word first
inline void Put(Bits& bits, uint32_t at, uint32_t count, uint64_t value) {
	for (uint32_t i = 0; i < count; i++) {
		if (((value >> i) & 1u) != 0) bits[(at + i) / 64] |= uint64_t {1} << ((at + i) % 64);
	}
}
inline uint64_t Get(const Bits& bits, uint32_t at, uint32_t count) {
	uint64_t value = 0;
	for (uint32_t i = 0; i < count; i++)
		value |= ((bits[(at + i) / 64] >> ((at + i) % 64)) & 1u) << i;
	return value;
}
inline constexpr uint32_t PayloadBits = CheckAt + 16; // 94: fits the list stage form (95)
// 16 bits of a 64-bit mix of the payload with the check field clear.
inline uint64_t Check(const Bits& bits) {
	uint64_t x = bits[0] ^ (bits[1] * 0x9E3779B97F4A7C15ull) ^ 0x5245435452454354ull;
	x          = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
	x          = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
	return (x ^ (x >> 31u)) >> 48u;
}
inline std::optional<Bits> Pack(const Recipe& recipe) {
	if (recipe.kind != Kind::RectListControl && recipe.kind != Kind::RectListEvaluation)
		return std::nullopt;
	if (recipe.parameters.size() > MaxParameters) return std::nullopt;
	Bits bits {};
	Put(bits, 0, 2, static_cast<uint32_t>(recipe.kind));
	Put(bits, 2, 4, recipe.parameters.size());
	uint32_t at = 6;
	for (const auto& p: recipe.parameters) {
		if (p.input_location > 31 || p.output_location > 31) return std::nullopt;
		Put(bits, at, 5, p.input_location);
		Put(bits, at + 5, 5, p.output_location);
		Put(bits, at + 10, 1, p.flat ? 1u : 0u);
		at += 11;
	}
	Put(bits, CheckAt, 16, Check(bits));
	return bits;
}
inline std::optional<Recipe> Unpack(const Bits& bits) {
	Recipe     recipe;
	const auto kind  = Get(bits, 0, 2);
	const auto count = Get(bits, 2, 4);
	if ((kind != 1 && kind != 2) || count > MaxParameters) return std::nullopt;
	recipe.kind = static_cast<Kind>(kind);
	uint32_t at = 6;
	for (uint64_t i = 0; i < count; i++) {
		recipe.parameters.push_back({static_cast<uint32_t>(Get(bits, at, 5)),
		                             static_cast<uint32_t>(Get(bits, at + 5, 5)),
		                             Get(bits, at + 10, 1) != 0});
		at += 11;
	}
	// Every bit after the last parameter is zero but the check, and the check holds (a random
	// identity that happens to carry the marker is not taken for a recipe).
	for (uint32_t b = at; b < 128; b++)
		if ((b < CheckAt || b >= CheckAt + 16) && Get(bits, b, 1) != 0) return std::nullopt;
	Bits clear = bits;
	for (uint32_t b = CheckAt; b < CheckAt + 16; b++)
		clear[b / 64] &= ~(uint64_t {1} << (b % 64));
	if (Get(bits, CheckAt, 16) != Check(clear)) return std::nullopt;
	return recipe;
}
} // namespace Detail

// The module identity pair of a generated stage; nullopt when the recipe does not fit.
[[nodiscard]] inline std::optional<std::pair<uint64_t, uint64_t>> Identity(const Recipe& recipe) {
	const auto bits = Detail::Pack(recipe);
	if (!bits.has_value()) return std::nullopt;
	return std::make_pair(Marker | ((*bits)[0] & 0xffffffffull),
	                      ((*bits)[0] >> 32u) | ((*bits)[1] << 32u));
}

// The recipe an identity pair names; nullopt for any other identity.
[[nodiscard]] inline std::optional<Recipe> FromIdentity(uint64_t identity, uint64_t bindings) {
	if ((identity & 0xffffffff00000000ull) != Marker || (bindings >> 63u) != 0) return std::nullopt;
	Detail::Bits bits {(identity & 0xffffffffull) | (bindings << 32u), bindings >> 32u};
	return Detail::Unpack(bits);
}

[[nodiscard]] inline bool IsIdentity(uint64_t identity, uint64_t bindings) {
	return FromIdentity(identity, bindings).has_value();
}

// List stage form (PipelineList::Stage permutation and bindings) <-> identity pair.
[[nodiscard]] inline bool IsListStage(uint32_t permutation) {
	return (permutation & ListStageFlag) != 0;
}
[[nodiscard]] inline std::optional<std::pair<uint32_t, uint64_t>> ListStage(uint64_t identity,
                                                                            uint64_t bindings) {
	const auto recipe = FromIdentity(identity, bindings);
	if (!recipe.has_value()) return std::nullopt;
	const auto bits = *Detail::Pack(*recipe);
	return std::make_pair(ListStageFlag | static_cast<uint32_t>(bits[0] & 0x7fffffffu),
	                      (bits[0] >> 31u) | (bits[1] << 33u));
}
[[nodiscard]] inline std::optional<std::pair<uint64_t, uint64_t>>
IdentityOfListStage(uint32_t permutation, uint64_t bindings) {
	if (!IsListStage(permutation)) return std::nullopt;
	Detail::Bits bits {(permutation & 0x7fffffffull) | (bindings << 31u), bindings >> 33u};
	const auto   recipe = Detail::Unpack(bits);
	if (!recipe.has_value()) return std::nullopt;
	return Identity(*recipe);
}

// Both generated stages of a rect-list pipeline with these parameters; nullopt when they do not
// fit.
[[nodiscard]] inline std::optional<std::array<std::pair<uint64_t, uint64_t>, 2>>
RectListIdentities(const std::vector<RectListParameter>& parameters) {
	const auto control    = Identity({Kind::RectListControl, parameters});
	const auto evaluation = Identity({Kind::RectListEvaluation, parameters});
	if (!control.has_value() || !evaluation.has_value()) return std::nullopt;
	return std::array<std::pair<uint64_t, uint64_t>, 2> {*control, *evaluation};
}

// The journal replay's use of a generated stage's module, made from the recipe in this run
// (pipelineCache.cpp JournalReplay::Replay), for a record stage that names `recorded` (its content
// hash; 0: a list record, which keeps no module hash) when the module made has content hash `made`.
// The replay takes the module made itself, never a lookup by identity: the first word of an
// identity holds only payload bits 0..31, so two recipes of three or more parameters can share it
// (they differ in the second word), and the module registry's identity index keeps one module per
// first word. Exact: the recorded code. Retargeted: a list record, or other code under
// KYTY_PIPELINE_JOURNAL_RETARGET (as for a program module found by identity). None: other code
// without retargeting (the record's modules are not published).
enum class ReplayUse { None, Exact, Retargeted };
[[nodiscard]] inline ReplayUse ReplayModuleUse(uint64_t recorded, uint64_t made, bool retarget) {
	if (made == 0) return ReplayUse::None;
	if (recorded == made) return ReplayUse::Exact;
	return recorded == 0 || retarget ? ReplayUse::Retargeted : ReplayUse::None;
}

} // namespace Libs::Graphics::GeneratedStage

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_GENERATEDSTAGE_H_
