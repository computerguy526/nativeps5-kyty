#pragma once

// nps5 cachekeys: the shader caches' codegen identity without diagnostic switches (header only, no
// GPU, unit-tested by tests/CacheIdentityTests.cpp).
//
// The program cache (<title>.programs.bin) and the cache-upgrade stamp (<title>.cacheprep) are
// keyed on ShaderRecompiler::CodegenFingerprint(), which ends with the raw value of every KYTY_*
// switch named in a string literal of the codegen source set. Some of those switches only log,
// dump, count, check or size a worker pool: they change no translation, but setting one (a
// diagnostic run) gave another identity, so the run threw the program cache away, set the driver
// cache aside and replayed the whole list (and the next normal run did the same again). Same lesson
// as RyGT FIX-SGT-341 (game-option switches counted in the precompile fingerprint rebuilt every
// pipeline).
//
// Neutralize() rewrites the switch section at the end of a fingerprint so that each such switch
// reads as unset. With none of them set the bytes are unchanged, so the identity of every existing
// cache stays the same. This file is outside the codegen source set on purpose: changing it does
// not change the codegen version (kytyCodegenVersion.h), so caches stay warm.
//
// The fingerprint's switch section (CodegenFingerprint.cpp, last block): U32 switch count, then per
// switch Text(name), U8(set), Text(set ? FingerprintSwitchValue(name, value) : ""), where Text is a
// U32 byte count and the bytes, all in host byte order.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Libs::Graphics::CacheIdentity {

// Switches of the codegen source set that change no translation (each checked at its getenv in
// the source set, 2026-12-10, Kyty 081f9aa47): logs, dumps, statistics, the IR validator (checks
// only; release builds) and the call-split planner's worker count (scheduling only). Sorted.
// A switch that changes emitted code even "only for diagnosis" (KYTY_BDA_STORE_LOG,
// KYTY_INDIRECT_FORMAT_STORES_LOG, KYTY_RT_NODE_STATS, KYTY_SAROS_SAMPLE_DBG, KYTY_DIAG_CODE_PATCH,
// KYTY_CALL_TRACE_*) does not belong here.
inline constexpr std::string_view NonCodegenSwitches[] = {
    "KYTY_BDA_FENCE_DIAG",
    "KYTY_COHERENT_GLC_LOG",
    "KYTY_DUMP_STDOUT",
    "KYTY_FAST_MATH_LOG",
    "KYTY_IR_VALIDATE",
    "KYTY_LANE2_SHARE_LOG",
    "KYTY_LANE_LOCAL_LOG",
    "KYTY_LDS_SLOTS_LOG",
    "KYTY_MSL_DEBUG",
    "KYTY_NULL_TRACE",
    "KYTY_RT_DUMP_DIR",
    "KYTY_SAROS_HANDSHADERS_LOG",
    "KYTY_SCALAR_LOAD_GROUPS_LOG",
    "KYTY_SHADER_CALLS_DUMP",
    "KYTY_SHADER_CALLS_SPLIT_CALLEE_DUMP",
    "KYTY_SHADER_CALLS_SPLIT_THREADS",
    "KYTY_SRT_GPU_FILL_DIAG",
    "KYTY_SRT_OOR_LOG",
    "KYTY_SRT_SLOT_WATCH",
    "KYTY_SRT_TRACE_STATS",
    "KYTY_SRT_UNMAPPED_DIAG",
    "KYTY_TESS_DUMP",
    "KYTY_TRANSLATE_STATS",
    "KYTY_WAVE64_WARPS_LOG",
};

// Run-mode words: they say what a run does (a prepare run, the list a run works from, which
// pipelines it prefetches), never what a translation produces. None is named in the codegen source
// set today (2026-12-19), so none is in the fingerprint; if a literal of one ever lands in a source
// of the set it must not re-key the cache (a prepare run's programs.bin was refused by the next
// run, "wasted prepare"). Matched by shape; every codegen switch whose name has one of these shapes
// is listed in CodegenNamedLikeRunMode and stays counted.
[[nodiscard]] inline bool IsRunModeSwitch(std::string_view name) {
	constexpr std::string_view CodegenNamedLikeRunMode[] = {"KYTY_SELECTOR_SHARED_LIST"};
	if (std::find(std::begin(CodegenNamedLikeRunMode), std::end(CodegenNamedLikeRunMode), name) !=
	    std::end(CodegenNamedLikeRunMode)) {
		return false;
	}
	const auto has = [&](std::string_view part) {
		return name.find(part) != std::string_view::npos;
	};
	return name.starts_with("NPS5_") || name.starts_with("KYTY_PIPELINE_") ||
	       name.starts_with("KYTY_SHADER_PREPARE") || has("_PREPARE") ||
	       name.ends_with("_PREFETCH") || name.starts_with("KYTY_JOURNAL_");
}

[[nodiscard]] inline bool IsNonCodegenSwitch(std::string_view name) {
	return std::binary_search(std::begin(NonCodegenSwitches), std::end(NonCodegenSwitches), name) ||
	       IsRunModeSwitch(name);
}

// A set switch whose value the translation reads exactly as unset: KYTY_BDA_FENCE=0 / off / empty
// (CodegenOptions.cpp: bda_fence 0, the default). Other values of it, and every other switch,
// count.
[[nodiscard]] inline bool ValueMeansUnset(std::string_view name, std::string_view value) {
	if (name == "KYTY_BDA_FENCE") return value.empty() || value == "0" || value == "off";
	return false;
}

// The value the fingerprint records for a set switch (CodegenFingerprint's FingerprintSwitchValue).
using NormalizeFn = std::function<std::string_view(std::string_view name, std::string_view value)>;
// The environment: the value of `name`, or null when unset (std::getenv).
using ValueFn = std::function<const char*(const char* name)>;

struct Result {
	bool section_found = false;           // the tail matched the section these inputs give
	std::vector<std::string> neutralized; // switches recorded as unset (set in the environment)
};

namespace Detail {
inline void PutU32(std::vector<uint8_t>& out, uint32_t value) {
	uint8_t bytes[sizeof(value)];
	std::memcpy(bytes, &value, sizeof(value));
	out.insert(out.end(), bytes, bytes + sizeof(value));
}
inline void PutText(std::vector<uint8_t>& out, std::string_view text) {
	PutU32(out, static_cast<uint32_t>(text.size()));
	out.insert(out.end(), text.begin(), text.end());
}
// The switch section as CodegenFingerprint writes it; neutral = record the non-codegen switches
// (and values that mean unset) as unset.
inline std::vector<uint8_t> Section(std::span<const char* const> switches, const ValueFn& value,
                                    const NormalizeFn& normalize, bool neutral,
                                    std::vector<std::string>* neutralized) {
	std::vector<uint8_t> out;
	PutU32(out, static_cast<uint32_t>(switches.size()));
	for (const char* name: switches) {
		PutText(out, name);
		const char* set = value(name);
		if (set != nullptr && neutral && (IsNonCodegenSwitch(name) || ValueMeansUnset(name, set))) {
			if (neutralized != nullptr) neutralized->emplace_back(name);
			set = nullptr;
		}
		out.push_back(set != nullptr ? 1u : 0u);
		PutText(out, set != nullptr ? normalize(name, set) : std::string_view());
	}
	return out;
}
} // namespace Detail

// `fingerprint` with every set non-codegen switch recorded as unset. When the end of `fingerprint`
// is not the switch section these inputs describe (another fingerprint format), it is returned
// unchanged and result->section_found is false.
[[nodiscard]] inline std::vector<uint8_t>
Neutralize(std::span<const uint8_t> fingerprint, std::span<const char* const> switches,
           const ValueFn& value, const NormalizeFn& normalize, Result* result = nullptr) {
	std::vector<uint8_t> out(fingerprint.begin(), fingerprint.end());
	if (result != nullptr) *result = {};
	const auto expected = Detail::Section(switches, value, normalize, false, nullptr);
	if (expected.size() > fingerprint.size() ||
	    !std::equal(expected.begin(), expected.end(),
	                fingerprint.end() - static_cast<std::ptrdiff_t>(expected.size()))) {
		return out;
	}
	std::vector<std::string> neutralized;
	const auto neutral = Detail::Section(switches, value, normalize, true, &neutralized);
	out.resize(fingerprint.size() - expected.size());
	out.insert(out.end(), neutral.begin(), neutral.end());
	if (result != nullptr) {
		result->section_found = true;
		result->neutralized   = std::move(neutralized);
	}
	return out;
}

} // namespace Libs::Graphics::CacheIdentity

namespace Libs::Graphics {
// ShaderRecompiler::CodegenFingerprint() through Neutralize() (pipelineCache.cpp): the identity of
// the program cache and of the cache-upgrade stamp.
[[nodiscard]] std::vector<uint8_t> CacheCodegenIdentity();
} // namespace Libs::Graphics
