#ifndef KYTY_GRAPHICS_PSM_PSM_SHADER_CALLS_H_
#define KYTY_GRAPHICS_PSM_PSM_SHADER_CALLS_H_

// NPS5_PSM_SHADER_CALLS=1 (default off; needs KYTY_SHADER_CALLS): the glue psm_compute uses to run the recompiler's
// S_SWAPPC_B64 call expander (ShaderRecompiler::ShaderCallExpander) on a compute program before GetProgram.
// Pure (no Metal, no recompiler): the word, which programs are tried, the per-program "may call" memo, and how an
// expansion replaces the program (code, guest base, key). Tests: tests/psm/psm_shader_calls_test.cpp.

#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>

namespace Libs::Graphics::Psm::ShaderCalls {

// The word is on only as "1..." and only with the recompiler's KYTY_SHADER_CALLS codegen option.
[[nodiscard]] constexpr bool ParseOn(const char* value, bool codegen_shader_calls) {
	return value != nullptr && value[0] == '1' && codegen_shader_calls;
}

// A program is tried once: it has code and no separate back half (merged stages never come here).
template <class Params>
[[nodiscard]] bool Eligible(const Params& p) {
	return !p.code.empty() && p.back_code.empty();
}

// Memo key of a program for the MayCallFunctions scan: guest base, hash and size together.
[[nodiscard]] constexpr uint64_t MayCallKey(uint64_t base, uint64_t hash, size_t words) {
	return base ^ (hash * 0x9e3779b97f4a7c15ull) ^ static_cast<uint64_t>(words);
}

// The scan (Decoder::MayCallFunctions) runs once per key; later lookups reuse the answer. CP thread only.
class MayCallMemo {
public:
	template <class Scan>
	bool Lookup(uint64_t key, Scan&& scan) {
		auto [entry, inserted] = m_map.try_emplace(key, false);
		if (inserted) {
			entry->second = scan();
			m_scans++;
		}
		return entry->second;
	}
	[[nodiscard]] size_t Scans() const { return m_scans; }

private:
	std::unordered_map<uint64_t, bool> m_map;
	size_t                             m_scans = 0;
};

// The expansion replaces the program: code = expanded words, guest_base keeps the original program's guest address
// (resources embedded in the shader are found from it), call_expansion and hash take the digest with bit 0 set (never
// 0, so "expanded" stays distinguishable, and the program cache key / logs' cs id are the expansion's).
template <class Params>
void Apply(Params& p, uint64_t original_base, std::span<const uint32_t> expanded, uint64_t digest) {
	p.guest_base     = original_base;
	p.code           = expanded;
	p.call_expansion = digest | 1u;
	p.hash           = digest | 1u;
}

// Whether a program hash names code whose merged source hash is `merged`: equal, or (no back half: an expansion that
// Apply keyed by digest | 1) equal with bit 0 set. The guest-code journal checks it when it records and when a prepare
// reads (psm_program.cpp); with equality alone an expansion with an even digest was never journalled.
[[nodiscard]] constexpr bool HashNamesCode(uint64_t merged, bool has_back_code, uint64_t hash) {
	return merged == hash || (!has_back_code && (merged | 1u) == hash);
}

} // namespace Libs::Graphics::Psm::ShaderCalls

#endif /* KYTY_GRAPHICS_PSM_PSM_SHADER_CALLS_H_ */
