#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_KEEP_TRANSLATION_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_KEEP_TRANSLATION_H_

// psm: NPS5_PSM_KEEP_TRANSLATION (default 1). psm_program keeps, per guest shader (Source), an unconsumed copy of its first
// IR translation so a later permutation (another specialization / push layout) compiles without translating again. On
// Wolverine those copies were the largest host heap user (wolvperf17 MallocStackLogging: IR::CloneProgram 2.1 GB live in
// 20 M blocks of 4.55 GB malloc at flip ~5600). 0: no copy is kept; a new permutation that the disk cache does not have
// translates the guest code again (milliseconds, the same result: translation is deterministic).
// Pure (no Metal): unit tested in tests/psm/psm_keep_translation_test.cpp.

#include <cstdlib>

namespace Libs::Graphics::Psm::KeepTranslation {

[[nodiscard]] inline bool FromEnv(const char* value) noexcept {
	if (value == nullptr || *value == 0) return true;
	char* end = nullptr;
	const long v = std::strtol(value, &end, 0);
	if (end == value) return true; // not a number: the default
	return v != 0;
}

[[nodiscard]] inline bool On() noexcept {
	static const bool on = FromEnv(std::getenv("NPS5_PSM_KEEP_TRANSLATION"));
	return on;
}

} // namespace Libs::Graphics::Psm::KeepTranslation

#endif
