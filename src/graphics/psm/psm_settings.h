#ifndef KYTY_GRAPHICS_PSM_SETTINGS_H_
#define KYTY_GRAPHICS_PSM_SETTINGS_H_

// psm: what a title profile's words (KYTY_*) mean for this renderer where none of its own words
// (NPS5_PSM_*) says otherwise. Pure functions of the words' text (null: not set), so every rule is
// unit tested without a GPU (tests/psm/psm_settings_test.cpp).

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::Psm::Settings {

[[nodiscard]] inline bool IsSet(const char* text) {
	return text != nullptr && *text != 0;
}
// As EnvBool (psm.h).
[[nodiscard]] inline bool On(const char* text, bool fallback) {
	return IsSet(text) ? std::strtoll(text, nullptr, 0) != 0 : fallback;
}

// Bindless images. NPS5_PSM_BINDLESS: 0, 1, or "profile" = as the profile's KYTY_BINDLESS says (not
// set: off). BindlessDefault stands in for it when it is not set: "profile" turns them on for every
// title whose profile has KYTY_BINDLESS=1, once one of them ran clean.
inline constexpr const char* BindlessDefault = "0";

[[nodiscard]] inline bool Bindless(const char* psm, const char* profile,
                                   const char* fallback = BindlessDefault) {
	const char* word = IsSet(psm) ? psm : fallback;
	if (std::strcmp(word, "profile") == 0) {
		return On(profile, false);
	}
	return On(word, false) && On(profile, true);
}

// How long a draw waits for a pipeline that is still being built, in ms: < 0 until it is built, 0
// not at all, NoFixedWait: the frame's budget decides (PipelineBudget). NPS5_PSM_PIPE_WAIT_MS, else
// KYTY_PIPELINE_SKIP=0: a draw is never left out (a lighting pass that is spoils the whole frame),
// but waits at most KYTY_PIPELINE_TAKE_TIMEOUT_MS.
inline constexpr int64_t NoFixedWait = INT64_MIN;

[[nodiscard]] inline int64_t DrawWaitMs(const char* psm, const char* skip, const char* timeout) {
	if (IsSet(psm)) {
		return std::strtoll(psm, nullptr, 0);
	}
	if (!IsSet(skip) || std::strcmp(skip, "0") != 0) {
		return NoFixedWait;
	}
	const auto limit = IsSet(timeout) ? std::strtoll(timeout, nullptr, 0) : 0;
	return limit > 0 ? limit : -1;
}

// A drawn image goes to guest memory before a dispatch reads that memory as a buffer (the surface
// copy kernels KYTY_COMPUTE_IMAGE_COPY was made for). NPS5_PSM_PUBLISH, else that word.
[[nodiscard]] inline bool Publish(const char* psm, const char* image_copy) {
	if (IsSet(psm)) {
		return On(psm, false);
	}
	return IsSet(image_copy) && std::strcmp(image_copy, "0") != 0;
}

} // namespace Libs::Graphics::Psm::Settings

#endif // KYTY_GRAPHICS_PSM_SETTINGS_H_
