#ifndef KYTY_GRAPHICS_PSM_PUBLISH_LOG_H_
#define KYTY_GRAPHICS_PSM_PUBLISH_LOG_H_

// NPS5_PSM_PUBLISH_LOG=<n> (diagnosis, default unset): psm logs the first n images it puts into guest memory
// (PublishTarget; 0 = every one) instead of the first 8, and the texture stats line gets "publishes <per frame>
// (<MB per frame>)". Unset: first 8 logged, stats line unchanged. Pure: tests/psm/psm_publish_log_test.cpp.

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::Psm::PublishLog {

struct Word {
	bool     on    = false;
	uint64_t limit = 8;
};

[[nodiscard]] inline Word Parse(const char* value) {
	if (value == nullptr || value[0] == '\0') return {};
	char*      end = nullptr;
	const auto n   = std::strtoll(value, &end, 10);
	if (end == value || n < 0) return {};
	return {true, static_cast<uint64_t>(n)};
}

} // namespace Libs::Graphics::Psm::PublishLog

#endif /* KYTY_GRAPHICS_PSM_PUBLISH_LOG_H_ */
