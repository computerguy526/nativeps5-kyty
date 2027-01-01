#ifndef KYTY_GRAPHICS_PSM_SNAPINPUTS_H_
#define KYTY_GRAPHICS_PSM_SNAPINPUTS_H_

// NPS5_PSM_SNAP_INPUTS=<hex hash>[,<hash>...] | all (diagnosis, default off): the read-only buffers of the graphics stages
// of the listed shaders, up to NPS5_PSM_SNAP_BYTES (default 65536) each, are copied into the upload ring when the draw is
// recorded and bound from there instead of zero-copy guest memory. A fault that goes away says that the title rewrites
// such inputs while ticks that read them have not run yet (wolvperf5 hypothesis a).
// NPS5_PSM_CP_GPU_WRITES=1 (diagnosis, default off): the command processor's DMA fills and WRITE_DATA go on the GPU
// timeline whenever recorded or committed GPU work has not completed (no CPU write ahead of pending work, labels too).

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace Libs::Graphics::Psm {

struct SnapInputs {
	bool                  all = false;
	std::vector<uint64_t> hashes;
	uint64_t              max_bytes = 65536;

	[[nodiscard]] bool On() const noexcept { return all || !hashes.empty(); }
	[[nodiscard]] bool Wants(uint64_t hash, uint64_t bytes) const noexcept {
		if (bytes == 0 || bytes > max_bytes) {
			return false;
		}
		if (all) {
			return true;
		}
		for (const auto h: hashes) {
			if (h == hash) {
				return true;
			}
		}
		return false;
	}
	[[nodiscard]] static SnapInputs Parse(const char* list, const char* bytes) noexcept {
		SnapInputs s;
		if (bytes != nullptr && *bytes != '\0') {
			const long long v = std::strtoll(bytes, nullptr, 10);
			if (v > 0) {
				s.max_bytes = static_cast<uint64_t>(v);
			}
		}
		if (list == nullptr || *list == '\0') {
			return s;
		}
		if (std::strcmp(list, "all") == 0) {
			s.all = true;
			return s;
		}
		const char* p = list;
		while (*p != '\0') {
			char*                    end = nullptr;
			const unsigned long long h   = std::strtoull(p, &end, 16);
			if (end == p) {
				break;
			}
			if (h != 0) {
				s.hashes.push_back(h);
			}
			p = end;
			while (*p == ',' || *p == ' ') {
				p++;
			}
		}
		return s;
	}
};

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_SNAPINPUTS_H_
