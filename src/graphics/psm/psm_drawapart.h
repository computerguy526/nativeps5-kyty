#ifndef KYTY_GRAPHICS_PSM_DRAWAPART_H_
#define KYTY_GRAPHICS_PSM_DRAWAPART_H_

// NPS5_PSM_DRAW_APART=<lo>-<hi>[,<lo>-<hi>...] (diagnosis, default off): in the listed frames (presents, inclusive)
// every draw of a render pass whose colour target 0 has the Metal pixel format NPS5_PSM_DRAW_APART_FMT (0 or unset:
// any) gets a render encoder of its own, and the encoder's label names the draw (shaders, kind, counts, addresses).
// With MTLCommandBufferErrorOptionEncoderExecutionStatus (NPS5_PSM_CB_DIAG=1, the default) a GPU address fault then
// names the draw that faulted, not only its pass (wolvperf7: the labels=auto fault in the 1280x720 c0fmt 55 pass).
// CPU only, no Metal: tests/psm/psm_drawapart_test.cpp.

#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm {

struct DrawApart {
	std::vector<std::pair<uint64_t, uint64_t>> frames; // inclusive ranges
	uint32_t                                   format = 0; // 0: any

	[[nodiscard]] bool On() const noexcept { return !frames.empty(); }
	[[nodiscard]] bool Wants(uint64_t frame, uint32_t c0_format) const noexcept {
		if (format != 0 && c0_format != format) {
			return false;
		}
		for (const auto& [lo, hi]: frames) {
			if (frame >= lo && frame <= hi) {
				return true;
			}
		}
		return false;
	}
	[[nodiscard]] static DrawApart Parse(const char* list, const char* fmt) noexcept {
		DrawApart d;
		if (fmt != nullptr && *fmt != '\0') {
			const long long v = std::strtoll(fmt, nullptr, 10);
			if (v > 0) {
				d.format = static_cast<uint32_t>(v);
			}
		}
		if (list == nullptr) {
			return d;
		}
		const char* p = list;
		while (*p != '\0') {
			char*                    end = nullptr;
			const unsigned long long lo  = std::strtoull(p, &end, 10);
			if (end == p) {
				break;
			}
			unsigned long long hi = lo;
			p                     = end;
			if (*p == '-') {
				hi = std::strtoull(p + 1, &end, 10);
				if (end == p + 1) {
					break;
				}
				p = end;
			}
			if (hi >= lo) {
				d.frames.emplace_back(lo, hi);
			}
			while (*p == ',' || *p == ' ') {
				p++;
			}
		}
		return d;
	}
};

// Per encoder: whether the draw about to be recorded must go into an encoder of its own (one draw is already in the
// open one). Recording thread.
class DrawApartTrack {
public:
	// `serial`: the open pass's serial (ActivePass::serial). True: begin another encoder first.
	[[nodiscard]] bool Before(uint64_t serial) noexcept { return serial == m_serial && m_draws != 0; }
	// The draw went into the encoder of `serial`.
	void After(uint64_t serial) noexcept {
		if (serial != m_serial) {
			m_serial = serial;
			m_draws  = 0;
		}
		m_draws++;
	}

private:
	uint64_t m_serial = 0;
	uint32_t m_draws  = 0;
};

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_DRAWAPART_H_
