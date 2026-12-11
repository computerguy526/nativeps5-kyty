#ifndef KYTY_GRAPHICS_PSM_GISTANDIN_H_
#define KYTY_GRAPHICS_PSM_GISTANDIN_H_

// psm: the bounce light that stands in for ray-traced light, on levels without a light probe. A title's
// KYTY_CS_INPUT_FILL items give its light passes a constant, tuned on a level in the sun; the words of the Vulkan
// renderer's stand-in (KYTY_GI_STANDIN*, the same syntax) say what it is where the game has no probe:
//   KYTY_GI_STANDIN=<cs>:<image slot>:<k>:<exponent>[:<floor>:<cap>:<saturation>:<every>:<l0 byte>:<quant>]
//       the program and slot that read the probe. With floor = cap (all that is used) the constant is never anything
//       but the fill's own words: nothing is measured here, another setup keeps those words too.
//   KYTY_GI_STANDIN_TARGETS=<cs>:<slot>[,...]   the fills it is about
//   KYTY_GI_STANDIN_NOSIGNAL=<luma>             their value where there is no probe: the slot holds a placeholder of a
//       few texels for two samples (of <every> dispatches), or
//   KYTY_GI_STANDIN_NOSIGNAL_CS=<cs>            this program runs, or ran in the last 120 frames.
// Pure: tests/psm/psm_gistandin_test.cpp.

#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm::GiStandin {

struct Setup {
	uint64_t source = 0; // 0: off
	uint32_t slot   = 0;
	uint32_t every  = 120;
	uint32_t l0     = 0x80;
	uint32_t quant  = 8;
	double   luma   = 0.0; // 0: no value for levels without a probe
	uint64_t marker = 0;
	std::vector<std::pair<uint64_t, uint32_t>> targets;

	[[nodiscard]] bool On() const { return source != 0 && luma > 0.0 && !targets.empty(); }
	[[nodiscard]] bool IsTarget(uint64_t program, uint32_t image) const {
		for (const auto& t: targets) {
			if (t.first == program && t.second == image) {
				return true;
			}
		}
		return false;
	}
};

namespace Detail {
inline std::vector<std::string_view> Split(std::string_view text, char by) {
	std::vector<std::string_view> out;
	for (;;) {
		const auto at = text.find(by);
		out.push_back(text.substr(0, at));
		if (at == std::string_view::npos) {
			return out;
		}
		text.remove_prefix(at + 1);
	}
}
template <typename T>
bool Number(std::string_view text, T& out, int base) {
	const auto r = std::from_chars(text.data(), text.data() + text.size(), out, base);
	return !text.empty() && r.ec == std::errc {} && r.ptr == text.data() + text.size();
}
} // namespace Detail

// Off (On() false) when a word is missing or not understood.
inline Setup Parse(const char* standin, const char* targets, const char* luma, const char* marker) {
	Setup s;
	if (standin == nullptr || targets == nullptr || luma == nullptr) {
		return s;
	}
	const auto f = Detail::Split(standin, ':');
	if (f.size() < 4 || f.size() > 10 || !Detail::Number(f[1], s.slot, 10) || s.slot > 63 ||
	    (f.size() > 7 && (!Detail::Number(f[7], s.every, 10) || s.every == 0)) ||
	    (f.size() > 8 && (!Detail::Number(f[8], s.l0, 16) || s.l0 == 0 || s.l0 > 255)) ||
	    (f.size() > 9 && (!Detail::Number(f[9], s.quant, 10) || s.quant > 10)) || !Detail::Number(f[0], s.source, 16)) {
		return {};
	}
	for (const auto item: Detail::Split(targets, ',')) {
		const auto t = Detail::Split(item, ':');
		std::pair<uint64_t, uint32_t> target;
		if (t.size() == 2 && Detail::Number(t[0], target.first, 16) && Detail::Number(t[1], target.second, 10)) {
			s.targets.push_back(target);
		}
	}
	char* end = nullptr;
	s.luma    = std::strtod(luma, &end);
	if (end == luma || *end != 0 || !std::isfinite(s.luma) || s.luma <= 0.0 || s.luma > 100.0) {
		s.luma = 0.0;
	}
	if (marker != nullptr && !Detail::Number(std::string_view(marker), s.marker, 16)) {
		s.marker = 0;
	}
	return s;
}

// The first two words of a fill of that luma: a half float that carries luma * 255 / l0, its low `quant` bits 0, and
// the l0 byte on top of the second word (no colour, no direction).
inline std::pair<uint32_t, uint32_t> Words(const Setup& s) {
	const double value = s.luma * 255.0 / s.l0;
	int          e     = 0;
	(void)std::frexp(value, &e); // value = m * 2^e, 0.5 <= m < 1
	const int exponent = e - 1 + 15;
	if (exponent < 1 || exponent > 30) {
		return {0, 0};
	}
	auto half = static_cast<uint32_t>(exponent << 10) +
	            static_cast<uint32_t>(std::lround((std::ldexp(value, 1 - e) - 1.0) * 1024.0)); // (may carry)
	const uint32_t unit = 1u << s.quant;
	half                = (half + unit / 2u) & ~(unit - 1u);
	half                = half == 0 ? unit : half >= 0x7c00u ? 0x7c00u - unit : half;
	return {half, s.l0 << 24u};
}

class Level {
public:
	static constexpr uint64_t Hold = 120; // frames
	// A dispatch of `program` in `frame`; texels: of the image at the source's slot, if it is the source.
	void Note(const Setup& s, uint64_t program, uint64_t frame, uint64_t texels) {
		if (program == s.marker && s.marker != 0) {
			m_marked = frame + 1;
		}
		if (program == s.source) {
			m_bare = texels < 16 ? m_bare + 1 : 0;
		}
	}
	[[nodiscard]] bool WithoutProbe(const Setup& s, uint64_t frame) const {
		return (m_marked != 0 && frame + 1 >= m_marked && frame + 1 - m_marked <= Hold) || m_bare > s.every;
	}

private:
	uint64_t m_marked = 0; // frame + 1
	uint64_t m_bare   = 0; // dispatches of the source in a row that read a placeholder
};

} // namespace Libs::Graphics::Psm::GiStandin

#endif // KYTY_GRAPHICS_PSM_GISTANDIN_H_
