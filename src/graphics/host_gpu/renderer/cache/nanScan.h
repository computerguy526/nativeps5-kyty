#pragma once

// KYTY_NAN_SCAN (diagnostic, default off; renderCompute.cpp / renderDraw.cpp /
// TextureCache::DebugNanScan): the texel census of a scanned float image and which rows / slices
// are read back.
//
// v1 read 8 bands of 2 rows between 30 % and 60 % of the height of layer 0 / slice 0 only, so it
// never saw images of height < 2 (1x1 exposure / average textures), the top and bottom of a frame
// (where the first NaN of a lit target sat) or any slice of a volume but the first. v2 reads
// `rows` single rows spread over the whole height (every row of a short image), `slices` slices or
// layers spread over the depth / layer count, and counts per texel: NaN, Inf, huge finite values
// (|v| >= 16384: an overflow on the way to Inf, or foreign bytes read as floats), negative values
// (signed formats), the largest finite magnitude and the bounding box of the bad texels (NaN, Inf
// or huge), so one line names where in the image the bad values are.
//
// Switches (read once): KYTY_NAN_SCAN_ROWS (default 32, 1..1024), KYTY_NAN_SCAN_SLICES (default 8,
// 1..64), KYTY_NAN_SCAN_VERBOSE=1 (also print clean images: the op order with every scanned image).
//
// Pure, CPU-tested: tests/NanScanTests.cpp.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace Libs::Graphics::NanScan {

enum class Kind : uint8_t { None, B10G11R11, Half, Single };

struct Format {
	Kind     kind  = Kind::None;
	uint32_t bytes = 0; // per texel
	uint32_t comps = 0;
};

// From the Vulkan facts: packed = eB10G11R11UfloatPack32; sfloat = an Sfloat colour format.
[[nodiscard]] constexpr Format Classify(bool packed, bool sfloat, uint32_t bytes,
                                        uint32_t comps) noexcept {
	if (packed && bytes == 4) return {Kind::B10G11R11, 4, 3};
	if (!sfloat || comps == 0 || bytes % comps != 0) return {};
	if (bytes / comps == 2) return {Kind::Half, bytes, comps};
	if (bytes / comps == 4) return {Kind::Single, bytes, comps};
	return {};
}

struct Config {
	uint32_t rows    = 32;
	uint32_t slices  = 8;
	bool     verbose = false;
};

[[nodiscard]] inline uint32_t ParseCount(const char* text, uint32_t fallback, uint32_t lo,
                                         uint32_t hi) {
	if (text == nullptr || text[0] == '\0') return fallback;
	char*               end   = nullptr;
	const unsigned long value = std::strtoul(text, &end, 10);
	if (end == text || *end != '\0' || value < lo || value > hi) return fallback;
	return static_cast<uint32_t>(value);
}

[[nodiscard]] inline Config ParseConfig(const char* rows, const char* slices, const char* verbose) {
	Config c;
	c.rows    = ParseCount(rows, 32, 1, 1024);
	c.slices  = ParseCount(slices, 8, 1, 64);
	c.verbose = verbose != nullptr && verbose[0] == '1' && verbose[1] == '\0';
	return c;
}

// `want` distinct indices spread over [0, count): the centre of each of `want` equal bands; every
// index when count <= want; empty when count == 0. Increasing.
[[nodiscard]] inline std::vector<uint32_t> Spread(uint32_t count, uint32_t want) {
	std::vector<uint32_t> out;
	if (count == 0 || want == 0) return out;
	if (count <= want) {
		out.resize(count);
		for (uint32_t i = 0; i < count; i++) out[i] = i;
		return out;
	}
	out.reserve(want);
	for (uint32_t b = 0; b < want; b++) {
		const auto at = static_cast<uint32_t>((uint64_t {2} * b + 1) * count / (uint64_t {2} * want));
		if (out.empty() || out.back() != at) out.push_back(at);
	}
	return out;
}

// Row stride of the read-back buffer: a multiple of the texel size and of 4 (Vulkan buffer
// offsets of image copies).
[[nodiscard]] constexpr uint64_t RowStride(uint32_t width, uint32_t bytes) noexcept {
	if (bytes == 0) return 0;
	const uint64_t row  = uint64_t {width} * bytes;
	uint64_t       unit = bytes;
	while (unit % 4 != 0) unit += bytes;
	return (row + unit - 1) / unit * unit;
}

constexpr double HugeLimit = 16384.0;

struct Census {
	uint64_t texels = 0;
	uint64_t nan    = 0; // texels with a NaN channel
	uint64_t inf    = 0; // texels with an Inf channel and no NaN channel
	uint64_t huge   = 0; // finite texels with a channel |v| >= HugeLimit
	uint64_t neg    = 0; // finite texels with a negative channel (signed formats)
	double   max    = 0; // largest finite |v|
	uint32_t x0 = UINT32_MAX, x1 = 0, y0 = UINT32_MAX, y1 = 0, z0 = UINT32_MAX, z1 = 0;
	double   first[4] = {0, 0, 0, 0}; // channels of the first texel read (texel 0 of row 0)
	bool     have_first = false;
	[[nodiscard]] bool Bad() const noexcept { return nan + inf + huge != 0; }
};

// IEEE half -> double (exact), NaN/Inf preserved.
[[nodiscard]] inline double Half(uint16_t v) noexcept {
	const uint32_t e = (v >> 10u) & 0x1fu;
	const uint32_t m = v & 0x3ffu;
	const double   s = (v & 0x8000u) != 0 ? -1.0 : 1.0;
	if (e == 31) return m != 0 ? std::nan("") : s * HUGE_VAL;
	if (e == 0) return s * std::ldexp(static_cast<double>(m), -24);
	return s * std::ldexp(static_cast<double>(m | 0x400u), static_cast<int>(e) - 25);
}

// Unsigned small float with 5 exponent bits and `mb` mantissa bits (B10G11R11 channels).
[[nodiscard]] inline double SmallFloat(uint32_t x, uint32_t mb) noexcept {
	const uint32_t e = (x >> mb) & 0x1fu;
	const uint32_t m = x & ((1u << mb) - 1u);
	if (e == 31) return m != 0 ? std::nan("") : HUGE_VAL;
	if (e == 0) return std::ldexp(static_cast<double>(m), -14 - static_cast<int>(mb));
	return std::ldexp(static_cast<double>(m | (1u << mb)), static_cast<int>(e) - 15 -
	                                                           static_cast<int>(mb));
}

[[nodiscard]] inline double Single(uint32_t v) noexcept {
	float f = 0;
	std::memcpy(&f, &v, 4);
	return f;
}

// Channels of one texel (at most 4 counted).
inline uint32_t Decode(const Format& f, const uint8_t* texel, double out[4]) noexcept {
	switch (f.kind) {
		case Kind::B10G11R11: {
			uint32_t v = 0;
			std::memcpy(&v, texel, 4);
			out[0] = SmallFloat(v & 0x7ffu, 6);
			out[1] = SmallFloat((v >> 11u) & 0x7ffu, 6);
			out[2] = SmallFloat((v >> 22u) & 0x3ffu, 5);
			return 3;
		}
		case Kind::Half: {
			const uint32_t n = std::min(f.comps, 4u);
			for (uint32_t c = 0; c < n; c++) {
				uint16_t v = 0;
				std::memcpy(&v, texel + 2 * c, 2);
				out[c] = Half(v);
			}
			return n;
		}
		case Kind::Single: {
			const uint32_t n = std::min(f.comps, 4u);
			for (uint32_t c = 0; c < n; c++) {
				uint32_t v = 0;
				std::memcpy(&v, texel + 4 * c, 4);
				out[c] = Single(v);
			}
			return n;
		}
		case Kind::None: break;
	}
	return 0;
}

// Adds `width` texels of one read-back row (image row y, slice / layer z).
inline void AddRow(Census& c, const Format& f, const uint8_t* row, uint32_t width, uint32_t y,
                   uint32_t z) noexcept {
	if (f.kind == Kind::None || f.bytes == 0) return;
	for (uint32_t x = 0; x < width; x++) {
		double         v[4] = {0, 0, 0, 0};
		const uint32_t n    = Decode(f, row + uint64_t {x} * f.bytes, v);
		if (!c.have_first) {
			for (uint32_t k = 0; k < 4; k++) c.first[k] = v[k];
			c.have_first = true;
		}
		bool nan = false, inf = false, huge = false, neg = false;
		for (uint32_t k = 0; k < n; k++) {
			if (std::isnan(v[k])) {
				nan = true;
			} else if (std::isinf(v[k])) {
				inf = true;
			} else {
				const double a = std::fabs(v[k]);
				if (a >= HugeLimit) huge = true;
				if (v[k] < 0) neg = true;
				c.max = std::max(c.max, a);
			}
		}
		c.texels++;
		if (nan) {
			c.nan++;
		} else if (inf) {
			c.inf++;
		} else {
			if (huge) c.huge++;
			if (neg) c.neg++;
		}
		if (nan || inf || huge) {
			c.x0 = std::min(c.x0, x);
			c.x1 = std::max(c.x1, x);
			c.y0 = std::min(c.y0, y);
			c.y1 = std::max(c.y1, y);
			c.z0 = std::min(c.z0, z);
			c.z1 = std::max(c.z1, z);
		}
	}
}

// "texels T nan N inf I huge H neg G max M[ bad x0-x1 y0-y1 z0-z1][ first a,b,c,d]"
[[nodiscard]] inline std::string Describe(const Census& c, bool with_first) {
	char text[320];
	int  n = std::snprintf(text, sizeof(text),
	                       "texels %llu nan %llu inf %llu huge %llu neg %llu max %.6g",
	                       static_cast<unsigned long long>(c.texels),
	                       static_cast<unsigned long long>(c.nan),
	                       static_cast<unsigned long long>(c.inf),
	                       static_cast<unsigned long long>(c.huge),
	                       static_cast<unsigned long long>(c.neg), c.max);
	if (c.Bad() && n > 0 && n < static_cast<int>(sizeof(text))) {
		n += std::snprintf(text + n, sizeof(text) - n, " bad x%u-%u y%u-%u z%u-%u", c.x0, c.x1,
		                   c.y0, c.y1, c.z0, c.z1);
	}
	if (with_first && c.have_first && n > 0 && n < static_cast<int>(sizeof(text))) {
		n += std::snprintf(text + n, sizeof(text) - n, " first %.6g,%.6g,%.6g,%.6g", c.first[0],
		                   c.first[1], c.first[2], c.first[3]);
	}
	return text;
}

// KYTY_DRAW_DUMP=<ps hash>[,<ps hash>...];<folder> (renderDraw.cpp, diagnostic): the pixel
// programs whose next draws are dumped and the folder (dump.now trigger, files). No folder or no
// valid hash = off (empty hashes).
struct DrawDumpSetup {
	std::vector<uint64_t> hashes;
	std::string           folder;
};
[[nodiscard]] inline DrawDumpSetup ParseDrawDump(const char* value) {
	DrawDumpSetup s;
	if (value == nullptr) return s;
	std::string text(value);
	const auto  semi = text.find(';');
	if (semi == std::string::npos || semi + 1 >= text.size()) return s;
	s.folder = text.substr(semi + 1);
	text.resize(semi);
	size_t at = 0;
	while (at <= text.size()) {
		const auto comma = text.find(',', at);
		const auto item  = text.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
		char*      end   = nullptr;
		const auto hash  = std::strtoull(item.c_str(), &end, 16);
		if (!item.empty() && end != nullptr && *end == '\0' && hash != 0) s.hashes.push_back(hash);
		if (comma == std::string::npos) break;
		at = comma + 1;
	}
	if (s.hashes.empty()) s.folder.clear();
	return s;
}

// nps5 ryblack (ported by ryfog from 3a8cc5d7d): which dispatches of a listed program
// KYTY_CS_DUMP_FULL dumps. `ordinal` = 1-based count of the program's dispatches. The first `skip`
// are passed over (KYTY_CS_DUMP_FULL_SKIP, default 0: a program that runs at boot / a level load
// first is caught as before), then every `every`-th one (KYTY_CS_DUMP_FULL_EVERY, default 1) until
// `count` dumps were taken (KYTY_CS_DUMP_FULL_COUNT). Lets a long run sample a per-frame program's
// SRT inside the level.
struct CsDumpSchedule {
	uint32_t skip  = 0;
	uint32_t every = 1;
	uint32_t count = 4;
};
[[nodiscard]] constexpr bool CsDumpTake(uint64_t ordinal, const CsDumpSchedule& s) noexcept {
	if (ordinal == 0 || ordinal <= s.skip || s.every == 0 || s.count == 0) return false;
	const uint64_t after = ordinal - s.skip - 1u; // 0-based past the skip
	return after % s.every == 0 && after / s.every < s.count;
}

} // namespace Libs::Graphics::NanScan
