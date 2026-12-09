#pragma once
// nps5 rylevels KYTY_KILL_EXITS_VERIFY (diagnostic, default off; the program list is
// pipeline/killExitSplit.h VerifyList): the dual-render verifier of the kill-exit rewrite. For a
// draw whose pixel program has a rewrite, renderDraw.cpp (ExecutePreparedDraw) renders the draw
// a second time with the program's OTHER form (same state, bindings and pipeline layout) on the
// same target contents and compares the two results texel by texel, on the GPU's real inputs at
// the real draw shape; the frame keeps the form KYTY_KILL_EXITS_SHADERS chose (the targets get
// the frame form's result back). This header holds the pure part (limits, the per-frame budget,
// the texel comparison, the report line), std only, unit-tested by tests/KillExitVerifyTests.cpp.
//
// KYTY_KILL_EXITS_VERIFY_LIMITS=<per frame>[:<total>[:<per program>]] (default 2:256:16): draws
// verified per guest frame, in the process, per pixel program.
// KYTY_KILL_EXITS_VERIFY_ULP=<n> (default 0 = bit exact): per-component tolerance in units in the
// last place (half/float/packed-float formats) or in steps (other formats, per byte).
// KYTY_KILL_EXITS_VERIFY_TRIGGER=<file> (optional): verify only while the file exists (checked
// once per guest frame).
// Report: one "KillExitVerify:" line per verified draw (program, frame, target, format, size,
// covered texels = texels the frame form's draw changed, differing texels, beyond tolerance,
// largest distance, first mismatching texels) and every 64 skipped draws a skip census line.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace Libs::Graphics::KillExitVerify {

struct Limits {
	uint32_t per_frame   = 2;
	uint32_t total       = 256;
	uint32_t per_program = 16;
};

// "<per frame>[:<total>[:<per program>]]" (decimal); a missing or bad field keeps its default.
[[nodiscard]] inline Limits ParseLimits(const char* text) {
	Limits limits;
	if (text == nullptr || *text == '\0') return limits;
	uint32_t*   fields[3] = {&limits.per_frame, &limits.total, &limits.per_program};
	const char* p         = text;
	for (auto* field: fields) {
		char*               end   = nullptr;
		const unsigned long value = std::strtoul(p, &end, 10);
		if (end != p && value <= 1000000ul) *field = static_cast<uint32_t>(value);
		if (end == nullptr || *end != ':') break;
		p = end + 1;
	}
	return limits;
}

// Which draws may still be verified (one caller thread: the command processor).
class Budget {
public:
	explicit Budget(Limits limits): m_limits(limits) {}
	// Counts and admits the draw of `program` in guest frame `frame`, or refuses it.
	[[nodiscard]] bool Take(int64_t frame, uint64_t program) {
		if (frame != m_frame) {
			m_frame      = frame;
			m_this_frame = 0;
		}
		if (m_total >= m_limits.total || m_this_frame >= m_limits.per_frame) return false;
		auto& n = m_programs[program];
		if (n >= m_limits.per_program) return false;
		n++;
		m_this_frame++;
		m_total++;
		return true;
	}
	[[nodiscard]] uint32_t Total() const { return m_total; }

private:
	Limits                       m_limits;
	int64_t                      m_frame      = -1;
	uint32_t                     m_this_frame = 0;
	uint32_t                     m_total      = 0;
	std::map<uint64_t, uint32_t> m_programs;
};

// How the bytes of one texel are compared.
enum class TexelKind : uint8_t {
	Bytes,      // each byte an unsigned step (unorm/snorm/uint/sint/sRGB colour)
	Half,       // 16-bit floats
	Float,      // 32-bit floats
	Ufloat11_10 // B10G11R11 packed unsigned floats
};

// The kind for a Vulkan format number (VkFormat); `bytes` = the texel size the caller knows.
[[nodiscard]] constexpr TexelKind KindOfVkFormat(uint32_t vk_format) {
	switch (vk_format) {
		case 76:  // R16_SFLOAT
		case 83:  // R16G16_SFLOAT
		case 90:  // R16G16B16_SFLOAT
		case 97:  // R16G16B16A16_SFLOAT
			return TexelKind::Half;
		case 100: // R32_SFLOAT
		case 103: // R32G32_SFLOAT
		case 106: // R32G32B32_SFLOAT
		case 109: // R32G32B32A32_SFLOAT
			return TexelKind::Float;
		case 122: // B10G11R11_UFLOAT_PACK32
			return TexelKind::Ufloat11_10;
		default: return TexelKind::Bytes;
	}
}

// Distance in units in the last place between two IEEE values of `bits` bits (sign-magnitude
// mapped to a monotonic integer line, so -0 and +0 are 0 apart and the distance crosses zero).
[[nodiscard]] constexpr uint64_t UlpDistance(uint64_t a, uint64_t b, uint32_t bits) {
	const uint64_t sign = uint64_t {1} << (bits - 1u);
	const uint64_t mag  = sign - 1u;
	const auto     line = [&](uint64_t v) -> int64_t {
		return (v & sign) != 0 ? -static_cast<int64_t>(v & mag) : static_cast<int64_t>(v & mag);
	};
	const int64_t d = line(a) - line(b);
	return static_cast<uint64_t>(d < 0 ? -d : d);
}

// The largest per-component distance between two texels of `bytes` bytes of `kind`.
[[nodiscard]] inline uint64_t TexelDistance(const uint8_t* a, const uint8_t* b, uint32_t bytes,
                                            TexelKind kind) {
	uint64_t worst = 0;
	switch (kind) {
		case TexelKind::Half:
			for (uint32_t i = 0; i + 2 <= bytes; i += 2) {
				uint16_t x = 0, y = 0;
				std::memcpy(&x, a + i, 2);
				std::memcpy(&y, b + i, 2);
				worst = std::max(worst, UlpDistance(x, y, 16));
			}
			return worst;
		case TexelKind::Float:
			for (uint32_t i = 0; i + 4 <= bytes; i += 4) {
				uint32_t x = 0, y = 0;
				std::memcpy(&x, a + i, 4);
				std::memcpy(&y, b + i, 4);
				worst = std::max(worst, UlpDistance(x, y, 32));
			}
			return worst;
		case TexelKind::Ufloat11_10:
			for (uint32_t i = 0; i + 4 <= bytes; i += 4) {
				uint32_t x = 0, y = 0;
				std::memcpy(&x, a + i, 4);
				std::memcpy(&y, b + i, 4);
				// Unsigned: the 11/11/10-bit fields are already monotonic.
				const uint32_t fx[3] = {x & 0x7ffu, (x >> 11u) & 0x7ffu, (x >> 22u) & 0x3ffu};
				const uint32_t fy[3] = {y & 0x7ffu, (y >> 11u) & 0x7ffu, (y >> 22u) & 0x3ffu};
				for (int c = 0; c < 3; c++) {
					worst = std::max<uint64_t>(worst, fx[c] > fy[c] ? fx[c] - fy[c] : fy[c] - fx[c]);
				}
			}
			return worst;
		case TexelKind::Bytes:
		default:
			for (uint32_t i = 0; i < bytes; i++) {
				worst = std::max<uint64_t>(worst, a[i] > b[i] ? a[i] - b[i] : b[i] - a[i]);
			}
			return worst;
	}
}

struct Mismatch {
	uint32_t                x = 0;
	uint32_t                y = 0;
	uint64_t                distance = 0;
	std::array<uint32_t, 4> frame {}; // the first 16 bytes of the frame form's texel
	std::array<uint32_t, 4> other {}; // ... of the other form's
};

struct Stats {
	uint64_t              texels           = 0;
	uint64_t              covered          = 0; // the frame form's draw changed it (A != S)
	uint64_t              differing        = 0; // A != B bitwise
	uint64_t              beyond_tolerance = 0; // differing by more than the tolerance
	uint64_t              max_distance     = 0;
	std::vector<Mismatch> first;                // the first `keep` texels beyond the tolerance

	[[nodiscard]] bool Pass() const { return beyond_tolerance == 0; }
};

// s = the target before the draw, a = after the frame form's draw, b = after the other form's;
// `pitch` bytes per row in all three, `bytes` per texel.
[[nodiscard]] inline Stats Compare(const uint8_t* s, const uint8_t* a, const uint8_t* b,
                                   uint32_t width, uint32_t height, uint64_t pitch,
                                   uint32_t bytes, TexelKind kind, uint64_t tolerance,
                                   uint32_t keep) {
	Stats st;
	if (bytes == 0 || width == 0 || height == 0) return st;
	for (uint32_t y = 0; y < height; y++) {
		const uint64_t row = uint64_t {y} * pitch;
		for (uint32_t x = 0; x < width; x++) {
			const uint64_t at = row + uint64_t {x} * bytes;
			st.texels++;
			if (s != nullptr && std::memcmp(s + at, a + at, bytes) != 0) st.covered++;
			if (std::memcmp(a + at, b + at, bytes) == 0) continue;
			st.differing++;
			const auto d    = TexelDistance(a + at, b + at, bytes, kind);
			st.max_distance = std::max(st.max_distance, d);
			if (d <= tolerance) continue;
			st.beyond_tolerance++;
			if (st.first.size() < keep) {
				Mismatch m;
				m.x        = x;
				m.y        = y;
				m.distance = d;
				std::memcpy(m.frame.data(), a + at, std::min<uint32_t>(bytes, 16));
				std::memcpy(m.other.data(), b + at, std::min<uint32_t>(bytes, 16));
				st.first.push_back(m);
			}
		}
	}
	return st;
}

// The report line of one verified target (no trailing newline).
[[nodiscard]] inline std::string ReportLine(uint64_t program, bool frame_rewritten, int64_t frame,
                                            uint32_t draw, uint32_t target, uint32_t vk_format,
                                            uint32_t width, uint32_t height, const Stats& st,
                                            uint64_t tolerance) {
	char head[320];
	std::snprintf(head, sizeof(head),
	              "KillExitVerify: PS %016llx frame form %s, frame %lld draw %u target %u vk %u "
	              "%ux%u: covered %llu of %llu, differing %llu, beyond tolerance %llu (tol %llu, "
	              "max %llu) %s",
	              static_cast<unsigned long long>(program),
	              frame_rewritten ? "rewritten" : "original", static_cast<long long>(frame), draw,
	              target, vk_format, width, height, static_cast<unsigned long long>(st.covered),
	              static_cast<unsigned long long>(st.texels),
	              static_cast<unsigned long long>(st.differing),
	              static_cast<unsigned long long>(st.beyond_tolerance),
	              static_cast<unsigned long long>(tolerance),
	              static_cast<unsigned long long>(st.max_distance),
	              st.Pass() ? (st.covered != 0 ? "PASS" : "VACUOUS") : "FAIL");
	std::string line = head;
	for (const auto& m: st.first) {
		char one[160];
		std::snprintf(one, sizeof(one), " | (%u,%u) d %llu frame %08x %08x other %08x %08x", m.x,
		              m.y, static_cast<unsigned long long>(m.distance), m.frame[0], m.frame[1],
		              m.other[0], m.other[1]);
		line += one;
	}
	return line;
}

// Why a candidate draw was not verified (census).
enum class Skip : uint8_t {
	Budget,
	NotPlain,      // mesh, indirect, GPU instance count, spliced segment, split or offloaded emit
	Clear,         // the rendering instance begins with a clear
	DepthWrite,    // depth or stencil writes (the alternate draw would change them)
	Occlusion,     // an occlusion query counts the draw
	SideEffects,   // the program writes memory
	Target,        // MSAA, layered, trimmed, block-compressed or depth colour target
	NoAlt,         // the alternate preparation gave no other program
	Bindings,      // the alternate program's bindings differ
	AltPipeline,   // the alternate pipeline is not built yet, or its layout differs
	Count
};
[[nodiscard]] constexpr const char* SkipName(Skip s) {
	switch (s) {
		case Skip::Budget: return "budget";
		case Skip::NotPlain: return "not-plain";
		case Skip::Clear: return "clear";
		case Skip::DepthWrite: return "depth-write";
		case Skip::Occlusion: return "occlusion";
		case Skip::SideEffects: return "side-effects";
		case Skip::Target: return "target";
		case Skip::NoAlt: return "no-alt";
		case Skip::Bindings: return "bindings";
		case Skip::AltPipeline: return "alt-pipeline";
		default: return "?";
	}
}

class SkipCensus {
public:
	// Counts one skip; returns the census line every `every` skips ("" otherwise).
	[[nodiscard]] std::string Note(Skip s, uint32_t every = 64) {
		m_counts[static_cast<size_t>(s)]++;
		if (++m_total % every != 0) return {};
		std::string line = "KillExitVerify: skipped " + std::to_string(m_total) + " draws:";
		for (size_t i = 0; i < m_counts.size(); i++) {
			if (m_counts[i] == 0) continue;
			line += " ";
			line += SkipName(static_cast<Skip>(i));
			line += " " + std::to_string(m_counts[i]);
		}
		return line;
	}
	[[nodiscard]] uint64_t Count(Skip s) const { return m_counts[static_cast<size_t>(s)]; }

private:
	std::array<uint64_t, static_cast<size_t>(Skip::Count)> m_counts {};
	uint64_t                                               m_total = 0;
};

} // namespace Libs::Graphics::KillExitVerify
