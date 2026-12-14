#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_OUTPUT_ADAPT_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_OUTPUT_ADAPT_H_

// psmetal: adapts a pixel shader's MSL [[color(n)]] outputs to match each bound Metal colour
// attachment's numeric class (Float / Uint / Sint), keyed purely on formats. On PS5 the hardware
// colour export format / CB target format decides how raw VGPR bits are written; Metal rejects
// any render pipeline whose fragment output numeric class differs from colorAttachments[i].pixelFormat,
// even when writeMask is 0.
//
// Default off: NPS5_PSM_ADAPT_OUTPUTS=1 enables it. When off, nothing runs and every MSL text,
// reflection, and cache key stays byte-identical.
//
// Header-only and Metal-free so unit tests (tests/psm/psm_output_adapt_test.cpp) exercise every
// format pair without a GPU.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace Libs::Graphics::Psm::OutputAdapt {

// Numeric class of a fragment output or Metal colour attachment (same ordering as Psm::OutputType).
enum class NumClass : uint8_t { None = 0, Float = 1, Uint = 2, Sint = 3 };

// Storage representation of a Metal colour attachment pixel format (drives conversion / bitcast).
enum class StorageKind : uint8_t {
	None,
	Float32,     // R32Float, RG32Float, RGBA32Float
	Float16,     // R16Float, RG16Float, RGBA16Float
	FloatPacked, // RG11B10Float, RGB9E5Float
	Unorm8,      // R8/RG8/RGBA8/BGRA8 Unorm/sRGB, A8Unorm
	Snorm8,      // R8/RG8/RGBA8 Snorm
	Unorm16,     // R16/RG16/RGBA16 Unorm
	Snorm16,     // R16/RG16/RGBA16 Snorm
	Unorm10A2,   // RGB10A2Unorm, BGR10A2Unorm
	FloatOther,  // B5G6R5, A1BGR5, ABGR4, BGR5A1, XR10, etc.
	Uint32,      // R32Uint, RG32Uint, RGBA32Uint
	Sint32,      // R32Sint, RG32Sint, RGBA32Sint
	Uint16,      // R16Uint, RG16Uint, RGBA16Uint
	Sint16,      // R16Sint, RG16Sint, RGBA16Sint
	Uint8,       // R8Uint, RG8Uint, RGBA8Uint
	Sint8,       // R8Sint, RG8Sint, RGBA8Sint
	Uint10A2,    // RGB10A2Uint
};

struct FormatClass {
	NumClass    num  = NumClass::None;
	StorageKind kind = StorageKind::None;
};

// Pure parser for NPS5_PSM_ADAPT_OUTPUTS (default off).
[[nodiscard]] inline bool AdaptOutputsOn(const char* word) {
	return word != nullptr && *word != 0 && std::strtoll(word, nullptr, 0) != 0;
}

[[nodiscard]] inline bool AdaptOutputsEnabled() {
	static const bool on = AdaptOutputsOn(std::getenv("NPS5_PSM_ADAPT_OUTPUTS"));
	return on;
}

// Classifies a MTLPixelFormat numeric value (values from <Metal/MTLPixelFormat.h>, matching psm_format.cpp).
[[nodiscard]] constexpr FormatClass ClassifyFormat(uint32_t pixel_format) {
	switch (pixel_format) {
		case 0: return {NumClass::None, StorageKind::None};
		// Unsigned integer formats
		case 13:  // R8Uint
		case 33:  // RG8Uint
		case 73:  // RGBA8Uint
			return {NumClass::Uint, StorageKind::Uint8};
		case 91:  // RGB10A2Uint
			return {NumClass::Uint, StorageKind::Uint10A2};
		case 23:  // R16Uint
		case 63:  // RG16Uint
		case 113: // RGBA16Uint
			return {NumClass::Uint, StorageKind::Uint16};
		case 53:  // R32Uint
		case 103: // RG32Uint
		case 123: // RGBA32Uint
			return {NumClass::Uint, StorageKind::Uint32};
		// Signed integer formats
		case 14:  // R8Sint
		case 34:  // RG8Sint
		case 74:  // RGBA8Sint
			return {NumClass::Sint, StorageKind::Sint8};
		case 24:  // R16Sint
		case 64:  // RG16Sint
		case 114: // RGBA16Sint
			return {NumClass::Sint, StorageKind::Sint16};
		case 54:  // R32Sint
		case 104: // RG32Sint
		case 124: // RGBA32Sint
			return {NumClass::Sint, StorageKind::Sint32};
		// Float / normalized formats
		case 55:  // R32Float
		case 105: // RG32Float
		case 125: // RGBA32Float
			return {NumClass::Float, StorageKind::Float32};
		case 25:  // R16Float
		case 65:  // RG16Float
		case 115: // RGBA16Float
			return {NumClass::Float, StorageKind::Float16};
		case 92:  // RG11B10Float
		case 93:  // RGB9E5Float
			return {NumClass::Float, StorageKind::FloatPacked};
		case 1:   // A8Unorm
		case 10:  // R8Unorm
		case 11:  // R8Unorm_sRGB
		case 30:  // RG8Unorm
		case 31:  // RG8Unorm_sRGB
		case 70:  // RGBA8Unorm
		case 71:  // RGBA8Unorm_sRGB
		case 80:  // BGRA8Unorm
		case 81:  // BGRA8Unorm_sRGB
			return {NumClass::Float, StorageKind::Unorm8};
		case 12:  // R8Snorm
		case 32:  // RG8Snorm
		case 72:  // RGBA8Snorm
			return {NumClass::Float, StorageKind::Snorm8};
		case 20:  // R16Unorm
		case 60:  // RG16Unorm
		case 110: // RGBA16Unorm
			return {NumClass::Float, StorageKind::Unorm16};
		case 22:  // R16Snorm
		case 62:  // RG16Snorm
		case 112: // RGBA16Snorm
			return {NumClass::Float, StorageKind::Snorm16};
		case 90:  // RGB10A2Unorm
		case 94:  // BGR10A2Unorm
			return {NumClass::Float, StorageKind::Unorm10A2};
		default:
			// Remaining non-zero colour formats (B5G6R5, A1BGR5, ABGR4, BGR5A1, XR10, etc.) take float outputs.
			return {NumClass::Float, StorageKind::FloatOther};
	}
}

// True when any colour slot has a non-empty fragment output whose numeric class differs from the
// bound attachment's numeric class (covers Float<->Uint, Float<->Sint, and Uint<->Sint).
template <typename OutputEnum>
[[nodiscard]] inline bool NeedsAdapt(const uint32_t (&color_formats)[8], const OutputEnum (&outputs)[8]) {
	for (uint32_t i = 0; i < 8; i++) {
		const auto src = static_cast<NumClass>(outputs[i]);
		if (color_formats[i] == 0 || src == NumClass::None) {
			continue;
		}
		const auto dst = ClassifyFormat(color_formats[i]).num;
		if (dst != NumClass::None && dst != src) {
			return true;
		}
	}
	return false;
}

namespace detail {

struct ScalarInfo {
	NumClass num   = NumClass::None;
	uint8_t  bits  = 0; // 8, 16, 32
	uint8_t  width = 0; // 1..4
};

inline bool IsWordChar(char c) {
	return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
}

inline ScalarInfo ParseMslType(std::string_view type) {
	struct Base {
		const char* prefix;
		NumClass    num;
		uint8_t     bits;
	};
	static constexpr Base kBases[] = {
	    {"float", NumClass::Float, 32},  {"half", NumClass::Float, 16},
	    {"uint", NumClass::Uint, 32},    {"ushort", NumClass::Uint, 16},
	    {"uchar", NumClass::Uint, 8},    {"int", NumClass::Sint, 32},
	    {"short", NumClass::Sint, 16},   {"char", NumClass::Sint, 8},
	};
	for (const auto& b: kBases) {
		const std::string_view p(b.prefix);
		if (!type.starts_with(p)) {
			continue;
		}
		if (type.size() == p.size()) {
			return {b.num, b.bits, 1};
		}
		if (type.size() == p.size() + 1 && type.back() >= '2' && type.back() <= '4') {
			return {b.num, b.bits, static_cast<uint8_t>(type.back() - '0')};
		}
	}
	return {};
}

inline std::string VecType(const char* scalar, uint8_t width) {
	return width <= 1 ? std::string(scalar) : std::string(scalar) + static_cast<char>('0' + width);
}

inline std::string CompSuffix(uint8_t width, uint8_t c) {
	return width <= 1 ? std::string() : std::string(".") + "xyzw"[c];
}

// Target MSL member type for a mismatched colour output.
inline std::string TargetType(ScalarInfo src, NumClass dst_num) {
	if (dst_num == NumClass::Float) {
		return VecType("float", src.width);
	}
	if ((src.num == NumClass::Uint || src.num == NumClass::Sint) && src.bits == 16) {
		// Preserve 16-bit width on sign flip; Metal forbids 8-bit char/uchar on [[color(n)]].
		return VecType(dst_num == NumClass::Uint ? "ushort" : "short", src.width);
	}
	return VecType(dst_num == NumClass::Uint ? "uint" : "int", src.width);
}

struct HelperFlags {
	bool u_f      = false;
	bool s_f      = false;
	bool u_unorm8 = false;
	bool s_snorm8 = false;
	bool u_unorm16 = false;
	bool s_snorm16 = false;
	bool u_u10    = false;
	bool u_u2     = false;
	bool f_u16    = false;
	bool f_s16    = false;
	bool f_u8     = false;
	bool f_s8     = false;
	bool f_u10    = false;
	bool f_u2     = false;
};

// Generates the conversion expression for one member `expr` (e.g. `src.out_mrt_0`).
inline std::string ConvertExpr(const std::string& expr, ScalarInfo src, FormatClass dst, HelperFlags& h) {
	const auto dst_type = TargetType(src, dst.num);
	const auto map_comp = [&](const char* fn, const char* alpha_fn = nullptr) {
		if (src.width == 1) {
			return std::string(fn) + "(" + expr + ")";
		}
		std::string out = dst_type + "(";
		for (uint8_t c = 0; c < src.width; c++) {
			if (c != 0) {
				out += ", ";
			}
			const char* f = (c == 3 && alpha_fn != nullptr) ? alpha_fn : fn;
			out += std::string(f) + "(" + expr + CompSuffix(src.width, c) + ")";
		}
		out += ")";
		return out;
	};
	// 1. Uint <-> Sint: exact bit reinterpretation at the source's scalar width.
	if ((src.num == NumClass::Uint && dst.num == NumClass::Sint) ||
	    (src.num == NumClass::Sint && dst.num == NumClass::Uint)) {
		if (src.bits == 8) {
			const auto raw = VecType(dst.num == NumClass::Uint ? "uchar" : "char", src.width);
			return dst_type + "(as_type<" + raw + ">(" + expr + "))";
		}
		return "as_type<" + dst_type + ">(" + expr + ")";
	}
	// 2. Uint / Sint -> Float / Normalized.
	if (dst.num == NumClass::Float) {
		if (src.bits == 16 && (dst.kind == StorageKind::Float16 || dst.kind == StorageKind::FloatPacked ||
		                       dst.kind == StorageKind::FloatOther)) {
			return dst_type + "(as_type<" + VecType("half", src.width) + ">(" + expr + "))";
		}
		const std::string as_u32 = src.bits == 32 && src.num == NumClass::Uint
		                               ? expr
		                               : src.bits == 32
		                                     ? ("as_type<" + VecType("uint", src.width) + ">(" + expr + ")")
		                                     : (VecType("uint", src.width) + "(" + expr + ")");
		if (dst.kind == StorageKind::Float32) {
			return "as_type<" + dst_type + ">(" + as_u32 + ")";
		}
		if (dst.kind == StorageKind::Unorm8) {
			h.u_unorm8 = true;
			if (src.width == 1) return "psm_adapt_u_unorm8(" + as_u32 + ")";
			std::string out = dst_type + "(";
			for (uint8_t c = 0; c < src.width; c++) {
				if (c != 0) out += ", ";
				out += "psm_adapt_u_unorm8(" + as_u32 + CompSuffix(src.width, c) + ")";
			}
			return out + ")";
		}
		if (dst.kind == StorageKind::Snorm8) {
			h.s_snorm8 = true;
			if (src.width == 1) return "psm_adapt_u_snorm8(" + as_u32 + ")";
			std::string out = dst_type + "(";
			for (uint8_t c = 0; c < src.width; c++) {
				if (c != 0) out += ", ";
				out += "psm_adapt_u_snorm8(" + as_u32 + CompSuffix(src.width, c) + ")";
			}
			return out + ")";
		}
		if (dst.kind == StorageKind::Unorm16) {
			h.u_unorm16 = true;
			if (src.width == 1) return "psm_adapt_u_unorm16(" + as_u32 + ")";
			std::string out = dst_type + "(";
			for (uint8_t c = 0; c < src.width; c++) {
				if (c != 0) out += ", ";
				out += "psm_adapt_u_unorm16(" + as_u32 + CompSuffix(src.width, c) + ")";
			}
			return out + ")";
		}
		if (dst.kind == StorageKind::Snorm16) {
			h.s_snorm16 = true;
			if (src.width == 1) return "psm_adapt_u_snorm16(" + as_u32 + ")";
			std::string out = dst_type + "(";
			for (uint8_t c = 0; c < src.width; c++) {
				if (c != 0) out += ", ";
				out += "psm_adapt_u_snorm16(" + as_u32 + CompSuffix(src.width, c) + ")";
			}
			return out + ")";
		}
		if (dst.kind == StorageKind::Unorm10A2) {
			h.u_u10 = true;
			if (src.width == 4) h.u_u2 = true;
			if (src.width == 1) return "psm_adapt_u_unorm10(" + as_u32 + ")";
			std::string out = dst_type + "(";
			for (uint8_t c = 0; c < src.width; c++) {
				if (c != 0) out += ", ";
				out += std::string(c == 3 ? "psm_adapt_u_unorm2(" : "psm_adapt_u_unorm10(") + as_u32 + CompSuffix(src.width, c) + ")";
			}
			return out + ")";
		}
		// Float16, FloatPacked (RG11B10Float, RGB9E5Float), FloatOther:
		// Reinterpret 32-bit IEEE float bits when upper 16 bits are active, else 16-bit half bits.
		if (src.num == NumClass::Sint && src.bits == 32) {
			h.s_f = true;
			return map_comp("psm_adapt_s_f");
		}
		h.u_f = true;
		if (src.width == 1) return "psm_adapt_u_f(" + as_u32 + ")";
		std::string out = dst_type + "(";
		for (uint8_t c = 0; c < src.width; c++) {
			if (c != 0) out += ", ";
			out += "psm_adapt_u_f(" + as_u32 + CompSuffix(src.width, c) + ")";
		}
		return out + ")";
	}
	// 3. Float (floatN / halfN) -> Uint / Sint.
	const std::string as_f32 = src.bits == 32 ? expr : (VecType("float", src.width) + "(" + expr + ")");
	if (dst.kind == StorageKind::Uint32 || dst.kind == StorageKind::Sint32) {
		return "as_type<" + dst_type + ">(" + as_f32 + ")";
	}
	if (dst.kind == StorageKind::Uint16) {
		if (src.bits == 16) {
			return dst_type + "(as_type<" + VecType("ushort", src.width) + ">(" + expr + "))";
		}
		h.f_u16 = true;
		return map_comp("psm_adapt_f_u16");
	}
	if (dst.kind == StorageKind::Sint16) {
		if (src.bits == 16) {
			return dst_type + "(as_type<" + VecType("short", src.width) + ">(" + expr + "))";
		}
		h.f_s16 = true;
		return map_comp("psm_adapt_f_s16");
	}
	if (dst.kind == StorageKind::Uint8) {
		h.f_u8 = true;
		if (src.width == 1) return "psm_adapt_f_u8(" + as_f32 + ")";
		std::string out = dst_type + "(";
		for (uint8_t c = 0; c < src.width; c++) {
			if (c != 0) out += ", ";
			out += "psm_adapt_f_u8(" + as_f32 + CompSuffix(src.width, c) + ")";
		}
		return out + ")";
	}
	if (dst.kind == StorageKind::Sint8) {
		h.f_s8 = true;
		if (src.width == 1) return "psm_adapt_f_s8(" + as_f32 + ")";
		std::string out = dst_type + "(";
		for (uint8_t c = 0; c < src.width; c++) {
			if (c != 0) out += ", ";
			out += "psm_adapt_f_s8(" + as_f32 + CompSuffix(src.width, c) + ")";
		}
		return out + ")";
	}
	if (dst.kind == StorageKind::Uint10A2) {
		h.f_u10 = true;
		if (src.width == 4) h.f_u2 = true;
		if (src.width == 1) return "psm_adapt_f_u10(" + as_f32 + ")";
		std::string out = dst_type + "(";
		for (uint8_t c = 0; c < src.width; c++) {
			if (c != 0) out += ", ";
			out += std::string(c == 3 ? "psm_adapt_f_u2(" : "psm_adapt_f_u10(") + as_f32 + CompSuffix(src.width, c) + ")";
		}
		return out + ")";
	}
	return "as_type<" + dst_type + ">(" + as_f32 + ")";
}

inline std::string EmitHelpers(const HelperFlags& h) {
	std::string out;
	if (h.u_f) {
		out += "static inline float psm_adapt_u_f(uint u)\n"
		       "{\n    return (u & 0xffff0000u) != 0u ? as_type<float>(u) : float(as_type<half>(ushort(u)));\n}\n";
	}
	if (h.s_f) {
		out += "static inline float psm_adapt_s_f(int s)\n"
		       "{\n    uint u = as_type<uint>(s);\n"
		       "    return ((u & 0xffff0000u) != 0u && (u & 0xffff0000u) != 0xffff0000u) ? as_type<float>(u) : float(as_type<half>(ushort(u)));\n}\n";
	}
	if (h.u_unorm8) {
		out += "static inline float psm_adapt_u_unorm8(uint u)\n"
		       "{\n    return (u & 0xffff0000u) != 0u ? as_type<float>(u) : float(u & 0xffu) * (1.0f / 255.0f);\n}\n";
	}
	if (h.s_snorm8) {
		out += "static inline float psm_adapt_u_snorm8(uint u)\n"
		       "{\n    return ((u & 0xffff0000u) != 0u && (u & 0xffff0000u) != 0xffff0000u) ? as_type<float>(u) : clamp(float(char(u)) * (1.0f / 127.0f), -1.0f, 1.0f);\n}\n";
	}
	if (h.u_unorm16) {
		out += "static inline float psm_adapt_u_unorm16(uint u)\n"
		       "{\n    return (u & 0xffff0000u) != 0u ? as_type<float>(u) : float(u & 0xffffu) * (1.0f / 65535.0f);\n}\n";
	}
	if (h.s_snorm16) {
		out += "static inline float psm_adapt_u_snorm16(uint u)\n"
		       "{\n    return ((u & 0xffff0000u) != 0u && (u & 0xffff0000u) != 0xffff0000u) ? as_type<float>(u) : clamp(float(short(u)) * (1.0f / 32767.0f), -1.0f, 1.0f);\n}\n";
	}
	if (h.u_u10) {
		out += "static inline float psm_adapt_u_unorm10(uint u)\n"
		       "{\n    return (u & 0xffff0000u) != 0u ? as_type<float>(u) : float(u & 0x3ffu) * (1.0f / 1023.0f);\n}\n";
	}
	if (h.u_u2) {
		out += "static inline float psm_adapt_u_unorm2(uint u)\n"
		       "{\n    return (u & 0xffff0000u) != 0u ? as_type<float>(u) : float(u & 0x3u) * (1.0f / 3.0f);\n}\n";
	}
	if (h.f_u16) {
		out += "static inline uint psm_adapt_f_u16(float f)\n"
		       "{\n    uint u = as_type<uint>(f);\n"
		       "    return (u & 0xffff0000u) == 0u ? u : uint(as_type<ushort>(half(f)));\n}\n";
	}
	if (h.f_s16) {
		out += "static inline int psm_adapt_f_s16(float f)\n"
		       "{\n    uint u = as_type<uint>(f);\n"
		       "    return ((u & 0xffff0000u) == 0u || (u & 0xffff0000u) == 0xffff0000u) ? int(short(u)) : int(as_type<short>(half(f)));\n}\n";
	}
	if (h.f_u8) {
		out += "static inline uint psm_adapt_f_u8(float f)\n"
		       "{\n    uint u = as_type<uint>(f);\n"
		       "    return (u & 0xffffff00u) == 0u ? u : uint(clamp(f, 0.0f, 255.0f));\n}\n";
	}
	if (h.f_s8) {
		out += "static inline int psm_adapt_f_s8(float f)\n"
		       "{\n    uint u = as_type<uint>(f);\n"
		       "    return ((u & 0xffffff00u) == 0u || (u & 0xffffff00u) == 0xffffff00u) ? int(char(u)) : int(clamp(f, -128.0f, 127.0f));\n}\n";
	}
	if (h.f_u10) {
		out += "static inline uint psm_adapt_f_u10(float f)\n"
		       "{\n    uint u = as_type<uint>(f);\n"
		       "    return (u & 0xfffffc00u) == 0u ? u : uint(clamp(f, 0.0f, 1023.0f));\n}\n";
	}
	if (h.f_u2) {
		out += "static inline uint psm_adapt_f_u2(float f)\n"
		       "{\n    uint u = as_type<uint>(f);\n"
		       "    return (u & 0xfffffffcu) == 0u ? u : uint(clamp(f, 0.0f, 3.0f));\n}\n";
	}
	if (!out.empty()) {
		out += "\n";
	}
	return out;
}

struct OutMember {
	std::string type;
	std::string name;
	std::string attrs; // verbatim "[[...]]" (empty if none)
	int         color_slot = -1;
	ScalarInfo  scalar;
};

// Parses `struct main0_out\n{\n ... \n};` and returns its span [struct_begin, struct_end).
inline bool ParseMain0Out(const std::string& msl, std::vector<OutMember>& members, size_t& struct_begin, size_t& struct_end) {
	static constexpr std::string_view kHead = "struct main0_out\n{\n";
	struct_begin = msl.find(kHead);
	if (struct_begin == std::string::npos) {
		return false;
	}
	const auto close = msl.find("};", struct_begin + kHead.size());
	if (close == std::string::npos) {
		return false;
	}
	struct_end = close + 2;
	size_t at  = struct_begin + kHead.size();
	while (at < close) {
		const auto nl   = msl.find('\n', at);
		const auto stop = nl != std::string::npos && nl < close ? nl : close;
		std::string_view line(msl.data() + at, stop - at);
		at = stop + 1;
		while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) line.remove_prefix(1);
		while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r')) line.remove_suffix(1);
		if (line.empty()) {
			continue;
		}
		if (line.back() != ';') {
			return false;
		}
		line.remove_suffix(1);
		while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.remove_suffix(1);
		std::string attrs;
		if (const auto attr_at = line.find("[["); attr_at != std::string_view::npos) {
			attrs = std::string(line.substr(attr_at));
			line  = line.substr(0, attr_at);
			while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.remove_suffix(1);
		}
		const auto sp = line.find_last_of(" \t");
		if (sp == std::string_view::npos) {
			return false;
		}
		const auto type = line.substr(0, sp);
		const auto name = line.substr(sp + 1);
		if (type.empty() || name.empty() || name.find('[') != std::string_view::npos) {
			return false; // array members not supported
		}
		OutMember m;
		m.type   = std::string(type);
		m.name   = std::string(name);
		m.attrs  = std::move(attrs);
		m.scalar = ParseMslType(type);
		if (const auto c_at = m.attrs.find("color("); c_at != std::string::npos) {
			char*      end  = nullptr;
			const auto slot = std::strtoul(m.attrs.c_str() + c_at + 6, &end, 10);
			if (end != m.attrs.c_str() + c_at + 6 && *end == ')' && slot < 8) {
				m.color_slot = static_cast<int>(slot);
			}
		}
		members.push_back(std::move(m));
	}
	return !members.empty();
}

// Finds the body [body_begin, body_end) of `fragment main0_out main0(...)` (inside outer `{` .. `}`).
inline bool FindFragmentBody(const std::string& msl, size_t from, size_t& entry_pos, size_t& body_begin, size_t& body_end) {
	static constexpr std::string_view kEntry = "fragment main0_out main0(";
	entry_pos = msl.find(kEntry, from);
	if (entry_pos == std::string::npos || msl.find(kEntry, entry_pos + 1) != std::string::npos) {
		return false;
	}
	const auto open = msl.find(")\n{\n", entry_pos + kEntry.size());
	if (open == std::string::npos) {
		return false;
	}
	body_begin = open + 4;
	int depth  = 1;
	for (size_t i = body_begin; i < msl.size(); i++) {
		if (msl[i] == '{') {
			depth++;
		} else if (msl[i] == '}') {
			if (--depth == 0) {
				body_end = i;
				return true;
			}
		}
	}
	return false;
}

inline bool WordAppears(const std::string& text, size_t from, size_t to, std::string_view word) {
	for (size_t at = from; (at = text.find(word, at)) != std::string::npos && at + word.size() <= to; at += word.size()) {
		const bool left  = at == 0 || !IsWordChar(text[at - 1]);
		const bool right = at + word.size() >= text.size() || !IsWordChar(text[at + word.size()]);
		if (left && right) {
			return true;
		}
	}
	return false;
}

inline void ReplaceWord(std::string& text, std::string_view from, std::string_view to) {
	for (size_t at = 0; (at = text.find(from, at)) != std::string::npos;) {
		const bool left  = at == 0 || !IsWordChar(text[at - 1]);
		const bool right = at + from.size() >= text.size() || !IsWordChar(text[at + from.size()]);
		if (left && right) {
			text.replace(at, from.size(), to);
			at += to.size();
		} else {
			at += from.size();
		}
	}
}

// Rewrites every `return <expr>;` statement in a fragment body to `return psm_adapt_out(<expr>);`.
inline bool WrapReturns(std::string& body) {
	size_t count = 0;
	for (size_t at = 0; (at = body.find("return", at)) != std::string::npos;) {
		const bool left  = at == 0 || !IsWordChar(body[at - 1]);
		const bool right = at + 6 < body.size() && (body[at + 6] == ' ' || body[at + 6] == '\t');
		if (!left || !right) {
			at += 6;
			continue;
		}
		size_t expr_start = at + 6;
		while (expr_start < body.size() && (body[expr_start] == ' ' || body[expr_start] == '\t')) {
			expr_start++;
		}
		const auto semi = body.find(';', expr_start);
		if (semi == std::string::npos || semi == expr_start) {
			return false;
		}
		const std::string expr = body.substr(expr_start, semi - expr_start);
		const std::string rep  = "psm_adapt_out(" + expr + ")";
		body.replace(expr_start, semi - expr_start, rep);
		at = expr_start + rep.size() + 1;
		count++;
	}
	return count > 0;
}

} // namespace detail

// Rewrites a SPIRV-Cross pixel shader's MSL text so every [[color(n)]] output matches the numeric
// class of color_formats[n] (MTLPixelFormat; 0 = unbound, left alone).
// Returns true iff at least one colour output was adapted; on false, `pixel` is left untouched.
[[nodiscard]] inline bool MslAdaptOutputs(std::string& pixel, const uint32_t (&color_formats)[8]) {
	if (pixel.find("psm_raw_out") != std::string::npos || pixel.find("psm_adapt_out") != std::string::npos) {
		return false; // already adapted
	}
	std::vector<detail::OutMember> members;
	size_t                         struct_begin = 0, struct_end = 0;
	if (!detail::ParseMain0Out(pixel, members, struct_begin, struct_end)) {
		return false;
	}
	bool any = false;
	for (const auto& m: members) {
		if (m.color_slot < 0 || color_formats[m.color_slot] == 0) {
			continue;
		}
		const auto dst = ClassifyFormat(color_formats[m.color_slot]);
		if (dst.num == NumClass::None) {
			continue;
		}
		if (m.scalar.num == NumClass::None) {
			return false; // unrecognised colour output type
		}
		if (m.scalar.num != dst.num) {
			any = true;
		}
	}
	if (!any) {
		return false; // all outputs already compatible: byte-identical no-op
	}
	size_t entry_pos = 0, body_begin = 0, body_end = 0;
	if (!detail::FindFragmentBody(pixel, struct_end, entry_pos, body_begin, body_end)) {
		return false;
	}
	// Bail safely if a helper function between `struct main0_out` and `main0` references `main0_out`.
	if (detail::WordAppears(pixel, struct_end, entry_pos, "main0_out")) {
		return false;
	}
	std::string body = pixel.substr(body_begin, body_end - body_begin);
	detail::ReplaceWord(body, "main0_out", "psm_raw_out");
	if (!detail::WrapReturns(body)) {
		return false;
	}

	detail::HelperFlags helpers;
	std::string         raw_struct = "struct psm_raw_out\n{\n";
	std::string         out_struct = "struct main0_out\n{\n";
	std::string         adapter    = "static inline main0_out psm_adapt_out(psm_raw_out src)\n{\n    main0_out dst = {};\n";
	for (const auto& m: members) {
		raw_struct += "    " + m.type + " " + m.name + ";\n";
		const bool adapt = m.color_slot >= 0 && color_formats[m.color_slot] != 0 &&
		                   ClassifyFormat(color_formats[m.color_slot]).num != NumClass::None &&
		                   m.scalar.num != ClassifyFormat(color_formats[m.color_slot]).num;
		if (adapt) {
			const auto dst = ClassifyFormat(color_formats[m.color_slot]);
			out_struct += "    " + detail::TargetType(m.scalar, dst.num) + " " + m.name;
			if (!m.attrs.empty()) {
				out_struct += " " + m.attrs;
			}
			out_struct += ";\n";
			adapter += "    dst." + m.name + " = " + detail::ConvertExpr("src." + m.name, m.scalar, dst, helpers) + ";\n";
		} else {
			out_struct += "    " + m.type + " " + m.name;
			if (!m.attrs.empty()) {
				out_struct += " " + m.attrs;
			}
			out_struct += ";\n";
			adapter += "    dst." + m.name + " = src." + m.name + ";\n";
		}
	}
	raw_struct += "};\n\n";
	out_struct += "};\n\n";
	adapter += "    return dst;\n}";

	const std::string replacement = detail::EmitHelpers(helpers) + raw_struct + out_struct + adapter;
	std::string       out         = pixel;
	out.replace(body_begin, body_end - body_begin, body);
	out.replace(struct_begin, struct_end - struct_begin, replacement);
	pixel = std::move(out);
	return true;
}

} // namespace Libs::Graphics::Psm::OutputAdapt

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_OUTPUT_ADAPT_H_
