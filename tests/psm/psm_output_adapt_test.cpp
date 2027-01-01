// Synthetic unit tests for psm_output_adapt.h (no GPU required).

#include "graphics/psm/psm_output_adapt.h"
#include "psm_test.h"

#include <string>

using namespace Libs::Graphics::Psm::OutputAdapt;

namespace {

constexpr uint32_t kR8Unorm      = 10;
constexpr uint32_t kR8Snorm      = 12;
constexpr uint32_t kR8Uint       = 13;
constexpr uint32_t kR8Sint       = 14;
constexpr uint32_t kR16Unorm     = 20;
constexpr uint32_t kR16Snorm     = 22;
constexpr uint32_t kR16Uint      = 23;
constexpr uint32_t kR16Sint      = 24;
constexpr uint32_t kR16Float     = 25;
constexpr uint32_t kR32Uint      = 53;
constexpr uint32_t kR32Sint      = 54;
constexpr uint32_t kR32Float     = 55;
constexpr uint32_t kRG16Uint     = 63;
constexpr uint32_t kRG16Sint     = 64;
constexpr uint32_t kRGBA8Unorm   = 70;
constexpr uint32_t kRGBA8Srgb    = 71;
constexpr uint32_t kRGBA8Snorm   = 72;
constexpr uint32_t kRGBA8Uint    = 73;
constexpr uint32_t kRGBA8Sint    = 74;
constexpr uint32_t kRGB10A2Unorm = 90;
constexpr uint32_t kRGB10A2Uint  = 91;
constexpr uint32_t kRG11B10Float = 92;
constexpr uint32_t kRGB9E5Float  = 93;
constexpr uint32_t kRG32Uint     = 103;
constexpr uint32_t kRG32Sint     = 104;
constexpr uint32_t kRGBA16Unorm  = 110;
constexpr uint32_t kRGBA16Snorm  = 112;
constexpr uint32_t kRGBA16Float  = 115;
constexpr uint32_t kRGBA32Uint   = 123;
constexpr uint32_t kRGBA32Float  = 125;

const std::string kHead = "#include <metal_stdlib>\nusing namespace metal;\n\n";

} // namespace

PSM_TEST(env_word_default_off) {
	PSM_CHECK(!AdaptOutputsOn(nullptr));
	PSM_CHECK(!AdaptOutputsOn(""));
	PSM_CHECK(!AdaptOutputsOn("0"));
	PSM_CHECK(AdaptOutputsOn("1"));
	PSM_CHECK(AdaptOutputsOn("2"));
}

PSM_TEST(classify_formats) {
	PSM_CHECK(ClassifyFormat(0).num == NumClass::None);
	PSM_CHECK(ClassifyFormat(kRG11B10Float).num == NumClass::Float);
	PSM_CHECK(ClassifyFormat(kRG11B10Float).kind == StorageKind::FloatPacked);
	PSM_CHECK(ClassifyFormat(kRGB9E5Float).kind == StorageKind::FloatPacked);
	PSM_CHECK(ClassifyFormat(kR32Float).kind == StorageKind::Float32);
	PSM_CHECK(ClassifyFormat(kRGBA32Float).kind == StorageKind::Float32);
	PSM_CHECK(ClassifyFormat(kR16Float).kind == StorageKind::Float16);
	PSM_CHECK(ClassifyFormat(kRGBA16Float).kind == StorageKind::Float16);
	PSM_CHECK(ClassifyFormat(kRGBA8Unorm).kind == StorageKind::Unorm8);
	PSM_CHECK(ClassifyFormat(kRGBA8Srgb).kind == StorageKind::Unorm8);
	PSM_CHECK(ClassifyFormat(kRGBA8Snorm).kind == StorageKind::Snorm8);
	PSM_CHECK(ClassifyFormat(kRGBA16Unorm).kind == StorageKind::Unorm16);
	PSM_CHECK(ClassifyFormat(kRGBA16Snorm).kind == StorageKind::Snorm16);
	PSM_CHECK(ClassifyFormat(kRGB10A2Unorm).kind == StorageKind::Unorm10A2);
	PSM_CHECK(ClassifyFormat(kRG16Uint).num == NumClass::Uint);
	PSM_CHECK(ClassifyFormat(kRG16Uint).kind == StorageKind::Uint16);
	PSM_CHECK(ClassifyFormat(kRG16Sint).num == NumClass::Sint);
	PSM_CHECK(ClassifyFormat(kRG16Sint).kind == StorageKind::Sint16);
	PSM_CHECK(ClassifyFormat(kRG32Uint).num == NumClass::Uint);
	PSM_CHECK(ClassifyFormat(kRG32Uint).kind == StorageKind::Uint32);
	PSM_CHECK(ClassifyFormat(kRG32Sint).num == NumClass::Sint);
	PSM_CHECK(ClassifyFormat(kRG32Sint).kind == StorageKind::Sint32);
	PSM_CHECK(ClassifyFormat(kR8Uint).kind == StorageKind::Uint8);
	PSM_CHECK(ClassifyFormat(kR8Sint).kind == StorageKind::Sint8);
	PSM_CHECK(ClassifyFormat(kRGB10A2Uint).kind == StorageKind::Uint10A2);
}

PSM_TEST(needs_adapt_all_directions) {
	uint32_t formats[8] {kRG11B10Float, kRG16Uint, kRG32Sint};
	NumClass ok[8] {NumClass::Float, NumClass::Uint, NumClass::Sint};
	NumClass u_to_f[8] {NumClass::Uint, NumClass::Uint, NumClass::Sint};
	NumClass f_to_u[8] {NumClass::Float, NumClass::Float, NumClass::Sint};
	NumClass u_to_s[8] {NumClass::Float, NumClass::Uint, NumClass::Uint};
	NumClass unbound[8] {NumClass::None, NumClass::None, NumClass::None, NumClass::Uint};
	PSM_CHECK(!NeedsAdapt(formats, ok));
	PSM_CHECK(NeedsAdapt(formats, u_to_f));
	PSM_CHECK(NeedsAdapt(formats, f_to_u));
	PSM_CHECK(NeedsAdapt(formats, u_to_s));
	PSM_CHECK(!NeedsAdapt(formats, unbound));
}

PSM_TEST(noop_when_compatible_is_byte_identical) {
	const std::string src = kHead +
	                        "struct main0_out\n{\n    float4 out_c0 [[color(0)]];\n    uint4 out_c1 [[color(1)]];\n};\n\n"
	                        "fragment main0_out main0()\n{\n    main0_out out = {};\n    out.out_c0 = float4(1.0);\n"
	                        "    out.out_c1 = uint4(7u);\n    return out;\n}\n";
	std::string text = src;
	uint32_t    fmts[8] {kRG11B10Float, kRG16Uint};
	PSM_CHECK(!MslAdaptOutputs(text, fmts));
	PSM_CHECK(text == src);
}

PSM_TEST(uint4_to_rg11b10float) {
	std::string msl = kHead +
	                  "struct main0_out\n{\n    uint4 out_var_SV_Target0 [[color(0)]];\n};\n\n"
	                  "fragment main0_out main0()\n{\n    main0_out out = {};\n"
	                  "    out.out_var_SV_Target0 = uint4(0x3f800000u, 0x3f000000u, 0x3c00u, 0u);\n"
	                  "    return out;\n}\n";
	uint32_t fmts[8] {kRG11B10Float};
	PSM_CHECK(MslAdaptOutputs(msl, fmts));
	PSM_CHECK(msl.find("struct psm_raw_out\n{\n    uint4 out_var_SV_Target0;\n};") != std::string::npos);
	PSM_CHECK(msl.find("struct main0_out\n{\n    float4 out_var_SV_Target0 [[color(0)]];\n};") != std::string::npos);
	PSM_CHECK(msl.find("psm_adapt_u_f(") != std::string::npos);
	PSM_CHECK(msl.find("psm_raw_out out = {};") != std::string::npos);
	PSM_CHECK(msl.find("return psm_adapt_out(out);") != std::string::npos);
	// Idempotent: second call must refuse already-adapted text.
	const std::string once = msl;
	PSM_CHECK(!MslAdaptOutputs(msl, fmts));
	PSM_CHECK(msl == once);
}

PSM_TEST(float4_to_rg16uint_and_rg32uint) {
	std::string msl = kHead +
	                  "struct main0_out\n{\n"
	                  "    float4 c0 [[color(0)]];\n"
	                  "    float4 c1 [[color(1)]];\n"
	                  "    float4 c2 [[color(2)]];\n"
	                  "    float gl_FragDepth [[depth(any)]];\n"
	                  "};\n\n"
	                  "[[ early_fragment_tests ]] fragment main0_out main0(float4 p [[position]])\n{\n"
	                  "    main0_out out = {};\n"
	                  "    out.c0 = float4(1.0);\n"
	                  "    out.c1 = float4(0.5, 2.0, 0.0, 1.0);\n"
	                  "    out.c2 = float4(1.0, 2.0, 3.0, 4.0);\n"
	                  "    out.gl_FragDepth = 0.25;\n"
	                  "    if (p.x < 0.0)\n    {\n        discard_fragment();\n        return out;\n    }\n"
	                  "    return out;\n}\n";
	uint32_t fmts[8] {kRG11B10Float, kRG16Uint, kRG32Uint};
	PSM_CHECK(MslAdaptOutputs(msl, fmts));
	// c0 stays float4, c1 & c2 become uint4, depth preserved.
	PSM_CHECK(msl.find("    float4 c0 [[color(0)]];") != std::string::npos);
	PSM_CHECK(msl.find("    uint4 c1 [[color(1)]];") != std::string::npos);
	PSM_CHECK(msl.find("    uint4 c2 [[color(2)]];") != std::string::npos);
	PSM_CHECK(msl.find("    float gl_FragDepth [[depth(any)]];") != std::string::npos);
	PSM_CHECK(msl.find("dst.c0 = src.c0;") != std::string::npos);
	PSM_CHECK(msl.find("psm_adapt_f_u16(src.c1.x)") != std::string::npos);
	PSM_CHECK(msl.find("dst.c2 = as_type<uint4>(src.c2);") != std::string::npos);
	PSM_CHECK(msl.find("dst.gl_FragDepth = src.gl_FragDepth;") != std::string::npos);
	// Both returns wrapped.
	const auto first = msl.find("return psm_adapt_out(out);");
	PSM_CHECK(first != std::string::npos);
	PSM_CHECK(msl.find("return psm_adapt_out(out);", first + 1) != std::string::npos);
}

PSM_TEST(dual_source_and_sign_flip_and_normalized) {
	// Dual-source colour 0 + sign flip + unorm/snorm/10a2.
	std::string dual = kHead +
	                   "struct main0_out\n{\n"
	                   "    uint4 a [[color(0), index(0)]];\n"
	                   "    uint4 b [[color(0), index(1)]];\n"
	                   "};\n\n"
	                   "fragment main0_out main0()\n{\n    main0_out out = {};\n    return out;\n}\n";
	uint32_t f_dual[8] {kRGBA8Unorm};
	PSM_CHECK(MslAdaptOutputs(dual, f_dual));
	PSM_CHECK(dual.find("float4 a [[color(0), index(0)]];") != std::string::npos);
	PSM_CHECK(dual.find("float4 b [[color(0), index(1)]];") != std::string::npos);
	PSM_CHECK(dual.find("psm_adapt_u_unorm8(") != std::string::npos);

	std::string sign = kHead +
	                   "struct main0_out\n{\n"
	                   "    uint4 u [[color(0)]];\n"
	                   "    int4 s [[color(1)]];\n"
	                   "    half4 h [[color(2)]];\n"
	                   "    float2 f2 [[color(3)]];\n"
	                   "    uint sc [[color(4)]];\n"
	                   "};\n\n"
	                   "fragment main0_out main0()\n{\n    main0_out out = {};\n    return out;\n}\n";
	uint32_t f_sign[8] {kRG16Sint, kRGBA32Uint, kR16Uint, kR8Sint, kRGB10A2Unorm};
	PSM_CHECK(MslAdaptOutputs(sign, f_sign));
	PSM_CHECK(sign.find("int4 u [[color(0)]];") != std::string::npos);
	PSM_CHECK(sign.find("dst.u = as_type<int4>(src.u);") != std::string::npos);
	PSM_CHECK(sign.find("uint4 s [[color(1)]];") != std::string::npos);
	PSM_CHECK(sign.find("dst.s = as_type<uint4>(src.s);") != std::string::npos);
	PSM_CHECK(sign.find("uint4 h [[color(2)]];") != std::string::npos);
	PSM_CHECK(sign.find("dst.h = uint4(as_type<ushort4>(src.h));") != std::string::npos);
	PSM_CHECK(sign.find("int2 f2 [[color(3)]];") != std::string::npos);
	PSM_CHECK(sign.find("psm_adapt_f_s8(") != std::string::npos);
	PSM_CHECK(sign.find("float sc [[color(4)]];") != std::string::npos);
	PSM_CHECK(sign.find("psm_adapt_u_unorm10(") != std::string::npos);
}

PSM_TEST(unexpected_forms_are_left_untouched) {
	uint32_t fmts[8] {kRG11B10Float};
	const std::string cases[] = {
	    kHead + "fragment void main0()\n{\n}\n",
	    kHead + "fragment uint4 main0()\n{\n    return uint4(1u);\n}\n",
	    kHead + "struct main0_out\n{\n    uint4 c [[color(0)]];\n};\n"
	            "static void helper(thread main0_out& o) { o.c = uint4(0u); }\n"
	            "fragment main0_out main0()\n{\n    main0_out out = {};\n    helper(out);\n    return out;\n}\n",
	};
	for (const auto& orig: cases) {
		std::string text = orig;
		PSM_CHECK(!MslAdaptOutputs(text, fmts));
		PSM_CHECK(text == orig);
	}
}

PSM_TEST_MAIN()
