// psm-src: src/graphics/psm/psm_segptr.cpp
// psm-src: src/graphics/psm/psm_spirv.cpp
// psm-flags: -I/opt/homebrew/opt/spirv-cross/include -DXXH_INLINE_ALL
// psm-flags: /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-msl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-glsl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-core.a
// NPS5_PSM_DROP_DEPTH_EXPORT (psm_depth_export.h, ShaderFlagNoDepthExport): which draws take the variant, and that the variant's text
// has no depth export while the plain one keeps it. The converter alone: no GPU. A made-up pixel shader (glslc).
#include "graphics/psm/psm_depth_export.h"
#include "graphics/psm/psm_spirv.h"
#include "psm_test.h"

#include <cstdint>

using namespace Libs::Graphics::Psm;
using Libs::Graphics::ShaderType;
namespace DE = Libs::Graphics::Psm::DepthExport;

namespace {
// glslc -O: layout(location 0) in vec4 c; out vec4 o; o = c; gl_FragDepth = c.w * 0.5 (DepthReplacing)
static const uint32_t DepthFrag[] = {
	0x07230203u, 0x00010300u, 0x000d000bu, 0x00000016u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
	0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
	0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000bu, 0x0000000eu,
	0x00030010u, 0x00000004u, 0x00000007u, 0x00030010u, 0x00000004u, 0x0000000cu, 0x00040047u, 0x00000009u,
	0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000bu, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000eu,
	0x0000000bu, 0x00000016u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u,
	0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
	0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x00040020u, 0x0000000au,
	0x00000001u, 0x00000007u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u, 0x00040020u, 0x0000000du,
	0x00000003u, 0x00000006u, 0x0004003bu, 0x0000000du, 0x0000000eu, 0x00000003u, 0x00040015u, 0x0000000fu,
	0x00000020u, 0x00000000u, 0x0004002bu, 0x0000000fu, 0x00000010u, 0x00000003u, 0x00040020u, 0x00000011u,
	0x00000001u, 0x00000006u, 0x0004002bu, 0x00000006u, 0x00000014u, 0x3f000000u, 0x00050036u, 0x00000002u,
	0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du, 0x00000007u, 0x0000000cu,
	0x0000000bu, 0x0003003eu, 0x00000009u, 0x0000000cu, 0x00050041u, 0x00000011u, 0x00000012u, 0x0000000bu,
	0x00000010u, 0x0004003du, 0x00000006u, 0x00000013u, 0x00000012u, 0x00050085u, 0x00000006u, 0x00000015u,
	0x00000013u, 0x00000014u, 0x0003003eu, 0x0000000eu, 0x00000015u, 0x000100fdu, 0x00010038u,
};
} // namespace

PSM_TEST(word_and_decision) {
	PSM_CHECK(DE::ParseOn("1") && !DE::ParseOn("0") && !DE::ParseOn(nullptr));
	PSM_CHECK(DE::Drop(true, true, false));
	PSM_CHECK(!DE::Drop(false, true, false)); // negative control: word off
	PSM_CHECK(!DE::Drop(true, true, true));   // a depth target: the export stays
	PSM_CHECK(!DE::Drop(true, false, false)); // no export: nothing to drop
}

PSM_TEST(variant_text_has_no_depth_export) {
	const auto plain = SpirvToMsl(DepthFrag, ShaderType::Pixel, ShaderFlagNone);
	PSM_CHECK(plain.error.empty());
	PSM_CHECK(plain.refl.writes_depth);
	PSM_CHECK(plain.msl.find("[[depth(") != std::string::npos);
	const auto dropped = SpirvToMsl(DepthFrag, ShaderType::Pixel, ShaderFlagNoDepthExport);
	PSM_CHECK(dropped.error.empty());
	PSM_CHECK(!dropped.refl.writes_depth);
	PSM_CHECK(dropped.msl.find("[[depth(") == std::string::npos);
	PSM_CHECK(dropped.msl.find("[[color(0)]]") != std::string::npos); // the colour output stays
}

PSM_TEST_MAIN()

// The prepare (psm_cache_prepare.mm) decides from the pipeline key's depth format as the draw does from the pass: an old journal
// record (plain program, no depth target) takes the variant; with a depth target, or the word off, it stays.
PSM_TEST(prepare_key_decision) {
	PSM_CHECK(!DE::KeyHasDepth(0));
	PSM_CHECK(DE::KeyHasDepth(252)); // MTLPixelFormatDepth32Float
	PSM_CHECK(DE::Drop(true, true, DE::KeyHasDepth(0)));
	PSM_CHECK(!DE::Drop(true, true, DE::KeyHasDepth(252)));
	PSM_CHECK(!DE::Drop(false, true, DE::KeyHasDepth(0)));
}
