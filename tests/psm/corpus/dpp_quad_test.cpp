// dpp_quad_test: KYTY_DPP_QUAD_PERM (CodegenOptions.h, upstream 704a1249c) on a synthetic pixel program:
// v_mov_b32_dpp v1, v0 quad_perm:[1,1,1,1] (the neighbour read of a derivative) and an export of v1 to mrt0.
// Word off: deterministic module with no OpGroupNonUniformQuadBroadcast and an unchanged codegen fingerprint.
// Word on: the read and the source-EXEC check use quad broadcasts, the module declares GroupNonUniformQuad,
// a two-lane permutation broadcasts each lane it uses, and the fingerprint differs. A vertex program with the
// same DPP read is unchanged (pixel stage only).
// Linked from the objects of a finished kyty_gpu_psm build (as position_cull_test). Build and run: corpus.sh quadtest.
#include "graphics/shader/recompiler/CodegenFingerprint.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/shader.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace Libs::Graphics {
namespace {
namespace SR = ShaderRecompiler;

int g_checks = 0;
void Check(bool value, const std::string& text) {
	g_checks++;
	if (!value) {
		std::printf("FAIL %s\n", text.c_str());
		std::exit(1);
	}
}

constexpr uint32_t OpCapability    = 17;
constexpr uint32_t OpQuadBroadcast = 365;
constexpr uint32_t CapabilityQuad  = 68; // GroupNonUniformQuad

constexpr uint32_t Vop1(uint32_t opcode, uint32_t dst, uint32_t src0) {
	return (0x3fu << 25u) | ((dst & 0xffu) << 17u) | ((opcode & 0xffu) << 9u) | (src0 & 0x1ffu);
}
// v_mov_b32_dpp v1, v0 <control> row_mask:0xf bank_mask:0xf ; export ; s_endpgm
std::vector<uint32_t> Program(uint32_t control, bool pixel) {
	std::vector<uint32_t> c;
	c.push_back(Vop1(0x01, 1, 0xfau));                                  // src0 = DPP
	c.push_back(0u | (control << 8u) | (0xfu << 24u) | (0xfu << 28u)); // src vgpr 0, dpp_ctrl, masks
	const uint32_t target = pixel ? 0u : 12u;                           // mrt0 / pos0
	c.push_back((0x3eu << 26u) | (target << 4u) | 0xfu | (1u << 11u) | (pixel ? (1u << 12u) : 0u));
	c.push_back(1u | (1u << 8u) | (1u << 16u) | (1u << 24u)); // v1 x4
	c.push_back(0xbf810000u);                                // s_endpgm
	return c;
}

std::vector<uint32_t> Build(uint32_t control, bool word, bool pixel) {
	auto options          = SR::GetCodegenOptions();
	options.dpp_quad_perm = word;
	options.fast_math     = 0;
	options.gpu_accuracy  = 0;
	SR::SetCodegenOptions(options);
	static std::array<uint32_t, 64> user_data {};
	ShaderPixelInputInfo  pixel_info;
	ShaderVertexInputInfo vertex_info;
	SR::CompileOptions    copt;
	copt.shader_hash = pixel ? 0x4450505155414400ull : 0x4450505155415600ull;
	copt.stage       = pixel ? ShaderType::Pixel : ShaderType::Vertex;
	if (pixel) {
		copt.input_info.pixel = &pixel_info;
	} else {
		copt.input_info.vertex = &vertex_info;
	}
	copt.user_data  = user_data;
	const auto code = Program(control, pixel);
	auto translated = SR::TranslateProgram(code, copt);
	Check(!translated.skip_dispatch, "the program translates");
	SR::IR::ResourceSpecialization specialization;
	return SR::CompileProgram(std::move(translated), copt, specialization).spirv;
}

int CountOp(const std::vector<uint32_t>& m, uint32_t opcode) {
	int r = 0;
	for (size_t i = 5; i < m.size();) {
		const uint32_t n = m[i] >> 16u;
		r += (m[i] & 0xffffu) == opcode;
		i += n ? n : 1;
	}
	return r;
}
bool HasCapability(const std::vector<uint32_t>& m, uint32_t capability) {
	for (size_t i = 5; i < m.size();) {
		const uint32_t n = m[i] >> 16u;
		if ((m[i] & 0xffffu) == OpCapability && n >= 2 && m[i + 1] == capability) return true;
		i += n ? n : 1;
	}
	return false;
}

void Run() {
	constexpr uint32_t broadcast_one = 0x55u; // quad_perm:[1,1,1,1]
	constexpr uint32_t swap_pairs    = 0xb1u; // quad_perm:[1,0,3,2]
	const auto off   = Build(broadcast_one, false, true);
	const auto off2  = Build(broadcast_one, false, true);
	const auto on    = Build(broadcast_one, true, true);
	const auto on_sw = Build(swap_pairs, true, true);
	Check(!off.empty() && off == off2, "word off: deterministic pixel module");
	Check(CountOp(off, OpQuadBroadcast) == 0, "word off: no quad broadcast");
	Check(!HasCapability(off, CapabilityQuad), "word off: no GroupNonUniformQuad capability");
	Check(CountOp(on, OpQuadBroadcast) >= 1, "word on: the quad_perm read is a quad broadcast");
	Check(HasCapability(on, CapabilityQuad), "word on: GroupNonUniformQuad declared");
	Check(CountOp(on_sw, OpQuadBroadcast) > CountOp(on, OpQuadBroadcast),
	      "word on: a two-lane permutation broadcasts each used lane");
	// Pixel stage only.
	const auto vs_off = Build(broadcast_one, false, false);
	const auto vs_on  = Build(broadcast_one, true, false);
	Check(vs_off == vs_on, "vertex stage: the word changes nothing");
	Check(CountOp(vs_on, OpQuadBroadcast) == 0, "vertex stage: no quad broadcast");
	const auto fp = [](bool word) {
		auto options          = SR::GetCodegenOptions();
		options.dpp_quad_perm = word;
		SR::SetCodegenOptions(options);
		return SR::CodegenFingerprint();
	};
	const auto fp_off = fp(false);
	const auto fp_on  = fp(true);
	Check(fp_off != fp_on, "word on: the fingerprint differs");
	Check(fp(false) == fp_off, "word off: the fingerprint is stable");
	std::printf("  quad broadcasts: off %d on %d swap %d\n", CountOp(off, OpQuadBroadcast),
	            CountOp(on, OpQuadBroadcast), CountOp(on_sw, OpQuadBroadcast));
}

} // namespace
} // namespace Libs::Graphics

int main() {
	Libs::Graphics::Run();
	std::printf("dpp_quad_test: %d checks, 0 failures\n", Libs::Graphics::g_checks);
	return 0;
}
