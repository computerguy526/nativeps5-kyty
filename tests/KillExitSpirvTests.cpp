// kill_exit_spirv_tests: KYTY_KILL_EXITS_SHADERS (graphics/host_gpu/renderer/pipeline/killExitSplit.h) through the SPIR-V
// back end that the title uses: the hand-assembled glyph-shaped pixel program (tests/KillExitSplitFixture.h, no game data)
// falls back to the dispatcher loop, its rewritten code translates structured, and both modules pass spirv-val (Vulkan 1.2;
// a structured module also needs every block after its dominator). The dylib's objects plus a main: builds and runs on arm64.
#include "KillExitSplitFixture.h"
#include "graphics/host_gpu/renderer/pipeline/killExitSplit.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/shader.h"
#include "spirv-tools/libspirv.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace Libs::Graphics;
namespace SR = Libs::Graphics::ShaderRecompiler;

namespace {
int g_failures = 0;
void Expect(bool condition, const std::string& what) {
	if (!condition) {
		std::printf("KillExitSpirvTests: failed: %s\n", what.c_str());
		g_failures++;
	}
}

bool Validates(const std::vector<uint32_t>& binary, std::string& messages) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t& position, const char* message) {
		messages += std::to_string(position.index) + ": " + message + "\n";
	});
	return !binary.empty() && tools.Validate(binary);
}

struct Built {
	bool                  dispatcher = false;
	std::vector<uint32_t> spirv;
};

Built Build(const std::vector<uint32_t>& code) {
	ShaderPixelInputInfo     pixel {};
	std::array<uint32_t, 64> user_data {};
	SR::CompileOptions       options;
	options.stage            = ShaderType::Pixel;
	options.wave_size        = 64;
	options.user_data        = user_data;
	options.input_info.pixel = &pixel;
	auto  translated         = SR::TranslateProgram(code, options);
	Built built;
	built.dispatcher = translated.program.dispatcher_fallback;
	SR::IR::ResourceSpecialization specialization;
	built.spirv = SR::CompileProgram(std::move(translated), options, specialization).spirv;
	return built;
}
} // namespace

int main() {
	const auto code      = KillExitFixture::Build(KillExitFixture::Variant::Glyph);
	const auto rewritten = KillExits::Split(code);
	Expect(rewritten.applied, "the glyph-shaped program is rewritten (" + rewritten.reason + ")");
	if (!rewritten.applied) return 1;
	const auto  original = Build(code);
	const auto  result   = Build(rewritten.code);
	std::string messages;
	Expect(original.dispatcher, "the original falls back to the dispatcher loop");
	Expect(Validates(original.spirv, messages), "the original's SPIR-V validates:\n" + messages);
	messages.clear();
	Expect(!result.dispatcher, "the rewritten program translates structured");
	Expect(Validates(result.spirv, messages), "the rewritten program's SPIR-V validates:\n" + messages);
	std::printf("kill_exit_spirv_tests: SPIR-V %zu words (dispatcher) -> %zu words (structured), %d failed\n",
	            original.spirv.size(), result.spirv.size(), g_failures);
	return g_failures == 0 ? 0 : 1;
}
