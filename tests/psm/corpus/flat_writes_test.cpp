// flat_writes_test: KYTY_REFUSE_FLAT_WRITES (backend/spirv/SpirvEmitter.h) on synthetic GCN fixtures, linked from the objects of
// a finished keel_gpu / kyty_gpu_psm build (as cfg_routes_test: tests/shaderCfgTests.cpp needs the x86 loader). Build and run:
// tests/psm/corpus/corpus.sh flattest. A compute program with a GLOBAL store is refused at translation (skip_dispatch, reason)
// instead of aborting in the emitter's validation (rc 65); with the word off nothing is refused there (negative control).
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/shader.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>

namespace Libs::Graphics {
namespace {

int g_checks = 0;
void Check(bool value, const char* text) {
	g_checks++;
	if (!value) {
		std::printf("FAIL %s\n", text);
		std::exit(1);
	}
}

ShaderRecompiler::CompileOptions MakeCompileOptions() {
	static const ShaderComputeInputInfo compute {};
	static const auto user_data = [] {
		std::array<uint32_t, 64> data {};
		data[3] = 3u << 28u;
		return data;
	}();
	ShaderRecompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.user_data          = user_data;
	options.input_info.compute = &compute;
	return options;
}

constexpr uint32_t EncodeFlat0(uint32_t opcode, uint32_t seg, uint32_t offset = 0) {
	return (0x37u << 26u) | ((opcode & 0x7fu) << 18u) | ((seg & 0x3u) << 14u) | (offset & 0xfffu);
}
constexpr uint32_t EncodeFlat1(uint32_t vdst, uint32_t saddr, uint32_t data, uint32_t addr) {
	return ((vdst & 0xffu) << 24u) | ((saddr & 0x7fu) << 16u) | ((data & 0xffu) << 8u) | (addr & 0xffu);
}

void Run() {
	namespace SR = ShaderRecompiler;
	const uint32_t global_store[]  = {EncodeFlat0(0x1c, 2, 4), EncodeFlat1(0, 0x7d, 60, 1), 0xbf810000u}; // global_store_dword
	const auto options = MakeCompileOptions();

	SR::Spirv::SetRefuseFlatWrites(true);
	const auto refused = SR::TranslateProgram(global_store, options);
	Check(refused.skip_dispatch, "a GLOBAL store is refused with the word on");
	Check(refused.skip_reason.find("FLAT/GLOBAL") != std::string::npos, "the reason names the FLAT/GLOBAL write");

	SR::Spirv::SetRefuseFlatWrites(false); // negative control: the old path (the emitter would stop the emulator)
	const auto off = SR::TranslateProgram(global_store, options);
	const uint32_t no_store[] = {0xbf810000u};
	Check(!SR::Spirv::HasWritableFlatGlobal(SR::TranslateProgram(no_store, options).program), "a program without stores has none");
	Check(!off.skip_dispatch, "with the word off translation does not refuse it");
	Check(SR::Spirv::HasWritableFlatGlobal(off.program), "the translated program has a GLOBAL write");
}

} // namespace
} // namespace Libs::Graphics

int main() {
	Libs::Graphics::Run();
	std::printf("flat_writes_test: %d checks, 0 failures\n", Libs::Graphics::g_checks);
	return 0;
}
