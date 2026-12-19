// coherent_bda_test: KYTY_COHERENT_BDA_ATOMIC (CodegenOptions.h) on a synthetic GCN fixture, linked from the objects of a
// finished keel_gpu / kyty_gpu_psm build (as flat_writes_test). Build and run: tests/psm/corpus/corpus.sh coherenttest.
// A GLOBAL_LOAD_DWORD with GLC (the poll of a decoupled look-back scan) becomes a device-scope OpAtomicLoad followed by a
// device-scope OpMemoryBarrier with the word on; with it off (negative control) the module has neither, and a load
// without GLC never becomes atomic. The Metal side of the same question: tests/psm/psm_coherent_poll_test.mm.
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/passes/ResourceTracking.h"
#include "graphics/shader/shader.h"

#include <array>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <vector>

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

// FLAT/GLOBAL word 0 (gfx10): offset, dlc 12, seg 15:14, glc 16, op 24:18, encoding 0x37.
constexpr uint32_t EncodeFlat0(uint32_t opcode, uint32_t seg, bool glc, bool dlc) {
	return (0x37u << 26u) | ((opcode & 0x7fu) << 18u) | (glc ? 1u << 16u : 0u) | ((seg & 0x3u) << 14u) | (dlc ? 1u << 12u : 0u);
}
constexpr uint32_t EncodeFlat1(uint32_t vdst, uint32_t saddr, uint32_t data, uint32_t addr) {
	return ((vdst & 0xffu) << 24u) | ((saddr & 0x7fu) << 16u) | ((data & 0xffu) << 8u) | (addr & 0xffu);
}

struct Counts {
	int atomic_load = 0, memory_barrier = 0, words = 0;
};
Counts Count(const std::vector<uint32_t>& spirv) {
	Counts c;
	c.words = static_cast<int>(spirv.size());
	for (size_t i = 5; i < spirv.size();) {
		const uint32_t op = spirv[i] & 0xffffu, n = spirv[i] >> 16u;
		c.atomic_load += op == 227u ? 1 : 0;    // OpAtomicLoad
		c.memory_barrier += op == 225u ? 1 : 0; // OpMemoryBarrier
		i += n == 0 ? 1 : n;
	}
	return c;
}

bool ReadHostTestMemory(void*, uint64_t address, std::span<uint32_t> values) {
	if (address == 0 || values.empty()) return false;
	std::memcpy(values.data(), reinterpret_cast<const void*>(address), values.size_bytes());
	return true;
}

Counts Translate(std::span<const uint32_t> code, bool word) {
	namespace SR = ShaderRecompiler;
	auto options                = SR::GetCodegenOptions();
	options.coherent_bda_atomic = word;
	SR::SetCodegenOptions(options);
	const auto compile_options = MakeCompileOptions();
	auto       translated      = SR::TranslateProgram(code, compile_options);
	Check(!translated.skip_dispatch, "the program translates");
	auto                           plan = SR::IR::ExtractResourcePlan(translated.program);
	SR::IR::ResourceSnapshot       resources;
	SR::IR::ResourceSpecialization specialization;
	const SR::IR::SrtRuntime       runtime {.user_data                  = compile_options.user_data,
	                                        .shader_base                = reinterpret_cast<uint64_t>(code.data()),
	                                        .read_memory                = nullptr,
	                                        .userdata                   = nullptr,
	                                        .read_specialization_memory = ReadHostTestMemory};
	Check(SR::IR::MaterializeResources(plan, runtime, resources, specialization), "resources materialize");
	auto compiled = SR::CompileProgram(std::move(translated), compile_options, specialization, 0);
	return Count(compiled.spirv);
}

void Run() {
	// global_load_dword v1, v[2:3], off glc dlc ; ds_write_b32 v0, v1 (a use the emitter keeps) ; s_endpgm
	const uint32_t glc[]   = {EncodeFlat0(0x0c, 2, true, true), EncodeFlat1(1, 0x7d, 0, 2), 0xd8340000u, 0x00000100u, 0xbf810000u};
	const uint32_t plain[] = {EncodeFlat0(0x0c, 2, false, false), EncodeFlat1(1, 0x7d, 0, 2), 0xd8340000u, 0x00000100u, 0xbf810000u};

	const auto on  = Translate(glc, true);
	const auto off = Translate(glc, false);
	std::printf("  glc load: word on %d words, %d OpAtomicLoad, %d OpMemoryBarrier; off %d words, %d, %d\n", on.words,
	            on.atomic_load, on.memory_barrier, off.words, off.atomic_load, off.memory_barrier);
	Check(on.words > 0 && off.words > 0, "SPIR-V was emitted");
	Check(on.atomic_load > off.atomic_load, "word on: the GLC load is an OpAtomicLoad");
	Check(on.memory_barrier > off.memory_barrier, "word on: an acquire barrier follows it");

	const auto plain_on  = Translate(plain, true);
	const auto plain_off = Translate(plain, false);
	Check(plain_on.atomic_load == plain_off.atomic_load, "a load without GLC/DLC is not made atomic");
	Check(plain_on.memory_barrier == plain_off.memory_barrier, "and gets no barrier");
}

} // namespace
} // namespace Libs::Graphics

int main() {
	Libs::Graphics::Run();
	std::printf("coherent_bda_test: %d checks, 0 failures\n", Libs::Graphics::g_checks);
	return 0;
}
