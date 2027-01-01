// bda_read_call_test: KYTY_BDA_READ_CALL (CodegenOptions.h) on a synthetic GCN fixture, linked from the objects of a
// finished keel_gpu / kyty_gpu_psm build (as coherent_bda_test). Build and run: tests/psm/corpus/corpus.sh readcalltest.
// A module at least bda_read_call_words big is emitted with its plain guarded guest-pointer dword reads as calls of one
// helper, bda_read_dword (get_bda_pointer + the read or the missing value), instead of call + if/else + phi at each site;
// a smaller module is word for word the emission without the word (negative control: the word off). psm's converter keeps
// the helper's name (MslCallHelpers turns it into a noinline call in texts of 1 MiB and more).
#include "graphics/psm/psm_spirv.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/passes/ResourceTracking.h"
#include "graphics/shader/shader.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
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
		data[2] = 256u;
		data[3] = (3u << 28u) | 4u | (5u << 3u) | (6u << 6u) | (7u << 9u) | (4u << 15u);
		return data;
	}();
	ShaderRecompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.user_data          = user_data;
	options.input_info.compute = &compute;
	return options;
}

// FLAT/GLOBAL word 0 (gfx10): offset 11:0, glc 16, seg 15:14, op 24:18, encoding 0x37.
constexpr uint32_t EncodeFlat0(uint32_t opcode, uint32_t seg, uint32_t offset) {
	return (0x37u << 26u) | ((opcode & 0x7fu) << 18u) | ((seg & 0x3u) << 14u) | (offset & 0xfffu);
}
constexpr uint32_t EncodeFlat1(uint32_t vdst, uint32_t saddr, uint32_t data, uint32_t addr) {
	return ((vdst & 0xffu) << 24u) | ((saddr & 0x7fu) << 16u) | ((data & 0xffu) << 8u) | (addr & 0xffu);
}

bool ReadHostTestMemory(void*, uint64_t address, std::span<uint32_t> values) {
	if (address == 0 || values.empty()) return false;
	std::memcpy(values.data(), reinterpret_cast<const void*>(address), values.size_bytes());
	return true;
}

std::vector<uint32_t> Translate(std::span<const uint32_t> code, bool word, uint32_t min_words) {
	namespace SR = ShaderRecompiler;
	auto options                = SR::GetCodegenOptions();
	options.bda_read_call       = word;
	options.bda_read_call_words = min_words;
	SR::SetCodegenOptions(options);
	auto compile_options = MakeCompileOptions();
	auto translated      = SR::TranslateProgram(code, compile_options);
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
	return SR::CompileProgram(std::move(translated), compile_options, specialization, 0).spirv;
}

// The id OpName gives this name (0: none), and how many OpFunctionCall call it.
struct Calls {
	uint32_t id = 0, calls = 0;
};
Calls CallsOf(const std::vector<uint32_t>& spirv, const char* name) {
	Calls        c;
	const size_t len = std::strlen(name);
	for (size_t i = 5; i < spirv.size();) {
		const uint32_t op = spirv[i] & 0xffffu, n = spirv[i] >> 16u;
		if (op == 5u && n >= 3u && (n - 2u) * 4u > len && std::memcmp(&spirv[i + 2], name, len + 1) == 0) c.id = spirv[i + 1];
		i += n == 0 ? 1 : n;
	}
	for (size_t i = 5; i < spirv.size();) {
		const uint32_t op = spirv[i] & 0xffffu, n = spirv[i] >> 16u;
		c.calls += op == 57u && n >= 4u && c.id != 0 && spirv[i + 3] == c.id ? 1u : 0u; // OpFunctionCall
		i += n == 0 ? 1 : n;
	}
	return c;
}

void Run() {
	// 3 x global_load_dword v(1+k), v[2:3], off offset:4k (plain reads) ; ds_write_b32 v0, v(1+k) offset:4k ; s_endpgm
	std::vector<uint32_t> code;
	for (uint32_t k = 0; k < 3; k++) {
		code.push_back(EncodeFlat0(0x0c, 2, k * 4u));
		code.push_back(EncodeFlat1(1 + k, 0x7d, 0, 2));
	}
	for (uint32_t k = 0; k < 3; k++) {
		code.push_back(0xd8340000u | (k * 4u));
		code.push_back(0x00000000u | ((1u + k) << 8u));
	}
	code.push_back(0xbf810000u);

	const auto off    = Translate(code, false, 200'000);
	const auto small  = Translate(code, true, 200'000); // the word on, the module far below the size
	const auto called = Translate(code, true, 1);       // every module counts as huge
	const auto o = CallsOf(off, "get_bda_pointer"), h = CallsOf(called, "bda_read_dword"), b = CallsOf(called, "get_bda_pointer");
	std::printf("  off %zu words (%u get_bda_pointer calls); huge: %zu words, %u bda_read_dword calls, %u get_bda_pointer calls\n",
	            off.size(), o.calls, called.size(), h.calls, b.calls);
	Check(!off.empty() && small == off, "a module below the size is word for word the emission without the word");
	Check(CallsOf(off, "bda_read_dword").id == 0, "negative control: no helper without the word");
	Check(o.calls >= 3, "the fixture reads through get_bda_pointer at least three times");
	Check(h.id != 0 && h.calls == o.calls, "huge module: each plain read calls bda_read_dword");
	Check(b.calls == 1, "get_bda_pointer is called from the helper only");

	// psm's converter: the helper survives by name; MslCallHelpers calls it (noinline) in a text over the size.
	namespace Psm = Libs::Graphics::Psm;
	auto msl = Psm::SpirvToMsl(called, ShaderType::Compute, Psm::ShaderFlagNone);
	Check(msl.ok, "the huge module converts to MSL");
	Check(msl.msl.find("bda_read_dword(") != std::string::npos, "the MSL has bda_read_dword");
	auto text = msl.msl;
	Check(Psm::MslCallHelpers(text, 0) >= 2, "MslCallHelpers makes get_bda_pointer and bda_read_dword calls");
	Check(text.find("static __attribute__((noinline))\nuint bda_read_dword(") != std::string::npos, "bda_read_dword is noinline");
	auto plain = Psm::SpirvToMsl(off, ShaderType::Compute, Psm::ShaderFlagNone);
	Check(plain.ok && plain.msl.find("bda_read_dword") == std::string::npos, "negative control: the plain MSL has no helper");
	std::printf("  MSL: %zu bytes with the helper, %zu without\n", msl.msl.size(), plain.msl.size());
}

} // namespace
} // namespace Libs::Graphics

int main() {
	Libs::Graphics::Run();
	std::printf("bda_read_call_test: %d checks passed\n", Libs::Graphics::g_checks);
	return 0;
}
