// coherent_bda_test: KYTY_COHERENT_BDA_ATOMIC (CodegenOptions.h) on a synthetic GCN fixture, linked from the objects of a
// finished keel_gpu / kyty_gpu_psm build (as flat_writes_test). Build and run: tests/psm/corpus/corpus.sh coherenttest.
// A GLOBAL_LOAD_DWORD with GLC (the poll of a decoupled look-back scan) becomes a device-scope OpAtomicLoad followed by a
// device-scope OpMemoryBarrier with the word on; with it off (negative control) the module has neither, and a load
// without GLC never becomes atomic. KYTY_COHERENT_BUFFER_ATOMIC is the same for a bound descriptor buffer (BUFFER_LOAD/STORE
// with GLC: OpAtomicLoad + barrier / barrier + OpAtomicStore, one atomic load per dword of a DWORDX2 load). The Metal side of the same question: tests/psm/psm_coherent_poll_test.mm.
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
		data[2] = 256u;                                   // V# in s0..s3: num_records
		data[3] = (3u << 28u) | 4u | (5u << 3u) | (6u << 6u) | (7u << 9u) | (4u << 15u); // raw dword buffer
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

// MUBUF (gfx10): opcode 24:18, glc 14, no offen/idxen; word 1 = vaddr 0, vdata, srsrc s0, soffset inline 0.
constexpr uint32_t MubufWord0(uint32_t opcode, bool glc) {
	return (0x38u << 26u) | ((opcode & 0x7fu) << 18u) | (glc ? 1u << 14u : 0u);
}
constexpr uint32_t MubufWord1(uint32_t vdata) {
	return (0x80u << 24u) | ((vdata & 0xffu) << 8u);
}

struct Counts {
	int atomic_load = 0, atomic_store = 0, memory_barrier = 0, words = 0;
};
Counts Count(const std::vector<uint32_t>& spirv) {
	Counts c;
	c.words = static_cast<int>(spirv.size());
	for (size_t i = 5; i < spirv.size();) {
		const uint32_t op = spirv[i] & 0xffffu, n = spirv[i] >> 16u;
		c.atomic_load += op == 227u ? 1 : 0;    // OpAtomicLoad
		c.atomic_store += op == 228u ? 1 : 0;   // OpAtomicStore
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

Counts Translate(std::span<const uint32_t> code, bool word, bool buffer_word = false) {
	namespace SR = ShaderRecompiler;
	auto options                = SR::GetCodegenOptions();
	options.coherent_bda_atomic    = word;
	options.coherent_buffer_atomic = buffer_word;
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
	// The BDA word does not touch a bound descriptor buffer.
	const uint32_t buf[]   = {MubufWord0(0x0c, true), MubufWord1(1), 0xd8340000u, 0x00000100u, 0xbf810000u};
	const auto     buf_bda = Translate(buf, true, false);
	const auto     buf_off = Translate(buf, false, false);
	Check(buf_bda.atomic_load == 0 && buf_off.atomic_load == 0, "the BDA word leaves a descriptor-buffer load alone");

	// buffer_load_dword v1, off, s[0:3], 0 glc ; ds_write_b32
	const auto b_on = Translate(buf, false, true);
	std::printf("  buffer glc load: word on %d OpAtomicLoad %d barrier; off %d, %d\n", b_on.atomic_load, b_on.memory_barrier,
	            buf_off.atomic_load, buf_off.memory_barrier);
	Check(b_on.atomic_load == 1, "buffer word on: the GLC buffer load is one OpAtomicLoad");
	Check(b_on.memory_barrier > buf_off.memory_barrier, "buffer word on: an acquire barrier follows it");
	const uint32_t buf_plain[] = {MubufWord0(0x0c, false), MubufWord1(1), 0xd8340000u, 0x00000100u, 0xbf810000u};
	const auto     bp_on       = Translate(buf_plain, false, true);
	Check(bp_on.atomic_load == 0 && bp_on.memory_barrier == Translate(buf_plain, false, false).memory_barrier,
	      "a buffer load without GLC stays plain with the word on");

	// buffer_load_dwordx2 v[1:2] glc: one atomic load per dword (poll the flag dword, barrier, read the rest)
	const uint32_t wide[] = {MubufWord0(0x0d, true), MubufWord1(1), 0xd8340000u, 0x00000100u, 0xd8340000u, 0x00000200u, 0xbf810000u};
	const auto     w_on   = Translate(wide, false, true);
	const auto     w_off  = Translate(wide, false, false);
	std::printf("  buffer glc dwordx2: word on %d OpAtomicLoad; off %d\n", w_on.atomic_load, w_off.atomic_load);
	Check(w_on.atomic_load == 2 && w_off.atomic_load == 0, "buffer word on: a DWORDX2 GLC load is split into two atomic loads");

	// buffer_store_dword v1, off, s[0:3], 0 glc: barrier + OpAtomicStore
	const uint32_t st[] = {MubufWord0(0x1c, true), MubufWord1(1), 0xbf810000u};
	const auto     s_on = Translate(st, false, true);
	const auto     s_of = Translate(st, false, false);
	std::printf("  buffer glc store: word on %d OpAtomicStore %d barrier; off %d, %d\n", s_on.atomic_store, s_on.memory_barrier,
	            s_of.atomic_store, s_of.memory_barrier);
	Check(s_on.atomic_store == 1 && s_of.atomic_store == 0, "buffer word on: the GLC buffer store is an OpAtomicStore");
	Check(s_on.memory_barrier > s_of.memory_barrier, "buffer word on: a release barrier precedes it");
	const uint32_t st_plain[] = {MubufWord0(0x1c, false), MubufWord1(1), 0xbf810000u};
	Check(Translate(st_plain, false, true).atomic_store == 0, "a buffer store without GLC stays plain with the word on");
}

} // namespace
} // namespace Libs::Graphics

int main() {
	Libs::Graphics::Run();
	std::printf("coherent_bda_test: %d checks, 0 failures\n", Libs::Graphics::g_checks);
	return 0;
}
