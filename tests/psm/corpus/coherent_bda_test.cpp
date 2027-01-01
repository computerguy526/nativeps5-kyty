// coherent_bda_test: KYTY_COHERENT_BDA_ATOMIC (CodegenOptions.h) on a synthetic GCN fixture, linked from the objects of a
// finished keel_gpu / kyty_gpu_psm build (as flat_writes_test). Build and run: tests/psm/corpus/corpus.sh coherenttest.
// A GLOBAL_LOAD_DWORD with GLC (the poll of a decoupled look-back scan) becomes a device-scope OpAtomicLoad followed by a
// device-scope OpMemoryBarrier with the word on; with it off (negative control) the module has neither, and a load
// without GLC never becomes atomic. KYTY_COHERENT_BUFFER_ATOMIC is the same for a bound descriptor buffer (BUFFER_LOAD/STORE
// with GLC: OpAtomicLoad + barrier / barrier + OpAtomicStore, one atomic load per dword of a DWORDX2 load). The Metal side of the same question: tests/psm/psm_coherent_poll_test.mm.
// Also KYTY_GLOBAL_STORES: a GLOBAL_STORE_DWORD / _BYTE compiles (through BDA: a pointer from the page table, the
// written-page bit, a CAS merge for the byte) instead of failing validation; KYTY_REFUSE_FLAT_WRITES no longer refuses it.
#include "graphics/shader/recompiler/CodegenFingerprint.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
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
	int atomic_load = 0, atomic_store = 0, memory_barrier = 0, words = 0, to_ptr = 0, store = 0, cas = 0;
	std::vector<uint32_t> spirv;
};
Counts Count(const std::vector<uint32_t>& spirv) {
	Counts c;
	c.words = static_cast<int>(spirv.size());
	c.spirv = spirv;
	for (size_t i = 5; i < spirv.size();) {
		const uint32_t op = spirv[i] & 0xffffu, n = spirv[i] >> 16u;
		c.atomic_load += op == 227u ? 1 : 0;    // OpAtomicLoad
		c.atomic_store += op == 228u ? 1 : 0;   // OpAtomicStore
		c.memory_barrier += op == 225u ? 1 : 0; // OpMemoryBarrier
		c.to_ptr += op == 120u ? 1 : 0;         // OpConvertUToPtr
		c.store += op == 62u ? 1 : 0;           // OpStore
		c.cas += op == 230u ? 1 : 0;            // OpAtomicCompareExchange
		i += n == 0 ? 1 : n;
	}
	return c;
}

bool ReadHostTestMemory(void*, uint64_t address, std::span<uint32_t> values) {
	if (address == 0 || values.empty()) return false;
	std::memcpy(values.data(), reinterpret_cast<const void*>(address), values.size_bytes());
	return true;
}

Counts Translate(std::span<const uint32_t> code, bool word, bool global_stores = false, bool buffer_word = false,
           std::vector<uint64_t> only = {}, uint64_t hash = 0) {
	namespace SR = ShaderRecompiler;
	auto options                   = SR::GetCodegenOptions();
	options.coherent_bda_atomic    = word;
	options.global_stores          = global_stores;
	options.coherent_buffer_atomic = buffer_word;
	options.coherent_buffer_atomic_only = std::move(only);
	SR::SetCodegenOptions(options);
	auto compile_options = MakeCompileOptions();
	compile_options.shader_hash = hash;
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

	// KYTY_GLOBAL_STORES: global_store_dword v[2:3], v1, off ; global_store_byte v[2:3], v1, off ; s_endpgm
	const uint32_t dword_store[] = {EncodeFlat0(0x1c, 2, false, false), EncodeFlat1(0, 0x7d, 1, 2), 0xbf810000u};
	const uint32_t byte_store[]  = {EncodeFlat0(0x18, 2, false, false), EncodeFlat1(0, 0x7d, 1, 2), 0xbf810000u};
	const auto     dword         = Translate(dword_store, false, true);
	const auto     byte          = Translate(byte_store, false, true);
	std::printf("  global stores: dword %d words (%d ptr, %d store), byte %d words (%d cas)\n", dword.words, dword.to_ptr,
	            dword.store, byte.words, byte.cas);
	Check(dword.words > 0 && byte.words > 0, "GLOBAL stores compile with KYTY_GLOBAL_STORES");
	Check(dword.to_ptr > 0 && dword.store > 0, "the dword is stored through a BDA pointer");
	Check(byte.cas > 0, "a byte merges into its dword atomically");
	{
		namespace SR = ShaderRecompiler;
		SR::Spirv::SetRefuseFlatWrites(true); // with both words the store is written, not refused
		auto options          = SR::GetCodegenOptions();
		options.global_stores = true;
		SR::SetCodegenOptions(options);
		Check(!SR::TranslateProgram(dword_store, MakeCompileOptions()).skip_dispatch,
		      "KYTY_REFUSE_FLAT_WRITES does not refuse it when KYTY_GLOBAL_STORES is on");
		options.global_stores = false;
		SR::SetCodegenOptions(options);
		Check(SR::TranslateProgram(dword_store, MakeCompileOptions()).skip_dispatch,
		      "negative control: without KYTY_GLOBAL_STORES it is refused");
		SR::Spirv::SetRefuseFlatWrites(false);
	}

	// The BDA word does not touch a bound descriptor buffer.
	const uint32_t buf[]   = {MubufWord0(0x0c, true), MubufWord1(1), 0xd8340000u, 0x00000100u, 0xbf810000u};
	const auto     buf_bda = Translate(buf, true, false);
	const auto     buf_off = Translate(buf, false, false);
	Check(buf_bda.atomic_load == 0 && buf_off.atomic_load == 0, "the BDA word leaves a descriptor-buffer load alone");

	// buffer_load_dword v1, off, s[0:3], 0 glc ; ds_write_b32
	const auto b_on = Translate(buf, false, false, true);
	std::printf("  buffer glc load: word on %d OpAtomicLoad %d barrier; off %d, %d\n", b_on.atomic_load, b_on.memory_barrier,
	            buf_off.atomic_load, buf_off.memory_barrier);
	Check(b_on.atomic_load == 1, "buffer word on: the GLC buffer load is one OpAtomicLoad");
	Check(b_on.memory_barrier > buf_off.memory_barrier, "buffer word on: an acquire barrier follows it");
	const uint32_t buf_plain[] = {MubufWord0(0x0c, false), MubufWord1(1), 0xd8340000u, 0x00000100u, 0xbf810000u};
	const auto     bp_on       = Translate(buf_plain, false, false, true);
	Check(bp_on.atomic_load == 0 && bp_on.memory_barrier == Translate(buf_plain, false, false).memory_barrier,
	      "a buffer load without GLC stays plain with the word on");

	// buffer_load_dwordx2 v[1:2] glc: one atomic load per dword (poll the flag dword, barrier, read the rest)
	const uint32_t wide[] = {MubufWord0(0x0d, true), MubufWord1(1), 0xd8340000u, 0x00000100u, 0xd8340000u, 0x00000200u, 0xbf810000u};
	const auto     w_on   = Translate(wide, false, false, true);
	const auto     w_off  = Translate(wide, false, false);
	std::printf("  buffer glc dwordx2: word on %d OpAtomicLoad; off %d\n", w_on.atomic_load, w_off.atomic_load);
	Check(w_on.atomic_load == 2 && w_off.atomic_load == 0, "buffer word on: a DWORDX2 GLC load is split into two atomic loads");

	// buffer_store_dword v1, off, s[0:3], 0 glc: barrier + OpAtomicStore
	const uint32_t st[] = {MubufWord0(0x1c, true), MubufWord1(1), 0xbf810000u};
	const auto     s_on = Translate(st, false, false, true);
	const auto     s_of = Translate(st, false, false);
	std::printf("  buffer glc store: word on %d OpAtomicStore %d barrier; off %d, %d\n", s_on.atomic_store, s_on.memory_barrier,
	            s_of.atomic_store, s_of.memory_barrier);
	Check(s_on.atomic_store == 1 && s_of.atomic_store == 0, "buffer word on: the GLC buffer store is an OpAtomicStore");
	Check(s_on.memory_barrier > s_of.memory_barrier, "buffer word on: a release barrier precedes it");
	const uint32_t st_plain[] = {MubufWord0(0x1c, false), MubufWord1(1), 0xbf810000u};
	Check(Translate(st_plain, false, false, true).atomic_store == 0, "a buffer store without GLC stays plain with the word on");

	// KYTY_COHERENT_BUFFER_ATOMIC_ONLY: the word for the listed program hashes only.
	constexpr uint64_t kListed = 0xea9c786442013593ull, kOther = 0xbad108e74fb72e9full;
	const std::vector<uint64_t> list {kListed};
	const auto l_buf  = Translate(buf, false, false, false, list, kListed);
	const auto u_buf  = Translate(buf, false, false, false, list, kOther);
	const auto z_buf  = Translate(buf, false, false, false, {}, kListed);
	Check(l_buf.atomic_load == 1 && l_buf.spirv == b_on.spirv, "only-list: a listed hash gets the coherent atomic (= word on)");
	Check(u_buf.spirv == buf_off.spirv, "only-list: an unlisted hash is byte-identical to word off");
	Check(z_buf.spirv == buf_off.spirv, "empty list: byte-identical to word off");
	const auto l_wide = Translate(wide, false, false, false, list, kListed);
	const auto u_wide = Translate(wide, false, false, false, list, kOther);
	Check(l_wide.atomic_load == 2 && l_wide.spirv == w_on.spirv, "only-list: DWORDX2 load of a listed hash splits into atomic loads");
	Check(u_wide.spirv == w_off.spirv, "only-list: DWORDX2 of an unlisted hash is unchanged");
	const auto l_st = Translate(st, false, false, false, list, kListed);
	const auto u_st = Translate(st, false, false, false, list, kOther);
	Check(l_st.atomic_store == 1 && l_st.spirv == s_on.spirv, "only-list: a listed hash's GLC store is an OpAtomicStore");
	Check(u_st.spirv == s_of.spirv, "only-list: an unlisted hash's store is unchanged");
	const auto all_other = Translate(buf, false, false, true, list, kOther);
	Check(all_other.spirv == b_on.spirv, "the word (1) still applies to every program with a list set");

	// Fingerprint (the generic KYTY_* switch record): stable when unset, changes with the list when set.
	unsetenv("KYTY_COHERENT_BUFFER_ATOMIC_ONLY");
	const auto fp_unset = ShaderRecompiler::CodegenFingerprint();
	Check(ShaderRecompiler::CodegenFingerprint() == fp_unset, "fingerprint: unset is stable");
	setenv("KYTY_COHERENT_BUFFER_ATOMIC_ONLY", "ea9c786442013593", 1);
	const auto fp_a = ShaderRecompiler::CodegenFingerprint();
	setenv("KYTY_COHERENT_BUFFER_ATOMIC_ONLY", "ea9c786442013593,bad108e74fb72e9f", 1);
	Check(fp_a != fp_unset && ShaderRecompiler::CodegenFingerprint() != fp_a, "fingerprint: a set list re-keys, per list");
	unsetenv("KYTY_COHERENT_BUFFER_ATOMIC_ONLY");
	Check(ShaderRecompiler::CodegenFingerprint() == fp_unset, "fingerprint: unset again = unchanged");
}

} // namespace
} // namespace Libs::Graphics

int main() {
	Libs::Graphics::Run();
	std::printf("coherent_bda_test: %d checks, 0 failures\n", Libs::Graphics::g_checks);
	return 0;
}
