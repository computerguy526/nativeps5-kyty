#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_BDAWRITESLICE_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_BDAWRITESLICE_H_

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {

// KYTY_BDA_FENCE (nps5 rysettle design E, rule F0): the static half of the V# fence of a program
// that writes through BDA (ShaderInfo::bda_writes).
//
// Every store or atomic through a V# the shader computes (an IndirectBuffer write) is bounded by
// that V# (the emitter's OOB_SELECT checks, IndirectBufferElementFromWords). The fence of a
// dispatch is the union of the extents of the V#s its stores go through. Which V#s those are is
// decided by the store handles' four words. This pass computes the backward slice of those words:
// data dependence through every operand, control dependence of every block that holds a slice
// instruction (post-dominator based; a phi also takes its predecessors' branch decisions), and the
// LDS writes a slice LDS read may observe (per byte range when both addresses are constants,
// otherwise every writer). The program is eligible when the slice reads only sources whose
// values the host can check before the next dispatch:
//   - guest memory read through an address (scalar/global address loads, loads through a V# the
//     shader computed) and bound buffers the program does not write: the witness logs each read
//     word with its location (codegen, KYTY_BDA_FENCE);
//   - user data, flattened SRT dwords, built-ins (dispatch size), constants: compared on the host.
// Anything else in the slice (an image read, an atomic result, scratch, GDS, a clock, an undefined
// value, ray tracing state, an address store, a bound buffer the program writes) makes the program
// ineligible, and its settles stay synchronous. "Same witnessed values at the same places" then
// proves the program computes the same handle words, so its stores stay inside the V#s the previous
// dispatch logged (the certificate, renderer/cache/bdaFence.h).
//
// The result is diagnostic until the codegen consumes it; the pass reads the program only.
enum class BdaSliceWhy : uint8_t {
	Eligible = 0,
	NotBdaWriter,   // no IndirectBuffer store or atomic
	Handle,         // a BDA store whose handle is not a four-word GetBufferResource
	FormattedStore, // a formatted store through a computed V# (other bounds rule)
	AddressStore,   // the program also stores through a raw address (no V# bound)
	Image,          // an image read or query in the slice
	Atomic,         // an atomic result in the slice
	LdsAtomic,      // an LDS atomic / append / consume that a slice LDS read may observe
	Scratch,        // scratch memory in the slice
	Gds,            // GDS in the slice
	WrittenBinding, // a slice read of a bound buffer the program writes
	Clock,          // a clock read in the slice
	Undef,          // an undefined value in the slice
	RayTracing,     // BVH / ray query state in the slice
	CallState,      // call-split state in the slice
	Cfg,            // block info does not match the blocks
	WitnessShape,   // a slice load the witness codegen does not log (subword, formatted or
	                // computed-V# load, device-address load)
	Other,          // another instruction with side effects or no known semantics
	Count,
};

[[nodiscard]] const char* BdaSliceWhyName(BdaSliceWhy why);

// How the witness logs a slice load (codegen) and how the host re-reads it (certificate).
enum class BdaWitnessKind : uint8_t {
	Address  = 0, // guest memory at a computed address (ScalarAddress / Global / Flat loads)
	Indirect = 1, // guest memory through a V# the shader computed (IndirectBuffer loads)
	Bound    = 2, // a bound buffer: (dense binding, byte offset)
};

// The four words of a store V# as the program computes them, shared by every handle built from
// the same four values (resource tracking materializes one GetBufferResource per use). The witness
// logs the words once per wave right after the last of the word-defining instructions (`log_after`,
// all of them in one block); a source whose words are all constants or host-known (user data, SRT)
// has no log point.
struct BdaVsharpSource {
	std::array<Value, 4>  words;
	const Inst*           log_after = nullptr;
	std::vector<uint32_t> groups; // indices into BdaWriteSliceResult::groups
};

// Static facts of the stores through one handle (F3 extent rule).
struct BdaStoreGroup {
	const Inst* handle = nullptr;
	uint32_t    sites  = 0;
	// Every store's index operand is the constant 0 (IDXEN off): the index is 0 unless the V# adds
	// the lane (ADD_TID).
	bool index_zero = true;
	// Every store's SOFFSET is a constant; then soffset_max is the largest.
	bool     soffset_known = true;
	uint32_t soffset_max   = 0;
	// Largest bytes one element access writes (4, or 8 for 64-bit atomics).
	uint32_t payload = 4;
};

struct BdaWriteSliceResult {
	bool        eligible = false;
	BdaSliceWhy why      = BdaSliceWhy::NotBdaWriter;
	// The offending instruction (memory ops: its pc; else 0) and opcode.
	uint32_t    why_pc     = 0;
	ValueOpcode why_opcode = ValueOpcode::Void;

	std::vector<BdaStoreGroup>   groups;
	std::vector<BdaVsharpSource> sources;
	// ReadFirstLane(Select(e, a, b), e) reads `a` of the first lane in e, or lane 0's `b` when e is
	// empty. When every BDA store's EXEC implies e and the read only feeds V# word addresses, an
	// empty e stores nothing, so `b` is left out of the slice ("guarded" reads, counted here). When
	// that does not hold the analysis runs again without the rule (guarded_fallback).
	uint32_t guarded_reads    = 0;
	bool     guarded_fallback = false;
	// Slice loads the witness logs, in program order, with their kind.
	std::vector<const Inst*>    witness_loads;
	std::vector<BdaWitnessKind> witness_kinds;
	// Host-checked sources: user data registers (relative to the program's user data base), SRT
	// read slots (ReadConst Arg(1), indices into Program::srt_reads), built-ins.
	uint64_t              user_data_mask = 0;
	bool                  user_data_high = false; // a register past 63 (compare all)
	std::vector<uint32_t> srt_slots;
	bool                  srt_dynamic = false; // a ReadConst slot that is not a constant
	bool                  builtins    = false;
	std::vector<uint32_t> bound_buffers; // dense bindings read in the slice
	// Sizes, for the diagnostic line.
	uint32_t slice_insts    = 0;
	uint32_t control_blocks = 0;
	uint32_t lds_writers    = 0;
	bool     cfg_no_exit    = false; // some block cannot reach an exit: every branch counted
};

// Mutation switches for the unit tests (bda_write_slice_tests): each one removes a part of the
// analysis the tests must catch. Production passes the defaults.
struct BdaWriteSliceOptions {
	bool control_dependence = true;
	bool lds_writers        = true;
	bool phi_predecessors   = true;
	bool invariant_phis     = true; // a phi whose incomings are one value is that value
	bool guarded_reads      = true;
	// Mutant: apply the guarded-read rule without checking the stores' EXEC (unsound).
	bool guarded_skip_store_check = false;
};

[[nodiscard]] BdaWriteSliceResult AnalyzeBdaWriteSlice(const Program&              program,
                                                       const BdaWriteSliceOptions& options = {});

// The words ShaderInfo::bda_fence keeps (ir/BdaFenceInfo.h) for an analysed program.
[[nodiscard]] std::vector<uint32_t> EncodeBdaFence(const Program&             program,
                                                   const BdaWriteSliceResult& result);

// What the SPIR-V emitter logs (KYTY_BDA_FENCE): witness load -> site id, V# log point -> sources,
// and per source one handle whose arguments are the four words.
struct BdaFenceEmitPlan {
	std::unordered_map<const Inst*, uint32_t>              sites;
	std::unordered_map<const Inst*, std::vector<uint32_t>> sources_after;
	std::vector<const Inst*>                               source_handles;
};
[[nodiscard]] BdaFenceEmitPlan MakeBdaFenceEmitPlan(const BdaWriteSliceResult& result);
// The plan of the program this thread's SPIR-V emitter translates (null: emit no witness).
// CompileProgram sets it around Spirv::EmitProgram with the scope below.
[[nodiscard]] const BdaFenceEmitPlan* BdaFenceCurrentPlan();
class BdaFenceEmitScope {
public:
	explicit BdaFenceEmitScope(const BdaFenceEmitPlan* plan);
	~BdaFenceEmitScope();
	BdaFenceEmitScope(const BdaFenceEmitScope&)            = delete;
	BdaFenceEmitScope& operator=(const BdaFenceEmitScope&) = delete;

private:
	const BdaFenceEmitPlan* m_previous;
};

// One line (and with `verbose` one line per witnessed load / control block) for the log.
[[nodiscard]] std::string DescribeBdaWriteSlice(const Program&             program,
                                                const BdaWriteSliceResult& result, bool verbose);

} // namespace Libs::Graphics::ShaderRecompiler::IR

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_BDAWRITESLICE_H_ */
