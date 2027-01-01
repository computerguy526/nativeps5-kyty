// SPDX-License-Identifier: GPL-2.0-only
// Owner: part shadow. Shared random VALID PM4 stream generator (seeded, deterministic, covers every opcode family of design 4).
//
// "Valid" = every packet passes Kyty's handler checks (graphics/guest_gpu/command_processor/pm4Handlers.cpp: the exact cmd_id forms,
// register ranges, value limits) so a Kyty front fed the stream never EXITs, and Keel's decode::Validate accepts it. Waits always
// pass (their memory is arranged to satisfy them), nothing blocks.
//
// A Stream is ONE flat arena of dwords that models guest memory: the root command buffer at dword 0, then data areas (register
// lists, indirect args, index data, wait / cond-exec words, nested buffers). Every address inside it is arena_base + 4 * offset.
// The consumer allocates arena_dwords * 4 bytes (4 KiB aligned), passes that address as Options::arena_base, copies Stream::arena
// there and parses Stream::root_dwords dwords from it. The random choices do NOT depend on arena_base, so the same seed with another
// base is the same stream with relocated addresses.
#ifndef KEEL_CP_GEN_H_
#define KEEL_CP_GEN_H_

#include <cstdint>
#include <string>
#include <vector>

namespace Keel::Cp::gen {

inline constexpr uint32_t kArenaDwords = 1u << 16; // 256 KiB

// Opcode families of design 4.1 (bit set for Options::families).
enum Family : uint32_t {
	kFamRegs        = 1u << 0,  // SET_CONTEXT_REG / SET_SH_REG / SET_UCONFIG_REG(_INDEX)
	kFamRegIndirect = 1u << 1,  // SET_*_REG_INDIRECT (pair lists in the arena)
	kFamContext     = 1u << 2,  // CLEAR_STATE, CONTEXT_CONTROL, R_CONTEXT_STATE, R_DRAW_RESET, R_DISPATCH_RESET
	kFamBases       = 1u << 3,  // INDEX_TYPE, INDEX_BASE, INDEX_BUFFER_SIZE, SET_BASE, NUM_INSTANCES
	kFamDraw        = 1u << 4,  // DRAW_INDEX_2, _OFFSET_2, _AUTO, _MULTI_INST
	kFamDrawIndirect= 1u << 5,  // DRAW_INDIRECT, DRAW_INDEX_INDIRECT, _MULTI forms (incl. runs of equal packets)
	kFamDispatch    = 1u << 6,  // DISPATCH_DIRECT, DISPATCH_INDIRECT (both forms)
	kFamMem         = 1u << 7,  // WRITE_DATA, DMA_DATA, COPY_DATA (incl. reference clock), ACQUIRE_MEM, MEM_SEMAPHORE
	kFamEop         = 1u << 8,  // EVENT_WRITE_EOP / EOS, RELEASE_MEM (native and R_RELEASE_MEM)
	kFamEvent       = 1u << 9,  // EVENT_WRITE
	kFamWait        = 1u << 10, // WAIT_REG_MEM 32 / 64 (always passing), R_WAIT_FLIP_DONE, PFP_SYNC_ME
	kFamFlow        = 1u << 11, // INDIRECT_BUFFER call / chain / conditional, COND_EXEC, SET_PREDICATION
	kFamFlip        = 1u << 12, // R_FLIP and the NOP marker flip forms
	kFamConst       = 1u << 13, // WRITE_CONST_RAM, DUMP_CONST_RAM, INCREMENT_CE/DE_COUNTER
	kFamStats       = 1u << 14, // GET_LOD_STATS
	kFamMisc        = 1u << 15, // fillers (type-2, 1-word NOP, NOP R=0, markers), out-of-scope packets (R_PSSR is NOT generated)
	kFamAll         = 0xffffu,
};
inline constexpr uint32_t kNumFamilies = 16;

struct Options {
	uint64_t seed         = 1;
	uint32_t packets_min  = 100;     // root buffer packet count is uniform in [packets_min, packets_max]
	uint32_t packets_max  = 2000;
	uint64_t arena_base   = 0x200000000ull; // 4 KiB aligned
	uint32_t families     = kFamAll;
	uint32_t weights[kNumFamilies] = {}; // 0 = the default weight of the family (see gen.cpp kDefaultWeights)
	bool     predicated   = true;    // sometimes set the predicate bit (bit 0) on a packet
	bool     allow_flow   = true;    // nested buffers / COND_EXEC / SET_PREDICATION (kFamFlow still gates them)
	bool     pairs_bytes_valid = true; // register lists hold valid (offset, value) pairs
};

struct PacketRec {
	uint32_t buffer = 0;  // index into Stream::buffers
	uint32_t offset = 0;  // dword offset in the arena
	uint32_t dwords = 0;  // total packet length incl. header
	uint32_t header = 0;
	uint32_t family = 0;  // Family bit
};
struct BufferRec { uint32_t offset = 0, dwords = 0; bool root = false; }; // a command buffer inside the arena

struct Stream {
	uint64_t              seed = 0, arena_base = 0;
	std::vector<uint32_t> arena;          // kArenaDwords dwords
	uint32_t              root_dwords = 0; // the root buffer is arena[0, root_dwords)
	std::vector<BufferRec> buffers;        // [0] = root; others reached by INDIRECT_BUFFER
	std::vector<PacketRec> packets;        // every packet of every buffer, in generation order
	uint32_t              family_count[kNumFamilies] = {}; // packets per family
	uint32_t              opcode_count[256] = {};          // by header opcode (type-2 and 1-word NOPs excluded)
	[[nodiscard]] uint64_t RootAddr() const { return arena_base; }
	[[nodiscard]] uint64_t AddrOf(uint32_t dword_offset) const { return arena_base + 4ull * dword_offset; }
	[[nodiscard]] const uint32_t* Root() const { return arena.data(); }
};

[[nodiscard]] Stream Generate(const Options& o);

// Independent validator (mirrors the handler checks above; does not use Kyty or decode): walks every buffer of the stream packet by
// packet. Returns "" when valid, else a one-line reason with the buffer and dword offset.
[[nodiscard]] std::string Validate(const Stream& s);

// One-line summary: seed, packets per family.
[[nodiscard]] std::string Summary(const Stream& s);

} // namespace Keel::Cp::gen

#endif // KEEL_CP_GEN_H_
