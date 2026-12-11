// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_PM4_H_
#define KEEL_PM4_H_

// keel/pm4.h (owner: part decode): packet header helpers, opcode ids, register-space sizes. Numbers only; no handlers.
// Stub from the lead: the header helpers below are final (design 4: type 3 = bits 31:30 = 3, body words = bits 29:16 + 1,
// opcode = bits 15:8, R (custom NOP id) = bits 7:2, predicate = bit 0). decode adds the opcode ids.

#include <cstdint>

namespace Keel::Pm4 {

[[nodiscard]] constexpr uint32_t Type(uint32_t header) noexcept { return header >> 30u; }
[[nodiscard]] constexpr uint32_t BodyWords(uint32_t header) noexcept { return ((header >> 16u) & 0x3fffu) + 1u; }
[[nodiscard]] constexpr uint32_t Opcode(uint32_t header) noexcept { return (header >> 8u) & 0xffu; }
[[nodiscard]] constexpr uint32_t CustomId(uint32_t header) noexcept { return (header >> 2u) & 0x3fu; }
[[nodiscard]] constexpr bool     Predicated(uint32_t header) noexcept { return (header & 1u) != 0; }
[[nodiscard]] constexpr uint32_t MakeType3(uint32_t opcode, uint32_t body_words, uint32_t r = 0, bool pred = false) noexcept {
	return 0xc0000000u | (((body_words - 1u) & 0x3fffu) << 16u) | ((opcode & 0xffu) << 8u) | ((r & 0x3fu) << 2u) | (pred ? 1u : 0u);
}


// Opcode ids (names and values as Kyty's graphics/guest_gpu/pm4.h; a test compares them).
constexpr uint32_t IT_NOP = 0x10, IT_SET_BASE = 0x11, IT_CLEAR_STATE = 0x12, IT_INDEX_BUFFER_SIZE = 0x13;
constexpr uint32_t IT_DISPATCH_DIRECT = 0x15, IT_DISPATCH_INDIRECT = 0x16, IT_SET_PREDICATION = 0x20, IT_COND_EXEC = 0x22;
constexpr uint32_t IT_DRAW_INDIRECT = 0x24, IT_DRAW_INDEX_INDIRECT = 0x25, IT_INDEX_BASE = 0x26, IT_DRAW_INDEX_2 = 0x27;
constexpr uint32_t IT_CONTEXT_CONTROL = 0x28, IT_INDEX_TYPE = 0x2A, IT_DRAW_INDIRECT_MULTI = 0x2C, IT_DRAW_INDEX_AUTO = 0x2D;
constexpr uint32_t IT_NUM_INSTANCES = 0x2F, IT_INDIRECT_BUFFER_CNST = 0x33, IT_DRAW_INDEX_OFFSET_2 = 0x35, IT_WRITE_DATA = 0x37;
constexpr uint32_t IT_DRAW_INDEX_INDIRECT_MULTI = 0x38, IT_MEM_SEMAPHORE = 0x39, IT_DRAW_INDEX_MULTI_INST = 0x3A;
constexpr uint32_t IT_WAIT_REG_MEM = 0x3C, IT_INDIRECT_BUFFER = 0x3F, IT_COPY_DATA = 0x40, IT_CP_DMA = 0x41;
constexpr uint32_t IT_PFP_SYNC_ME = 0x42, IT_SURFACE_SYNC = 0x43, IT_EVENT_WRITE = 0x46, IT_EVENT_WRITE_EOP = 0x47;
constexpr uint32_t IT_EVENT_WRITE_EOS = 0x48, IT_RELEASE_MEM = 0x49, IT_DMA_DATA = 0x50, IT_ACQUIRE_MEM = 0x58, IT_REWIND = 0x59;
constexpr uint32_t IT_SET_SH_REG_INDIRECT = 0x63, IT_SET_UCONFIG_REG_INDIRECT = 0x64, IT_SET_CONFIG_REG = 0x68;
constexpr uint32_t IT_SET_CONTEXT_REG = 0x69, IT_SET_SH_REG = 0x76, IT_SET_QUEUE_REG = 0x78, IT_SET_UCONFIG_REG = 0x79;
constexpr uint32_t IT_SET_UCONFIG_REG_INDEX = 0x7A, IT_WRITE_CONST_RAM = 0x81, IT_DUMP_CONST_RAM = 0x83;
constexpr uint32_t IT_INCREMENT_CE_COUNTER = 0x84, IT_INCREMENT_DE_COUNTER = 0x85, IT_WAIT_ON_CE_COUNTER = 0x86;
constexpr uint32_t IT_WAIT_ON_DE_COUNTER_DIFF = 0x88, IT_DISPATCH_DRAW = 0x8D, IT_GET_LOD_STATS = 0x8E;
constexpr uint32_t IT_WAIT_REG_MEM_64 = 0x93, IT_SET_CONTEXT_REG_INDIRECT = 0x9F;

// Custom codes, carried in the R field of an IT_NOP header.
constexpr uint32_t R_ZERO = 0x00, R_DRAW_RESET = 0x05, R_WAIT_FLIP_DONE = 0x06, R_DISPATCH_RESET = 0x09, R_PUSH_MARKER = 0x0B;
constexpr uint32_t R_POP_MARKER = 0x0C, R_ACQUIRE_MEM = 0x14, R_WRITE_DATA = 0x15, R_FLIP = 0x17, R_RELEASE_MEM = 0x18;
constexpr uint32_t R_DMA_DATA = 0x19, R_CONTEXT_STATE = 0x1A, R_PSSR = 0x1B;
constexpr uint32_t R_NUM = 0x40;

// Register-space sizes in dwords (SET_*_REG offsets are relative to each space's base).
constexpr uint32_t CX_NUM = 0x400, SH_NUM = 0x300, UC_NUM = 0x4000, SH_NOP = 0x280;

constexpr uint32_t kFillerType2     = 0x80000000u; // the one type-2 header that is a one-word filler
constexpr uint32_t kMaxBodyWords    = 0x4000u;     // 14-bit count field + 1
constexpr uint32_t kPssrRequestDwords = 52;        // sizeof(Pssr::Request) / 4

} // namespace Keel::Pm4

#endif // KEEL_PM4_H_
