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

} // namespace Keel::Pm4

#endif // KEEL_PM4_H_
