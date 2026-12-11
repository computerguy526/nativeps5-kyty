// SPDX-License-Identifier: GPL-2.0-only
// keel_cp decode (owner: part decode): pure PM4 header decoding, packet and buffer validation, the bad-packet policy.
// No renderer, no guest memory, no Kyty: it sees a span of dwords. Sizes are the table in optable.inc (body words).
#ifndef KEEL_CP_DECODE_H_
#define KEEL_CP_DECODE_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>

#include "keel/cp/ops.h"
#include "keel/pm4.h"

namespace Keel::Cp::decode {

enum class Class : uint8_t { Filler, State, Draw, Sync, Wait, Flow, Mem };

enum class Handler : uint8_t {
	None,
#define KEEL_CP_HANDLER(n) n,
#include "keel/cp/optable.inc"
#undef KEEL_CP_HANDLER
	Count
};

enum RowFlags : uint8_t { kRowNone = 0, kRowTwo = 1, kRowUnh = 2, kRowCond = 4 };

struct OpRow {
	const char* name;     // "IT_SET_BASE" / "R_FLIP"
	uint8_t     opcode;   // IT_NOP for custom rows
	int8_t      r;        // custom NOP id, or -1
	uint16_t    min_body; // body words
	uint16_t    max_body;
	Class       cls;
	Handler     handler;
	uint8_t     flags;
	[[nodiscard]] bool KytyHandled() const noexcept { return (flags & kRowUnh) == 0; }
	[[nodiscard]] bool SizeOk(uint32_t body) const noexcept {
		if (body < min_body || body > max_body) return false;
		return (flags & kRowTwo) == 0 || body == min_body || body == max_body;
	}
};

[[nodiscard]] std::span<const OpRow> Rows() noexcept;                       // every row, standard then custom
[[nodiscard]] const OpRow* FindOpcode(uint32_t opcode) noexcept;            // standard row (IT_NOP -> its own row), or null
[[nodiscard]] const OpRow* FindCustom(uint32_t r) noexcept;                 // custom NOP row, or null
[[nodiscard]] const char* ClassName(Class c) noexcept;

// What a header says by itself.
struct Header {
	uint32_t header;
	uint8_t  type;       // bits 31:30
	uint8_t  opcode;
	uint8_t  r;
	bool     predicated;
	uint16_t count;      // raw 14-bit field
	uint32_t body_words; // count + 1
	uint32_t total_words;// body + 1
};
[[nodiscard]] Header DecodeHeader(uint32_t header) noexcept;

enum class Reason : uint8_t {
	Ok,
	Empty,          // no words left (end of buffer: not an error)
	NotType3,       // type 0/1/2 other than the 0x80000000 filler
	UnknownOpcode,  // no row (the f04ef148 case)
	UnknownCustom,  // IT_NOP with an R that has no row
	BodyTooShort,
	BodyTooLong,
	BodyWrongSize,  // between min and max but not one of the two valid sizes
	Truncated,      // the packet does not fit in the words left
	CondExecOverrun // COND_EXEC guard runs past the buffer
};
[[nodiscard]] const char* ReasonName(Reason r) noexcept;

enum class Kind : uint8_t { None, Filler2, OneWordNop, Packet };

struct PacketView {
	Header          h {};
	const OpRow*    row = nullptr;
	const uint32_t* body = nullptr; // body_words words, only when kind == Packet and reason == Ok
};

struct Verdict {
	Reason     reason = Reason::Empty;
	Kind       kind = Kind::None;
	uint32_t   total_words = 0; // words to advance on Ok (1 for fillers)
	PacketView view {};
	[[nodiscard]] bool Ok() const noexcept { return reason == Reason::Ok; }
	[[nodiscard]] bool Bad() const noexcept { return reason != Reason::Ok && reason != Reason::Empty; }
};

// Classify the packet at words[0]. Never reads past words.size(). Rules of Kyty's loop: 0x80000000 and the one-word NOP
// reservation (IT_NOP with count 0x3fff) are one-word fillers; every other header must be type 3, have a row, a legal body
// size and fit. Predicated packets are validated like any other.
[[nodiscard]] Verdict Classify(std::span<const uint32_t> words) noexcept;

struct BufferVerdict {
	Reason   reason = Reason::Ok; // Ok: the whole buffer walked clean
	uint32_t offset = 0;          // word offset of the bad header
	uint32_t header = 0;
	uint32_t packets = 0;         // packets walked (fillers included)
	uint32_t words = 0;           // words walked
	[[nodiscard]] bool Ok() const noexcept { return reason == Reason::Ok; }
};
// Walk a whole buffer packet by packet; stops at the first bad header.
[[nodiscard]] BufferVerdict Validate(std::span<const uint32_t> buffer) noexcept;

// ---- bad-packet policy (design 4.6) ----
enum class BadMode : uint8_t { Abandon, Exit };
[[nodiscard]] BadMode ParseBadMode(const char* text) noexcept;  // "exit" -> Exit, anything else Abandon

enum class BadAction : uint8_t {
	Resume,   // the re-read header is valid: a race with a writer, carry on with the new bytes
	Abandon,  // drop this buffer level (return to the caller buffer, or end the submission)
	Exit      // stop with kBadExitName: KEEL_CP_BAD_PACKET=exit, or more than max abandoned buffers
};
inline constexpr const char* kBadExitName = "cp-bad-packets"; // the named exit reason (lead wires it into ExitReason)

class BadPacketPolicy {
  public:
	explicit BadPacketPolicy(BadMode mode = BadMode::Abandon, uint32_t max_abandoned = 16) noexcept : mode_(mode), max_(max_abandoned) {}
	// first = verdict that failed; reread = verdict after settle + one re-read of that header. Counts and decides.
	BadAction OnBad(const Verdict& first, const Verdict& reread) noexcept;
	[[nodiscard]] uint32_t Rereads() const noexcept { return reread_.load(std::memory_order_relaxed); }
	[[nodiscard]] uint32_t Abandoned() const noexcept { return abandoned_.load(std::memory_order_relaxed); }
	[[nodiscard]] uint32_t Max() const noexcept { return max_; }
	[[nodiscard]] BadMode Mode() const noexcept { return mode_; }

  private:
	BadMode               mode_;
	uint32_t              max_;
	std::atomic<uint32_t> reread_ {0};
	std::atomic<uint32_t> abandoned_ {0};
};

// Log text for an abandoned buffer: header, reason, offset, buffer address, up to 8 words before and 16 after. Returns length
// written (always NUL-terminated, truncated to cap).
struct BadReport {
	uint64_t buffer_addr;
	uint32_t offset_words;
	uint32_t level; // buffer stack depth
	Reason   reason;
};
int FormatBadReport(char* out, size_t cap, const BadReport& rep, std::span<const uint32_t> buffer) noexcept;

} // namespace Keel::Cp::decode

#endif // KEEL_CP_DECODE_H_
