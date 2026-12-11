// SPDX-License-Identifier: GPL-2.0-only
// keel_cp shadow mode (KEEL_CP=2, design section 6): canonical op tuples, the comparator, a text stream format for cpdiff.
// Pure (no Kyty, no renderer, no logging backend): shadow_kyty.cpp projects Kyty's CpSeq ops onto Tuple and hashes the HW:: register
// files; the tap in graphicsRun.cpp feeds both sides here. Mismatches go to a Report callback (shadow_kyty binds it to
// Keel::Diag::Shadow::Tally, the "[keel-shadow] cp: <N> compared, <M> mismatches" line).
//
// Canonical tuple of an op = what must be equal: kind, packet index, the payload fields in Keel's ops.h layout (values only; Keel's
// layouts have no padding and no transport fields), the inline data (size + hash). Never: sequence, snapshot slot, queue, dirty,
// flags other than the compared ones. Kyty's payloads project onto the same field set minus its transport fields (window, snapshot).
#ifndef KEEL_CP_SHADOW_H_
#define KEEL_CP_SHADOW_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "keel/cp/ops.h"

namespace Keel::Cp::shadow {

inline constexpr uint32_t kMaxPayload = 128;

struct Tuple {
	OpKind   kind         = OpKind::Count;
	uint64_t packet       = 0;           // packets the front completed in the stream before the emitting packet
	uint32_t payload_size = 0;
	uint32_t data_size    = 0;
	uint64_t data_hash    = 0;           // of the inline data bytes (0 when none)
	uint8_t  payload[kMaxPayload] {};
};

[[nodiscard]] uint64_t Hash64(const void* data, size_t n, uint64_t seed = 0) noexcept;

// Ops of the transport kinds (StreamBegin/End, LockstepRead) are never compared.
[[nodiscard]] constexpr bool Compared(OpKind k) noexcept { return !IsTransport(k) && k != OpKind::Count; }

[[nodiscard]] Tuple MakeTuple(OpKind kind, uint64_t packet, const void* payload, uint32_t payload_size, const void* data, uint32_t data_size) noexcept;
[[nodiscard]] Tuple MakeTuple(const OpView& v) noexcept; // a Keel op (header.packet, payload, inline data)

// Named fields of a payload (offsetof/sizeof of ops.h structs). The inline data is not a field.
struct FieldInfo { const char* name; uint32_t offset, size; };
[[nodiscard]] const FieldInfo* Fields(OpKind kind, uint32_t* count) noexcept;

struct Diff {
	enum class Where : uint8_t { None, Kind, Packet, PayloadSize, Field, DataSize, DataHash };
	Where       where = Where::None;
	const char* field = "";     // Where::Field: the first differing field
	uint64_t    a = 0, b = 0;   // the two values (field value, packet number, size, hash)
	[[nodiscard]] bool Equal() const noexcept { return where == Where::None; }
};
[[nodiscard]] Diff Compare(const Tuple& ref, const Tuple& got) noexcept;

// "DrawIndex pkt 12 {index_addr=0x1000 index_count=3 ...} data 0 bytes (hash 0x...)"
[[nodiscard]] std::string Describe(const Tuple& t);
// "field index_count: ref 3 vs got 4" / "kind: ref DrawIndex vs got DrawAuto" ...
[[nodiscard]] std::string Describe(const Diff& d, const Tuple& ref, const Tuple& got);

// ---- register state digest ---------------------------------------------------------------------------------------------------
// shadow_kyty.cpp computes it by walking the HW:: objects field by field (never raw bytes: padding and uninitialised bytes differ).
struct RegsDigest {
	uint64_t hash   = 0;
	uint32_t fields = 0;  // how many field values went into the hash
	[[nodiscard]] bool operator==(const RegsDigest& o) const noexcept { return hash == o.hash && fields == o.fields; }
};
// The mixing both sides use, so a Keel-side register walker produces the same hash from the same values.
[[nodiscard]] constexpr uint64_t Mix(uint64_t h, uint64_t v) noexcept {
	h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
	h *= 0xff51afd7ed558ccdull;
	return h ^ (h >> 33);
}

// ---- dirty mask soundness ---------------------------------------------------------------------------------------------------
// Exact form: group_hash[g] of the register state before and after (front's regs_groups map), every group whose hash changed must
// have its bit in `dirty`. Returns the mask of changed-but-unset groups (0 = sound).
[[nodiscard]] uint64_t UnsoundGroups(uint64_t dirty, const uint64_t* prev_group_hash, const uint64_t* cur_group_hash, uint32_t groups) noexcept;
// Coarse form when only the total hash exists: the register hash changed between two consecutive draw/dispatch ops but dirty == 0.
[[nodiscard]] constexpr bool DirtyCoarseSound(uint64_t dirty, const RegsDigest& prev, const RegsDigest& cur) noexcept {
	return dirty != 0 || prev == cur;
}

// ---- comparator -------------------------------------------------------------------------------------------------------------
// Report: called once per compared item; match true/false, detail only for a mismatch.
using Report = void (*)(void* ctx, bool match, const std::string& detail);

struct Counters {
	uint64_t ops = 0, op_mismatches = 0, regs = 0, regs_mismatches = 0, dirty_unsound = 0, read_divergences = 0, streams = 0, stream_end_mismatches = 0;
	[[nodiscard]] uint64_t Compared() const noexcept { return ops + regs + stream_end_mismatches * 0 + streams * 0; }
	[[nodiscard]] uint64_t Mismatches() const noexcept { return op_mismatches + regs_mismatches + dirty_unsound + stream_end_mismatches; }
};

// One comparator per queue stream pair. Not thread safe (the recorder thread owns it).
class Comparator {
public:
	Comparator(Report report, void* ctx) : report_(report), ctx_(ctx) {}
	void BeginStream(uint64_t stream_id) noexcept { stream_ = stream_id; ++c_.streams; prev_valid_ = false; ops_in_stream_ = 0; stopped_ = false; }
	// ref = Kyty's op (what is executed), got = Keel's reference parse. Returns true when equal. After a mismatch the stream is out of
	// step: further ops of the same stream are ignored until BeginStream.
	bool Op(const Tuple& ref, const Tuple& got);
	// Kyty's stream ended / Keel's stream ended: both must end together.
	void End(bool ref_has_more_ops, bool got_has_more_ops);
	// Register digests at a draw/dispatch op; keel_dirty is the dirty mask of that op (all ones = assume all changed).
	bool Regs(uint64_t packet, const RegsDigest& ref, const RegsDigest& got, uint64_t keel_dirty);
	// A guest read the two fronts made saw different bytes with equal ops before it: a race, counted apart, not a mismatch.
	void ReadDivergence() noexcept { ++c_.read_divergences; stopped_ = true; }
	[[nodiscard]] bool Stopped() const noexcept { return stopped_; }
	[[nodiscard]] const Counters& Totals() const noexcept { return c_; }
	// KEEL_CP_SHADOW_EXIT: true once a mismatch happened (the tap then stops the process).
	[[nodiscard]] bool AnyMismatch() const noexcept { return c_.Mismatches() != 0; }

private:
	void Say(bool match, const std::string& detail);
	Report   report_;
	void*    ctx_;
	Counters c_;
	uint64_t stream_ = 0, ops_in_stream_ = 0;
	RegsDigest prev_regs_;
	bool     prev_valid_ = false, stopped_ = false;
};

// ---- text stream format (cpdiff) --------------------------------------------------------------------------------------------
// "keel-cpops v1" then one line per item:
//   op <kind-name> pkt=<n> psize=<n> payload=<hex> dsize=<n> dhash=<hex>
//   regs pkt=<n> hash=<hex> fields=<n>
// '#' lines are comments. Writers and readers are symmetric; Parse returns false on a malformed line.
inline constexpr const char* kStreamMagic = "keel-cpops v1";
struct Item { bool is_regs = false; Tuple op; uint64_t packet = 0; RegsDigest regs; };
[[nodiscard]] std::string FormatOp(const Tuple& t);
[[nodiscard]] std::string FormatRegs(uint64_t packet, const RegsDigest& d);
[[nodiscard]] bool ParseLine(const std::string& line, Item* out);
struct FirstDiff { bool equal = true; size_t index = 0; std::string text; };
[[nodiscard]] FirstDiff CompareStreams(const std::vector<Item>& a, const std::vector<Item>& b);

} // namespace Keel::Cp::shadow

#endif // KEEL_CP_SHADOW_H_
