// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_CP_OPS_H_
#define KEEL_CP_OPS_H_

// keel_cp ops (design 4.3): what the front emits and the back executes. Keel's own records; they need not match Kyty's layouts
// (shadow.h defines the canonical tuple of each kind, shadow_kyty.cpp projects Kyty's ops onto it). Payloads hold VALUES only,
// never a pointer into parser memory; guest addresses are values. Field sets follow Kyty's CpSeq payloads (cpOps.h) minus the
// thread-mode transport fields (window slots, draw-prep) which Keel does not have.
// Owner: the lead (header changes go through the lead).

#include <cstdint>
#include <type_traits>

namespace Keel::Cp {

enum class OpKind : uint16_t {
	DrawIndex,
	DrawAuto,
	DrawIndirect,
	DrawIndirectMulti,
	DispatchDirect,
	DispatchIndirect,
	EndOfPipe,   // EVENT_WRITE_EOP / EOS (decoded to EndOfPipeOp)
	ReleaseMem,  // RELEASE_MEM body words (back decodes, as Kyty's handler did)
	EventWrite,
	WriteData,
	ReferenceClock,
	DmaData,
	LodStats,
	Flip,
	WaitRegMem,
	WaitFlipDone,
	DumpConstRam,
	// lockstep ops: their result decides the front's parse
	Predication,
	CondExec,
	Branch,
	ReadCheck,    // a guest read the front itself made (address, size, hash of bytes); executing it does nothing
	BundleCompact,
	// transport (not compared by shadow)
	StreamBegin,
	StreamEnd,
	LockstepRead, // a guest read the parser could not prove clean, done by the back in order
	MemSemaphore, // async compute MEM_SEMAPHORE: signal sets / bumps a counter, wait suspends while it is zero (lockstep)
	Count,
};

const char* OpKindName(OpKind k) noexcept; // defined inline at the end

// Ops whose result the front needs before it continues; a suspended result makes the front suspend its packet, which is
// parsed again (and the op emitted again) on the next slice.
[[nodiscard]] constexpr bool IsLockstep(OpKind k) noexcept {
	switch (k) {
		case OpKind::WaitRegMem: case OpKind::WaitFlipDone: case OpKind::Predication: case OpKind::CondExec: case OpKind::Branch:
		case OpKind::MemSemaphore:
		case OpKind::LockstepRead: return true;
		default: return false;
	}
}
[[nodiscard]] constexpr bool IsTransport(OpKind k) noexcept {
	return k == OpKind::StreamBegin || k == OpKind::StreamEnd || k == OpKind::LockstepRead;
}
[[nodiscard]] constexpr bool IsDrawOrDispatch(OpKind k) noexcept {
	return k == OpKind::DrawIndex || k == OpKind::DrawAuto || k == OpKind::DrawIndirect || k == OpKind::DrawIndirectMulti ||
	       k == OpKind::DispatchDirect || k == OpKind::DispatchIndirect || k == OpKind::BundleCompact;
}

// What executing an op returns to the front (lockstep ops).
struct Result {
	bool     suspended = false; // the packet is retried later (a failed wait, a pending query)
	uint64_t value     = 0;     // predication: skip; COND_EXEC: condition != 0; branch: taken
};

inline constexpr uint16_t FlagInheritInstances = 1u << 0u; // draw: instance count from the back's instance state (NUM_INSTANCES)
inline constexpr uint16_t FlagHasSnapshot      = 1u << 1u; // draw/dispatch: `snapshot` names a register snapshot
inline constexpr uint16_t FlagAdvanceEpoch     = 1u << 2u; // a sync-epoch fence packet was parsed since the previous op
inline constexpr uint16_t FlagVerify           = 1u << 3u; // shadow: hash filled

struct OpHeader {
	OpKind   kind      = OpKind::Count;
	uint16_t flags     = 0;
	uint32_t data_size = 0; // inline data bytes after the payload
	uint64_t sequence  = 0; // op number in its queue's stream (the ordering token)
	uint64_t packet    = 0; // packets the front completed in this stream before the emitting packet
	uint64_t dirty     = ~0ull; // draw/dispatch: register groups changed since the previous draw/dispatch (all ones = assume all)
	uint32_t snapshot  = 0;     // register snapshot slot (FlagHasSnapshot); transport, not compared
	uint32_t queue     = 0;
};
static_assert(sizeof(OpHeader) == 40);

// ---- payloads ------------------------------------------------------------------------------------------------------------
struct DrawIndexOp {
	uint64_t index_addr = 0;
	uint32_t index_count = 0, instance_count = 0, index_type_and_size = 0;
	int32_t  base_vertex = 0;
	uint32_t first_instance = 0, render_target_slice_offset = 0, offset_source = 0, reserved = 0;
};
struct DrawAutoOp {
	uint32_t vertex_count = 0, instance_count = 0, first_vertex = 0, first_instance = 0;
	uint32_t offset_source = 0, render_target_slice_offset = 0;
};
inline constexpr uint32_t IndirectFlagIndexed      = 1u << 0u;
inline constexpr uint32_t IndirectFlagSetInstances = 1u << 1u; // apply num_instances first
struct DrawIndirectOp { // DrawIndirect and DrawIndirectMulti
	uint64_t args_base = 0, index_base_addr = 0, count_addr = 0;
	uint32_t data_offset = 0, draw_initiator = 0, index_buffer_size = 0, index_type_and_size = 0;
	uint32_t max_count_or_count = 0, stride = 0, flags = 0, num_instances = 0;
	uint32_t draw_index_sgpr = 0, reserved = 0;
};
struct DispatchDirectOp { uint32_t x = 0, y = 0, z = 0, mode = 0, flags = 0, reserved = 0; };
struct DispatchIndirectOp { uint64_t args_addr = 0; uint32_t mode = 0, flags = 0; };
struct EndOfPipeOp {
	uint64_t dst = 0, value = 0;
	uint32_t cache_policy = 0, event_write_dest = 0, eop_event_type = 0, cache_action = 0, event_index = 0, event_write_source = 0;
	uint32_t interrupt_selector = 0, interrupt_context_id = 0, size = 0 /*4 or 8*/, reserved = 0;
};
struct ReleaseMemOp { uint32_t body[8] {}; };
struct EventWriteOp { uint64_t address = 0; uint32_t event_type = 0, event_index = 0; };
struct WriteDataOp { uint64_t dst = 0; uint32_t dw_num = 0, write_control = 0; }; // dw_num dwords inline
struct ReferenceClockOp { uint64_t dst = 0; uint32_t num_bytes = 0, reserved = 0; };
struct DmaDataOp {
	uint64_t dst = 0, src = 0;
	uint32_t num_bytes = 0;
	uint8_t  engine = 0, dst_sel = 0, dst_cache_policy = 0, src_sel = 0, src_cache_policy = 0, wait_for_previous = 0,
	         write_confirm = 0, block_engine = 0;
	uint32_t reserved = 0;
};
struct LodStatsOp { uint32_t body[4] {}; };
enum class FlipVariant : uint32_t { Plain = 0, Label = 1, LabelInterrupt = 2 };
struct FlipOp {
	int64_t  flip_arg = 0;
	uint64_t dst = 0;
	int32_t  handle = 0, index = 0, flip_mode = 0;
	uint32_t variant = 0, value = 0, eop_event_type = 0, cache_action = 0, reserved = 0;
};
struct WaitRegMemOp { uint64_t addr = 0, ref = 0, mask = 0; uint32_t func = 0, poll = 0, wait_op = 0, size = 0 /*4 or 8*/; };
struct WaitFlipDoneOp { uint32_t video_out_handle = 0, display_buffer_index = 0; uint64_t flip_watermark = UINT64_MAX; };
struct DumpConstRamOp { uint64_t dst = 0; uint32_t offset = 0, dw_num = 0; }; // dw_num dwords inline
struct PredicationOp { uint64_t address = 0; uint32_t condition = 0, op = 0, wait_op = 0, count_in_dwords = 0; };
struct CondExecOp { uint64_t address = 0; };
struct BranchOp { uint64_t compare_addr = 0, mask = 0, reference = 0; uint32_t function = 0, reserved = 0; };
struct ReadCheckOp { uint64_t address = 0, size = 0, hash = 0; };
struct BundleCompactOp { uint32_t user_data[16] {}; };
struct StreamBeginOp { uint64_t submission = 0; uint32_t queue = 0, reserved = 0; };
struct StreamEndOp { uint64_t submission = 0, packets = 0; };
struct MemSemaphoreOp { uint64_t counter_addr = 0; uint32_t signal = 0 /*1 signal, 0 wait*/, write = 0 /*signal: set to 1 instead of +1*/; };
struct LockstepReadOp { uint64_t address = 0, size = 0, destination = 0; };

template <typename T>
inline constexpr bool IsPayload = std::is_trivially_copyable_v<T> && alignof(T) <= 8 && (sizeof(T) % 8) == 0 &&
                                  std::has_unique_object_representations_v<T>;
static_assert(IsPayload<DrawIndexOp> && IsPayload<DrawAutoOp> && IsPayload<DrawIndirectOp> && IsPayload<DispatchDirectOp> &&
              IsPayload<DispatchIndirectOp> && IsPayload<EndOfPipeOp> && IsPayload<ReleaseMemOp> && IsPayload<EventWriteOp> &&
              IsPayload<WriteDataOp> && IsPayload<ReferenceClockOp> && IsPayload<DmaDataOp> && IsPayload<LodStatsOp> &&
              IsPayload<FlipOp> && IsPayload<WaitRegMemOp> && IsPayload<WaitFlipDoneOp> && IsPayload<DumpConstRamOp> &&
              IsPayload<PredicationOp> && IsPayload<CondExecOp> && IsPayload<BranchOp> && IsPayload<ReadCheckOp> &&
              IsPayload<BundleCompactOp> && IsPayload<StreamBeginOp> && IsPayload<StreamEndOp> && IsPayload<LockstepReadOp> && IsPayload<MemSemaphoreOp>);

// Payload size of a kind (0 for Count).
[[nodiscard]] constexpr uint32_t PayloadSize(OpKind k) noexcept {
	switch (k) {
		case OpKind::DrawIndex: return sizeof(DrawIndexOp);
		case OpKind::DrawAuto: return sizeof(DrawAutoOp);
		case OpKind::DrawIndirect: case OpKind::DrawIndirectMulti: return sizeof(DrawIndirectOp);
		case OpKind::DispatchDirect: return sizeof(DispatchDirectOp);
		case OpKind::DispatchIndirect: return sizeof(DispatchIndirectOp);
		case OpKind::EndOfPipe: return sizeof(EndOfPipeOp);
		case OpKind::ReleaseMem: return sizeof(ReleaseMemOp);
		case OpKind::EventWrite: return sizeof(EventWriteOp);
		case OpKind::WriteData: return sizeof(WriteDataOp);
		case OpKind::ReferenceClock: return sizeof(ReferenceClockOp);
		case OpKind::DmaData: return sizeof(DmaDataOp);
		case OpKind::LodStats: return sizeof(LodStatsOp);
		case OpKind::Flip: return sizeof(FlipOp);
		case OpKind::WaitRegMem: return sizeof(WaitRegMemOp);
		case OpKind::WaitFlipDone: return sizeof(WaitFlipDoneOp);
		case OpKind::DumpConstRam: return sizeof(DumpConstRamOp);
		case OpKind::Predication: return sizeof(PredicationOp);
		case OpKind::CondExec: return sizeof(CondExecOp);
		case OpKind::Branch: return sizeof(BranchOp);
		case OpKind::ReadCheck: return sizeof(ReadCheckOp);
		case OpKind::BundleCompact: return sizeof(BundleCompactOp);
		case OpKind::StreamBegin: return sizeof(StreamBeginOp);
		case OpKind::StreamEnd: return sizeof(StreamEndOp);
		case OpKind::LockstepRead: return sizeof(LockstepReadOp);
		case OpKind::MemSemaphore: return sizeof(MemSemaphoreOp);
		default: return 0;
	}
}
[[nodiscard]] constexpr uint32_t Align8(uint32_t n) noexcept { return (n + 7u) & ~7u; }
[[nodiscard]] constexpr uint32_t RecordSize(uint32_t payload, uint32_t data) noexcept {
	return static_cast<uint32_t>(sizeof(OpHeader)) + payload + Align8(data);
}

// The sink the front emits into (the real one is the op ring of sched; tests use a vector).
class OpSink {
public:
	virtual ~OpSink() = default;
	// Encodes header + payload + inline data; returns the sequence number. May block for ring space (thread mode).
	virtual uint64_t Emit(const OpHeader& h, const void* payload, const void* data) = 0;
};

// A decoded record (valid until the consumer advances).
struct OpView {
	const OpHeader* header  = nullptr;
	const uint8_t*  payload = nullptr;
	const uint8_t*  data    = nullptr;
	template <typename T> [[nodiscard]] const T& As() const noexcept { return *reinterpret_cast<const T*>(payload); }
	[[nodiscard]] OpKind   Kind() const noexcept { return header->kind; }
	[[nodiscard]] uint32_t DataSize() const noexcept { return header->data_size; }
};

inline const char* OpKindName(OpKind k) noexcept {
	static const char* const names[] = {"DrawIndex", "DrawAuto", "DrawIndirect", "DrawIndirectMulti", "DispatchDirect", "DispatchIndirect",
	    "EndOfPipe", "ReleaseMem", "EventWrite", "WriteData", "ReferenceClock", "DmaData", "LodStats", "Flip", "WaitRegMem",
	    "WaitFlipDone", "DumpConstRam", "Predication", "CondExec", "Branch", "ReadCheck", "BundleCompact", "StreamBegin", "StreamEnd",
	    "LockstepRead", "MemSemaphore", "Count"};
	return static_cast<uint32_t>(k) <= static_cast<uint32_t>(OpKind::Count) ? names[static_cast<uint32_t>(k)] : "?";
}

} // namespace Keel::Cp

#endif // KEEL_CP_OPS_H_
