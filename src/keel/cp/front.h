// SPDX-License-Identifier: GPL-2.0-only
// keel_cp front (design 2, 4): the register state machine. Step(Execution&) parses one packet (or pops a finished buffer), updates
// FrontState and emits Ops into an OpSink. No renderer, no waits: a lockstep op (wait, predication, COND_EXEC, branch) suspends the
// packet; the owner executes the op and hands the answer back with Answer(), then Steps again (the packet is parsed again and takes
// the answer). Guest reads the front makes itself (register-indirect pairs) go through GuestReader.
// Behaviour is Kyty's reference front (FrontMode::Reference of command_processor/commandProcessor.h): handlers are ported
// from pm4Handlers.cpp (front_handlers.cpp) and the front methods from graphicsRun.cpp.
#ifndef KEEL_CP_FRONT_H_
#define KEEL_CP_FRONT_H_

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <memory>
#include <vector>

#include "keel/cp/decode.h"
#include "keel/cp/front_state.h"
#include "keel/cp/ops.h"

namespace Keel::Cp {

class GuestReader {
public:
	virtual ~GuestReader() = default;
	// Reads `size` guest bytes (in order, after whatever the back owes). False: stopping.
	virtual bool Read(uint64_t guest_addr, uint64_t size, void* dst) = 0;
	// Before a bad header is re-read: let writers and the GPU catch up on that address (design 4.6). Default: nothing.
	virtual void Settle(const void* /*where*/) {}
	// Uncompleted GPU work owns some of these guest bytes (Renderer::is_gpu_written). Default: never.
	virtual bool GpuOwes(uint64_t /*guest_addr*/, uint64_t /*size*/) { return false; }
};

// Argument records of the draw front methods (Kyty's DrawIndexArgs / DrawAutoArgs / IndirectDrawRegisters, values only).
enum class ContextStateOperation : uint32_t { Clear = 0, Push = 1, Pop = 2, PushClear = 3 };
enum class DrawOffsetSource : uint8_t { DrawState, IndirectArgs };
struct DrawIndexArgs {
	uint32_t         index_count = 0;
	const void*      index_addr = nullptr; // a GUEST address held as a pointer value (never dereferenced by the front)
	uint32_t         instance_count = 0;
	uint32_t         index_type_and_size = 0;
	int32_t          base_vertex = 0;
	uint32_t         first_instance = 0;
	DrawOffsetSource offset_source = DrawOffsetSource::DrawState;
	uint32_t         render_target_slice_offset = 0;
};
struct DrawAutoArgs {
	uint32_t         vertex_count = 0, instance_count = 0, first_vertex = 0, first_instance = 0;
	DrawOffsetSource offset_source = DrawOffsetSource::DrawState;
	uint32_t         render_target_slice_offset = 0;
};
struct IndirectDrawRegisters { uint32_t vertex_offset, instance_offset, index_offset; };

struct FrontConfig {
	bool read_check = false;                            // emit a ReadCheck op for each front read (shadow)
	bool guest_sync_barriers = false;                   // KYTY_PM4_BARRIERS=guest (off under psm): ACQUIRE_MEM also emits a CS partial flush
	bool indirect_draw_index = true;                    // KYTY_INDIRECT_DRAW_INDEX: DRAW_INDIRECT_MULTI carries its draw-index SGPR
	bool skip_invalid = true;                           // KYTY_SKIP_INVALID: unknown register entries are skipped, not fatal
	bool drop_stale_reg_lists = false;                  // KYTY_DROP_STALE_REG_LISTS
	bool aa_mask_coverage = false;                      // KYTY_AA_MASK_COVERAGE
	bool alpha_to_mask = true;                          // KYTY_ALPHA_TO_MASK
	bool start_instance_sgpr = true;                    // KYTY_START_INSTANCE_SGPR
	bool indirect_vertex_base = false;                  // KYTY_INDIRECT_VERTEX_BASE
	bool indirect_runs = true;                          // KYTY_INDIRECT_RUNS
	uint32_t zero_header_retries = 4;                   // a zero header mid-buffer is "not written yet": the slice suspends and retries this many times, then the level is abandoned
	bool reread_garbage_lists = true;                   // a SET_*_REG_INDIRECT list with unknown entries is "not written yet": read once more
	bool callee_copy = true;                            // KEEL_CP_CALLEE_COPY (bug fix, default on): an INDIRECT_BUFFER / branch callee the GPU still owes is read in order (GuestReader::Read, which settles) into a copy, as Kyty's CheckCommandBytes; off: parsed in place
	bool (*is_bundle_kernel)(uint64_t cs_code_addr) = nullptr; // BundleCompact stand-in (null: off)
	// KYTY_CONTEXT_CLEAR_DEFAULTS: (context offset, value) pairs a context-state Clear / PushClear loads (empty: the file stays empty).
	std::span<const std::pair<uint32_t, uint32_t>> context_clear_defaults {};
	decode::BadPacketPolicy* bad_policy = nullptr;      // null: the front's own (abandon, 16 buffers)
};

struct Cursor {
	std::span<const uint32_t> commands;
	uint32_t                  offset_dw = 0;
	std::shared_ptr<const std::vector<uint32_t>> copy; // the words `commands` points into when the callee was read in order (callee_copy)
};

// One command stream being parsed (a submission's buffer chain).
struct Execution {
	std::vector<Cursor>       stack;
	std::span<const uint32_t> next_buffer;
	std::shared_ptr<const std::vector<uint32_t>> next_copy; // owner of next_buffer's words when it is a copy
	bool                      chain = false, suspended = false, made_progress = false;
	uint64_t                  packets = 0;       // packets completed in this stream
	uint32_t                  bad_packets = 0;   // buffer levels abandoned for a bad header
	uint32_t                  zero_retries = 0;  // consecutive suspensions on a zero header at the same spot
	bool                      exit_requested = false; // the bad-packet policy says: stop with decode::kBadExitName
	[[nodiscard]] bool Done() const noexcept { return stack.empty(); }
};

class Front {
public:
	Front(OpSink& sink, GuestReader& reader, uint32_t queue, const FrontConfig& config = {});

	void BeginStream(Execution& e, std::span<const uint32_t> root);
	// One step: pops a finished buffer, or processes one packet. False: the parse stops here (the packet suspended).
	[[nodiscard]] bool Step(Execution& e);
	// Runs Step until the stream ends or suspends; true = the stream ended.
	[[nodiscard]] bool Run(Execution& e);
	// The answer of a lockstep op the front emitted (completed result; a suspended result is not handed back).
	void Answer(OpKind kind, uint64_t value) { answer_kind_ = kind; answer_value_ = value; answered_ = true; }

	[[nodiscard]] const FrontConfig& Config() const noexcept { return cfg_; }
	void NoteIndirectReread() { ++indirect_rereads_; }
	void NoteIndirectUnknownAfterReread() { ++indirect_garbage_; }
	[[nodiscard]] uint64_t IndirectRereads() const noexcept { return indirect_rereads_; }
	[[nodiscard]] uint64_t IndirectGarbage() const noexcept { return indirect_garbage_; }
	[[nodiscard]] decode::BadPacketPolicy& BadPolicy() noexcept { return cfg_.bad_policy != nullptr ? *cfg_.bad_policy : own_policy_; }
	FrontState&       State() noexcept { return s_; }
	const FrontState& State() const noexcept { return s_; }
	void CopyState(const Front& from) { s_ = from.s_; }
	[[nodiscard]] uint64_t Unsupported() const noexcept { return unsupported_; }

	// ---- the handler-facing interface (same names as Kyty's CommandProcessor front) ----
	using FlipInfo = FrontState::Flip;
	Libs::Graphics::HW::Context&    GetCtx() { return s_.ctx; }
	Libs::Graphics::HW::UserConfig& GetUcfg() { return s_.ucfg; }
	Libs::Graphics::HW::Shader&     GetShCtx() { return s_.sh; }
	void Reset();
	void ApplyContextStateOperation(ContextStateOperation op);
	void SetUserDataMarker(Libs::Graphics::HW::UserSgprType t) { s_.user_data_marker = t; }
	[[nodiscard]] Libs::Graphics::HW::UserSgprType GetUserDataMarker() const { return s_.user_data_marker; }
	void SetIndexType(uint32_t v) { s_.index_type_and_size = v & 0x3u; }
	void SetIndexBaseAddress(uint64_t v) { s_.index_base_addr = v; }
	void SetIndexBufferSize(uint32_t v) { s_.index_buffer_size = v; }
	void SetDrawIndirectArgsBaseAddress(uint64_t v) { s_.draw_indirect_args_base_addr = v; s_.indirect.Set(0u, v); }
	void SetDispatchIndirectArgsBaseAddress(uint64_t v) { s_.dispatch_indirect_args_base_addr = v; s_.indirect.Set(1u, v); }
	[[nodiscard]] uint64_t GetDispatchIndirectArgsBaseAddress() const { return s_.dispatch_indirect_args_base_addr; }
	void NoteIndirectDispatchSkipped(uint32_t data_offset);
	void SetNumInstances(uint32_t n);
	void DrawIndex(const DrawIndexArgs& args);
	void DrawIndexOffset(uint32_t index_offset, uint32_t index_count);
	void DrawIndexAuto(const DrawAutoArgs& args);
	void GetLodStats(const uint32_t* body);
	void DrawIndirect(uint32_t data_offset, IndirectDrawRegisters registers, uint32_t draw_initiator, bool indexed,
	                  uint32_t records = 1);
	void DrawIndirectMulti(uint32_t data_offset, uint32_t max_count_or_count, const volatile uint32_t* count_addr,
	                       uint32_t stride_in_bytes, IndirectDrawRegisters registers, uint32_t draw_initiator,
	                       bool indexed, int32_t draw_index_sgpr = -1);
	void WriteAtEndOfPipe32(uint32_t cache_policy, uint32_t event_write_dest, uint32_t eop_event_type, uint32_t cache_action,
	                        uint32_t event_index, uint32_t event_write_source, void* dst, uint32_t value, uint32_t interrupt_selector,
	                        uint32_t interrupt_context_id = 0);
	void WriteAtEndOfPipe64(uint32_t cache_policy, uint32_t event_write_dest, uint32_t eop_event_type, uint32_t cache_action,
	                        uint32_t event_index, uint32_t event_write_source, void* dst, uint64_t value, uint32_t interrupt_selector,
	                        uint32_t interrupt_context_id = 0);
	void Flip();
	void Flip(void* dst, uint32_t value);
	void FlipWithInterrupt(uint32_t eop_event_type, uint32_t cache_action, void* dst, uint32_t value);
	void SetFlip(const FlipInfo& f) { s_.flip = f; }
	void SetFlipWatermark(uint64_t w) { s_.flip_watermark = w; }
	void ReleaseMem(const uint32_t* body);
	void DispatchDirect(uint32_t x, uint32_t y, uint32_t z, uint32_t mode);
	void DispatchIndirect(uint64_t args_addr, uint32_t mode);
	void WaitFlipDone(uint32_t handle, uint32_t index);
	void NotePssrSkipped() { ++unsupported_; }
	void TriggerEvent(uint32_t event_type, uint32_t event_index, uint64_t event_address = 0);
	[[nodiscard]] bool CondExec(uint64_t address);
	[[nodiscard]] bool Branch(uint64_t compare_addr, uint64_t mask, uint64_t reference, uint32_t function);
	[[nodiscard]] const uint32_t* ReadRegisterPairs(uint64_t address, uint32_t num_regs);
	void ResetDeCe();
	void SetCeComplete(bool c) { s_.ce_complete = c; }
	void WaitCe();
	void WaitDeDiff(uint32_t diff);
	void WaitForRewind(bool valid);
	void IncrementDe() { s_.de_count++; }
	void IncrementCe() { s_.ce_count++; }
	void WriteConstRam(uint32_t offset, const uint32_t* src, uint32_t dw_num);
	void DumpConstRam(uint32_t* dst, uint32_t offset, uint32_t dw_num);
	template <typename T> void WaitRegMem(uint32_t func, const T* addr, T ref, T mask, uint32_t poll, uint32_t wait_op);
	void MemSemaphore(uint64_t* counter, bool signal, bool write); // no op kind yet: counted in Unsupported()
	void WriteData(uint32_t* dst, const uint32_t* src, uint32_t dw_num, uint32_t write_control);
	void WriteReferenceClock(uint64_t dst_address, uint32_t num_bytes);
	void DmaData(uint8_t engine, uint8_t dst_sel, uint8_t dst_cache_policy, uint64_t dst, uint8_t src_sel, uint8_t src_cache_policy,
	             uint64_t src, uint32_t num_bytes, uint8_t wait_for_previous, uint8_t write_confirm, uint8_t block_engine);
	void SetPredication(uint32_t condition, uint32_t op, uint32_t wait_op, const volatile void* address, uint32_t count_in_dwords);
	[[nodiscard]] bool ShouldSkipPredicatedPackets() const { return s_.predicate_skip; }
	void ProcessIndirectBuffer(std::span<const uint32_t> commands, bool chain);
	// A callee at a guest address (INDIRECT_BUFFER, COND_EXEC / branch targets): parsed in place, or (callee_copy) read in order
	// into a copy when the GPU still owes some of its bytes.
	void CallIndirect(uint64_t guest_addr, uint32_t num_dw, bool chain);
	[[nodiscard]] uint64_t CalleeCopies() const noexcept { return callee_copies_; }
	void SuspendPm4() { exec_->suspended = true; }
	[[nodiscard]] bool IsReferenceFront() const { return true; }

	// dirty mask: registers [first, first+count) of a space were written
	enum class Space { Cx, Sh, Uc };
	void MarkDirty(Space space, uint32_t first, uint32_t count);
	void MarkDirtyAll() { s_.dirty = kAllGroups; }
	void MarkGroups(uint64_t mask) { s_.dirty |= mask; }

private:
	OpSink&          sink_;
	GuestReader&     reader_;
	FrontConfig      cfg_;
	uint32_t         queue_;
	FrontState       s_;
	Execution*       exec_ = nullptr;
	std::vector<uint32_t> pairs_;
	bool             answered_ = false;
	OpKind           answer_kind_ = OpKind::Count;
	uint64_t         answer_value_ = 0;
	uint64_t         unsupported_ = 0;
	uint16_t         pending_flags_ = 0;
	uint64_t         indirect_rereads_ = 0, indirect_garbage_ = 0;
	uint64_t         callee_copies_ = 0;
	decode::BadPacketPolicy own_policy_;

	Result Submit(OpKind kind, const void* payload, const void* data = nullptr, uint32_t data_size = 0);
	[[nodiscard]] bool IndirectDrawOp(uint32_t data_offset, uint32_t draw_initiator, bool indexed, DrawIndirectOp& op);
	template <typename T> void WriteAtEndOfPipe(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*, T, uint32_t, uint32_t);
};

// Dirty group of a register (regs_groups.inc); kGroupOther for an unlisted one.
[[nodiscard]] uint32_t RegisterGroup(Front::Space space, uint32_t offset) noexcept;

} // namespace Keel::Cp
#endif // KEEL_CP_FRONT_H_
