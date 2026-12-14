// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_AGC_AGC_H_
#define KEEL_AGC_AGC_H_

// keel_agc: the libSceAgc functions that only write, patch or measure PM4 words (workstream D of
// project Keel). Same names, same C signatures, same bytes as Kyty's src/libs/agc.cpp
// (Libs::Graphics::Gen5), which is the reference: tests/keel/KeelAgcDiffTests.cpp feeds both the same
// random arguments and compares every written word, the cursor movement and the return value.
//
// Guest addresses: pointer arguments and the cursors of a CommandBuffer hold GUEST addresses; the
// functions add Guest::Bias() where they touch bytes (common/guestAddress.h), as Kyty does.
//
// Functions that are NOT here (touch driver or renderer state, call into the guest, wait) are listed
// in keel/agc/nids.h with their reason; the library keeps routing those NIDs to Kyty.

#include <cstddef>
#include <cstdint>

namespace Keel::Agc {

struct ShaderRegister {
	uint32_t offset;
	uint32_t value;
};
static_assert(sizeof(ShaderRegister) == 8);

struct Label {
	volatile uint64_t m_value;
	uint64_t          m_reserved[3];
};
static_assert(sizeof(Label) == 32);

struct MemoryRange {
	void*    m_base;
	uint64_t m_size;
};

enum class ContextStateOperation : uint32_t {
	Clear     = 0,
	Push      = 1,
	Pop       = 2,
	PushClear = 3,
};

// The guest's command buffer descriptor (same layout as Kyty's Gen5::CommandBuffer).
struct CommandBuffer {
	using Callback = bool (*)(CommandBuffer*, uint32_t, void*);

	uint32_t* bottom;
	uint32_t* top;
	uint32_t* cursor_up;
	uint32_t* cursor_down;
	Callback  callback;
	void*     user_data;
	uint32_t  reserved_dw;

	[[nodiscard]] uint64_t GetAvailableSizeDW() const;
	bool                   ReserveDW(uint32_t num_dw);
	// Reserves and advances cursor_up; returns the HOST pointer to the new words, null on failure.
	uint32_t* AllocateDW(uint32_t size_dw);
};

int AgcSetCxRegIndirectPatchSetAddress(uint32_t* cmd, const volatile ShaderRegister* regs);
int AgcSetShRegIndirectPatchSetAddress(uint32_t* cmd, const volatile ShaderRegister* regs);
int AgcSetUcRegIndirectPatchSetAddress(uint32_t* cmd, const volatile ShaderRegister* regs);
int AgcSetCxRegIndirectPatchSetNumRegisters(uint32_t* cmd, uint32_t num_regs);
int AgcSetShRegIndirectPatchSetNumRegisters(uint32_t* cmd, uint32_t num_regs);
int AgcSetUcRegIndirectPatchSetNumRegisters(uint32_t* cmd, uint32_t num_regs);
int AgcSetCxRegIndirectPatchAddRegisters(uint32_t* cmd, uint32_t num_regs);
int AgcSetShRegIndirectPatchAddRegisters(uint32_t* cmd, uint32_t num_regs);
int AgcSetUcRegIndirectPatchAddRegisters(uint32_t* cmd, uint32_t num_regs);
int AgcGetDataPacketPayloadAddress(uint32_t** addr, uint32_t* cmd, int type);
int AgcGetDataPacketPayloadRange(MemoryRange* range, uint32_t* cmd, int type);
int AgcWriteDataPatchSetAddressOrOffset(uint32_t* cmd, uint64_t address_or_offset);
int AgcJumpPatchSetTarget(uint32_t* cmd, const volatile uint32_t* target, uint32_t size_in_dwords);
uint32_t* AgcDcbContextStateOp(CommandBuffer* buf, uint32_t operation);
uint64_t AgcDcbContextStateOpGetSize(uint32_t operation);
void AgcGetIsTrinityMode(uint8_t* result);
uint32_t AgcDriverGetDefaultOwner();
uint32_t AgcDriverGetResourceRegistrationMaxNameLength();
uint32_t AgcDriverInitResourceRegistration();
uint32_t AgcDriverQueryResourceRegistrationUserMemoryRequirements(uint64_t* size_in_bytes);
int AgcDriverRegisterOwner();
int AgcDriverRegisterResource();
int AgcDriverUnregisterOwnerAndResources(uint32_t owner_handle);
int AgcDriverUnregisterResource();
int AgcDriverRegisterWorkloadStream(uint32_t stream_id, const void* stream);
uint32_t* AgcCbNop(CommandBuffer* buf, uint32_t size_in_dwords);
uint32_t AgcCbNopGetSize(uint32_t size_in_dwords);
uint32_t* AgcCbDispatch(CommandBuffer* buf, uint32_t thread_group_x, uint32_t thread_group_y, uint32_t thread_group_z, uint32_t modifier);
uint32_t AgcCbDispatchGetSize();
uint32_t* AgcCbBranch(CommandBuffer* buf, uint8_t mode, uint8_t compare_function, const volatile uint64_t* compare_addr, uint64_t mask, uint64_t reference, uint8_t cache_policy1, const volatile uint32_t* buffer1, uint32_t size_in_dwords1, uint8_t cache_policy2, const volatile uint32_t* buffer2, uint32_t size_in_dwords2);
uint64_t AgcCbBranchGetSize();
int AgcBranchPatchSetThenTarget(uint32_t* cmd, uint8_t cache_policy, const volatile uint32_t* target, uint32_t size_in_dwords);
uint32_t* AgcCbSetShRegisterRangeDirect(CommandBuffer* buf, uint32_t offset, const uint32_t* values, uint32_t num_values);
uint32_t AgcCbSetShRegisterRangeDirectGetSize(uint32_t num_values);
uint32_t* AgcCbSetShRegistersDirect(CommandBuffer* buf, const volatile ShaderRegister* regs, uint32_t num_regs);
uint32_t* AgcCbSetUcRegistersDirect(CommandBuffer* buf, const volatile ShaderRegister* regs, uint32_t num_regs);
uint32_t* AgcCbReleaseMem(CommandBuffer* buf, uint8_t action, uint16_t gcr_cntl, uint8_t dst, uint8_t cache_policy, const volatile Label* address, uint8_t data_sel, uint64_t data, uint16_t gds_offset, uint16_t gds_size, uint8_t interrupt, uint32_t interrupt_ctx_id);
uint32_t AgcCbQueueEndOfPipeActionGetSize();
int AgcDebugRaiseException(uint32_t exception_id);
uint32_t* AgcAcbResetQueue(CommandBuffer* buf, uint32_t op);
uint32_t* AgcDcbResetQueue(CommandBuffer* buf, uint32_t op, uint32_t state);
uint32_t* AgcDcbWaitUntilSafeForRendering(CommandBuffer* buf, uint32_t video_out_handle, uint32_t display_buffer_index);
uint32_t* AgcAcbWaitUntilSafeForRendering(CommandBuffer* buf, uint32_t video_out_handle, uint32_t display_buffer_index);
uint32_t* AgcDcbSetWorkloadsActive(CommandBuffer* buf, uint32_t stream_id, const uint32_t* workload_ids, uint32_t workload_count);
uint32_t* AgcDcbSetWorkloadComplete(CommandBuffer* buf, uint32_t stream_id, uint32_t workload_id);
uint32_t* AgcDcbSetShRegisterDirect(CommandBuffer* buf, ShaderRegister reg);
uint32_t* AgcDcbSetCxRegisterDirect(CommandBuffer* buf, ShaderRegister reg);
uint32_t AgcDcbSetCxRegisterDirectGetSize();
uint32_t* AgcDcbSetUcRegisterDirect(CommandBuffer* buf, ShaderRegister reg);
uint32_t* AgcDcbSetCxRegistersIndirect(CommandBuffer* buf, const volatile ShaderRegister* regs, uint32_t num_regs);
uint64_t AgcDcbSetCxRegistersIndirectGetSize();
uint32_t* AgcDcbSetShRegistersIndirect(CommandBuffer* buf, const volatile ShaderRegister* regs, uint32_t num_regs);
uint64_t AgcDcbSetShRegistersIndirectGetSize();
uint64_t AgcDcbSetUcRegistersIndirectGetSize();
uint32_t* AgcDcbSetUcRegistersIndirect(CommandBuffer* buf, const volatile ShaderRegister* regs, uint32_t num_regs);
uint32_t* AgcDcbSetIndexSize(CommandBuffer* buf, uint8_t index_size, uint8_t cache_policy);
uint32_t* AgcDcbSetIndexBuffer(CommandBuffer* buf, uint64_t index_addr);
uint32_t* AgcDcbSetIndexCount(CommandBuffer* buf, uint32_t index_count);
uint32_t* AgcDcbSetNumInstances(CommandBuffer* buf, uint32_t num_instances);
uint32_t AgcDcbSetNumInstancesGetSize();
uint32_t* AgcDcbDrawIndex(CommandBuffer* buf, uint32_t index_count, const volatile void* index_addr, uint64_t modifier);
uint32_t AgcDcbDrawIndexGetSize();
uint32_t* AgcDcbDrawIndexMultiInstanced(CommandBuffer* buf, uint32_t instance_count, const volatile void* object_ids, const volatile void* index_addr, uint32_t index_count, uint64_t modifier);
uint32_t AgcDcbDrawIndexMultiInstancedGetSize();
int AgcJumpPatchSetTarget_0300(uint32_t* cmd, uint64_t arg1, const volatile uint32_t* target, uint32_t size_in_dwords, uint64_t arg4, uint64_t arg5);
uint32_t* AgcDcbDrawIndexAuto(CommandBuffer* buf, uint32_t index_count, uint64_t modifier);
uint32_t AgcDcbDrawIndexAutoGetSize();
uint32_t* AgcDcbDrawIndexOffset(CommandBuffer* buf, uint32_t index_offset, uint32_t index_count, uint64_t modifier);
uint32_t AgcDcbDrawIndexOffsetGetSize();
uint32_t* AgcDcbSetBaseIndirectArgs(CommandBuffer* buf, uint32_t shader_type, const volatile void* indirect_base_addr);
uint32_t* AgcDcbDrawIndirect(CommandBuffer* buf, uint32_t data_offset_in_bytes, uint64_t modifier);
uint32_t AgcDcbDrawIndirectGetSize();
uint32_t* AgcDcbDrawIndirectMulti(CommandBuffer* buf, uint32_t data_offset_in_bytes, uint32_t count_indirect, uint32_t max_count_or_count, const volatile void* count_addr, uint32_t stride_in_bytes, uint64_t modifier);
uint32_t* AgcDcbDrawIndexIndirect(CommandBuffer* buf, uint32_t data_offset_in_bytes, uint64_t modifier);
uint32_t* AgcDcbDrawIndexIndirectMulti(CommandBuffer* buf, uint32_t data_offset_in_bytes, uint32_t count_indirect, uint32_t max_count_or_count, const volatile void* count_addr, uint32_t stride_in_bytes, uint64_t modifier);
uint32_t* AgcDcbDispatchIndirect(CommandBuffer* buf, uint32_t data_offset_in_bytes, uint32_t flags);
uint32_t AgcDcbDispatchIndirectGetSize();
uint32_t* AgcDcbEventWrite(CommandBuffer* buf, uint8_t event_type, const volatile void* address);
uint64_t AgcDcbEventWriteGetSize(uint8_t event_type);
uint32_t* AgcDcbAcquireMem(CommandBuffer* buf, uint8_t engine, uint32_t cb_db_op, uint32_t gcr_cntl, const volatile void* base, uint64_t size_bytes, uint32_t poll_cycles);
uint32_t AgcDcbAcquireMemGetSize();
uint32_t* AgcAcbEventWrite(CommandBuffer* buf, uint8_t event_type, const volatile void* address);
uint32_t* AgcAcbAcquireMem(CommandBuffer* buf, uint32_t gcr_cntl, const volatile void* base, uint64_t size_bytes, uint32_t poll_cycles);
uint32_t AgcAcbAcquireMemGetSize();
uint32_t* AgcAcbCondExec(CommandBuffer* buf, const volatile uint32_t* address, uint32_t num_dwords);
uint32_t AgcAcbCondExecGetSize();
uint32_t* AgcAcbJump(CommandBuffer* buf, uint8_t cache_policy, const uint32_t* target, uint32_t size_in_dwords);
uint32_t AgcAcbJumpGetSize();
uint32_t* AgcAcbRewind(CommandBuffer* buf, uint8_t initial_state, uint8_t offload);
uint32_t* AgcAcbWaitRegMem(CommandBuffer* buf, uint8_t size, uint8_t compare_function, uint8_t cache_policy, const volatile void* address, uint64_t reference, uint64_t mask, uint32_t poll_cycles);
uint64_t AgcAcbWaitOnAddressGetSize(uint8_t size);
uint32_t* AgcAcbMemSemaphore(CommandBuffer* buf, const volatile void* address, uint8_t mailbox, uint8_t signal_type, uint8_t op);
uint32_t* AgcAcbDmaData(CommandBuffer* buf, uint8_t dst, uint8_t dst_cache_policy, uint64_t dst_address_or_offset, uint8_t src, uint8_t src_cache_policy, uint64_t src_address_or_offset_or_immediate, uint32_t num_bytes, uint8_t wait_for_previous, uint8_t write_confirm);
uint32_t* AgcAcbCopyData(CommandBuffer* buf, uint8_t dst, uint8_t dst_cache_policy, uint64_t dst_address, uint8_t src, uint8_t src_cache_policy, uint64_t src_address_or_immediate, uint8_t item_size, uint8_t write_confirm);
uint64_t AgcAcbCopyDataGetSize();
uint32_t* AgcAcbDispatchIndirect(CommandBuffer* buf, const volatile void* indirect_args, uint32_t modifier);
uint32_t* AgcAcbWriteData(CommandBuffer* buf, uint8_t dst, uint8_t cache_policy, uint64_t address_or_offset, const void* data, uint32_t num_dwords, uint8_t increment, uint8_t write_confirm);
uint32_t* AgcAcbSetMarker(CommandBuffer* buf, const char* str, uint32_t color);
uint32_t* AgcAcbPushMarker(CommandBuffer* buf, const char* str, uint32_t color);
uint32_t* AgcAcbPopMarker(CommandBuffer* buf);
uint32_t* AgcDcbStallCommandBufferParser(CommandBuffer* buf);
uint32_t* AgcDcbCopyData(CommandBuffer* buf, uint8_t dst, uint8_t dst_cache_policy, uint64_t dst_address, uint8_t src, uint8_t src_cache_policy, uint64_t src_address_or_immediate, uint8_t item_size, uint8_t write_confirm);
uint64_t AgcDcbCopyDataGetSize();
uint32_t* AgcDcbDmaData(CommandBuffer* buf, uint8_t engine, uint8_t dst, uint8_t dst_cache_policy, uint64_t dst_address_or_offset, uint8_t src, uint8_t src_cache_policy, uint64_t src_address_or_offset_or_immediate, uint32_t num_bytes, uint8_t wait_for_previous, uint8_t write_confirm, uint8_t block_engine);
uint32_t* AgcDcbJump(CommandBuffer* buf, uint8_t mode, uint8_t cache_policy, const uint32_t* target, uint32_t size_in_dwords);
uint32_t AgcDcbJumpGetSize();
uint32_t AgcDcbRewindGetSize();
uint32_t* AgcDcbRewind(CommandBuffer* buf, uint32_t initial_state);
uint32_t* AgcDcbCondExec(CommandBuffer* buf, const volatile uint32_t* address, uint32_t num_dwords);
uint32_t AgcDcbCondExecGetSize();
uint32_t* AgcDcbSetPredication(CommandBuffer* buf, uint8_t condition, uint8_t op, uint8_t wait_op, const volatile void* address, uint32_t count_in_dwords);
uint32_t* AgcDcbSetIndexSize_0600(CommandBuffer* buf, uint32_t arg1, uint32_t arg2, uint32_t arg3);
int AgcDmaDataPatchSetDstAddressOrOffset(uint32_t* cmd, uint64_t dst_address_or_offset);
int AgcDmaDataPatchSetSrcAddressOrOffsetOrImmediate( uint32_t* cmd, uint64_t src_address_or_offset_or_immediate);
uint32_t AgcGetPacketSize(uint32_t* packet);
int AgcSetPacketPredication(uint32_t* packet, uint32_t predication);
int AgcSetRangePredication(uint32_t* start, const volatile uint32_t* end, uint32_t predication);
int AgcSetNop(uint32_t* packet);
int AgcRewindPatchSetRewindState(uint32_t* cmd, uint8_t state);
int AgcCondExecPatchSetEnd(uint32_t* cmd, const volatile uint32_t* buffer);
int AgcCondExecPatchSetCommandAddress(uint32_t* cmd, const volatile uint32_t* command);
uint32_t* AgcDcbWriteData(CommandBuffer* buf, uint8_t dst, uint8_t cache_policy, uint64_t address_or_offset, const void* data, uint32_t num_dwords, uint8_t increment, uint8_t write_confirm);
uint32_t AgcDcbWriteDataGetSize(uint32_t num_dwords);
uint32_t* AgcDcbGetLodStats(CommandBuffer* buf, uint8_t cache_policy, const volatile void* buffer, uint32_t buffer_size_in_bytes, uint32_t reset_count, uint8_t force_reset, uint8_t report_and_reset, uint32_t reporting_interval_in_100k_clocks);
uint32_t* AgcDcbWaitRegMem(CommandBuffer* buf, uint8_t size, uint8_t compare_function, uint8_t op, uint8_t cache_policy, const volatile void* address, uint64_t reference, uint64_t mask, uint32_t poll_cycles);
uint64_t AgcDcbWaitOnAddressGetSize(uint32_t size);
bool AgcIsInternalDataPacket(uint32_t cmd_id, const uint32_t* payload);
uint32_t* AgcDcbSetMarker(CommandBuffer* buf, const char* str, uint32_t color);
uint32_t* AgcDcbPushMarker(CommandBuffer* buf, const char* str, uint32_t color);
uint32_t* AgcDcbPopMarker(CommandBuffer* buf);
int AgcWaitRegMemPatchAddress(uint32_t* cmd, const volatile void* address);
int AgcWaitRegMemPatchReference(uint32_t* cmd, uint64_t reference);
int AgcQueueEndOfPipeActionPatchAddress(uint32_t* cmd, const volatile Label* address);
int AgcQueueEndOfPipeActionPatchData(uint32_t* cmd, uint64_t data);
uint32_t* AgcDcbSetFlip(CommandBuffer* buf, uint32_t video_out_handle, int32_t display_buffer_index, uint32_t flip_mode, int64_t flip_arg);

// Test hook: forget every registered workload stream.
void ResetWorkloadStreams();

} // namespace Keel::Agc

#endif /* KEEL_AGC_AGC_H_ */
