// SPDX-License-Identifier: GPL-2.0-only
// Keel AGC (workstream D): a port of the matching functions of src/libs/agc.cpp (Kyty). The
// bytes they write must stay equal to Kyty's; tests/keel/KeelAgcDiffTests.cpp checks that.
#include "keel/agc/internal.h"

namespace Keel::Agc {

int AgcGetDataPacketPayloadAddress(uint32_t** addr, uint32_t* cmd, int type) {

	KEEL_AGC_NOT_IMPL(addr == nullptr);

	if (type != 0) {
		*addr = Guest::Value(cmd + 2);
		return OK;
	}

	auto cmd_id = cmd[0];
	*addr       = ((~cmd_id & 0x3fff0000u) != 0 ? Guest::Value(cmd + 1) : nullptr);

	return OK;
}

int AgcGetDataPacketPayloadRange(MemoryRange* range, uint32_t* cmd, int type) {

	KEEL_AGC_NOT_IMPL(range == nullptr);
	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	const auto cmd_id = cmd[0];

	if (type != 0) {
		range->m_base = Guest::Value(cmd + 2);
		range->m_size = static_cast<uint64_t>((cmd_id >> 14u) & 0xfffcu);
	} else {
		if ((~cmd_id & 0x3fff0000u) == 0) {
			range->m_base = nullptr;
			range->m_size = 0;
		} else {
			range->m_base = Guest::Value(cmd + 1);
			range->m_size = static_cast<uint64_t>((cmd_id >> 14u) & 0xfffcu) + sizeof(uint32_t);
		}
	}

	return OK;
}

int AgcWriteDataPatchSetAddressOrOffset(uint32_t* cmd, uint64_t address_or_offset) {
	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	auto op = (cmd[0] >> 8u) & 0xffu;
	if (op == Pm4::IT_WRITE_DATA) {
		cmd[2] = static_cast<uint32_t>(address_or_offset & 0xffffffffu);
		cmd[3] = static_cast<uint32_t>((address_or_offset >> 32u) & 0xffffffffu);
		return OK;
	}

	return GRAPHICS5_ERROR_INVALID_PACKET;
}

int AgcJumpPatchSetTarget(uint32_t* cmd, const volatile uint32_t* target,
                                        uint32_t size_in_dwords) {


	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	auto cmd_id = cmd[0];
	auto op     = (cmd_id >> 8u) & 0xffu;


	if (op != Pm4::IT_INDIRECT_BUFFER) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto vaddr = Guest::Addr(target);

	cmd[1] = static_cast<uint32_t>(vaddr & 0xffffffffu);
	cmd[2] = (cmd[2] & 0xffff0000u) | static_cast<uint32_t>((vaddr >> 32u) & 0xffffu);
	cmd[3] = (cmd[3] & 0xfff00000u) | (size_in_dwords & 0xfffffu);

	return OK;
}

[[nodiscard]] static constexpr uint32_t context_state_op_size_dw(uint32_t operation) {
	switch (static_cast<ContextStateOperation>(operation)) {
		case ContextStateOperation::Clear: return 5;
		case ContextStateOperation::Push:
		case ContextStateOperation::Pop: return 27;
		case ContextStateOperation::PushClear: return 32;
		default: return 0;
	}
}

uint32_t* AgcDcbContextStateOp(CommandBuffer* buf, uint32_t operation) {

	const auto size_dw = context_state_op_size_dw(operation);
	if (buf == nullptr || size_dw == 0) {
		return nullptr;
	}

	uint32_t*  first  = nullptr;
	const auto append = [&](uint32_t segment_size_dw) {
		auto* segment = buf->AllocateDW(segment_size_dw);
		if (segment == nullptr) {
			return false;
		}
		std::fill_n(segment, segment_size_dw, 0u);
		if (first == nullptr) {
			first      = segment;
			segment[0] = KEEL_PM4(segment_size_dw, Pm4::IT_NOP, Pm4::R_CONTEXT_STATE);
			segment[1] = operation;
		} else {
			segment[0] = KEEL_PM4(segment_size_dw, Pm4::IT_NOP, Pm4::R_ZERO);
		}
		return true;
	};
	const auto append_save_restore = [&] {
		// The native helper reserves 22 dwords, then emits 5-, 8-, and 9-dword packets.
		return buf->ReserveDW(22) && append(5) && append(8) && append(9);
	};

	// Preserve native packet sizes, allocation boundaries, Push/Pop ordering, and
	// returned first-packet address. The native packets reference process-private state buffers,
	// so their net Cx operation is represented by the first HLE packet and type-3 NOPs.
	bool complete = false;
	switch (static_cast<ContextStateOperation>(operation)) {
		case ContextStateOperation::Clear: complete = append(5); break;
		case ContextStateOperation::Push:
			complete = append_save_restore() && append(3) && append(2);
			break;
		case ContextStateOperation::Pop:
			complete = append(3) && append_save_restore() && append(2);
			break;
		case ContextStateOperation::PushClear:
			complete = append_save_restore() && append(3) && append(2) && append(5);
			break;
		default: break;
	}

	return complete ? first : nullptr;
}

uint64_t AgcDcbContextStateOpGetSize(uint32_t operation) {
	return static_cast<uint64_t>(context_state_op_size_dw(operation)) * sizeof(uint32_t);
}

void AgcGetIsTrinityMode(uint8_t* result) {
	*result = is_trinity_mode();
}

std::mutex g_workload_stream_mutex;
uint32_t   g_workload_stream_mask = 0;
uint8_t    g_workload_streams[WORKLOAD_STREAM_MAX_ID + 1][WORKLOAD_STREAM_RECORD_SIZE] {};

void ResetWorkloadStreams() {
	std::lock_guard lock(g_workload_stream_mutex);
	g_workload_stream_mask = 0;
	std::memset(g_workload_streams, 0, sizeof(g_workload_streams));
}

uint32_t AgcDriverGetDefaultOwner() {

	return 0x8a6c9018u;
}

uint32_t AgcDriverGetResourceRegistrationMaxNameLength() {

	return 0x8a6c9018u;
}

uint32_t AgcDriverInitResourceRegistration() {

	return 0x8a6c9018u;
}

uint32_t 
AgcDriverQueryResourceRegistrationUserMemoryRequirements(uint64_t* size_in_bytes) {

	if (size_in_bytes != nullptr) {
		*size_in_bytes = 0;
	}

	return 0x8a6c9018u;
}

int AgcDriverRegisterOwner() {

	return static_cast<int>(0x8a6c9018u);
}

int AgcDriverRegisterResource() {

	return static_cast<int>(0x8a6c9018u);
}

int AgcDriverUnregisterOwnerAndResources(uint32_t owner_handle) {

	(void)owner_handle;

	return static_cast<int>(0x8a6c9018u);
}

int AgcDriverUnregisterResource() {

	return static_cast<int>(0x8a6c9018u);
}

int AgcDriverRegisterWorkloadStream(uint32_t stream_id, const void* stream) {


	if (stream_id < WORKLOAD_STREAM_MIN_ID || stream_id > WORKLOAD_STREAM_MAX_ID) {
		return GRAPHICS5_DRIVER_ERROR_INVALID_VALUE;
	}

	if (stream == nullptr) {
		return GRAPHICS5_DRIVER_ERROR_INVALID_ARGUMENT;
	}

	std::lock_guard lock(g_workload_stream_mutex);

	const uint32_t stream_bit = 1u << stream_id;
	if ((g_workload_stream_mask & stream_bit) != 0) {
		return GRAPHICS5_DRIVER_ERROR_INVALID_VALUE;
	}

	std::memset(g_workload_streams[stream_id], 0, WORKLOAD_STREAM_RECORD_SIZE);
	std::memcpy(g_workload_streams[stream_id], stream, WORKLOAD_STREAM_RECORD_SIZE);
	g_workload_stream_mask |= stream_bit;

	return OK;
}


} // namespace Keel::Agc
