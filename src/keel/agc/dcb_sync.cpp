// SPDX-License-Identifier: GPL-2.0-only
// Keel AGC (workstream D): a port of the matching functions of src/libs/agc.cpp (Kyty). The
// bytes they write must stay equal to Kyty's; tests/keel/KeelAgcDiffTests.cpp checks that.
#include "keel/agc/internal.h"

namespace Keel::Agc {

uint32_t* AgcDcbEventWrite(CommandBuffer* buf, uint8_t event_type,
                                         const volatile void* address) {

	KEEL_AGC_NOT_IMPL(buf == nullptr);
	KEEL_AGC_NOT_IMPL(event_type > 0x3fu);

	const bool addressed_event = ((event_type & 0xfeu) == 0x38u);
	auto*      cmd             = buf->AllocateDW(addressed_event ? 4u : 2u);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	cmd[0] = KEEL_PM4(addressed_event ? 4u : 2u, Pm4::IT_EVENT_WRITE, 0u);

	if (event_type == 7u || event_type == 15u || event_type == 16u) {
		cmd[1] = 0x400u | event_type;
	} else if (addressed_event) {
		auto addr = Guest::Addr(address);

		cmd[1] = 0x100u | event_type;
		cmd[2] = static_cast<uint32_t>(addr) & 0xfffffff8u;
		cmd[3] = static_cast<uint32_t>(addr >> 32u);
	} else {
		cmd[1] = event_type & 0x3fu;
	}

	return cmd;
}

uint64_t AgcDcbEventWriteGetSize(uint8_t event_type) {

	return (event_type & 0xfeu) == 0x38u ? 16u : 8u;
}

uint32_t* AgcAcbEventWrite(CommandBuffer* buf, uint8_t event_type,
                                         const volatile void* /*address*/) {
	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(2);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KEEL_PM4(2, Pm4::IT_EVENT_WRITE, 0u);
	cmd[1] = (static_cast<uint32_t>(event_type) & 0x3fu) | (event_type == 7u ? 0x400u : 0u);

	return cmd;
}

uint32_t* AgcDcbAcquireMem(CommandBuffer* buf, uint8_t engine, uint32_t cb_db_op,
                                         uint32_t gcr_cntl, const volatile void* base,
                                         uint64_t size_bytes, uint32_t poll_cycles) {

	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(8);

	if (cmd == nullptr) {
		KEEL_AGC_ERR( "\t failed to allocate acquire_mem packet\n");
		return nullptr;
	}

	constexpr uint64_t address_mask = 0xffffffffffffull;
	const auto         vaddr        = Guest::Addr(base);
	// Cover the byte range in 256-byte units, bounded by the 48-bit address space.
	const auto size = std::min((((vaddr & 0xffu) + size_bytes) & address_mask) + 0xffu,
	                           (address_mask & ~uint64_t {0xff}) - vaddr) >> 8u;
	cmd[0] = KEEL_PM4(8, Pm4::IT_ACQUIRE_MEM, 0u);
	cmd[1] = (static_cast<uint32_t>(engine) << 31u) | (cb_db_op & 0x06007fc0u);
	cmd[2] = static_cast<uint32_t>(size);
	cmd[3] = static_cast<uint32_t>((size >> 32u) & 0xffu);
	cmd[4] = static_cast<uint32_t>(vaddr >> 8u);
	cmd[5] = static_cast<uint32_t>(vaddr >> 40u);
	cmd[6] = std::min(poll_cycles >> 4u, 0xffffu);
	cmd[7] = gcr_cntl & 0x7ffffu;

	return cmd;
}

uint32_t AgcDcbAcquireMemGetSize() {

	return 8u * 4u;
}

uint32_t* AgcAcbAcquireMem(CommandBuffer* buf, uint32_t gcr_cntl,
                                         const volatile void* base, uint64_t size_bytes,
                                         uint32_t poll_cycles) {
	return AgcDcbAcquireMem(buf, 0, 0, gcr_cntl, base, size_bytes, poll_cycles);
}

uint32_t AgcAcbAcquireMemGetSize() {

	return AgcDcbAcquireMemGetSize();
}

uint32_t* AgcDcbCondExec(CommandBuffer* buf, const volatile uint32_t* address,
                                       uint32_t num_dwords) {


	if (buf == nullptr || address == nullptr) {
		KEEL_AGC_ERR( "\t invalid arguments\n");
		return nullptr;
	}
	if ((Guest::Addr(address) & 0x3u) != 0) {
		KEEL_AGC_ERR( "\t condExec command address is not 4-byte aligned\n");
		return nullptr;
	}
	if (num_dwords > 0x3fffu) {
		KEEL_AGC_ERR( "\t condExec range is too large: %" PRIu32 "\n", num_dwords);
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(5);

	if (cmd == nullptr) {
		KEEL_AGC_ERR( "\t failed to allocate condExec packet\n");
		return nullptr;
	}

	auto addr = Guest::Addr(address);

	cmd[0] = KEEL_PM4(5, Pm4::IT_COND_EXEC, 0u);
	cmd[1] = static_cast<uint32_t>(addr) & 0xfffffffcu;
	cmd[2] = static_cast<uint32_t>(addr >> 32u);
	cmd[3] = 0;
	cmd[4] = num_dwords & 0x3fffu;

	return cmd;
}

uint32_t AgcDcbCondExecGetSize() {

	return 20;
}

uint32_t* AgcAcbCondExec(CommandBuffer* buf, const volatile uint32_t* address,
                                       uint32_t num_dwords) {
	return AgcDcbCondExec(buf, address, num_dwords);
}

uint32_t AgcAcbCondExecGetSize() {

	return AgcDcbCondExecGetSize();
}

uint32_t* AgcAcbJump(CommandBuffer* buf, uint8_t cache_policy,
                                   const uint32_t* target, uint32_t size_in_dwords) {
	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(4);
	if (cmd == nullptr) {
		return nullptr;
	}

	auto target_address = Guest::Addr(target);
	cmd[0]              = KEEL_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0u);
	cmd[1]              = static_cast<uint32_t>(target_address) & ~0x3u;
	cmd[2]              = static_cast<uint32_t>(target_address >> 32u);
	cmd[3] = 0x0f900000u | ((static_cast<uint32_t>(cache_policy) & 0x3u) << 28u) |
	         (size_in_dwords & 0xfffffu);

	return cmd;
}

uint32_t AgcAcbJumpGetSize() {
	return 0x10u;
}


} // namespace Keel::Agc
