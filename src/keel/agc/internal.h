// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_AGC_INTERNAL_H_
#define KEEL_AGC_INTERNAL_H_

// Private to src/keel/agc/*.cpp: the shared types, constants and error macros of the AGC library
// functions. The public face is keel/agc/agc.h.

#include "keel/agc/agc.h"
#include "keel/agc/env.h"

#include "common/guestAddress.h"
#include "graphics/guest_gpu/pm4.h"

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <array>
#include <mutex>
#include <span>
#include <vector>

#define KEEL_PM4(len, op, r)   KYTY_PM4(len, op, r)
#define KEEL_PM4_R(cmd_id)     KYTY_PM4_R(cmd_id)
#define KEEL_PM4_LEN(cmd_id)   KYTY_PM4_LEN(cmd_id)

#define KEEL_AGC_ERR(...)      ::Keel::Agc::Env::Error(__VA_ARGS__)
#define KEEL_AGC_NOT_IMPL(x)   ((x) ? ::Keel::Agc::Env::Fatal(#x, __FILE__, __LINE__) : (void)0)
#define KEEL_AGC_EXIT_IF(x)    KEEL_AGC_NOT_IMPL(x)

namespace Keel::Agc {

namespace Pm4 = ::Libs::Graphics::Pm4;

static constexpr int OK = 0;

inline bool is_trinity_mode() {
	return Env::Get().trinity_mode();
}

enum class RegIndirectPacket : uint32_t {
	Cx,
	Sh,
	Uc,
};

inline constexpr uint32_t RegIndirectPacketSizeDw = 5;

inline uint32_t reg_indirect_native_op(RegIndirectPacket type) {
	switch (type) {
		case RegIndirectPacket::Cx: return Pm4::IT_SET_CONTEXT_REG_INDIRECT;
		case RegIndirectPacket::Sh: return Pm4::IT_SET_SH_REG_INDIRECT;
		case RegIndirectPacket::Uc: return Pm4::IT_SET_UCONFIG_REG_INDIRECT;
	}
	return 0;
}

inline uint32_t reg_indirect_pm4_r(RegIndirectPacket type) {
	return (type == RegIndirectPacket::Uc && is_trinity_mode() ? 1u : 0u);
}

inline void reg_indirect_write_packet(uint32_t* cmd, uint64_t vaddr, uint32_t num_regs,
                                      RegIndirectPacket type) {
	cmd[0] = KEEL_PM4(RegIndirectPacketSizeDw, reg_indirect_native_op(type), reg_indirect_pm4_r(type));
	cmd[1] = static_cast<uint32_t>(vaddr) & 0xfffffffcu;
	cmd[2] = static_cast<uint32_t>(vaddr >> 32u);
	cmd[3] = 0x80000000u;
	cmd[4] = num_regs & 0x3fffu;
}

static constexpr int GRAPHICS5_ERROR_INVALID_PACKET = static_cast<int>(0x8a6c000cu);

static constexpr int      GRAPHICS5_DRIVER_ERROR_INVALID_VALUE    = static_cast<int>(0x8a6c0033u);
static constexpr int      GRAPHICS5_DRIVER_ERROR_INVALID_ARGUMENT = static_cast<int>(0x8a6c0035u);

static constexpr uint32_t WORKLOAD_STREAM_RECORD_SIZE      = 32;
static constexpr uint32_t WORKLOAD_ACTIVE_PACKET_SIZE_DW   = 18;
static constexpr uint32_t WORKLOAD_COMPLETE_PACKET_SIZE_DW = 12;
static constexpr uint32_t WORKLOAD_STREAM_MIN_ID           = 1;
static constexpr uint32_t WORKLOAD_STREAM_MAX_ID           = 31;
static constexpr uint32_t WORKLOAD_ID_MAX                  = 63;
static constexpr uint32_t WORKLOAD_ACTIVE_COUNT_MAX        = 63;

// Registered workload streams (AgcDriverRegisterWorkloadStream), read by AgcDcbSetWorkloadsActive.
extern std::mutex g_workload_stream_mutex;
extern uint32_t   g_workload_stream_mask;
extern uint8_t    g_workload_streams[WORKLOAD_STREAM_MAX_ID + 1][WORKLOAD_STREAM_RECORD_SIZE];

static constexpr uint32_t AGC_INTERNAL_DATA_REGISTER            = 0x342u;
static constexpr uint32_t AGC_DRAW_INDIRECT_MULTI_BEGIN_TAG     = 0xc6000008u;
static constexpr uint32_t AGC_DRAW_INDIRECT_MULTI_END_TAG       = 0xc6000000u;
static constexpr uint32_t AGC_WAIT_USER_DATA_BEGIN_32_TAG       = 0xc8010000u;
static constexpr uint32_t AGC_WAIT_USER_DATA_BEGIN_64_TAG       = 0xc8020000u;
static constexpr uint32_t AGC_WAIT_USER_DATA_END_TAG            = 0xc8000000u;
static constexpr uint32_t AGC_MEM_SEMAPHORE_SIGNAL_BEGIN_TAG    = 0xc9010000u;
static constexpr uint32_t AGC_MEM_SEMAPHORE_WAIT_BEGIN_TAG      = 0xc9020000u;
static constexpr uint32_t AGC_MEM_SEMAPHORE_END_TAG             = 0xc9000000u;
static constexpr uint32_t AGC_WAIT_USER_DATA_BEGIN_DW           = 4u;
static constexpr uint32_t AGC_INTERNAL_DATA_PACKET_SIZE_DW      = 3u;

inline void write_agc_internal_data_packet(uint32_t* cmd, uint32_t tag) {
	cmd[0] = KEEL_PM4(AGC_INTERNAL_DATA_PACKET_SIZE_DW, Pm4::IT_SET_UCONFIG_REG, 1u);
	cmd[1] = AGC_INTERNAL_DATA_REGISTER;
	cmd[2] = tag;
}

} // namespace Keel::Agc

#endif /* KEEL_AGC_INTERNAL_H_ */
