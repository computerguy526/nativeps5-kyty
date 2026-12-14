// SPDX-License-Identifier: GPL-2.0-only
#include "keel/agc/internal.h"

namespace Keel::Agc {

uint64_t CommandBuffer::GetAvailableSizeDW() const {
	// Interpret the signed cursor distance as an unsigned 64-bit DWORD count.
	const auto distance =
	    static_cast<int64_t>(reinterpret_cast<uintptr_t>(cursor_down) -
	                         reinterpret_cast<uintptr_t>(cursor_up));
	const auto available = static_cast<uint64_t>(distance >> 2);
	if (available <= reserved_dw) {
		return 0;
	}
	return available - reserved_dw;
}

bool CommandBuffer::ReserveDW(uint32_t num_dw) {
	const uint64_t remaining = GetAvailableSizeDW();
	if (num_dw > remaining) {
		if (callback == nullptr) {
			KEEL_AGC_ERR("\t command buffer exhausted and has no grow callback: requested = %" PRIu32
			             ", remaining = %" PRIu64 ", reserved_dw = %" PRIu32 "\n",
			             num_dw, remaining, reserved_dw);
			return false;
		}

		// The callback is guest code; a hosted process calls it through the host.
		const auto& env = Env::Get();
		bool        result;
		if (env.call_guest != nullptr) {
			result = (env.call_guest(reinterpret_cast<uint64_t>(callback), Guest::Addr(this),
			                         num_dw + reserved_dw,
			                         reinterpret_cast<uint64_t>(user_data)) &
			          0xffu) != 0;
		} else if (Guest::g_call_guest != nullptr) {
			result = (Guest::CallGuest(reinterpret_cast<uint64_t>(callback), Guest::Addr(this),
			                           num_dw + reserved_dw,
			                           reinterpret_cast<uint64_t>(user_data)) &
			          0xffu) != 0;
		} else {
			result = callback(this, num_dw + reserved_dw, user_data);
		}
		if (!result) {
			KEEL_AGC_ERR("\t command buffer grow callback failed: requested = %" PRIu32
			             ", remaining = %" PRIu64 ", reserved_dw = %" PRIu32 "\n",
			             num_dw, remaining, reserved_dw);
			return false;
		}
		if (GetAvailableSizeDW() < num_dw) {
			KEEL_AGC_ERR("\t command buffer grow callback did not provide enough space: "
			             "requested = %" PRIu32 ", remaining = %" PRIu64 ", reserved_dw = %" PRIu32
			             "\n",
			             num_dw, GetAvailableSizeDW(), reserved_dw);
			return false;
		}
	}
	return true;
}

uint32_t* CommandBuffer::AllocateDW(uint32_t size_dw) {
	if (size_dw == 0 || !ReserveDW(size_dw)) {
		KEEL_AGC_ERR("\t command buffer AllocateDW failed: size_dw = %" PRIu32 "\n", size_dw);
		return nullptr;
	}
	auto* ret_ptr = cursor_up;
	cursor_up += size_dw;
	const auto& env = Env::Get();
	if (env.on_allocate != nullptr) [[unlikely]] {
		env.on_allocate(bottom, top, cursor_up, cursor_down, reserved_dw);
	}
	return Guest::Host(ret_ptr); // the cursors hold guest addresses
}

} // namespace Keel::Agc
