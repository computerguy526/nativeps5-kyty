// SPDX-License-Identifier: GPL-2.0-only
// The one hook the capture recorder needs inside Kyty's guest-memory code: "the front end is about to
// read `size` bytes at guest address `addr`, through `p`". Header only; off = one relaxed load.
#pragma once

#include <atomic>
#include <cstdint>

namespace Keel::Cap {

using ReadHook = void (*)(uint64_t addr, const void* p, uint64_t size);
inline std::atomic<ReadHook> g_read_hook {nullptr};

inline void NoteGuestRead(uint64_t addr, const void* p, uint64_t size) {
	if (const ReadHook h = g_read_hook.load(std::memory_order_relaxed); h != nullptr) {
		h(addr, p, size);
	}
}

} // namespace Keel::Cap
