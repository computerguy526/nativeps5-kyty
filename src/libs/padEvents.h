// SPDX-License-Identifier: GPL-2.0-only
#pragma once

#include <cstdlib>
#include <cstring>

namespace Libs::Controller {
struct PadData;

inline bool PadEventsEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KEEL_PAD");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

// Called synchronously with a complete snapshot, including once at registration.
// Runs inside the existing controller update. Never call back into SDL or Controller.
// Unregistering waits for any in-flight call before the context can be destroyed.
using PadEvent = void (*)(void*, const PadData&, bool has_sensors);
void SetPadEvent(int handle, PadEvent event, void* context);
} // namespace Libs::Controller
