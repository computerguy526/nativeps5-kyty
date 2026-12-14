// SPDX-License-Identifier: GPL-2.0-only
// Services the ported Kyty handlers (front_handlers.cpp) use, with no Kyty runtime behind them: assertion macros, a log hook, the
// guest-to-host bias. Fatal conditions are valid-stream impossibilities (decode::Validate rejects bad buffers before the front
// sees them); they abort with a message, as Kyty's EXIT does.
#ifndef KEEL_CP_FRONT_COMPAT_H_
#define KEEL_CP_FRONT_COMPAT_H_

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "common/skipInvalid.h"

namespace Keel::Cp {
namespace Pm4 = Libs::Graphics::Pm4; // hides Keel::Pm4 (keel/pm4.h) inside the ported handlers; include this header after decode.h
[[noreturn]] void FrontFatal(const char* file, int line, const char* what);
void FrontLog(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
// The guest space is host memory at guest + bias (0 in tests). Every address the front keeps is a GUEST address.
uint64_t& FrontGuestBias() noexcept;
template <typename T> [[nodiscard]] inline T* HostPtr(T* guest_valued) noexcept {
	return guest_valued ? reinterpret_cast<T*>(reinterpret_cast<uint64_t>(guest_valued) + FrontGuestBias()) : nullptr;
}
[[nodiscard]] inline uint64_t GuestAddr(const volatile void* host) noexcept {
	return host ? reinterpret_cast<uint64_t>(host) - FrontGuestBias() : 0;
}
bool FrontIsInternalDataPacket(uint32_t cmd_id, const uint32_t* payload);
} // namespace Keel::Cp

#define EXIT_IF(x) ((x) ? ::Keel::Cp::FrontFatal(__FILE__, __LINE__, #x) : (void)0)
#define EXIT(...) ::Keel::Cp::FrontFatal(__FILE__, __LINE__, "EXIT")
#define EXIT_NOT_IMPLEMENTED(x) ((x) ? ::Keel::Cp::FrontFatal(__FILE__, __LINE__, "not implemented: " #x) : (void)0)
#define KYTY_NOT_IMPLEMENTED ::Keel::Cp::FrontFatal(__FILE__, __LINE__, "not implemented")
#define LOGF(...) ::Keel::Cp::FrontLog(__VA_ARGS__)

#define KYTY_PROFILER_DETAIL_FUNCTION() ((void)0)

#endif
