#ifndef KEEL_HOST_KYTY_PAD_BACKEND_H_
#define KEEL_HOST_KYTY_PAD_BACKEND_H_

// The PadBackend over Kyty's controller + SDL (what the shipped relay reads). Library only (not linked into unit tests).
#include "keel/host/padrelay.h"

#include <atomic>

namespace Keel::Host {

// Runs the Keel pad relay until `stop` is set: opens Kyty's pad for the configured user, steps PadRelay every period_us.
// Behaviour of the bridge's inline Relay() (KEEL_HOST=0) otherwise.
void RunKytyPadRelay(const KytyGpuHostCallbacks& host, const std::atomic<bool>& stop, long period_us, const LogFn& log);

} // namespace Keel::Host

#endif
