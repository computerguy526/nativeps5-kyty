// SPDX-License-Identifier: GPL-2.0-only
// keel_cp stub (lead). Owner: part shadow. Replace with the real interface.
#ifndef KEEL_CP_SHADOW_H_
#define KEEL_CP_SHADOW_H_

#include <cstdint>
#include "keel/cp/ops.h"

namespace Keel::Cp::shadow {

// stub marker so the part links; delete with the first real function
[[nodiscard]] int StubVersion() noexcept;

} // namespace Keel::Cp::shadow

#endif // KEEL_CP_SHADOW_H_
