// SPDX-License-Identifier: GPL-2.0-only
// keel_cp stub (lead). Owner: part back. Replace with the real interface.
#ifndef KEEL_CP_BACK_H_
#define KEEL_CP_BACK_H_

#include <cstdint>
#include "keel/cp/ops.h"

namespace Keel::Cp::back {

// stub marker so the part links; delete with the first real function
[[nodiscard]] int StubVersion() noexcept;

} // namespace Keel::Cp::back

#endif // KEEL_CP_BACK_H_
