// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_AGC_MACROS_H_
#define KEEL_AGC_MACROS_H_

// Shared by every src/keel/agc/*.cpp: error macros, PM4 header macros, the Kyty-compatible error codes.
// (internal.h adds agc.h's types on top; the shader and register-defaults files use Kyty's own
// Shader / ShaderRegister types and therefore must not include agc.h.)

#include "keel/agc/env.h"

#include "common/guestAddress.h"
#include "graphics/guest_gpu/pm4.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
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
static constexpr int GRAPHICS5_ERROR_INVALID_PACKET        = static_cast<int>(0x8a6c000cu);
static constexpr int GRAPHICS5_ERROR_INVALID_SHADER_HALVES = static_cast<int>(0x8a6c0008u);

} // namespace Keel::Agc

#endif /* KEEL_AGC_MACROS_H_ */
