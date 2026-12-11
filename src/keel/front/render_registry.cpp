// SPDX-License-Identifier: GPL-2.0-only
#include "keel/render.h"

#include <atomic>

namespace Keel {
namespace {
std::atomic<const Renderer*> g_renderer {nullptr};
}
void            SetRenderer(const Renderer* renderer) noexcept { g_renderer.store(renderer, std::memory_order_release); }
const Renderer* Current() noexcept { return g_renderer.load(std::memory_order_acquire); }
} // namespace Keel
