// Test stub of psm_ptrcap.h (NPS5_PSM_PTRCAP, a local diagnosis): psm_compute.mm and psm_memory.mm call into it. The unit tests that compile
// those files do not link the capture itself (it pulls in the bind/shader/format sources); the capture is off here, as it is without the word.
#include "graphics/psm/psm_ptrcap.h"

namespace Libs::Graphics::Psm::PtrCap {
bool Enabled() noexcept { return false; }
bool Capturing() noexcept { return false; }
bool Arm() noexcept { return false; }
void OnDispatch(const ShaderModule&, const StageBindings&, const uint32_t[3], const uint32_t[3], const uint32_t*, uint32_t) noexcept {}
void OnFlip() noexcept {}
} // namespace Libs::Graphics::Psm::PtrCap
