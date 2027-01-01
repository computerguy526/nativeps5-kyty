// Test stub of psm_dispcap.h (NPS5_PSM_DISPCAP, a local diagnosis): psm_compute.mm, psm_bind.mm and psm_memory.mm call into it. The unit tests that
// compile those files do not link the capture itself; the capture is off here, as it is without the word.
#include "graphics/psm/psm_dispcap.h"

namespace Libs::Graphics::Psm::DispCap {
bool g_noting = false;
bool Enabled() noexcept { return false; }
Want Wants(uint64_t) noexcept { return Want::No; }
void BeginNotes() {}
void EndNotes() {}
void NoteBinding(uint32_t, uint32_t) {}
void NoteBuffer(uint32_t, uint64_t, uint64_t, bool, const uint32_t[4]) {}
void NoteNull(uint32_t) {}
void NoteUpload(uint32_t, std::span<const uint32_t>) {}
void NoteLds(uint32_t, uint64_t) {}
void NotePlain(uint32_t, id<MTLBuffer>) {}
void NoteImage(uint32_t, id<MTLTexture>, bool, const uint32_t[8]) {}
void NoteSampler(uint32_t, MTLSamplerDescriptor*) {}
void Pre(const DispatchInfo&, Want) {}
void Post(const uint32_t*) {}
void Abandon() {}
void OnFlip() noexcept {}
} // namespace Libs::Graphics::Psm::DispCap
