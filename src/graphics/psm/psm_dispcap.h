#ifndef KYTY_GRAPHICS_PSM_DISPCAP_H_
#define KYTY_GRAPHICS_PSM_DISPCAP_H_

// psm (diagnosis, local runs only): NPS5_PSM_DISPCAP=<dir> captures the EXACT state before and after chosen compute dispatches
// (any kernel), for the headless replay tests/psm/val/cs_replay.mm (wolverine-kernels-2026-12-19.md section 4). Off unless the
// word is set: the cost then is nothing (Wants() is one relaxed load that is false; the bind notes test one bool a stage).
//   NPS5_PSM_DISPCAP_KERNELS=<hash>[:n][,...]   the kernels (CompiledShaderInfo::shader_hash) and how many dispatches of each
//                                               to take in the captured frame (default 4)
//   NPS5_PSM_DISPCAP_WHEN=<hash>                arm at the first dispatch of that kernel (that frame is captured from there on)
//   hash b1 (KERNELS or WHEN) = any ray-tracing kernel (BVH instructions): call expansions get a new hash when
//   their callees move in guest memory, so a run cannot name them in advance (wolvk3).
//   NPS5_PSM_DISPCAP_AT=<present>[,...]         capture the frames that begin after these presents
//   <dir>/ARM                                   (touch it) capture the next frame
//   NPS5_PSM_DISPCAP_PICK=first|spread          spread: n samples spread over the kernel's dispatches of the frame (the previous
//                                               frame's count), so different objects; default first
//   NPS5_PSM_DISPCAP_MAXMB=2048                 page bytes per file before pages are left out (a NOTE says so)
//   NPS5_PSM_DISPCAP_BINDLOG=<hash>[,...]       in a captured frame, the binding table (BIND records, no payload, no waits) of
//                                               EVERY dispatch of these kernels (hazard table: tools-host/dispcap_hazard.py)
// Exactness: a chosen dispatch is never held (Sync::HoldDispatch) and is quiesced: Sync::WaitIdle(), its bindings resolve
// (noted: psm_bind.mm), its images are read back by blits and the GPU is waited for again, guest memory (psm's buffers are
// windows over it) is read on the CPU with the GPU idle = PRE; the stage is resolved again (the argument block belonged to the
// committed tick), the dispatch is encoded alone, WaitIdle, guest memory and written images again = POST. Guest memory = every
// page a buffer binding covers, plus every page of the BDA table for a module that reads guest pointers; only pages that
// changed since the file's last record of them are written. The frame hitches: fine for a diagnostic.
// One file per captured frame: <dir>/dispcap_<present>.dispcap (psm_dispcap_format.h). Game content: local, never in git.

#include <cstdint>
#include <span>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm::DispCap {

enum class Want : uint8_t { No, Full, BindOnly };

// The word is set (read once).
[[nodiscard]] bool Enabled() noexcept;
// The list (KERNELS/WHEN) names RayKernels.
[[nodiscard]] bool WantsRayAlias() noexcept;
// NPS5_PSM_DISPCAP_RT_MINGROUPS=<n> (default 0): RayKernels takes only dispatches of at least n groups (direct ones).
[[nodiscard]] uint64_t RayMinGroups() noexcept;
// psm_compute, per dispatch about to resolve its bindings. Counts the dispatch for PICK=spread and may arm (WHEN).
[[nodiscard]] Want Wants(uint64_t hash) noexcept;
// The hash a capture list names for alias `RayKernels`: any program with BVH instructions.
inline constexpr uint64_t RayKernels = 0xb1;

// --- bind notes (psm_bind.mm): only between BeginNotes and EndNotes of a wanted dispatch ---
extern bool g_noting;
[[nodiscard]] inline bool Noting() noexcept {
	return g_noting;
}
void BeginNotes();
void EndNotes();
// The binding being resolved (ResolveStage's loop): slots from `first_slot` are its elements.
void NoteBinding(uint32_t kind, uint32_t first_slot);
void NoteBuffer(uint32_t slot, uint64_t guest, uint64_t bytes, bool written, const uint32_t vsharp[4]);
void NoteNull(uint32_t slot);
void NoteUpload(uint32_t slot, std::span<const uint32_t> words);
void NoteLds(uint32_t slot, uint64_t bytes);
#ifdef __OBJC__
void NotePlain(uint32_t slot, id<MTLBuffer> buffer);
void NoteImage(uint32_t slot, id<MTLTexture> view, bool written, const uint32_t tsharp[8]);
void NoteSampler(uint32_t slot, MTLSamplerDescriptor* descriptor);
#endif

// --- the dispatch (psm_compute DispatchImpl) ---
struct DispatchInfo {
	uint64_t                     hash = 0, key = 0, spirv_digest = 0;
	uint32_t                     flags = 0, workgroup[3] = {1, 1, 1};
	const std::vector<uint32_t>* spirv = nullptr;
	bool                         uses_bda = false, indirect = false;
	uint32_t                     groups[3] = {}, threads[3] = {}, lds_dwords = 0;
	uint32_t                     budget[4] = {0, 0, 0, 0xffffffffu};
	std::vector<uint32_t>        push;
};
// BindOnly: DISPATCH + BIND records of the notes. Full: also the PRE state; waits for the GPU (twice). The caller resolves
// the stage again after a Full one.
void Pre(const DispatchInfo& info, Want want);
// After the dispatch was encoded (Full only): waits for the GPU and writes the POST state. `gpu_counts`: the guard's counts of
// an indirect dispatch (null: direct).
void Post(const uint32_t* gpu_counts);
// A Full Pre whose dispatch is not encoded after all.
void Abandon();
// psm_memory FrameEnd: ends a captured frame (writes and closes its file) / starts an armed one.
void OnFlip() noexcept;

} // namespace Libs::Graphics::Psm::DispCap

#endif
