#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_TEXTURE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_TEXTURE_H_

// psmetal: guest textures, samplers and the registry of every guest surface's Metal texture.
//
// One guest surface (an address with its extent/format/layout) has ONE private MTLTexture, shared by
// sampled T#s, storage T#s and CB/DB targets. Textures are MTLStorageModePrivate without
// PixelFormatView, so they stay lossless-compressible; guest bytes reach them through a GPU detile
// (compute, guest buffer -> linear scratch) and a blit.
//
// Uploads of a command buffer are batched into one "upload" command buffer that is committed right
// before it, so a draw's textures never split a render pass:
//   psm_device: CommitUploads() right before [cb commit] of the main command buffer, and
//   BeginCommandBuffer(cb) right after a main command buffer is created (encodes the wait for the
//   uploads of it: an MTLEvent, the two cannot overlap on the GPU).
//
// Targets have RenderTarget|ShaderRead usage, read-only textures ShaderRead: both lossless. The first
// storage use of a surface recreates it with ShaderWrite (which, like PixelFormatView, turns lossless
// compression off: measured 2.6..5x slower sampling on an M4 Pro).
//
// All functions: recording (GPU/CP) thread.

#include "graphics/psm/psm_format.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shaderBindings.h"

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm {

// How a shader uses a T#. ViewUseOf() fills it from the recompiler's image resource.
struct ViewUse {
	enum class Dim : uint8_t { D2, D2Array, D3, D2Ms, D2MsArray }; // MSL texture2d, texture2d_array, ...
	Dim  dim           = Dim::D2;
	bool storage       = false; // written (or read_write) image
	bool atomic        = false; // R32Uint view
	bool atomic64      = false; // a 64-bit atomic on an RG32Uint texture (MSL texture2d<ulong>)
	bool depth_compare = false; // MSL depth2d: a depth-format texture
	bool depth_bits    = false; // a k16UInt T# of a D16 surface, read as UNorm (the shader converts)
	bool identity      = false; // no DST_SEL swizzle (storage, or the shader converts the format)
	bool r128          = false; // 4-dword T#
	bool mip_dynamic   = false; // IMAGE_STORE_MIP: the view keeps every level
	uint8_t mip        = 0;     // storage with mip_count > 1: the single level BASE_LEVEL + mip
	Prospero::TextureNumericClass numeric = Prospero::TextureNumericClass::Float;
	bool operator==(const ViewUse&) const = default;
};
[[nodiscard]] ViewUse ViewUseOf(const ShaderRecompiler::IR::ImageResource& resource);

// A CB/DB target (psmrt) or any other GPU-written surface.
struct SurfaceDesc {
	uint64_t               address = 0; // guest address of the surface base (mip 0, slice 0)
	Prospero::BufferFormat format  = Prospero::BufferFormat::kInvalid; // TargetFormatInfo::guest_format
	Prospero::TileMode     tile    = Prospero::TileMode::kRenderTarget;
	uint32_t               width = 1, height = 1;
	uint32_t               depth   = 1; // > 1 with volume
	uint32_t               layers  = 1, levels = 1, samples = 1;
	bool                   volume  = false;
	bool                   is_depth   = false; // Depth16Unorm / Depth32Float
	bool                   is_stencil = false; // the stencil plane (Stencil8), at its own address
};

struct TextureStats {
	uint64_t lookups = 0, hits = 0, textures = 0, texture_bytes = 0, views = 0, samplers = 0;
	uint64_t uploads = 0, upload_bytes = 0, upload_ns = 0, gpu_detiles = 0, linear_uploads = 0;
	uint64_t target_hits = 0, target_copies = 0, recreates = 0, null_binds = 0, unsupported = 0;
	uint64_t renames = 0;
	uint64_t staging_waits = 0, upload_retries = 0;
	uint64_t snapshots = 0; // rewritten textures copied on the CPU at record time
	uint64_t memory_uploads = 0; // targets taken from guest memory again (NoteMemoryWritten)
	uint64_t shape_misses = 0; // T#s resolved to guest memory while a target of another shape lived there
	uint64_t kept         = 0; // small GPU-written surfaces a write next to them did not touch
	uint64_t grown_kept   = 0; // NPS5_PSM_GROW_KEEPS_WRITTEN: GPU-written images that grew and kept their texels
	uint64_t alias_fresh = 0, alias_copies = 0; // targets over memory another target wrote since
	uint64_t dropped_idle = 0, dropped_stale = 0, dropped_bytes = 0; // textures freed, unused
	uint64_t dropped_rewritten = 0; // ... of those, because every page of the memory was stored to (NPS5_PSM_TARGET_REWRITTEN)
	uint64_t dropped_reached = 0; // ... of those below, because a newer target reaches into their memory from outside (NPS5_PSM_TARGET_REACHED)
	// Of the targets that left: drawn again later / asked for by a T# again later, [0] all drawn over, [1] reached from outside.
	uint64_t drop_redrawn[2] {}, drop_sampled[2] {};
	uint64_t dropped_targets = 0, dropped_target_bytes = 0; // ... of unused targets whose memory others were drawn over
	uint64_t trim_grown = 0; // made again with finer levels (a T# asked for them)
	uint64_t published = 0, published_bytes = 0; // PublishTarget
};
[[nodiscard]] TextureStats GetTextureStats() noexcept; // totals since start
// One line of the difference to the previous call divided by `frames`; returns its length.
int FormatTextureStats(char* out, int size, uint32_t frames);
// At a flip: frees textures unused for a long time, drops unmapped ranges.
void TextureFrameEnd();
// psm_sync, for every guest range a dispatch or DMA on the GPU timeline writes through buffers: a
// range that covers a live target replaces its contents at the next use (a clear in memory that
// psm_target did not turn into a pass clear).
void NoteMemoryWritten(uint64_t address, uint64_t size);
// NPS5_PSM_PROVEN_FILL_TAKES_IMAGES=1 (default off): a proven fill's colour images wholly inside it take their memory again
// (psm_metarules.h ProvenFillTakes). Returns how many.
uint32_t NoteProvenFill(uint64_t address, uint64_t size, uint32_t word = 0);
// NPS5_PSM_WRITE_NOTE_ONCE: unchanged = NoteMemoryWritten of a range it was just given changes nothing
// (no surface was made, written, dropped or refreshed since, no new frame). MemoryNoteChanges: how often
// NoteMemoryWritten changed anything (its shadow check).
[[nodiscard]] uint64_t MemoryNoteEpoch();
[[nodiscard]] uint64_t MemoryNoteChanges();
// A dispatch about to be encoded reads [address, +size) as a buffer: when that is the memory of one
// drawn image and nothing newer is in it, its texels go there first. True: they were written.
// over_cpu (NPS5_PSM_PUBLISH_LINEAR): also when the CPU wrote the memory after the image was taken (a sentinel).
bool PublishTarget(uint64_t address, uint64_t size, bool over_cpu = false);
// NPS5_PSM_PUBLISH_LINEAR=1 (psm_publish_linear.h): the linear images a dispatch writes go to guest memory after it.
// psm_compute: BeginLinearWrites() before the dispatch's resources are resolved, PublishLinearWrites() once it is encoded
// (returns how many were put there), CancelLinearWrites() when it is left out. LinearWritesPending(): ranges noted so far.
[[nodiscard]] bool PublishLinearOn();
void               BeginLinearWrites();
[[nodiscard]] int  LinearWritesPending();
uint32_t           PublishLinearWrites();
void               CancelLinearWrites();
// Guest memory unmapped: forget every surface in the range (any thread; applied at the next use).
void TextureUnmap(uint64_t address, uint64_t size);
// Tests: NPS5_PSM_TEX_TRIM after TextureInit.
void TextureTrimForTest(bool trim) noexcept;
// Tests: NPS5_PSM_STAGING_LIMIT_MB in bytes (0: the default).
void TextureStagingLimitForTest(uint64_t bytes) noexcept;
// Tests: NPS5_PSM_GOVERN on/off, and the governor's factor in permille (0: read the real one).
void TextureGovernForTest(bool on, uint32_t permille) noexcept;
// Tests: NPS5_PSM_TARGET_REWRITTEN on/off.
void TextureTargetRewrittenForTest(bool on) noexcept;
// Tests: NPS5_PSM_GROW_KEEPS_WRITTEN on/off.
void TextureGrowKeepsForTest(bool on) noexcept;
// Tests: NPS5_PSM_TARGET_REACHED on/off.
void TextureTargetReachedForTest(bool on) noexcept;
// Tests: NPS5_PSM_TARGET_IDLE_FRAMES (0: off).
void TextureTargetIdleFramesForTest(uint64_t frames) noexcept;
// Tests: NPS5_PSM_TEX_COMPARE_NONDEPTH, NPS5_PSM_TEX_ADDR_CAP, NPS5_PSM_VIEW_CAP (all default off).
void TextureReuseForTest(bool compare_nondepth, uint32_t addr_cap, uint32_t view_cap) noexcept;

#ifdef __OBJC__

// The textures are the cache's (or the null set's): not retained, a draw asks for about ten.
struct TextureRef {
	__unsafe_unretained id<MTLTexture> texture = nil; // the view to bind (nil never: null textures are real 1x1 ones)
	uint64_t       resource_id = 0;   // texture.gpuResourceID._impl, for argument buffers
	__unsafe_unretained id<MTLTexture> base = nil; // the allocation (NoteSampled(ref.base) for feedback loops)
	uint64_t       version     = 0;   // changes when the texture object for this T# is replaced
	bool           null        = false;
	bool           target      = false; // a render target / storage image of the GPU (hazards)
	uint64_t       mark        = 0;     // when the GPU wrote it last (Sync::ImageWriteMark)
	uint8_t        first_level = 0;     // the guest's mip level that the view's level 0 shows
	// The same T# and use give the same answer while TextureStamp() stays, if every use of it in
	// between calls TouchTexture(surface) first (surface null: a null texture, nothing to call).
	bool           stable      = false;
	void*          surface     = nullptr;
	// NPS5_PSM_BIND_PLAN: stable, and no compression data in play (no clear to wait for, no meta to note).
	bool           plannable   = false;
};
// What GetTexture does for a surface it has found: contents brought up to date, its use noted.
// TextureStamp() moves when that replaced the texture.
void TouchTexture(void* surface);
// A "surf" line of a TextureRef's surface (diagnosis: NPS5_PSM_CAPTURE_AFTER_LEVEL).
void LogSurface(const char* what, void* surface);
// Changes whenever a stable answer may; 0: none may be kept now.
[[nodiscard]] uint64_t TextureStamp() noexcept;
// NPS5_PSM_BIND_PLAN (psm_bindplan.h), recording thread. Global: 0 while no plan may be used (strict,
// unmaps or failed uploads pending), else it moves when the guest map changes or any surface is dropped
// (plans hold surface pointers). Generation of a surface / of an address: moves whenever what a T# of
// that address resolves to may (a surface made there, turned target, first written, recreated, its
// first level changed). PlanTouch: TouchTexture, then the surface's serial; 0: it may not be bound
// from a plan now (a target, a mirror's copy, compression data).
[[nodiscard]] uint64_t TexturePlanGlobal() noexcept;
[[nodiscard]] uint64_t TexturePlanSurfaceGen(const void* surface) noexcept;
[[nodiscard]] uint64_t TexturePlanAddressGen(uint64_t address) noexcept;
[[nodiscard]] uint64_t TexturePlanTouch(void* surface);
// The per-address generations are kept only with NPS5_PSM_BIND_PLAN set (rcreview 12-15: with the word off the map grew by
// every address ever moved and nothing read it); a surface's own generation always moves. Tests: track without the word.
void                   TexturePlanTrackAddresses(bool on) noexcept;
[[nodiscard]] size_t   TexturePlanAddressCount() noexcept;
// The guest address of a T# (BASE_ADDRESS).
[[nodiscard]] uint64_t TextureAddressOf(const uint32_t* words) noexcept;
struct TexturePlanCounts {
	uint64_t moves = 0, drops = 0;
};
[[nodiscard]] TexturePlanCounts GetTexturePlanCounts() noexcept;

// The texture for a T# (8 dwords; 4 with use.r128). Uploads or re-uploads guest data when needed.
// Storage use: marks the surface as GPU-written by the current command buffer.
TextureRef GetTexture(const uint32_t* words, const ViewUse& use);
// (Logs.) The compression data a T# names, whether it says compressed, and whether a fast clear of that data or a buffer
// fill of the image's memory is waiting.
struct TextureMetaFacts {
	uint64_t meta = 0, raw_meta = 0;
	bool     compressed = false, clear_waits = false, fill_waits = false;
};
[[nodiscard]] TextureMetaFacts TextureMetaOf(const uint32_t* words, const ViewUse& use);
// The same for a recompiler resource + its descriptor value (StagePrep::resources.images[i]).
// mip: element k of a storage binding with mip_count > 1 (one array element per mip).
inline TextureRef GetTexture(const ShaderRecompiler::IR::ImageResource& resource,
                             const uint32_t* words, uint32_t mip = 0) {
	ViewUse use = ViewUseOf(resource);
	use.mip     = static_cast<uint8_t>(mip);
	return GetTexture(words, use);
}

// A sampler for an S# (4 dwords). Created with supportArgumentBuffers; point: force point filtering
// (SamplerResource::force_point_filtering). Never nil, never freed.
id<MTLSamplerState> GetSampler(const uint32_t* words, bool point = false);
// The descriptor GetSampler makes of an S# (a new object each call; NPS5_PSM_DISPCAP notes it for the replay).
MTLSamplerDescriptor* SamplerDescriptor(const uint32_t* words, bool point = false);
// Its resource id, for argument buffers (recording thread).
MTLResourceID GetSamplerId(const uint32_t* words, bool point = false);
[[nodiscard]] inline uint64_t SamplerResourceId(id<MTLSamplerState> sampler) {
	return sampler.gpuResourceID._impl;
}

// --- render targets (psmrt) -------------------------------------------------------------------
// The texture of a CB/DB surface, created on first use, shared with every T# of the same memory.
// Call it each time a pass binds the target (a hash lookup): the object can change when the surface
// gains a usage (an RT that becomes a storage image) or an extent. *fresh = no content yet (clear
// or dontCare it, nothing to load). Attachment slices/levels: select with the attachment's
// level/slice; no view needed.
// Guest bytes the CPU wrote last are uploaded first (upload command buffer; not fresh). Never ends
// the open pass unless it replaces the object (then EndPass(EndReason::Blit) and a copy).
id<MTLTexture> AcquireTarget(const SurfaceDesc& desc, bool* fresh = nullptr);
// The same, with `usage` added for good (the contents are copied into the new texture once; nil: no such target yet,
// or it cannot be made). NPS5_PSM_MFX_DIRECT: ShaderWrite, so that MetalFX writes the title's target itself.
id<MTLTexture> WidenTarget(const SurfaceDesc& desc, MTLTextureUsage usage);
// Alternative: a texture psmrt made itself becomes the surface's texture.
void RegisterRenderTarget(const SurfaceDesc& desc, id<MTLTexture> texture);
// A pass (or a copy/resolve) wrote the surface: the texture is newer than guest memory.
void MarkTargetWritten(uint64_t address);
// The newest texture at an address (video-out present, resolves, readbacks); nil when none.
id<MTLTexture> FindSurface(uint64_t address);
// Whether the last T# of the image at `address` whose texture is `texture` named `meta` as its compression data.
[[nodiscard]] bool TextureNamesMeta(uint64_t address, id<MTLTexture> texture, uint64_t meta);
// The same, to show on screen: a view of the stored (sRGB-encoded) values with alpha 1.
// swap_red_blue: the display buffer's format is B8G8R8A8 / B10G10R10A2 / B16G16R16A16 (textures keep
// the guest's byte order).
id<MTLTexture> DisplayView(uint64_t address, bool swap_red_blue);

// --- stand-in fills (psm_fills) ---------------------------------------------------------------
// The texture of the surface a T# reads, which the caller is about to write in the main command
// buffer (in a blit encoder): from here on it is newer than guest memory. nil: no such surface, or
// a depth, multisample or block-compressed one.
id<MTLTexture> AcquireForFill(const uint32_t* words, const ViewUse& use);
// A 1x1 (x1) texture of the T#'s format, dimension and component selects that holds one value, for
// a read-only binding. .texture nil: none for this T# (storage, depth compare, multisample,
// block-compressed). The first use clears it in a pass of its own (ends the open pass).
TextureRef StandInTexture(const uint32_t* words, const ViewUse& use, const uint32_t color[4]);
// Clears level 0, slice 0 of a texture with RenderTarget usage to a clear colour given as raw words
// (float bits, or integers for an integer format), in a pass of its own.
bool ClearToWords(id<MTLTexture> texture, const uint32_t color[4]);

// --- command buffers (psm_device) -------------------------------------------------------------
// After Memory::Init.
void TextureInit(id<MTLDevice> device, id<MTLCommandQueue> queue);
// Right after a main command buffer is created.
void BeginCommandBuffer(id<MTLCommandBuffer> cb);
// Right before the main command buffer is committed: commits the upload command buffer, if any.
void CommitUploads();
// Residency: every allocation goes into psmmem's Dynamic residency set (Memory::AddResident); no
// useResource is needed.

#endif // __OBJC__

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_TEXTURE_H_
