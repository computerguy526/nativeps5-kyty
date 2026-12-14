#include "graphics/psm/psm_optime.h"
#include "graphics/psm/psm_texture.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_detile.h"
#include "graphics/host_gpu/renderer/image/gbCopyRemap.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_dump.h"
#include "graphics/psm/psm_first_use.h"
#include "graphics/psm/psm_guard.h"
#include "graphics/psm/psm_memgov.h"
#include "graphics/psm/psm_mem_growth.h"
#include "graphics/psm/psm_tex_reuse.h"
#include "hybrid/footprintGovernor.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_stage.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target_internal.h"
#include "graphics/psm/psm_texture_limits.h"
#include "graphics/psm/psm_metarules.h"
#include "graphics/psm/psm_surflog.h"
#include "graphics/psm/psm_cover.h"
#include "graphics/host_gpu/renderer/image/residentTrim.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <string>
#include <cstring>
#include <dlfcn.h>
#include <deque>
#include <map>
#include <tuple>
#include <memory>
#include <mutex>
#include <time.h>
#include <unordered_map>
#include <vector>
#include <xxhash.h>

// psmetal: see psm_texture.h.

namespace Libs::Graphics::Psm {
namespace {

static_assert(MTLPixelFormatRGBA8Unorm == 70 && MTLPixelFormatRG11B10Float == 92 &&
              MTLPixelFormatBC7_RGBAUnorm_sRGB == 153 && MTLPixelFormatDepth32Float == 252 &&
              MTLPixelFormatBC6H_RGBUfloat == 151 && MTLPixelFormatABGR4Unorm == 42);

constexpr uint64_t ChunkBytes      = 16ull << 20u; // staging buffer
constexpr uint64_t SnapshotBytes   = 4ull << 20u;  // re-uploads up to here take the guest bytes at once
constexpr uint64_t SmallStaging    = 1ull << 20u;  // up to here it comes from psmmem's upload ring
constexpr uint64_t StagingLimit    = 128ull << 20u; // more waits for earlier uploads (level loads)
// NPS5_PSM_STAGING_LIMIT_MB=<n> (default 128): a level's first frame uploads ~280 MiB of textures at once; at 128 the
// recording threads stop two or three times in that frame until the GPU has finished earlier uploads (the long frame's
// critical path once the scaler and the windows are made ahead). A higher limit lets the frame be recorded without
// waiting; the extra chunks are idle a frame later and freed by the frame-end trim (staging_keep).
std::atomic<uint64_t> g_staging_limit {StagingLimit};
constexpr uint64_t FlushBytes      = 32ull << 20u; // staging bytes of one upload command buffer
constexpr uint64_t BlockStripBytes = 8ull << 20u;  // CopyBlocks
constexpr uint32_t TargetQuiet     = 3;           // frames without a GPU write before guest bytes count again

// --- surfaces ------------------------------------------------------------------------------------

struct View {
	uint32_t       format = 0;
	uint32_t       type   = 0;
	uint16_t       level = 0, levels = 1, slice = 0, slices = 1;
	SwizzleInfo    swizzle;
	id<MTLTexture> texture   = nil;
	uint64_t       use_frame = 0, use_tick = 0;
};

// A texture a surface was renamed away from, kept for the next rename (no allocation, no residency
// change when the CPU rewrites a texture every frame).
struct Spare {
	id<MTLTexture>    texture = nil;
	std::vector<View> views;
	uint64_t          serial = 0, tick = 0;
};

struct Surface {
	uint64_t          uid = 0;
	uint64_t          plan_gen = 0; // NPS5_PSM_BIND_PLAN: moves with what a T# of `address` resolves to (MovedAt)
	TextureLayoutDesc layout;
	uint64_t          address = 0;
	uint64_t          size    = 0; // guest bytes
	// Texture memory (NPS5_PSM_TEX_TRIM): `texture` holds the guest levels from `first` on, the ones
	// its T#s can sample; `live`: the guest bytes of those (from the start). A target holds all.
	uint32_t          first   = 0;
	uint64_t          live    = 0;
	uint32_t          samples = 1;
	uint32_t          bytes   = 0; // per element
	uint32_t          block   = 1;
	bool              is_depth = false, is_stencil = false;
	bool              target   = false; // may be written by the GPU
	uint32_t          pixel_format = 0;
	UploadTransform   transform    = UploadTransform::None;

	id<MTLTexture>    texture = nil;
	MTLTextureUsage   usage   = MTLTextureUsageUnknown;
	uint64_t          texture_bytes = 0;
	uint64_t          serial        = 0; // of `texture`
	std::vector<View> views;
	std::vector<Spare> spares;

	// NPS5_PSM_TARGET_REWRITTEN: the page counters of its memory when it had been idle a while (use_frame of that moment).
	std::vector<uint64_t> idle_pages;
	std::vector<uint64_t> armed_pages; // NPS5_PSM_TARGET_REUPLOAD_LOG: the page counters at the frame's first GPU write
	uint64_t              idle_pages_use = 0;
	bool     has_content = false; // uploaded or written
	bool     gpu_written = false; // the texture is newer than guest memory
	bool     memory_newer = false; // a buffer write covered all of its guest bytes since (a memory clear)
	uint64_t proven_take  = 0;     // NPS5_PSM_PROVEN_FILL_TAKES_IMAGES: frame + 1 of the take not uploaded yet (log)
	bool     proven_clear = false; // =2: at its next use, cleared with proven_word in order instead of read from memory
	uint32_t proven_word  = 0;
	uint64_t proven_logged = 0;    // frame + 1 of its last take line (one per image per 300 frames)
	uint64_t write_serial = 0;    // order of the GPU writes over all surfaces
	uint64_t alias_checked_write = 0; // NPS5_PSM_ALIAS_CLEAR_ALL: g.next_write when last checked
	uint64_t write_mark   = 0;    // Sync::ImageWriteMark of the last one
	uint64_t write_frame  = 0;
	uint64_t acquired     = 0;    // order of AcquireTarget
	uint64_t version      = 0;    // Memory::Version of the bytes in `texture`
	uint64_t epoch        = 0;    // Memory::Epoch when version was checked
	uint64_t stamp        = 0;    // Memory::Stamp of all its bytes, taken before version (0: none)
	uint64_t kept_hash    = 0;    // of its guest bytes at the last GPU write (0: not kept, SharesPages)
	uint64_t check_tick   = 0;
	uint64_t check_frame  = 0;
	uint64_t use_tick     = 0;
	uint64_t use_frame    = 0;
	// A live target of another extent over the same tiling rows (dynamic resolution, a sub-rectangle):
	// this texture is a copy of the shared texels, remade when the target was written.
	uint32_t upload_retries = 0;
	bool     uploaded       = false; // once: the next upload is a rewrite
	uint64_t mirror_uid    = 0;
	uint64_t mirror_serial = 0;
	uint64_t published     = 0; // the write_serial whose texels are in guest memory (PublishTarget)
	uint8_t  dropped_kind = 0; // DropOverwritten took its texture and nothing used it since: 1 all drawn over, 2 reached from outside
	uint64_t meta = 0; // where a T# of it that has compression keeps the compression data (DCC); 0: none
	bool     meta_alpha_msb = false;
	std::shared_ptr<const DetilePlan> plan;
};

// What a T# asks for.
struct Wanted {
	TextureLayoutDesc layout;
	uint64_t          address = 0;
	uint32_t          samples = 1;
	PixelFormatInfo   format;
	// view
	uint32_t base_level = 0, level_count = 1, base_layer = 0, layer_count = 1;
	uint32_t dst_sel = 0xfac;
};

struct Key {
	uint32_t words[8];
	uint32_t use[2];
	bool     operator==(const Key& o) const { return std::memcmp(this, &o, sizeof(Key)) == 0; }
};
struct KeyHash {
	size_t operator()(const Key& key) const {
		uint64_t h = 0x9e3779b97f4a7c15ull;
		uint64_t w[5];
		std::memcpy(w, &key, sizeof(w));
		for (const auto v: w) {
			h = (h ^ v) * 0xff51afd7ed558ccdull;
			h ^= h >> 32u;
		}
		return static_cast<size_t>(h);
	}
};
struct Entry {
	Surface*                           surface = nullptr; // null: a null texture
	uint64_t                           serial  = 0;       // surface->serial of the view
	uint64_t                           epoch   = 0;       // g.registry_epoch
	bool                               storage = false;
	bool                               shared  = false; // several live targets share the address
	uint8_t                            first_level = 0; // TextureRef::first_level
	__unsafe_unretained id<MTLTexture> view    = nil; // owned by surface->views / the surface / null set
	uint64_t                           resource_id = 0;
	bool                               says_meta = false; // the T# says whether the image has compression, and where
	uint64_t                           meta      = 0;
};

struct Pending {
	uint64_t                          address = 0, size = 0;
	id<MTLTexture>                    texture = nil;
	std::shared_ptr<const DetilePlan> plan;
	UploadTransform                   transform = UploadTransform::None;
	bool                              zero_short = false;
	uint64_t                          staging   = 0;
	uint64_t                          surface   = 0; // Surface::uid
	Memory::UploadRef                 snapshot; // the guest bytes as they were (nil: read by the GPU)
};

struct Staging {
	id<MTLBuffer>                      buffer = nil;
	uint64_t                           offset = 0;
	std::shared_ptr<std::atomic<bool>> busy; // cleared when the command buffer completed (null: ring)
};

struct Chunk {
	id<MTLBuffer>                      buffer = nil;
	uint64_t                           size   = 0;
	std::shared_ptr<std::atomic<bool>> busy   = std::make_shared<std::atomic<bool>>(false);
};

struct State {
	id<MTLDevice>       device = nil;
	id<MTLCommandQueue> queue  = nil;

	std::unordered_map<uint64_t, std::vector<std::unique_ptr<Surface>>> surfaces; // by address
	std::unordered_map<Key, Entry, KeyHash>                             entries;
	uint64_t entries_cleared = 1; // times, for whoever keeps an Entry*
	std::unordered_map<uint64_t, id<MTLTexture>>                        nulls;
	uint64_t registry_epoch = 1;
	uint64_t next_id = 1, next_serial = 1, next_write = 1, next_acquire = 1;
	// NPS5_PSM_BIND_PLAN (psm_bindplan.h): generations per address (MovedAt), surfaces dropped.
	std::unordered_map<uint64_t, uint64_t> plan_addresses;
	uint64_t                               plan_counter = 0, plan_drops = 0, plan_moves = 0;
	uint64_t frame = 1;
	// Surfaces that stopped counting a buffer write over them (memory_newer cleared) other than by a
	// new write serial; with next_id, next_write, registry_epoch and frame: MemoryNoteEpoch.
	uint64_t note_epoch = 1;
	uint64_t note_changes = 0; // what NoteMemoryWritten changed (MemoryNoteChanges)

	// uploads
	FirstUse::Options first_use;
	struct ZeroBlit {
		id<MTLTexture> texture = nil;
		uint32_t       bytes   = 0;
		uint32_t       block   = 1;
		bool           volume  = false;
	};
	std::vector<id<MTLTexture>> clear_targets;
	std::vector<ZeroBlit>       zero_blit_textures;
	id<MTLBuffer>               zero_blit_buffer = nil;
	std::vector<Pending>  pending;
	uint64_t              pending_staging = 0;
	std::vector<Chunk>    chunks;
	id<MTLSharedEvent>    ready      = nil; // main command buffers wait on it
	uint64_t              ready_next = 0;
	bool                  ready_open = false; // a main command buffer waits for ready_next
	id<MTLSharedEvent>    order      = nil;   // upload command buffers, one after the other
	uint64_t              order_next = 0;
	id<MTLFence>          fence      = nil; // detile -> copy inside an upload command buffer

	// Upload command buffers the GPU has not completed.
	std::shared_ptr<std::atomic<int>> in_flight = std::make_shared<std::atomic<int>>(0);
	struct Sent {
		id<MTLCommandBuffer>               cb = nil;
		std::shared_ptr<std::atomic<bool>> busy;
	};
	std::deque<Sent> sent; // those that hold a staging chunk

	// Surfaces whose upload failed on the GPU (out of memory): uploaded again at their next use.
	std::mutex                                 failed_lock;
	std::vector<std::pair<uint64_t, uint64_t>> failed; // address, uid
	std::atomic<bool>                          failed_flag {false};

	std::mutex                                 unmap_lock;
	std::vector<std::pair<uint64_t, uint64_t>> unmaps;
	std::atomic<bool>                          unmap_flag {false};

	// Every surface with .target (rebuilt when registry_epoch moves): overlap tests.
	std::vector<Surface*> targets;
	uint64_t              targets_epoch = 0;

	TextureStats stats;
	// What buffer writes covered last, by address (NoteMemoryWritten): the first use of a target over it
	// starts from those bytes.
	struct MemoryFill {
		uint64_t size = 0, write = 0, frame = 0; // write: next_write then
	};
	std::unordered_map<uint64_t, MemoryFill> fills;
	bool         fresh_memory = true;  // NPS5_PSM_FRESH_MEMORY
	bool         may_commit   = false; // in a binder's lookup: an upload may commit the open tick
	bool         alias_fresh = true;
	bool         min_lod     = true;
	bool         memory_over_targets = true;
	bool         strict      = false;
	bool         rt_reupload = false;
	uint64_t     budget      = 0;
	bool         trim        = true;
	uint32_t     mip_skip = 0, mip_skip_min = 1024; // KYTY_TEX_MIP_SKIP, as the shipped renderer's
	// Read-only textures no one looked up for a while leave (TextureFrameEnd).
	uint64_t     idle_ns = 0, stale_ns = 0;
	uint64_t     target_idle_ns = 0; // a target none of whose memory is its own any more
	uint64_t     target_snap_ns = 0; // NPS5_PSM_TARGET_REWRITTEN: idle this long, its pages are counted
	bool         target_rewritten = false;
	bool         keep_partial = false; // NPS5_PSM_TARGET_KEEP_PARTIAL
	bool         grow_keeps = false;   // NPS5_PSM_GROW_KEEPS_WRITTEN
	uint64_t     target_idle_frames = 0; // NPS5_PSM_TARGET_IDLE_FRAMES: a dead target leaves after this many frames unused (0: by time only)
	bool         target_reached   = false; // NPS5_PSM_TARGET_REACHED: an idle target a newer one was drawn into from outside leaves
	bool         govern = false;       // NPS5_PSM_GOVERN: the footprint governor's factor scales the caches
	TexReuse::Config reuse;            // NPS5_PSM_TEX_COMPARE_NONDEPTH / TEX_ADDR_CAP / VIEW_CAP (all default off)
	uint64_t     compare_nondepth_lookups = 0; // ResolveSurface calls with use.depth_compare && !w.format.depth
	uint64_t     addr_cap_evictions       = 0;
	uint64_t     view_cap_evictions       = 0;
	std::atomic<uint32_t> forced_permille {0}; // tests: a factor in place of the governor's
	std::deque<std::pair<uint64_t, uint64_t>> times; // (frame, time), once in 16 frames
	struct Kept { // the guest bytes of a surface with a kept_hash
		uint64_t lo = 0, hi = 0;
	};
	std::vector<Kept> kept; // a few
};
State& G() {
	static auto* state = new State;
	return *state;
}

// NPS5_PSM_COVER_SLACK (psm_cover.h).
uint32_t CoverSlack() {
	static const uint32_t slack = static_cast<uint32_t>(std::clamp<int64_t>(EnvInt("NPS5_PSM_COVER_SLACK", 1000), 0, 4000));
	return slack;
}

// NPS5_PSM_SURF_LOG (psm_surflog.h).
SurfLog::Window& SurfWindow() {
	static SurfLog::Window w = [] {
		SurfLog::Window v;
		v.Init(std::getenv("NPS5_PSM_SURF_LOG"), std::getenv("NPS5_PSM_SURF_LOG_AT"), EnvInt("NPS5_PSM_SURF_LOG_FRAMES", 6));
		return v;
	}();
	return w;
}
unsigned long long SurfPresent() {
	return static_cast<unsigned long long>(GetCounters().presents.load(std::memory_order_relaxed));
}
void SurfLine(const char* what, const Surface& s) {
	PSM_LOG("surf p%llu f%llu %s: #%llu 0x%llx+0x%llx %ux%ux%u pf %u fmt %u tile %u%s%s%s%s%s wf %llu uf %llu acq %llu ws %llu meta %llx",
	        SurfPresent(), (unsigned long long)G().frame, what, (unsigned long long)s.uid, (unsigned long long)s.address,
	        (unsigned long long)s.size, s.layout.width, s.layout.height, s.layout.volume ? s.layout.depth : s.layout.layers,
	        s.pixel_format, uint32_t(s.layout.format), uint32_t(s.layout.tile), s.target ? " target" : " read-only",
	        s.gpu_written ? " gpu" : "", s.has_content ? " content" : " empty", s.memory_newer ? " memnewer" : "",
	        s.texture == nil ? " notex" : "", (unsigned long long)s.write_frame, (unsigned long long)s.use_frame,
	        (unsigned long long)s.acquired, (unsigned long long)s.write_serial, (unsigned long long)s.meta);
}
// NPS5_PSM_SURF_LOG_DIM=<w>x<h> (off; diagnosis): a line for each frame's first GPU write and for each upload of the
// images of that extent, 600 lines at most: who filled an image, and when, without knowing its address.
bool SurfDim(const Surface& s) {
	static const auto dim = [] {
		std::pair<uint32_t, uint32_t> d {0, 0};
		if (const char* w = std::getenv("NPS5_PSM_SURF_LOG_DIM"); w != nullptr) {
			char* end = nullptr;
			d.first   = static_cast<uint32_t>(std::strtoul(w, &end, 10));
			d.second  = *end == 'x' ? static_cast<uint32_t>(std::strtoul(end + 1, nullptr, 10)) : 0;
		}
		return d;
	}();
	static int           left = 3000;
	static const int64_t from = EnvInt("NPS5_PSM_SURF_LOG_DIM_AT", 0); // the first frame
	if (dim.first == 0 || s.layout.width != dim.first || s.layout.height != dim.second || left <= 0 ||
	    static_cast<int64_t>(G().frame) < from) {
		return false;
	}
	left--;
	return true;
}
void SurfAll(const char* what, uint64_t address, uint64_t size) {
	for (const auto& [base, list]: G().surfaces) {
		for (const auto& p: list) {
			// Live ones (used in the last 4 frames) and ones with a pending upload decision; the rest is history.
			if (p->address < address + size && address < p->address + p->size && p->use_frame + 4u >= G().frame) {
				const bool whole = address <= p->address && address + size >= p->address + p->size;
				SurfLine(whole ? "  over (whole)" : "  over (part)", *p);
			}
		}
	}
	SurfLogMeta(what, address, size);
}

// --- textures ------------------------------------------------------------------------------------

MTLTextureType BaseType(const Surface& s) {
	if (s.layout.volume) {
		return MTLTextureType3D;
	}
	if (s.samples > 1) {
		return s.layout.layers > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample;
	}
	return s.layout.layers > 1 ? MTLTextureType2DArray : MTLTextureType2D;
}

// A target has no ShaderWrite: measured (4K, generated contents), on an M4 Pro ShaderWrite and
// PixelFormatView alike turn lossless compression off: sampling 2.6..5x slower, RGBA16F load+store
// 2.8x slower. On an M6 only PixelFormatView does. A target that becomes a storage image gains
// ShaderWrite then (ResolveSurface).
MTLTextureUsage TargetUsage(const Surface& s, bool storage) {
	if (s.is_depth || s.is_stencil) {
		return MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	}
	MTLTextureUsage usage = MTLTextureUsageShaderRead;
	if (s.block == 1) {
		if (storage && s.samples == 1) {
			usage |= MTLTextureUsageShaderWrite;
		}
		if (!storage || s.pixel_format != MTLPixelFormatRGB9E5Float) {
			usage |= MTLTextureUsageRenderTarget;
		}
	}
	return usage;
}

bool MakeTexture(Surface& s, MTLTextureUsage usage) {
	auto& g               = G();
	auto* d               = [MTLTextureDescriptor new];
	d.textureType         = BaseType(s);
	d.pixelFormat         = static_cast<MTLPixelFormat>(s.pixel_format);
	d.width               = ResidentTrim::LevelExtent(s.layout.width, s.first);
	d.height              = ResidentTrim::LevelExtent(s.layout.height, s.first);
	d.depth               = s.layout.volume ? s.layout.depth : 1;
	d.mipmapLevelCount    = ResidentTrim::NativeLevels(s.layout.levels, s.first);
	d.arrayLength         = s.layout.volume ? 1 : s.layout.layers;
	d.sampleCount         = s.samples;
	d.storageMode         = MTLStorageModePrivate;
	// A sampled MSAA image has no upload path. It needs render usage for the probe too.
	if ((g.first_use.targets || g.first_use.all_textures) && s.samples > 1) {
		usage |= MTLTextureUsageRenderTarget;
	}
	d.usage               = usage;
	if (TargetLimits()) {
		// Metal asserts (aborts the process) on a descriptor over its limits: refuse it instead.
		if (const char* why = TextureLimits::Beyond(static_cast<uint32_t>(d.width), static_cast<uint32_t>(d.height),
		                                            static_cast<uint32_t>(d.depth), static_cast<uint32_t>(d.arrayLength),
		                                            static_cast<uint32_t>(d.mipmapLevelCount), s.layout.volume);
		    why != nullptr) {
			static std::atomic<uint32_t> logged {0};
			if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
				PSM_LOG("texture refused (%s): 0x%llx %lux%lux%lu layers %lu levels %lu", why,
				        (unsigned long long)s.address, (unsigned long)d.width, (unsigned long)d.height,
				        (unsigned long)d.depth, (unsigned long)d.arrayLength, (unsigned long)d.mipmapLevelCount);
			}
			Unsupported("texture beyond Metal limits");
			return false;
		}
	}
	OpTime::Scope  op(OpTime::Op::TextureNew);
	id<MTLTexture> texture = [g.device newTextureWithDescriptor:d];
	if (texture == nil) {
		Unsupported("texture allocation failed");
		return false;
	}
	op.Bytes(texture.allocatedSize);
	if ((g.first_use.targets || g.first_use.all_textures) && (usage & MTLTextureUsageRenderTarget) != 0) {
		g.clear_targets.push_back(texture);
	} else if (g.first_use.all_textures) {
		g.zero_blit_textures.push_back({texture, s.bytes, s.block, s.layout.volume});
	}
	Memory::AddResident(texture);
	s.texture       = texture;
	s.usage         = usage;
	s.texture_bytes = texture.allocatedSize;
	s.serial        = g.next_serial++;
	s.views.clear();
	g.stats.textures++;
	g.stats.texture_bytes += s.texture_bytes;
	return true;
}

void DropSpares(Surface& s) {
	auto& g = G();
	for (auto& spare: s.spares) {
		Memory::RemoveResident(spare.texture);
		g.stats.textures--;
		g.stats.texture_bytes -= s.texture_bytes;
		Sync::DeferOperation([spare = std::move(spare)]() mutable {
			spare.views.clear();
			spare.texture = nil;
		});
	}
	s.spares.clear();
}

void DropTexture(Surface& s) {
	auto& g = G();
	DropSpares(s);
	if (s.texture == nil) {
		return;
	}
	NoteTargetDropped(s.texture); // NPS5_PSM_DEADRT
	// psmmem keeps the allocation until the recorded tick completed. Views hold their parent.
	Memory::RemoveResident(s.texture);
	std::vector<View> views;
	views.swap(s.views);
	id<MTLTexture> texture = s.texture;
	Sync::DeferOperation([views = std::move(views), texture]() mutable {
		views.clear();
		texture = nil;
	});
	g.stats.textures--;
	g.stats.texture_bytes -= s.texture_bytes;
	s.texture = nil;
	s.serial  = g.next_serial++;
}

// What a T# of `address` resolves to may have changed: the surfaces there and the address get a new
// generation (NPS5_PSM_BIND_PLAN). Every registry_epoch move names its address here.
void MovedAt(uint64_t address) {
	auto& g = G();
	const auto gen = ++g.plan_counter;
	g.plan_moves++;
	g.plan_addresses[address] = gen;
	if (const auto it = g.surfaces.find(address); it != g.surfaces.end()) {
		for (auto& p: it->second) {
			p->plan_gen = gen;
		}
	}
}

// The surface is no longer newer than guest memory.
void ClearWritten(Surface& s) {
	if (s.gpu_written) {
		MovedAt(s.address);
	}
	s.gpu_written = false;
}

void DropSurface(std::vector<std::unique_ptr<Surface>>& list, size_t index) {
	auto& g = G();
	const auto address = list[index]->address;
	DropTexture(*list[index]);
	list.erase(list.begin() + static_cast<ptrdiff_t>(index));
	g.registry_epoch++;
	g.plan_drops++; // plans hold Surface pointers
	MovedAt(address);
	g.entries.clear(); // they hold Surface pointers
	g.entries_cleared++;
}

void ApplyFailedUploads() {
	auto&                                      g = G();
	std::vector<std::pair<uint64_t, uint64_t>> failed;
	{
		std::lock_guard lock(g.failed_lock);
		failed.swap(g.failed);
		g.failed_flag.store(false, std::memory_order_relaxed);
	}
	for (const auto& [address, uid]: failed) {
		const auto it = g.surfaces.find(address);
		if (it == g.surfaces.end()) {
			continue;
		}
		for (auto& s: it->second) {
			if (s->uid == uid && !s->gpu_written && s->upload_retries < 3) {
				s->upload_retries++;
				s->has_content = false;
				s->epoch       = 0;
				g.stats.upload_retries++;
			}
		}
	}
}

void ApplyUnmaps() {
	auto& g = G();
	if (g.failed_flag.load(std::memory_order_acquire)) {
		ApplyFailedUploads();
	}
	if (!g.unmap_flag.load(std::memory_order_relaxed)) {
		return;
	}
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	{
		std::lock_guard lock(g.unmap_lock);
		ranges.swap(g.unmaps);
		g.unmap_flag.store(false, std::memory_order_relaxed);
	}
	std::erase_if(g.fills, [&](const auto& f) {
		return std::any_of(ranges.begin(), ranges.end(), [&](const auto& r) {
			return f.first < r.first + r.second && r.first < f.first + f.second.size;
		});
	});
	for (auto it = g.surfaces.begin(); it != g.surfaces.end();) {
		auto& list = it->second;
		for (size_t i = list.size(); i-- > 0;) {
			const auto& s = *list[i];
			for (const auto& [address, size]: ranges) {
				if (s.address < address + size && address < s.address + s.size) {
					DropSurface(list, i);
					break;
				}
			}
		}
		it = list.empty() ? g.surfaces.erase(it) : std::next(it);
	}
}

// --- uploads -------------------------------------------------------------------------------------

uint64_t StagingSize(const DetilePlan& plan, UploadTransform transform) {
	if (!plan.linear) {
		return plan.staging_bytes;
	}
	if (transform == UploadTransform::None) {
		return 0;
	}
	uint64_t bytes = 0;
	for (const auto& r: plan.regions) {
		bytes += (uint64_t {r.width} * plan.bytes * r.height + 255u) / 256u * 256u;
	}
	return bytes;
}

// A linear plan's staging layout after the transform kernel (EncodeDetile's order).
DetilePlan TransformedPlan(const DetilePlan& plan) {
	DetilePlan out  = plan;
	uint64_t   next = 0;
	for (auto& r: out.regions) {
		r.linear_offset = next;
		r.pitch_bytes   = r.width * plan.bytes;
		r.slice_bytes   = r.pitch_bytes * r.height;
		next += (uint64_t {r.slice_bytes} + 255u) / 256u * 256u;
	}
	return out;
}

// A staging chunk of its own. At most StagingLimit bytes of them: past it the CPU waits for an
// earlier upload command buffer (never for the open one).
Chunk* TakeChunk(uint64_t bytes) {
	auto&          g    = G();
	const uint64_t want = std::max(bytes, ChunkBytes);
	for (;;) {
		Chunk*   best  = nullptr;
		uint64_t total = 0;
		for (auto& c: g.chunks) {
			total += c.size;
			if (c.size >= bytes && !c.busy->load(std::memory_order_acquire) &&
			    (best == nullptr || c.size < best->size)) {
				best = &c;
			}
		}
		if (best != nullptr) {
			best->busy->store(true, std::memory_order_release);
			return best;
		}
		if (total + want > g_staging_limit.load(std::memory_order_relaxed)) {
			// Idle ones are too small for this: freed. Otherwise the oldest upload is waited for.
			if (std::erase_if(g.chunks, [](const Chunk& c) {
				    return !c.busy->load(std::memory_order_acquire);
			    }) != 0) {
				continue;
			}
			if (!g.sent.empty()) {
				const auto sent = g.sent.front();
				g.sent.pop_front();
				[sent.cb waitUntilCompleted];
				sent.busy->store(false, std::memory_order_release);
				g.stats.staging_waits++;
				continue;
			}
		}
		Chunk c;
		c.size   = want;
		{
			OpTime::Scope op(OpTime::Op::StagingNew);
			op.Bytes(want);
			c.buffer = [g.device newBufferWithLength:want options:MTLResourceStorageModePrivate];
		}
		if (c.buffer == nil) {
			return nullptr;
		}
		c.buffer.label = @"psm texture staging";
		c.busy->store(true, std::memory_order_release);
		g.chunks.push_back(std::move(c));
		return &g.chunks.back();
	}
}

// Staging bytes for uploads of the tick being recorded. False: no memory.
bool TakeStaging(uint64_t bytes, Staging& out) {
	out = {};
	if (bytes == 0) {
		return true;
	}
	if (bytes <= SmallStaging) {
		if (const auto ring = Memory::Alloc(bytes, 256); ring.buffer != nil) {
			out.buffer = ring.buffer;
			out.offset = ring.offset;
			return true;
		}
	}
	Chunk* chunk = TakeChunk(bytes);
	if (chunk == nullptr) {
		return false;
	}
	out.buffer = chunk->buffer;
	out.busy   = chunk->busy;
	return true;
}

// A clamped window can omit whole regions. Detile skips those but the usual blit
// sees the full staging allocation, including bytes left by a previous user.
void EncodeShortUpload(id<MTLBlitCommandEncoder> encoder, const Pending& p, id<MTLBuffer> staging,
                       uint64_t staging_offset, const Memory::BufferRef& src) {
	auto valid = p.plan->linear && p.staging != 0 ? TransformedPlan(*p.plan) : *p.plan;
	DetilePlan missing;
	missing.bytes = valid.bytes;
	const auto bytes = FirstUse::SplitMissing(valid.regions, missing.regions, src.size);
	if (bytes != 0) {
		const auto zero = Memory::Alloc(bytes, 256);
		if (zero.cpu != nullptr) {
			std::memset(zero.cpu, 0, bytes);
			EncodeTextureCopies(encoder, missing, zero.buffer, zero.offset, bytes, p.texture);
			static uint32_t logged = 0;
			if (logged++ < 32) {
				PSM_LOG("zero short upload 0x%llx: %llu/%llu bytes available, %zu missing regions",
				        (unsigned long long)p.address, (unsigned long long)src.size, (unsigned long long)p.size,
				        missing.regions.size());
			}
		} else {
			Unsupported("zero short upload allocation");
		}
	}
	if (!valid.regions.empty()) {
		if (p.staging == 0) {
			EncodeTextureCopies(encoder, valid, src.buffer, src.offset, src.size, p.texture);
		} else {
			EncodeTextureCopies(encoder, valid, staging, staging_offset, p.staging, p.texture);
		}
	}
}

void EncodeBlitsOf(id<MTLBlitCommandEncoder> encoder, const Pending& p, id<MTLBuffer> staging,
                   uint64_t staging_offset, const Memory::BufferRef& src) {
	if (p.zero_short && src.size < p.size) {
		EncodeShortUpload(encoder, p, staging, staging_offset, src);
		return;
	}
	if (p.plan->linear && p.transform == UploadTransform::None) {
		EncodeTextureCopies(encoder, *p.plan, src.buffer, src.offset, src.size, p.texture);
	} else if (p.plan->linear) {
		EncodeTextureCopies(encoder, TransformedPlan(*p.plan), staging, staging_offset, p.staging,
		                    p.texture);
	} else {
		EncodeTextureCopies(encoder, *p.plan, staging, staging_offset, p.staging, p.texture);
	}
}

// Reusable CPU-zeroed shared buffer for non-render-targetable texture zeroing (RGB9E5Float, BC*,
// ShaderRead-only). Shared memory is zeroed immediately before any upload or main command buffer reads it.
id<MTLBuffer> EnsureZeroBuffer(uint64_t bytes) {
	auto& g = G();
	if (g.zero_blit_buffer != nil && g.zero_blit_buffer.length >= bytes) {
		return g.zero_blit_buffer;
	}
	const uint64_t size = std::max(bytes, FirstUse::ZeroStripBytes);
	id<MTLBuffer>  buf  = [g.device newBufferWithLength:size options:MTLResourceStorageModeShared];
	if (buf == nil) {
		Unsupported("zero new texture buffer allocation");
		return nil;
	}
	std::memset(buf.contents, 0, size);
	buf.label = @"psm zero blit";
	if (g.zero_blit_buffer != nil) {
		id<MTLBuffer> old = g.zero_blit_buffer;
		Sync::DeferOperation([old]() mutable { old = nil; });
	}
	g.zero_blit_buffer = buf;
	return buf;
}

// Records g.pending into one upload command buffer and commits it. signal: the main command
// buffer's event value.
void FlushPending(bool signal) {
	auto& g = G();
	OpTime::Scope op(OpTime::Op::UploadFlush);
	op.Bytes(g.pending_staging);
	id<MTLCommandBuffer> cb = [g.queue commandBuffer];
	cb.label                = @"psm uploads";
	if (g.order_next != 0) {
		[cb encodeWaitForEvent:g.order value:g.order_next];
	}
	for (id<MTLTexture> texture: g.clear_targets) {
		if (!FirstUse::ClearTarget(cb, texture)) {
			Unsupported("zero new target encoder");
		}
	}
	g.clear_targets.clear();
	if (!g.zero_blit_textures.empty()) {
		std::vector<std::vector<FirstUse::BlitZeroCopy>> plans(g.zero_blit_textures.size());
		uint64_t                                         need = 0;
		for (size_t i = 0; i < g.zero_blit_textures.size(); i++) {
			const auto& z = g.zero_blit_textures[i];
			need = std::max(need, FirstUse::BuildBlitZeroPlan(static_cast<uint32_t>(z.texture.width),
			                                                  static_cast<uint32_t>(z.texture.height),
			                                                  static_cast<uint32_t>(z.texture.depth),
			                                                  static_cast<uint32_t>(z.texture.arrayLength),
			                                                  static_cast<uint32_t>(z.texture.mipmapLevelCount),
			                                                  z.bytes, z.block, z.volume, FirstUse::ZeroStripBytes,
			                                                  plans[i]));
		}
		if (need != 0) {
			if (id<MTLBuffer> zero = EnsureZeroBuffer(need); zero != nil) {
				id<MTLBlitCommandEncoder> zblit = [cb blitCommandEncoder];
				for (size_t i = 0; i < g.zero_blit_textures.size(); i++) {
					if (plans[i].empty()) {
						continue;
					}
					FirstUse::EncodeBlitZero(zblit, g.zero_blit_textures[i].texture, zero, plans[i]);
					static uint32_t logged = 0;
					if (logged++ < 16) {
						id<MTLTexture> t = g.zero_blit_textures[i].texture;
						PSM_LOG("zero new non-RT texture #%u: %lux%lux%lu layers %lu levels %lu pf %lu", logged,
						        static_cast<unsigned long>(t.width), static_cast<unsigned long>(t.height),
						        static_cast<unsigned long>(t.depth), static_cast<unsigned long>(t.arrayLength),
						        static_cast<unsigned long>(t.mipmapLevelCount),
						        static_cast<unsigned long>(t.pixelFormat));
					}
				}
				[zblit endEncoding];
			}
		}
		g.zero_blit_textures.clear();
	}
	Staging staging;
	// Shared with the completion handler.
	auto uploaded = std::make_shared<std::vector<std::pair<uint64_t, uint64_t>>>();
	if (!g.pending.empty()) {
		uint64_t total = 0;
		for (const auto& p: g.pending) {
			total += p.staging;
			uploaded->emplace_back(p.address, p.surface);
		}
		const bool                     room = TakeStaging(total, staging);
		std::vector<Memory::BufferRef> sources(g.pending.size());
		id<MTLComputeCommandEncoder>   compute = nil;
		uint64_t                       offset  = staging.offset;
		for (size_t i = 0; i < g.pending.size(); i++) {
			const auto& p = g.pending[i];
			if (p.snapshot.buffer != nil) {
				sources[i].buffer      = p.snapshot.buffer;
				sources[i].offset      = p.snapshot.offset;
				sources[i].gpu_address = p.snapshot.gpu_address;
				sources[i].size        = p.size;
			} else {
				sources[i] = Memory::Resolve(p.address, p.size);
			}
			if (p.staging == 0 || !room || !sources[i]) {
				continue;
			}
			if (compute == nil) {
				compute = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
			}
			EncodeDetile(compute, *p.plan, sources[i].buffer, sources[i].offset, sources[i].size,
			             staging.buffer, offset, p.transform);
			offset += p.staging;
		}
		// psmmem's ring is untracked: the copies wait for the detile themselves.
		[compute updateFence:g.fence];
		[compute endEncoding];
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		if (compute != nil) {
			[blit waitForFence:g.fence];
		}
		offset = staging.offset;
		for (size_t i = 0; i < g.pending.size(); i++) {
			const auto& p = g.pending[i];
			if (!sources[i] || (p.staging != 0 && !room)) {
				if (p.zero_short) {
					EncodeShortUpload(blit, p, nil, 0, {});
				}
				continue;
			}
			EncodeBlitsOf(blit, p, staging.buffer, offset, sources[i]);
			offset += p.staging;
		}
		[blit endEncoding];
		g.pending.clear();
		g.pending_staging = 0;
	}
	const uint64_t order = ++g.order_next;
	const uint64_t ready = signal ? g.ready_next : 0;
	[cb encodeSignalEvent:g.order value:order];
	if (signal) {
		[cb encodeSignalEvent:g.ready value:ready];
	}
	auto                               in_flight = g.in_flight;
	std::shared_ptr<std::atomic<bool>> busy      = staging.busy;
	in_flight->fetch_add(1, std::memory_order_relaxed);
	[cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
		if (busy != nullptr) {
			busy->store(false, std::memory_order_release);
		}
		if (done.status == MTLCommandBufferStatusError) {
			std::fprintf(stderr, "[psm] upload command buffer error: %s\n",
			             done.error.localizedDescription.UTF8String);
			auto& state = G();
			{
				std::lock_guard lock(state.failed_lock);
				state.failed.insert(state.failed.end(), uploaded->begin(), uploaded->end());
				state.failed_flag.store(true, std::memory_order_release);
			}
			// Nobody may wait for a signal that does not come.
			if (state.order.signaledValue < order) {
				state.order.signaledValue = order;
			}
			if (ready != 0 && state.ready.signaledValue < ready) {
				state.ready.signaledValue = ready;
			}
		}
		in_flight->fetch_sub(1, std::memory_order_release);
	}];
	// Committed even when the guard holds frames back (its handler releases waiters).
	if (!Guard::WatchSide(cb, "psm uploads (detile kernels, no guest shader)")) {
		return; // the process ends
	}
	[cb commit];
	while (!g.sent.empty() && !g.sent.front().busy->load(std::memory_order_acquire)) {
		g.sent.pop_front();
	}
	if (busy != nullptr) {
		g.sent.push_back({cb, busy});
	}
}

// Inside the main command buffer: guest bytes the GPU writes in this or an uncompleted tick.
void UploadInline(const Pending& p) {
	const auto src = Memory::Resolve(p.address, p.size);
	Staging staging;
	if (!src || !TakeStaging(p.staging, staging)) {
		if (p.zero_short) {
			EncodeShortUpload(BlitEncoder(), p, nil, 0, {});
		}
		return;
	}
	if (p.staging != 0) {
		const auto encoder = ComputeEncoder();
		Sync::NoteDrawRead(p.address, p.size);
		Sync::BeforeDispatch(encoder, true);
		EncodeDetile(encoder, *p.plan, src.buffer, src.offset, src.size, staging.buffer,
		             staging.offset, p.transform);
	}
	EncodeBlitsOf(BlitEncoder(), p, staging.buffer, staging.offset, src);
	if (staging.busy != nullptr) {
		auto busy = staging.busy;
		[CommandBuffer() addCompletedHandler:^(id<MTLCommandBuffer>) {
			busy->store(false, std::memory_order_release);
		}];
	}
}

const std::shared_ptr<const DetilePlan>& PlanOf(Surface& s) {
	if (s.plan == nullptr) {
		auto plan = std::make_shared<DetilePlan>();
		if (!BuildDetilePlan(s.layout, *plan)) {
			plan->regions.clear();
		} else {
			TrimDetilePlan(*plan, s.first);
		}
		s.plan = std::move(plan);
	}
	return s.plan;
}

bool MetadataCounts(const Surface& s) {
	static const bool on = EnvBool("NPS5_PSM_META_SAMPLED", true);
	return on && !s.is_depth && !s.is_stencil && s.samples == 1 && !s.layout.volume && s.layout.layers == 1 &&
	       s.layout.layout_levels <= 1 && s.block == 1;
}

// The bytes of a texel (twice, or one of 8 bytes) that is cleared to 0 or 1 in its colours and its alpha. False: not known
// for this format.
bool ClearWords(uint32_t pixel_format, bool rgb, bool alpha, bool alpha_msb, uint32_t words[2]) {
	words[0] = words[1] = 0;
	if (!rgb && !alpha) {
		return true;
	}
	switch (pixel_format) {
		case MTLPixelFormatRGBA8Unorm:
		case MTLPixelFormatRGBA8Unorm_sRGB:
		case MTLPixelFormatBGRA8Unorm:
		case MTLPixelFormatBGRA8Unorm_sRGB:
			words[0] = words[1] = alpha_msb ? (rgb ? 0x00ffffffu : 0u) | (alpha ? 0xff000000u : 0u)
			                                : (rgb ? 0xffffff00u : 0u) | (alpha ? 0x000000ffu : 0u);
			return true;
		case MTLPixelFormatRGB10A2Unorm:
		case MTLPixelFormatBGR10A2Unorm:
			words[0] = words[1] = (rgb ? 0x3fffffffu : 0u) | (alpha ? 0xc0000000u : 0u);
			return alpha_msb;
		case MTLPixelFormatRGBA16Float: {
			const bool first = alpha_msb ? rgb : alpha, last = alpha_msb ? alpha : rgb;
			words[0] = (first ? 0x3c00u : 0u) | (rgb ? 0x3c000000u : 0u);
			words[1] = (rgb ? 0x3c00u : 0u) | (last ? 0x3c000000u : 0u);
			return true;
		}
		case MTLPixelFormatRG11B10Float:
			words[0] = words[1] = rgb ? 0x781e03c0u : 0u;
			return alpha_msb;
		// No alpha: its bit says nothing.
		case MTLPixelFormatR8Unorm:
		case MTLPixelFormatRG8Unorm:
		case MTLPixelFormatR16Unorm:
		case MTLPixelFormatRG16Unorm:
		case MTLPixelFormatR16Float:
		case MTLPixelFormatRG16Float:
		case MTLPixelFormatR32Float: return alpha_msb && !rgb;
		default: return false;
	}
}

// An image that a T# reads with compression, and whose compression data says that all of it is cleared: the hardware
// shows the clear colour, not its memory, which is whatever was there before (a target that is cleared when it is made,
// by a fill of that data, and that nothing is drawn to). What is drawn to has no need of it: its texture is newer.
// NPS5_PSM_META_SAMPLED=0: its memory.
bool ClearedInMetadata(const Surface& s, uint32_t words[2]) {
	if (s.meta == 0 || !MetadataCounts(s)) {
		return false;
	}
	TileSizeAlign size {};
	if (!TileGetDccSize(s.layout.width, s.layout.height, 1, s.bytes, 1, s.layout.tile, size) || size.size == 0 ||
	    size.size > (uint64_t {1} << 20u) || Memory::MappedSpan(s.meta, size.size) < size.size) {
		return false;
	}
	// A key per 256 bytes of the image; the computed size is padded.
	const uint64_t      keys = std::min<uint64_t>(size.size, (s.size + 255u) / 256u);
	uint32_t            fill = 0;
	if (Sync::GpuWritePending(s.meta, keys)) {
		if (!LastMetadataFill(s.meta, keys, fill)) {
			return false;
		}
	} else {
		std::vector<uint8_t> bytes(keys);
		if (!Memory::Read(s.meta, bytes.data(), keys) ||
		    std::any_of(bytes.begin(), bytes.end(), [&](uint8_t b) { return b != bytes[0]; })) {
			return false;
		}
		fill = bytes[0] * 0x01010101u;
	}
	const bool rgb = (fill & 0x80u) != 0, alpha = (fill & 0x40u) != 0;
	if (fill != (fill & 0xffu) * 0x01010101u || (fill & 0x3fu) != 0) {
		return false; // not cleared, or to a colour that only the target's registers have
	}
	return ClearWords(s.pixel_format, rgb, alpha, s.meta_alpha_msb, words);
}

// The compression data a T# names, as of a colour target that it is the texture of. False: none.
bool NoteCompression(Surface& s, const uint32_t* words, const ViewUse& use, ColorAttachment& color) {
	if (use.r128) {
		return false;
	}
	ShaderTextureResource t {};
	std::memcpy(t.fields, words, 32);
	if (!t.MetaCompress() || t.MetaAddr() == 0) {
		if (!use.storage) {
			s.meta = 0;
		}
		return false;
	}
	s.meta           = t.MetaAddr() << 8u;
	s.meta_alpha_msb = t.DccAlphaPos();
	TileSizeAlign size {};
	if (!MetadataCounts(s) ||
	    !TileGetDccSize(s.layout.width, s.layout.height, 1, s.bytes, 1, s.layout.tile, size) || size.size == 0) {
		return false;
	}
	color.bound              = true;
	color.surface.address    = s.address;
	color.surface.format     = s.layout.format;
	color.surface.tile       = s.layout.tile;
	color.surface.width      = s.layout.width;
	color.surface.height     = s.layout.height;
	color.pixel_format       = s.pixel_format;
	color.bytes_per_element  = s.bytes;
	color.meta.kind          = MetaKind::Dcc;
	color.meta.address       = s.meta;
	color.meta.size          = size.size;
	color.meta.dcc_alpha_msb = s.meta_alpha_msb;
	return true;
}

// The compression data a T# names; 0: none.
uint64_t MetaAddressOf(const uint32_t* words, const ViewUse& use) {
	if (use.r128) {
		return 0;
	}
	ShaderTextureResource t {};
	std::memcpy(t.fields, words, 32);
	return t.MetaCompress() ? t.MetaAddr() << 8u : 0;
}

// What a T# that is about to be used says of its image's compression. One that reads the image without any means that
// the memory where that data was is something else's now: what is written there clears nothing here.
void NoteImageMeta(Surface& s, const uint32_t* words, const ViewUse& use) {
	ColorAttachment color;
	if (NoteCompression(s, words, use, color)) {
		NoteClearableImage(s.texture, color);
	} else if (!use.storage && !use.r128) {
		ForgetClearableImage(s.texture);
	}
}

// Whether a fast clear of the image waits, one whose colour its compression data says.
bool ClearWaits(const Surface& s) {
	if (!AnyMetaClearPending() || !MetadataCounts(s)) {
		return false;
	}
	SurfaceMeta meta;
	meta.kind    = MetaKind::Dcc;
	meta.address = s.meta;
	return MetaClearPending(meta, 0, 1) && MetaClearNamesColour(meta);
}

void Upload(Surface& s) {
	auto& g = G();
	const bool zero_short = g.first_use.short_uploads && !s.has_content;
	s.has_content = true;
	if (s.samples > 1) {
		return;
	}
	const auto& plan = PlanOf(s);
	if (plan->regions.empty()) {
		Unsupported("texture layout without a detile plan");
		g.stats.unsupported++;
		return;
	}
	Pending p;
	p.zero_short = zero_short;
	p.address   = s.address;
	p.size      = s.live;
	p.texture   = s.texture;
	p.plan      = plan;
	p.transform = s.transform;
	p.staging   = StagingSize(*plan, s.transform);
	p.surface   = s.uid;
	g.stats.uploads++;
	g.stats.upload_bytes += s.live;
	(plan->linear ? g.stats.linear_uploads : g.stats.gpu_detiles)++;
	const bool rewrite = s.uploaded;
	s.uploaded         = true;
	if (uint32_t words[2] = {}; ClearedInMetadata(s, words)) {
		p.snapshot = Memory::Alloc(s.live, 256);
		if (p.snapshot.cpu != nullptr) {
			auto* out = static_cast<uint32_t*>(p.snapshot.cpu);
			if (words[0] == words[1]) {
				std::fill_n(out, s.live / 4u, words[0]);
			} else {
				for (uint64_t i = 0; i < s.live / 4u; i++) {
					out[i] = words[i & 1u];
				}
			}
			static uint32_t logged = 0;
			if (logged++ < 16) {
				PSM_LOG("texture 0x%llx %ux%u fmt %u: its compression data (0x%llx) says cleared: %08x %08x instead of its memory",
				        (unsigned long long)s.address, s.layout.width, s.layout.height, uint32_t(s.layout.format),
				        (unsigned long long)s.meta, words[0], words[1]);
			}
		} else {
			p.snapshot = {};
		}
	}
	if (p.snapshot.buffer == nil && Memory::GpuWriteTick(s.address, s.live) != 0) {
		// Bytes over a window border no buffer has crossed yet, written by recorded work: that work is
		// committed and waited for (psm_memory.h). The binder resolves its stage again then.
		if (g.may_commit) {
			(void)Memory::ResolveOrdered(p.address, p.size);
		}
		if (Memory::GpuWriteTick(s.address, s.live) != 0) {
			UploadInline(p);
			return;
		}
	}
	// A texture the CPU rewrites (a movie plane): its bytes now. The GPU would read them a frame or
	// two later, when the CPU may be writing the next picture there.
	if (p.snapshot.buffer == nil && rewrite && s.live <= SnapshotBytes) {
		p.snapshot = Memory::Alloc(s.live, 256);
		if (p.snapshot.cpu != nullptr) {
			(void)Memory::Read(s.address, p.snapshot.cpu, s.live);
			g.stats.snapshots++;
		} else {
			p.snapshot = {};
		}
	}
	if (g.pending_staging != 0 && g.pending_staging + p.staging > FlushBytes) {
		FlushPending(false);
	}
	g.pending_staging += p.staging;
	g.pending.push_back(std::move(p));
}

void Rename(Surface& s) {
	auto& g = G();
	NoteTargetRead(s.texture); // NPS5_PSM_DEADRT: it may come back as a spare
	Spare old {s.texture, std::move(s.views), s.serial, s.use_tick};
	s.views.clear();
	s.texture = nil;
	g.stats.renames++;
	g.next_serial++; // TextureStamp: a spare comes back under its old serial
	for (auto& spare: s.spares) {
		if (Sync::IsFree(spare.tick)) {
			s.texture = spare.texture;
			s.views   = std::move(spare.views);
			s.serial  = spare.serial;
			spare     = std::move(old);
			return;
		}
	}
	s.spares.push_back(std::move(old));
	(void)MakeTexture(s, s.usage);
}

bool CopyFromMirror(Surface& s);
uint32_t MirrorLayers(const Surface& s);

// NPS5_PSM_TEX_LOG=<lines>: guest bytes uploaded again, from present NPS5_PSM_TEX_LOG_AT (600) on.
void LogUpload(const Surface& s, const char* why) {
	if (SurfWindow().Hits(s.address, s.size) || SurfDim(s)) [[unlikely]] {
		SurfLine((std::string("upload, ") + why).c_str(), s);
	}
	static int64_t       left = EnvInt("NPS5_PSM_TEX_LOG", 0);
	static const int64_t at   = EnvInt("NPS5_PSM_TEX_LOG_AT", 600);
	// NPS5_PSM_TEX_LOG_TARGETS=1: only of images the GPU can write and of ones with compression, the first three of each.
	static const bool targets = EnvBool("NPS5_PSM_TEX_LOG_TARGETS", false);
	if (left <= 0 || static_cast<int64_t>(G().frame) < at || (targets && !s.target && s.meta == 0)) {
		return;
	}
	static std::unordered_map<uint64_t, uint32_t> seen;
	if (targets && ++seen[s.address ^ (uint64_t {s.layout.width} << 48u) ^ uint64_t {s.pixel_format}] > 3) {
		return;
	}
	left--;
	PSM_LOG("texture upload f%llu: 0x%llx %ux%ux%u l%u fmt %u pf %u tile %u meta %llx %s%s: %s",
	        (unsigned long long)G().frame, (unsigned long long)s.address, s.layout.width,
	        s.layout.height, s.layout.volume ? s.layout.depth : s.layout.layers,
	        s.layout.layout_levels, uint32_t(s.layout.format), s.pixel_format,
	        uint32_t(s.layout.tile), (unsigned long long)s.meta, s.target ? "target" : "read-only",
	        s.gpu_written ? " (GPU-written)" : "", why);
}

// A GPU-written surface that shares its first or last 16 KiB page with other memory (a small lookup table). Writes are
// seen by the page: one next to it looks like one of its own, and its guest bytes, which the GPU never wrote, would
// replace what it holds. NPS5_PSM_KEEP_SMALL=0: they do.
constexpr uint64_t KeptBytes = 64u * 1024u;
bool SharesPages(const Surface& s) {
	static const bool on = EnvBool("NPS5_PSM_KEEP_SMALL", true);
	return on && s.size <= KeptBytes && ((s.address | (s.address + s.size)) & 0x3fffu) != 0;
}
// Never 0.
uint64_t GuestHash(const Surface& s) {
	static thread_local std::vector<uint8_t> bytes;
	bytes.resize(s.size);
	(void)Memory::Read(s.address, bytes.data(), s.size);
	return XXH3_64bits(bytes.data(), bytes.size()) | 1u;
}

// NPS5_PSM_TARGET_REUPLOAD_LOG=<first frame> (off; diagnosis): a line when an image the GPU wrote is read from guest
// memory again: how many of its pages a store reached since that write, which, and the bytes there. 300 lines.
int64_t ReuploadLogFrom() {
	static const int64_t from = EnvInt("NPS5_PSM_TARGET_REUPLOAD_LOG", 0);
	return from;
}
void LogReupload(const Surface& s, const char* why) {
	static int           left   = 300;
	static const int64_t layers = EnvInt("NPS5_PSM_TARGET_REUPLOAD_LOG_LAYERS", 1); // only images with that many layers
	if (ReuploadLogFrom() <= 0 || static_cast<int64_t>(G().frame) < ReuploadLogFrom() || !s.gpu_written || !s.target || left <= 0 ||
	    static_cast<int64_t>(s.layout.layers) < layers) {
		return;
	}
	left--;
	std::vector<uint64_t> now;
	Memory::PageVersions(s.address, s.size, now);
	size_t changed = 0, first = SIZE_MAX, last = 0, unwatched = 0;
	const bool known = now.size() == s.armed_pages.size();
	for (size_t i = 0; i < now.size(); i++) {
		unwatched += now[i] == 0 ? 1 : 0;
		if (known && now[i] != s.armed_pages[i]) {
			changed++;
			first = std::min(first, i);
			last  = i;
		}
	}
	uint32_t at0[4] {}, atc[4] {};
	(void)Memory::Read(s.address, at0, sizeof(at0));
	const uint64_t page = now.empty() ? 0 : (s.size + now.size() - 1) / now.size();
	if (changed != 0) (void)Memory::Read(s.address + first * page, atc, sizeof(atc));
	SurfLine((std::string("REUPLOAD of a GPU-written image, ") + why).c_str(), s);
	PSM_LOG("reupload #%llu: pages %zu changed %zu%s first %zu last %zu unwatched %zu | bytes at 0: %08x %08x %08x %08x | at first changed: %08x %08x %08x %08x",
	        (unsigned long long)s.uid, now.size(), changed, known ? "" : " (no snapshot)", first == SIZE_MAX ? 0 : first, last, unwatched,
	        at0[0], at0[1], at0[2], at0[3], atc[0], atc[1], atc[2], atc[3]);
}

// Brings the texture up to date with guest memory.
void EnsureCurrent(Surface& s) {
	auto& g = G();
	if (s.texture == nil) {
		return;
	}
	if (s.mirror_uid != 0) {
		// A target with fewer layers than this array (NPS5_PSM_BLOCK_VIEWS=2): the other layers are guest memory's, read
		// once before the target's blocks go over the first ones (a new texture's texels can hold anything).
		if (!s.has_content && MirrorLayers(s) < s.layout.layers) {
			s.stamp   = Memory::Stamp(s.address, s.size);
			s.version = Memory::Version(s.address, s.live);
			LogUpload(s, "new, under a target with its first layers");
			ClearWritten(s);
			Upload(s);
			s.mirror_serial = 0;
		}
		if (CopyFromMirror(s)) {
			return;
		}
	}
	if (s.memory_newer && s.proven_clear) {
		s.proven_clear = false;
		if (ClearWithFillWord(s.texture, s.address, s.proven_word)) {
			s.memory_newer = false;
			G().note_epoch++;
			s.proven_take  = 0;
			s.has_content  = true;
			s.gpu_written  = true;
			s.write_serial = g.next_write++;
			s.write_frame  = g.frame;
			static uint32_t cleared = 0;
			if (cleared++ < 64) {
				PSM_LOG("proven fill cleared #%u f%llu: image #%llu 0x%llx %ux%u pf %u word %08x (in order)", cleared,
				        (unsigned long long)g.frame, (unsigned long long)s.uid, (unsigned long long)s.address,
				        s.layout.width, s.layout.height, s.pixel_format, s.proven_word);
			}
			return;
		}
		// The format cannot take the word: the bytes, after the work that writes them.
		if (g.may_commit) {
			(void)Memory::ResolveOrdered(s.address, s.live);
		}
	}
	if (s.memory_newer) {
		s.memory_newer = false;
		G().note_epoch++;
		if (!SurfaceFillPending(s.address)) { // psm_target clears it at its next pass instead
			s.stamp       = Memory::Stamp(s.address, s.size);
			s.version     = Memory::Version(s.address, s.size);
			LogReupload(s, "a buffer write covered it");
			ClearWritten(s);
			g.stats.memory_uploads++;
			LogUpload(s, "a buffer write covered it");
			if (s.proven_take != 0) { // ordering probe: does the upload wait for the fill's recorded GPU write?
				static uint32_t probes = 0;
				if (s.proven_logged == s.proven_take && probes < 4000) {
					probes++;
					PSM_LOG("proven upload #%u f%llu: image #%llu 0x%llx %ux%u pf %u, gpu write tick %llu (0 = reads memory now)%s",
					        probes, (unsigned long long)g.frame, (unsigned long long)s.uid, (unsigned long long)s.address,
					        s.layout.width, s.layout.height, s.pixel_format,
					        (unsigned long long)Memory::GpuWriteTick(s.address, s.live), s.uploaded ? " rewrite" : "");
				}
				s.proven_take = 0;
			}
			Upload(s);
			return;
		}
	}
	if (s.gpu_written && !g.rt_reupload && g.frame - s.write_frame < TargetQuiet) {
		return;
	}
	const auto epoch = Memory::Epoch();
	if (s.has_content && s.epoch == epoch) {
		return;
	}
	// Before anything else is read: what changes behind it shows in the next stamp.
	const auto stamp = Memory::Stamp(s.address, s.size);
	if (s.has_content && stamp != 0 && s.stamp == stamp) {
		s.epoch = epoch; // a store somewhere else
		return;
	}
	const auto tick = Sync::CurrentTick();
	// The check reads a counter per 16 KiB page: big textures once a frame, others once a tick.
	if (s.has_content && !g.strict &&
	    (s.check_tick == tick || (s.check_frame == g.frame && s.size > 512u * 1024u))) {
		return;
	}
	s.epoch       = epoch;
	s.check_tick  = tick;
	s.check_frame = g.frame;
	s.stamp       = stamp;
	const auto version = Memory::Version(s.address, s.live);
	if (s.has_content && (version == s.version || (s.gpu_written && s.version == 0))) {
		s.version = version;
		return;
	}
	if (s.has_content && s.gpu_written && s.kept_hash != 0 && GuestHash(s) == s.kept_hash) {
		// Something else in its pages. A GPU write that is still on its way may be one of its own: asked again.
		if (Sync::GpuWritePending(s.address, s.size)) {
			s.stamp = s.epoch = s.check_frame = 0;
		} else {
			s.version = version;
		}
		g.stats.kept++;
		return;
	}
	if (g.keep_partial && s.has_content && s.gpu_written && s.target && !s.armed_pages.empty()) {
		static thread_local std::vector<uint64_t> now;
		Memory::PageVersions(s.address, s.size, now);
		if (MemGov::KeepsWrittenTexels(s.armed_pages, now)) {
			if (Sync::GpuWritePending(s.address, s.size)) {
				s.stamp = s.epoch = s.check_frame = 0; // a GPU write on its way may be one over all of it: asked again
			} else {
				s.version = version;
			}
			g.stats.kept_partial++;
			static uint32_t lines = 0;
			if (lines < 64) {
				lines++;
				PSM_LOG("keep-partial #%u f%llu: image #%llu 0x%llx %ux%ux%u pf %u keeps the GPU's texels, stores reached %zu of %zu pages (write f%llu)",
				        lines, (unsigned long long)g.frame, (unsigned long long)s.uid, (unsigned long long)s.address, s.layout.width,
				        s.layout.height, s.layout.volume ? s.layout.depth : s.layout.layers, s.pixel_format,
				        MemGov::PagesChanged(s.armed_pages, now), now.size(), (unsigned long long)s.write_frame);
			}
			return;
		}
	}
	s.version = version;
	if (s.has_content && !s.target && !Sync::IsFree(s.use_tick)) {
		// The GPU may still read the old texels: another texture (renaming), no synchronisation.
		Rename(s);
		if (s.texture == nil) {
			return;
		}
	}
	LogReupload(s, "its guest bytes changed");
	LogUpload(s, s.has_content ? "its guest bytes changed" : "new");
	ClearWritten(s);
	Upload(s);
}

// --- registry ------------------------------------------------------------------------------------

bool SameExtent(const Surface& s, const TextureLayoutDesc& l, uint32_t samples) {
	return s.layout.width == l.width && s.layout.height == l.height && s.layout.volume == l.volume &&
	       (!l.volume || s.layout.depth == l.depth) && s.samples == samples;
}

Surface* NewSurface(const TextureLayoutDesc& layout, uint64_t address, uint32_t samples,
                    const PixelFormatInfo& format) {
	auto& g = G();
	auto  s = std::make_unique<Surface>();
	s->uid          = g.next_id++;
	s->layout       = layout;
	s->address      = address;
	s->samples      = samples;
	s->bytes        = format.bytes;
	s->block        = format.block;
	s->is_depth     = format.depth;
	s->pixel_format = format.pixel_format;
	s->transform    = format.transform;
	uint32_t align  = 0;
	if (samples > 1) {
		TileSizeAlign size {};
		const auto    log2  = static_cast<uint32_t>(std::countr_zero(samples));
		const auto    pitch = TileGetRenderTargetPitch(layout.width, format.bytes, log2);
		if (TileGetRenderTargetSize(layout.width, layout.height, pitch, format.bytes, size, log2)) {
			s->size = uint64_t {size.size} * layout.layers;
		} else { // only its range matters (nothing uploads multisample texels)
			s->size = uint64_t {layout.width} * layout.height * format.bytes * samples * layout.layers;
		}
	} else if (!TextureGuestSize(layout, s->size, align)) {
		return nullptr;
	}
	if (s->size == 0) {
		return nullptr;
	}
	s->live   = s->size;
	auto* raw = s.get();
	g.surfaces[address].push_back(std::move(s));
	g.registry_epoch++;
	MovedAt(address);
	return raw;
}

// A copy of every level and slice both hold, in the main command buffer.
void CopyTexture(id<MTLTexture> from, id<MTLTexture> to) {
	EndPass(EndReason::Blit);
	NoteTargetRead(from);
	id<MTLBlitCommandEncoder> blit   = BlitEncoder();
	const auto                levels = std::min(from.mipmapLevelCount, to.mipmapLevelCount);
	const auto                slices = std::min(from.arrayLength, to.arrayLength);
	for (NSUInteger level = 0; level < levels; level++) {
		[blit copyFromTexture:from
		          sourceSlice:0
		          sourceLevel:level
		            toTexture:to
		     destinationSlice:0
		     destinationLevel:level
		           sliceCount:slices
		           levelCount:1];
	}
	G().stats.recreates++;
}

// Level 0 of `from` into `to`, bit for bit, through a buffer (the formats differ): the part both hold.
void CopyReinterpret(const Surface& from, Surface& to) {
	if (from.texture == nil || to.texture == nil) {
		return;
	}
	NoteTargetRead(from.texture);
	const uint32_t width  = std::min(from.layout.width, to.layout.width);
	const uint32_t height = std::min(from.layout.height, to.layout.height);
	const uint64_t row    = uint64_t {width} * from.bytes;
	const uint64_t slice  = row * height;
	const uint32_t layers = std::min(from.layout.layers, to.layout.layers);
	const uint32_t depth  = from.layout.volume ? from.layout.depth : 1;
	Chunk*         chunk  = TakeChunk(slice * layers * depth);
	if (chunk == nullptr) {
		return;
	}
	EndPass(EndReason::Blit);
	id<MTLBlitCommandEncoder> blit = BlitEncoder();
	const auto                size = MTLSizeMake(width, height, depth);
	for (uint32_t layer = 0; layer < layers; layer++) {
		[blit copyFromTexture:from.texture
		                 sourceSlice:layer
		                 sourceLevel:0
		                sourceOrigin:MTLOriginMake(0, 0, 0)
		                  sourceSize:size
		                    toBuffer:chunk->buffer
		           destinationOffset:slice * layer
		      destinationBytesPerRow:row
		    destinationBytesPerImage:slice];
		[blit copyFromBuffer:chunk->buffer
		           sourceOffset:slice * layer
		      sourceBytesPerRow:row
		    sourceBytesPerImage:slice
		             sourceSize:size
		              toTexture:to.texture
		       destinationSlice:layer
		       destinationLevel:0
		      destinationOrigin:MTLOriginMake(0, 0, 0)];
	}
	auto busy = chunk->busy;
	[CommandBuffer() addCompletedHandler:^(id<MTLCommandBuffer>) {
		busy->store(false, std::memory_order_release);
	}];
	G().stats.alias_copies++;
}

// Level 0 of `from` into the block-compressed `to`: each texel is the bits of one 4x4 block. Strip
// by strip through one staging buffer (a virtual-texture pool is 66..98 MB).
void CopyBlocks(const Surface& from, Surface& to) {
	if (from.texture == nil || to.texture == nil) {
		return;
	}
	NoteTargetRead(from.texture);
	const uint32_t block  = to.block;
	const uint32_t width  = std::min(from.layout.width, (to.layout.width + block - 1) / block);
	const uint32_t height = std::min(from.layout.height, (to.layout.height + block - 1) / block);
	const uint32_t layers = std::min(from.layout.layers, to.layout.layers);
	const uint64_t row    = uint64_t {width} * from.bytes;
	const auto     rows   = static_cast<uint32_t>(
        std::clamp<uint64_t>(BlockStripBytes / std::max<uint64_t>(row, 1), 1, height));
	Chunk* chunk = TakeChunk(row * rows);
	if (chunk == nullptr) {
		return;
	}
	EndPass(EndReason::Blit);
	id<MTLBlitCommandEncoder> blit = BlitEncoder();
	for (uint32_t layer = 0; layer < layers; layer++) {
		for (uint32_t y = 0; y < height; y += rows) {
			const uint32_t strip = std::min(rows, height - y);
			[blit copyFromTexture:from.texture
			                 sourceSlice:layer
			                 sourceLevel:0
			                sourceOrigin:MTLOriginMake(0, y, 0)
			                  sourceSize:MTLSizeMake(width, strip, 1)
			                    toBuffer:chunk->buffer
			           destinationOffset:0
			      destinationBytesPerRow:row
			    destinationBytesPerImage:row * strip];
			[blit copyFromBuffer:chunk->buffer
			           sourceOffset:0
			      sourceBytesPerRow:row
			    sourceBytesPerImage:row * strip
			             sourceSize:MTLSizeMake(std::min(width * block, to.layout.width),
			                                    std::min(strip * block, to.layout.height - y * block), 1)
			              toTexture:to.texture
			       destinationSlice:layer
			       destinationLevel:0
			      destinationOrigin:MTLOriginMake(0, y * block, 0)];
		}
	}
	auto busy = chunk->busy;
	[CommandBuffer() addCompletedHandler:^(id<MTLCommandBuffer>) {
		busy->store(false, std::memory_order_release);
	}];
	static uint32_t logged = 0;
	if (logged++ < 8) {
		PSM_LOG("block texture 0x%llx %ux%u fmt %u taken from a %ux%u target of its blocks (pf %u)",
		        (unsigned long long)to.address, to.layout.width, to.layout.height,
		        uint32_t(to.layout.format), from.layout.width, from.layout.height, from.pixel_format);
	}
	G().stats.alias_copies++;
}

// The surface's texture with more usage / layers / levels, contents kept.
bool Recreate(Surface& s, MTLTextureUsage usage, uint32_t layers, uint32_t levels) {
	auto&          g       = G();
	id<MTLTexture> old     = s.texture;
	const bool     content = s.has_content;
	const uint64_t size_before = s.size;
	s.layout.layers        = std::max(s.layout.layers, layers);
	s.layout.levels        = std::max(s.layout.levels, levels);
	s.layout.layout_levels = std::max(s.layout.layout_levels, s.layout.levels);
	s.plan                 = nullptr;
	uint64_t size = 0;
	uint32_t align = 0;
	if (s.samples == 1 && TextureGuestSize(s.layout, size, align)) {
		s.size = size;
	}
	if (s.first == 0) {
		s.live  = s.size;
		s.stamp = 0; // the new part is not watched yet
	}
	if (old == nil) {
		return MakeTexture(s, usage);
	}
	if (content) {
		EndPass(EndReason::Blit);
		NoteTargetRead(old); // NPS5_PSM_DEADRT: copied into the new one below
	}
	DropTexture(s);
	if (!MakeTexture(s, usage)) {
		return false;
	}
	// NPS5_PSM_GROW_KEEPS_WRITTEN. Without it the bigger range is "not watched yet" and its version is the smaller one's:
	// once the image has been quiet for TargetQuiet frames all of it is read from guest memory, which never got what the
	// GPU drew, and the drawn layers are lost with the rest. With it the new part is read from memory now (the upload
	// comes first, the copy of the drawn part goes over it), and the watch starts again over the whole range.
	const bool grown = g.grow_keeps && content && s.gpu_written && s.target && s.samples == 1 && s.first == 0 && s.size > size_before;
	if (grown) {
		Upload(s);
	}
	if (content) {
		CopyTexture(old, s.texture);
	}
	if (grown) {
		s.stamp     = Memory::Stamp(s.address, s.size);
		s.version   = Memory::Version(s.address, s.size, Memory::WatchReason::Target);
		s.epoch     = Memory::Epoch();
		s.kept_hash = 0;
		if (!s.armed_pages.empty()) Memory::PageVersions(s.address, s.size, s.armed_pages);
		g.stats.grown_kept++;
		static uint32_t lines = 0;
		if (lines < 32) {
			lines++;
			PSM_LOG("grow-keeps #%u f%llu: image #%llu 0x%llx %ux%ux%u l%u pf %u grew 0x%llx -> 0x%llx: the GPU's texels kept, the new part from memory",
			        lines, (unsigned long long)g.frame, (unsigned long long)s.uid, (unsigned long long)s.address, s.layout.width,
			        s.layout.height, s.layout.layers, s.layout.levels, s.pixel_format, (unsigned long long)size_before,
			        (unsigned long long)s.size);
		}
	}
	g.registry_epoch++;
	MovedAt(s.address);
	return true;
}

std::vector<std::unique_ptr<Surface>>* SurfacesAt(uint64_t address) {
	auto& g  = G();
	auto  it = g.surfaces.find(address);
	return it != g.surfaces.end() ? &it->second : nullptr;
}

// A live target whose rows of blocks a T# of another extent shares (the same pitch): its texels are
// where the T# says. A block-compressed T#: one whose texels are the T#'s blocks (the game made
// them on the GPU: virtual-texture pages; NPS5_PSM_BLOCK_VIEWS=1, off until a game ran with it). nullptr: none
// (other memory layout: the memory was only reused). NPS5_PSM_BLOCK_VIEWS=2: also a target that has only the first
// slices of a block-compressed array so far (TextureLimits::BlockViewOf).
int BlockViewMode() {
	static const auto mode = static_cast<int>(EnvInt("NPS5_PSM_BLOCK_VIEWS", 0));
	return mode;
}

Surface* FindMirror(const Wanted& w) {
	const int      block_views = BlockViewMode();
	const uint32_t block       = w.format.block;
	const auto*    list        = SurfacesAt(w.address);
	if (list == nullptr || w.samples != 1 || w.layout.volume || w.layout.layout_levels != 1 ||
	    (block != 1 && block_views <= 0)) {
		return nullptr;
	}
	const auto same_rows = [&](const Surface& s) {
		if (block != 1) {
			return s.block == 1 &&
			       TextureLimits::BlockViewOf(block_views, block, w.layout.width, w.layout.height, w.layout.layers, s.layout.width,
			                                  s.layout.height, s.layout.layers) != TextureLimits::BlockViewLayers::None;
		}
		return TileGetTexturePitch(s.layout.format, s.layout.width, s.layout.tile) ==
		       TileGetTexturePitch(w.layout.format, w.layout.width, w.layout.tile);
	};
	Surface* live = nullptr;
	for (const auto& p: *list) {
		if (p->gpu_written && p->samples == 1 && !p->layout.volume && p->layout.layout_levels == 1 &&
		    p->bytes == w.format.bytes && p->layout.tile == w.layout.tile && same_rows(*p) &&
		    (live == nullptr || p->write_serial > live->write_serial)) {
			live = p.get();
		}
	}
	return live;
}

// The layers of the target a surface mirrors (UINT32_MAX: it has none).
uint32_t MirrorLayers(const Surface& s) {
	const auto* list = SurfacesAt(s.address);
	for (size_t i = 0; list != nullptr && i < list->size(); i++) {
		const auto& live = *(*list)[i];
		if (live.uid == s.mirror_uid && live.gpu_written && live.texture != nil) {
			return live.layout.layers;
		}
	}
	return UINT32_MAX;
}

bool CopyFromMirror(Surface& s) {
	const auto* list = SurfacesAt(s.address);
	for (size_t i = 0; list != nullptr && i < list->size(); i++) {
		const auto& live = *(*list)[i];
		if (live.uid != s.mirror_uid || !live.gpu_written || live.texture == nil) {
			continue;
		}
		if (s.mirror_serial != live.write_serial) {
			s.mirror_serial = live.write_serial;
			s.has_content   = true;
			if (s.block != 1) {
				CopyBlocks(live, s);
			} else {
				CopyReinterpret(live, s);
			}
		}
		return true;
	}
	s.mirror_uid = 0;
	return false;
}

// The texture's bytes go; guest memory fills it again at its next use. Not for GPU-written contents.
void DropContents(Surface& s) {
	DropTexture(s);
	s.has_content   = false;
	s.uploaded      = false;
	s.epoch         = 0;
	s.version       = 0;
	s.stamp         = 0;
	s.mirror_serial = 0;
}

// Read-only surfaces: the texture holds the guest levels from `first` on.
void SetFirst(Surface& s, uint32_t first) {
	if (s.first == first) {
		return;
	}
	DropContents(s);
	s.first = first;
	MovedAt(s.address); // (the views of other T#s of it show other levels)
	s.plan  = nullptr;
	s.live  = first != 0 ? std::min(std::max<uint64_t>(PlanOf(s)->guest_bytes, 1), s.size) : s.size;
}

// The first guest level a texture has to hold for the T#: what the view can sample (BASE_LEVEL,
// MIN_LOD: the level the game streamed in), but not the KYTY_TEX_MIP_SKIP finest ones of a large one.
uint32_t FirstLevel(const Surface& s, const Wanted& w, const ViewUse& use) {
	const auto& g = G();
	const auto& l = s.layout;
	if (!g.trim || s.target || use.storage || use.depth_compare || use.depth_bits || s.is_depth ||
	    s.is_stencil || s.samples != 1 || l.volume || l.layers != 1 || l.levels < 4 ||
	    std::max(l.width, l.height) < 256) {
		return 0;
	}
	const auto skip = ResidentTrim::MipSkipLevels(g.mip_skip, g.mip_skip_min, l.width, l.height,
	                                              l.levels, s.bytes, s.block > 1);
	auto first = ResidentTrim::SkipFloor(w.base_level, skip, l.levels);
	// At least 64 texels of whole blocks stay: below it there is nothing to gain.
	while (first > 0 && (std::min(l.width >> first, l.height >> first) < 64 ||
	                     (s.block > 1 && (((l.width >> first) | (l.height >> first)) & 3u) != 0))) {
		first--;
	}
	return std::min(first, l.levels - 1);
}

// NPS5_PSM_TEX_ADDR_CAP=<n> (default off): evicts oldest GPU-completed read-only textures at
// `address` beyond the cap. Never evicts targets, current-frame uses, or in-flight GPU ticks.
void EvictAddressExcess(uint64_t address) {
	auto& g = G();
	if (g.reuse.addr_cap == 0) {
		return;
	}
	auto* list = SurfacesAt(address);
	if (list == nullptr || list->size() <= g.reuse.addr_cap) {
		return;
	}
	std::vector<TexReuse::AddrSlot> slots;
	slots.reserve(list->size());
	for (size_t i = 0; i < list->size(); i++) {
		const auto& s = *(*list)[i];
		slots.push_back({i, s.texture != nil, s.target || s.gpu_written, s.dropped_kind != 0,
		                 s.use_frame, s.use_tick, s.texture_bytes});
	}
	std::vector<size_t> evict;
	if (TexReuse::SelectAddrEvictions(slots, g.reuse.addr_cap, g.frame, Sync::KnownGpuTick(), evict) == 0) {
		return;
	}
	for (const size_t idx: evict) {
		auto& victim = *(*list)[idx];
		g.addr_cap_evictions++;
		g.stats.dropped_stale++;
		g.stats.dropped_bytes += victim.texture_bytes;
		DropContents(victim);
	}
}

// The surface a T# reads (or, storage, writes).
// *shared: several GPU-written surfaces could serve it (transient memory used in two formats): the
// answer is the newest write, so it changes within a frame.
Surface* ResolveSurface(const Wanted& w, const ViewUse& use, bool* shared) {
	auto&    g    = G();
	if (use.depth_compare && !w.format.depth) [[unlikely]] {
		g.compare_nondepth_lookups++;
	}
	uint32_t live_targets = 0;
	Surface* best = nullptr;
	uint64_t best_score = 0;
	Surface* left = nullptr; // a target that left and would have been the answer
	uint64_t left_score = 0;
	if (auto* list = SurfacesAt(w.address); list != nullptr) {
		for (auto& p: *list) {
			auto& s = *p;
			if (!SameExtent(s, w.layout, w.samples) || s.bytes != w.format.bytes ||
			    s.block != w.format.block) {
				continue;
			}
			const bool exact = ViewCompatible(s.pixel_format, w.format.pixel_format);
			if (s.dropped_kind != 0 && s.texture == nil) [[unlikely]] {
				// A target that left (DropOverwritten). A writer makes it anew. For a reader: its score as it stood before
				// it left, a written target; if that beats every answer there is now, leaving changed what this T# gets.
				if (use.storage) {
					if (exact) {
						g.stats.drop_redrawn[s.dropped_kind - 1]++;
						s.dropped_kind = 0;
					}
				} else if (!TexReuse::DepthCompareMismatch(g.reuse.compare_nondepth, use.depth_compare,
				                                           w.format.depth, s.is_depth)) {
					const uint64_t score = 1 + (exact ? 1 : 0) + (s.layout.layout_levels == w.layout.layout_levels ? 2 : 0) + 16 + s.write_serial * 4;
					if (score > left_score) {
						left_score = score;
						left       = &s;
					}
				}
			}
			// Depth and stencil textures have no view of another format, but hold the same numbers.
			if (!exact && s.target && !s.is_depth && !s.is_stencil && !s.gpu_written) {
				continue;
			}
			if (!s.target && (s.layout.layout_levels != w.layout.layout_levels || !exact ||
			                  s.layout.layers < w.layout.layers)) {
				continue;
			}
			if (use.storage && (s.is_depth || s.is_stencil)) {
				continue;
			}
			live_targets += s.gpu_written ? 1 : 0;
			// A writer gets the surface of its own format: what another format left there is overwritten.
			if (use.storage && !exact) {
				continue;
			}
			if (TexReuse::DepthCompareMismatch(g.reuse.compare_nondepth, use.depth_compare,
			                                   w.format.depth, s.is_depth)) {
				continue;
			}
			// The newest GPU-written one first, then the exact one.
			const uint64_t score = 1 + (exact ? 1 : 0) +
			                       (s.layout.layout_levels == w.layout.layout_levels ? 2 : 0) +
			                       (s.gpu_written ? 16 + s.write_serial * 4 : 0);
			if (score > best_score) {
				best_score = score;
				best       = &s;
			}
		}
	}
	if (left != nullptr && left_score > best_score) [[unlikely]] {
		// Counted once: the in-game proof that what leaves is not looked at again.
		auto& n = g.stats.drop_sampled[left->dropped_kind - 1];
		if (n < 24) {
			PSM_LOG("a target that left is looked up again: 0x%llx %ux%ux%u pf %u, %s, last used %llu frames ago, the answer now: %s",
			        (unsigned long long)left->address, left->layout.width, left->layout.height, left->layout.layers, left->pixel_format,
			        left->dropped_kind == 2 ? "reached from outside" : "all drawn over", (unsigned long long)(g.frame - left->use_frame),
			        best == nullptr ? "a new texture of guest memory" : best == left ? "itself, from guest memory" : best->gpu_written ? "an older drawn image" : "a texture of guest memory");
		}
		n++;
		left->dropped_kind = 0;
	}
	*shared = live_targets > 1;
	if (best != nullptr && best->target) {
		g.stats.target_hits++;
	} else if (!use.storage && w.format.block != 1 && FindMirror(w) != nullptr) {
		// Its blocks come from a target (below).
	} else if (auto* list = SurfacesAt(w.address); list != nullptr) {
		for (const auto& p: *list) {
			if (p->gpu_written && g.frame - p->write_frame < 2) {
				// Read from guest memory, which does not have what the GPU drew.
				static std::atomic<uint32_t> logged {0};
				if (logged.fetch_add(1, std::memory_order_relaxed) < 24) {
					PSM_LOG("texture over a live target: T# %ux%ux%u l%u fmt %u tile %u bpe %u %s at "
					        "0x%llx, target %ux%ux%u l%u pf %u bpe %u",
					        w.layout.width, w.layout.height, w.layout.layers, w.layout.layout_levels,
					        uint32_t(w.layout.format), uint32_t(w.layout.tile), w.format.bytes,
					        use.storage ? "storage" : "sampled", (unsigned long long)w.address,
					        p->layout.width, p->layout.height, p->layout.layers,
					        p->layout.layout_levels, p->pixel_format, p->bytes);
				}
				g.stats.shape_misses++;
				break;
			}
		}
	}
	if (best == nullptr) {
		best = NewSurface(w.layout, w.address, w.samples, w.format);
		if (best == nullptr) {
			static std::atomic<uint32_t> logged {0};
			if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
				PSM_LOG("texture without a layout: %ux%ux%u l%u fmt %u tile %u samples %u at 0x%llx",
				        w.layout.width, w.layout.height, w.layout.layers, w.layout.layout_levels,
				        uint32_t(w.layout.format), uint32_t(w.layout.tile), w.samples,
				        (unsigned long long)w.address);
			}
			Unsupported("texture layout");
			return nullptr;
		}
	}
	auto& s      = *best;
	s.mirror_uid = 0;
	// More levels when a T# asks for finer ones; fewer only when the texture is made anew.
	if (const auto first = FirstLevel(s, w, use);
	    first != s.first && !s.gpu_written && (s.texture == nil || first < s.first)) {
		if (s.texture != nil) {
			g.stats.trim_grown++;
		}
		SetFirst(s, first);
	}
	if (!s.target && !use.storage) {
		if (const auto* live = FindMirror(w); live != nullptr) {
			s.mirror_uid = live->uid;
		}
	}
	MTLTextureUsage usage = s.texture != nil ? s.usage : MTLTextureUsageShaderRead;
	if (use.storage) {
		if (!s.target) {
			s.target = true;
			g.registry_epoch++;
			MovedAt(s.address);
		}
		usage |= TargetUsage(s, true);
		if (use.atomic && (s.pixel_format == MTLPixelFormatR32Uint ||
		                   s.pixel_format == MTLPixelFormatR32Sint)) {
			usage |= MTLTextureUsageShaderAtomic;
		}
		if (use.atomic64 && s.pixel_format == MTLPixelFormatRG32Uint) {
			usage |= MTLTextureUsageShaderAtomic;
		}
	}
	const uint32_t view_format = s.is_depth || s.is_stencil ? s.pixel_format
	                             : use.atomic               ? uint32_t {MTLPixelFormatR32Uint}
	                             : use.storage              ? w.format.storage_format
	                                                        : w.format.pixel_format;
	if (!ViewCompatible(s.pixel_format, view_format)) {
		usage |= MTLTextureUsagePixelFormatView;
	}
	const uint32_t layers = s.target && !w.layout.volume ? w.layout.layers : s.layout.layers;
	const uint32_t levels = s.target ? w.layout.levels : s.layout.levels;
	if (s.texture == nil) {
		if (!MakeTexture(s, usage)) {
			return nullptr;
		}
		if (g.reuse.addr_cap != 0 && !s.target && !s.gpu_written) {
			s.use_frame = g.frame; // protect the newly created surface from immediate eviction
			EvictAddressExcess(w.address);
		}
	} else if ((usage & ~s.usage) != 0 || layers > s.layout.layers || levels > s.layout.levels) {
		if (!Recreate(s, usage | s.usage, layers, levels)) {
			return nullptr;
		}
	}
	if (SurfWindow().Hits(best->address, best->size)) [[unlikely]] {
		SurfLine(use.storage ? "T# lookup, storage" : "T# lookup, sampled", *best);
	}
	return best;
}

// --- T# ------------------------------------------------------------------------------------------

// KYTY_GBCOPY_REMAP (gbCopyRemap.h has the rule): a title whose patches render at a lower resolution
// still allocates its G-buffer copy at the full one; the copy's writer and readers then get the
// smaller extent, so a decal reads the texel under it.
const std::vector<GbCopyRemap>& GbCopyRemaps() {
	static const std::vector<GbCopyRemap> remaps = [] {
		std::vector<GbCopyRemap> out;
		const char*              value = std::getenv("KYTY_GBCOPY_REMAP");
		if (value == nullptr || value[0] == 0 || std::strcmp(value, "0") == 0) {
			return out;
		}
		if (std::strcmp(value, "auto") == 0) {
			GbCopyChoices::DeriveFrom(
			    reinterpret_cast<GbCopyChoices::CountFn>(dlsym(RTLD_DEFAULT, "nps5_choices_count")),
			    reinterpret_cast<GbCopyChoices::DescFn>(dlsym(RTLD_DEFAULT, "nps5_choices_desc")),
			    reinterpret_cast<GbCopyChoices::GetFn>(dlsym(RTLD_DEFAULT, "nps5_choices_get")), out);
		} else {
			(void)ParseGbCopyPairs(value, out);
		}
		for (const auto& r: out) {
			PSM_LOG("KYTY_GBCOPY_REMAP: RGB10A2 textures %ux%u -> %ux%u", r.from_w, r.from_h, r.to_w,
			        r.to_h);
		}
		return out;
	}();
	return remaps;
}

bool Decode(const uint32_t* words, const ViewUse& use, Wanted& w) {
	ShaderTextureResource t {};
	std::memcpy(t.fields, words, use.r128 ? 16 : 32);
	if (t.IsNull()) {
		return false;
	}
	const auto type  = t.Type();
	const bool msaa  = type == Prospero::ImageType::kColor2DMsaa ||
	                  type == Prospero::ImageType::kColor2DMsaaArray;
	const bool array = type == Prospero::ImageType::kColor1DArray ||
	                   type == Prospero::ImageType::kColor2DArray ||
	                   type == Prospero::ImageType::kColor2DMsaaArray ||
	                   type == Prospero::ImageType::kCube;
	const bool one_d = type == Prospero::ImageType::kColor1D || type == Prospero::ImageType::kColor1DArray;
	if (static_cast<uint32_t>(type) < 8) {
		return false; // not an image descriptor
	}
	const auto format = use.depth_bits ? Prospero::BufferFormat::k16UNorm : t.Format();
	w.format          = Format(format, use.depth_compare);
	if (!w.format.IsValid()) {
		G().stats.unsupported++;
		Unsupported("texture format");
		return false;
	}
	auto& l   = w.layout;
	w.address = t.Base40();
	l.format  = format;
	l.tile    = t.TileMode();
	l.width   = t.Width5() + 1u;
	l.height  = one_d ? 1u : t.Height5() + 1u;
	l.volume  = type == Prospero::ImageType::kColor3D;
	const uint32_t depth = t.Depth() + 1u;
	l.depth  = l.volume ? depth : 1u;
	l.layers = array ? depth : 1u;
	if (type == Prospero::ImageType::kCube) {
		l.layers = std::max(l.layers, 6u);
	}
	if (w.format.pixel_format == MTLPixelFormatRGB10A2Unorm && !use.r128 &&
	    type == Prospero::ImageType::kColor2D && t.MaxMip() == 0) {
		(void)ApplyGbCopyRemap(GbCopyRemaps(), l.width, l.height);
	}
	const uint32_t last = t.LastLevel(), base = t.BaseLevel();
	if (msaa) {
		w.samples       = 1u << std::min(last, 3u);
		l.layout_levels = l.levels = 1;
	} else {
		l.layout_levels = std::max((use.r128 ? last : t.MaxMip()) + 1u, 1u);
		const uint32_t largest = std::max({l.width, l.height, l.volume ? l.depth : 1u});
		l.levels = std::min(l.layout_levels, static_cast<uint32_t>(std::bit_width(largest)));
		if (base > last) {
			return false;
		}
		w.base_level  = std::min(base, l.levels - 1);
		w.level_count = std::min(last, l.levels - 1) - w.base_level + 1;
		// T# MIN_LOD hides the levels above it (streaming): Metal has no such view field, so the
		// view starts at that level.
		if (const uint32_t first = t.MinLod() / 256u; !use.storage && G().min_lod && first > w.base_level) {
			const auto end = w.base_level + w.level_count;
			w.base_level   = std::min(first, end - 1);
			w.level_count  = end - w.base_level;
		}
		if (use.storage && !use.mip_dynamic) {
			w.base_level  = std::min(w.base_level + use.mip, l.levels - 1);
			w.level_count = 1;
		}
	}
	if (array || type == Prospero::ImageType::kColor2D || type == Prospero::ImageType::kColor1D ||
	    msaa) {
		w.base_layer = std::min<uint32_t>(t.BaseArray5(), l.layers - 1);
	}
	w.layer_count = use.dim == ViewUse::Dim::D2Array || use.dim == ViewUse::Dim::D2MsArray
	                    ? l.layers - w.base_layer
	                    : 1u;
	w.dst_sel = use.identity || use.storage ? 0xfacu : t.DstSelXYZW();
	if (l.width > 16384 || l.height > 16384 || l.depth > 2048 || l.layers > 2048) {
		return false;
	}
	return true;
}

id<MTLTexture> ViewOf(Surface& s, const Wanted& w, const ViewUse& use) {
	MTLTextureType type = MTLTextureType2D;
	switch (use.dim) {
		case ViewUse::Dim::D2: type = MTLTextureType2D; break;
		case ViewUse::Dim::D2Array: type = MTLTextureType2DArray; break;
		case ViewUse::Dim::D3: type = MTLTextureType3D; break;
		case ViewUse::Dim::D2Ms: type = MTLTextureType2DMultisample; break;
		case ViewUse::Dim::D2MsArray: type = MTLTextureType2DMultisampleArray; break;
	}
	if ((type == MTLTextureType3D) != s.layout.volume ||
	    (s.samples > 1) != (type == MTLTextureType2DMultisample ||
	                        type == MTLTextureType2DMultisampleArray)) {
		Unsupported("texture view of another dimension");
		return nil;
	}
	View v;
	v.type   = static_cast<uint32_t>(type);
	v.format = s.is_depth || s.is_stencil ? s.pixel_format
	           : use.atomic               ? uint32_t {MTLPixelFormatR32Uint}
	           : use.storage              ? w.format.storage_format
	                                      : w.format.pixel_format;
	const auto level_max = static_cast<uint32_t>(s.texture.mipmapLevelCount);
	const auto base      = w.base_level > s.first ? w.base_level - s.first : 0u;
	const auto hidden    = w.base_level < s.first ? s.first - w.base_level : 0u; // finer than it holds
	v.level  = static_cast<uint16_t>(std::min(base, level_max - 1));
	v.levels = static_cast<uint16_t>(
	    std::min(w.level_count > hidden ? w.level_count - hidden : 1u, level_max - v.level));
	const auto slice_max = s.layout.volume ? 1u : s.layout.layers;
	v.slice  = static_cast<uint16_t>(std::min(w.base_layer, slice_max - 1));
	v.slices = static_cast<uint16_t>(s.layout.volume ? 1u : std::min(w.layer_count, slice_max - v.slice));
	v.swizzle = ViewSwizzle(w.dst_sel, s.is_depth || use.storage ? Prospero::ColorComponentMapping {}
	                                                             : w.format.host_to_storage);
	if ((s.is_depth || s.is_stencil) && !use.depth_compare) {
		// One guest component: green and blue read 0, alpha 1 (Metal repeats the depth in all three).
		for (auto& c: v.swizzle.c) {
			c = c == 3 || c == 4 ? uint8_t {0} : c == 5 ? uint8_t {1} : c;
		}
	}
	if (v.type == static_cast<uint32_t>(BaseType(s)) && v.format == s.pixel_format && v.level == 0 &&
	    v.levels == level_max && v.slice == 0 && v.slices == slice_max && v.swizzle.IsIdentity()) {
		return s.texture;
	}
	auto& g = G();
	for (auto& o: s.views) {
		if (o.type == v.type && o.format == v.format && o.level == v.level && o.levels == v.levels &&
		    o.slice == v.slice && o.slices == v.slices && o.swizzle == v.swizzle) {
			if (g.reuse.view_cap != 0) {
				o.use_frame = g.frame;
				o.use_tick  = Sync::CurrentTick();
			}
			return o.texture;
		}
	}
	const auto sw = [&](uint32_t i) { return static_cast<MTLTextureSwizzle>(v.swizzle.c[i]); };
	v.texture = [s.texture
	    newTextureViewWithPixelFormat:static_cast<MTLPixelFormat>(v.format)
	                      textureType:type
	                           levels:NSMakeRange(v.level, v.levels)
	                           slices:NSMakeRange(v.slice, v.slices)
	                          swizzle:MTLTextureSwizzleChannelsMake(sw(0), sw(1), sw(2), sw(3))];
	if (v.texture == nil) {
		Unsupported("texture view creation failed");
		return nil;
	}
	if (g.reuse.view_cap != 0) {
		v.use_frame = g.frame;
		v.use_tick  = Sync::CurrentTick();
	}
	g.stats.views++;
	s.views.push_back(v);
	if (g.reuse.view_cap != 0 && s.views.size() > g.reuse.view_cap) {
		std::vector<TexReuse::ViewSlot> slots;
		slots.reserve(s.views.size());
		for (size_t i = 0; i < s.views.size(); i++) {
			slots.push_back({i, s.views[i].use_frame, s.views[i].use_tick});
		}
		std::vector<size_t> evict_desc;
		if (TexReuse::SelectViewEvictions(slots, g.reuse.view_cap, g.frame, Sync::KnownGpuTick(), evict_desc) != 0) {
			for (const size_t idx: evict_desc) {
				id<MTLTexture> old_view = s.views[idx].texture;
				Sync::DeferOperation([old_view]() mutable { old_view = nil; });
				s.views.erase(s.views.begin() + static_cast<ptrdiff_t>(idx));
				g.view_cap_evictions++;
			}
			// Invalidate cached Entry::view raw pointers for this surface (caller reads s.serial next).
			s.serial = g.next_serial++;
		}
	}
	return v.texture;
}

id<MTLTexture> NullTexture(const ViewUse& use) {
	auto& g = G();
	const uint64_t key = static_cast<uint64_t>(use.dim) | (static_cast<uint64_t>(use.numeric) << 8u) |
	                     (use.storage ? 1ull << 16u : 0) | (use.depth_compare ? 1ull << 17u : 0) |
	                     (use.atomic ? 1ull << 18u : 0) | (use.atomic64 ? 1ull << 19u : 0);
	auto& texture = g.nulls[key];
	if (texture != nil) {
		return texture;
	}
	const bool ms = use.dim == ViewUse::Dim::D2Ms || use.dim == ViewUse::Dim::D2MsArray;
	auto*      d  = [MTLTextureDescriptor new];
	switch (use.dim) {
		case ViewUse::Dim::D2: d.textureType = MTLTextureType2D; break;
		case ViewUse::Dim::D2Array: d.textureType = MTLTextureType2DArray; break;
		case ViewUse::Dim::D3: d.textureType = MTLTextureType3D; break;
		case ViewUse::Dim::D2Ms: d.textureType = MTLTextureType2DMultisample; break;
		case ViewUse::Dim::D2MsArray: d.textureType = MTLTextureType2DMultisampleArray; break;
	}
	if (use.depth_compare) {
		d.pixelFormat = MTLPixelFormatDepth32Float;
	} else if (use.atomic64) {
		d.pixelFormat = MTLPixelFormatRG32Uint;
	} else if (use.atomic) {
		d.pixelFormat = MTLPixelFormatR32Uint;
	} else {
		switch (use.numeric) {
			case Prospero::TextureNumericClass::Uint: d.pixelFormat = MTLPixelFormatRGBA32Uint; break;
			case Prospero::TextureNumericClass::Sint: d.pixelFormat = MTLPixelFormatRGBA32Sint; break;
			default: d.pixelFormat = MTLPixelFormatRGBA8Unorm; break;
		}
	}
	d.width = d.height = 1;
	d.sampleCount      = ms ? 4 : 1;
	d.usage            = MTLTextureUsageShaderRead;
	if (use.storage) {
		d.usage |= MTLTextureUsageShaderWrite;
	}
	if (use.atomic || use.atomic64) {
		d.usage |= MTLTextureUsageShaderAtomic;
	}
	// Uninitialised private texels can hold anything: shared ones are written here.
	const bool shared = !ms && !use.depth_compare;
	d.storageMode     = shared ? MTLStorageModeShared : MTLStorageModePrivate;
	if (!shared) {
		d.usage |= MTLTextureUsageRenderTarget;
	}
	texture       = [g.device newTextureWithDescriptor:d];
	texture.label = @"psm null texture";
	if (shared) {
		const uint8_t zero[16] = {};
		[texture replaceRegion:MTLRegionMake3D(0, 0, 0, 1, 1, 1)
		           mipmapLevel:0
		                 slice:0
		             withBytes:zero
		           bytesPerRow:16
		         bytesPerImage:16];
	} else {
		// A clear pass of its own.
		auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
		if (use.depth_compare) {
			pass.depthAttachment.texture     = texture;
			pass.depthAttachment.loadAction  = MTLLoadActionClear;
			pass.depthAttachment.storeAction = MTLStoreActionStore;
			pass.depthAttachment.clearDepth  = 0.0;
		} else {
			pass.colorAttachments[0].texture     = texture;
			pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
			pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		}
		id<MTLCommandBuffer> cb = [g.queue commandBuffer];
		[[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
		if (Guard::WatchSide(cb)) {
			[cb commit];
		}
	}
	Memory::AddResident(texture);
	return texture;
}

TextureRef NullRef(const ViewUse& use) {
	TextureRef ref;
	ref.texture     = NullTexture(use);
	ref.base        = ref.texture;
	ref.resource_id = ref.texture.gpuResourceID._impl;
	ref.null        = true;
	ref.stable      = true;
	ref.plannable   = true;
	return ref;
}

// A lookup of the binder: what it has resolved so far is resolved again when the tick changes. Not so
// in a pass that is being begun (AcquireTarget): nothing may commit there.
struct MayCommit {
	MayCommit() { G().may_commit = true; }
	~MayCommit() { G().may_commit = false; }
	MayCommit(const MayCommit&)            = delete;
	MayCommit& operator=(const MayCommit&) = delete;
};

// The GPU writes the surface in the tick being recorded.
void NoteWritten(Surface& s) {
	auto& g        = G();
	if (s.write_frame != g.frame && (SurfWindow().Hits(s.address, s.size) || SurfDim(s))) [[unlikely]] {
		SurfLine("written (first this frame)", s);
	}
	if (!s.gpu_written) {
		// A T# of the same memory in another form may now be a copy of it (FindMirror).
		if (const auto* list = SurfacesAt(s.address); list != nullptr && list->size() > 1) {
			g.registry_epoch++;
			MovedAt(s.address);
		}
	}
	(void)NoteImageWritten(s.address, s.size); // (nothing to do without armed surface fills)
	s.has_content  = true;
	s.gpu_written  = true;
	s.memory_newer = false;
	s.proven_clear = false;
	s.write_serial = g.next_write++;
	s.write_mark   = Sync::ImageWriteMark();
	const auto tick = Sync::CurrentTick();
	if (s.write_frame != g.frame || s.version == 0) {
		// Arms the watch: only a later CPU or buffer write makes guest memory count again.
		s.stamp   = Memory::Stamp(s.address, s.size);
		s.version = Memory::Version(s.address, s.size, Memory::WatchReason::Target);
		s.kept_hash = 0;
		if (g.keep_partial || ReuploadLogFrom() > 0) Memory::PageVersions(s.address, s.size, s.armed_pages);
		if (SharesPages(s)) {
			s.kept_hash = GuestHash(s);
			const State::Kept range {s.address, s.address + s.size};
			if (std::none_of(g.kept.begin(), g.kept.end(),
			                 [&](const auto& k) { return k.lo == range.lo && k.hi == range.hi; })) {
				if (g.kept.size() >= 256) { // surfaces long gone
					g.kept.erase(g.kept.begin(), g.kept.begin() + 128);
				}
				g.kept.push_back(range);
			}
		}
	}
	s.write_frame = g.frame;
	s.use_tick  = tick;
	s.use_frame = g.frame;
}

} // namespace

ViewUse ViewUseOf(const ShaderRecompiler::IR::ImageResource& r) {
	using Dim = ShaderRecompiler::Decoder::ImageDimension;
	ViewUse use;
	switch (r.dimension) {
		case Dim::Dim1DArray:
		case Dim::Dim2DArray: use.dim = ViewUse::Dim::D2Array; break;
		case Dim::Dim3D: use.dim = ViewUse::Dim::D3; break;
		case Dim::Dim2DMsaa: use.dim = ViewUse::Dim::D2Ms; break;
		case Dim::Dim2DMsaaArray: use.dim = ViewUse::Dim::D2MsArray; break;
		default: use.dim = ViewUse::Dim::D2; break;
	}
	use.storage       = r.written;
	use.atomic        = r.written && r.atomic && !r.atomic64;
	use.atomic64      = r.written && r.atomic && r.atomic64;
	use.depth_compare = r.depth_compare && !r.written;
	use.identity      = r.written || r.conversion_format != Prospero::BufferFormat::kInvalid;
	use.depth_bits    = ShaderRecompiler::IR::ReadsDepthBits(r);
	use.r128          = r.r128;
	use.mip_dynamic   = false; // per-mip views (ViewUse::mip)
	use.numeric       = r.numeric_class;
	return use;
}

// NPS5_PSM_QUICK_BIND=1 (off): GetTexture and GetSamplerId look at the last answers first.
static bool QuickBind() {
	static const bool on = EnvBool("NPS5_PSM_QUICK_BIND", false);
	return on;
}

// A storage image over a depth buffer or a stencil plane (the same memory as plain numbers: a compute
// pass that exports depth). It is a texture of its own here, so before a program stores into some of
// it, it takes what was drawn, a pending fast clear included. The way back is TakeDepthNumbers.
// NPS5_PSM_IMAGE_FROM_DEPTH=0: it does not (its other texels are what programs left there before).
static void TakeFromDepth(const uint32_t* words, const ViewUse& use) {
	static const bool on = EnvBool("NPS5_PSM_IMAGE_FROM_DEPTH", true);
	if (!on || use.r128) {
		return;
	}
	ShaderTextureResource t {};
	std::memcpy(t.fields, words, 32);
	const auto address = t.Base40();
	const auto newest  = [&]() -> Surface* {
		const auto* list  = SurfacesAt(address);
		Surface*    plane = nullptr;
		for (size_t i = 0; list != nullptr && i < list->size(); i++) {
			auto* p = (*list)[i].get();
			if ((p->is_depth || p->is_stencil) && p->gpu_written && p->texture != nil &&
			    p->samples == 1 && p->layout.tile == t.TileMode() &&
			    (plane == nullptr || p->write_serial > plane->write_serial)) {
				plane = p;
			}
		}
		return plane;
	};
	auto* plane = newest();
	if (plane == nullptr) {
		return;
	}
	Wanted w;
	if (!Decode(words, use, w) || w.samples != 1 || w.format.bytes != plane->bytes ||
	    !SameExtent(*plane, w.layout, 1) || w.layout.layers != plane->layout.layers) {
		return;
	}
	const auto uid = plane->uid;
	MaterializeDepthClear(address, plane->texture);
	plane = newest();
	if (plane == nullptr || plane->uid != uid) {
		return;
	}
	bool  shared = false;
	auto* image  = ResolveSurface(w, use, &shared);
	if (image == nullptr || image == plane || image->texture == nil ||
	    (image->gpu_written && image->write_serial >= plane->write_serial)) {
		return;
	}
	CopyReinterpret(*plane, *image);
	if (DumpBusy()) [[unlikely]] {
		PSM_LOG("cslog image 0x%llx takes depth %p -> %p", (unsigned long long)address, (__bridge void*)plane->texture,
		        (__bridge void*)image->texture);
	}
	NoteWritten(*image);
	image->write_serial = plane->write_serial; // the same contents
	static uint32_t logged = 0;
	if (logged++ < 8) {
		PSM_LOG("%s 0x%llx %ux%u is stored into as an image: its texels go there first",
		        plane->is_depth ? "depth buffer" : "stencil", (unsigned long long)address,
		        plane->layout.width, plane->layout.height);
	}
}

namespace {
bool ResolveAlias(Surface& s, bool* clear_all = nullptr);
void ClearSurfaceNow(Surface& s, const char* why);
} // namespace

TextureRef GetTexture(const uint32_t* words, const ViewUse& use) {
	CheckOwner("GetTexture");
	auto& g = G();
	const MayCommit commits;
	ApplyUnmaps();
	if (use.storage) {
		TakeFromDepth(words, use);
	}
	g.stats.lookups++;
	Key key {};
	std::memcpy(key.words, words, use.r128 ? 16 : 32);
	key.use[0] = static_cast<uint32_t>(use.dim) | (use.storage ? 1u << 8u : 0) |
	             (use.atomic ? 1u << 9u : 0) | (use.atomic64 ? 1u << 15u : 0) | (use.depth_compare ? 1u << 10u : 0) |
	             (use.identity ? 1u << 11u : 0) | (use.r128 ? 1u << 12u : 0) |
	             (use.mip_dynamic ? 1u << 13u : 0) | (use.depth_bits ? 1u << 14u : 0) | (static_cast<uint32_t>(use.mip) << 16u);
	key.use[1] = static_cast<uint32_t>(use.numeric);

	Entry* entry    = nullptr;
	bool   inserted = false;
	const auto find = [&] {
		const auto [it, fresh] = g.entries.try_emplace(key);
		entry                  = &it->second;
		inserted               = fresh;
	};
	if (QuickBind()) { // the last answer of each of 4,096 keys, before the hash table is asked
		struct Last {
			Key      key;
			Entry*   entry   = nullptr;
			uint64_t cleared = 0;
		};
		static auto* lasts = new std::array<Last, 4096>; // recording thread
		const auto   hash  = (key.words[0] * 0x9e3779b1u) ^ (key.words[1] * 0xc2b2ae35u) ^
		                  (key.words[3] * 0x85ebca6bu) ^ (key.use[0] * 0x27d4eb2fu);
		auto& last = (*lasts)[hash >> 20u];
		if (last.entry != nullptr && last.cleared == g.entries_cleared && last.key == key) {
			entry = last.entry;
		} else {
			find();
			last = {key, entry, g.entries_cleared};
		}
	} else {
		find();
	}
	if (inserted || entry->epoch != g.registry_epoch || entry->shared ||
	    (entry->surface != nullptr && entry->serial != entry->surface->serial)) {
		Wanted   w;
		bool     shared  = false;
		Surface* surface = Decode(words, use, w) && Memory::MappedSpan(w.address, 1) != 0
		                       ? ResolveSurface(w, use, &shared)
		                       : nullptr;
		// ResolveSurface can drop entries only through DropSurface, which it does not call.
		id<MTLTexture> view = nil;
		if (surface != nullptr) {
			NoteImageMeta(*surface, words, use);
			EnsureCurrent(*surface);
			view = surface->texture != nil ? ViewOf(*surface, w, use) : nil;
		}
		entry->surface     = view != nil ? surface : nullptr;
		entry->view        = view;
		entry->first_level = static_cast<uint8_t>(view != nil ? std::max(w.base_level, surface->first) : 0u);
		entry->serial      = view != nil ? surface->serial : 0;
		entry->resource_id = view != nil ? view.gpuResourceID._impl : 0;
		entry->storage     = use.storage;
		entry->meta        = MetaAddressOf(words, use);
		entry->says_meta   = view != nil && !use.r128 && (entry->meta != 0 || !use.storage);
		entry->shared      = shared;
		entry->epoch       = g.registry_epoch;
	} else {
		g.stats.hits++;
	}
	if (entry->surface == nullptr) {
		g.stats.null_binds++;
		if (inserted && (words[0] != 0 || (words[1] & 0xffu) != 0)) {
			static uint32_t logged = 0;
			if (logged++ < 24) {
				PSM_LOG("texture bound as null: %08x %08x %08x %08x %08x %08x %08x %08x dim %u%s%s",
				        words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7],
				        uint32_t(use.dim), use.storage ? " storage" : "",
				        use.depth_compare ? " compare" : "");
			}
		}
		return NullRef(use);
	}
	auto& s = *entry->surface;
	if (entry->says_meta && s.meta != entry->meta) {
		NoteImageMeta(s, words, use); // (the last T# of it had other compression data, or none)
	}
	if (!s.target && !use.storage && entry->meta != 0 && ClearWaits(s)) {
		// Nothing has written it: what it shows is this clear (an engine's layer that stays empty).
		s.target = true;
		g.registry_epoch++;
		MovedAt(s.address);
		if (!Recreate(s, s.usage | TargetUsage(s, false), s.layout.layers, s.layout.levels)) {
			return NullRef(use);
		}
		NoteImageMeta(s, words, use);
	}
	if (g.first_use.alias_clear_all && s.gpu_written && s.alias_checked_write != g.next_write) {
		s.alias_checked_write = g.next_write;
		if (ResolveAlias(s)) {
			ClearSurfaceNow(s, use.storage ? "storage T#" : "sampled T#");
		}
	}
	EnsureCurrent(s);
	if (entry->serial != s.serial) {
		// Renamed by EnsureCurrent: the view of the new texture.
		Wanted w;
		id<MTLTexture> view = s.texture != nil && Decode(words, use, w) ? ViewOf(s, w, use) : nil;
		if (view == nil) {
			return NullRef(use);
		}
		entry->view        = view;
		entry->first_level = static_cast<uint8_t>(std::max(w.base_level, s.first));
		entry->serial      = s.serial;
		entry->resource_id = view.gpuResourceID._impl;
	}
	s.use_tick  = Sync::CurrentTick();
	s.use_frame = g.frame;
	if (use.storage) {
		NoteWritten(s);
	}
	TextureRef ref;
	ref.texture     = entry->view;
	ref.resource_id = entry->resource_id;
	ref.base        = s.texture;
	if (s.target) {
		NoteTargetRead(s.texture); // NPS5_PSM_DEADRT (not while a pass attaches it)
	}
	ref.version     = entry->serial;
	ref.target      = s.target;
	ref.mark        = s.write_mark;
	ref.first_level = entry->first_level;
	ref.stable      = !s.target && s.mirror_uid == 0 && !entry->shared;
	ref.surface     = &s;
	ref.plannable   = ref.stable && entry->meta == 0 && s.meta == 0;
	return ref;
}

TextureMetaFacts TextureMetaOf(const uint32_t* words, const ViewUse& use) {
	TextureMetaFacts out;
	if (use.r128) {
		return out;
	}
	ShaderTextureResource t {};
	std::memcpy(t.fields, words, 32);
	out.compressed = t.MetaCompress();
	out.raw_meta   = t.MetaAddr() << 8u;
	out.meta       = MetaAddressOf(words, use);
	if (out.raw_meta != 0) {
		SurfaceMeta meta;
		meta.kind       = MetaKind::Dcc;
		meta.address    = out.raw_meta;
		out.clear_waits = MetaClearPending(meta, 0, 1);
	}
	out.fill_waits = SurfaceFillPending(t.Base40());
	return out;
}

void LogSurface(const char* what, void* surface) {
	if (surface != nullptr) SurfLine(what, *static_cast<Surface*>(surface));
}

void TouchTexture(void* surface) {
	auto&           s = *static_cast<Surface*>(surface);
	const MayCommit commits;
	EnsureCurrent(s);
	s.use_tick  = Sync::CurrentTick();
	s.use_frame = G().frame;
}

uint64_t TexturePlanGlobal() noexcept {
	const auto& g = G();
	if (g.strict || g.unmap_flag.load(std::memory_order_relaxed) ||
	    g.failed_flag.load(std::memory_order_relaxed)) {
		return 0;
	}
	return 1 + (g.plan_drops << 32u) + (Memory::MapGeneration() & 0xffffffffu);
}

uint64_t TexturePlanSurfaceGen(const void* surface) noexcept {
	return static_cast<const Surface*>(surface)->plan_gen;
}

uint64_t TexturePlanAddressGen(uint64_t address) noexcept {
	const auto& g  = G();
	const auto  it = g.plan_addresses.find(address);
	return it != g.plan_addresses.end() ? it->second : 0;
}

uint64_t TexturePlanTouch(void* surface) {
	TouchTexture(surface);
	const auto& s = *static_cast<const Surface*>(surface);
	return s.texture == nil || s.target || s.mirror_uid != 0 || s.meta != 0 ? 0 : s.serial;
}

uint64_t TextureAddressOf(const uint32_t* words) noexcept {
	ShaderTextureResource t {};
	std::memcpy(t.fields, words, 16);
	return t.Base40();
}

TexturePlanCounts GetTexturePlanCounts() noexcept {
	return {G().plan_moves, G().plan_drops};
}

uint64_t TextureStamp() noexcept {
	const auto& g = G();
	if (g.strict || g.unmap_flag.load(std::memory_order_relaxed) ||
	    g.failed_flag.load(std::memory_order_relaxed)) {
		return 0;
	}
	return g.registry_epoch + g.next_serial; // both only grow
}

// --- stand-in fills ------------------------------------------------------------------------------

id<MTLTexture> AcquireForFill(const uint32_t* words, const ViewUse& use) {
	auto&      g   = G();
	const auto ref = GetTexture(words, use);
	Wanted     w;
	if (ref.null || ref.base == nil || !Decode(words, use, w)) {
		return nil;
	}
	auto* list = SurfacesAt(w.address);
	for (size_t i = 0; list != nullptr && i < list->size(); i++) {
		auto& s = *(*list)[i];
		if (s.texture != ref.base) {
			continue;
		}
		if (s.is_depth || s.is_stencil || s.block != 1 || s.samples != 1) {
			return nil;
		}
		if (!s.target || !s.gpu_written) {
			s.target = true;
			g.registry_epoch++; // T#s of the address resolve again
			MovedAt(s.address);
		}
		if (s.first != 0) { // a trimmed chain: a target holds every level (AcquireTarget would drop it)
			SetFirst(s, 0);
			if (!MakeTexture(s, TargetUsage(s, false) | s.usage)) {
				return nil;
			}
		}
		s.mirror_uid = 0;
		NoteWritten(s);
		return s.texture;
	}
	return nil;
}

bool ClearToWords(id<MTLTexture> texture, const uint32_t color[4]) {
	double value[4];
	for (uint32_t i = 0; i < 4; i++) {
		switch (texture.pixelFormat) {
			case MTLPixelFormatR8Uint:
			case MTLPixelFormatRG8Uint:
			case MTLPixelFormatRGBA8Uint:
			case MTLPixelFormatR16Uint:
			case MTLPixelFormatRG16Uint:
			case MTLPixelFormatRGBA16Uint:
			case MTLPixelFormatR32Uint:
			case MTLPixelFormatRG32Uint:
			case MTLPixelFormatRGBA32Uint:
			case MTLPixelFormatRGB10A2Uint: value[i] = color[i]; break;
			case MTLPixelFormatR8Sint:
			case MTLPixelFormatRG8Sint:
			case MTLPixelFormatRGBA8Sint:
			case MTLPixelFormatR16Sint:
			case MTLPixelFormatRG16Sint:
			case MTLPixelFormatRGBA16Sint:
			case MTLPixelFormatR32Sint:
			case MTLPixelFormatRG32Sint:
			case MTLPixelFormatRGBA32Sint: value[i] = static_cast<int32_t>(color[i]); break;
			default: value[i] = std::bit_cast<float>(color[i]); break;
		}
	}
	EndPass(EndReason::Clear);
	auto* pass                           = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture     = texture;
	pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	pass.colorAttachments[0].clearColor  = MTLClearColorMake(value[0], value[1], value[2], value[3]);
	if (BeginRenderPass(pass) == nil) {
		return false;
	}
	EndRenderPass();
	return true;
}

TextureRef StandInTexture(const uint32_t* words, const ViewUse& use, const uint32_t color[4]) {
	struct Made {
		uint32_t       format = 0;
		ViewUse::Dim   dim    = ViewUse::Dim::D2;
		SwizzleInfo    swizzle;
		uint32_t       color[4] {};
		id<MTLTexture> base = nil, view = nil;
	};
	static std::vector<Made> made; // a few, kept
	TextureRef               ref;
	Wanted                   w;
	if (use.storage || use.depth_compare || use.dim == ViewUse::Dim::D2Ms ||
	    use.dim == ViewUse::Dim::D2MsArray || !Decode(words, use, w) || w.format.block != 1 ||
	    w.format.depth || w.samples != 1) {
		return ref;
	}
	const auto  swizzle = ViewSwizzle(w.dst_sel, w.format.host_to_storage);
	const Made* found   = nullptr;
	for (const auto& m: made) {
		if (m.format == w.format.pixel_format && m.dim == use.dim && m.swizzle == swizzle &&
		    std::equal(color, color + 4, m.color)) {
			found = &m;
		}
	}
	if (found == nullptr) {
		Made m {w.format.pixel_format, use.dim, swizzle};
		std::copy_n(color, 4, m.color);
		auto* d       = [MTLTextureDescriptor new];
		d.textureType = use.dim == ViewUse::Dim::D3        ? MTLTextureType3D
		                : use.dim == ViewUse::Dim::D2Array ? MTLTextureType2DArray
		                                                   : MTLTextureType2D;
		d.pixelFormat = static_cast<MTLPixelFormat>(m.format);
		d.width = d.height = 1;
		d.storageMode      = MTLStorageModePrivate;
		d.usage            = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
		m.base             = [G().device newTextureWithDescriptor:d];
		m.base.label       = @"psm stand-in";
		if (m.base == nil || !ClearToWords(m.base, color)) {
			return ref;
		}
		const auto sw = [&](uint32_t i) { return static_cast<MTLTextureSwizzle>(swizzle.c[i]); };
		m.view        = swizzle.IsIdentity()
		                    ? m.base
		                    : [m.base newTextureViewWithPixelFormat:d.pixelFormat
                                                textureType:d.textureType
                                                     levels:NSMakeRange(0, 1)
                                                     slices:NSMakeRange(0, 1)
                                                    swizzle:MTLTextureSwizzleChannelsMake(
                                                                sw(0), sw(1), sw(2), sw(3))];
		if (m.view == nil) {
			return ref;
		}
		Memory::AddResident(m.base);
		found = &made.emplace_back(m);
	}
	ref.texture     = found->view;
	ref.resource_id = found->view.gpuResourceID._impl;
	ref.base        = found->base;
	return ref;
}

// --- targets -------------------------------------------------------------------------------------

namespace {

PixelFormatInfo TargetInfo(const SurfaceDesc& d) {
	auto info = Format(d.format, d.is_depth);
	if (d.is_stencil) {
		info              = {};
		info.pixel_format = info.storage_format = MTLPixelFormatStencil8;
		info.bytes                              = 1;
	}
	return info;
}

TextureLayoutDesc TargetLayout(const SurfaceDesc& d) {
	TextureLayoutDesc l;
	l.format        = d.is_stencil ? Prospero::BufferFormat::k8UInt : d.format;
	l.tile          = d.tile;
	l.width         = d.width;
	l.height        = d.height;
	l.depth         = d.volume ? d.depth : 1;
	l.layers        = d.volume ? 1 : d.layers;
	l.levels        = d.levels;
	l.layout_levels = d.levels;
	l.volume        = d.volume;
	return l;
}

Surface* FindTarget(const SurfaceDesc& d, const PixelFormatInfo& info, const TextureLayoutDesc& l) {
	Surface* best = nullptr;
	if (auto* list = SurfacesAt(d.address); list != nullptr) {
		for (auto& p: *list) {
			auto& s = *p;
			if (SameExtent(s, l, d.samples) && s.is_depth == d.is_depth &&
			    s.is_stencil == d.is_stencil && ViewCompatible(s.pixel_format, info.pixel_format) &&
			    (best == nullptr || s.acquired > best->acquired)) {
				best = &s;
			}
		}
	}
	return best;
}

} // namespace

namespace {

const std::vector<Surface*>& Targets() {
	auto& g = G();
	if (g.targets_epoch != g.registry_epoch) {
		g.targets.clear();
		for (const auto& [address, list]: g.surfaces) {
			for (const auto& p: list) {
				if (p->target) {
					g.targets.push_back(p.get());
				}
			}
		}
		g.targets_epoch = g.registry_epoch;
	}
	return g.targets;
}

// Clears every mip and slice/depth plane of `s` in-order on the main command buffer.
void ClearSurfaceNow(Surface& s, const char* why) {
	if (s.texture == nil) {
		return;
	}
	if ((s.usage & MTLTextureUsageRenderTarget) != 0) {
		EndPass(EndReason::Clear);
		for (NSUInteger mip = 0; mip < s.texture.mipmapLevelCount; ++mip) {
			auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
			FirstUse::ZeroAttachment(pass, s.texture.pixelFormat, mip, s.texture.arrayLength, s.texture.depth).texture =
			    s.texture;
			if (BeginRenderPass(pass) == nil) {
				Unsupported("alias clear encoder");
				return;
			}
			EndRenderPass();
		}
	} else if (s.samples == 1) {
		std::vector<FirstUse::BlitZeroCopy> copies;
		const uint64_t need = FirstUse::BuildBlitZeroPlan(
		    static_cast<uint32_t>(s.texture.width), static_cast<uint32_t>(s.texture.height),
		    static_cast<uint32_t>(s.texture.depth), static_cast<uint32_t>(s.texture.arrayLength),
		    static_cast<uint32_t>(s.texture.mipmapLevelCount), s.bytes, s.block, s.layout.volume,
		    FirstUse::ZeroStripBytes, copies);
		if (need == 0) {
			return;
		}
		id<MTLBuffer> zero = EnsureZeroBuffer(need);
		if (zero == nil) {
			return;
		}
		EndPass(EndReason::Blit);
		FirstUse::EncodeBlitZero(BlitEncoder(), s.texture, zero, copies);
	}
	static uint32_t logged = 0;
	if (logged++ < 16) {
		PSM_LOG("alias clear #%u f%llu: 0x%llx+0x%llx %ux%ux%u l%u pf %u (%s)", logged,
		        static_cast<unsigned long long>(G().frame), static_cast<unsigned long long>(s.address),
		        static_cast<unsigned long long>(s.size), s.layout.width, s.layout.height,
		        s.layout.volume ? s.layout.depth : s.layout.layers, s.layout.levels, s.pixel_format, why);
	}
}

// Another target that covers the surface's whole guest range was written after it (transient heaps):
// its texels are stale. True: they may be dropped. A reinterpretation of the same image (address,
// extent, element size) is copied over instead.
// With NPS5_PSM_ALIAS_CLEAR_ALL=1, also catches cross-boundary partial overlap (ReachedFromOutside)
// and multi-target full coverage, and reports whether all mips/slices must be cleared in-order.
bool ResolveAlias(Surface& s, bool* clear_all) {
	if (clear_all != nullptr) {
		*clear_all = false;
	}
	auto& g = G();
	if (!g.alias_fresh || !s.gpu_written) {
		return false;
	}
	// Two float formats of one size are two images in turn, not one image read as another.
	const auto floats = [](const Surface& t) {
		return Format(t.layout.format).numeric == Prospero::TextureNumericClass::Float &&
		       (t.pixel_format == MTLPixelFormatR32Float || t.pixel_format == MTLPixelFormatRG11B10Float ||
		        t.pixel_format == MTLPixelFormatRG16Float || t.pixel_format == MTLPixelFormatRG32Float ||
		        t.pixel_format == MTLPixelFormatRGBA16Float);
	};
	if (g.first_use.alias_clear_all) {
		const auto span_of = [&](const Surface& t) {
			FirstUse::TargetSpan sp;
			sp.uid                 = t.uid;
			sp.address             = t.address;
			sp.size                = t.size;
			sp.write_serial        = t.write_serial;
			sp.width               = t.layout.width;
			sp.height              = t.layout.height;
			sp.depth               = t.layout.volume ? t.layout.depth : 1u;
			sp.samples             = t.samples;
			sp.bytes               = t.bytes;
			sp.volume              = t.layout.volume;
			sp.is_depth_or_stencil = t.is_depth || t.is_stencil;
			sp.is_float            = floats(t);
			return sp;
		};
		static std::vector<FirstUse::TargetSpan> spans;
		spans.clear();
		for (auto* t: Targets()) {
			if (t != &s && t->gpu_written && t->write_serial > s.write_serial &&
			    t->address < s.address + s.size && s.address < t->address + t->size) {
				spans.push_back(span_of(*t));
			}
		}
		if (spans.empty()) {
			return false;
		}
		const auto res = FirstUse::EvaluateAlias(span_of(s), spans, true);
		if (res.action == FirstUse::AliasAction::Keep) {
			return false;
		}
		if (res.action == FirstUse::AliasAction::CopyReinterpret) {
			for (auto* t: Targets()) {
				if (t->uid == res.copy_uid) {
					s.write_serial = res.newest_serial;
					CopyReinterpret(*t, s);
					return false;
				}
			}
			return false;
		}
		g.stats.alias_fresh++;
		s.write_serial        = res.newest_serial;
		s.alias_checked_write = g.next_write;
		if (clear_all != nullptr) {
			*clear_all = s.layout.levels > 1 || s.layout.layers > 1 || s.layout.volume;
		}
		return true;
	}
	Surface* newest = nullptr;
	for (auto* t: Targets()) {
		if (t != &s && t->gpu_written && t->write_serial > s.write_serial &&
		    t->address <= s.address && t->address + t->size >= s.address + s.size &&
		    (newest == nullptr || t->write_serial > newest->write_serial)) {
			newest = t;
		}
	}
	if (newest == nullptr) {
		return false;
	}
	const bool same = newest->address == s.address && newest->bytes == s.bytes &&
	                  newest->samples == s.samples && SameExtent(*newest, s.layout, s.samples);
	if (!same || (floats(*newest) && floats(s)) || s.samples > 1 || s.is_depth || s.is_stencil || newest->is_depth ||
	    newest->is_stencil) {
		g.stats.alias_fresh++;
		s.write_serial = newest->write_serial; // decided once
		return true;
	}
	s.write_serial = newest->write_serial;
	CopyReinterpret(*newest, s);
	return false;
}

// A depth buffer whose memory was last written as an image of plain numbers of its size (a kernel that makes a small
// depth buffer: R32F over Z32F): it takes that image's texels. True: it did, and holds its current contents.
// NPS5_PSM_DEPTH_FROM_IMAGE=0: it starts from a clear instead.
bool TakeDepthNumbers(Surface& s) {
	static const bool on = EnvBool("NPS5_PSM_DEPTH_FROM_IMAGE", true);
	if (!on || (!s.is_depth && !s.is_stencil) || s.samples != 1 || s.memory_newer) {
		return false;
	}
	Surface* newest = nullptr;
	for (auto* t: Targets()) {
		const bool same_place = t->address == s.address && SameExtent(*t, s.layout, s.samples);
		const bool covers = t->address <= s.address && t->address + t->size >= s.address + s.size;
		if (t != &s && t->gpu_written && t->write_serial > s.write_serial && (same_place || covers) &&
		    (newest == nullptr || t->write_serial > newest->write_serial)) {
			newest = t;
		}
	}
	if (newest == nullptr || newest->memory_newer || newest->address != s.address ||
	    !SameExtent(*newest, s.layout, s.samples) ||
	    newest->layout.layers != s.layout.layers) {
		return false;
	}
	switch (newest->pixel_format) {
		case MTLPixelFormatR32Float:
		case MTLPixelFormatR32Uint:
		case MTLPixelFormatR32Sint:
			if (s.pixel_format != MTLPixelFormatDepth32Float) {
				return false;
			}
			break;
		case MTLPixelFormatR16Unorm:
		case MTLPixelFormatR16Uint:
			if (s.pixel_format != MTLPixelFormatDepth16Unorm) {
				return false;
			}
			break;
		case MTLPixelFormatR8Uint:
		case MTLPixelFormatR8Unorm: // (a colour target in memory used again is no stencil)
			if (s.pixel_format != MTLPixelFormatStencil8 || newest->layout.tile != s.layout.tile) {
				return false;
			}
			break;
		default: return false;
	}
	CopyReinterpret(*newest, s);
	if (DumpBusy()) [[unlikely]] {
		PSM_LOG("cslog depth 0x%llx takes image %p -> %p (writes %llu > %llu)", static_cast<unsigned long long>(s.address),
		        (__bridge void*)newest->texture, (__bridge void*)s.texture,
		        static_cast<unsigned long long>(newest->write_serial), static_cast<unsigned long long>(s.write_serial));
	}
	NoteWritten(s);
	s.write_serial = newest->write_serial; // the same contents: not again before the next write of it
	return true;
}

// The last writer of all of a new colour target's memory is a buffer write (a fill kernel, a DMA), as
// far as that is known: no image over any of it was drawn since.
bool FilledInMemory(const Surface& s) {
	auto& g = G();
	if (!g.fresh_memory || g.fills.empty() || s.samples != 1 || s.is_depth || s.is_stencil ||
	    SurfaceFillPending(s.address)) {
		return false;
	}
	uint64_t written = 0; // MemoryFill::write of the newest, 0: none
	for (const auto& [address, f]: g.fills) {
		// As for NoteMemoryWritten: the whole image, and no more than about it.
		if (Cover::Covers(address, f.size, s.address, s.size, CoverSlack())) {
			written = std::max(written, f.write);
		}
	}
	if (written == 0) {
		return false;
	}
	for (const auto* t: Targets()) {
		if (t != &s && t->gpu_written && t->write_serial >= written && t->address < s.address + s.size &&
		    s.address < t->address + t->size) {
			return false;
		}
	}
	return true;
}

} // namespace

id<MTLTexture> AcquireTarget(const SurfaceDesc& d, bool* fresh) {
	auto& g = G();
	ApplyUnmaps();
	if (fresh != nullptr) {
		*fresh = false;
	}
	const auto info = TargetInfo(d);
	if (!info.IsValid() || info.block != 1 || d.address == 0) {
		Unsupported("render target format");
		return nil;
	}
	const auto l = TargetLayout(d);
	Surface*   s = FindTarget(d, info, l);
	if (s == nullptr) {
		s = NewSurface(l, d.address, d.samples, info);
		if (s == nullptr) {
			Unsupported("render target layout");
			return nil;
		}
		s->is_stencil = d.is_stencil;
	}
	if (s->dropped_kind != 0) {
		// Drawn again after it left: by the all-drawn-over rule it would have started afresh anyway (ResolveAlias).
		g.stats.drop_redrawn[s->dropped_kind - 1]++;
		s->dropped_kind = 0;
	}
	if (!s->target) {
		s->target = true;
		g.registry_epoch++;
		MovedAt(s->address);
	}
	SetFirst(*s, 0); // a texture that becomes a target: every level
	s->acquired = g.next_acquire++;
	const auto usage = TargetUsage(*s, false) | (s->texture != nil ? s->usage : MTLTextureUsageUnknown);
	if (s->texture == nil) {
		if (!MakeTexture(*s, usage)) {
			return nil;
		}
	} else if ((usage & ~s->usage) != 0 || l.layers > s->layout.layers || l.levels > s->layout.levels) {
		if (!Recreate(*s, usage, l.layers, l.levels)) {
			return nil;
		}
	}
	const char* path = "fresh";
	if (TakeDepthNumbers(*s)) {
		// Not fresh: the image's texels.
		path = "depth numbers";
	} else if (s->has_content) {
		EnsureCurrent(*s);
		path = "kept";
		if (g.first_use.alias_clear_all) {
			bool clear_all = false;
			if (ResolveAlias(*s, &clear_all)) {
				if (clear_all || fresh == nullptr) {
					ClearSurfaceNow(*s, "acquire target");
					path = "kept, alias: cleared";
				} else {
					*fresh = true;
					path   = "kept, alias: fresh";
				}
			}
		} else if (ResolveAlias(*s) && fresh != nullptr) {
			*fresh = true;
			path   = "kept, alias: fresh";
		}
	} else if (FilledInMemory(*s)) {
		path = "filled in memory";
		// Never drawn to, but its memory was just filled (a compute clear): it starts from that.
		s->version = Memory::Version(s->address, s->size);
		g.stats.memory_uploads++;
		LogUpload(*s, "a buffer write filled it before its first use");
		Upload(*s);
	} else if (fresh != nullptr) {
		*fresh = true;
	}
	if (SurfWindow().Hits(s->address, s->size)) [[unlikely]] {
		SurfLine((std::string("target taken, ") + path).c_str(), *s);
	}
	s->use_tick  = Sync::CurrentTick();
	s->use_frame = g.frame;
	NoteTargetRead(s->texture); // NPS5_PSM_DEADRT: a copy, resolve or scaler takes it (nothing when a pass attaches it)
	if (s->pixel_format != info.pixel_format) {
		// The sRGB twin of the texture.
		Wanted w;
		w.format             = info;
		w.level_count        = s->layout.levels;
		w.layer_count        = s->layout.layers;
		ViewUse use;
		use.identity = true;
		use.dim      = s->layout.volume      ? ViewUse::Dim::D3
		               : s->samples > 1      ? ViewUse::Dim::D2Ms
		               : s->layout.layers > 1 ? ViewUse::Dim::D2Array
		                                      : ViewUse::Dim::D2;
		return ViewOf(*s, w, use);
	}
	return s->texture;
}

id<MTLTexture> WidenTarget(const SurfaceDesc& d, MTLTextureUsage usage) {
	const auto info = TargetInfo(d);
	if (!info.IsValid() || info.block != 1 || d.address == 0 || d.samples != 1) {
		return nil;
	}
	Surface* s = FindTarget(d, info, TargetLayout(d));
	if (s == nullptr || s->texture == nil) {
		return nil;
	}
	if ((s->usage & usage) != usage && !Recreate(*s, s->usage | usage, s->layout.layers, s->layout.levels)) {
		return nil;
	}
	return AcquireTarget(d);
}

void RegisterRenderTarget(const SurfaceDesc& d, id<MTLTexture> texture) {
	auto&      g    = G();
	const auto info = TargetInfo(d);
	const auto l    = TargetLayout(d);
	Surface*   s    = FindTarget(d, info, l);
	if (s == nullptr) {
		s = NewSurface(l, d.address, d.samples, info);
		if (s == nullptr) {
			return;
		}
		s->is_stencil = d.is_stencil;
	}
	if (s->texture != texture) {
		DropTexture(*s);
		Memory::AddResident(texture);
		s->first         = 0;
		s->live          = s->size;
		s->stamp         = 0;
		s->plan          = nullptr;
		s->texture       = texture;
		s->usage         = texture.usage;
		s->texture_bytes = texture.allocatedSize;
		s->serial        = g.next_serial++;
		s->pixel_format  = static_cast<uint32_t>(texture.pixelFormat);
		g.stats.textures++;
		g.stats.texture_bytes += s->texture_bytes;
		g.registry_epoch++;
		MovedAt(s->address);
	}
	s->target   = true;
	s->acquired = g.next_acquire++;
}

void SurfLogDumped() {
	SurfWindow().Dumped();
	// NPS5_PSM_DUMP_SURFS=<n> (a diagnostic, 0): with each saved frame, a picture of each of at most n images of at least
	// 720 texels across that the GPU wrote in that frame (the newest of its address), p<present>_<address>_<pf>.bmp.
	static const int64_t most = EnvInt("NPS5_PSM_DUMP_SURFS", 0);
	if (most <= 0) {
		return;
	}
	auto&                 g = G();
	std::vector<Surface*> list;
	for (const auto& [address, surfaces]: g.surfaces) {
		Surface* newest = nullptr;
		for (const auto& p: surfaces) {
			if (p->texture != nil && p->gpu_written && p->write_frame + 1u >= g.frame && p->layout.width >= 720 &&
			    (newest == nullptr || p->write_serial > newest->write_serial)) {
				newest = p.get();
			}
		}
		if (newest != nullptr) {
			list.push_back(newest);
		}
	}
	std::sort(list.begin(), list.end(), [](const Surface* a, const Surface* b) { return a->address < b->address; });
	char name[96];
	for (size_t i = 0; i < list.size() && static_cast<int64_t>(i) < most; i++) {
		std::snprintf(name, sizeof(name), "p%llu_%llx_pf%u", SurfPresent(), (unsigned long long)list[i]->address,
		              list[i]->pixel_format);
		DumpTexture(list[i]->texture, name);
	}
}

bool SurfLogHits(uint64_t address, uint64_t size) {
	return SurfWindow().Hits(address, size);
}

uint64_t MemoryNoteEpoch() {
	const auto& g = G();
	return g.note_epoch + g.next_id + g.next_write + g.registry_epoch + g.frame;
}

uint64_t MemoryNoteChanges() {
	return G().note_changes;
}

void NoteMemoryWritten(uint64_t address, uint64_t size) {
	auto& g = G();
	if (size >= 4096 && SurfWindow().Hits(address, size)) [[unlikely]] {
		PSM_LOG("surf p%llu f%llu buffer write 0x%llx+0x%llx", SurfPresent(), (unsigned long long)g.frame,
		        (unsigned long long)address, (unsigned long long)size);
		SurfAll("buffer write", address, size);
	}
	// A buffer write of a kept surface's own bytes (not the binding of a whole heap, which says nothing): they count.
	for (size_t i = 0; i < g.kept.size();) {
		const auto [lo, hi] = g.kept[i];
		if (address >= hi || lo >= address + size || size > 4u * (hi - lo) + 65536u) {
			i++;
			continue;
		}
		if (auto* list = SurfacesAt(lo); list != nullptr) {
			for (auto& p: *list) {
				p->kept_hash = 0;
			}
		}
		g.kept[i] = g.kept.back();
		g.kept.pop_back();
		g.note_changes++;
	}
	if (size < 4096 || !g.memory_over_targets) {
		return;
	}
	if (g.fresh_memory) {
		if (g.fills.size() >= 2048 && !g.fills.contains(address)) {
			std::erase_if(g.fills, [&](const auto& f) { return g.frame - f.second.frame > 2; });
			if (g.fills.size() >= 2048) {
				g.fills.clear();
			}
		}
		auto& fill = g.fills[address];
		if (fill.size != size || fill.write != g.next_write || fill.frame != g.frame) {
			fill = {size, g.next_write, g.frame};
			g.note_changes++;
		}
	}
	for (auto* s: Targets()) {
		// The whole image (its last blocks may be left out as padding), and no more than about it: the
		// binding of a whole heap says nothing about what the shader wrote.
		if (s->gpu_written && s->samples == 1 && Cover::Covers(address, size, s->address, s->size, CoverSlack())) {
			g.note_changes += s->memory_newer ? 0u : 1u;
			s->memory_newer = true;
		}
	}
}

uint32_t NoteProvenFill(uint64_t address, uint64_t size, uint32_t word) {
	const char* v = std::getenv("NPS5_PSM_PROVEN_FILL_TAKES_IMAGES"); // per fill (rare): the unit test turns it on midway
	if (v == nullptr || (v[0] != '1' && v[0] != '2') || size == 0) {
		return 0;
	}
	// 1: the image is read from guest memory at its next use (that upload is not ordered after the recorded fill:
	// first runs, one-time garbage when an effect image's memory first comes into play). 2: it is cleared with the
	// fill's word at its next use, in encoding order, after the fill (what the hardware leaves there).
	const bool in_order = v[0] == '2';
	uint32_t taken = 0;
	for (auto* s: Targets()) {
		MetaRules::FillImage image;
		image.address          = s->address;
		image.size             = s->size;
		image.gpu_written      = s->gpu_written;
		image.single_sample    = s->samples == 1;
		image.depth_or_stencil = s->is_depth || s->is_stencil;
		image.written_this_frame = s->write_frame >= G().frame;
		if (s->memory_newer || !MetaRules::ProvenFillTakes(address, size, image)) {
			continue;
		}
		G().note_changes++; // WRITE_NOTE_ONCE's shadow count: this image takes its memory again
		s->memory_newer = true;
		s->proven_clear = in_order;
		s->proven_word  = word;
		(void)DropSurfaceFill(s->address); // the memory (or the word) is the one source now
		taken++;
		// All game long: one line per image per 300 frames (at most 4000), with the wall time (first walk/jump).
		static uint32_t logged = 0;
		s->proven_take = G().frame + 1u;
		if ((s->proven_logged == 0 || G().frame + 1u >= s->proven_logged + 300u) && logged < 4000) {
			logged++;
			s->proven_logged = G().frame + 1u;
			PSM_LOG("proven fill takes images #%u f%llu t%.1f: fill 0x%llx+0x%llx, image #%llu 0x%llx+0x%llx %ux%u pf %u written f%llu%s",
			        logged, (unsigned long long)G().frame, std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(), (unsigned long long)address,
			        (unsigned long long)size, (unsigned long long)s->uid, (unsigned long long)s->address,
			        (unsigned long long)s->size, s->layout.width, s->layout.height, s->pixel_format,
			        (unsigned long long)s->write_frame, s->uploaded ? " uploaded-before" : "");
		}
		if (SurfWindow().Hits(s->address, s->size)) [[unlikely]] {
			SurfLine("memory newer, a proven fill holds it", *s);
		}
	}
	return taken;
}

bool PublishTarget(uint64_t address, uint64_t size) {
	const auto newest = [&]() -> Surface* {
		auto*    list  = SurfacesAt(address);
		Surface* found = nullptr;
		for (size_t i = 0; list != nullptr && i < list->size(); i++) {
			auto* p = (*list)[i].get();
			if (p->gpu_written && (found == nullptr || p->write_serial > found->write_serial)) {
				found = p;
			}
		}
		return found;
	};
	auto* s = newest();
	if (s == nullptr || s->published == s->write_serial || s->texture == nil || s->memory_newer ||
	    s->samples != 1 || s->block != 1 || s->is_depth || s->is_stencil || s->first != 0 ||
	    s->transform != UploadTransform::None) {
		return false;
	}
	// The whole image (its last blocks may be left out as padding), as NoteMemoryWritten.
	if (!Cover::SizeFits(size, s->size, CoverSlack())) {
		return false;
	}
	// The memory has newer bytes: the CPU's, a buffer write's, or another target's.
	if (Memory::PeekVersion(s->address, s->size) != s->version) {
		return false;
	}
	const auto& targets = Targets();
	for (const auto* t: targets) {
		if (t != s && t->gpu_written && t->write_serial > s->write_serial &&
		    t->address < s->address + s->size && s->address < t->address + t->size) {
			return false;
		}
	}
	const auto uid = s->uid;
	NoteSampled(s->texture); // a pending clear of it is made first
	s = newest();
	if (s == nullptr || s->uid != uid) {
		return false; // unmapped meanwhile
	}
	const auto plan = PlanOf(*s);
	const auto dst  = Memory::Resolve(s->address, s->size);
	Staging    staging;
	if (plan->regions.empty() || !dst || dst.size < s->size ||
	    (!plan->linear && !TakeStaging(plan->staging_bytes, staging))) {
		return false;
	}
	EndPass(EndReason::Blit);
	(void)EncodeTextureReads(BlitEncoder(), *plan, plan->linear ? dst.buffer : staging.buffer,
	                         plan->linear ? dst.offset : staging.offset,
	                         plan->linear ? dst.size : plan->staging_bytes, s->texture);
	id<MTLComputeCommandEncoder> compute = plan->linear ? nil : ComputeEncoder();
	// The write as any other of the GPU's: but what the targets over the memory hold stays.
	static std::vector<Surface*> keep;
	keep.clear();
	for (auto* t: targets) {
		if (!t->memory_newer) {
			keep.push_back(t);
		}
	}
	Sync::NoteGpuWrite(s->address, s->size);
	for (auto* t: keep) {
		t->memory_newer = false;
	}
	G().note_epoch++;
	if (compute != nil) {
		Sync::BeforeDispatch(compute, true);
		(void)EncodeTile(compute, *plan, staging.buffer, staging.offset, dst.buffer, dst.offset,
		                 dst.size);
	}
	if (staging.busy != nullptr) {
		auto busy = staging.busy;
		[CommandBuffer() addCompletedHandler:^(id<MTLCommandBuffer>) {
			busy->store(false, std::memory_order_release);
		}];
	}
	s->version   = Memory::Version(s->address, s->size);
	s->published = s->write_serial;
	auto& stats  = G().stats;
	stats.published++;
	stats.published_bytes += s->size;
	if (stats.published <= 8) {
		PSM_LOG("drawn image 0x%llx %ux%u pf %u tile %u put into guest memory for a buffer read",
		        (unsigned long long)s->address, s->layout.width, s->layout.height, s->pixel_format,
		        uint32_t(s->layout.tile));
	}
	return true;
}

void MarkImageWritten(uint64_t address, id<MTLTexture> texture) {
	if (auto* list = SurfacesAt(address); list != nullptr) {
		for (auto& p: *list) {
			if (p->texture == texture) {
				if (!p->gpu_written) {
					G().registry_epoch++; // T#s of the address resolve again
					MovedAt(address);
				}
				NoteWritten(*p);
				return;
			}
		}
	}
}

void MarkTargetWritten(uint64_t address) {
	Surface* best = nullptr;
	if (auto* list = SurfacesAt(address); list != nullptr) {
		for (auto& p: *list) {
			if (p->target && (best == nullptr || p->acquired > best->acquired)) {
				best = p.get();
			}
		}
	}
	if (best != nullptr) {
		if (!best->gpu_written) {
			G().registry_epoch++; // T#s of the address resolve again
			MovedAt(address);
		}
		NoteWritten(*best);
	}
}

id<MTLTexture> FindSurface(uint64_t address) {
	Surface* best = nullptr;
	if (auto* list = SurfacesAt(address); list != nullptr) {
		for (auto& p: *list) {
			if (p->texture != nil && p->has_content &&
			    (best == nullptr || p->write_serial > best->write_serial)) {
				best = p.get();
			}
		}
	}
	return best != nullptr ? best->texture : nil;
}

bool TextureNamesMeta(uint64_t address, id<MTLTexture> texture, uint64_t meta) {
	if (meta == 0 || texture == nil) {
		return false;
	}
	if (auto* list = SurfacesAt(address); list != nullptr) {
		for (auto& p: *list) {
			if (p->texture == texture) {
				return p->meta == meta;
			}
		}
	}
	return false;
}

id<MTLTexture> DisplayView(uint64_t address, bool swap_red_blue) {
	Surface* best = nullptr;
	if (auto* list = SurfacesAt(address); list != nullptr) {
		for (auto& p: *list) {
			if (p->texture != nil && p->has_content && p->samples == 1 && !p->layout.volume &&
			    !p->is_depth && !p->is_stencil &&
			    (best == nullptr || p->write_serial > best->write_serial)) {
				best = p.get();
			}
		}
	}
	if (best != nullptr && SurfWindow().Hits(best->address, best->size)) [[unlikely]] {
		// NPS5_PSM_SURF_LOG: what a present shows, and every other surface it could have shown.
		SurfLine("displayed", *best);
		for (const auto& p: *SurfacesAt(address)) {
			if (p.get() != best) {
				SurfLine("  display candidate", *p);
			}
		}
	}
	if (best == nullptr) {
		return nil;
	}
	NoteTargetRead(best->texture); // NPS5_PSM_DEADRT
	Wanted w;
	w.format.pixel_format    = SrgbToLinear(best->pixel_format); // the encoded values
	w.format.host_to_storage = {};
	w.dst_sel = swap_red_blue ? (6u | (5u << 3u) | (4u << 6u) | (1u << 9u))
	                          : (4u | (5u << 3u) | (6u << 6u) | (1u << 9u));
	return ViewOf(*best, w, ViewUse {});
}

// --- samplers ------------------------------------------------------------------------------------

id<MTLSamplerState> GetSampler(const uint32_t* words, bool point) {
	auto&                 g = G();
	ShaderSamplerResource r {};
	std::memcpy(r.fields, words, sizeof(r.fields));
	if (point) {
		r.SetPointFiltering();
	}
	struct SamplerKeyHash {
		size_t operator()(const std::array<uint32_t, 4>& k) const {
			uint64_t h = 0x9e3779b97f4a7c15ull;
			for (const auto v: k) {
				h = (h ^ v) * 0xff51afd7ed558ccdull;
				h ^= h >> 32u;
			}
			return static_cast<size_t>(h);
		}
	};
	static auto* cache = new std::unordered_map<std::array<uint32_t, 4>, id<MTLSamplerState>, SamplerKeyHash>;
	const std::array<uint32_t, 4> key {r.fields[0], r.fields[1], r.fields[2], r.fields[3]};
	if (const auto it = cache->find(key); it != cache->end()) {
		return it->second;
	}
	const auto linear = [](uint8_t f) {
		return f == static_cast<uint8_t>(Prospero::SamplerFilter::kBilinear) ||
		       f == static_cast<uint8_t>(Prospero::SamplerFilter::kAnisoLinear);
	};
	const auto address = [](uint8_t clamp) {
		switch (static_cast<Prospero::SamplerClampMode>(clamp)) {
			case Prospero::SamplerClampMode::kWrap: return MTLSamplerAddressModeRepeat;
			case Prospero::SamplerClampMode::kMirror: return MTLSamplerAddressModeMirrorRepeat;
			case Prospero::SamplerClampMode::kClampLastTexel: return MTLSamplerAddressModeClampToEdge;
			case Prospero::SamplerClampMode::kClampHalfBorder:
			case Prospero::SamplerClampMode::kClampBorder:
				return MTLSamplerAddressModeClampToBorderColor;
			default: return MTLSamplerAddressModeMirrorClampToEdge;
		}
	};
	const bool aniso = r.XyMagFilter() >= 2 || r.XyMinFilter() >= 2;
	const auto mip   = static_cast<Prospero::SamplerMipFilter>(r.MipFilter());

	auto* d                  = [MTLSamplerDescriptor new];
	d.supportArgumentBuffers = YES;
	d.magFilter    = linear(r.XyMagFilter()) ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
	d.minFilter    = linear(r.XyMinFilter()) ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
	d.sAddressMode = address(r.ClampX());
	d.tAddressMode = address(r.ClampY());
	d.rAddressMode = address(r.ClampZ());
	if (aniso) {
		d.maxAnisotropy = 1u << std::min<uint32_t>(r.MaxAnisoRatio(), 4u);
	}
	d.lodMinClamp = 0.0f;
	d.lodMaxClamp = 0.0f;
	if (mip != Prospero::SamplerMipFilter::kNone) {
		d.mipFilter   = mip == Prospero::SamplerMipFilter::kLinear ? MTLSamplerMipFilterLinear
		                                                           : MTLSamplerMipFilterNearest;
		d.lodMinClamp = static_cast<float>(r.MinLod()) / 256.0f;
		d.lodMaxClamp = std::max(static_cast<float>(r.MaxLod()) / 256.0f, d.lodMinClamp);
	} else {
		// The base level only, but with a mip filter so the lod clamp selects it.
		d.mipFilter = MTLSamplerMipFilterNearest;
	}
	switch (static_cast<Prospero::SamplerBorderColor>(r.BorderColorType())) {
		case Prospero::SamplerBorderColor::kOpaqueBlack: d.borderColor = MTLSamplerBorderColorOpaqueBlack; break;
		case Prospero::SamplerBorderColor::kOpaqueWhite: d.borderColor = MTLSamplerBorderColorOpaqueWhite; break;
		default: d.borderColor = MTLSamplerBorderColorTransparentBlack; break;
	}
	if (r.DepthCompareFunc() != 0) {
		d.compareFunction = static_cast<MTLCompareFunction>(r.DepthCompareFunc());
	}
	if (@available(macOS 26.0, *)) {
		const float bias =
		    static_cast<float>(static_cast<int16_t>((r.LodBias() ^ 0x2000u) - 0x2000u)) / 256.0f;
		d.lodBias = std::clamp(bias, -16.0f, 15.999f);
		if (r.DepthCompareFunc() == 0 && (r.FilterMode() == 1 || r.FilterMode() == 2)) {
			d.reductionMode = r.FilterMode() == 1 ? MTLSamplerReductionModeMinimum
			                                      : MTLSamplerReductionModeMaximum;
		}
	}
	if (r.ForceUnormCoords()) {
		d.normalizedCoordinates = NO;
		d.sAddressMode = d.tAddressMode = d.rAddressMode = MTLSamplerAddressModeClampToEdge;
		d.minFilter       = d.magFilter;
		d.mipFilter       = MTLSamplerMipFilterNotMipmapped;
		d.maxAnisotropy   = 1;
		d.lodMinClamp     = 0.0f;
		d.lodMaxClamp     = 0.0f;
		d.compareFunction = MTLCompareFunctionNever;
	}
	id<MTLSamplerState> sampler = [g.device newSamplerStateWithDescriptor:d];
	if (sampler == nil) {
		Unsupported("sampler creation failed");
		auto* plain                  = [MTLSamplerDescriptor new];
		plain.supportArgumentBuffers = YES;
		sampler                      = [g.device newSamplerStateWithDescriptor:plain];
	}
	g.stats.samplers++;
	cache->emplace(key, sampler);
	return sampler;
}

MTLResourceID GetSamplerId(const uint32_t* words, bool point) {
	if (!QuickBind()) {
		return GetSampler(words, point).gpuResourceID;
	}
	struct Last {
		uint32_t      words[4] {};
		bool          point = false, known = false;
		MTLResourceID id {};
	};
	static std::array<Last, 256> lasts; // recording thread; samplers are never released
	auto& last = lasts[((words[0] ^ (words[1] >> 8u) ^ words[2] ^ (words[3] << 3u)) * 0x9e3779b1u) >> 24u];
	if (!last.known || last.point != point || std::memcmp(last.words, words, sizeof(last.words)) != 0) {
		std::memcpy(last.words, words, sizeof(last.words));
		last.point = point;
		last.known = true;
		last.id    = GetSampler(words, point).gpuResourceID;
	}
	return last.id;
}

// --- frames --------------------------------------------------------------------------------------

void TextureInit(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	if (const int64_t mb = EnvInt("NPS5_PSM_STAGING_LIMIT_MB", 0); mb >= 32 && mb <= 4096) {
		g_staging_limit.store(static_cast<uint64_t>(mb) << 20u, std::memory_order_relaxed);
		PSM_LOG("textures: staging limit %lld MiB (NPS5_PSM_STAGING_LIMIT_MB)", static_cast<long long>(mb));
	}
	auto& g = G();
	if (g.device != nil) {
		return;
	}
	g.device      = device;
	g.queue       = queue;
	g.ready       = [device newSharedEvent];
	g.order       = [device newSharedEvent];
	g.fence       = [device newFence];
	g.first_use   = FirstUse::FromEnv();
	if (g.first_use.targets || g.first_use.short_uploads || g.first_use.all_textures || g.first_use.alias_clear_all) {
		PSM_LOG("first use: zero new targets %d, zero short uploads %d, zero new textures %d, alias clear all %d",
		        g.first_use.targets, g.first_use.short_uploads, g.first_use.all_textures,
		        g.first_use.alias_clear_all);
	}
	g.strict      = EnvBool("NPS5_PSM_TEX_STRICT", false);
	g.rt_reupload = EnvBool("NPS5_PSM_RT_REUPLOAD", false);
	g.alias_fresh = EnvBool("NPS5_PSM_ALIAS_FRESH", true);
	g.min_lod     = EnvBool("NPS5_PSM_MIN_LOD", true);
	g.memory_over_targets = EnvBool("NPS5_PSM_MEMORY_OVER_TARGETS", true);
	g.fresh_memory        = EnvBool("NPS5_PSM_FRESH_MEMORY", true);
	g.budget      = static_cast<uint64_t>(EnvInt("NPS5_PSM_TEX_MB", 4096)) << 20u;
	g.trim        = EnvBool("NPS5_PSM_TEX_TRIM", true);
	// The shipped renderer's switches, with its rule that the skip needs the trim.
	if (EnvBool("KYTY_TEXTURE_RESIDENT_TRIM", false)) {
		g.mip_skip     = static_cast<uint32_t>(std::clamp<int64_t>(EnvInt("KYTY_TEX_MIP_SKIP", 0), 0, 3));
		g.mip_skip_min = static_cast<uint32_t>(std::max<int64_t>(EnvInt("KYTY_TEX_MIP_SKIP_MIN", 1024), 1));
	}
	g.govern      = EnvBool("NPS5_PSM_GOVERN", false);
	g.idle_ns     = static_cast<uint64_t>(EnvInt("NPS5_PSM_TEX_IDLE_S", 10)) * 1'000'000'000u;
	g.stale_ns    = static_cast<uint64_t>(EnvInt("NPS5_PSM_TEX_STALE_S", 2)) * 1'000'000'000u;
	g.target_idle_ns = static_cast<uint64_t>(EnvInt("NPS5_PSM_TARGET_IDLE_S", 10)) * 1'000'000'000u;
	g.target_snap_ns = static_cast<uint64_t>(EnvInt("NPS5_PSM_TARGET_SNAP_S", 2)) * 1'000'000'000u;
	g.target_rewritten = EnvBool("NPS5_PSM_TARGET_REWRITTEN", false);
	// NPS5_PSM_TARGET_KEEP_PARTIAL=1 (off): an image the GPU wrote is read back from guest memory only when stores reached
	// every page of it since (MemGov::KeepsWrittenTexels); a store into a part of its pages leaves its texels.
	g.keep_partial = EnvBool("NPS5_PSM_TARGET_KEEP_PARTIAL", false);
	// NPS5_PSM_GROW_KEEPS_WRITTEN=1 (off): an image the GPU wrote that gets more layers or levels (a face of a cube drawn
	// first, the cube bound afterwards) keeps what the GPU drew; only the new part is guest memory's (Recreate).
	g.grow_keeps = EnvBool("NPS5_PSM_GROW_KEEPS_WRITTEN", false);
	g.target_reached   = EnvBool("NPS5_PSM_TARGET_REACHED", false);
	g.target_idle_frames = static_cast<uint64_t>(std::clamp<int64_t>(EnvInt("NPS5_PSM_TARGET_IDLE_FRAMES", 0), 0, 100000));
	g.reuse = TexReuse::FromEnv();
	if (g.reuse.AnyOn()) {
		PSM_LOG("textures: reuse compare_nondepth %d, addr_cap %u, view_cap %u",
		        g.reuse.compare_nondepth ? 1 : 0, g.reuse.addr_cap, g.reuse.view_cap);
	}
	if (g.target_idle_frames != 0 || g.target_reached) {
		PSM_LOG("textures: dead targets leave after %llu frames unused (0: after %llu s), reached from outside %d",
		        (unsigned long long)g.target_idle_frames, (unsigned long long)(g.target_idle_ns / 1'000'000'000u), g.target_reached ? 1 : 0);
	}
	PSM_LOG("textures: trim %d, govern %d, mip skip %u of >= %u px, idle %llu s, stale %llu s", g.trim ? 1 : 0,
	        g.govern ? 1 : 0, g.mip_skip, g.mip_skip_min, (unsigned long long)(g.idle_ns / 1'000'000'000u),
	        (unsigned long long)(g.stale_ns / 1'000'000'000u));
	DetileInit(device);
}

void BeginCommandBuffer(id<MTLCommandBuffer> cb) {
	auto& g = G();
	if (g.ready == nil || g.ready_open) {
		return;
	}
	g.ready_open = true;
	[cb encodeWaitForEvent:g.ready value:++g.ready_next];
}

void CommitUploads() {
	auto& g = G();
	if (g.ready == nil) {
		return;
	}
	if (!g.ready_open) {
		if (!g.pending.empty() || !g.clear_targets.empty() || !g.zero_blit_textures.empty()) {
			FlushPending(false);
		}
		return;
	}
	g.ready_open = false;
	if (g.pending.empty() && g.clear_targets.empty() && g.zero_blit_textures.empty() &&
	    g.in_flight->load(std::memory_order_acquire) == 0) {
		g.ready.signaledValue = g.ready_next; // nothing to wait for
		return;
	}
	FlushPending(true);
}

void TextureUnmap(uint64_t address, uint64_t size) {
	auto& g = G();
	std::lock_guard lock(g.unmap_lock);
	g.unmaps.emplace_back(address, size);
	g.unmap_flag.store(true, std::memory_order_relaxed);
}

// The memory of textures not used for a while: the idle ones, and sooner those whose guest bytes are
// something else by now (a streaming pool's slot, used again). Only what guest memory can fill again.
// What the caches may keep now: the set limits, scaled down while the footprint governor's factor
// (or a level release's) is below 1000 and NPS5_PSM_GOVERN is on. `flush`: the governor has just
// activated, so what has been idle for a second goes now.
static MemGov::Limits CurrentLimits(bool* flush) {
	auto&                g    = G();
	const MemGov::Limits base = {g.budget, g.idle_ns, g.stale_ns, 120, 32ull << 20u, 300, g.target_idle_ns, g.target_snap_ns};
	if (flush != nullptr) {
		*flush = false;
	}
	if (!g.govern) {
		return base;
	}
	uint32_t permille = g.forced_permille.load(std::memory_order_relaxed);
	if (permille == 0) {
		permille = MemGov::Combine(Hybrid::g_footprint_budget_permille.load(std::memory_order_relaxed),
		                           Hybrid::g_level_budget_permille.load(std::memory_order_relaxed));
		if (flush != nullptr && Hybrid::g_footprint_pool_flush.exchange(false, std::memory_order_relaxed)) {
			*flush = true;
		}
	}
	if (permille >= 1000 && !(flush != nullptr && *flush)) {
		return base;
	}
	auto l = MemGov::Under(base, std::min<uint32_t>(permille, 1000));
	if (flush != nullptr && *flush) {
		(void)MemGov::Relieve("footprint governor active");
		l.idle_ns = l.idle_ns != 0 ? std::min(l.idle_ns, MemGov::FlushIdleNs) : MemGov::FlushIdleNs;
	}
	static std::atomic<uint32_t> last {1000};
	if (last.exchange(permille) != permille) {
		PSM_LOG("memory pressure: caches at %u permille: textures <= %llu MB, idle %llu ms, spares %llu frames, staging %llu MB",
		        permille, (unsigned long long)(l.texture_budget >> 20u), (unsigned long long)(l.idle_ns / 1'000'000u),
		        (unsigned long long)l.spare_frames, (unsigned long long)(l.staging_keep >> 20u));
	}
	return l;
}

// How much of a target's memory other targets were drawn over after it.
static uint64_t OverwrittenBytes(const Surface& s) {
	static std::vector<std::pair<uint64_t, uint64_t>> ranges;
	ranges.clear();
	for (const auto* t: Targets()) {
		if (t != &s && t->gpu_written && t->write_serial > s.write_serial && t->address < s.address + s.size &&
		    s.address < t->address + t->size) {
			ranges.emplace_back(t->address, t->address + t->size);
		}
	}
	return MemGov::CoveredBytes(s.address, s.address + s.size, ranges);
}

// NPS5_PSM_TARGET_REACHED: a target that was drawn after `s` lies over a part of its memory and reaches out of it (psm_memgov.h
// ReachedFromOutside): a frame's transient heap put another image across it, so on the console those bytes are that image's and
// `s` is nobody's any more, although no set of newer targets covers all of it. An image inside `s` (one of its levels or
// slices, a smaller extent at its address) does not count.
static bool ReachedFromOutside(const Surface& s) {
	for (const auto* t: Targets()) {
		if (t != &s && t->gpu_written && t->write_serial > s.write_serial &&
		    MemGov::ReachedFromOutside(s.address, s.size, t->address, t->size)) {
			return true;
		}
	}
	return false;
}

// Targets that nothing used since frame `idle`, and over all of whose memory others were drawn: their texels are
// nobody's any more. A frame's transient heap leaves them behind by the hundred, when it puts its images elsewhere
// (another scene, another size). The texture goes; the next use is like the first.
// NPS5_PSM_TARGET_IDLE_S=<seconds> (10; 0: they stay).
static void DropOverwritten(uint64_t idle, uint64_t snap) {
	constexpr uint64_t Smallest = 1u << 20u;
	auto&              g        = G();
	static std::vector<uint64_t> now_pages;
	for (auto* s: Targets()) {
		if (s->texture == nil || !s->gpu_written || s->use_frame >= idle || s->size < Smallest) {
			if (!s->idle_pages.empty() && s->use_frame != s->idle_pages_use) {
				s->idle_pages.clear(); // used again: its memory is its own again
			}
			continue;
		}
		bool dead = OverwrittenBytes(*s) >= s->size;
		// Also dead (NPS5_PSM_TARGET_REWRITTEN, off): since it went idle, a CPU or buffer store has reached EVERY page of its
		// memory (the game put other data there). Counted from a snapshot of the page counters taken when it had been idle for
		// NPS5_PSM_TARGET_SNAP_S seconds and not used since; stores in the first seconds are not seen, so it is late, not early.
		if (!dead && g.target_rewritten && snap != 0 && !s->idle_pages.empty() && s->idle_pages_use == s->use_frame) {
			Memory::PageVersions(s->address, s->size, now_pages);
			dead = MemGov::AllPagesChanged(s->idle_pages, now_pages);
			if (dead) {
				g.stats.dropped_rewritten++;
			}
		}
		uint8_t kind = 1;
		if (!dead && g.target_reached && ReachedFromOutside(*s)) {
			dead = true;
			kind = 2;
			g.stats.dropped_reached++;
		}
		if (!dead) {
			continue;
		}
		g.stats.dropped_targets++;
		g.stats.dropped_target_bytes += s->texture_bytes;
		DropContents(*s);
		s->dropped_kind = kind;
		ClearWritten(*s);
		s->memory_newer = false;
		g.note_epoch++;
		s->write_frame  = 0;
		s->idle_pages.clear();
	}
	if (g.target_rewritten && snap != 0) {
		for (auto* s: Targets()) {
			if (s->texture != nil && s->gpu_written && s->use_frame < snap && s->size >= Smallest && s->idle_pages.empty()) {
				Memory::PageVersions(s->address, s->size, s->idle_pages);
				s->idle_pages_use = s->use_frame;
			}
		}
	}
}

static void DropIdle() {
	auto&          g   = G();
	const uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	g.times.emplace_back(g.frame, now);
	bool       flush = false;
	const auto limit = CurrentLimits(&flush);
	uint64_t idle = 0, stale = 0, target_idle = 0, target_snap = 0; // frames used last before these
	for (const auto& [frame, time]: g.times) {
		if (limit.idle_ns != 0 && now - time >= limit.idle_ns) {
			idle = frame;
		}
		if (limit.stale_ns != 0 && now - time >= limit.stale_ns) {
			stale = frame;
		}
		if (limit.target_idle_ns != 0 && now - time >= limit.target_idle_ns) {
			target_idle = frame;
		}
		if (limit.target_snap_ns != 0 && now - time >= limit.target_snap_ns) {
			target_snap = frame;
		}
	}
	while (g.times.size() > 1 && now - g.times.front().second > 2 * std::max({g.idle_ns, g.stale_ns, g.target_idle_ns, g.target_snap_ns})) {
		g.times.pop_front();
	}
	// Looked at every 64 frames; every 16 when the idle time is short (under 5 s: a frame's transient heap re-placed at a low
	// frame rate leaves hundreds of MB of dead targets behind per second).
	if (target_idle != 0 && g.trim && ((g.frame & 63u) == 0 || limit.target_idle_ns < 5'000'000'000u)) {
		DropOverwritten(target_idle, target_snap);
	}
	if ((idle == 0 && stale == 0 && g.reuse.addr_cap == 0) || !g.trim) { // NPS5_PSM_TEX_TRIM=0: every texture as it was made
		return;
	}
	const uint64_t completed_tick = g.reuse.addr_cap != 0 ? Sync::KnownGpuTick() : 0;
	for (auto& [address, list]: g.surfaces) {
		if (idle != 0 || stale != 0) {
			for (auto& p: list) {
				auto& s = *p;
				if (s.texture == nil || s.target || s.gpu_written || !s.has_content) {
					continue;
				}
				if (s.use_frame < idle) {
					g.stats.dropped_idle++;
					g.stats.dropped_bytes += s.texture_bytes;
					DropContents(s);
				} else if (s.use_frame < stale && s.version != 0 &&
				           Memory::PeekVersion(s.address, s.live) != s.version) {
					g.stats.dropped_stale++;
					g.stats.dropped_bytes += s.texture_bytes;
					DropContents(s);
				} else if (g.reuse.addr_cap != 0 && s.mirror_uid != 0) {
					bool     mirror_alive  = false;
					uint64_t mirror_serial = 0;
					for (const auto& q: list) {
						if (q->uid == s.mirror_uid && q->gpu_written && q->texture != nil) {
							mirror_alive  = true;
							mirror_serial = q->write_serial;
							break;
						}
					}
					if (TexReuse::IsStaleMirror(true, true, s.use_frame, stale, s.use_tick, completed_tick,
					                            mirror_alive, mirror_serial, s.mirror_serial)) {
						g.stats.dropped_stale++;
						g.stats.dropped_bytes += s.texture_bytes;
						DropContents(s);
					}
				}
			}
		}
		if (g.reuse.addr_cap != 0 && list.size() > g.reuse.addr_cap) {
			EvictAddressExcess(address);
		}
	}
}

void TextureTrimForTest(bool trim) noexcept { G().trim = trim; }
void TextureFirstUseForTest(bool targets, bool short_uploads, bool all_textures, bool alias_clear_all) noexcept {
	G().first_use = {targets, short_uploads, all_textures, alias_clear_all};
}
void TextureStagingLimitForTest(uint64_t bytes) noexcept {
	g_staging_limit.store(bytes != 0 ? bytes : StagingLimit, std::memory_order_relaxed);
}
void TextureTargetRewrittenForTest(bool on) noexcept { G().target_rewritten = on; }
void TextureKeepPartialForTest(bool on) noexcept { G().keep_partial = on; }
void TextureGrowKeepsForTest(bool on) noexcept { G().grow_keeps = on; }
void TextureTargetReachedForTest(bool on) noexcept { G().target_reached = on; }
void TextureTargetIdleFramesForTest(uint64_t frames) noexcept { G().target_idle_frames = frames; }
void TextureReuseForTest(bool compare_nondepth, uint32_t addr_cap, uint32_t view_cap) noexcept {
	G().reuse = {compare_nondepth, addr_cap, view_cap};
}
void TextureGovernForTest(bool on, uint32_t permille) noexcept {
	G().govern = on;
	G().forced_permille.store(permille, std::memory_order_relaxed);
}

// NPS5_PSM_TEX_CHECK=<s> (a diagnostic, off): every so many seconds the textures that the last frame used and only the game's
// CPU fills are compared with the game's memory as it is now: a line for each that differs (its finest level), and a
// picture of it ($KYTY_DUMP_DIR/stale_<n>_<address>.bmp) in the next frame. One that the game is just writing differs rightly.
// NPS5_PSM_TEX_CHECK_ALL=1: a line and a picture of every one up to 1,024 wide.
static void CheckTextures() {
	static const uint64_t every = static_cast<uint64_t>(std::max<int64_t>(EnvInt("NPS5_PSM_TEX_CHECK", 0), 0)) * 1000000000ull;
	if (every == 0) {
		return;
	}
	static const bool     all  = EnvBool("NPS5_PSM_TEX_CHECK_ALL", false);
	// The first round <s> seconds after the first frame, then one every NPS5_PSM_TEX_CHECK_EVERY seconds (10), each going on
	// where the last one ended (192 MiB of textures a round).
	static const uint64_t again = static_cast<uint64_t>(std::max<int64_t>(EnvInt("NPS5_PSM_TEX_CHECK_EVERY", 10), 1)) * 1000000000ull;
	static uint64_t       last  = ClockNs();
	static uint64_t       wait  = every;
	static uint64_t       from  = 0; // the surface uid the next round starts at
	static uint32_t       round = 0;
	struct Found {
		std::mutex            mutex;
		std::vector<uint64_t> wrong; // Surface::uid
		std::atomic<uint32_t> checked {0}, differ {0};
	};
	static auto* found = new Found;
	auto&        g     = G();
	if (std::vector<uint64_t> wrong; [&] {
		    const std::lock_guard lock(found->mutex);
		    wrong.swap(found->wrong);
		    return !wrong.empty();
	    }()) {
		for (auto& [address, list]: g.surfaces) {
			for (auto& s: list) {
				if (s->texture != nil && std::ranges::find(wrong, s->uid) != wrong.end()) {
					char name[64];
					std::snprintf(name, sizeof(name), "stale_%u_%llx_%ux%u", round, static_cast<unsigned long long>(address), s->layout.width, s->layout.height);
					DumpTexture(s->texture, name);
				}
			}
		}
	}
	if (const auto now = ClockNs(); now - last >= wait) {
		last = now;
		wait = again;
	} else {
		return;
	}
	if (round != 0) {
		PSM_LOG("texcheck: round %u: %u textures compared, %u differ from the game's memory", round, found->checked.exchange(0), found->differ.exchange(0));
	}
	round++;
	uint64_t total = 0;
	std::vector<Surface*> order;
	for (auto& [address, list]: g.surfaces) {
		for (auto& p: list) {
			if (p->uid >= from) {
				order.push_back(p.get());
			}
		}
	}
	std::ranges::sort(order, {}, &Surface::uid);
	from = 0; // (all of them: the next round starts at the beginning)
	for (Surface* p: order) {
		{
			auto&      s       = *p;
			const auto address = s.address;
			if (total > (uint64_t {192} << 20u)) {
				from = s.uid;
				break;
			}
			if (s.texture == nil || !s.has_content || s.target || s.gpu_written || s.is_depth || s.is_stencil || s.samples != 1 || s.layout.volume ||
			    s.transform != UploadTransform::None || s.use_frame + 1 < g.frame || s.mirror_uid != 0) {
				continue;
			}
			const auto& plan = PlanOf(s);
			if (plan->regions.empty() || Memory::MappedSpan(s.address, s.live) < s.live || Memory::GpuWriteTick(s.address, s.live) != 0) {
				continue;
			}
			const auto     region = plan->regions[0];
			const uint64_t bytes  = uint64_t {region.slice_bytes};
			id<MTLBuffer>  out    = bytes != 0 ? [g.device newBufferWithLength:bytes options:MTLResourceStorageModeShared] : nil;
			if (out == nil || region.pitch_bytes < region.width * plan->bytes) {
				continue;
			}
			total += bytes;
			auto tiled  = std::make_shared<std::vector<uint8_t>>(s.live);
			auto linear = std::make_shared<std::vector<uint8_t>>(plan->linear ? 0 : plan->staging_bytes);
			(void)Memory::Read(s.address, tiled->data(), s.live);
			if (!plan->linear) {
				DetileCpu(*plan, tiled->data(), linear->data());
			}
			[BlitEncoder() copyFromTexture:s.texture
			                   sourceSlice:0
			                   sourceLevel:0
			                  sourceOrigin:MTLOriginMake(0, 0, 0)
			                    sourceSize:MTLSizeMake(region.texel_width, region.texel_height, 1)
			                      toBuffer:out
			             destinationOffset:0
			        destinationBytesPerRow:region.pitch_bytes
			      destinationBytesPerImage:bytes];
			char text[200];
			std::snprintf(text, sizeof(text), "0x%llx %ux%u l%u from %u fmt %u pf %u tile %u, 0x%llx bytes, its frame %llu, version %llu%s",
			              static_cast<unsigned long long>(address), s.layout.width, s.layout.height, s.layout.layout_levels, s.first,
			              uint32_t(s.layout.format), s.pixel_format, uint32_t(s.layout.tile), static_cast<unsigned long long>(s.live),
			              static_cast<unsigned long long>(s.use_frame), static_cast<unsigned long long>(s.version), s.meta != 0 ? ", compressed" : "");
			if (all && s.layout.width <= 1024) {
				char name[64];
				std::snprintf(name, sizeof(name), "tex_%u_%llx_%ux%u", round, static_cast<unsigned long long>(address), s.layout.width, s.layout.height);
				DumpTexture(s.texture, name);
				PSM_LOG("texcheck: %s", text);
			}
			[CommandBuffer() addCompletedHandler:[=, uid = s.uid, element = plan->bytes, line = std::string(text)](id<MTLCommandBuffer>) {
				const auto* memory = linear->empty() ? tiled->data() + region.tiled_offset : linear->data() + region.linear_offset;
				const auto* ours   = static_cast<const uint8_t*>(out.contents);
				uint64_t    wrong  = 0;
				for (uint32_t y = 0; y < region.height; y++) {
					for (uint32_t x = 0; x < region.width; x++) {
						const uint64_t at = uint64_t {y} * region.pitch_bytes + uint64_t {x} * element;
						if (linear->empty() && region.tiled_offset + at + element > tiled->size()) {
							continue;
						}
						wrong += std::memcmp(memory + at, ours + at, element) != 0 ? 1 : 0;
					}
				}
				found->checked++;
				if (wrong != 0) {
					found->differ++;
					PSM_LOG("texcheck: DIFFERS: %s: %llu of %llu elements", line.c_str(), static_cast<unsigned long long>(wrong),
					        static_cast<unsigned long long>(uint64_t {region.width} * region.height));
					const std::lock_guard lock(found->mutex);
					found->wrong.push_back(uid);
				}
			}];
		}
	}
}

static void Census();
static void MemGrowthStep();
void TextureFrameEnd() {
	CheckTextures();
	Census();
	MemGrowthStep();
	auto& g = G();
	g.frame++;
	if (SurfWindow().On()) [[unlikely]] {
		const bool was = SurfWindow().Active();
		SurfWindow().Frame(g.frame, std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count());
		if (SurfWindow().Active() || was) {
			PSM_LOG("surf p%llu f%llu ---- frame %s", SurfPresent(), (unsigned long long)g.frame,
			        SurfWindow().Active() ? "logged" : "log ends");
		}
	}
	// NPS5_PSM_TARGET_IDLE_FRAMES=<n> (0, off): a target all of whose memory newer ones were drawn over (and, with
	// NPS5_PSM_TARGET_REACHED, one a newer image lies across) leaves once nothing used it for n frames, whatever the frame rate.
	// The time rule (NPS5_PSM_TARGET_IDLE_S) waits 10 s: at 15 fps a game that places its frame's images anew every second
	// leaves gigabytes of them behind in that time. Looked at every n/2 frames (at most 16).
	if (g.target_idle_frames != 0 && g.trim && g.frame > g.target_idle_frames &&
	    g.frame % std::clamp<uint64_t>(g.target_idle_frames / 2, 1, 16) == 0) {
		ApplyUnmaps();
		DropOverwritten(g.frame - g.target_idle_frames, 0);
	}
	if ((g.frame & 15u) == 0) {
		ApplyUnmaps();
		DropIdle();
	}
	if ((g.frame & 63u) != 0) {
		return;
	}
	if (g.reuse.addr_cap != 0) {
		std::vector<uint64_t> empty_addrs;
		for (auto& [address, list]: g.surfaces) {
			std::vector<TexReuse::AddrSlot> slots;
			slots.reserve(list.size());
			for (size_t i = 0; i < list.size(); i++) {
				const auto& s = *list[i];
				slots.push_back({i, s.texture != nil, s.target || s.gpu_written, s.dropped_kind != 0,
				                 s.use_frame, s.use_tick, s.texture_bytes});
			}
			std::vector<size_t> prunes;
			if (TexReuse::SelectDeadShellPrunes(slots, g.reuse.addr_cap, prunes) != 0) {
				for (const size_t idx: prunes) {
					DropSurface(list, idx);
				}
				if (list.empty()) {
					empty_addrs.push_back(address);
				}
			}
		}
		for (const uint64_t address: empty_addrs) {
			g.surfaces.erase(address);
		}
	}
	if (g.entries.size() > 65536) {
		g.entries.clear();
		g.entries_cleared++;
	}
	const auto limit = CurrentLimits(nullptr);
	for (auto& [address, list]: g.surfaces) {
		for (auto& s: list) {
			if (!s->spares.empty() && g.frame - s->use_frame > limit.spare_frames) {
				DropSpares(*s);
			}
		}
	}
	// Staging chunks beyond a few are only needed while a level loads.
	uint64_t kept = 0;
	std::erase_if(g.chunks, [&](const Chunk& c) {
		kept += c.size;
		return kept > limit.staging_keep && !c.busy->load(std::memory_order_acquire);
	});
	if (g.stats.texture_bytes <= limit.texture_budget) {
		return;
	}
	struct Old {
		uint64_t frame, address, uid;
	};
	std::vector<Old> old;
	for (const auto& [address, list]: g.surfaces) {
		for (const auto& s: list) {
			if (s->texture != nil && !s->gpu_written && g.frame - s->use_frame > limit.age_frames) {
				old.push_back({s->use_frame, address, s->uid});
			}
		}
	}
	std::sort(old.begin(), old.end(), [](const Old& a, const Old& b) { return a.frame < b.frame; });
	for (const auto& o: old) {
		if (g.stats.texture_bytes <= limit.texture_budget * 9 / 10) {
			break;
		}
		auto& list = g.surfaces[o.address];
		for (size_t i = 0; i < list.size(); i++) {
			if (list[i]->uid == o.uid) {
				DropSurface(list, i);
				break;
			}
		}
		if (list.empty()) {
			g.surfaces.erase(o.address);
		}
	}
}

// NPS5_PSM_CENSUS=<seconds> (a diagnostic, off): every so many seconds, what the process holds and whether it is a second copy of
// what the game already has in its memory. Lines "[psm] census: ...":
//  task      the footprint the memory guard counts and its ledgers: graphics (Metal's own memory: textures, private buffers),
//            internal (CPU pages: the game's memory as touched, our heaps), compressed.
//  targets   textures the GPU writes, by last use; the bytes of game memory they stand for (sum, and as a union: several over
//            the same bytes count once there); addresses with more than one.
//  textures  read-only ones: Metal bytes against the game's bytes of the same levels (1.0: no expansion), block-compressed share.
//  shapes    the largest groups of targets of one shape.
static void Census() {
	static const uint64_t every = static_cast<uint64_t>(std::max<int64_t>(EnvInt("NPS5_PSM_CENSUS", 0), 0)) * 1000000000ull;
	if (every == 0) {
		return;
	}
	static uint64_t last = 0, start = ClockNs();
	const uint64_t  now  = ClockNs();
	if (now - last < every) {
		return;
	}
	last    = now;
	auto& g = G();
	const double mb = 1048576.0;
	const double t  = double(now - start) / 1e9;
	{
		task_vm_info_data_t    info {};
		mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
		if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
			PSM_LOG("census: t %.0f f %llu task footprint %.0f MB: graphics %.0f internal %.0f compressed %.0f | device %.0f MB | purgeable %.0f",
			        t, (unsigned long long)g.frame, double(info.phys_footprint) / mb, double(info.ledger_tag_graphics_footprint) / mb,
			        double(info.internal) / mb, double(info.compressed) / mb, double(g.device.currentAllocatedSize) / mb,
			        double(info.purgeable_volatile_pmap) / mb);
		}
	}
	struct Age {
		uint32_t count = 0;
		uint64_t bytes = 0;
	};
	Age      ages[5]; // this frame, 1-15, 16-119, 120-599, 600+
	Age      dead, never, storage, ro, ro_bc, ro_idle, multi, spare;
	uint64_t target_bytes = 0, target_guest = 0, ro_guest = 0;
	uint32_t targets = 0;
	std::vector<std::pair<uint64_t, uint64_t>> all, recent;
	struct Shape {
		uint32_t count = 0, used = 0;
		uint64_t bytes = 0, guest = 0;
	};
	std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>, Shape> shapes;
	std::map<uint32_t, Age>                                                               ro_formats;
	for (const auto& [address, list]: g.surfaces) {
		uint32_t here = 0;
		uint64_t here_bytes = 0, here_most = 0;
		for (const auto& p: list) {
			const auto& s = *p;
			if (s.texture == nil) {
				continue;
			}
			spare.count += uint32_t(s.spares.size());
			spare.bytes += s.spares.size() * s.texture_bytes;
			if (!(s.target || s.gpu_written)) {
				ro.count++;
				ro.bytes += s.texture_bytes;
				ro_guest += s.live != 0 && s.first != 0 ? s.live : s.size;
				if (s.block > 1) {
					ro_bc.count++;
					ro_bc.bytes += s.texture_bytes;
				}
				if (g.frame - s.use_frame >= 120) {
					ro_idle.count++;
					ro_idle.bytes += s.texture_bytes;
				}
				auto& f = ro_formats[s.pixel_format];
				f.count++;
				f.bytes += s.texture_bytes;
				continue;
			}
			targets++;
			here++;
			here_bytes += s.texture_bytes;
			here_most   = std::max(here_most, s.texture_bytes);
			target_bytes += s.texture_bytes;
			target_guest += s.size;
			const uint64_t age = g.frame - s.use_frame;
			auto&          a   = ages[age <= 1 ? 0 : age < 16 ? 1 : age < 120 ? 2 : age < 600 ? 3 : 4];
			a.count++;
			a.bytes += s.texture_bytes;
			all.emplace_back(s.address, s.address + s.size);
			if (age < 16) {
				recent.emplace_back(s.address, s.address + s.size);
			}
			if (!s.gpu_written) {
				never.count++;
				never.bytes += s.texture_bytes;
			} else if (s.size != 0 && OverwrittenBytes(s) >= s.size) {
				dead.count++;
				dead.bytes += s.texture_bytes;
			}
			if ((s.usage & MTLTextureUsageShaderWrite) != 0) {
				storage.count++;
				storage.bytes += s.texture_bytes;
			}
			auto& sh = shapes[{s.layout.width, s.layout.height, s.layout.volume ? s.layout.depth : s.layout.layers, s.layout.levels, s.pixel_format, s.samples}];
			sh.count++;
			sh.used += age < 16 ? 1 : 0;
			sh.bytes += s.texture_bytes;
			sh.guest += s.size;
		}
		if (here > 1) {
			multi.count += here - 1;
			multi.bytes += here_bytes - here_most;
		}
	}
	const uint64_t all_union    = all.empty() ? 0 : MemGov::CoveredBytes(0, ~uint64_t {0}, all);
	const uint64_t recent_union = recent.empty() ? 0 : MemGov::CoveredBytes(0, ~uint64_t {0}, recent);
	uint64_t       recent_sum   = 0;
	for (const auto& [lo, hi]: recent) {
		recent_sum += hi - lo;
	}
	uint64_t staging = 0;
	for (const auto& c: g.chunks) {
		staging += c.size;
	}
	PSM_LOG("census: t %.0f targets %u (%.0f MB) by last use: this frame %u (%.0f) 1-15 %u (%.0f) 16-119 %u (%.0f) 120-599 %u (%.0f) 600+ %u (%.0f) | "
	        "game bytes: sum %.0f MB, union %.0f MB; used in 16 frames: sum %.0f union %.0f | second+ at one address %u (%.0f MB) | "
	        "all drawn over by newer %u (%.0f MB) never written %u (%.0f) storage %u (%.0f)",
	        t, targets, double(target_bytes) / mb, ages[0].count, double(ages[0].bytes) / mb, ages[1].count, double(ages[1].bytes) / mb, ages[2].count,
	        double(ages[2].bytes) / mb, ages[3].count, double(ages[3].bytes) / mb, ages[4].count, double(ages[4].bytes) / mb, double(target_guest) / mb,
	        double(all_union) / mb, double(recent_sum) / mb, double(recent_union) / mb, multi.count, double(multi.bytes) / mb, dead.count,
	        double(dead.bytes) / mb, never.count, double(never.bytes) / mb, storage.count, double(storage.bytes) / mb);
	std::string formats;
	{
		std::vector<std::pair<uint32_t, Age>> order(ro_formats.begin(), ro_formats.end());
		std::ranges::sort(order, [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
		for (size_t i = 0; i < order.size() && i < 8; i++) {
			char text[64];
			std::snprintf(text, sizeof(text), " pf%u:%u/%.0f", order[i].first, order[i].second.count, double(order[i].second.bytes) / mb);
			formats += text;
		}
	}
	PSM_LOG("census: t %.0f textures (read-only) %u: Metal %.0f MB for %.0f MB of game bytes; block-compressed %u (%.0f MB); unused 120+ frames %u (%.0f MB); "
	        "spares %u (%.0f MB) staging %.0f MB | by Metal format (count/MB):%s",
	        t, ro.count, double(ro.bytes) / mb, double(ro_guest) / mb, ro_bc.count, double(ro_bc.bytes) / mb, ro_idle.count, double(ro_idle.bytes) / mb,
	        spare.count, double(spare.bytes) / mb, double(staging) / mb, formats.c_str());
	std::string text;
	{
		std::vector<std::pair<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>, Shape>> order(shapes.begin(), shapes.end());
		std::ranges::sort(order, [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
		for (size_t i = 0; i < order.size() && i < 14; i++) {
			const auto& [w, h, d, l, pf, n] = order[i].first;
			char one[128];
			std::snprintf(one, sizeof(one), " %ux%ux%u l%u pf%u s%u: %u (used %u) %.0f MB/game %.0f;", w, h, d, l, pf, n, order[i].second.count,
			              order[i].second.used, double(order[i].second.bytes) / mb, double(order[i].second.guest) / mb);
			text += one;
		}
	}
	PSM_LOG("census: t %.0f shapes %zu, largest:%s", t, shapes.size(), text.c_str());
	// Targets a newer write of another target reaches into without lying inside them (a transient heap that placed something else
	// over a part of their memory): on the console those bytes are no longer theirs.
	{
		Age straddled[2], partly[2]; // [used in 16 frames, older]
		for (const auto* x: Targets()) {
			if (x->texture == nil || !x->gpu_written || x->size == 0) {
				continue;
			}
			const bool old      = g.frame - x->use_frame >= 16;
			bool       straddle = false, any = false;
			for (const auto* o: Targets()) {
				if (o == x || !o->gpu_written || o->write_serial <= x->write_serial || o->address >= x->address + x->size ||
				    x->address >= o->address + o->size) {
					continue;
				}
				const uint64_t lo = std::max(o->address, x->address), hi = std::min(o->address + o->size, x->address + x->size);
				if (hi - lo <= 65536) {
					continue;
				}
				any = true;
				if (o->address < x->address || o->address + o->size > x->address + x->size) {
					straddle = true;
					break;
				}
			}
			if (straddle) {
				straddled[old].count++;
				straddled[old].bytes += x->texture_bytes;
			} else if (any) {
				partly[old].count++;
				partly[old].bytes += x->texture_bytes;
			}
		}
		PSM_LOG("census: t %.0f targets a newer write of another reaches into from outside: used in 16 frames %u (%.0f MB), older %u (%.0f MB); "
		        "only newer writes inside them: used %u (%.0f MB), older %u (%.0f MB)",
		        t, straddled[0].count, double(straddled[0].bytes) / mb, straddled[1].count, double(straddled[1].bytes) / mb, partly[0].count,
		        double(partly[0].bytes) / mb, partly[1].count, double(partly[1].bytes) / mb);
	}
	// NPS5_PSM_CENSUS_LIST=<a:b:c seconds>: at those times every target of 2 MiB and more, by address.
	{
		static std::vector<int64_t> at = [] {
			std::vector<int64_t> v;
			if (const char* e = std::getenv("NPS5_PSM_CENSUS_LIST"); e != nullptr) {
				for (const char* c = e; *c != 0;) {
					char* end = nullptr;
					v.push_back(std::strtoll(c, &end, 10));
					if (end == c) {
						break;
					}
					c = *end != 0 ? end + 1 : end; // any separator
				}
			}
			return v;
		}();
		if (!at.empty() && t >= double(at.front())) {
			at.erase(at.begin());
			std::vector<const Surface*> order;
			for (const auto* x: Targets()) {
				if (x->texture != nil && x->texture_bytes >= (2u << 20u)) {
					order.push_back(x);
				}
			}
			std::ranges::sort(order, [](const Surface* a, const Surface* b) { return a->address != b->address ? a->address < b->address : a->uid < b->uid; });
			for (const auto* x: order) {
				PSM_LOG("census-list: t %.0f 0x%llx +0x%llx %ux%ux%u l%u pf%u s%u %.1f MB used %llu written %llu ago%s%s%s", t,
				        (unsigned long long)x->address, (unsigned long long)x->size, x->layout.width, x->layout.height,
				        x->layout.volume ? x->layout.depth : x->layout.layers, x->layout.levels, x->pixel_format, x->samples,
				        double(x->texture_bytes) / mb, (unsigned long long)(g.frame - x->use_frame),
				        (unsigned long long)(x->gpu_written ? g.frame - x->write_frame : 0), x->gpu_written ? "" : " never-written",
				        (x->usage & MTLTextureUsageShaderWrite) != 0 ? " storage" : "", x->is_depth ? " depth" : "");
			}
		}
	}
	char line[2048];
	if (Memory::FormatCensus(line, sizeof(line)) > 0) {
		PSM_LOG("census: t %.0f %s", t, line);
	}
}

// NPS5_PSM_MEM_GROWTH=1 (default off): every N frames (default 60; NPS5_PSM_MEM_GROWTH_EVERY=<N> or
// NPS5_PSM_MEM_GROWTH=<N>), logs the top allocation classes by bytes and count with deltas (targets,
// textures, views, heaps, windows) plus the top growing guest addresses/shapes.
static void MemGrowthStep() {
	static MemGrowth::Tracker tracker(MemGrowth::FromEnv());
	auto&                     g = G();
	if (!tracker.ShouldSample(g.frame)) {
		return;
	}
	MemGrowth::Snapshot snap;
	snap.frame                    = g.frame;
	snap.time_ns                  = ClockNs();
	snap.footprint_bytes          = MemGov::Footprint();
	snap.compare_nondepth_lookups = g.compare_nondepth_lookups;
	snap.addr_cap_evictions       = g.addr_cap_evictions;
	snap.view_cap_evictions       = g.view_cap_evictions;

	auto& c_targets  = snap.classes[static_cast<size_t>(MemGrowth::ClassId::Targets)];
	auto& c_textures = snap.classes[static_cast<size_t>(MemGrowth::ClassId::Textures)];
	auto& c_views    = snap.classes[static_cast<size_t>(MemGrowth::ClassId::Views)];
	auto& c_heaps    = snap.classes[static_cast<size_t>(MemGrowth::ClassId::Heaps)];
	auto& c_windows  = snap.classes[static_cast<size_t>(MemGrowth::ClassId::Windows)];

	for (const auto& [address, list]: g.surfaces) {
		MemGrowth::AddrStat a;
		a.address            = address;
		uint64_t largest_tex = 0;
		for (const auto& p: list) {
			const auto& s = *p;
			if (s.texture == nil) {
				continue;
			}
			a.live++;
			a.bytes += s.texture_bytes;
			c_views.count += s.views.size();
			if (s.texture_bytes >= largest_tex) {
				largest_tex    = s.texture_bytes;
				a.width        = s.layout.width;
				a.height       = s.layout.height;
				a.depth_layer  = s.layout.volume ? s.layout.depth : s.layout.layers;
				a.pixel_format = s.pixel_format;
			}
			for (const auto& spare: s.spares) {
				c_textures.count++;
				c_textures.bytes += s.texture_bytes;
				c_views.count += spare.views.size();
				a.bytes += s.texture_bytes;
			}
			if (s.target || s.gpu_written) {
				c_targets.count++;
				c_targets.bytes += s.texture_bytes;
				a.targets++;
			} else {
				c_textures.count++;
				c_textures.bytes += s.texture_bytes;
				a.ro++;
				if (s.mirror_uid != 0) {
					snap.mirrored_count++;
					snap.mirrored_bytes += s.texture_bytes;
					a.mirrored++;
				}
			}
		}
		if (a.live != 0) {
			snap.addrs.push_back(a);
		}
	}
	for (const auto& chunk: g.chunks) {
		c_heaps.count++;
		c_heaps.bytes += chunk.size;
	}
	const auto mem = Memory::GetAllocSnapshot();
	c_heaps.count += mem.upload_ring_count + mem.bda_count;
	c_heaps.bytes += mem.upload_ring_bytes + mem.bda_bytes;
	c_windows.count   = mem.windows_count;
	c_windows.bytes   = mem.windows_bytes;
	snap.mapped_bytes = mem.mapped_bytes;
	snap.device_bytes = g.device != nil ? uint64_t(g.device.currentAllocatedSize) : mem.device_bytes;

	const auto report = tracker.Step(snap);
	PSM_LOG("%s", report.summary_line.c_str());
	if (!report.addrs_line.empty()) {
		PSM_LOG("%s", report.addrs_line.c_str());
	}
}

TextureStats GetTextureStats() noexcept {
	return G().stats;
}

int FormatTextureStats(char* out, int size, uint32_t frames) {
	static TextureStats prev;
	const auto          now = G().stats;
	const double        f   = frames != 0 ? frames : 1;
	uint64_t            staging = 0;
	for (const auto& c: G().chunks) {
		staging += c.size;
	}
	// What the memory is: targets (and those unused for 120 frames), whole and trimmed textures,
	// what the trim saved, spare copies.
	uint64_t target_bytes = 0, idle_targets = 0, overwritten = 0, whole = 0, trimmed = 0, saved = 0, spare_bytes = 0, idle = 0;
	uint32_t held = 0;
	for (const auto& [address, list]: G().surfaces) {
		for (const auto& p: list) {
			const auto& s = *p;
			if (s.texture == nil) {
				continue;
			}
			held++;
			spare_bytes += s.spares.size() * s.texture_bytes;
			const bool old = G().frame - s.use_frame > 120;
			if (s.target || s.gpu_written) {
				target_bytes += s.texture_bytes;
				idle_targets += old ? s.texture_bytes : 0;
				if (old && s.gpu_written && s.size != 0) {
					overwritten += static_cast<uint64_t>(double(s.texture_bytes) * double(OverwrittenBytes(s)) / double(s.size));
				}
				continue;
			}
			idle += old ? s.texture_bytes : 0;
			if (s.first == 0) {
				whole += s.texture_bytes;
				continue;
			}
			trimmed += s.texture_bytes;
			const double kept = ResidentTrim::KeptFraction(s.layout.width, s.layout.height,
			                                               s.layout.levels, s.first);
			saved += static_cast<uint64_t>(double(s.texture_bytes) * (1.0 / kept - 1.0));
		}
	}
	static BindStats prev_bind;
	const auto       bind = GetBindStats();
	const double mb = 1048576.0;
	const int  more = std::snprintf(
        out, static_cast<size_t>(size),
        "held %u: targets %.0f MB (idle %.0f) whole %.0f trimmed %.0f (saved %.0f) idle %.0f spare %.0f "
        "| dropped idle %llu stale %llu (%.0f MB) grown %llu | bind %.2f ms/f memo %.0f of %.0f wrong %llu "
        "| idle targets overwritten %.0f MB, dropped %llu (%.0f MB, %llu by rewrite, %llu reached; later drawn again %llu+%llu, sampled again %llu+%llu) | ",
        held, double(target_bytes) / mb, double(idle_targets) / mb, double(whole) / mb,
        double(trimmed) / mb, double(saved) / mb, double(idle) / mb, double(spare_bytes) / mb,
        (unsigned long long)now.dropped_idle, (unsigned long long)now.dropped_stale,
        double(now.dropped_bytes) / mb, (unsigned long long)now.trim_grown,
        double(bind.resolve_ns - prev_bind.resolve_ns) / 1e6 / f,
        double(bind.memo_hits - prev_bind.memo_hits) / f,
        double(bind.memo_asked - prev_bind.memo_asked) / f, (unsigned long long)bind.memo_wrong,
        double(overwritten) / mb, (unsigned long long)now.dropped_targets, double(now.dropped_target_bytes) / mb,
        (unsigned long long)now.dropped_rewritten, (unsigned long long)now.dropped_reached,
        (unsigned long long)now.drop_redrawn[0], (unsigned long long)now.drop_redrawn[1],
        (unsigned long long)now.drop_sampled[0], (unsigned long long)now.drop_sampled[1]);
	prev_bind = bind;
	if (more < 0 || more >= size) {
		return more;
	}
	out += more;
	size -= more;
	const int           n   = more + std::snprintf(
        out, static_cast<size_t>(size),
        "device %.0f MB textures %llu (%.0f MB) staging %.0f MB (waits %llu, retries %llu) lookups %.0f (full %.1f) uploads %.2f/%.2f MB renames %.2f recreates %.2f "
        "alias fresh %.2f copy %.2f shape misses %.2f memory clears %.2f target hits %.1f null %.1f views %llu samplers %llu kept %llu",
        double(G().device.currentAllocatedSize) / 1048576.0, (unsigned long long)now.textures,
        double(now.texture_bytes) / 1048576.0, double(staging) / 1048576.0,
        (unsigned long long)now.staging_waits, (unsigned long long)now.upload_retries,
        double(now.lookups - prev.lookups) / f,
        double((now.lookups - prev.lookups) - (now.hits - prev.hits)) / f,
        double(now.uploads - prev.uploads) / f,
        double(now.upload_bytes - prev.upload_bytes) / 1048576.0 / f,
        double(now.renames - prev.renames) / f, double(now.recreates - prev.recreates) / f,
        double(now.alias_fresh - prev.alias_fresh) / f,
        double(now.alias_copies - prev.alias_copies) / f,
        double(now.shape_misses - prev.shape_misses) / f,
        double(now.memory_uploads - prev.memory_uploads) / f,
        double(now.target_hits - prev.target_hits) / f, double(now.null_binds - prev.null_binds) / f,
        (unsigned long long)now.views, (unsigned long long)now.samplers, (unsigned long long)now.kept);
	prev = now;
	return n;
}

} // namespace Libs::Graphics::Psm
