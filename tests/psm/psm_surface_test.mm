// psm_texture: the surface registry (T#s, storage images and targets share textures), uploads from
// guest memory through the upload command buffer, null textures and samplers. The device, memory,
// sync and pass packages are stubbed here; guest memory is a plain buffer. Real Metal.
// psm-src: src/graphics/psm/psm_texture.mm
// psm-src: src/graphics/psm/psm_detile.mm
// psm-src: src/graphics/psm/psm_format.cpp
// psm-src: src/graphics/guest_gpu/gpu_format.cpp
// psm-flags: -DXXH_INLINE_ALL
// psm-flags: -DFMT_HEADER_ONLY=1
#include "psm_test.h"

#include <tuple>

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_detile.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_first_use.h"
#include "graphics/psm/psm_guard.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target_internal.h"
#include "graphics/psm/psm_texture.h"

#include <string_view>
#include <unistd.h>

namespace Common {
[[noreturn]] void DbgExitHandler(char const* file, int line, std::string_view text) {
	std::fprintf(stderr, "EXIT %s:%d %.*s\n", file, line, int(text.size()), text.data());
	std::abort();
}
[[noreturn]] void DbgExitIfHandler(char const* expr, char const* file, int line) {
	DbgExitHandler(file, line, expr);
}
[[noreturn]] void DbgNotImplementedHandler(char const* expr, char const* file, int line) {
	DbgExitHandler(file, line, expr);
}
} // namespace Common

#define KYTY_COMMON_PROFILER_H_
#define KYTY_PROFILER_FUNCTION(...)
#include "graphics/guest_gpu/tile.cpp"

// --- stubs ---------------------------------------------------------------------------------------

namespace Libs::Graphics::Psm {
void NoteClearableImage(id<MTLTexture>, const ColorAttachment&) {}
void ForgetClearableImage(id<MTLTexture>) {}
bool AnyMetaClearPending() {
	return false;
}
bool MetaClearPending(const SurfaceMeta&, uint32_t, uint32_t) {
	return false;
}
bool MetaClearNamesColour(const SurfaceMeta&) {
	return false;
}
bool LastMetadataFill(uint64_t, uint64_t, uint32_t&) {
	return false;
}
bool DumpBusy() {
	return false;
}
bool TargetLimits() { // NPS5_PSM_TARGET_LIMITS (psm_target.mm): off here
	return false;
}
namespace {
constexpr uint64_t        GuestBase = 0x40000000ull;
constexpr uint64_t        GuestSize = 96ull << 20u;
id<MTLBuffer>             g_guest;
id<MTLCommandBuffer>      g_cb;
id<MTLBlitCommandEncoder> g_blit;
id<MTLComputeCommandEncoder> g_compute;
uint64_t                  g_tick = 1, g_version = 1, g_epoch = 1, g_gpu_write = 0;
uint64_t                  g_version_calls = 0;
bool                      g_stamps = false; // NPS5_PSM_WATCH=1
bool                      g_poison_uploads = false;
uint64_t                  g_lag = 1; // ticks the GPU is behind
int                       g_ends = 0, g_unsupported = 0, g_resident = 0;
} // namespace

void Unsupported(const char* what) {
	g_unsupported++;
	std::fprintf(stderr, "     unsupported: %s\n", what);
}
void EndPass(EndReason) { g_ends++; }
id<MTLRenderCommandEncoder> BeginRenderPass(MTLRenderPassDescriptor*) { return nil; }
void EndRenderPass() {}
namespace Guard {
bool Watch(id<MTLCommandBuffer>, bool, const char*) { return true; }
bool Leaving() noexcept { return false; }
} // namespace Guard
BindStats GetBindStats() noexcept { return {}; }
bool SurfaceFillPending(uint64_t) { return false; }
uint32_t NoteImageWritten(uint64_t, uint64_t) { return 0; }
bool DropSurfaceFill(uint64_t) { return false; }
uint32_t g_word_clears = 0;
bool ClearWithFillWord(id<MTLTexture>, uint64_t, uint32_t) { // the real one encodes a clear pass (psm_target)
	g_word_clears++;
	return true;
}
void SurfLogMeta(const char*, uint64_t, uint64_t) {}
Counters& GetCounters() noexcept {
	static Counters c;
	return c;
}
id<MTLCommandBuffer> CommandBuffer() {
	if (g_cb == nil) {
		g_cb = [PsmTest::Queue() commandBuffer];
		BeginCommandBuffer(g_cb);
	}
	return g_cb;
}
id<MTLBlitCommandEncoder> BlitEncoder() {
	[g_compute endEncoding];
	g_compute = nil;
	if (g_blit == nil) {
		g_blit = [CommandBuffer() blitCommandEncoder];
	}
	return g_blit;
}
id<MTLComputeCommandEncoder> ComputeEncoder() {
	[g_blit endEncoding];
	g_blit = nil;
	if (g_compute == nil) {
		g_compute = [CommandBuffer() computeCommandEncoder];
	}
	return g_compute;
}
namespace Memory {
BufferRef Resolve(uint64_t address, uint64_t size, Access) {
	BufferRef ref;
	if (address < GuestBase || address >= GuestBase + GuestSize) {
		return ref;
	}
	ref.buffer = g_guest;
	ref.offset = address - GuestBase;
	ref.size   = std::min(size, GuestBase + GuestSize - address);
	return ref;
}
int       g_ordered = 0;     // ResolveOrdered calls
bool      g_waits   = false; // it waits: what the GPU writes is done then
BufferRef ResolveOrdered(uint64_t address, uint64_t size, Access access) {
	g_ordered++;
	if (g_waits) {
		g_gpu_write = 0;
	}
	return Resolve(address, size, access);
}
uint64_t MappedSpan(uint64_t address, uint64_t size) noexcept { return Resolve(address, size, Access::Read).size; }
bool g_version_by_range = false; // as the real one: another range has another version
uint64_t Version(uint64_t, uint64_t size, WatchReason) {
	g_version_calls++;
	return g_version_by_range ? g_version + (size << 8u) : g_version;
}
uint64_t Stamp(uint64_t, uint64_t) noexcept { return g_stamps ? g_version + 100 : 0; }
uint64_t PeekVersion(uint64_t, uint64_t) noexcept { return g_version; }
// The page counters: one per 16 KiB, raised by StoreTo (a test's stand-in for a CPU store into the memory).
std::unordered_map<uint64_t, uint64_t> g_page_stores;
void StoreTo(uint64_t address, uint64_t size) {
	for (uint64_t page = address >> 14u; page <= (address + size - 1) >> 14u; page++) g_page_stores[page]++;
}
void PageVersions(uint64_t address, uint64_t size, std::vector<uint64_t>& out) noexcept {
	out.clear();
	for (uint64_t page = address >> 14u; page <= (address + size - 1) >> 14u; page++) out.push_back(g_page_stores[page]);
}
int      FormatCensus(char*, int) { return 0; }
uint64_t Epoch() noexcept { return g_epoch; }
uint64_t g_map_generation = 1;
uint64_t MapGeneration() noexcept { return g_map_generation; }
uint64_t GpuWriteTick(uint64_t, uint64_t) noexcept { return g_gpu_write; }
void     AddResident(id<MTLAllocation>, ResidencyClass) { g_resident++; }
void     RemoveResident(id<MTLAllocation>) { g_resident--; }
UploadRef Alloc(uint64_t size, uint64_t align) {
	// Untracked, as psmmem's ring: Metal orders nothing for it.
	static id<MTLBuffer> ring =
	    [PsmTest::Device() newBufferWithLength:16u << 20u
	                                   options:MTLResourceStorageModeShared |
	                                           MTLResourceHazardTrackingModeUntracked];
	static uint64_t      used = 0;
	used = (used + align - 1) / align * align;
	if (used + size > ring.length) {
		used = 0;
	}
	UploadRef ref;
	ref.buffer = ring;
	ref.offset = used;
	ref.cpu    = static_cast<uint8_t*>(ring.contents) + used;
	if (g_poison_uploads) {
		std::memset(ref.cpu, 0xcd, size);
	}
	used += size;
	return ref;
}
bool Read(uint64_t address, void* out, uint64_t size) {
	std::memcpy(out, static_cast<const uint8_t*>(g_guest.contents) + (address - GuestBase), size);
	return true;
}
AllocSnapshot GetAllocSnapshot() noexcept { return {}; }
} // namespace Memory
void NoteSampled(id<MTLTexture>) {}
void NoteTargetRead(id<MTLTexture>) {}
void NoteTargetDropped(id<MTLTexture>) {}
void DumpTexture(id<MTLTexture>, const char*) {}
void MaterializeDepthClear(uint64_t, id<MTLTexture>) {}
namespace Sync {
void     BeforeDispatch(id<MTLComputeCommandEncoder>, bool) {}
void     NoteGpuWrite(uint64_t, uint64_t) {}
void     NoteDrawRead(uint64_t, uint64_t) {}
bool     GpuWritePending(uint64_t, uint64_t) noexcept { return g_gpu_write != 0; }
uint64_t ImageWriteMark() noexcept { return 1; }
uint64_t CurrentTick() noexcept { return g_tick; }
uint64_t KnownGpuTick() noexcept { return g_tick - std::min(g_lag, g_tick); }
void     DeferOperation(Common::UniqueFunction<void>&& op) { op(); }
} // namespace Sync
} // namespace Libs::Graphics::Psm

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
using Prospero::BufferFormat;
using Prospero::TileMode;

namespace {

struct Words {
	uint32_t w[8] = {};
};

// A 2D T#.
Words Tsharp(uint64_t address, BufferFormat format, uint32_t width, uint32_t height, TileMode tile,
             uint32_t levels = 1, Prospero::ImageType type = Prospero::ImageType::kColor2D,
             uint32_t depth = 1, uint32_t swizzle = 0xfac) {
	Words t;
	t.w[0] = static_cast<uint32_t>(address >> 8u);
	t.w[1] = static_cast<uint32_t>(address >> 40u) | (static_cast<uint32_t>(format) << 20u) |
	         (((width - 1) & 3u) << 30u);
	t.w[2] = ((width - 1) >> 2u) | ((height - 1) << 14u);
	t.w[3] = swizzle | ((levels - 1) << 16u) | (static_cast<uint32_t>(tile) << 20u) |
	         (static_cast<uint32_t>(type) << 28u);
	t.w[4] = depth - 1;
	t.w[5] = (levels - 1) << 4u;
	return t;
}

void Init() {
	static bool done = false;
	if (done) {
		return;
	}
	done    = true;
	g_guest = [PsmTest::Device() newBufferWithLength:GuestSize options:MTLResourceStorageModeShared];
	setenv("NPS5_PSM_TEX_IDLE_S", "1", 0);
	setenv("NPS5_PSM_TARGET_IDLE_S", "1", 0);
	setenv("NPS5_PSM_TARGET_SNAP_S", "1", 0);
	TextureInit(PsmTest::Device(), PsmTest::Queue());
}

uint8_t* Guest(uint64_t address) {
	return static_cast<uint8_t*>(g_guest.contents) + (address - GuestBase);
}

// Commits the open command buffer the way psm_device does.
bool Submit() {
	(void)CommandBuffer();
	[g_compute endEncoding];
	g_compute = nil;
	[g_blit endEncoding];
	g_blit = nil;
	CommitUploads();
	id<MTLCommandBuffer> cb   = g_cb;
	g_cb                      = nil;
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[cb addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(done); }];
	[cb commit];
	g_tick++;
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) != 0) {
		std::fprintf(stderr, "no completion in 5 s\n");
		std::_Exit(2);
	}
	return cb.error == nil;
}

std::vector<uint8_t> ReadTexture(id<MTLTexture> texture, uint32_t bytes_per_texel, NSUInteger slice = 0, NSUInteger mip = 0) {
	const auto w = std::max<NSUInteger>(texture.width >> mip, 1);
	const auto h = std::max<NSUInteger>(texture.height >> mip, 1);
	id<MTLBuffer> out = PsmTest::Buffer(nullptr, w * h * bytes_per_texel);
	(void)CommandBuffer();
	[BlitEncoder() copyFromTexture:texture
	                   sourceSlice:slice
	                   sourceLevel:mip
	                  sourceOrigin:MTLOriginMake(0, 0, 0)
	                    sourceSize:MTLSizeMake(w, h, 1)
	                      toBuffer:out
	             destinationOffset:0
	        destinationBytesPerRow:w * bytes_per_texel
	      destinationBytesPerImage:w * h * bytes_per_texel];
	PSM_CHECK(Submit());
	const auto* p = static_cast<const uint8_t*>(out.contents);
	return {p, p + w * h * bytes_per_texel};
}

const ViewUse Sampled2D {};

} // namespace

PSM_TEST(sampled_upload_and_reupload) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	TextureLayoutDesc d;
	d.format = BufferFormat::k8_8_8_8UNorm;
	d.tile   = TileMode::kStandard64KB;
	d.width  = 64;
	d.height = 32;
	DetilePlan plan;
	PSM_CHECK(BuildDetilePlan(d, plan));
	std::vector<uint8_t> linear(plan.staging_bytes);
	for (size_t i = 0; i < linear.size(); i++) {
		linear[i] = static_cast<uint8_t>(i * 7);
	}
	const uint64_t address = GuestBase + 0x100000;
	TileCpu(plan, linear.data(), Guest(address));
	const auto t   = Tsharp(address, d.format, d.width, d.height, d.tile);
	const auto ref = GetTexture(t.w, Sampled2D);
	PSM_CHECK(!ref.null && !ref.target);
	PSM_CHECK(ref.texture.storageMode == MTLStorageModePrivate);
	PSM_EQ(ref.texture.usage, MTLTextureUsage(MTLTextureUsageShaderRead));
	auto texels = ReadTexture(ref.texture, 4);
	PSM_CHECK(std::memcmp(texels.data(), linear.data(), texels.size()) == 0);
	// Unchanged guest memory: no second upload. Changed: one, seen by the next draw.
	const auto uploads = GetTextureStats().uploads;
	(void)GetTexture(t.w, Sampled2D);
	PSM_EQ(GetTextureStats().uploads, uploads);
	for (auto& b: linear) {
		b ^= 0xff;
	}
	TileCpu(plan, linear.data(), Guest(address));
	g_version++;
	g_epoch++;
	const auto ref2 = GetTexture(t.w, Sampled2D);
	PSM_EQ(GetTextureStats().uploads, uploads + 1);
	texels = ReadTexture(ref2.texture, 4);
	PSM_CHECK(std::memcmp(texels.data(), linear.data(), texels.size()) == 0);
	// Bytes the GPU writes in the open tick: uploaded inside the main command buffer.
	g_gpu_write = g_tick;
	g_version++;
	g_epoch++;
	for (auto& b: linear) {
		b ^= 0x5a;
	}
	TileCpu(plan, linear.data(), Guest(address));
	PSM_EQ(GetTextureStats().uploads, uploads + 1);
	g_gpu_write = 0;
}

// A chain whose finest levels a T# hides (MIN_LOD): the texture does not hold them, its view starts at
// the same texels, a T# that shows more makes it larger, a storage image of it has every level.
PSM_TEST(a_chain_holds_the_levels_its_descriptors_show) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	TextureLayoutDesc d;
	d.format        = BufferFormat::k8_8_8_8UNorm;
	d.tile          = TileMode::kStandard64KB;
	d.width         = 512;
	d.height        = 512;
	d.levels        = 6;
	d.layout_levels = 6;
	DetilePlan plan;
	PSM_CHECK(BuildDetilePlan(d, plan));
	std::vector<uint8_t> linear(plan.staging_bytes);
	for (size_t i = 0; i < linear.size(); i++) {
		linear[i] = static_cast<uint8_t>(i * 13 + (i >> 9u));
	}
	const uint64_t address = GuestBase + 0x3000000;
	TileCpu(plan, linear.data(), Guest(address));
	const auto level_is = [&](id<MTLTexture> view, uint32_t level) {
		const auto& r = plan.regions[level];
		PSM_EQ(view.width, NSUInteger(r.width));
		const auto texels = ReadTexture(view, 4);
		return texels.size() == r.slice_bytes &&
		       std::memcmp(texels.data(), linear.data() + r.linear_offset, texels.size()) == 0;
	};
	auto whole = Tsharp(address, d.format, d.width, d.height, d.tile, d.levels);
	auto two   = whole;
	two.w[1] |= (2u * 256u) << 8u; // MIN_LOD 2
	const auto uploaded = GetTextureStats().upload_bytes;
	const auto small    = GetTexture(two.w, Sampled2D);
	PSM_EQ(small.base.width, NSUInteger(128));
	PSM_EQ(small.base.mipmapLevelCount, NSUInteger(4));
	PSM_EQ(small.texture.mipmapLevelCount, NSUInteger(4));
	PSM_CHECK(level_is(small.texture, 2));
	PSM_CHECK(GetTextureStats().upload_bytes - uploaded < plan.guest_bytes / 4);
	// Asked for again, and by a T# that hides more: the same texture.
	auto three = whole;
	three.w[1] |= (3u * 256u) << 8u;
	PSM_CHECK(GetTexture(two.w, Sampled2D).texture == small.texture);
	const auto third = GetTexture(three.w, Sampled2D);
	PSM_CHECK(third.base == small.base);
	PSM_EQ(third.texture.mipmapLevelCount, NSUInteger(3));
	// The game streamed the rest in.
	const auto grown = GetTextureStats().trim_grown;
	const auto full  = GetTexture(whole.w, Sampled2D);
	PSM_EQ(GetTextureStats().trim_grown, grown + 1);
	PSM_EQ(full.base.mipmapLevelCount, NSUInteger(6));
	PSM_CHECK(level_is(full.texture, 0));
	const auto after = GetTexture(two.w, Sampled2D);
	PSM_CHECK(after.base == full.base);
	PSM_EQ(after.texture.width, NSUInteger(128));
	// A chain that is trimmed when a shader starts to write it.
	const uint64_t other = GuestBase + 0x3400000;
	TileCpu(plan, linear.data(), Guest(other));
	auto hidden = Tsharp(other, d.format, d.width, d.height, d.tile, d.levels);
	auto shown  = hidden;
	hidden.w[1] |= (1u * 256u) << 8u;
	PSM_EQ(GetTexture(hidden.w, Sampled2D).base.width, NSUInteger(256));
	ViewUse storage;
	storage.storage = storage.identity = true;
	const auto written = GetTexture(shown.w, storage);
	PSM_EQ(written.base.width, NSUInteger(512));
	PSM_CHECK(level_is(written.texture, 0));
	PSM_CHECK(Submit());
}

// A stand-in fill of a trimmed chain: every level, and the next pass keeps what it wrote.
PSM_TEST(a_fill_gets_every_level) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc d;
	d.address = GuestBase + 0x3800000;
	d.format  = BufferFormat::k8_8_8_8UNorm;
	d.tile    = TileMode::kStandard64KB;
	d.width = d.height = 512;
	d.levels           = 6;
	auto t = Tsharp(d.address, d.format, d.width, d.height, d.tile, d.levels);
	t.w[1] |= (1u * 256u) << 8u; // MIN_LOD 1
	PSM_EQ(GetTexture(t.w, Sampled2D).base.width, NSUInteger(256));
	const auto filled = AcquireForFill(t.w, Sampled2D);
	PSM_EQ(filled.width, NSUInteger(512));
	PSM_EQ(filled.mipmapLevelCount, NSUInteger(6));
	PSM_CHECK(GetTexture(t.w, Sampled2D).base == filled);
	bool fresh = true;
	PSM_CHECK(AcquireTarget(d, &fresh) == filled && !fresh);
	PSM_CHECK(Submit());
}

// Textures nothing used for a while leave; NPS5_PSM_TEX_TRIM=0 keeps them too.
PSM_TEST(idle_textures_leave_only_when_trimming) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const auto t = Tsharp(GuestBase + 0x3b00000, BufferFormat::k8_8_8_8UNorm, 64, 64, TileMode::kLinear);
	for (const bool trim : {false, true}) {
		TextureTrimForTest(trim);
		(void)GetTexture(t.w, Sampled2D);
		PSM_CHECK(Submit());
		const auto dropped = GetTextureStats().dropped_idle;
		for (int frame = 0; frame < 64; frame++) {
			TextureFrameEnd();
			usleep(25000);
		}
		PSM_CHECK((GetTextureStats().dropped_idle > dropped) == trim);
	}
	TextureTrimForTest(true);
}

// NPS5_PSM_GOVERN: with the governor's factor low or at 1000 the idle ones still leave (the floors keep a
// second), and with the word off a factor is not read at all.
PSM_TEST(governed_caches_still_drop_idle_textures) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const auto t = Tsharp(GuestBase + 0x3c00000, BufferFormat::k8_8_8_8UNorm, 64, 64, TileMode::kLinear);
	TextureTrimForTest(true);
	for (const uint32_t permille: {100u, 1000u}) {
		TextureGovernForTest(true, permille);
		(void)GetTexture(t.w, Sampled2D);
		PSM_CHECK(Submit());
		const auto dropped = GetTextureStats().dropped_idle;
		for (int frame = 0; frame < 64; frame++) {
			TextureFrameEnd();
			usleep(25000);
		}
		PSM_CHECK(GetTextureStats().dropped_idle > dropped);
	}
	TextureGovernForTest(false, 0);
}

PSM_TEST(cpu_rewritten_textures_are_renamed) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const uint64_t address = GuestBase + 0x2000000;
	const auto     t       = Tsharp(address, BufferFormat::k8UNorm, 64, 4, TileMode::kLinear);
	uint64_t       textures = 0;
	for (uint32_t frame = 0; frame < 6; frame++) {
		std::memset(Guest(address), static_cast<int>(frame + 1), 4 * 256);
		g_version++;
		g_epoch++;
		static id<MTLTexture> before = nil;
		const auto stamp = TextureStamp();
		const auto ref   = GetTexture(t.w, Sampled2D);
		PSM_CHECK(ref.stable && (ref.texture == before || TextureStamp() != stamp));
		before = ref.texture;
		// Looked up no more, only touched: the same answer as long as the stamp stays.
		if (frame == 3) {
			const auto again = TextureStamp();
			TouchTexture(ref.surface);
			PSM_EQ(TextureStamp(), again);
			std::memset(Guest(address), 99, 4 * 256);
			g_version++;
			g_epoch++;
			g_tick++;
			g_lag = 3; // the GPU still reads the texels: another texture
			TouchTexture(ref.surface);
			PSM_CHECK(TextureStamp() != again && GetTexture(t.w, Sampled2D).texture != ref.texture);
			std::memset(Guest(address), static_cast<int>(frame + 1), 4 * 256);
			g_version++;
			g_epoch++;
			g_tick += 4;
			g_lag  = 1;
			before = GetTexture(t.w, Sampled2D).texture;
			textures = GetTextureStats().textures; // with the spare it has now
		}
		const auto texels = ReadTexture(GetTexture(t.w, Sampled2D).texture, 1); // ends the tick
		PSM_EQ(texels[70], uint8_t(frame + 1));
		if (frame == 2) {
			textures = GetTextureStats().textures;
		}
	}
	PSM_EQ(GetTextureStats().textures, textures); // spares are reused
}

// Range stamps (NPS5_PSM_WATCH=1): a store somewhere else does not have the texture's pages counted again.
// NPS5_PSM_BIND_PLAN: a surface's generation moves only with what a T# of its address resolves to; an upload of new
// contents keeps it and the serial; a rename keeps the generation but not the serial; a surface made at another address
// moves neither (BIND_MEMO's stamp moves: the control); a surface made at the same address moves it; the guest map moves
// the registry-wide value.
PSM_TEST(bind_plan_generations) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const uint64_t address = GuestBase + 0x2800000, other = GuestBase + 0x2900000;
	const auto     t       = Tsharp(address, BufferFormat::k8UNorm, 64, 4, TileMode::kLinear);
	std::memset(Guest(address), 7, 4 * 256);
	const auto ref = GetTexture(t.w, Sampled2D);
	PSM_CHECK(ref.plannable && ref.surface != nullptr);
	PSM_EQ(TextureAddressOf(t.w), address);
	(void)ReadTexture(ref.texture, 1);
	const auto gen    = TexturePlanSurfaceGen(ref.surface);
	const auto global = TexturePlanGlobal();
	PSM_CHECK(global != 0);
	PSM_EQ(TexturePlanTouch(ref.surface), ref.version);
	g_tick += 4; // the GPU is done with it
	// New contents, the GPU done with the old ones: uploaded into the same texture.
	const auto uploads = GetTextureStats().uploads;
	std::memset(Guest(address), 8, 4 * 256);
	g_version++;
	g_epoch++;
	PSM_EQ(TexturePlanTouch(ref.surface), ref.version);
	PSM_EQ(GetTextureStats().uploads, uploads + 1);
	PSM_EQ(TexturePlanSurfaceGen(ref.surface), gen);
	// A surface made elsewhere: the stamp moves, this generation does not; the other address's does.
	const auto stamp      = TextureStamp();
	const auto other_gen  = TexturePlanAddressGen(other);
	const auto t2         = Tsharp(other, BufferFormat::k8UNorm, 64, 4, TileMode::kLinear);
	(void)GetTexture(t2.w, Sampled2D);
	PSM_CHECK(TextureStamp() != stamp);
	PSM_EQ(TexturePlanSurfaceGen(ref.surface), gen);
	PSM_CHECK(TexturePlanAddressGen(other) != other_gen);
	PSM_EQ(TexturePlanGlobal(), global);
	// Rewritten while the GPU may still read it: another texture object (serial), the same generation.
	std::memset(Guest(address), 9, 4 * 256);
	g_version++;
	g_epoch++;
	g_tick++;
	g_lag = 3;
	PSM_CHECK(TexturePlanTouch(ref.surface) != ref.version);
	g_tick += 4;
	g_lag = 1;
	// Another form of the same memory: a surface made at the address moves its generation.
	const auto t3 = Tsharp(address, BufferFormat::k8_8_8_8UNorm, 16, 4, TileMode::kLinear);
	(void)GetTexture(t3.w, Sampled2D);
	PSM_CHECK(TexturePlanSurfaceGen(ref.surface) != gen);
	PSM_CHECK(TexturePlanAddressGen(address) != 0);
	// The guest map changed: no plan of before holds.
	Memory::g_map_generation++;
	PSM_CHECK(TexturePlanGlobal() != global);
}

PSM_TEST(an_unchanged_range_is_not_counted_again) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const uint64_t address = GuestBase + 0x2100000;
	const auto     t       = Tsharp(address, BufferFormat::k8UNorm, 64, 4, TileMode::kLinear);
	for (const bool stamps: {false, true}) {
		g_stamps = stamps;
		std::memset(Guest(address), stamps ? 7 : 5, 4 * 256);
		g_version++;
		g_epoch++;
		g_tick++;
		(void)GetTexture(t.w, Sampled2D);
		g_epoch++; // elsewhere
		g_tick++;
		(void)GetTexture(t.w, Sampled2D);
		const auto calls   = g_version_calls;
		const auto uploads = GetTextureStats().uploads;
		for (int i = 0; i < 5; i++) {
			g_epoch++;
			g_tick++;
			(void)GetTexture(t.w, Sampled2D);
		}
		PSM_EQ(g_version_calls - calls, uint64_t(stamps ? 0 : 5));
		PSM_EQ(GetTextureStats().uploads, uploads);
		// A change in the range is found at the next draw.
		std::memset(Guest(address), 9, 4 * 256);
		g_version++;
		g_epoch++;
		g_tick++;
		const auto texels = ReadTexture(GetTexture(t.w, Sampled2D).texture, 1);
		PSM_EQ(texels[70], uint8_t(9));
		PSM_EQ(GetTextureStats().uploads, uploads + 1);
	}
	g_stamps = false;
}

// A movie plane: the CPU writes the next picture over it before the GPU has run the upload.
PSM_TEST(rewritten_textures_keep_the_bytes_of_their_draw) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const uint64_t address = GuestBase + 0x3e00000;
	const struct {
		TileMode tile;
		uint32_t width, height, bytes;
	} cases[] = {{TileMode::kLinear, 256, 64, 256 * 64}, {TileMode::kStandard4KB, 64, 64, 4096}};
	uint64_t at = address;
	for (const auto& c: cases) {
		const auto t = Tsharp(at, BufferFormat::k8UNorm, c.width, c.height, c.tile);
		std::memset(Guest(at), 1, c.bytes);
		g_version++;
		g_epoch++;
		(void)GetTexture(t.w, Sampled2D); // the first picture
		PSM_CHECK(Submit());
		std::memset(Guest(at), 2, c.bytes);
		g_version++;
		g_epoch++;
		const auto ref = GetTexture(t.w, Sampled2D);
		std::memset(Guest(at), 3, c.bytes); // too early
		const auto texels = ReadTexture(ref.texture, 1);
		bool       ok     = true;
		for (const auto b: texels) {
			ok &= b == 2;
		}
		PSM_CHECK(ok);
		at += 0x10000;
	}
}

PSM_TEST(min_lod_hides_levels) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	auto t = Tsharp(GuestBase + 0x2100000, BufferFormat::k8_8_8_8UNorm, 64, 64,
	                TileMode::kStandard64KB, 5);
	t.w[1] |= 0x200u << 8u; // MIN_LOD 2.0
	const auto ref = GetTexture(t.w, Sampled2D);
	PSM_EQ(uint32_t(ref.texture.width), 16u);
	PSM_EQ(uint32_t(ref.texture.mipmapLevelCount), 3u);
	PSM_CHECK(Submit());
}

// Small uploads are staged in an untracked ring: the copies must wait for the detile all the same.
PSM_TEST(small_uploads_wait_for_their_detile) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const uint64_t address = GuestBase + 0x3c00000;
	for (int round = 0; round < 8; round++) {
		std::memset(Guest(address), 0x51 + round, 0x200000);
		g_version++;
		g_epoch++;
		std::vector<TextureRef> refs;
		for (uint32_t i = 0; i < 24; i++) { // 24 x 16 KiB
			refs.push_back(GetTexture(Tsharp(address + i * 0x10000, BufferFormat::k8_8_8_8UNorm, 64, 64,
			                                 TileMode::kStandard64KB)
			                              .w,
			                          Sampled2D));
		}
		PSM_CHECK(Submit());
		bool ok = true;
		for (const auto& ref: refs) {
			for (const auto b: ReadTexture(ref.texture, 4)) {
				ok &= b == 0x51 + round;
			}
		}
		PSM_CHECK(ok);
	}
}

// A level load: more staging than the limit in one tick. Every texture still gets its own bytes.
PSM_TEST(staging_is_bounded) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	TextureLayoutDesc d;
	d.format = BufferFormat::k8_8_8_8UNorm;
	d.tile   = TileMode::kStandard64KB;
	d.width = d.height = 1024; // 4 MiB
	const uint64_t      base = GuestBase + 0x3400000; // 12 MiB left in the window: 3 at a time
	std::vector<TextureRef> refs;
	const auto          waits = GetTextureStats().staging_waits;
	for (uint32_t i = 0; i < 128; i++) { // 512 MiB of uploads
		const uint64_t address = base + (i % 2) * 0x400000;
		std::memset(Guest(address), 0x30 + static_cast<int>(i % 2), 0x400000);
		g_version++;
		g_epoch++;
		refs.push_back(GetTexture(Tsharp(address, d.format, d.width, d.height, d.tile).w, Sampled2D));
		g_tick++; // the copy of the next round is another texture
	}
	PSM_CHECK(GetTextureStats().staging_waits >= waits);
	const auto even = ReadTexture(refs[126].texture, 4), odd = ReadTexture(refs[127].texture, 4);
	PSM_CHECK(even[0] == 0x30 && even.back() == 0x30 && odd[0] == 0x31 && odd.back() == 0x31);
}

// NPS5_PSM_STAGING_LIMIT_MB: the same level load under a limit above it: no wait for an earlier upload, the same texels.
PSM_TEST(staging_limit_raised_records_a_level_load_without_waiting) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	TextureStagingLimitForTest(1024ull << 20u);
	TextureLayoutDesc d;
	d.format = BufferFormat::k8_8_8_8UNorm;
	d.tile   = TileMode::kStandard64KB;
	d.width = d.height = 1024; // 4 MiB
	const uint64_t      base = GuestBase + 0x3400000; // 12 MiB left in the window: 3 at a time
	std::vector<TextureRef> refs;
	const auto          waits = GetTextureStats().staging_waits;
	for (uint32_t i = 0; i < 128; i++) { // 512 MiB of uploads
		const uint64_t address = base + (i % 2) * 0x400000;
		std::memset(Guest(address), 0x30 + static_cast<int>(i % 2), 0x400000);
		g_version++;
		g_epoch++;
		refs.push_back(GetTexture(Tsharp(address, d.format, d.width, d.height, d.tile).w, Sampled2D));
		g_tick++; // the copy of the next round is another texture
	}
	PSM_CHECK(GetTextureStats().staging_waits == waits);
	TextureStagingLimitForTest(0);
	const auto even = ReadTexture(refs[126].texture, 4), odd = ReadTexture(refs[127].texture, 4);
	PSM_CHECK(even[0] == 0x30 && even.back() == 0x30 && odd[0] == 0x31 && odd.back() == 0x31);
}

PSM_TEST(linear_texture) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const uint64_t address = GuestBase + 0x200000;
	for (uint32_t y = 0; y < 16; y++) {
		for (uint32_t x = 0; x < 100; x++) {
			Guest(address)[y * 256 + x] = static_cast<uint8_t>(x * 3 + y * 11); // 256-byte rows
		}
	}
	const auto t   = Tsharp(address, BufferFormat::k8UNorm, 100, 16, TileMode::kLinear);
	const auto ref = GetTexture(t.w, Sampled2D);
	PSM_CHECK(!ref.null);
	const auto texels = ReadTexture(ref.texture, 1);
	PSM_EQ(texels[5 * 100 + 7], uint8_t(7 * 3 + 5 * 11));
}

PSM_TEST(target_is_sampled_without_a_copy) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc d;
	d.address = GuestBase + 0x400000;
	d.format  = BufferFormat::k8_8_8_8UNorm;
	d.width   = 320;
	d.height  = 180;
	bool       fresh  = false;
	const auto target = AcquireTarget(d, &fresh);
	PSM_CHECK(target != nil && fresh);
	PSM_CHECK((target.usage & MTLTextureUsageRenderTarget) != 0);
	PSM_CHECK((target.usage & MTLTextureUsagePixelFormatView) == 0);
	MarkTargetWritten(d.address);
	PSM_CHECK(AcquireTarget(d, &fresh) == target && !fresh);
	const auto uploads = GetTextureStats().uploads;
	const auto t       = Tsharp(d.address, d.format, d.width, d.height, TileMode::kRenderTarget);
	const auto ref     = GetTexture(t.w, Sampled2D);
	PSM_CHECK(ref.texture == target && ref.base == target && ref.target);
	// The sRGB twin and a swizzle: views, no new texture.
	const auto srgb = GetTexture(
	    Tsharp(d.address, BufferFormat::k8_8_8_8Srgb, d.width, d.height, TileMode::kRenderTarget).w,
	    Sampled2D);
	PSM_CHECK(srgb.base == target && srgb.texture != target && srgb.texture.parentTexture == target);
	PSM_EQ(uint32_t(srgb.texture.pixelFormat), uint32_t(MTLPixelFormatRGBA8Unorm_sRGB));
	PSM_CHECK((target.usage & MTLTextureUsageShaderWrite) == 0); // lossless
	// Storage: the surface gains ShaderWrite once (a new texture, contents copied).
	ViewUse storage;
	storage.storage  = true;
	storage.identity = true;
	const auto written = GetTexture(t.w, storage).base;
	PSM_CHECK(written != target && (written.usage & MTLTextureUsageShaderWrite) != 0);
	PSM_CHECK(AcquireTarget(d, &fresh) == written && !fresh);
	// Guest memory changes do not overwrite a live target.
	g_version++;
	g_epoch++;
	PSM_CHECK(GetTexture(t.w, Sampled2D).base == written);
	PSM_EQ(GetTextureStats().uploads, uploads);
	PSM_CHECK(FindSurface(d.address) == written);
	PSM_CHECK(Submit());
}

// WidenTarget (NPS5_PSM_MFX_DIRECT): a target gains ShaderWrite once, keeps its place and is what AcquireTarget gives;
// no target there, a block format or MSAA: nil.
PSM_TEST(a_target_is_widened_once) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc d;
	d.address = GuestBase + 0x1400000;
	d.format  = BufferFormat::k16_16_16_16Float;
	d.width   = 96;
	d.height  = 54;
	PSM_CHECK(WidenTarget(d, MTLTextureUsageShaderWrite) == nil); // not a target yet
	bool       fresh  = false;
	const auto target = AcquireTarget(d, &fresh);
	PSM_CHECK(target != nil && fresh && (target.usage & MTLTextureUsageShaderWrite) == 0);
	MarkTargetWritten(d.address);
	const auto wide = WidenTarget(d, MTLTextureUsageShaderWrite);
	PSM_CHECK(wide != nil && wide != target);
	PSM_CHECK((wide.usage & MTLTextureUsageShaderWrite) != 0 && (wide.usage & MTLTextureUsageRenderTarget) != 0);
	PSM_CHECK(wide.width == 96 && wide.height == 54 && wide.pixelFormat == target.pixelFormat);
	PSM_CHECK(AcquireTarget(d, &fresh) == wide && !fresh);
	PSM_CHECK(FindSurface(d.address) == wide);
	PSM_CHECK(WidenTarget(d, MTLTextureUsageShaderWrite) == wide); // once
	SurfaceDesc m = d;
	m.address     = GuestBase + 0x1800000;
	m.samples     = 4;
	(void)AcquireTarget(m, &fresh);
	PSM_CHECK(WidenTarget(m, MTLTextureUsageShaderWrite) == nil);
	PSM_CHECK(Submit());
}

PSM_TEST(target_grows_and_keeps_its_contents) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc d;
	d.address = GuestBase + 0x800000;
	d.format  = BufferFormat::k16_16_16_16Float;
	d.width = d.height = 64;
	bool       fresh = false;
	const auto a     = AcquireTarget(d, &fresh);
	MarkTargetWritten(d.address);
	d.layers     = 4;
	const auto b = AcquireTarget(d, &fresh);
	PSM_CHECK(a != b && !fresh && b.arrayLength == 4);
	PSM_CHECK(g_ends > 0);
	// A T# of one slice of it.
	auto t = Tsharp(d.address, d.format, 64, 64, TileMode::kRenderTarget, 1,
	                Prospero::ImageType::kColor2DArray, 4);
	t.w[4] |= 2u << 16u;
	const auto one = GetTexture(t.w, Sampled2D);
	PSM_CHECK(one.base == b && one.texture.textureType == MTLTextureType2D);
	ViewUse array;
	array.dim      = ViewUse::Dim::D2Array;
	const auto two = GetTexture(t.w, array);
	PSM_CHECK(two.texture.textureType == MTLTextureType2DArray && two.texture.arrayLength == 2);
	PSM_CHECK(Submit());
}

PSM_TEST(depth_and_stencil_planes) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc d;
	d.address  = GuestBase + 0xc00000;
	d.format   = BufferFormat::k32Float;
	d.tile     = TileMode::kDepth;
	d.width    = 128;
	d.height   = 128;
	d.is_depth = true;
	const auto depth = AcquireTarget(d);
	PSM_EQ(uint32_t(depth.pixelFormat), uint32_t(MTLPixelFormatDepth32Float));
	MarkTargetWritten(d.address);
	const auto t = Tsharp(d.address, BufferFormat::k32Float, 128, 128, TileMode::kDepth);
	// XYZW of a depth plane reads (d, 0, 0, 1).
	const auto xyzw = GetTexture(t.w, Sampled2D);
	PSM_CHECK(xyzw.base == depth);
	const auto sw = xyzw.texture.swizzle;
	PSM_CHECK(sw.red == MTLTextureSwizzleRed && sw.green == MTLTextureSwizzleZero &&
	          sw.blue == MTLTextureSwizzleZero && sw.alpha == MTLTextureSwizzleOne);
	const auto r001 = GetTexture(
	    Tsharp(d.address, BufferFormat::k32Float, 128, 128, TileMode::kDepth, 1,
	           Prospero::ImageType::kColor2D, 1, 4u | (1u << 9u))
	        .w,
	    Sampled2D);
	PSM_CHECK(r001.base == depth && r001.texture != depth && r001.texture.swizzle.green == MTLTextureSwizzleZero);
	ViewUse compare;
	compare.depth_compare = true;
	PSM_CHECK(GetTexture(t.w, compare).base == depth);
	SurfaceDesc s = d;
	s.address += 0x100000;
	s.format     = BufferFormat::k8UInt;
	s.is_depth   = false;
	s.is_stencil = true;
	const auto stencil = AcquireTarget(s);
	PSM_EQ(uint32_t(stencil.pixelFormat), uint32_t(MTLPixelFormatStencil8));
	MarkTargetWritten(s.address);
	ViewUse uint_use;
	uint_use.numeric = Prospero::TextureNumericClass::Uint;
	PSM_CHECK(GetTexture(Tsharp(s.address, BufferFormat::k8UInt, 128, 128, TileMode::kDepth).w,
	                     uint_use)
	              .base == stencil);
	// A CPU-filled depth-compare texture: a real depth format, uploaded.
	const auto cpu = GetTexture(
	    Tsharp(GuestBase + 0xe00000, BufferFormat::k16UNorm, 64, 64, TileMode::kDepth).w, compare);
	PSM_EQ(uint32_t(cpu.texture.pixelFormat), uint32_t(MTLPixelFormatDepth16Unorm));
	PSM_CHECK(Submit());
}

PSM_TEST(aliased_targets) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc a;
	a.address = GuestBase + 0x1800000;
	a.format  = BufferFormat::k16_16_16_16Float;
	a.width = a.height = 128;
	SurfaceDesc big = a;
	big.width = big.height = 256;
	bool fresh = false;
	(void)AcquireTarget(a, &fresh);
	PSM_CHECK(fresh);
	MarkTargetWritten(a.address);
	(void)AcquireTarget(a, &fresh);
	PSM_CHECK(!fresh);
	// A bigger target over the same memory is drawn: the small one's contents are gone.
	(void)AcquireTarget(big, &fresh);
	MarkTargetWritten(a.address);
	(void)AcquireTarget(a, &fresh);
	PSM_CHECK(fresh);
	(void)AcquireTarget(a, &fresh);
	PSM_CHECK(!fresh);
	MarkTargetWritten(a.address);
	(void)AcquireTarget(big, &fresh); // only part of it was overwritten
	PSM_CHECK(!fresh);
	// The same image in another format of the element size: copied.
	SurfaceDesc c = a;
	c.address     = GuestBase + 0x1c00000;
	c.format      = BufferFormat::k8_8_8_8UNorm;
	SurfaceDesc e = c;
	e.format      = BufferFormat::k16_16Float;
	(void)AcquireTarget(c, &fresh);
	MarkTargetWritten(c.address);
	(void)AcquireTarget(e, &fresh);
	MarkTargetWritten(c.address);
	const auto copies = GetTextureStats().alias_copies;
	(void)AcquireTarget(c, &fresh);
	PSM_CHECK(!fresh && GetTextureStats().alias_copies == copies + 1);
	PSM_CHECK(Submit());
}

// A transient heap that moved on: a target nothing uses leaves once others were drawn over all of its memory, not while a
// part of it is its own; the others stay. Used again it starts as at first.
PSM_TEST(overwritten_targets_leave) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc a;
	a.address = GuestBase + 0x3000000;
	a.format  = BufferFormat::k8_8_8_8UNorm;
	a.width = a.height = 1024; // 4 MiB
	SurfaceDesc top = a;       // its first half
	top.height      = 512;
	top.format      = BufferFormat::k16_16Float;
	SurfaceDesc bottom = top;
	bottom.address += 0x200000;
	const auto draw = [](const SurfaceDesc& d) {
		(void)AcquireTarget(d);
		MarkTargetWritten(d.address);
	};
	const auto wait = [] {
		const auto before = GetTextureStats().dropped_targets;
		for (int frame = 0; frame < 144; frame++) {
			TextureFrameEnd();
			usleep(12000);
		}
		return GetTextureStats().dropped_targets - before;
	};
	draw(a);
	draw(top);
	PSM_CHECK(Submit());
	(void)wait(); // (those of the cases before)
	PSM_CHECK(FindSurface(a.address) != nil);
	const auto held = GetTextureStats().texture_bytes;
	PSM_EQ(wait(), uint64_t {0}); // half of it is still its own
	draw(bottom);
	PSM_CHECK(Submit());
	PSM_EQ(wait(), uint64_t {1});
	PSM_CHECK(GetTextureStats().texture_bytes < held + (2u << 20u) + 65536u - (3u << 20u));
	PSM_CHECK(FindSurface(top.address) != nil && FindSurface(bottom.address) != nil);
	bool fresh = false;
	PSM_CHECK(AcquireTarget(a, &fresh) != nil && fresh);
	MarkTargetWritten(a.address);
	PSM_CHECK(AcquireTarget(a, &fresh) != nil && !fresh);
	// The newest of all its memory: it stays, and the two halves are nobody's now.
	PSM_CHECK(Submit());
	PSM_EQ(wait(), uint64_t {2});
	PSM_CHECK(AcquireTarget(a, &fresh) != nil && !fresh);
	PSM_CHECK(Submit());
}

// NPS5_PSM_TARGET_REWRITTEN: a target nothing uses leaves once a CPU store has reached EVERY page of its memory after it went
// idle; one store into half of it is not enough; off, nothing leaves by this rule.
PSM_TEST(rewritten_targets_leave) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc a;
	a.address = GuestBase + 0x3800000;
	a.format  = BufferFormat::k8_8_8_8UNorm;
	a.width = a.height = 1024; // 4 MiB
	SurfaceDesc b = a;
	b.address += 0x400000;
	const auto draw = [](const SurfaceDesc& d) {
		(void)AcquireTarget(d);
		MarkTargetWritten(d.address);
	};
	const auto wait = [] {
		const auto before = GetTextureStats().dropped_rewritten;
		for (int frame = 0; frame < 160; frame++) {
			TextureFrameEnd();
			usleep(12000);
		}
		return GetTextureStats().dropped_rewritten - before;
	};
	draw(a);
	draw(b);
	PSM_CHECK(Submit());
	TextureTargetRewrittenForTest(false);
	(void)wait();
	Memory::StoreTo(a.address, 4u << 20u);
	Memory::StoreTo(b.address, 2u << 20u);
	PSM_EQ(wait(), uint64_t {0}); // off: no change
	TextureTargetRewrittenForTest(true);
	draw(a); // used again: its memory is its own, the snapshot starts over
	draw(b);
	PSM_CHECK(Submit());
	(void)wait(); // idle: the page counters are taken
	Memory::StoreTo(a.address, 4u << 20u); // every page
	Memory::StoreTo(b.address, 2u << 20u); // half of the pages
	PSM_EQ(wait(), uint64_t {1});
	PSM_CHECK(FindSurface(a.address) == nil && FindSurface(b.address) != nil);
	bool fresh = false;
	PSM_CHECK(AcquireTarget(a, &fresh) != nil && fresh); // its next use is like its first
	TextureTargetRewrittenForTest(false);
	PSM_CHECK(Submit());
}

// NPS5_PSM_TARGET_KEEP_PARTIAL: a target the GPU drew, quiet for a few frames, then a store into HALF of its pages. Off (the
// control): all of it is read from guest memory, the stale bytes replace what the GPU drew. On: it keeps the GPU's
// texels; a store that reaches EVERY page makes guest memory the image again, as before.
PSM_TEST(a_partly_stored_target_keeps_the_gpus_texels) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const auto run = [](uint64_t address, bool on, uint64_t stored) {
		TextureKeepPartialForTest(on);
		SurfaceDesc d;
		d.address = address;
		d.format  = BufferFormat::k8_8_8_8UNorm;
		d.width = d.height = 512; // 1 MiB, 64 pages
		const auto target = AcquireTarget(d);
		auto*      pass   = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture     = target;
		pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
		pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		pass.colorAttachments[0].clearColor  = MTLClearColorMake(1.0, 1.0, 1.0, 1.0);
		[[CommandBuffer() renderCommandEncoderWithDescriptor:pass] endEncoding];
		MarkTargetWritten(d.address);
		PSM_CHECK(Submit());
		std::memset(Guest(d.address), 0x40, 0x100000); // what guest memory holds: never the GPU's picture
		for (int i = 0; i < 6; i++) TextureFrameEnd();  // quiet: guest bytes count again
		Memory::StoreTo(d.address, stored);
		g_version++;
		g_epoch++;
		const auto uploads = GetTextureStats().uploads;
		const auto kept    = GetTextureStats().kept_partial;
		PSM_CHECK(AcquireTarget(d) == target);
		PSM_CHECK(Submit());
		const auto texels = ReadTexture(target, 4);
		TextureKeepPartialForTest(false);
		return std::tuple<uint64_t, uint64_t, int>(GetTextureStats().uploads - uploads, GetTextureStats().kept_partial - kept, texels[0]);
	};
	// off, half stored: read from memory (today)
	PSM_CHECK(run(GuestBase + 0x5c00000, false, 0x80000) == std::make_tuple(uint64_t {1}, uint64_t {0}, 0x40));
	// on, half stored: kept
	PSM_CHECK(run(GuestBase + 0x5d00000, true, 0x80000) == std::make_tuple(uint64_t {0}, uint64_t {1}, 0xff));
	// on, every page stored: read from memory
	PSM_CHECK(run(GuestBase + 0x5e00000, true, 0x100000) == std::make_tuple(uint64_t {1}, uint64_t {0}, 0x40));
}

// NPS5_PSM_GROW_KEEPS_WRITTEN: one layer of an array is drawn, then the image is asked for with two layers (a cube whose
// first face was drawn, bound as a cube). Guest memory holds other bytes: the GPU's picture never went there. Off (the
// control): once the image has been quiet for a few frames all of it is read from memory and the drawn layer is lost.
// On: the drawn layer stays, the new layer is memory's, and nothing is read again later.
PSM_TEST(a_grown_target_keeps_what_the_gpu_drew) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	Memory::g_version_by_range = true;
	const auto run = [](uint64_t address, bool on) {
		TextureGrowKeepsForTest(on);
		SurfaceDesc d;
		d.address = address;
		d.format  = BufferFormat::k8_8_8_8UNorm;
		d.width = d.height = 128; // 64 KiB a layer
		std::memset(Guest(d.address), 0x40, 0x40000);
		const auto target = AcquireTarget(d);
		auto*      pass   = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture     = target;
		pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
		pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		pass.colorAttachments[0].clearColor  = MTLClearColorMake(1.0, 1.0, 1.0, 1.0);
		[[CommandBuffer() renderCommandEncoderWithDescriptor:pass] endEncoding];
		MarkTargetWritten(d.address);
		const auto grown_before = GetTextureStats().grown_kept;
		d.layers = 2;
		bool       fresh = true;
		const auto two   = AcquireTarget(d, &fresh);
		PSM_CHECK(two != nil && two != target && !fresh && two.arrayLength == 2);
		PSM_CHECK(Submit());
		for (int i = 0; i < 6; i++) TextureFrameEnd(); // quiet
		g_epoch++;                                      // (a store somewhere else)
		const auto uploads = GetTextureStats().uploads;
		const auto again   = AcquireTarget(d);
		PSM_CHECK(again == two);
		PSM_CHECK(Submit());
		const int layer0 = ReadTexture(again, 4, 0)[0], layer1 = ReadTexture(again, 4, 1)[0];
		TextureGrowKeepsForTest(false);
		return std::make_tuple(GetTextureStats().grown_kept - grown_before, GetTextureStats().uploads - uploads, layer0, layer1);
	};
	// off: read from memory later, all of it: the drawn layer is gone
	PSM_CHECK(run(GuestBase + 0x5c80000, false) == std::make_tuple(uint64_t {0}, uint64_t {1}, 0x40, 0x40));
	// on: the drawn layer stays, the new one is memory's, nothing is read again
	PSM_CHECK(run(GuestBase + 0x5d80000, true) == std::make_tuple(uint64_t {1}, uint64_t {0}, 0xff, 0x40));
	Memory::g_version_by_range = false;
}

// NPS5_PSM_TARGET_REACHED: a transient heap put another image ACROSS an idle target (over a part of it and on past its end):
// with the word the idle one leaves although not all of its memory was drawn over, and its next use is like its first.
// Negative controls: off, nothing leaves; an image drawn INSIDE a target (a smaller one at its address) does not take it;
// the newer image itself stays; a target that is still used stays.
PSM_TEST(reached_targets_leave) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc a;
	a.address = GuestBase + 0x4800000;
	a.format  = BufferFormat::k8_8_8_8UNorm;
	a.width = a.height = 1024; // 4 MiB
	SurfaceDesc across = a;    // from its middle to 2 MiB past its end
	across.address += 0x200000;
	SurfaceDesc inner = a; // inside `kept`
	SurfaceDesc kept  = a;
	kept.address      = GuestBase + 0x5000000;
	inner.address     = kept.address;
	inner.height      = 512;
	inner.format      = BufferFormat::k16_16Float;
	SurfaceDesc used = a; // reached, but used every frame
	used.address     = GuestBase + 0x5800000;
	SurfaceDesc over = across;
	over.address     = used.address + 0x200000;
	const auto draw = [](const SurfaceDesc& d) {
		(void)AcquireTarget(d);
		MarkTargetWritten(d.address);
	};
	const auto wait = [&](bool touch) {
		const auto before = GetTextureStats().dropped_targets;
		for (int frame = 0; frame < 144; frame++) {
			if (touch) {
				(void)AcquireTarget(used);
			}
			TextureFrameEnd();
			usleep(12000);
		}
		return GetTextureStats().dropped_targets - before;
	};
	draw(a);
	draw(kept);
	draw(used);
	draw(across);
	draw(inner);
	draw(over);
	PSM_CHECK(Submit());
	TextureTargetReachedForTest(false);
	const auto reached = GetTextureStats().dropped_reached;
	(void)wait(true); // (those of the cases before)
	PSM_EQ(wait(true), uint64_t {0}); // off: half of `a` is still its own, it stays
	PSM_CHECK(FindSurface(a.address) != nil);
	TextureTargetReachedForTest(true);
	PSM_EQ(wait(true), uint64_t {1}); // `a` only
	PSM_EQ(GetTextureStats().dropped_reached - reached, uint64_t {1});
	PSM_CHECK(FindSurface(a.address) == nil);
	PSM_CHECK(FindSurface(across.address) != nil && FindSurface(kept.address) != nil && FindSurface(used.address) != nil);
	bool fresh = true;
	PSM_CHECK(AcquireTarget(kept, &fresh) != nil && !fresh); // its texels are still its own
	PSM_CHECK(AcquireTarget(used, &fresh) != nil && !fresh);
	PSM_CHECK(AcquireTarget(a, &fresh) != nil && fresh); // its next use is like its first
	MarkTargetWritten(a.address);
	PSM_CHECK(AcquireTarget(a, &fresh) != nil && !fresh);
	// `a` is now the newest over that memory: `across` is the one reached from outside. `used`, no longer touched, leaves too.
	PSM_CHECK(Submit());
	PSM_EQ(wait(false), uint64_t {2});
	PSM_CHECK(FindSurface(a.address) != nil && FindSurface(used.address) == nil);
	TextureTargetReachedForTest(false);
	PSM_CHECK(Submit());
}

// NPS5_PSM_TARGET_IDLE_FRAMES: a dead target (all of its memory drawn over by newer ones) leaves by frames, not by time:
// after 8 unused frames with no wait at all. Negative controls: off, nothing leaves in 64 frames without time passing; at 4
// frames it is still there; a target that is used each frame stays; one that is not dead stays. What left counts when it is
// drawn again or asked for by a T# again (the in-game proof counters).
PSM_TEST(dead_targets_leave_after_frames) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc a;
	a.address = GuestBase + 0x4000000;
	a.format  = BufferFormat::k8_8_8_8UNorm;
	a.width = a.height = 512; // 1 MiB
	SurfaceDesc cover = a;    // over all of it and more
	cover.width = cover.height = 1024;
	SurfaceDesc b = a; // dead too, but used every frame
	b.address     = GuestBase + 0x4400000;
	SurfaceDesc cover_b = cover;
	cover_b.address     = b.address;
	SurfaceDesc alive = a; // nothing over it
	alive.address     = GuestBase + 0x5400000;
	const auto draw = [](const SurfaceDesc& d) {
		(void)AcquireTarget(d);
		MarkTargetWritten(d.address);
	};
	const auto frames = [&](int n) {
		const auto before = GetTextureStats().dropped_targets;
		for (int frame = 0; frame < n; frame++) {
			(void)AcquireTarget(b);
			TextureFrameEnd();
		}
		return GetTextureStats().dropped_targets - before;
	};
	for (int i = 0; i < 160; i++) { // (those of the cases before leave by time)
		TextureFrameEnd();
		usleep(12000);
	}
	draw(a);
	draw(b);
	draw(alive);
	draw(cover);
	draw(cover_b);
	PSM_CHECK(Submit());
	const auto held = GetTextureStats().texture_bytes;
	PSM_EQ(frames(64), uint64_t {0}); // off: no time has passed, nothing leaves
	PSM_CHECK(GetTextureStats().texture_bytes == held);
	draw(a); // (its use is now)
	draw(cover);
	TextureTargetIdleFramesForTest(8);
	PSM_EQ(frames(4), uint64_t {0});
	PSM_EQ(frames(12), uint64_t {1}); // `a` only: `b` is used, `alive` and the covers are not dead
	PSM_CHECK(GetTextureStats().texture_bytes + (1u << 20u) <= held);
	bool fresh = false;
	PSM_CHECK(AcquireTarget(alive, &fresh) != nil && !fresh);
	PSM_CHECK(AcquireTarget(b, &fresh) != nil); // (ResolveAlias: fresh, as without the word)
	PSM_CHECK(AcquireTarget(cover, &fresh) != nil && !fresh);
	// what left is counted when it comes back: asked for by a T#, then drawn
	const auto before = GetTextureStats();
	ViewUse    sampled;
	sampled.identity = true;
	const auto t     = Tsharp(a.address, a.format, a.width, a.height, TileMode::kRenderTarget);
	(void)GetTexture(t.w, sampled);
	PSM_EQ(GetTextureStats().drop_sampled[0] - before.drop_sampled[0], uint64_t {1});
	(void)GetTexture(t.w, sampled);
	PSM_EQ(GetTextureStats().drop_sampled[0] - before.drop_sampled[0], uint64_t {1}); // once
	draw(a); // (asked for already: not counted as drawn again)
	PSM_EQ(GetTextureStats().drop_redrawn[0] - before.drop_redrawn[0], uint64_t {0});
	draw(cover);
	PSM_EQ(frames(16), uint64_t {1}); // `a` again
	PSM_CHECK(AcquireTarget(a, &fresh) != nil && fresh);
	PSM_EQ(GetTextureStats().drop_redrawn[0] - before.drop_redrawn[0], uint64_t {1});
	TextureTargetIdleFramesForTest(0);
	PSM_CHECK(Submit());
}

// Transient memory: each frame a compute pass writes it as R32F, reads it, then it is an RG11B10F
// target that is sampled. Each reader gets the newest writer's texture, frame after frame.
PSM_TEST(transient_memory_in_two_formats) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc d;
	d.address = GuestBase + 0x2800000;
	d.format  = BufferFormat::k11_11_10Float;
	d.width   = 192;
	d.height  = 108;
	const auto r32 = Tsharp(d.address, BufferFormat::k32Float, d.width, d.height, TileMode::kRenderTarget);
	const auto rg  = Tsharp(d.address, d.format, d.width, d.height, TileMode::kRenderTarget);
	ViewUse storage;
	storage.storage = storage.identity = true;
	for (int frame = 0; frame < 4; frame++) {
		const auto written = GetTexture(r32.w, storage);
		PSM_EQ(uint32_t(written.base.pixelFormat), uint32_t(MTLPixelFormatR32Float));
		PSM_CHECK(GetTexture(r32.w, Sampled2D).base == written.base);
		const auto target = AcquireTarget(d);
		MarkTargetWritten(d.address);
		PSM_EQ(uint32_t(target.pixelFormat), uint32_t(MTLPixelFormatRG11B10Float));
		PSM_CHECK((target.usage & (MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView)) == 0);
		PSM_CHECK(GetTexture(rg.w, Sampled2D).base == target);
		TextureFrameEnd();
	}
	PSM_CHECK(Submit());
}

// A compute clear fills a target's memory before the target was ever used: it starts from those bytes.
PSM_TEST(memory_fill_before_the_first_use) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc d;
	d.address = GuestBase + 0x3000000;
	d.format  = BufferFormat::k8_8_8_8UNorm;
	d.width = d.height = 128; // one 64 KiB block
	std::memset(Guest(d.address), 0x40, 0x10000);
	g_gpu_write = g_tick;
	NoteMemoryWritten(d.address, 0x8000);    // part of it
	NoteMemoryWritten(GuestBase, GuestSize); // a whole heap
	SurfaceDesc other = d;
	other.address     = GuestBase + 0x3010000;
	bool fresh        = false;
	(void)AcquireTarget(other, &fresh); // not filled
	PSM_CHECK(fresh);
	NoteMemoryWritten(d.address, 0x10000);
	const auto target = AcquireTarget(d, &fresh);
	PSM_CHECK(!fresh);
	const auto texels = ReadTexture(target, 4);
	PSM_EQ(texels[0], 0x40);
	PSM_EQ(texels.back(), 0x40);
	// Filled, then drawn to as another image: those bytes are not what the memory holds any more.
	SurfaceDesc image = d;
	image.address     = GuestBase + 0x3020000;
	NoteMemoryWritten(image.address, 0x10000);
	SurfaceDesc cover = image;
	cover.format      = BufferFormat::k16_16_16_16Float;
	(void)AcquireTarget(cover, &fresh);
	MarkTargetWritten(cover.address);
	(void)AcquireTarget(image, &fresh);
	PSM_CHECK(fresh);
	// Unmapped: forgotten.
	SurfaceDesc gone = d;
	gone.address     = GuestBase + 0x3040000;
	NoteMemoryWritten(gone.address, 0x10000);
	TextureUnmap(gone.address, 0x10000);
	(void)AcquireTarget(gone, &fresh);
	PSM_CHECK(fresh);
	g_gpu_write = 0;
	PSM_CHECK(Submit());
}

// Bytes recorded work writes: a binder's lookup orders them (it may commit), a pass being begun does not.
PSM_TEST(uploads_of_gpu_written_bytes_are_ordered) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const auto a = Tsharp(GuestBase + 0x3100000, BufferFormat::k8_8_8_8UNorm, 64, 64, TileMode::kLinear);
	const auto b = Tsharp(GuestBase + 0x3110000, BufferFormat::k8_8_8_8UNorm, 64, 64, TileMode::kLinear);
	std::memset(Guest(GuestBase + 0x3100000), 0x22, 0x20000);
	g_gpu_write     = g_tick;
	const auto from = Memory::g_ordered;
	(void)GetTexture(a.w, Sampled2D);
	PSM_EQ(Memory::g_ordered, from + 1);
	Memory::g_waits = true; // it waited: an ordinary upload
	const auto t = GetTexture(b.w, Sampled2D);
	PSM_EQ(Memory::g_ordered, from + 2);
	PSM_EQ(ReadTexture(t.base, 4)[0], 0x22);
	Memory::g_waits = false;
	g_gpu_write     = g_tick;
	SurfaceDesc d;
	d.address = GuestBase + 0x3120000;
	d.format  = BufferFormat::k8_8_8_8UNorm;
	d.width = d.height = 128;
	NoteMemoryWritten(d.address, 0x10000);
	bool fresh = true;
	(void)AcquireTarget(d, &fresh);
	PSM_CHECK(!fresh);
	PSM_EQ(Memory::g_ordered, from + 2);
	g_gpu_write = 0;
	PSM_CHECK(Submit());
}

PSM_TEST(memory_clear_over_a_target) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc d;
	d.address = GuestBase + 0x2c00000;
	d.format  = BufferFormat::k8_8_8_8UNorm;
	d.width = d.height = 128; // one 64 KiB block
	const auto target = AcquireTarget(d);
	auto*      pass   = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture     = target;
	pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	pass.colorAttachments[0].clearColor  = MTLClearColorMake(1.0, 1.0, 1.0, 1.0);
	[[CommandBuffer() renderCommandEncoderWithDescriptor:pass] endEncoding];
	MarkTargetWritten(d.address);
	std::memset(Guest(d.address), 0x40, 0x10000);
	g_gpu_write = g_tick; // "a dispatch wrote it in this tick"
	// Part of it, or a whole heap: the target stays.
	NoteMemoryWritten(d.address, 0x8000);
	NoteMemoryWritten(GuestBase, GuestSize);
	const auto uploads = GetTextureStats().uploads;
	PSM_CHECK(AcquireTarget(d) == target && GetTextureStats().uploads == uploads);
	NoteMemoryWritten(d.address, 0x10000);
	bool fresh = true;
	PSM_CHECK(AcquireTarget(d, &fresh) == target && !fresh);
	PSM_EQ(GetTextureStats().uploads, uploads + 1);
	const auto texels = ReadTexture(target, 4);
	g_gpu_write       = 0;
	PSM_EQ(texels[0], 0x40);
	PSM_EQ(texels.back(), 0x40);
}

// NPS5_PSM_PROVEN_FILL_TAKES_IMAGES=1 (rayflick 12-13, old InvalidateMemoryFromGPU): a proven fill much larger than an image, wholly over it, is its newest
// bytes (the cover rule alone keeps it: the fill is far bigger than the image). Off: kept as before.
PSM_TEST(a_proven_fill_over_a_small_image_is_its_memory) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc d;
	d.address = GuestBase + 0x2c40000;
	d.format  = BufferFormat::k8_8_8_8UNorm;
	d.width = d.height = 128; // one 64 KiB block
	const auto target = AcquireTarget(d);
	auto*      pass   = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture     = target;
	pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	pass.colorAttachments[0].clearColor  = MTLClearColorMake(1.0, 1.0, 1.0, 1.0);
	[[CommandBuffer() renderCommandEncoderWithDescriptor:pass] endEncoding];
	MarkTargetWritten(d.address);
	// A 1 MiB zero fill from 256 KiB below the image: far more than the image's own size.
	std::memset(Guest(d.address - 0x40000), 0, 0x100000);
	g_gpu_write = g_tick;
	NoteMemoryWritten(d.address - 0x40000, 0x100000);
	const auto uploads = GetTextureStats().uploads;
	PSM_EQ(NoteProvenFill(d.address - 0x40000, 0x100000), 0u); // off: nothing
	PSM_CHECK(AcquireTarget(d) == target && GetTextureStats().uploads == uploads);
	setenv("NPS5_PSM_PROVEN_FILL_TAKES_IMAGES", "1", 1);
	PSM_EQ(NoteProvenFill(d.address - 0x40000, 0x100000), 0u); // written in this frame: kept (may come after the fill)
	TextureFrameEnd();
	const auto uploads_next = GetTextureStats().uploads;
	PSM_EQ(NoteProvenFill(d.address + 0x1000, 0x100000), 0u); // not wholly inside: kept
	PSM_EQ(NoteProvenFill(d.address - 0x40000, 0x100000), 1u);
	bool fresh = true;
	PSM_CHECK(AcquireTarget(d, &fresh) == target && !fresh);
	PSM_EQ(GetTextureStats().uploads, uploads_next + 1);
	const auto texels = ReadTexture(target, 4);
	g_gpu_write       = 0;
	PSM_EQ(texels[0], 0x00);
	PSM_EQ(texels.back(), 0x00);
	// =2: no read of memory at all; the next use clears it with the fill's word, in encoding order.
	MarkTargetWritten(d.address);
	TextureFrameEnd();
	setenv("NPS5_PSM_PROVEN_FILL_TAKES_IMAGES", "2", 1);
	const auto uploads_2 = GetTextureStats().uploads;
	const auto clears_2  = g_word_clears;
	PSM_EQ(NoteProvenFill(d.address - 0x40000, 0x100000, 0u), 1u);
	PSM_CHECK(AcquireTarget(d) == target);
	PSM_EQ(g_word_clears, clears_2 + 1u);
	PSM_EQ(GetTextureStats().uploads, uploads_2);
	PSM_CHECK(AcquireTarget(d) == target); // once
	PSM_EQ(g_word_clears, clears_2 + 1u);
	unsetenv("NPS5_PSM_PROVEN_FILL_TAKES_IMAGES");
}

PSM_TEST(a_smaller_texture_over_a_target_mirrors_it) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	SurfaceDesc d;
	d.address = GuestBase + 0x2400000;
	d.format  = BufferFormat::k8_8_8_8UNorm;
	d.width   = 320;
	d.height  = 180;
	const auto target = AcquireTarget(d);
	auto*      pass   = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture     = target;
	pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	pass.colorAttachments[0].clearColor  = MTLClearColorMake(1.0, 0.0, 1.0, 0.0);
	[[CommandBuffer() renderCommandEncoderWithDescriptor:pass] endEncoding];
	MarkTargetWritten(d.address);
	// 300 x 100 of the same 384-texel rows of blocks.
	const auto t   = Tsharp(d.address, d.format, 300, 100, TileMode::kRenderTarget);
	const auto ref = GetTexture(t.w, Sampled2D);
	PSM_CHECK(ref.texture != nil && ref.base != target && ref.texture.width == 300);
	const auto copies = GetTextureStats().alias_copies;
	(void)GetTexture(t.w, Sampled2D);
	PSM_EQ(GetTextureStats().alias_copies, copies); // once per target write
	const auto texels = ReadTexture(ref.texture, 4);
	PSM_CHECK(texels[0] == 255 && texels[1] == 0 && texels[2] == 255 && texels[3] == 0);
	PSM_CHECK(texels[(99 * 300 + 299) * 4] == 255);
}

PSM_TEST(null_textures) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const Words zero;
	for (const auto dim: {ViewUse::Dim::D2, ViewUse::Dim::D2Array, ViewUse::Dim::D3, ViewUse::Dim::D2Ms}) {
		for (const bool depth: {false, true}) {
			for (const bool storage: {false, true}) {
				if ((depth && (storage || dim == ViewUse::Dim::D3)) ||
				    (storage && dim == ViewUse::Dim::D2Ms)) {
					continue;
				}
				ViewUse use;
				use.dim           = dim;
				use.depth_compare = depth;
				use.storage       = storage;
				const auto ref    = GetTexture(zero.w, use);
				PSM_CHECK(ref.null && ref.texture != nil && ref.resource_id != 0);
			}
		}
	}
	// An address nothing is mapped at.
	const auto far = GetTexture(
	    Tsharp(0x7000000000ull, BufferFormat::k8UNorm, 4, 4, TileMode::kLinear).w, Sampled2D);
	PSM_CHECK(far.null);
}

PSM_TEST(storage_image_mips) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const auto t = Tsharp(GuestBase + 0x1000000, BufferFormat::k16_16_16_16Float, 128, 128,
	                      TileMode::kRenderTarget, 4);
	ViewUse use;
	use.storage = use.identity = true;
	for (uint8_t mip = 0; mip < 4; mip++) {
		use.mip        = mip;
		const auto ref = GetTexture(t.w, use);
		PSM_CHECK(!ref.null && ref.texture.width == (128u >> mip) && ref.texture.mipmapLevelCount == 1);
		PSM_CHECK((ref.base.usage & MTLTextureUsageShaderWrite) != 0);
	}
	const auto sampled = GetTexture(t.w, Sampled2D);
	PSM_CHECK(sampled.target && sampled.texture.mipmapLevelCount == 4);
	PSM_CHECK(Submit());
}

PSM_TEST(image_atomics) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const auto library = PsmTest::Library(
	    @"#include <metal_stdlib>\nusing namespace metal;\n"
	     "kernel void k(texture2d<uint, access::read_write> t [[texture(0)]], uint2 p "
	     "[[thread_position_in_grid]]) { t.atomic_fetch_add(uint2(0), uint4(1u)); }");
	const auto pipeline =
	    [PsmTest::Device() newComputePipelineStateWithFunction:[library newFunctionWithName:@"k"] error:nil];
	PSM_CHECK(pipeline != nil);
	ViewUse use;
	use.storage = use.atomic = use.identity = true;
	use.numeric    = Prospero::TextureNumericClass::Uint;
	uint64_t base  = GuestBase + 0x3000000;
	for (const auto format: {BufferFormat::k32UInt, BufferFormat::k32SInt}) {
		std::memset(Guest(base), 0, 0x10000);
		g_version++;
		g_epoch++;
		const auto ref = GetTexture(Tsharp(base, format, 16, 16, TileMode::kRenderTarget).w, use);
		PSM_CHECK(!ref.null); // (the device's texture.usage does not report ShaderAtomic)
		[g_blit endEncoding];
		g_blit       = nil;
		const auto e = [CommandBuffer() computeCommandEncoder];
		[e setComputePipelineState:pipeline];
		[e setTexture:ref.texture atIndex:0];
		[e dispatchThreads:MTLSizeMake(10, 10, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
		[e endEncoding];
		const auto texels = ReadTexture(ref.base, 4);
		PSM_EQ(texels[0], uint8_t(100));
		base += 0x10000;
	}
	const Words zero;
	PSM_CHECK(GetTexture(zero.w, use).texture != nil);
}

PSM_TEST(unmap_forgets) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	const uint64_t address = GuestBase + 0x1400000;
	const auto     t       = Tsharp(address, BufferFormat::k8_8_8_8UNorm, 64, 64, TileMode::kStandard64KB);
	const auto     a       = GetTexture(t.w, Sampled2D).version;
	TextureUnmap(address, 0x10000);
	const auto b = GetTexture(t.w, Sampled2D).version;
	PSM_CHECK(a != b);
	PSM_CHECK(Submit());
}

PSM_TEST(samplers) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Init();
	// Trilinear, wrap, 8x anisotropy, lod 0..15.
	uint32_t s[4] = {3u << 9u, 0xf00u << 12u, (3u << 20u) | (3u << 22u) | (2u << 26u), 0};
	const auto a = GetSampler(s);
	PSM_CHECK(a != nil && GetSampler(s) == a);
	s[0] |= 4u << 12u; // compare GREATER
	const auto b = GetSampler(s);
	PSM_CHECK(b != nil && b != a);
	for (uint32_t clamp = 0; clamp < 8; clamp++) {
		for (uint32_t border = 0; border < 4; border++) {
			uint32_t c[4] = {clamp | (clamp << 3u) | (clamp << 6u), 0, 0, border << 30u};
			PSM_CHECK(GetSampler(c) != nil);
			// By id, with and without NPS5_PSM_QUICK_BIND (run.sh runs the test with neither).
			for (int again = 0; again < 2; again++) {
				PSM_EQ(GetSamplerId(c)._impl, GetSampler(c).gpuResourceID._impl);
				PSM_EQ(GetSamplerId(c, true)._impl, GetSampler(c, true).gpuResourceID._impl);
				PSM_EQ(GetSamplerId(s)._impl, b.gpuResourceID._impl);
			}
		}
	}
	uint32_t unnormalized[4] = {1u << 15u, 0, 0, 0};
	PSM_CHECK(GetSampler(unnormalized) != nil);
	uint32_t minimum[4] = {1u << 29u, 0, (1u << 20u) | (1u << 22u), 0};
	PSM_CHECK(GetSampler(minimum) != nil);
}

PSM_TEST(first_use_zero_precedes_writes_and_growth_copies) {
	if (PsmTest::Device() == nil) return;
	Init();
	TextureFirstUseForTest(true, false);
	SurfaceDesc d;
	d.address = GuestBase + 0x5a00000;
	d.width = d.height = 64;
	d.format = BufferFormat::k8_8_8_8UNorm;
	d.levels = 2;
	bool fresh = false;
	const auto first = AcquireTarget(d, &fresh);
	PSM_CHECK(fresh && first != nil);
	PSM_CHECK(ReadTexture(first, 4, 0, 1) == std::vector<uint8_t>(32 * 32 * 4, 0));
	auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
	auto* color = pass.colorAttachments[0];
	color.texture = first;
	color.loadAction = MTLLoadActionClear;
	color.storeAction = MTLStoreActionStore;
	color.clearColor = MTLClearColorMake(1, 1, 1, 1);
	[[CommandBuffer() renderCommandEncoderWithDescriptor:pass] endEncoding];
	MarkTargetWritten(d.address);
	d.layers = 3;
	const auto grown = AcquireTarget(d, &fresh);
	PSM_CHECK(!fresh && grown != first);
	PSM_CHECK(ReadTexture(grown, 4) == std::vector<uint8_t>(64 * 64 * 4, 255));
	PSM_CHECK(ReadTexture(grown, 4, 2, 1) == std::vector<uint8_t>(32 * 32 * 4, 0));
	PSM_CHECK(AcquireTarget(d, &fresh) == grown && !fresh);
	PSM_CHECK(ReadTexture(grown, 4) == std::vector<uint8_t>(64 * 64 * 4, 255));
	// A storage image has a guest upload on the same upload command buffer as its clear.
	const uint64_t address = GuestBase + 0x5b00000;
	std::memset(Guest(address), 0x5b, 65536);
	ViewUse use;
	use.storage = use.identity = true;
	const auto image = GetTexture(Tsharp(address, d.format, 128, 128, TileMode::kRenderTarget).w, use);
	PSM_CHECK(ReadTexture(image.base, 4) == std::vector<uint8_t>(65536, 0x5b));
	TextureFirstUseForTest(false, false);
}

PSM_TEST(first_use_short_array_plan) {
	for (auto tile: {TileMode::kStandard64KB, TileMode::kLinear}) {
		TextureLayoutDesc d;
		d.format = BufferFormat::k8_8_8_8UNorm;
		d.width = d.height = 128;
		d.layers = 2;
		d.tile = tile;
		DetilePlan plan, missing;
		PSM_CHECK(BuildDetilePlan(d, plan));
		PSM_EQ(plan.guest_bytes, 131072u);
		PSM_EQ(FirstUse::SplitMissing(plan.regions, missing.regions, 65536), 65536u);
		PSM_CHECK(plan.regions.size() == 1 && plan.regions.front().slice == 0);
		PSM_CHECK(missing.regions.size() == 1 && missing.regions.front().slice == 1 &&
		          missing.regions.front().linear_offset == 0);
	}
}

PSM_TEST(first_use_short_array_keeps_the_mapped_slice) {
	if (PsmTest::Device() == nil) return;
	Init();
	const uint64_t address = GuestBase + GuestSize - 65536;
	std::memset(Guest(address), 0x37, 65536);
	const auto t = Tsharp(address, BufferFormat::k8_8_8_8UNorm, 128, 128, TileMode::kStandard64KB,
	                      1, Prospero::ImageType::kColor2DArray, 2);
	ViewUse array;
	array.dim = ViewUse::Dim::D2Array;
	g_poison_uploads = true;
	for (bool on : {false, true}) {
		TextureFirstUseForTest(false, on);
		for (bool inline_upload : {false, true}) {
			TextureUnmap(address, 65536);
			g_gpu_write = inline_upload ? g_tick : 0;
			const auto ref = GetTexture(t.w, array);
			PSM_CHECK(!ref.null && ref.base.arrayLength == 2);
			PSM_CHECK(ReadTexture(ref.base, 4) == std::vector<uint8_t>(65536, 0x37));
			PSM_CHECK(ReadTexture(ref.base, 4, 1) == std::vector<uint8_t>(65536, on ? 0 : 0xcd));
		}
	}
	g_gpu_write = 0;
	g_poison_uploads = false;
	TextureFirstUseForTest(false, false);
}

PSM_TEST_MAIN()
