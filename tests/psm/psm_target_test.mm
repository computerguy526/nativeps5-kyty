// psm_target / psm_pass: registers -> PassInfo, fast clears, pass merging and load actions, with the
// device and texture packages stubbed here (real Metal textures and encoders).
// psm-src: src/graphics/psm/psm_target.mm
// psm-src: src/graphics/psm/psm_pass.mm
// psm-src: src/graphics/psm/psm_format.cpp
// psm-src: src/graphics/guest_gpu/gpu_format.cpp
// psm-src: src/common/flightRec.cpp
#include "psm_test.h"

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_metarules.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_seen.h"
#include "graphics/psm/psm_target.h"
#include "graphics/psm/psm_target_internal.h"

#include <map>
#include <string>

// --- stubs ---------------------------------------------------------------------------------------

namespace Libs::Graphics {
// Fixed metadata sizes: 64 KiB a slice.
bool TileGetDccSize(uint32_t, uint32_t, uint32_t slices, uint32_t, uint32_t, Prospero::TileMode,
                    TileSizeAlign& size, uint32_t, TileSizeOffset*) {
	size = {0x10000u * slices, 4096};
	return true;
}
bool TileGetCmaskSize(uint32_t, uint32_t, uint32_t slices, TileSizeAlign& size) {
	size = {0x10000u * slices, 4096};
	return true;
}
bool TileGetDepthSize(uint32_t, uint32_t, uint32_t, Prospero::DepthFormat, Prospero::StencilFormat,
                      bool, TileSizeAlign& stencil, TileSizeAlign& htile, TileSizeAlign& depth,
                      uint32_t) {
	stencil = {0x10000, 0x10000};
	htile   = {0x8000, 0x8000};
	depth   = {0x10000, 0x10000};
	return true;
}
} // namespace Libs::Graphics

namespace Libs::Graphics::Psm {
bool DumpBusy() {
	return false;
}
namespace {
id<MTLCommandBuffer>               g_cb;
id<MTLRenderCommandEncoder>        g_encoder;
id<MTLBlitCommandEncoder>          g_blit;
MTLRenderPassDescriptor*           g_last_pass;
std::map<uint64_t, id<MTLTexture>> g_textures;
std::map<uint64_t, int>            g_written;
int                                g_begins = 0, g_ends = 0;
bool                               g_next_fresh = false;
} // namespace

void Unsupported(const char*) {}
namespace Sync {
bool g_held = false; // dispatches held for the open pass
void AskVertexWait() noexcept {}
void NoteImage(const void*, bool) {}
void NeedsPassEnd() noexcept {}
uint32_t HoldAcross() noexcept {
	return 0;
}
bool HeldClearOf(const void*, uint64_t, uint64_t) noexcept {
	return false;
}
void NoteHeldAcross() noexcept {}
bool HoldsDispatches() noexcept {
	return g_held;
}
bool FillOwn(uint64_t, uint64_t, uint32_t) {
	return true;
}
} // namespace Sync
namespace Memory {
uint32_t g_guest_word = 0xffffffffu; // what every guest dword reads as
bool     Read(uint64_t, void* out, uint64_t size) {
	std::memcpy(out, &g_guest_word, size);
	return true;
}
} // namespace Memory
Counters& GetCounters() noexcept {
	static Counters counters;
	return counters;
}
id<MTLDevice> Device() noexcept { return nil; }
id<MTLCommandBuffer> CommandBuffer() { return g_cb; }
id<MTLRenderCommandEncoder> BeginRenderPass(MTLRenderPassDescriptor* rp) {
	[g_blit endEncoding];
	g_blit      = nil;
	g_last_pass = rp;
	g_begins++;
	g_encoder = [g_cb renderCommandEncoderWithDescriptor:rp];
	return g_encoder;
}
void KeepHeldForNextPass() noexcept {}
void EndRenderPass() {
	[g_encoder endEncoding];
	g_encoder = nil;
	g_ends++;
}
id<MTLBlitCommandEncoder> BlitEncoder() {
	if (g_blit == nil) {
		g_blit = [g_cb blitCommandEncoder];
	}
	return g_blit;
}
id<MTLTexture> AcquireTarget(const SurfaceDesc& desc, bool* fresh) {
	if (fresh != nullptr) {
		*fresh = g_next_fresh;
	}
	auto& t = g_textures[desc.address];
	if (t == nil) {
		auto format = MTLPixelFormatRGBA8Unorm;
		if (desc.is_stencil) {
			format = MTLPixelFormatStencil8;
		} else if (desc.is_depth) {
			format = desc.format == Prospero::BufferFormat::k16UNorm ? MTLPixelFormatDepth16Unorm
			                                                         : MTLPixelFormatDepth32Float;
		} else if (desc.format == Prospero::BufferFormat::k16_16_16_16Float) {
			format = MTLPixelFormatRGBA16Float;
		}
		MTLTextureDescriptor* td = [MTLTextureDescriptor new];
		td.textureType      = desc.samples > 1 ? MTLTextureType2DMultisample
		                      : desc.layers > 1 ? MTLTextureType2DArray
		                                        : MTLTextureType2D;
		td.pixelFormat      = format;
		td.width            = desc.width;
		td.height           = desc.height;
		td.arrayLength      = desc.layers;
		td.sampleCount      = desc.samples;
		td.mipmapLevelCount = desc.levels;
		td.usage            = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
		td.storageMode      = MTLStorageModePrivate;
		t                   = [PsmTest::Device() newTextureWithDescriptor:td];
	}
	return t;
}
namespace Seen {
id<MTLTexture> g_image; // of a pass that clears its depth and has no colours
uint64_t       g_pass = 0;
bool           On() noexcept {
	return g_image != nil;
}
id<MTLTexture> PassBegins(const PassInfo& pass, bool cleared) {
	return cleared && pass.color_mask == 0 ? g_image : nil;
}
void PassBegan(uint64_t serial) {
	g_pass = serial;
}
} // namespace Seen
std::map<uint64_t, id<MTLTexture>> g_newest; // FindSurface's answer where another image was drawn over a target's memory
bool g_mark_makes_newest = false; // as the texture registry: an image that is written is the newest at its address
void MarkImageWritten(uint64_t address, id<MTLTexture> texture) {
	if (g_mark_makes_newest) {
		g_newest[address] = texture;
	}
}
bool SurfLogHits(uint64_t, uint64_t) { return false; }
void MarkTargetWritten(uint64_t address) {
	g_written[address]++;
}
id<MTLTexture> FindSurface(uint64_t address) {
	if (const auto it = g_newest.find(address); it != g_newest.end()) {
		return it->second;
	}
	const auto it = g_textures.find(address);
	return it != g_textures.end() ? it->second : nil;
}
std::map<const void*, uint64_t> g_named_meta; // the compression data the last T# of a texture named
bool TextureNamesMeta(uint64_t, id<MTLTexture> texture, uint64_t meta) {
	const auto it = g_named_meta.find((__bridge const void*)texture);
	return meta != 0 && it != g_named_meta.end() && it->second == meta;
}
} // namespace Libs::Graphics::Psm

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;

namespace {

HW::RenderTarget Color(uint64_t address, uint32_t width, uint32_t height,
                       Prospero::ChannelLayout layout = Prospero::ChannelLayout::k8_8_8_8,
                       Prospero::ChannelType type = Prospero::ChannelType::kUNorm) {
	HW::RenderTarget rt;
	rt.base.addr         = address;
	rt.info.format       = layout;
	rt.info.channel_type = type;
	rt.attrib2.width     = width - 1;
	rt.attrib2.height    = height - 1;
	rt.attrib3.dimension = 1;
	rt.attrib3.tile_mode = Prospero::TileMode::kRenderTarget;
	return rt;
}
void Set(HW::Context& hw, uint32_t slot, const HW::RenderTarget& rt) {
	hw.SetColorBase(slot, rt.base);
	hw.SetColorView(slot, rt.view);
	hw.SetColorInfo(slot, rt.info);
	hw.SetColorAttrib(slot, rt.attrib);
	hw.SetColorAttrib2(slot, rt.attrib2);
	hw.SetColorAttrib3(slot, rt.attrib3);
	hw.SetColorCmask(slot, rt.cmask);
	hw.SetColorDccAddr(slot, rt.dcc_addr);
	hw.SetColorClearWord0(slot, rt.clear_word0);
	hw.SetColorClearWord1(slot, rt.clear_word1);
}
void Masks(HW::Context& hw, uint32_t mask) {
	hw.SetRenderTargetMask(mask);
	hw.SetShaderMask(mask);
	for (uint32_t slot = 0; slot < 8; slot++) {
		hw.SetTargetOutputMode(slot, ((mask >> (slot * 4u)) & 0xfu) != 0 ? 4 : 0);
	}
}
HW::DepthRenderTarget Depth(uint64_t address, uint32_t width, uint32_t height,
                            uint64_t stencil = 0, uint64_t htile = 0) {
	HW::DepthRenderTarget z;
	z.z_info.format           = Prospero::DepthFormat::kZ32F;
	z.z_info.htile_acceleration = htile != 0;
	z.htile_data_base_addr    = htile;
	z.z_read_base_addr        = address;
	z.z_write_base_addr       = address;
	z.stencil_info.format     = stencil != 0 ? Prospero::StencilFormat::k8UInt
	                                         : Prospero::StencilFormat::kInvalid;
	z.stencil_info.htile_stencil_disabled = false;
	z.stencil_read_base_addr  = stencil;
	z.stencil_write_base_addr = stencil;
	z.size                    = {static_cast<uint16_t>(width - 1), static_cast<uint16_t>(height - 1), true};
	return z;
}
void DepthOn(HW::Context& hw, bool write) {
	HW::DepthControl dc;
	dc.z_enable       = true;
	dc.z_write_enable = write;
	dc.zfunc          = 3;
	hw.SetDepthControl(dc);
}
void Reset() {
	EndPass(EndReason::Other);
	ResetTargetStateForTests();
	g_textures.clear();
	g_newest.clear();
	g_written.clear();
	g_begins = g_ends = 0;
	g_next_fresh = false;
	g_mark_makes_newest = false;
}

} // namespace

// --- registers -> PassInfo -----------------------------------------------------------------------

PSM_TEST(build_mrt) {
	HW::Context hw;
	Set(hw, 0, Color(0x100000, 1920, 1080));
	Set(hw, 1, Color(0x900000, 1920, 1080, Prospero::ChannelLayout::k16_16_16_16, Prospero::ChannelType::kFloat));
	Set(hw, 2, Color(0xa00000, 1920, 1080)); // bound, not written
	Masks(hw, 0x0ff);
	hw.SetRenderTargetMask(0xfff);
	const auto p = BuildPass(hw);
	PSM_EQ(p.color_mask, 3u);
	PSM_EQ(p.width, 1920u);
	PSM_EQ(p.height, 1080u);
	PSM_EQ(p.layers, 1u);
	PSM_CHECK(!p.depth.bound && !p.Empty());
	PSM_EQ(p.formats.color[0], static_cast<uint32_t>(MTLPixelFormatRGBA8Unorm));
	PSM_EQ(p.formats.color[1], static_cast<uint32_t>(MTLPixelFormatRGBA16Float));
	PSM_EQ(p.formats.color[2], 0u);
	PSM_EQ(p.formats.samples, 1);
	PSM_EQ(p.color[1].bytes_per_element, 8u);
	PSM_EQ(p.color[0].write_mask, 0xf);
	PSM_EQ(MetalWriteMask(0x1), static_cast<uint32_t>(MTLColorWriteMaskRed));
	PSM_EQ(MetalWriteMask(0x8), static_cast<uint32_t>(MTLColorWriteMaskAlpha));
	PSM_EQ(MetalWriteMask(0x6), static_cast<uint32_t>(MTLColorWriteMaskGreen | MTLColorWriteMaskBlue));
}

PSM_TEST(build_exported_slots) {
	HW::Context hw;
	Set(hw, 0, Color(0x100000, 1024, 1024));
	Set(hw, 1, Color(0x900000, 2048, 2048));
	hw.SetDepthRenderTarget(Depth(0x1000000, 2048, 2048));
	DepthOn(hw, true);
	Masks(hw, 0xff);
	PSM_EQ(BuildPass(hw).width, 1024u);
	// Slot 0 is masked in but the shader has no export for it: not attached, and not the area.
	hw.SetTargetOutputMode(0, 0);
	auto p = BuildPass(hw);
	PSM_EQ(p.color_mask, 2u);
	PSM_EQ(p.width, 2048u);
	// The same from the program.
	Masks(hw, 0xff);
	p = BuildPass(hw);
	LimitColorSlots(p, 2u);
	PSM_EQ(p.color_mask, 2u);
	PSM_EQ(p.width, 2048u);
	PSM_EQ(p.formats.color[0], 0u);
	LimitColorSlots(p, 0u);
	PSM_CHECK(p.color_mask == 0 && p.depth.bound && !p.Empty() && p.width == 2048u);
}

// NPS5_PSM_TARGET_LIMITS: a slice max beyond Metal's array limit (a game run asked 6212 slices of a 2D colour target
// and Metal aborted) makes a one-slice target with the word; without it the pass still asks 6212 (old behaviour).
PSM_TEST(a_slice_max_beyond_the_array_limit_makes_a_one_slice_target) {
	for (int on: {0, 1}) {
		SetTargetLimitsForTest(on);
		HW::Context hw;
		auto        rt = Color(0x100000, 1440, 810);
		rt.view.base_array_slice_index = 0;
		rt.view.last_array_slice_index = 6211;
		Set(hw, 0, rt);
		auto z = Depth(0x1000000, 1440, 810);
		z.depth_view.slice_start = 0;
		z.depth_view.slice_max   = 6211;
		hw.SetDepthRenderTarget(z);
		DepthOn(hw, true);
		Masks(hw, 0xf);
		const auto p = BuildPass(hw);
		PSM_CHECK(p.color[0].bound && p.depth.bound);
		PSM_EQ(p.color[0].surface.layers, on ? 1u : 6212u);
		PSM_EQ(p.color[0].layer_count, on ? 1u : 6212u);
		PSM_EQ(p.depth.surface.layers, on ? 1u : 6212u);
		PSM_EQ(p.depth.layer_count, on ? 1u : 6212u);
		// Negative control: a real array within the limit keeps its slices with the word.
		rt.view.last_array_slice_index = 5;
		Set(hw, 0, rt);
		z.depth_view.slice_max = 5;
		hw.SetDepthRenderTarget(z);
		const auto q = BuildPass(hw);
		PSM_EQ(q.color[0].surface.layers, 6u);
		PSM_EQ(q.color[0].layer_count, 6u);
		PSM_EQ(q.depth.surface.layers, 6u);
		// A first slice beyond the limit: refused with the word.
		rt.view.base_array_slice_index = 3000;
		rt.view.last_array_slice_index = 6211;
		Set(hw, 0, rt);
		const auto r = BuildPass(hw);
		PSM_CHECK(r.color[0].bound == (on == 0));
	}
	SetTargetLimitsForTest(-1);
}

PSM_TEST(build_depth_only) {
	HW::Context hw;
	hw.SetDepthRenderTarget(Depth(0x1000000, 2048, 2048));
	DepthOn(hw, true);
	auto p = BuildPass(hw);
	PSM_EQ(p.color_mask, 0u);
	PSM_CHECK(p.depth.bound && p.depth.depth_write && !p.depth.has_stencil && !p.Empty());
	PSM_EQ(p.formats.depth, static_cast<uint32_t>(MTLPixelFormatDepth32Float));
	PSM_EQ(p.formats.stencil, 0u);
	PSM_EQ(p.width, 2048u);
	// Neither test nor clear: no depth target at all.
	hw.SetDepthControl({});
	p = BuildPass(hw);
	PSM_CHECK(!p.depth.bound && p.Empty());
	// A tested, unwritten depth target.
	DepthOn(hw, false);
	p = BuildPass(hw);
	PSM_CHECK(p.depth.bound && !p.depth.depth_write);
}

PSM_TEST(build_depth_stencil_clear) {
	HW::Context hw;
	hw.SetDepthRenderTarget(Depth(0x1000000, 64, 32, 0x2000000));
	HW::RenderControl rc;
	rc.depth_clear_enable   = true;
	rc.stencil_clear_enable = true;
	hw.SetRenderControl(rc);
	hw.SetDepthClearValue(1.0f);
	hw.SetStencilClearValue(7);
	const auto p = BuildPass(hw);
	PSM_CHECK(p.depth.bound && p.depth.has_stencil && p.depth.depth_clear && p.depth.stencil_clear);
	PSM_CHECK(p.depth.stencil.is_stencil && !p.depth.stencil.is_depth);
	PSM_EQ(p.depth.stencil.address, 0x2000000u);
	PSM_EQ(p.formats.stencil, static_cast<uint32_t>(MTLPixelFormatStencil8));
	PSM_EQ(p.depth.stencil_clear_value, 7);
}

PSM_TEST(build_msaa_and_layers) {
	HW::Context hw;
	auto rt                   = Color(0x100000, 1280, 720);
	rt.attrib.num_samples     = 2;
	rt.attrib.num_fragments   = 2;
	Set(hw, 0, rt);
	Masks(hw, 0xf);
	auto p = BuildPass(hw);
	PSM_EQ(p.formats.samples, 4);
	PSM_EQ(p.color[0].surface.samples, 4u);
	rt                            = Color(0x100000, 256, 256);
	rt.view.base_array_slice_index = 2;
	rt.view.last_array_slice_index = 5;
	Set(hw, 0, rt);
	p = BuildPass(hw);
	PSM_EQ(p.layers, 4u);
	PSM_EQ(p.color[0].base_layer, 2u);
	PSM_EQ(p.color[0].surface.layers, 6u);
	PSM_EQ(p.formats.layered, 1);
	// A mip of a chain.
	rt                          = Color(0x100000, 256, 128);
	rt.attrib2.num_mip_levels   = 4;
	rt.view.current_mip_level   = 2;
	Set(hw, 0, rt);
	p = BuildPass(hw);
	PSM_EQ(p.width, 64u);
	PSM_EQ(p.height, 32u);
	PSM_EQ(p.color[0].mip, 2u);
	PSM_EQ(p.color[0].surface.levels, 5u);
	// CB_DISABLE: no colour.
	hw.SetColorControl({0, 0xcc});
	PSM_EQ(BuildPass(hw).color_mask, 0u);
}

PSM_TEST(clear_words) {
	using F = Prospero::BufferFormat;
	double c[4];
	PSM_CHECK(DecodeClearWords(F::k16_16_16_16Float, 0xc0003c00u, 0x00003800u, c));
	PSM_NEAR(c[0], 1.0, 0);
	PSM_NEAR(c[1], -2.0, 0);
	PSM_NEAR(c[2], 0.5, 0);
	PSM_NEAR(c[3], 0.0, 0);
	PSM_CHECK(DecodeClearWords(F::k8_8_8_8UNorm, 0xff0080ffu, 0, c));
	PSM_NEAR(c[0], 1.0, 1e-6);
	PSM_NEAR(c[1], 128.0 / 255.0, 1e-6);
	PSM_NEAR(c[2], 0.0, 1e-6);
	PSM_NEAR(c[3], 1.0, 1e-6);
	PSM_CHECK(DecodeClearWords(F::k8_8_8_8Srgb, 0x00000080u, 0, c));
	PSM_NEAR(c[0], 0.2159, 1e-3);
	PSM_CHECK(DecodeClearWords(F::k32Float, 0x3f800000u, 0, c));
	PSM_NEAR(c[0], 1.0, 0);
	PSM_CHECK(DecodeClearWords(F::k16_16SNorm, 0x80017fffu, 0, c));
	PSM_NEAR(c[0], 1.0, 0);
	PSM_NEAR(c[1], -1.0, 0);
	PSM_CHECK(DecodeClearWords(F::k11_11_10Float, 0x3c0u, 0, c)); // 11-bit 1.0
	PSM_NEAR(c[0], 1.0, 0);
	SurfaceMeta meta;
	meta.dcc_alpha_msb = true;
	PSM_CHECK(DecodeDccCode(meta, F::k8_8_8_8UNorm, 0x40, c));
	PSM_NEAR(c[0], 0.0, 0);
	PSM_NEAR(c[3], 1.0, 0);
	PSM_CHECK(DecodeDccCode(meta, F::k8_8_8_8UNorm, 0x80, c));
	PSM_NEAR(c[0], 1.0, 0);
	PSM_NEAR(c[3], 0.0, 0);
}

// --- fast clears ---------------------------------------------------------------------------------

PSM_TEST(metadata_arms_clears) {
	Reset();
	SurfaceMeta m {MetaKind::Dcc, 0x5000000, 0x20000};
	bool        known = false;
	uint32_t    word  = 0;
	// A fill before the target is known arms it when it is registered.
	NoteMetadataWrite(0x5000000, 0x20000, true, 0x40404040);
	RegisterMeta(m, 2);
	PSM_CHECK(IsMetadataRange(0x5010000, 4) && !IsMetadataRange(0x5020000, 4));
	PSM_CHECK(MetaClearPending(m, 0, 1) && MetaClearPending(m, 1, 1));
	PSM_CHECK(TakeMetaClear(m, 0, 1, known, word));
	PSM_CHECK(known);
	PSM_EQ(word, 0x40404040u);
	PSM_CHECK(!MetaClearPending(m, 0, 1) && MetaClearPending(m, 1, 1));
	// One slice's metadata only.
	PSM_CHECK(TakeMetaClear(m, 1, 1, known, word));
	NoteMetadataWrite(0x5000000, 0x10000, true, 0);
	PSM_CHECK(MetaClearPending(m, 0, 1) && !MetaClearPending(m, 1, 1));
	// "Uncompressed" and unknown words are no DCC clear.
	NoteMetadataWrite(0x5000000, 0x20000, true, 0xffffffff);
	PSM_CHECK(!MetaClearPending(m, 0, 2));
	NoteMetadataWrite(0x5000000, 0x20000, false, 0);
	PSM_CHECK(!MetaClearPending(m, 0, 2));
	// ... unless the memory still holds the same clear from a frame before.
	Memory::g_guest_word = 0x40404040u;
	NoteMetadataWrite(0x5000000, 0x20000, false, 0);
	PSM_CHECK(MetaClearPending(m, 0, 2));
	PSM_CHECK(TakeMetaClear(m, 0, 2, known, word));
	PSM_EQ(word, 0x40404040u);
	Memory::g_guest_word = 0xffffffffu;
	// HTILE: an unknown word counts, an expanded one does not.
	SurfaceMeta h {MetaKind::Htile, 0x6000000, 0x8000};
	RegisterMeta(h, 1);
	NoteMetadataWrite(0x6000000, 0x8000, false, 0);
	PSM_CHECK(MetaClearPending(h, 0, 1));
	NoteMetadataWrite(0x6000000, 0x8000, true, 0xfffc000f);
	PSM_CHECK(!MetaClearPending(h, 0, 1));
}

// NPS5_PSM_META_KIND_KEEP=1 (rayflick4 12-13): a transient heap lays its images out anew, and an HTILE ends up keyed where a
// DCC range was. The game's HTILE clear (word 0 over the HTILE) arms the range while it is still the DCC's; when the depth
// pass registers its HTILE there, the clear must stay (memory says cleared). Off: dropped (the old behaviour, the Rayman dark
// frame: the depth pre-pass loads stale depth and every draw fails the depth test).
PSM_TEST(a_kind_change_keeps_the_clear_its_memory_holds) {
	using MetaRules::CoveredSlices;
	PSM_EQ(CoveredSlices(0x1000, 0x2000, 1, 0x1000, 0x2000), 1ull);
	PSM_EQ(CoveredSlices(0x1000, 0x2000, 1, 0x1000, 0x0c00), 0ull); // under half of the slice
	PSM_EQ(CoveredSlices(0x1000, 0x2000, 2, 0x1000, 0x1000), 1ull); // the first of two slices
	PSM_EQ(CoveredSlices(0x1000, 0x2000, 2, 0x0, 0x10000), 3ull);
	PSM_EQ(CoveredSlices(0x1000, 0x2000, 1, 0x4000, 0x1000), 0ull); // elsewhere
	PSM_EQ(CoveredSlices(0x1000, 0x2000, 1, 0x1000, 0), 0ull);
	const uint64_t A = 0x4091f50000ull;
	SurfaceMeta    dcc {MetaKind::Dcc, A, 0xc000};
	SurfaceMeta    htile {MetaKind::Htile, A, 0x20000};
	bool           known = false;
	uint32_t       word  = 0;
	for (int on = 0; on <= 1; on++) {
		Reset();
		SetMetaKindKeepForTest(on);
		RegisterMeta(dcc, 1);
		NoteMetadataWrite(A, 0x20000, true, 0); // the game's HTILE clear, while the key is the DCC's
		PSM_CHECK(MetaClearPending(dcc, 0, 1));
		RegisterMeta(htile, 1); // the depth pass
		PSM_EQ(MetaClearPending(htile, 0, 1), on == 1);
		PSM_EQ(TakeMetaClear(htile, 0, 1, known, word), on == 1);
		PSM_CHECK(!MetaClearPending(htile, 0, 1));
		// Negative control: the write covered only the DCC's bytes, under half of the HTILE: not a clear of it.
		Reset();
		RegisterMeta(dcc, 1);
		NoteMetadataWrite(A, 0xc000, true, 0);
		PSM_CHECK(MetaClearPending(dcc, 0, 1));
		RegisterMeta(htile, 1);
		PSM_CHECK(!MetaClearPending(htile, 0, 1));
		// Negative control: the clear was taken before the kind changed: nothing comes back.
		Reset();
		RegisterMeta(htile, 1);
		NoteMetadataWrite(A, 0x20000, true, 0);
		PSM_CHECK(TakeMetaClear(htile, 0, 1, known, word));
		RegisterMeta(dcc, 1);
		PSM_CHECK(!MetaClearPending(dcc, 0, 1));
		RegisterMeta(htile, 1);
		PSM_CHECK(!MetaClearPending(htile, 0, 1));
		// Negative control: the last write's word does not clear for the new kind (a CMASK needs 0; HTILE 0x...f is expanded).
		Reset();
		RegisterMeta(htile, 1);
		NoteMetadataWrite(A, 0x20000, true, 0x40404040);
		PSM_CHECK(MetaClearPending(htile, 0, 1));
		RegisterMeta(SurfaceMeta {MetaKind::Cmask, A, 0x1000}, 1);
		PSM_CHECK(!MetaClearPending(SurfaceMeta {MetaKind::Cmask, A, 0x1000}, 0, 1));
	}
	// rev-psm 12-13: a slice of the arming write taken before the kind change (a pass made that clear and drew): the memory
	// no longer holds the clear the write left, so nothing is kept (it used to come back from the write's coverage).
	SetMetaKindKeepForTest(1);
	SurfaceMeta dcc2 {MetaKind::Dcc, A, 0x20000};
	Reset();
	RegisterMeta(dcc2, 2);
	NoteMetadataWrite(A, 0x20000, true, 0);
	PSM_CHECK(MetaClearPending(dcc2, 0, 1) && MetaClearPending(dcc2, 1, 1));
	PSM_CHECK(TakeMetaClear(dcc2, 0, 1, known, word)); // layer 0 drawn
	RegisterMeta(htile, 1);
	PSM_CHECK(!MetaClearPending(htile, 0, 1));
	// ... and the same with nothing taken keeps it (control: both slices still armed).
	Reset();
	RegisterMeta(dcc2, 2);
	NoteMetadataWrite(A, 0x20000, true, 0);
	RegisterMeta(htile, 1);
	PSM_CHECK(MetaClearPending(htile, 0, 1));
	// ... a slice written over since (a word that is no clear) also ends it.
	Reset();
	RegisterMeta(dcc2, 2);
	NoteMetadataWrite(A, 0x20000, true, 0);
	NoteMetadataWrite(A + 0x10000, 0x10000, true, 0x01010101); // (no DCC clear code)
	PSM_CHECK(MetaClearPending(dcc2, 0, 1) && !MetaClearPending(dcc2, 1, 1));
	RegisterMeta(htile, 1);
	PSM_CHECK(!MetaClearPending(htile, 0, 1));
	SetMetaKindKeepForTest(-1);
	Reset();
}

// presentfix 12-13, NPS5_PSM_META_LAST_WRITE: one title's start layout puts a 1920x1080 layer's DCC (0xc000 bytes) where
// the other frame's depth has its HTILE (0x20000 bytes). Each frame of the layer: the frame heap is zero-filled (arms the
// range, still typed HTILE, word 0), the game writes the layer's DCC clear code 0x40404040 over the first 0xc000 bytes
// (under half of the HTILE: ignored), the layer is bound (HTILE -> DCC). With META_KIND_KEEP alone the zero fill's arm is
// kept and the layer is cleared with word 0 = (0,0,0,0) instead of 0x40 = (0,0,0,1): the black frames.
PSM_TEST(the_last_write_decides_a_range_that_changes_kind) {
	const uint64_t A = 0x4091f50000ull, Heap = 0x4091ad0000ull;
	SurfaceMeta    dcc {MetaKind::Dcc, A, 0xc000};
	SurfaceMeta    htile {MetaKind::Htile, A, 0x20000};
	bool           known = false;
	uint32_t       word  = 0xffffffffu;
	const auto     frame_of_the_layer = [&] {
		RegisterMeta(htile, 1);                        // the depth of the frame before
		NoteMetadataWrite(Heap, 0x540000, true, 0);    // the frame heap's zero fill
		PSM_CHECK(MetaClearPending(htile, 0, 1));
		NoteMetadataWrite(A, 0xc000, true, 0x40404040); // the layer's own DCC clear
		PSM_CHECK(MetaClearPending(htile, 0, 1));      // (as an HTILE the range is as it was)
		RegisterMeta(dcc, 1);                          // the layer is bound
	};
	SetMetaKindKeepForTest(1);
	// The broken chain (word off): the clear the layer gets is the zero fill's.
	Reset();
	SetMetaLastWriteForTest(0);
	frame_of_the_layer();
	PSM_CHECK(TakeMetaClear(dcc, 0, 1, known, word));
	PSM_EQ(word, 0u);
	PSM_EQ(GetTargetCounters().meta_last_write, 0ull);
	// Word on: the game's.
	Reset();
	SetMetaLastWriteForTest(1);
	frame_of_the_layer();
	PSM_CHECK(TakeMetaClear(dcc, 0, 1, known, word));
	PSM_CHECK(known);
	PSM_EQ(word, 0x40404040u);
	PSM_EQ(GetTargetCounters().meta_last_write, 1ull);
	PSM_CHECK(!MetaClearPending(dcc, 0, 1));
	// ... and the next frame, the depth's turn (DCC -> HTILE with the game's whole HTILE clear), is as before.
	NoteMetadataWrite(A, 0x20000, true, 0);
	RegisterMeta(htile, 1);
	PSM_CHECK(TakeMetaClear(htile, 0, 1, known, word));
	PSM_EQ(word, 0u);
	// ... and the layer's frame again, many times over: its own word every time.
	for (int i = 0; i < 4; i++) {
		frame_of_the_layer();
		PSM_CHECK(TakeMetaClear(dcc, 0, 1, known, word));
		PSM_EQ(word, 0x40404040u);
		NoteMetadataWrite(A, 0x20000, true, 0);
		RegisterMeta(htile, 1);
		PSM_CHECK(TakeMetaClear(htile, 0, 1, known, word));
	}
	// Word on without META_KIND_KEEP: the same (the write arms the new layout by itself).
	Reset();
	SetMetaKindKeepForTest(0);
	frame_of_the_layer();
	PSM_CHECK(TakeMetaClear(dcc, 0, 1, known, word));
	PSM_EQ(word, 0x40404040u);
	SetMetaKindKeepForTest(1);
	// Negative control: the partial write's word is no DCC clear code: the stale arm is not kept, nothing is armed.
	Reset();
	RegisterMeta(htile, 1);
	NoteMetadataWrite(Heap, 0x540000, true, 0);
	NoteMetadataWrite(A, 0xc000, true, 0x01010101);
	RegisterMeta(dcc, 1);
	PSM_CHECK(!MetaClearPending(dcc, 0, 1));
	// Negative control: the partial write does not cover the new layout either (a few bytes): nothing is armed.
	Reset();
	RegisterMeta(htile, 1);
	NoteMetadataWrite(Heap, 0x540000, true, 0);
	NoteMetadataWrite(A, 0x1000, true, 0x40404040);
	RegisterMeta(dcc, 1);
	PSM_CHECK(!MetaClearPending(dcc, 0, 1));
	// Negative control: a whole write after the partial one is the newest: META_KIND_KEEP's rule, its word.
	Reset();
	RegisterMeta(htile, 1);
	NoteMetadataWrite(A, 0xc000, true, 0x40404040);
	NoteMetadataWrite(Heap, 0x540000, true, 0);
	RegisterMeta(dcc, 1);
	PSM_CHECK(TakeMetaClear(dcc, 0, 1, known, word));
	PSM_EQ(word, 0u);
	// Negative control: the kind does not change: a partial write changes nothing (as with the word off).
	Reset();
	RegisterMeta(htile, 1);
	NoteMetadataWrite(A, 0x20000, true, 0);
	NoteMetadataWrite(A, 0xc000, true, 0x40404040);
	RegisterMeta(htile, 1);
	PSM_CHECK(TakeMetaClear(htile, 0, 1, known, word));
	PSM_EQ(word, 0u);
	// Negative control: no partial write at all: META_KIND_KEEP as before (the existing test's cases).
	Reset();
	RegisterMeta(dcc, 1);
	NoteMetadataWrite(A, 0x20000, true, 0);
	RegisterMeta(htile, 1);
	PSM_CHECK(MetaClearPending(htile, 0, 1));
	PSM_EQ(GetTargetCounters().meta_last_write, 0ull);
	SetMetaKindKeepForTest(-1);
	SetMetaLastWriteForTest(-1);
	Reset();
}

// --- passes --------------------------------------------------------------------------------------

// psm_metarules.h wired into g_meta (rayflick 12-13): NPS5_PSM_META_SIZE_RULE and _META_DROP_COVERED, each off = today.
PSM_TEST(meta_rules_size_and_covered) {
	Reset();
	SurfaceMeta h {MetaKind::Htile, 0x7040000, 0x20000};
	SurfaceMeta at {MetaKind::Htile, 0x7000000, 0x20000};
	RegisterMeta(h, 1);
	RegisterMeta(at, 1);
	// Off (negative control): a 1 MiB zero fill from 0x7000000 arms both keys, as before.
	unsetenv("NPS5_PSM_META_SIZE_RULE");
	unsetenv("NPS5_PSM_META_DROP_COVERED");
	MetaRulesReload();
	NoteMetadataWrite(0x7000000, 0x100000, true, 0);
	PSM_CHECK(MetaClearPending(h, 0, 1) && MetaClearPending(at, 0, 1));
	bool     known = false;
	uint32_t word  = 0;
	PSM_CHECK(TakeMetaClear(h, 0, 1, known, word) && TakeMetaClear(at, 0, 1, known, word));
	// Size rule: the key at the fill's base is dropped (the fill is an image's), the one inside is still armed.
	setenv("NPS5_PSM_META_SIZE_RULE", "1", 1);
	MetaRulesReload();
	NoteMetadataWrite(0x7000000, 0x100000, true, 0);
	PSM_CHECK(!IsMetadataRange(0x7000000, 4) && MetaClearPending(h, 0, 1));
	PSM_CHECK(TakeMetaClear(h, 0, 1, known, word));
	// ... its own size is still a clear.
	RegisterMeta(at, 1);
	NoteMetadataWrite(0x7000000, 0x20000, true, 0);
	PSM_CHECK(MetaClearPending(at, 0, 1));
	PSM_CHECK(TakeMetaClear(at, 0, 1, known, word));
	// Drop covered: the inside key's depth was bound this frame: kept and armed.
	setenv("NPS5_PSM_META_DROP_COVERED", "1", 1);
	MetaRulesReload();
	NoteMetadataWrite(0x6ff0000, 0x100000, true, 0);
	PSM_CHECK(MetaClearPending(h, 0, 1));
	PSM_CHECK(TakeMetaClear(h, 0, 1, known, word));
	unsetenv("NPS5_PSM_META_SIZE_RULE");
	unsetenv("NPS5_PSM_META_DROP_COVERED");
	MetaRulesReload();
}

// v2ray 12-14: the surface-fill side of the transient-memory rules (no device: the arms come before the surface lookup).
namespace {
SurfaceDesc Rgba8(uint64_t address, uint32_t w, uint32_t h) {
	SurfaceDesc d;
	d.address = address;
	d.width   = w;
	d.height  = h;
	return d;
}
void SetFrame(uint64_t frame) {
	GetCounters().presents.store(frame);
}
void Words(const char* size, const char* all, const char* sup) {
	auto put = [](const char* name, const char* v) { v != nullptr ? setenv(name, v, 1) : unsetenv(name); };
	put("NPS5_PSM_FILL_SIZE_RULE", size);
	put("NPS5_PSM_META_DROP_COVERED_ALL", all);
	put("NPS5_PSM_FILL_WRITE_SUPERSEDES", sup);
	MetaRulesReload();
}
} // namespace

PSM_TEST(fill_size_rule_off_is_today_on_is_a_buffer_write) {
	const uint64_t frame0 = GetCounters().presents.load();
	for (int on = 0; on < 2; on++) {
		Reset();
		SetFrame(100);
		Words(on ? "1" : nullptr, nullptr, nullptr);
		// A 512x512 image's CMASK registered at the base of a 5.25 MiB fill (the image that lies there now is larger).
		RegisterMeta(SurfaceMeta {MetaKind::Cmask, 0x40925d0000, 0x4000}, 1);
		NoteTargetSurface(Rgba8(0x40925f0000, 256, 256), 4); // a target inside, idle (bound frame 100, fill at 102)
		SetFrame(102);
		(void)ConsumeSurfaceFill(0x40925d0000, 0x540000, 0);
		PSM_EQ(SurfaceFillPending(0x40925f0000), on == 0); // off: armed as before; on: nothing armed
		PSM_EQ(GetTargetCounters().fill_rules, on ? 1ull : 0ull);
		// The metadata's own size is still a clear (no rule), and arms the target inside it.
		Reset();
		SetFrame(100);
		RegisterMeta(SurfaceMeta {MetaKind::Cmask, 0x40925d0000, 0x40000}, 1);
		NoteTargetSurface(Rgba8(0x40925e0000, 64, 64), 4);
		SetFrame(102);
		(void)ConsumeSurfaceFill(0x40925d0000, 0x40000, 0);
		PSM_CHECK(SurfaceFillPending(0x40925e0000));
	}
	Words(nullptr, nullptr, nullptr);
	SetFrame(frame0);
	Reset();
}

PSM_TEST(fill_size_rule_live_others_are_not_armed) {
	const uint64_t frame0 = GetCounters().presents.load();
	for (int on = 0; on < 2; on++) {
		Reset();
		SetFrame(50);
		Words(on ? "1" : nullptr, nullptr, nullptr);
		NoteTargetSurface(Rgba8(0x200000, 256, 256), 4); // idle since frame 50
		SetFrame(60);
		NoteTargetSurface(Rgba8(0x300000, 256, 256), 4); // bound last frame
		SetFrame(61);
		(void)ConsumeSurfaceFill(0x100000, 0x400000, 0);
		PSM_CHECK(SurfaceFillPending(0x200000));          // idle: armed either way
		PSM_EQ(SurfaceFillPending(0x300000), on == 0);    // live: armed only without the word
	}
	Words(nullptr, nullptr, nullptr);
	SetFrame(frame0);
	Reset();
}

PSM_TEST(meta_drop_covered_all_kinds) {
	const uint64_t frame0 = GetCounters().presents.load();
	for (int on = 0; on < 2; on++) {
		Reset();
		SetFrame(10);
		Words(nullptr, on ? "1" : nullptr, nullptr);
		SurfaceMeta dcc {MetaKind::Dcc, 0x7040000, 0x20000};
		RegisterMeta(dcc, 1);
		SetFrame(20); // idle 10 frames
		NoteMetadataWrite(0x7000000, 0x100000, true, 0);
		PSM_EQ(IsMetadataRange(0x7040000, 4), on == 0); // on: dropped as stale; off: kept (HTILE-only rule not even on)
		// Live (bound this frame): kept and armed with the word too.
		RegisterMeta(dcc, 1);
		NoteMetadataWrite(0x7000000, 0x100000, true, 0);
		PSM_CHECK(IsMetadataRange(0x7040000, 4));
		// An image written over it two frames later drops it as well (NoteImageWritten).
		SetFrame(22);
		(void)NoteImageWritten(0x7000000, 0x100000);
		PSM_EQ(IsMetadataRange(0x7040000, 4), on == 0);
	}
	Words(nullptr, nullptr, nullptr);
	SetFrame(frame0);
	Reset();
}

PSM_TEST(fill_write_supersedes_older_fills) {
	const uint64_t frame0 = GetCounters().presents.load();
	for (int on = 0; on < 2; on++) {
		Reset();
		SetFrame(5);
		Words(nullptr, nullptr, on ? "1" : nullptr);
		NoteTargetSurface(Rgba8(0x100000, 256, 256), 4);
		NoteTargetSurface(Rgba8(0x200000, 256, 256), 4);
		(void)ConsumeSurfaceFill(0x0f0000, 0x80000, 0x11111111u); // arms 0x100000 (an "other")
		PSM_CHECK(SurfaceFillPending(0x100000));
		// A newer fill from 0x120000 over the second target: it overlaps the first one's arm without arming it again.
		(void)ConsumeSurfaceFill(0x120000, 0x140000, 0);
		PSM_CHECK(SurfaceFillPending(0x200000));
		PSM_EQ(SurfaceFillPending(0x100000), on == 0); // on: the older bytes are gone, the pass loads
		// A fill next to it ends nothing.
		(void)ConsumeSurfaceFill(0x0f0000, 0x80000, 0x22222222u);
		(void)ConsumeSurfaceFill(0x400000, 0x80000, 0);
		PSM_CHECK(SurfaceFillPending(0x100000) && SurfaceFillPending(0x200000));
	}
	Words(nullptr, nullptr, nullptr);
	SetFrame(frame0);
	Reset();
}

PSM_TEST(pass_merging) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Reset();
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		HW::Context hw;
		Set(hw, 0, Color(0x100000, 256, 256));
		Set(hw, 1, Color(0x200000, 256, 256, Prospero::ChannelLayout::k16_16_16_16, Prospero::ChannelType::kFloat));
		hw.SetDepthRenderTarget(Depth(0x300000, 256, 256));
		DepthOn(hw, true);
		Masks(hw, 0xff);
		g_next_fresh        = true;
		const auto full     = BuildPass(hw);
		const auto a        = BeginOrContinue(full);
		g_next_fresh        = false;
		PSM_CHECK(a.encoder != nil && a.new_pass);
		PSM_EQ(static_cast<int>(g_last_pass.colorAttachments[0].loadAction), static_cast<int>(MTLLoadActionClear));
		PSM_EQ(static_cast<int>(g_last_pass.depthAttachment.loadAction), static_cast<int>(MTLLoadActionClear));
		// The same targets: the same pass.
		PSM_CHECK(!BeginOrContinue(full).new_pass);
		// Fewer targets (one colour, no depth): still the same pass, with the pass's formats.
		Masks(hw, 0x0f);
		hw.SetDepthControl({});
		const auto  subset = BuildPass(hw);
		const auto& s      = BeginOrContinue(subset);
		PSM_CHECK(!s.new_pass && s.serial == a.serial);
		PSM_EQ(s.formats.color[1], static_cast<uint32_t>(MTLPixelFormatRGBA16Float));
		PSM_CHECK(s.has_depth);
		PSM_EQ(s.WriteMask(subset, 0), 0xf);
		PSM_EQ(s.WriteMask(subset, 1), 0);
		PSM_EQ(g_begins, 1);
		// Another target: another pass, loaded.
		Set(hw, 0, Color(0x400000, 256, 256));
		const auto other = BuildPass(hw);
		PSM_CHECK(BeginOrContinue(other).new_pass);
		PSM_EQ(g_begins, 2);
		PSM_EQ(g_ends, 1);
		PSM_EQ(static_cast<int>(g_last_pass.colorAttachments[0].loadAction), static_cast<int>(MTLLoadActionLoad));
		// Sampling the written target ends it; sampling another does not.
		NoteSampled(FindSurface(0x100000));
		PSM_CHECK(PassOpen());
		NoteSampled(FindSurface(0x400000));
		PSM_CHECK(!PassOpen());
		// A depth clear over an open pass begins a new one with a clear.
		hw.SetDepthControl({});
		DepthOn(hw, true);
		(void)BeginOrContinue(BuildPass(hw));
		HW::RenderControl rc;
		rc.depth_clear_enable = true;
		hw.SetRenderControl(rc);
		hw.SetDepthClearValue(0.25f);
		PSM_CHECK(BeginOrContinue(BuildPass(hw)).new_pass);
		PSM_EQ(static_cast<int>(g_last_pass.depthAttachment.loadAction), static_cast<int>(MTLLoadActionClear));
		PSM_NEAR(g_last_pass.depthAttachment.clearDepth, 0.25, 0);
		hw.SetRenderControl({});
		// Read-only depth may be sampled by the pass that tests it, until something writes it.
		EndPass(EndReason::Other);
		DepthOn(hw, false);
		(void)BeginOrContinue(BuildPass(hw));
		NoteSampled(FindSurface(0x300000));
		PSM_CHECK(PassOpen() && !BeginOrContinue(BuildPass(hw)).new_pass);
		DepthOn(hw, true);
		PSM_CHECK(BeginOrContinue(BuildPass(hw)).new_pass);
		EndPass(EndReason::Commit);
		PSM_EQ(g_begins, g_ends);
		const auto c = GetPassCounters();
		PSM_CHECK(c.merged_subset == 1 && c.load_bytes > 0 && c.store_bytes > c.load_bytes);
		char line[256];
		PSM_CHECK(FormatPassStats(line, sizeof(line), 1) > 20);
		PSM_CHECK(std::string(line).find("load_mib=") != std::string::npos);
	}));
}

// NPS5_PSM_PROVEN_FILL_TAKES_IMAGES=2 (rev-psm 12-13): ClearWithFillWord clears with a render pass, which reaches one level
// of one slice. An image with more levels or slices is refused (the caller uploads its bytes instead); before, level 0 was
// cleared and the image was taken as current, its other levels stale. Control: a one-level 2D target is cleared.
PSM_TEST(fill_word_clear_only_of_one_level_one_slice) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Reset();
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb       = cb;
		const auto make = [](bool mips, uint32_t layers) {
			auto* td        = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:mips];
			td.usage        = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
			td.storageMode  = MTLStorageModePrivate;
			if (layers > 1) {
				td.textureType = MTLTextureType2DArray;
				td.arrayLength = layers;
			}
			return [PsmTest::Device() newTextureWithDescriptor:td];
		};
		const int begins = g_begins;
		PSM_CHECK(ClearWithFillWord(make(false, 1), 0x100000, 0));
		PSM_EQ(g_begins, begins + 1);
		PSM_CHECK(!ClearWithFillWord(make(true, 1), 0x100000, 0));  // 7 levels
		PSM_CHECK(!ClearWithFillWord(make(false, 4), 0x100000, 0)); // 4 slices
		PSM_EQ(g_begins, begins + 1);
		PSM_EQ(g_begins, g_ends);
	}));
}

// NPS5_PSM_SEEN's image beside the depth: in the pass's formats, not among its targets.
PSM_TEST(pass_with_an_image_beside_its_depth) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Reset();
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		auto* td       = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:256 height:256 mipmapped:NO];
		td.usage       = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
		td.storageMode = MTLStorageModePrivate;
		Seen::g_image  = [PsmTest::Device() newTextureWithDescriptor:td];
		HW::Context hw;
		hw.SetDepthRenderTarget(Depth(0x300000, 256, 256));
		DepthOn(hw, true);
		Masks(hw, 0);
		g_next_fresh = true; // (it clears)
		const auto a = BeginOrContinue(BuildPass(hw));
		g_next_fresh = false;
		PSM_CHECK(a.encoder != nil && a.new_pass && a.color_mask == 0 && Seen::g_pass == a.serial);
		PSM_EQ(a.formats.color[Seen::Slot], static_cast<uint32_t>(MTLPixelFormatR32Uint));
		PSM_CHECK(g_last_pass.colorAttachments[Seen::Slot].texture == Seen::g_image && g_last_pass.colorAttachments[Seen::Slot].clearColor.red == 4294967295.0);
		PSM_EQ(static_cast<int>(g_last_pass.colorAttachments[Seen::Slot].loadAction), static_cast<int>(MTLLoadActionClear));
		PSM_EQ(static_cast<int>(g_last_pass.colorAttachments[Seen::Slot].storeAction), static_cast<int>(MTLStoreActionStore));
		PSM_CHECK(!BeginOrContinue(BuildPass(hw)).new_pass);
		// Another pass of the same depth, not cleared; one with colours.
		EndPass(EndReason::Other);
		const auto b = BeginOrContinue(BuildPass(hw));
		PSM_CHECK(b.new_pass && b.formats.color[Seen::Slot] == 0 && g_last_pass.colorAttachments[Seen::Slot].texture == nil);
		EndPass(EndReason::Other);
		Set(hw, 0, Color(0x100000, 256, 256));
		Masks(hw, 0xf);
		g_next_fresh = true;
		const auto c = BeginOrContinue(BuildPass(hw));
		g_next_fresh = false;
		PSM_CHECK(c.new_pass && c.formats.color[Seen::Slot] == 0 && Seen::g_pass == a.serial);
		EndPass(EndReason::Commit);
		PSM_EQ(g_begins, g_ends);
		Seen::g_image = nil;
	}));
}

// Colour only, then colour + depth, every frame: one pass from the third time on.
PSM_TEST(pass_prediction) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Reset();
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		HW::Context hw;
		Set(hw, 0, Color(0x1100000, 128, 128));
		hw.SetDepthRenderTarget(Depth(0x1300000, 128, 128));
		Masks(hw, 0xf);
		const auto frame = [&](bool with_depth, bool sample_depth) {
			const int begins = g_begins;
			hw.SetDepthControl({});
			if (sample_depth) {
				NoteSampled(FindSurface(0x1300000));
			}
			(void)BeginOrContinue(BuildPass(hw));
			if (with_depth) {
				DepthOn(hw, true);
				(void)BeginOrContinue(BuildPass(hw));
			}
			const int made = g_begins - begins;
			EndPass(EndReason::Compute);
			// Another pass between the frames: what came before is part of the prediction.
			Set(hw, 0, Color(0x1500000, 128, 128));
			hw.SetDepthControl({});
			(void)BeginOrContinue(BuildPass(hw));
			EndPass(EndReason::Compute);
			Set(hw, 0, Color(0x1100000, 128, 128));
			return made;
		};
		(void)frame(false, false);
		PSM_EQ(frame(true, false), 2);
		PSM_EQ(frame(true, false), 2);
		PSM_EQ(frame(true, false), 1);
		// The first draw samples the depth target: it must not be attached.
		PSM_EQ(frame(true, true), 2);
		PSM_EQ(frame(true, false), 1);
		// The second draw does not come: forgotten.
		const auto before = GetPassCounters().mispredicted;
		PSM_EQ(frame(false, false), 1);
		PSM_EQ(GetPassCounters().mispredicted, before + 1);
		PSM_EQ(frame(true, false), 2);
		g_cb = nil;
	}));
}

PSM_TEST(no_targets_area) {
	HW::Context hw;
	auto        p = BuildPass(hw);
	PSM_CHECK(p.Empty());
	// The viewport bounds the default 16384 x 16384 scissors.
	hw.SetViewportScaleOffset(0, 64, 64, -32, 32, 1, 0);
	PSM_CHECK(UseNoTargets(hw, p) && !p.Empty() && p.no_targets);
	PSM_EQ(p.width, 128u);
	PSM_EQ(p.height, 64u);
	PSM_EQ(p.formats.samples, 1);
	PSM_EQ(p.formats.color[0] | p.formats.depth | p.formats.stencil, 0u);
	hw.SetGenericScissor(0, 0, 100, 40, false);
	p = BuildPass(hw);
	PSM_CHECK(UseNoTargets(hw, p));
	PSM_EQ(p.width, 100u);
	PSM_EQ(p.height, 40u);
	// Any target: an ordinary pass.
	Set(hw, 0, Color(0x100000, 256, 256));
	Masks(hw, 0xf);
	p = BuildPass(hw);
	PSM_CHECK(!UseNoTargets(hw, p) && !p.no_targets);
	// The slots the program does not export to taken away: without targets again.
	LimitColorSlots(p, 0);
	PSM_CHECK(p.Empty() && UseNoTargets(hw, p) && p.width == 100u);
	// A target that cannot be made is not this case.
	p             = BuildPass(hw);
	p.color_mask  = 0;
	p.unsupported = "test";
	PSM_CHECK(!UseNoTargets(hw, p) && p.Empty());
}

// Draws without attachments whose pixel shader counts its fragments in a buffer.
PSM_TEST(no_targets_pass) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) {
		return;
	}
	Reset();
	id<MTLLibrary> lib = PsmTest::Library(
	    @"#include <metal_stdlib>\nusing namespace metal;\n"
	     "vertex float4 v(uint i [[vertex_id]]) { float2 p = float2((i << 1) & 2, i & 2) * 2 - 1; return float4(p, 0.5, 1); }\n"
	     "struct O { uint mask [[sample_mask]]; };\n"
	     "fragment O f(device atomic_uint& n [[buffer(0)]]) { atomic_fetch_add_explicit(&n, 1, memory_order_relaxed); O o; o.mask = 1; return o; }\n");
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction               = [lib newFunctionWithName:@"v"];
	d.fragmentFunction             = [lib newFunctionWithName:@"f"];
	NSError* error                 = nil;
	id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:d error:&error];
	PSM_CHECK(state != nil);
	id<MTLBuffer> count  = PsmTest::Buffer(nullptr, 16);
	const auto    before = GetPassCounters();
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		HW::Context hw;
		hw.SetViewportScaleOffset(0, 64, 64, -64, 64, 1, 0);
		auto p = BuildPass(hw);
		PSM_CHECK(UseNoTargets(hw, p));
		const auto draw = [&](const ActivePass& a, double size) {
			[a.encoder setRenderPipelineState:state];
			[a.encoder setViewport:(MTLViewport) {0, 0, size, size, 0, 1}];
			[a.encoder setFragmentBuffer:count offset:0 atIndex:0];
			[a.encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		};
		const auto& a = BeginOrContinue(p);
		PSM_CHECK(a.encoder != nil && a.new_pass && a.width == 128 && a.color_mask == 0 && !a.has_depth);
		draw(a, 128);
		// The same again: the same pass. A smaller one too; a bigger one is another pass.
		draw(BeginOrContinue(p), 128);
		PSM_EQ(g_begins, 1);
		hw.SetViewportScaleOffset(0, 32, 32, -32, 32, 1, 0);
		p = BuildPass(hw);
		(void)UseNoTargets(hw, p);
		draw(BeginOrContinue(p), 64);
		PSM_EQ(g_begins, 1);
		hw.SetViewportScaleOffset(0, 128, 128, -128, 128, 1, 0);
		p = BuildPass(hw);
		(void)UseNoTargets(hw, p);
		draw(BeginOrContinue(p), 256);
		PSM_EQ(g_begins, 2);
		// A draw with a target ends it, and the one after does not join the target's pass.
		Set(hw, 0, Color(0x1700000, 256, 256));
		Masks(hw, 0xf);
		PSM_CHECK(BeginOrContinue(BuildPass(hw)).new_pass);
		draw(BeginOrContinue(p), 256);
		PSM_EQ(g_begins, 4);
		EndPass(EndReason::Commit);
		PSM_EQ(g_begins, g_ends);
		g_cb = nil;
	}));
	PSM_EQ(*static_cast<const uint32_t*>(count.contents), 2u * 128u * 128u + 64u * 64u + 2u * 256u * 256u);
	const auto after = GetPassCounters();
	PSM_EQ(after.no_target_passes - before.no_target_passes, 3u);
	PSM_EQ(after.no_target_draws - before.no_target_draws, 5u);
	PSM_EQ(after.merged_subset, before.merged_subset);
}

PSM_TEST(fast_clear_pass_readback) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Reset();
	id<MTLBuffer> out = PsmTest::Buffer(nullptr, 64 * 64 * 4);
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		HW::Context hw;
		auto rt                        = Color(0x100000, 64, 64);
		rt.info.cmask_fast_clear_enable = true;
		rt.cmask.addr                  = 0x700000;
		rt.clear_word0.word0           = 0xff336699u;
		Set(hw, 0, rt);
		Masks(hw, 0xf);
		(void)BeginOrContinue(BuildPass(hw)); // known from here on
		NoteMetadataWrite(0x700000, 0x10000, true, 0);
		// The open pass cannot take the clear any more.
		PSM_CHECK(BeginOrContinue(BuildPass(hw)).new_pass);
		PSM_EQ(static_cast<int>(g_last_pass.colorAttachments[0].loadAction), static_cast<int>(MTLLoadActionClear));
		PSM_CHECK(!BeginOrContinue(BuildPass(hw)).new_pass);
		// Fast-clear eliminate with nothing pending: consumed, no pass.
		hw.SetColorControl({2, 0xcc});
		PSM_CHECK(ConsumeTargetOp(hw));
		// Sampled before any draw binds it again: the pending clear is made first.
		hw.SetColorControl({1, 0xcc});
		rt.clear_word0.word0 = 0xff112233u;
		Set(hw, 0, rt);
		(void)BeginOrContinue(BuildPass(hw));
		EndPass(EndReason::Other);
		(void)BeginOrContinue(BuildPass(hw));
		NoteMetadataWrite(0x700000, 0x10000, true, 0);
		const int begins = g_begins;
		NoteSampled(FindSurface(0x100000));
		PSM_EQ(g_begins, begins + 1);
		PSM_CHECK(!PassOpen());
		NoteSampled(FindSurface(0x100000));
		PSM_EQ(g_begins, begins + 1);
		PSM_EQ(GetTargetCounters().sampled_clears, 1u);
		[BlitEncoder() copyFromTexture:FindFlipSource(0x100000, 64, 64)
		                   sourceSlice:0
		                   sourceLevel:0
		                  sourceOrigin:MTLOriginMake(0, 0, 0)
		                    sourceSize:MTLSizeMake(64, 64, 1)
		                      toBuffer:out
		             destinationOffset:0
		        destinationBytesPerRow:256
		      destinationBytesPerImage:256 * 64];
		[g_blit endEncoding];
		g_blit = nil;
		g_cb   = nil;
	}));
	const auto* px = static_cast<const uint32_t*>(out.contents);
	PSM_EQ(px[0], 0xff112233u);
	PSM_EQ(px[64 * 64 - 1], 0xff112233u);
	PSM_EQ(GetTargetCounters().meta_clears, 2u);
	PSM_CHECK(g_written[0x100000] >= 2);
}

// One frame of two draws an image into memory that the other frame's image of another size uses as well, and clears the
// other's compression data. When the other image is sampled, its clear is made first, into its own texture only: it is what
// its T# shows, even though the address shows the other image now. (A menu whose background blur came back every second
// frame.) Nothing else is made, found or cleared; a texture of another size or one that the T# does not name keeps its texels.
PSM_TEST(a_clear_of_an_image_whose_memory_another_was_drawn_over) {
	if (PsmTest::Device() == nil) {
		return;
	}
	enum class Case { NotNamed, Named, OtherSize, Off };
	for (const auto c: {Case::NotNamed, Case::Named, Case::OtherSize, Case::Off}) {
		SetClearOwnForTest(c != Case::Off); // (off: NPS5_PSM_CLEAR_OWN not set, the clear stays pending)
		Reset();
		g_named_meta.clear();
		id<MTLBuffer>          out   = PsmTest::Buffer(nullptr, 64 * 64 * 4);
		id<MTLBuffer>          newer = PsmTest::Buffer(nullptr, 128 * 128 * 4);
		__block id<MTLTexture> layer = nil;
		__block int            made  = 0;
		const bool             clear = c == Case::Named;
		PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
			g_cb = cb;
			HW::Context hw;
			auto rt                         = Color(0x100000, 64, 64);
			rt.info.cmask_fast_clear_enable = true;
			rt.cmask.addr                   = 0x700000;
			rt.clear_word0.word0            = 0xff445566u;
			Set(hw, 0, rt);
			Masks(hw, 0xf);
			(void)BeginOrContinue(BuildPass(hw)); // drawn, with its compression data known
			EndPass(EndReason::Other);
			layer = FindSurface(0x100000);
			// The other frame's image at the same address, drawn after it: what the address shows now (128x128, its texels
			// 0x11111111).
			auto* td           = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:128 height:128 mipmapped:NO];
			td.usage           = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
			td.storageMode     = MTLStorageModePrivate;
			g_newest[0x100000] = [PsmTest::Device() newTextureWithDescriptor:td];
			auto* fill                            = [MTLRenderPassDescriptor renderPassDescriptor];
			fill.colorAttachments[0].texture      = g_newest[0x100000];
			fill.colorAttachments[0].loadAction   = MTLLoadActionClear;
			fill.colorAttachments[0].storeAction  = MTLStoreActionStore;
			fill.colorAttachments[0].clearColor   = MTLClearColorMake(0x11 / 255.0, 0x11 / 255.0, 0x11 / 255.0, 0x11 / 255.0);
			[[cb renderCommandEncoderWithDescriptor:fill] endEncoding];
			if (c == Case::OtherSize) {
				// The T# names the data, but the texture is no longer the size the clear was for.
				g_textures[0x100000] = layer = [PsmTest::Device() newTextureWithDescriptor:td];
			}
			PSM_CHECK(FindSurface(0x100000) != layer);
			// The first image's data cleared; then a T# samples it.
			NoteMetadataWrite(0x700000, 0x10000, true, 0);
			if (c != Case::NotNamed) {
				g_named_meta[(__bridge const void*)layer] = 0x700000;
			}
			const int  begins   = g_begins;
			const auto textures = g_textures.size();
			NoteSampled(layer);
			made = g_begins - begins;
			PSM_EQ(g_textures.size(), textures); // nothing made or found by its address
			[BlitEncoder() copyFromTexture:layer
			                   sourceSlice:0
			                   sourceLevel:0
			                  sourceOrigin:MTLOriginMake(0, 0, 0)
			                    sourceSize:MTLSizeMake(64, 64, 1)
			                      toBuffer:out
			             destinationOffset:0
			        destinationBytesPerRow:256
			      destinationBytesPerImage:256 * 64];
			[g_blit copyFromTexture:g_newest[0x100000]
			            sourceSlice:0
			            sourceLevel:0
			           sourceOrigin:MTLOriginMake(0, 0, 0)
			             sourceSize:MTLSizeMake(128, 128, 1)
			               toBuffer:newer
			      destinationOffset:0
			 destinationBytesPerRow:512
			destinationBytesPerImage:512 * 128];
			[g_blit endEncoding];
			g_blit = nil;
			g_cb   = nil;
		}));
		PSM_EQ(made, clear ? 1 : 0);
		const auto* px = static_cast<const uint32_t*>(out.contents);
		if (clear) {
			PSM_EQ(px[0], 0xff445566u);
			PSM_EQ(px[64 * 64 - 1], 0xff445566u);
		} else {
			PSM_CHECK(px[0] != 0xff445566u);
		}
		const auto* other = static_cast<const uint32_t*>(newer.contents);
		PSM_EQ(other[0], 0x11111111u); // the image the address shows is never touched
		PSM_EQ(other[128 * 128 - 1], 0x11111111u);
		PSM_EQ(GetTargetCounters().sampled_clears, clear ? 1u : 0u);
	}
	SetClearOwnForTest(false);
}

PSM_TEST(fill_words) {
	double v[4];
	PSM_CHECK(DecodeFillWord(MTLPixelFormatRGBA8Unorm, 0x000000ffu, v));
	PSM_NEAR(v[0], 1.0, 0);
	PSM_NEAR(v[3], 0.0, 0);
	PSM_CHECK(DecodeFillWord(MTLPixelFormatRGBA16Float, 0x3c003800u, v));
	PSM_NEAR(v[0], 0.5, 0);
	PSM_NEAR(v[1], 1.0, 0);
	PSM_NEAR(v[2], 0.5, 0);
	PSM_NEAR(v[3], 1.0, 0);
	PSM_CHECK(!DecodeFillWord(MTLPixelFormatRGBA16Float, 0x7c007c00u, v));
	PSM_CHECK(!DecodeFillWord(MTLPixelFormatR8Unorm, 0x00ff00ffu, v));
	PSM_CHECK(DecodeFillWord(MTLPixelFormatR8Unorm, 0xffffffffu, v));
	PSM_CHECK(DecodeFillWord(MTLPixelFormatDepth32Float, 0x3f800000u, v));
	PSM_NEAR(v[0], 1.0, 0);
	PSM_CHECK(!DecodeFillWord(MTLPixelFormatDepth32Float, 0x40000000u, v));
	PSM_CHECK(DecodeFillWord(MTLPixelFormatRGBA32Float, 0x3f800000u, v));
	PSM_NEAR(v[3], 1.0, 0);
	PSM_CHECK(!DecodeFillWord(MTLPixelFormatBC1_RGBA, 0, v));
}

// A compute/DMA fill of a surface's memory becomes a clear.
PSM_TEST(surface_fill_clears) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Reset();
	id<MTLBuffer> out = PsmTest::Buffer(nullptr, 256 * 256 * 4);
	const auto    copy = ^{
		id<MTLTexture> shown = FindFlipSource(0x100000, 256, 250); // may begin a pass
		EndPass(EndReason::Blit);
		[BlitEncoder() copyFromTexture:shown
		                   sourceSlice:0
		                   sourceLevel:0
		                  sourceOrigin:MTLOriginMake(0, 0, 0)
		                    sourceSize:MTLSizeMake(256, 250, 1)
		                      toBuffer:out
		             destinationOffset:0
		        destinationBytesPerRow:1024
		      destinationBytesPerImage:1024 * 250];
		[g_blit endEncoding];
		g_blit = nil;
	};
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		HW::Context hw;
		Set(hw, 0, Color(0x100000, 256, 250));
		Set(hw, 1, Color(0x300000, 256, 250));
		hw.SetDepthRenderTarget(Depth(0x200000, 256, 250));
		DepthOn(hw, true);
		Masks(hw, 0xff);
		// No surface yet: the fill runs.
		PSM_CHECK(!ConsumeSurfaceFill(0x100000, 0x40000, 0xff112233u));
		(void)BeginOrContinue(BuildPass(hw));
		// Exactly the surface (128-row blocks): consumed, and the next pass clears it.
		PSM_CHECK(ConsumeSurfaceFill(0x100000, 0x40000, 0xff112233u));
		PSM_CHECK(BeginOrContinue(BuildPass(hw)).new_pass);
		PSM_EQ(static_cast<int>(g_last_pass.colorAttachments[0].loadAction), static_cast<int>(MTLLoadActionClear));
		PSM_EQ(static_cast<int>(g_last_pass.colorAttachments[1].loadAction), static_cast<int>(MTLLoadActionLoad));
		PSM_CHECK(!BeginOrContinue(BuildPass(hw)).new_pass);
		// Too small, a word that is no depth, a range over two surfaces: the fill runs; what it
		// covers is cleared all the same.
		PSM_CHECK(!ConsumeSurfaceFill(0x100000, 0x8000, 0));
		PSM_CHECK(!ConsumeSurfaceFill(0x200000, 0x40000, 0x40000000u));
		PSM_CHECK(!BeginOrContinue(BuildPass(hw)).new_pass);
		PSM_CHECK(!ConsumeSurfaceFill(0x100000, 0x240000, 0x3f000000u));
		PSM_CHECK(BeginOrContinue(BuildPass(hw)).new_pass);
		PSM_EQ(static_cast<int>(g_last_pass.colorAttachments[1].loadAction), static_cast<int>(MTLLoadActionClear));
		PSM_EQ(static_cast<int>(g_last_pass.depthAttachment.loadAction), static_cast<int>(MTLLoadActionClear));
		PSM_NEAR(g_last_pass.depthAttachment.clearDepth, 0.5, 0);
		// Sampled before it is bound again.
		PSM_CHECK(ConsumeSurfaceFill(0x100000, 0x40000, 0xff445566u));
		const int begins = g_begins;
		NoteSampled(FindSurface(0x100000));
		PSM_EQ(g_begins, begins + 1);
		// ... and shown.
		PSM_CHECK(ConsumeSurfaceFill(0x100000, 0x40000, 0xff778899u));
		copy();
		EndPass(EndReason::Other);
		g_cb = nil;
	}));
	const auto* px = static_cast<const uint32_t*>(out.contents);
	PSM_EQ(px[0], 0xff778899u);
	PSM_EQ(px[256 * 250 - 1], 0xff778899u);
	PSM_EQ(GetTargetCounters().fills_consumed, 3u);
}

// raylive 12-15: one place holds a target (RGBA8 here, the last acquired there) and a kernel's storage image of another
// format (RG11B10) in turn. A zero fill of the place is armed; the kernel's storage image is the newest write there when its
// bind (NoteSampled) makes the fill. The clear goes into the storage image, and that image - not the last acquired target -
// must stay the newest, or the kernel's output is sampled from the other format's texture (pink noise every second frame).
PSM_TEST(a_fill_made_into_a_storage_image_marks_that_image) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Reset();
	g_mark_makes_newest = true;
	MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
	                                                                              width:64
	                                                                             height:64
	                                                                          mipmapped:NO];
	td.usage       = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
	td.storageMode = MTLStorageModePrivate;
	id<MTLTexture> storage = [PsmTest::Device() newTextureWithDescriptor:td];
	id<MTLBuffer>  out     = PsmTest::Buffer(nullptr, 64 * 64 * 4);
	__block int begins_at_bind = 0, marks_before = 0;
	__block id<MTLTexture> sampled = nil, target = nil;
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		HW::Context hw;
		Set(hw, 0, Color(0x100000, 64, 64));
		Masks(hw, 0xf);
		(void)BeginOrContinue(BuildPass(hw)); // the target of the place: acquired last there
		EndPass(EndReason::Other);
		target = g_textures[0x100000];
		PSM_CHECK(ConsumeSurfaceFill(0x100000, 0x4000, 0)); // the frame heap's zero fill: armed
		g_newest[0x100000] = storage;                       // the kernel's storage lookup: newest write of the place
		const int begins   = g_begins;
		marks_before       = g_written[0x100000];
		NoteSampled(storage); // its bind makes the fill, before the dispatch
		begins_at_bind = g_begins - begins;
		// The kernel writes it (a clear to 1.0 stands in for the dispatch).
		MTLRenderPassDescriptor* rp        = [MTLRenderPassDescriptor renderPassDescriptor];
		rp.colorAttachments[0].texture     = storage;
		rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		rp.colorAttachments[0].clearColor  = MTLClearColorMake(1.0, 1.0, 1.0, 1.0);
		[[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
		// Its output is sampled: the newest image of the place.
		sampled = FindSurface(0x100000);
		NoteSampled(sampled); // nothing left to make
		EndPass(EndReason::Blit);
		[BlitEncoder() copyFromTexture:sampled
		                   sourceSlice:0
		                   sourceLevel:0
		                  sourceOrigin:MTLOriginMake(0, 0, 0)
		                    sourceSize:MTLSizeMake(64, 64, 1)
		                      toBuffer:out
		             destinationOffset:0
		        destinationBytesPerRow:256
		      destinationBytesPerImage:256 * 64];
		[g_blit endEncoding];
		g_blit = nil;
		g_cb   = nil;
	}));
	PSM_EQ(begins_at_bind, 1);                      // the fill is made at the storage bind
	PSM_CHECK(!SurfaceFillPending(0x100000));
	PSM_CHECK(sampled == storage);                  // the kernel's image is still the newest
	PSM_CHECK(sampled != target);
	PSM_EQ(g_written[0x100000], marks_before);      // the last acquired target was not marked again
	const auto* px = static_cast<const uint32_t*>(out.contents);
	PSM_CHECK(px[0] != 0u && px[64 * 64 - 1] != 0u); // the kernel's texels, not the fill's zeros
}

// NPS5_PSM_META_OVER_FILL=1 (rayflick3 12-13): an image whose compression data says "cleared" while a fill of its memory is
// armed shows the clear colour (the hardware reads it through that data), in a pass that takes both and when it is sampled.
// Off: the fill's word is made last (a 0,0,0,1 layer became 0,0,0,0: one title's dark frames).
PSM_TEST(a_compression_clear_wins_over_an_armed_fill) {
	if (PsmTest::Device() == nil) {
		return;
	}
	for (const int on: {0, 1}) {
		SetMetaOverFillForTest(on);
		// A pass of the target takes both.
		Reset();
		PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
			g_cb = cb;
			HW::Context hw;
			auto rt                         = Color(0x100000, 64, 64);
			rt.info.cmask_fast_clear_enable = true;
			rt.cmask.addr                   = 0x700000;
			rt.clear_word0.word0            = 0xff445566u;
			Set(hw, 0, rt);
			Masks(hw, 0xf);
			(void)BeginOrContinue(BuildPass(hw));
			EndPass(EndReason::Other);
			(void)ConsumeSurfaceFill(0x100000, 0x4000, 0); // the game zero-fills its memory ...
			PSM_CHECK(SurfaceFillPending(0x100000));
			NoteMetadataWrite(0x700000, 0x10000, true, 0); // ... and clears its compression data
			PSM_CHECK(BeginOrContinue(BuildPass(hw)).new_pass);
			PSM_EQ(static_cast<int>(g_last_pass.colorAttachments[0].loadAction), static_cast<int>(MTLLoadActionClear));
			PSM_NEAR(g_last_pass.colorAttachments[0].clearColor.alpha, on ? 1.0 : 0.0, 0);
			PSM_CHECK(!SurfaceFillPending(0x100000)); // taken in both cases
			EndPass(EndReason::Other);
			g_cb = nil;
		}));
		PSM_EQ(GetTargetCounters().meta_over_fill, on ? 1u : 0u);
		// Sampled through a T# that names the data, in its own texture (another image is the newest at the address until the
		// clear is made): the clear colour stays.
		SetClearOwnForTest(true);
		Reset();
		g_named_meta.clear();
		id<MTLBuffer>          out   = PsmTest::Buffer(nullptr, 64 * 64 * 4);
		__block id<MTLTexture> layer = nil;
		PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
			g_cb = cb;
			HW::Context hw;
			auto rt                         = Color(0x100000, 64, 64);
			rt.info.cmask_fast_clear_enable = true;
			rt.cmask.addr                   = 0x700000;
			rt.clear_word0.word0            = 0xff445566u;
			Set(hw, 0, rt);
			Masks(hw, 0xf);
			(void)BeginOrContinue(BuildPass(hw));
			EndPass(EndReason::Other);
			layer = FindSurface(0x100000);
			auto* td           = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
			td.usage           = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
			td.storageMode     = MTLStorageModePrivate;
			g_newest[0x100000] = [PsmTest::Device() newTextureWithDescriptor:td];
			(void)ConsumeSurfaceFill(0x100000, 0x4000, 0);
			PSM_CHECK(SurfaceFillPending(0x100000));
			NoteMetadataWrite(0x700000, 0x10000, true, 0);
			g_named_meta[(__bridge const void*)layer] = 0x700000;
			g_mark_makes_newest                       = true;
			NoteSampled(layer);
			PSM_CHECK(FindSurface(0x100000) == layer);
			PSM_CHECK(!SurfaceFillPending(0x100000)); // dropped (on) or made over the clear (off)
			EndPass(EndReason::Blit);
			[BlitEncoder() copyFromTexture:layer
			                   sourceSlice:0
			                   sourceLevel:0
			                  sourceOrigin:MTLOriginMake(0, 0, 0)
			                    sourceSize:MTLSizeMake(64, 64, 1)
			                      toBuffer:out
			             destinationOffset:0
			        destinationBytesPerRow:256
			      destinationBytesPerImage:256 * 64];
			[g_blit endEncoding];
			g_blit = nil;
			g_cb   = nil;
		}));
		const auto* px = static_cast<const uint32_t*>(out.contents);
		PSM_EQ(px[0], on ? 0xff445566u : 0u);
		PSM_EQ(px[64 * 64 - 1], on ? 0xff445566u : 0u);
		PSM_EQ(GetTargetCounters().meta_over_fill, on ? 1u : 0u);
		SetClearOwnForTest(false);
	}
	SetMetaOverFillForTest(-1);
}

// NPS5_PSM_FILL_SUPERSEDE=1 (rayflick 12-13): a fill armed for the targets inside it ends where the GPU writes another image
// over that memory afterwards (a frame heap that the next frame lays out anew): the fill is no longer the last writer there.
PSM_TEST(an_image_written_over_an_armed_fill_ends_it) {
	if (PsmTest::Device() == nil) {
		return;
	}
	setenv("NPS5_PSM_FILL_SUPERSEDE", "1", 1);
	Reset();
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		HW::Context hw;
		Set(hw, 0, Color(0x100000, 256, 250));
		Set(hw, 1, Color(0x300000, 256, 250));
		Masks(hw, 0xff);
		(void)BeginOrContinue(BuildPass(hw)); // both are targets now
		EndPass(EndReason::Other);
		// One zero fill over both: the second is a target inside it ("others").
		(void)ConsumeSurfaceFill(0x100000, 0x240000, 0);
		PSM_CHECK(SurfaceFillPending(0x100000) && SurfaceFillPending(0x300000));
		// The image at its own start is no other: nothing ends.
		PSM_EQ(NoteImageWritten(0x300000, 0x40000), 0u);
		PSM_CHECK(SurfaceFillPending(0x300000));
		// Another image drawn over the second one's memory: its arm ends, the first one's stays (no overlap).
		PSM_EQ(NoteImageWritten(0x2f0000, 0x20000), 1u);
		PSM_CHECK(!SurfaceFillPending(0x300000) && SurfaceFillPending(0x100000));
		// Its next pass loads what it has.
		PSM_CHECK(BeginOrContinue(BuildPass(hw)).new_pass);
		PSM_EQ(static_cast<int>(g_last_pass.colorAttachments[1].loadAction), static_cast<int>(MTLLoadActionLoad));
		PSM_EQ(static_cast<int>(g_last_pass.colorAttachments[0].loadAction), static_cast<int>(MTLLoadActionClear));
		EndPass(EndReason::Other);
		g_cb = nil;
	}));
	unsetenv("NPS5_PSM_FILL_SUPERSEDE");
}

PSM_TEST(eliminate_and_resolve) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Reset();
	id<MTLBuffer> out = PsmTest::Buffer(nullptr, 64 * 64 * 4);
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		HW::Context hw;
		auto src                  = Color(0x100000, 64, 64);
		src.attrib.num_samples    = 2;
		src.attrib.num_fragments  = 2;
		src.info.dcc_compression_enable = true;
		src.dcc_addr.addr         = 0x800000;
		src.clear_word0.word0     = 0x80402010u;
		Set(hw, 0, src);
		Set(hw, 1, Color(0x200000, 64, 64));
		Masks(hw, 0xf);
		NoteMetadataWrite(0x800000, 0x10000, true, 0x20202020);
		hw.SetColorControl({2, 0xcc}); // eliminate: materializes the pending clear
		PSM_CHECK(ConsumeTargetOp(hw));
		PSM_EQ(g_begins, 1);
		hw.SetColorControl({3, 0xcc}); // resolve 0 -> 1
		PSM_CHECK(ConsumeTargetOp(hw));
		PSM_EQ(g_begins, 2);
		[BlitEncoder() copyFromTexture:FindSurface(0x200000)
		                   sourceSlice:0
		                   sourceLevel:0
		                  sourceOrigin:MTLOriginMake(0, 0, 0)
		                    sourceSize:MTLSizeMake(64, 64, 1)
		                      toBuffer:out
		             destinationOffset:0
		        destinationBytesPerRow:256
		      destinationBytesPerImage:256 * 64];
		[g_blit endEncoding];
		g_blit = nil;
		g_cb   = nil;
	}));
	PSM_EQ(static_cast<const uint32_t*>(out.contents)[100], 0x80402010u);
	PSM_EQ(GetTargetCounters().eliminates, 1u);
	PSM_EQ(GetTargetCounters().resolves, 1u);
}

PSM_TEST(full_overwrite_state) {
	HW::Context hw;
	Set(hw, 0, Color(0x100000, 256, 128));
	Masks(hw, 0xf);
	hw.SetViewportScaleOffset(0, 128, 128, -64, 64, 1, 0);
	auto p = BuildPass(hw);
	PSM_CHECK(FullOverwriteState(hw, p));
	hw.SetGenericScissor(0, 0, 255, 128, false);
	PSM_CHECK(!FullOverwriteState(hw, p));
	hw.SetGenericScissor(0, 0, 256, 128, false);
	HW::BlendControl blend;
	blend.enable = true;
	hw.SetBlendControl(0, blend);
	PSM_CHECK(!FullOverwriteState(hw, p));
	hw.SetBlendControl(0, {});
	hw.SetViewportScaleOffset(0, 64, 64, -64, 64, 1, 0);
	PSM_CHECK(!FullOverwriteState(hw, p));
	hw.SetViewportScaleOffset(0, 128, 128, -64, 64, 1, 0);
	hw.SetShaderMask(0x7);
	hw.SetTargetOutputMode(0, 4);
	PSM_CHECK(!FullOverwriteState(hw, BuildPass(hw)));
}

// Load + DontCare of an attachment nothing wrote keeps its memory (compressed depth and colour).
PSM_TEST(unwritten_is_kept_without_store) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) {
		return;
	}
	Reset();
	constexpr NSUInteger N   = 1024;
	id<MTLLibrary>       lib = PsmTest::Library(
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "vertex float4 v(uint i [[vertex_id]]) { float2 p = float2((i << 1) & 2, i & 2) * 2 - 1; return float4(p, 0.5, 1); }\n"
         "vertex float4 tri(uint i [[vertex_id]]) { return float4(i == 1 ? 1 : -1, i == 2 ? 1 : -1, 0.75, 1); }\n"
         "fragment float4 f(float4 p [[position]]) { return float4(fract(p.x / 7), fract(p.y / 5), 0.5, 1); }\n");
	const auto pipeline = [&](NSString* vs, bool color, bool mask) {
		MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
		d.vertexFunction               = [lib newFunctionWithName:vs];
		d.fragmentFunction             = color ? [lib newFunctionWithName:@"f"] : nil;
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
		d.colorAttachments[0].writeMask   = mask ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
		d.depthAttachmentPixelFormat      = MTLPixelFormatDepth32Float;
		NSError* error = nil;
		id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:d error:&error];
		PSM_CHECK(state != nil);
		return state;
	};
	id<MTLRenderPipelineState> draw = pipeline(@"tri", true, true);
	id<MTLRenderPipelineState> none = pipeline(@"v", true, false);
	MTLDepthStencilDescriptor* dd   = [MTLDepthStencilDescriptor new];
	dd.depthCompareFunction         = MTLCompareFunctionAlways;
	dd.depthWriteEnabled            = YES;
	id<MTLDepthStencilState> write  = [device newDepthStencilStateWithDescriptor:dd];
	dd.depthWriteEnabled            = NO;
	id<MTLDepthStencilState> test   = [device newDepthStencilStateWithDescriptor:dd];
	id<MTLBuffer> before = PsmTest::Buffer(nullptr, N * N * 8);
	id<MTLBuffer> after  = PsmTest::Buffer(nullptr, N * N * 8);
	const auto copy = ^(id<MTLBuffer> to) {
		for (int plane = 0; plane < 2; plane++) {
			[BlitEncoder() copyFromTexture:FindSurface(plane == 0 ? 0x100000 : 0x300000)
			                   sourceSlice:0
			                   sourceLevel:0
			                  sourceOrigin:MTLOriginMake(0, 0, 0)
			                    sourceSize:MTLSizeMake(N, N, 1)
			                      toBuffer:to
			             destinationOffset:plane * N * N * 4
			        destinationBytesPerRow:N * 4
			      destinationBytesPerImage:N * N * 4];
		}
		[g_blit endEncoding];
		g_blit = nil;
	};
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		HW::Context hw;
		Set(hw, 0, Color(0x100000, N, N));
		hw.SetDepthRenderTarget(Depth(0x300000, N, N));
		DepthOn(hw, true);
		Masks(hw, 0xf);
		g_next_fresh = true;
		id<MTLRenderCommandEncoder> e = BeginOrContinue(BuildPass(hw)).encoder;
		g_next_fresh = false;
		[e setRenderPipelineState:draw];
		[e setDepthStencilState:write];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		EndPass(EndReason::Other);
		copy(before);
		// A pass that writes neither: colour attached by merging only, depth tested only.
		const auto stored = GetPassCounters().store_bytes;
		hw.SetRenderTargetMask(0xf);
		DepthOn(hw, false);
		auto p = BuildPass(hw);
		p.color[0].write_mask = 0;
		e = BeginOrContinue(p).encoder;
		[e setRenderPipelineState:none];
		[e setDepthStencilState:test];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		EndPass(EndReason::Other);
		PSM_EQ(GetPassCounters().store_bytes, stored);
		copy(after);
		g_cb = nil;
	}));
	PSM_CHECK(std::memcmp(before.contents, after.contents, N * N * 8) == 0);
	const auto* px = static_cast<const uint32_t*>(before.contents);
	PSM_CHECK(px[N * (N - 4) + 3] != px[N * (N - 4) + 4]); // the triangle's pattern is there
}

// --- NPS5_PSM_DEADRT: dead stores (psm_deadrt.h) -------------------------------------------------------

namespace {
// Colour X alone, then X + Y with a first draw that covers both (no load of X): X's store in the first pass is dead.
// (Each test its own addresses: pass prediction remembers pairs of passes across tests.)
PassInfo DeadRtFirst(HW::Context& hw, uint32_t n, uint64_t x = 0x100000) {
	Set(hw, 0, Color(x, n, n));
	Masks(hw, 0xf);
	return BuildPass(hw);
}
PassInfo DeadRtSecond(HW::Context& hw, uint32_t n, uint64_t x = 0x100000) {
	Set(hw, 0, Color(x, n, n));
	Set(hw, 1, Color(x + 0x100000, n, n));
	Masks(hw, 0xff);
	auto p           = BuildPass(hw);
	p.full_overwrite = true;
	return p;
}
} // namespace

// The census changes nothing; the acting mode leaves out exactly the store the next pass overwrites, and the
// picture is the same bit for bit.
PSM_TEST(deadrt_dead_store_left_out_same_picture) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) {
		return;
	}
	constexpr NSUInteger N   = 512;
	id<MTLLibrary>       lib = PsmTest::Library(
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "vertex float4 full(uint i [[vertex_id]]) { float2 p = float2((i << 1) & 2, i & 2) * 2 - 1; return float4(p, 0.5, 1); }\n"
         "vertex float4 tri(uint i [[vertex_id]]) { return float4(i == 1 ? 1 : -1, i == 2 ? 1 : -1, 0.75, 1); }\n"
         "fragment float4 one(float4 p [[position]]) { return float4(fract(p.x / 7), fract(p.y / 5), 0.5, 1); }\n"
         "struct Two { float4 a [[color(0)]]; float4 b [[color(1)]]; };\n"
         "fragment Two two(float4 p [[position]]) { return {float4(fract(p.y / 3), 0.25, fract(p.x / 11), 1), float4(0.5)}; }\n");
	const auto pipeline = [&](NSString* vs, NSString* fs, int colours) {
		MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
		d.vertexFunction               = [lib newFunctionWithName:vs];
		d.fragmentFunction             = [lib newFunctionWithName:fs];
		for (int i = 0; i < colours; i++) {
			d.colorAttachments[i].pixelFormat = MTLPixelFormatRGBA8Unorm;
		}
		NSError* error = nil;
		id<MTLRenderPipelineState> state = [device newRenderPipelineStateWithDescriptor:d error:&error];
		PSM_CHECK(state != nil);
		return state;
	};
	id<MTLRenderPipelineState> first  = pipeline(@"tri", @"one", 1);
	id<MTLRenderPipelineState> second = pipeline(@"full", @"two", 2);
	id<MTLBuffer>              out[3];
	uint64_t                   stored[3] {};
	for (int mode = 0; mode < 3; mode++) {
		Reset();
		SetDeadRtForTest(mode);
		const uint64_t stored_before = GetPassCounters().store_bytes;
		out[mode]         = PsmTest::Buffer(nullptr, N * N * 4);
		id<MTLBuffer> buf = out[mode];
		PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
			g_cb = cb;
			HW::Context hw;
			g_next_fresh = true;
			id<MTLRenderCommandEncoder> e = BeginOrContinue(DeadRtFirst(hw, N)).encoder;
			g_next_fresh = false;
			[e setRenderPipelineState:first];
			[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			e = BeginOrContinue(DeadRtSecond(hw, N)).encoder;
			PSM_EQ(static_cast<int>(g_last_pass.colorAttachments[0].loadAction), static_cast<int>(MTLLoadActionDontCare));
			[e setRenderPipelineState:second];
			[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			EndPass(EndReason::Commit);
			[BlitEncoder() copyFromTexture:FindSurface(0x100000)
			                   sourceSlice:0
			                   sourceLevel:0
			                  sourceOrigin:MTLOriginMake(0, 0, 0)
			                    sourceSize:MTLSizeMake(N, N, 1)
			                      toBuffer:buf
			             destinationOffset:0
			        destinationBytesPerRow:N * 4
			      destinationBytesPerImage:N * N * 4];
			[g_blit endEncoding];
			g_blit = nil;
			g_cb   = nil;
		}));
		stored[mode]   = GetPassCounters().store_bytes - stored_before;
		const auto c   = GetDeadRtCounts();
		PSM_EQ(c.broken, 0u);
		if (mode == 0) {
			PSM_EQ(c.stores, 0u); // off: nothing counted
		} else {
			PSM_EQ(c.dead_next, 1u);
			PSM_EQ(c.dead_next_bytes, uint64_t {N} * N * 4);
			PSM_EQ(c.acted_bytes, mode == 2 ? uint64_t {N} * N * 4 : 0u);
		}
	}
	SetDeadRtForTest(-1);
	PSM_EQ(stored[1], stored[0]);
	PSM_EQ(stored[2], stored[0] - uint64_t {N} * N * 4);
	PSM_CHECK(std::memcmp(out[0].contents, out[1].contents, N * N * 4) == 0);
	PSM_CHECK(std::memcmp(out[0].contents, out[2].contents, N * N * 4) == 0);
	const auto* px = static_cast<const uint32_t*>(out[0].contents);
	PSM_CHECK(px[3] != px[N * 3]); // the second pass's pattern
}

// Every way the store stays: a read between the passes (copy, readback, resolve, sampling), a next pass that does not
// cover it or loads it, the next draw sampling it, dispatches held for the pass.
PSM_TEST(deadrt_stores_that_stay) {
	if (PsmTest::Device() == nil) {
		return;
	}
	constexpr uint32_t N = 64;
	uint64_t           x   = 0x1000000; // X; Y at X + 1 MiB; each case its own (pass prediction): x += before each
	const auto         run = [&](void (^between)(HW::Context&), void (^next)(HW::Context&, PassInfo&)) {
        Reset();
        SetDeadRtForTest(2);
        __block DeadRt::Counts counts;
        PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
			g_cb = cb;
			HW::Context hw;
			g_next_fresh = true;
			const auto first = BeginOrContinue(DeadRtFirst(hw, N, x)).serial;
			g_next_fresh = false;
			between(hw);
			auto p = DeadRtSecond(hw, N, x);
			next(hw, p);
			PSM_CHECK(BeginOrContinue(p).serial != first);
			EndPass(EndReason::Commit);
			[g_blit endEncoding];
			g_blit = nil;
			g_cb   = nil;
		}));
        counts = GetDeadRtCounts();
        SetDeadRtForTest(-1);
        return counts;
	};
	const auto none = ^(HW::Context&, PassInfo&) {};
	const auto nothing = ^(HW::Context&) {};
	// The base case is dead.
	x += 0x400000;
	PSM_EQ(run(nothing, none).dead_next, 1u);
	// A copy / readback / resolve between (psmtex says so; the pass ends for the blit).
	x += 0x400000;
	auto c = run(^(HW::Context&) {
		EndPass(EndReason::Blit);
		NoteTargetRead(FindSurface(x));
	}, none);
	PSM_EQ(c.dead_next, 0u);
	PSM_EQ(c.live, 1u);
	PSM_EQ(c.acted, 0u);
	x += 0x400000;
	c = run(^(HW::Context&) { EndPass(EndReason::Resolve); }, none); // the pass ended first: nothing proved
	PSM_EQ(c.dead_next, 0u);
	PSM_EQ(c.dead_later, 1u); // (the census still sees it overwritten)
	// The next draw samples it: a feedback end, no proof.
	x += 0x400000;
	c = run(^(HW::Context&) { NoteSampled(FindSurface(x)); }, none);
	PSM_EQ(c.dead_next + c.acted, 0u);
	// The next pass covers a part of it, or loads it.
	x += 0x400000;
	c = run(nothing, ^(HW::Context&, PassInfo& p) { p.width = N / 2; });
	PSM_EQ(c.dead_next, 0u);
	x += 0x400000;
	c = run(nothing, ^(HW::Context&, PassInfo& p) { p.full_overwrite = false; });
	PSM_EQ(c.dead_next, 0u);
	PSM_EQ(c.live, 1u);
	// Dispatches held for the open pass would run between the two.
	x += 0x400000;
	c = run(^(HW::Context&) { Sync::g_held = true; }, none);
	Sync::g_held = false;
	PSM_EQ(c.dead_next, 0u);
	// The next draw samples another texture: still dead.
	x += 0x400000;
	c = run(^(HW::Context&) {
		g_next_fresh = true;
		SurfaceDesc other;
		other.address = 0x700000;
		other.width   = N;
		other.height  = N;
		NoteSampled(AcquireTarget(other, nullptr));
		g_next_fresh = false;
	}, none);
	PSM_EQ(c.dead_next, 1u);
	PSM_EQ(c.broken, 0u);
}

// Depth and stencil: a depth clear over a pass that wrote both proves only the depth store dead.
PSM_TEST(deadrt_depth_cleared_stencil_kept) {
	if (PsmTest::Device() == nil) {
		return;
	}
	Reset();
	SetDeadRtForTest(2);
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		HW::Context hw;
		hw.SetDepthRenderTarget(Depth(0x300000, 128, 128, 0x400000));
		DepthOn(hw, true);
		Masks(hw, 0);
		auto p = BuildPass(hw);
		PSM_CHECK(p.depth.bound && p.depth.has_stencil);
		p.depth.stencil_write = true;
		g_next_fresh = true;
		(void)BeginOrContinue(p);
		g_next_fresh = false;
		p.depth.depth_clear   = true; // the next draw clears depth only
		p.depth.stencil_write = false;
		PSM_CHECK(BeginOrContinue(p).new_pass);
		PSM_EQ(static_cast<int>(g_last_pass.depthAttachment.loadAction), static_cast<int>(MTLLoadActionClear));
		PSM_EQ(static_cast<int>(g_last_pass.stencilAttachment.loadAction), static_cast<int>(MTLLoadActionLoad));
		EndPass(EndReason::Commit);
		g_cb = nil;
	}));
	const auto c = GetDeadRtCounts();
	PSM_EQ(c.dead_next, 1u);
	PSM_EQ(c.dead_next_bytes, 128u * 128u * 4u);
	PSM_EQ(c.live, 1u); // the stencil, loaded by the next pass
	PSM_EQ(c.broken, 0u);
	SetDeadRtForTest(-1);
}

// A store overwritten only after another pass: counted as dead later, never acted on; sampled in between: live.
PSM_TEST(deadrt_census_later) {
	if (PsmTest::Device() == nil) {
		return;
	}
	for (int sample = 0; sample < 2; sample++) {
		Reset();
		SetDeadRtForTest(2);
		PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
			g_cb = cb;
			HW::Context hw;
			g_next_fresh = true;
			(void)BeginOrContinue(DeadRtFirst(hw, 64, 0x2100000));
			Set(hw, 0, Color(0x500000, 64, 64)); // a pass on something else
			(void)BeginOrContinue(BuildPass(hw));
			g_next_fresh = false;
			if (sample != 0) {
				NoteSampled(FindSurface(0x2100000)); // that pass's draw samples the first target
			}
			(void)BeginOrContinue(DeadRtSecond(hw, 64, 0x2100000));
			EndPass(EndReason::Commit);
			g_cb = nil;
		}));
		const auto c = GetDeadRtCounts();
		PSM_EQ(c.acted, 0u);
		PSM_EQ(c.stores, 4u);
		PSM_EQ(c.dead_later, sample == 0 ? 1u : 0u);
		PSM_EQ(c.live, sample == 0 ? 0u : 1u);
		char line[1024];
		PSM_CHECK(FormatPassStats(line, sizeof(line), 1) > 0);
		PSM_CHECK(std::string(line).find("deadrt: stored") != std::string::npos);
		SetDeadRtForTest(-1);
	}
}

PSM_TEST_MAIN()
