// psm_dump.mm: pictures of every kind of texture a pass or a kernel can write. A view of the wrong kind stops the app
// (Metal's own check), so a kind that cannot be pictured has to be left out.
// psm-src: src/graphics/psm/psm_dump.mm
#include "psm_test.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_dump.h"
#include "graphics/psm/psm_sync.h"

#include <sys/stat.h>
#include <string>
#include <vector>
#include <unistd.h>

namespace {
id<MTLCommandBuffer> g_cb = nil;
}

namespace Libs::Graphics::Psm {
Counters& GetCounters() noexcept {
	static Counters counters;
	return counters;
}
id<MTLDevice> Device() noexcept {
	return PsmTest::Device();
}
id<MTLCommandBuffer> CommandBuffer() {
	return g_cb;
}
void EndEncoders() {}
namespace Sync {
void OnComputeEncoderBegin(id<MTLComputeCommandEncoder>) {}
void OnComputeEncoderEnd(id<MTLComputeCommandEncoder>) {}
} // namespace Sync
namespace Compute {
id<MTLComputePipelineState> BuiltinPipeline(const char*, NSString* source, NSString* function) {
	NSError* error = nil;
	return [Device() newComputePipelineStateWithFunction:[PsmTest::Library(source) newFunctionWithName:function]
	                                               error:&error];
}
} // namespace Compute
} // namespace Libs::Graphics::Psm

using namespace Libs::Graphics::Psm;

namespace {

id<MTLTexture> Texture(MTLTextureType type, MTLPixelFormat format, uint32_t size, uint32_t depth, uint32_t layers,
                       uint32_t samples = 1, bool read = true) {
	auto* d           = [MTLTextureDescriptor new];
	d.textureType     = type;
	d.pixelFormat     = format;
	d.width           = size;
	d.height          = size;
	d.depth           = depth;
	d.arrayLength     = layers;
	d.sampleCount     = samples;
	d.mipmapLevelCount = samples == 1 ? 2 : 1;
	d.storageMode     = MTLStorageModePrivate;
	d.usage           = MTLTextureUsageRenderTarget | (read ? MTLTextureUsageShaderRead : 0);
	return [Device() newTextureWithDescriptor:d];
}

std::string Folder() {
	static const std::string path = [] {
		char text[] = "/tmp/psm_dump_test.XXXXXX";
		return std::string(mkdtemp(text));
	}();
	return path;
}

bool Written(const char* name) {
	struct stat info {};
	return ::stat((Folder() + name).c_str(), &info) == 0 && info.st_size > 54;
}

// A pass that clears the texture, with its picture.
void Pass(id<MTLTexture> texture, uint32_t level, uint32_t slice, bool depth) {
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb                        = cb;
		MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
		if (depth) {
			rp.depthAttachment.texture     = texture;
			rp.depthAttachment.slice       = slice;
			rp.depthAttachment.level       = level;
			rp.depthAttachment.loadAction  = MTLLoadActionClear;
			rp.depthAttachment.storeAction = MTLStoreActionStore;
		} else {
			auto* c       = rp.colorAttachments[0];
			c.texture     = texture;
			c.level       = level;
			c.loadAction  = MTLLoadActionClear;
			c.storeAction = MTLStoreActionStore;
			(texture.textureType == MTLTextureType3D ? (c.depthPlane = slice) : (c.slice = slice));
		}
		id<MTLRenderCommandEncoder> encoder = [cb renderCommandEncoderWithDescriptor:rp];
		DumpPassBegin(rp);
		[encoder endEncoding];
		DumpPassEnd(cb);
	}));
}

} // namespace

PSM_TEST(every_kind_of_target) {
	if (Device() == nil) return;
	setenv("NPS5_PSM_DUMP_PASSES", "0", 1);
	setenv("KYTY_DUMP_DIR", Folder().c_str(), 1);
	Pass(Texture(MTLTextureType2D, MTLPixelFormatRGBA16Float, 256, 1, 1), 0, 0, false);
	Pass(Texture(MTLTextureType3D, MTLPixelFormatRGBA16Float, 256, 24, 1), 0, 5, false); // (what stopped the game)
	Pass(Texture(MTLTextureType3D, MTLPixelFormatR32Uint, 256, 24, 1), 1, 3, false);
	Pass(Texture(MTLTextureType2DArray, MTLPixelFormatRG32Uint, 256, 1, 4), 0, 3, false);
	Pass(Texture(MTLTextureTypeCube, MTLPixelFormatRGBA8Unorm, 256, 1, 1), 1, 5, false);
	Pass(Texture(MTLTextureTypeCubeArray, MTLPixelFormatRGBA8Unorm, 256, 1, 2), 0, 11, false);
	Pass(Texture(MTLTextureType2DArray, MTLPixelFormatDepth32Float, 256, 1, 4), 0, 2, true);
	Pass(Texture(MTLTextureTypeCube, MTLPixelFormatDepth32Float, 256, 1, 1), 0, 2, true);
	// Left out: multisampled, not readable.
	Pass(Texture(MTLTextureType2DMultisample, MTLPixelFormatRGBA8Unorm, 256, 1, 1, 4), 0, 0, false);
	Pass(Texture(MTLTextureType2D, MTLPixelFormatRGBA8Unorm, 256, 1, 1, 1, false), 0, 0, false);
	for (const char* name: {"/p0_00_c0.bmp", "/p0_01_c0.bmp", "/p0_02_c0.bmp", "/p0_03_c0.bmp", "/p0_03_c0.u32",
	                        "/p0_04_c0.bmp", "/p0_05_c0.bmp", "/p0_06_z.bmp", "/p0_06_z.f32", "/p0_07_z.bmp"}) {
		PSM_CHECK(Written(name));
	}
	PSM_CHECK(!Written("/p0_08_c0.bmp"));
	PSM_CHECK(!Written("/p0_09_c0.bmp"));
}

PSM_TEST(views) {
	if (Device() == nil) return;
	auto volume = Texture(MTLTextureType3D, MTLPixelFormatRGBA8Unorm, 64, 8, 1);
	PSM_CHECK(DumpView(volume, 0, 7).textureType == MTLTextureType3D);
	PSM_CHECK(DumpView(volume, 0, 8) == nil);
	PSM_CHECK(DumpView(volume, 1, 4) == nil); // four planes in level 1
	auto cube = Texture(MTLTextureTypeCube, MTLPixelFormatRGBA8Unorm, 64, 1, 1);
	PSM_CHECK(DumpView(cube, 0, 5).textureType == MTLTextureType2D);
	PSM_CHECK(DumpView(cube, 0, 6) == nil);
	auto layers = Texture(MTLTextureType2DArray, MTLPixelFormatRGBA8Unorm, 64, 1, 3);
	PSM_CHECK(DumpView(layers, 1, 2).textureType == MTLTextureType2D);
	PSM_CHECK(DumpView(layers, 1, 3) == nil);
	PSM_CHECK(DumpView(layers, 2, 0) == nil);
	PSM_CHECK(DumpView(Texture(MTLTextureType2DMultisample, MTLPixelFormatRGBA8Unorm, 64, 1, 1, 4), 0, 0) == nil);
}

// The textures a dumped frame samples, compressed ones too (they are sampled, not read). A texture is pictured once.
PSM_TEST(sampled_textures) {
	if (Device() == nil) return;
	setenv("KYTY_DUMP_DIR", Folder().c_str(), 1);
	setenv("NPS5_PSM_DUMP_TEXTURES", "8", 1);
	auto* d        = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC1_RGBA width:64 height:64 mipmapped:YES];
	d.usage        = MTLTextureUsageShaderRead;
	d.storageMode  = MTLStorageModeShared;
	id<MTLTexture> bc = [Device() newTextureWithDescriptor:d];
	std::vector<uint16_t> blocks(16 * 16 * 4);
	for (size_t b = 0; b < 16 * 16; b++) {
		blocks[b * 4 + 0] = 0xf800; // both end points red, every index 0
		blocks[b * 4 + 1] = 0xf800;
	}
	[bc replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:blocks.data() bytesPerRow:16 * 8];
	auto plain = Texture(MTLTextureType2D, MTLPixelFormatRGBA8Unorm, 64, 1, 1);
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		QueueTextureDump(bc, "t_bc");
		QueueTextureDump(bc, "t_bc_again");
		QueueTextureDump(plain, "t_plain");
		DumpTextureQueue();
	}));
	PSM_CHECK(Written("/t_bc.bmp"));
	PSM_CHECK(!Written("/t_bc_again.bmp"));
	PSM_CHECK(Written("/t_plain.bmp"));
	// Only the first dumped frame's.
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		QueueTextureDump(plain, "t_later");
		DumpTextureQueue();
	}));
	PSM_CHECK(!Written("/t_later.bmp"));
}

// NPS5_PSM_DUMP_COUNT: what a picture would show, as numbers over every texel.
PSM_TEST(counts_of_values_that_are_no_numbers) {
	if (Device() == nil) return;
	auto* d       = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:40 height:30 mipmapped:NO];
	d.usage       = MTLTextureUsageShaderRead;
	d.storageMode = MTLStorageModeShared;
	id<MTLTexture> t = [Device() newTextureWithDescriptor:d];
	std::vector<uint16_t> texels(40 * 30 * 4, 0x3c00); // 1.0
	texels[0] = 0x7e00;  // NaN
	texels[5] = 0x7c00;  // infinite
	texels[9] = 0xfc00;  // minus infinite
	texels[13] = 0x7bff; // 65504
	texels[17] = 0xd800; // -128
	[t replaceRegion:MTLRegionMake2D(0, 0, 40, 30) mipmapLevel:0 withBytes:texels.data() bytesPerRow:40 * 8];
	setenv("NPS5_PSM_DUMP_COUNT", "1", 1);
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_cb = cb;
		DumpTexture(t, "counted");
	}));
	unsetenv("NPS5_PSM_DUMP_COUNT");
	const auto c = LastDumpCount();
	PSM_EQ(c.nan, 1u);
	PSM_EQ(c.inf, 2u);
	PSM_EQ(c.huge, 1u);
	PSM_NEAR(c.max, 65504.0, 0.0);
	PSM_CHECK(!Written("/counted.bmp"));
}

// The '=' capture arms the frame drawn after each of its first presents (DumpArmFrame, from DumpFrame's PassesDue): that frame's
// passes are written without NPS5_PSM_DUMP_PASSES, into a folder that did not exist.
PSM_TEST(an_armed_capture_frame_writes_its_passes_into_a_new_folder) {
	if (Device() == nil) return;
	const std::string dir = Folder() + "/capture/nested";
	setenv("KYTY_DUMP_DIR", dir.c_str(), 1);
	GetCounters().presents.store(7, std::memory_order_relaxed);
	DumpArmFrame();
	PSM_CHECK(DumpArmed());
	Pass(Texture(MTLTextureType2D, MTLPixelFormatRGBA8Unorm, 256, 1, 1), 0, 0, false);
	Pass(Texture(MTLTextureType2D, MTLPixelFormatRGBA8Unorm, 256, 1, 1), 0, 0, false);
	struct stat info {};
	for (const char* name: {"/p7_00_c0.bmp", "/p7_01_c0.bmp"}) {
		PSM_CHECK(::stat((dir + name).c_str(), &info) == 0 && info.st_size > 54);
	}
	GetCounters().presents.store(8, std::memory_order_relaxed); // the next frame is not armed
	PSM_CHECK(!DumpArmed());
	Pass(Texture(MTLTextureType2D, MTLPixelFormatRGBA8Unorm, 256, 1, 1), 0, 0, false);
	PSM_CHECK(::stat((dir + "/p8_00_c0.bmp").c_str(), &info) != 0);
	setenv("KYTY_DUMP_DIR", Folder().c_str(), 1);
}

PSM_TEST_MAIN()
