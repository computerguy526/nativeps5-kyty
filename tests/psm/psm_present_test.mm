// The shaders that show a display buffer (psm_present_shader.h): an HDR10 buffer on an SDR window.

#include "graphics/psm/psm_present_shader.h"
#include "psm_test.h"

#include <algorithm>
#include <array>
#include <cmath>

using Libs::Graphics::Psm::PqToSdr;

namespace {

using Color = std::array<float, 3>;

// ST 2084: luminance in nits to the encoded value.
float Encode(double nits) {
	const double m1 = 2610.0 / 16384.0, m2 = 2523.0 / 32.0, c1 = 3424.0 / 4096.0, c2 = 2413.0 / 128.0, c3 = 2392.0 / 128.0;
	const double y = std::pow(nits / 10000.0, m1);
	return static_cast<float>(std::pow((c1 + c2 * y) / (1.0 + c3 * y), m2));
}

double Srgb(double v) {
	return v > 0.0031308 ? 1.055 * std::pow(v, 1.0 / 2.4) - 0.055 : v * 12.92;
}

// The shoulder on a grey of `nits`.
double Grey(double nits, double white = 203, double peak = 1000) {
	const double l = nits / white, w = std::max(peak / white, 1.0);
	return Srgb(std::clamp(l * (1.0 + l / (w * w)) / (1.0 + l), 0.0, 1.0));
}

// One pixel of `color` through a fragment shader into a float target.
Color Show(const char* fragment, const Color& color, const PqToSdr& k) {
	Color         out {-1, -1, -1};
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) {
		return out;
	}
	NSError*       error = nil;
	id<MTLLibrary> lib   = [device newLibraryWithSource:@(Libs::Graphics::Psm::PresentShaderSource) options:nil error:&error];
	PSM_CHECK(lib != nil);
	auto* desc                           = [MTLRenderPipelineDescriptor new];
	desc.vertexFunction                  = [lib newFunctionWithName:@"psm_present_vs"];
	desc.fragmentFunction                = [lib newFunctionWithName:@(fragment)];
	desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
	id<MTLRenderPipelineState> pipeline  = [device newRenderPipelineStateWithDescriptor:desc error:&error];
	PSM_CHECK(pipeline != nil);
	auto* td                = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:1 height:1 mipmapped:NO];
	td.storageMode          = MTLStorageModeShared;
	td.usage                = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
	id<MTLTexture> source   = [device newTextureWithDescriptor:td];
	id<MTLTexture> target   = [device newTextureWithDescriptor:td];
	const float    texel[4] = {color[0], color[1], color[2], 1};
	[source replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:texel bytesPerRow:16];
	id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
	PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		auto* pass                           = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture     = target;
		pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
		pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		id<MTLRenderCommandEncoder> encoder  = [cb renderCommandEncoderWithDescriptor:pass];
		[encoder setRenderPipelineState:pipeline];
		[encoder setFragmentTexture:source atIndex:0];
		[encoder setFragmentSamplerState:sampler atIndex:0];
		[encoder setFragmentBytes:&k length:sizeof(k) atIndex:0];
		[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[encoder endEncoding];
	});
	float result[4] {};
	[target getBytes:result bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0];
	out = {result[0], result[1], result[2]};
	PSM_NEAR(result[3], 1.0, 1e-6);
	return out;
}

} // namespace

PSM_TEST(present_sdr_unchanged) {
	const auto c = Show("psm_present_fs", {0.25f, 0.5f, 0.75f}, {});
	if (PsmTest::Device() == nil) {
		return;
	}
	PSM_NEAR(c[0], 0.25, 1e-5);
	PSM_NEAR(c[1], 0.5, 1e-5);
	PSM_NEAR(c[2], 0.75, 1e-5);
}

PSM_TEST(present_pq_greys) {
	if (PsmTest::Device() == nil) {
		return;
	}
	for (const double nits : {0.0, 0.5, 10.0, 100.0, 203.0, 1000.0, 4000.0}) {
		const float e = Encode(nits);
		const auto  c = Show("psm_present_pq_fs", {e, e, e}, {});
		const auto  g = Grey(nits);
		for (const float v : c) {
			PSM_NEAR(v, g, 0.004);
		}
	}
	// The peak is white.
	const float e = Encode(1000);
	PSM_NEAR(Show("psm_present_pq_fs", {e, e, e}, {})[0], 1.0, 0.004);
	// The white level is a setting.
	PSM_NEAR(Show("psm_present_pq_fs", {e, e, e}, {100.0f, 4000.0f})[1], Grey(1000, 100, 4000), 0.004);
}

// BT.2020 red is outside BT.709: full red there, no negative green or blue.
PSM_TEST(present_pq_primaries) {
	if (PsmTest::Device() == nil) {
		return;
	}
	const auto c = Show("psm_present_pq_fs", {Encode(203), 0, 0}, {});
	PSM_CHECK(c[0] > 0.5f);
	PSM_NEAR(c[1], 0.0, 1e-4);
	PSM_NEAR(c[2], 0.0, 1e-4);
	// Never a NaN: the darkest and the brightest code.
	for (const float v : {0.0f, 1.0f}) {
		for (const float x : Show("psm_present_pq_fs", {v, v, v}, {})) {
			PSM_CHECK(x >= 0.0f && x <= 1.0f);
		}
	}
}

PSM_TEST(the_picture_keeps_its_shape) {
	using Libs::Graphics::Psm::FitPicture;
	const auto is = [](const Libs::Graphics::Psm::PresentRect& r, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
		return r.x == x && r.y == y && r.width == w && r.height == h;
	};
	PSM_CHECK(is(FitPicture(3840, 2160, 2560, 1440), 0, 0, 2560, 1440));
	PSM_CHECK(is(FitPicture(3840, 2160, 3024, 1964), 0, 131, 3024, 1701)); // 16:10: bars above and below
	PSM_CHECK(is(FitPicture(3840, 2160, 3440, 1440), 440, 0, 2560, 1440)); // 21:9: at the sides
	PSM_CHECK(is(FitPicture(1280, 720, 3840, 2160), 0, 0, 3840, 2160));
	PSM_CHECK(is(FitPicture(1920, 1080, 2561, 1440), 0, 0, 2561, 1440)); // a rounding
	PSM_CHECK(is(FitPicture(0, 0, 640, 480), 0, 0, 640, 480));
	PSM_CHECK(is(FitPicture(100000, 1, 640, 480), 0, 0, 640, 480)); // (nothing of it would be left)
}

PSM_TEST_MAIN()
