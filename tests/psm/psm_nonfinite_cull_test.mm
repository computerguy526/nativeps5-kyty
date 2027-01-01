// KYTY_POSITION_NONFINITE_CULL on Metal (SpirvEmitter position export; work/research/wolverine-streaks-rootcause-2026-12-19.md).
// An Apple GPU draws a triangle with a +-inf position vertex as a point at infinity (a fill to the screen edge); a NaN position
// culls it. The helper's MSL form (any non-finite component -> quiet NaN in all four, integer ops on the bit pattern) must make
// the inf cases draw 0 pixels, leave a finite vertex alone, and kill exactly the bridging triangles of a strip.
// The base edge A-B is NOT parallel to X (a horizontal base edge has no area towards +X infinity and hid the effect once).
#include "psm_test.h"

#import <Metal/Metal.h>

#include <math.h>
#include <vector>

namespace {

const char* kSrc =
    "#include <metal_stdlib>\nusing namespace metal;\n"
    "struct O { float4 p [[position]]; };\n"
    "vertex O vs(uint i [[vertex_id]], constant float4* v [[buffer(0)]], constant uint& cull [[buffer(1)]]) {\n"
    "  O o; float4 p = v[i];\n"
    "  if (cull != 0u) { uint4 b = as_type<uint4>(p); p = any((b & 0x7fffffffu) >= 0x7f800000u) ? as_type<float4>(uint4(0x7fc00000u)) : p; }\n"
    "  o.p = p; return o; }\n"
    "fragment float4 fs() { return float4(1); }\n";

constexpr int W = 256;

struct Gpu {
	id<MTLDevice>              dev;
	id<MTLRenderPipelineState> ps;
	id<MTLCommandQueue>        q;
	bool                       ok = false;
};

Gpu& G() {
	static Gpu g = [] {
		Gpu r;
		r.dev = MTLCreateSystemDefaultDevice();
		if (!r.dev) return r;
		NSError* e = nil;
		id<MTLLibrary> l = [r.dev newLibraryWithSource:@(kSrc) options:nil error:&e];
		if (!l) return r;
		MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
		pd.vertexFunction                    = [l newFunctionWithName:@"vs"];
		pd.fragmentFunction                  = [l newFunctionWithName:@"fs"];
		pd.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
		r.ps = [r.dev newRenderPipelineStateWithDescriptor:pd error:&e];
		r.q  = [r.dev newCommandQueue];
		r.ok = r.ps != nil;
		return r;
	}();
	return g;
}

struct Px { int n = 0, minx = W, maxx = -1; };

Px Draw(const std::vector<float>& v, MTLPrimitiveType type, bool cull) {
	Px r;
	auto& g = G();
	MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:W height:W mipmapped:NO];
	td.usage       = MTLTextureUsageRenderTarget;
	td.storageMode = MTLStorageModeShared;
	id<MTLTexture>           t  = [g.dev newTextureWithDescriptor:td];
	MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor new];
	rp.colorAttachments[0].texture     = t;
	rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
	rp.colorAttachments[0].clearColor  = MTLClearColorMake(0, 0, 0, 0);
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLCommandBuffer>         cb = [g.q commandBuffer];
	id<MTLRenderCommandEncoder>  en = [cb renderCommandEncoderWithDescriptor:rp];
	const uint32_t flag = cull ? 1u : 0u;
	[en setRenderPipelineState:g.ps];
	[en setVertexBytes:v.data() length:v.size() * sizeof(float) atIndex:0];
	[en setVertexBytes:&flag length:4 atIndex:1];
	[en drawPrimitives:type vertexStart:0 vertexCount:v.size() / 4];
	[en endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	static unsigned char px[W * W];
	[t getBytes:px bytesPerRow:W fromRegion:MTLRegionMake2D(0, 0, W, W) mipmapLevel:0];
	for (int y = 0; y < W; y++)
		for (int x = 0; x < W; x++)
			if (px[y * W + x]) { r.n++; r.minx = x < r.minx ? x : r.minx; r.maxx = x > r.maxx ? x : r.maxx; }
	return r;
}

Px Tri(float cx, float cy, float cz, float cw, bool cull) {
	return Draw({-0.5f, 0.25f, 0.5f, 1, -0.5f, 0.2344f, 0.5f, 1, cx, cy, cz, cw}, MTLPrimitiveTypeTriangle, cull);
}

} // namespace

PSM_TEST(plus_inf_triangle_streak_and_cull) {
	if (!G().ok) return;
	const auto off = Tri(INFINITY, 0, 0, 0, false);
	printf("  +inf, word off: %d px, x %d..%d\n", off.n, off.minx, off.maxx);
	PSM_CHECK(off.n > 300); // the negative control: the hardware fills to the right edge (384 on the M-series)
	PSM_EQ(Tri(INFINITY, 0, 0, 0, true).n, 0);
}

PSM_TEST(minus_inf_triangle_cull) {
	if (!G().ok) return;
	PSM_CHECK(Tri(-INFINITY, 0, 0, 0, false).n > 100);
	PSM_EQ(Tri(-INFINITY, 0, 0, 0, true).n, 0);
}

PSM_TEST(finite_triangle_unchanged) {
	if (!G().ok) return;
	const auto off = Tri(0, 0.5f, 0.5f, 1, false);
	const auto on  = Tri(0, 0.5f, 0.5f, 1, true);
	printf("  control: %d px (word off) %d px (word on)\n", off.n, on.n);
	PSM_EQ(off.n, 64);
	PSM_EQ(on.n, 64);
}

// A strip of 8 vertices, vertices 3..4 set to the engine's kill value: the triangles that include one are culled with
// the word; the result equals the strip with those vertices set to NaN, and is smaller than the unculled draw.
PSM_TEST(strip_bridging_triangles_killed) {
	if (!G().ok) return;
	std::vector<float> strip, nan_strip;
	for (int i = 0; i < 8; i++) {
		const float x = -0.8f + 0.2f * float(i / 2 * 2) / 1.0f, y = (i & 1) ? 0.3f : -0.3f;
		const bool  kill = i >= 3 && i <= 4;
		const std::vector<float> good = {x, y, 0.5f, 1}, inf = {INFINITY, 0, 0, 0}, nan = {NAN, NAN, NAN, NAN};
		const auto& a = kill ? inf : good;
		const auto& n = kill ? nan : good;
		strip.insert(strip.end(), a.begin(), a.end());
		nan_strip.insert(nan_strip.end(), n.begin(), n.end());
	}
	const auto off  = Draw(strip, MTLPrimitiveTypeTriangleStrip, false);
	const auto on   = Draw(strip, MTLPrimitiveTypeTriangleStrip, true);
	const auto nan  = Draw(nan_strip, MTLPrimitiveTypeTriangleStrip, false);
	printf("  strip: word off %d px (x..%d), word on %d px, NaN strip %d px\n", off.n, off.maxx, on.n, nan.n);
	PSM_EQ(on.n, nan.n);
	PSM_CHECK(off.n > on.n);
	PSM_CHECK(on.n > 0); // the first and last triangles survive
	PSM_CHECK(on.maxx < W - 1);
}

PSM_TEST_MAIN()
