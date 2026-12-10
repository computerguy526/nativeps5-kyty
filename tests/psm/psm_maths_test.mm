// What the converter's maths options (graphics/psm/psm_spirv.h) rely on, tried with every f32 on the GPU the test runs on:
//   ShaderFlagFastTrig    fast::rsqrt gives precise::rsqrt's bits; fast::sin and fast::cos do for |x| < 2^17 (but for the
//                         last bit of the sine of +-2^-12)
//   ShaderFlagFastRoots   fast::sqrt is at most 2 units in the last place off
//   ShaderFlagShortFlush  |x| < FLT_MIN is (bits & 0x7fffffff) < 0x00800000, and exp2 of a denormal is exp2 of 0
#include "psm_test.h"

namespace {

const char* Source = R"(
#include <metal_stdlib>
using namespace metal;
static inline bool differ(float a, float b) {
	const uint x = as_type<uint>(a), y = as_type<uint>(b);
	const bool n = (x & 0x7fffffffu) > 0x7f800000u, m = (y & 0x7fffffffu) > 0x7f800000u;
	return n || m ? n != m : x != y;
}
static inline int steps(float a, float b) { return differ(a, b) ? abs(as_type<int>(a) - as_type<int>(b)) : 0; }
kernel void maths(device atomic_uint* bad [[buffer(0)]], constant uint& base [[buffer(1)]], uint id [[thread_position_in_grid]]) {
	const uint  bits  = base + id;
	const float x     = as_type<float>(bits);
	const bool  tiny  = (bits & 0x7fffffffu) < 0x00800000u;
	const bool  small = (bits & 0x7fffffffu) < 0x48000000u; // 2^17
	const float r     = precise::sqrt(x), q = fast::sqrt(x);
	const bool  wrong[6] = {
		differ(fast::rsqrt(x), precise::rsqrt(x)),
		small && steps(fast::sin(x), precise::sin(x)) > 1,
		small && differ(fast::cos(x), precise::cos(x)),
		steps(q, r) > 2,
		(abs(x) < as_type<float>(0x00800000u)) != tiny,
		tiny && differ(exp2(x), exp2(as_type<float>(bits & 0x80000000u))),
	};
	for (uint i = 0; i < 6; i++) if (wrong[i]) atomic_fetch_add_explicit(&bad[i], 1u, memory_order_relaxed);
}
)";

PSM_TEST(every_float) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) return;
	NSError*           error   = nil;
	MTLCompileOptions* options = [MTLCompileOptions new];
	options.mathMode           = MTLMathModeRelaxed; // as psm_shader.mm compiles
	id<MTLLibrary> library     = [device newLibraryWithSource:@(Source) options:options error:&error];
	PSM_CHECK(library != nil);
	if (library == nil) return;
	id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"maths"] error:&error];
	PSM_CHECK(pso != nil);
	if (pso == nil) return;
	id<MTLBuffer> bad = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
	std::memset(bad.contents, 0, 64);
	for (uint32_t i = 0; i < 64; i++) {
		const uint32_t base = i << 26u;
		PsmTest::Run(^(id<MTLCommandBuffer> cb) {
			id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
			[e setComputePipelineState:pso];
			[e setBuffer:bad offset:0 atIndex:0];
			[e setBytes:&base length:4 atIndex:1];
			[e dispatchThreads:MTLSizeMake(1u << 26u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
			[e endEncoding];
		});
	}
	const char* names[6] = {"rsqrt", "sin", "cos", "sqrt", "tiny", "exp2"};
	for (int i = 0; i < 6; i++) {
		const auto count = static_cast<const uint32_t*>(bad.contents)[i];
		if (count != 0) std::printf("%s: %u values\n", names[i], count);
		PSM_CHECK(count == 0);
	}
}

} // namespace

PSM_TEST_MAIN()
