// psm-src: src/graphics/psm/psm_spirv.cpp
// psm-src: src/graphics/psm/psm_segptr.cpp
// psm-flags: -I/opt/homebrew/opt/spirv-cross/include
// psm-flags: /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-msl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-glsl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-core.a
// A mesh function's clip distances (MslMeshClipDistance): SPIRV-Cross declares the per-vertex block member with the
// vertex array's dimension in front of the distance count ("[[clip_distance]] [32][1]"), which Metal refuses, and
// never copies it into the vertex. Synthetic text in that form; the draw shows the distances reach the rasterizer.
#include "psm_test.h"

#include "graphics/psm/psm_spirv.h"

#include <string>

using namespace Libs::Graphics::Psm;

namespace {

// The text SPIRV-Cross makes (trimmed): one triangle from vertices 0..2, `count` distances, each `value`.
std::string MeshText(uint32_t vertices, uint32_t count, const char* value) {
	const auto v = std::to_string(vertices), c = std::to_string(count);
	return "#include <metal_stdlib>\nusing namespace metal;\n\nstruct spvPerVertex\n{\n    float4 gl_Position [[position]];\n"
	       "    float gl_ClipDistance [[clip_distance]] [" + v + "][" + c + "];\n    float4 out_param_0 [[user(locn0)]];\n};\n\n"
	       "struct spvPerPrimitive\n{\n    bool gl_CullPrimitiveEXT [[primitive_culled]];\n};\n\n"
	       "using spvMesh_t = mesh<spvPerVertex, spvPerPrimitive, " + v + ", 30, topology::triangle>;\n\n"
	       "[[mesh]] void main0(uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]], spvMesh_t spvMesh)\n{\n"
	       "    threadgroup uint2 spvMeshSizes;\n    threadgroup float4 gl_Position[" + v + "];\n    threadgroup float gl_ClipDistance[" + v + "][" + c + "];\n"
	       "    threadgroup float4 out_param_0[" + v + "];\n    threadgroup uint3 gl_PrimitiveTriangleIndicesEXT[30];\n    threadgroup bool gl_CullPrimitiveEXT[30];\n"
	       "    if (gl_LocalInvocationIndex == 0) spvMeshSizes = uint2(3u, 1u);\n"
	       "    gl_Position[gl_LocalInvocationIndex] = float4(gl_LocalInvocationIndex == 0u ? -1.0 : (gl_LocalInvocationIndex == 1u ? 1.0 : 0.0), gl_LocalInvocationIndex == 2u ? 1.0 : -1.0, 0.5, 1.0);\n"
	       "    for (uint k = 0u; k < " + c + "u; k++) gl_ClipDistance[gl_LocalInvocationIndex][k] = " + value + ";\n"
	       "    out_param_0[gl_LocalInvocationIndex] = float4(1.0);\n"
	       "    gl_PrimitiveTriangleIndicesEXT[0] = uint3(0u, 1u, 2u);\n    gl_CullPrimitiveEXT[0] = false;\n"
	       "    threadgroup_barrier(mem_flags::mem_threadgroup);\n    if (spvMeshSizes.y == 0)\n    {\n        return;\n    }\n"
	       "    spvMesh.set_primitive_count(min(spvMeshSizes.y, 30u));\n"
	       "    const uint spvThreadCount [[maybe_unused]] = 32u;\n"
	       "    for (uint spvVI = gl_LocalInvocationIndex; spvVI < min(spvMeshSizes.x, " + v + "u); spvVI += spvThreadCount)\n    {\n"
	       "        spvPerVertex spvV = {};\n        spvV.gl_Position = gl_Position[spvVI];\n        spvV.out_param_0 = out_param_0[spvVI];\n"
	       "        spvMesh.set_vertex(spvVI, spvV);\n    }\n"
	       "    for (uint spvPI = gl_LocalInvocationIndex; spvPI < min(spvMeshSizes.y, 30u); spvPI += spvThreadCount)\n    {\n"
	       "        spvMesh.set_index(spvPI * 3u + 0u, gl_PrimitiveTriangleIndicesEXT[spvPI].x);\n"
	       "        spvMesh.set_index(spvPI * 3u + 1u, gl_PrimitiveTriangleIndicesEXT[spvPI].y);\n"
	       "        spvMesh.set_index(spvPI * 3u + 2u, gl_PrimitiveTriangleIndicesEXT[spvPI].z);\n"
	       "        spvPerPrimitive spvP = {};\n        spvP.gl_CullPrimitiveEXT = gl_CullPrimitiveEXT[spvPI];\n        spvMesh.set_primitive(spvPI, spvP);\n    }\n}\n";
}

const char* const Pixel = "#include <metal_stdlib>\nusing namespace metal;\nstruct main0_in\n{\n    float4 in_param_0 [[user(locn0)]];\n};\n"
                          "fragment float4 main0(main0_in in [[stage_in]])\n{\n    return in.in_param_0;\n}\n";

// Pixels written by one draw of the text (-1: the pipeline did not build).
int Drawn(const std::string& mesh) {
	NSError*       error = nil;
	id<MTLLibrary> m = [PsmTest::Device() newLibraryWithSource:@(mesh.c_str()) options:nil error:&error];
	id<MTLLibrary> f = [PsmTest::Device() newLibraryWithSource:@(Pixel) options:nil error:&error];
	if (m == nil || f == nil) return -1;
	auto* d            = [MTLMeshRenderPipelineDescriptor new];
	d.meshFunction     = [m newFunctionWithName:@"main0"];
	d.fragmentFunction = [f newFunctionWithName:@"main0"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	id<MTLRenderPipelineState> pso = [PsmTest::Device() newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
	if (pso == nil) return -1;
	constexpr uint32_t Size = 16;
	auto* td       = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:Size height:Size mipmapped:NO];
	td.usage       = MTLTextureUsageRenderTarget;
	td.storageMode = MTLStorageModeShared;
	id<MTLTexture> target = [PsmTest::Device() newTextureWithDescriptor:td];
	PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		auto* rp = [MTLRenderPassDescriptor new];
		rp.colorAttachments[0].texture     = target;
		rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
		[e setRenderPipelineState:pso];
		[e drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1) threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
		[e endEncoding];
	});
	std::vector<uint8_t> bytes(Size * Size * 4);
	[target getBytes:bytes.data() bytesPerRow:Size * 4 fromRegion:MTLRegionMake2D(0, 0, Size, Size) mipmapLevel:0];
	int n = 0;
	for (size_t i = 0; i < bytes.size(); i += 4) n += bytes[i] != 0 ? 1 : 0;
	return n;
}

} // namespace

PSM_TEST(mesh_clip_distance_text) {
	for (const auto& [vertices, count]: {std::pair {32u, 1u}, {256u, 1u}, {64u, 2u}, {32u, 8u}}) {
		std::string msl = MeshText(vertices, count, "1.0");
		const auto  was = msl;
		PSM_CHECK(MslMeshClipDistance(msl));
		PSM_CHECK(msl.find("float gl_ClipDistance [[clip_distance]] [" + std::to_string(count) + "];") != std::string::npos);
		PSM_CHECK(msl.find("[[clip_distance]] [" + std::to_string(vertices) + "]") == std::string::npos);
		PSM_CHECK(msl.find("spvV.gl_ClipDistance[spvC] = gl_ClipDistance[spvVI][spvC];") != std::string::npos);
		PSM_CHECK(msl.find("spvC < " + std::to_string(count) + "u") != std::string::npos);
		// The threadgroup array of all the vertices stays what the function writes.
		PSM_CHECK(msl.find("threadgroup float gl_ClipDistance[" + std::to_string(vertices) + "][" + std::to_string(count) + "];") != std::string::npos);
		std::string again = msl;
		PSM_CHECK(!MslMeshClipDistance(again) && again == msl); // (done: nothing left of that form)
		PSM_CHECK(msl != was);
	}
}

PSM_TEST(mesh_clip_distance_left_alone) {
	// No such member: the text stays, byte for byte (vertex, pixel and the mesh functions without clip distances).
	std::string none = MeshText(32, 1, "1.0");
	none.replace(none.find("    float gl_ClipDistance [[clip_distance]] [32][1];\n"), 50, "");
	const auto before = none;
	PSM_CHECK(!MslMeshClipDistance(none) && none == before);
	std::string vertex = "struct main0_out\n{\n    float4 gl_Position [[position]];\n    float gl_ClipDistance [[clip_distance]] [2];\n};\n";
	const auto  vbefore = vertex;
	PSM_CHECK(!MslMeshClipDistance(vertex) && vertex == vbefore);
	// Another form of the member (one dimension, or a copy already there).
	std::string flat = MeshText(32, 1, "1.0");
	flat.replace(flat.find("[32][1];\n    float4 out"), 7, "[1]");
	const auto fbefore = flat;
	PSM_CHECK(!MslMeshClipDistance(flat) && flat == fbefore);
	std::string copied = MeshText(32, 1, "1.0");
	copied.replace(copied.find("        spvV.out_param_0"), 0, "        spvV.gl_ClipDistance[0] = gl_ClipDistance[spvVI][0];\n");
	const auto cbefore = copied;
	PSM_CHECK(!MslMeshClipDistance(copied) && copied == cbefore);
}

PSM_TEST(mesh_clip_distance_gpu) {
	if (PsmTest::Device() == nil) return;
	for (const auto& [vertices, count]: {std::pair {32u, 1u}, {32u, 2u}, {256u, 1u}}) {
		// Metal refuses the text as SPIRV-Cross makes it.
		PSM_CHECK(Drawn(MeshText(vertices, count, "1.0")) == -1);
		std::string inside = MeshText(vertices, count, "1.0"), outside = MeshText(vertices, count, "-1.0");
		PSM_CHECK(MslMeshClipDistance(inside) && MslMeshClipDistance(outside));
		if (vertices > 32u) continue; // (the vertex count here is the declared maximum; this function writes vertices 0..2 only)
		const int in = Drawn(inside), out = Drawn(outside);
		PSM_CHECK(in > 40);   // the triangle
		PSM_CHECK(out == 0);  // every distance negative: clipped away, so the distances reach the rasterizer
	}
}

PSM_TEST_MAIN()
