// psm-src: src/graphics/psm/psm_spirv.cpp
// psm-src: src/graphics/psm/psm_segptr.cpp
// psm-flags: -I/opt/homebrew/opt/spirv-cross/include
// psm-flags: /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-msl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-glsl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-core.a
// A mesh entry's buffer size tables (MslDeclareEntrySizes, NPS5_PSM_MESH_ENTRY_SIZES): SPIRV-Cross passes
// `spvDescriptorSet0_buffersBufferSize` and a view's `buffers_u16BufferSize` from main0 to the function it calls but
// declares neither in a mesh entry (Metal: "use of undeclared identifier"). Synthetic text in that form.
#include "psm_test.h"

#include "graphics/psm/psm_spirv.h"

#import <Metal/Metal.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

using namespace Libs::Graphics::Psm;

namespace {

// The form SPIRV-Cross makes (trimmed): the argument buffer with the size constants, a helper that bounds its reads by
// the sizes, and the mesh entry that hands both tables on without declaring them.
std::string MeshText(bool declare_first) {
	std::string text =
	    "#include <metal_stdlib>\nusing namespace metal;\n\n"
	    "struct _45 { ushort _m0[1]; };\nstruct _38 { uint _m0[1]; };\n\n"
	    "struct spvDescriptorSetBuffer0\n{\n    device _38* buffers [[id(0)]][2];\n    constant uint* spvBufferSizeConstants [[id(10)]];\n};\n\n"
	    "struct spvPerVertex\n{\n    float4 gl_Position [[position]];\n};\n\nstruct spvPerPrimitive\n{\n    bool gl_CullPrimitiveEXT [[primitive_culled]];\n};\n\n"
	    "using spvMesh_t = mesh<spvPerVertex, spvPerPrimitive, 32, 64, topology::triangle>;\n\n"
	    "static inline __attribute__((always_inline))\n"
	    "void _51(thread uint& gl_LocalInvocationIndex, device _38* constant (&buffers)[2], constant uint* buffersBufferSize, "
	    "device _45* constant (&buffers_u16)[2], constant uint* buffers_u16BufferSize, threadgroup uint2& spvMeshSizes)\n{\n"
	    "    uint n = 0u;\n    if (gl_LocalInvocationIndex < ((buffersBufferSize[1u] - 0) / 4)) n = buffers[1]->_m0[gl_LocalInvocationIndex];\n"
	    "    if (gl_LocalInvocationIndex < ((buffers_u16BufferSize[1u] - 0) / 2)) n += uint(buffers_u16[1]->_m0[gl_LocalInvocationIndex]);\n"
	    "    if (gl_LocalInvocationIndex == 0u) spvMeshSizes = uint2(0u, min(n, 0u));\n}\n\n"
	    "[[mesh]] void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]], constant uint* spvBufferSizeConstants [[buffer(3)]], "
	    "uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]], spvMesh_t spvMesh)\n{\n"
	    "    threadgroup uint2 spvMeshSizes;\n"
	    "    if (gl_LocalInvocationIndex == 0) spvMeshSizes.y = 0u;\n"
	    "    constant auto &buffers_u16 = reinterpret_cast<device _45* constant (&)[2]>(spvDescriptorSet0.buffers);\n"
	    "    _51(gl_LocalInvocationIndex, spvDescriptorSet0.buffers, spvDescriptorSet0_buffersBufferSize, buffers_u16, buffers_u16BufferSize, spvMeshSizes);\n"
	    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
	    "    spvMesh.set_primitive_count(spvMeshSizes.y);\n}\n";
	if (declare_first) {
		const auto body = text.find("\n{\n", text.find(" main0("));
		text.insert(body + 3, "    constant uint* spvDescriptorSet0_buffersBufferSize = &spvDescriptorSet0.spvBufferSizeConstants[0];\n");
	}
	return text;
}

const std::vector<std::pair<std::string, uint32_t>> Sizes = {
    {"spvDescriptorSet0_buffersBufferSize", 0}, {"buffersBufferSize", 0}, {"buffers_u16BufferSize", 0}};

bool Builds(const std::string& text) {
	id<MTLDevice> device = PsmTest::Device();
	NSError*      error  = nil;
	id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:text.c_str()] options:nil error:&error];
	if (library == nil && std::getenv("PSM_MESH_SIZES_VERBOSE") != nullptr) std::printf("metal: %s\n", error != nil ? error.localizedDescription.UTF8String : "(no error object)");
	return library != nil;
}

size_t Count(const std::string& text, const std::string& what) {
	size_t n = 0;
	for (size_t at = 0; (at = text.find(what, at)) != std::string::npos; at += what.size()) n++;
	return n;
}

} // namespace

PSM_TEST(mesh_entry_sizes_text) {
	std::string text = MeshText(false);
	PSM_CHECK(MslDeclareEntrySizes(text, Sizes) == 2);
	PSM_CHECK(Count(text, "constant uint* spvDescriptorSet0_buffersBufferSize = &spvDescriptorSet0.spvBufferSizeConstants[0];") == 1);
	PSM_CHECK(Count(text, "constant uint* buffers_u16BufferSize = &spvDescriptorSet0.spvBufferSizeConstants[0];") == 1);
	// `buffersBufferSize` is only a parameter of the helper, not used in main0: nothing for it.
	PSM_CHECK(Count(text, "constant uint* buffersBufferSize = ") == 0);
	// The declarations open the body of main0, before the call.
	PSM_CHECK(text.find("constant uint* buffers_u16BufferSize = ") < text.find("    _51(gl_LocalInvocationIndex"));
	PSM_CHECK(text.find("constant uint* buffers_u16BufferSize = ") > text.find(" main0("));
	// Once more: everything is declared, the text stays.
	const auto again = text;
	PSM_CHECK(MslDeclareEntrySizes(text, Sizes) == 0 && text == again);
	// One of them declared already: only the other is added.
	std::string half = MeshText(true);
	PSM_CHECK(MslDeclareEntrySizes(half, Sizes) == 1);
	PSM_CHECK(Count(half, "constant uint* spvDescriptorSet0_buffersBufferSize = ") == 1);
	// A text without main0, or a name only met as part of a longer word or a member: unchanged.
	std::string none = "kernel void other() {}\n";
	PSM_CHECK(MslDeclareEntrySizes(none, Sizes) == 0 && none == "kernel void other() {}\n");
	std::string member = MeshText(false);
	member.replace(member.find(", spvDescriptorSet0_buffersBufferSize, buffers_u16, buffers_u16BufferSize,"),
	               std::string(", spvDescriptorSet0_buffersBufferSize, buffers_u16, buffers_u16BufferSize,").size(),
	               ", spvDescriptorSet0.spvBufferSizeConstants, buffers_u16, spvDescriptorSet0.buffers_u16BufferSizeX,");
	const auto mbefore = member;
	PSM_CHECK(MslDeclareEntrySizes(member, Sizes) == 0 && member == mbefore);
	// A name that is a parameter of main0 is left alone.
	std::string param = MeshText(false);
	param.replace(param.find("uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]]"), 0,
	              "constant uint* buffers_u16BufferSize [[buffer(7)]], ");
	PSM_CHECK(MslDeclareEntrySizes(param, Sizes) == 1);
	PSM_CHECK(Count(param, "constant uint* buffers_u16BufferSize = ") == 0);
}

PSM_TEST(mesh_entry_sizes_metal) {
	if (PsmTest::Device() == nil) return;
	// Metal refuses the text as SPIRV-Cross makes it, and takes it with the declarations.
	PSM_CHECK(!Builds(MeshText(false)));
	std::string fixed = MeshText(false);
	PSM_CHECK(MslDeclareEntrySizes(fixed, Sizes) == 2);
	PSM_CHECK(Builds(fixed));
}

PSM_TEST(mesh_entry_sizes_word_default_off) {
	// (the word is read once; the suite does not set it)
	PSM_CHECK(!MeshEntrySizesOn());
}

PSM_TEST_MAIN()
