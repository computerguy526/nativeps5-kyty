// A workgroup polling another workgroup's published value on Metal (KYTY_COHERENT_BDA, SpirvEmitter.h).
// The guest form: a decoupled look-back scan (PPSA03671 CS 7e7bc09f4cadad5d). Each workgroup takes a tile with an atomic
// add, publishes its aggregate and then a flag with GLC stores, and spins on its predecessors' flags with GLC/DLC loads
// (buffer_load_dword ... glc dlc; s_cbranch back while the flag is 0). Synthetic MSL in the two forms the converter
// makes: plain `device uint` loads/stores with a threadgroup_barrier(mem_device) in the loop (what the emitter made before
// the word), and device-scope relaxed atomics with device fences (the word). With plain loads the compiler may keep the
// flag in a register or the core's cache and the loop only ends at its budget (psm_budget): the 80 ms constant dispatch.
#include "psm_test.h"

#import <Metal/Metal.h>

#include <string>
#include <vector>

namespace {

constexpr uint32_t kGroups = 192;
constexpr uint32_t kLanes  = 32;
constexpr uint32_t kBudget = 1u << 18; // psm_budget's start value

enum class Form { Plain, Coherent, Atomic };
const char* Name(Form f) { return f == Form::Plain ? "plain   " : f == Form::Coherent ? "coherent" : "atomic  "; }

std::string Kernel(Form form) {
	const bool atomic_access = form == Form::Atomic;
	// Coherent: the text SPIRV-Cross makes for a Coherent + Volatile PhysicalStorageBuffer access (KYTY_INDIRECT_COHERENT).
	std::string at = form == Form::Coherent ? "(reinterpret_cast<coherent device uint*>(&" : "(";
	std::string ae = form == Form::Coherent ? "))[0]" : ")";
	std::string load_flag  = atomic_access ? "atomic_load_explicit((device atomic_uint*)&flags[p], memory_order_relaxed)" : at + "flags[p]" + ae;
	std::string load_data  = atomic_access ? "atomic_load_explicit((device atomic_uint*)&data[p], memory_order_relaxed)" : at + "data[p]" + ae;
	std::string store_data = atomic_access ? "atomic_store_explicit((device atomic_uint*)&data[tile], tile + 1u, memory_order_relaxed)"
	                                       : at + "data[tile]" + ae + " = tile + 1u";
	std::string store_flag = atomic_access ? "atomic_store_explicit((device atomic_uint*)&flags[tile], 1u, memory_order_relaxed)"
	                                       : at + "flags[tile]" + ae + " = 1u";
	std::string fence = atomic_access ? "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);" : "";
	return "#include <metal_stdlib>\n#include <metal_atomic>\nusing namespace metal;\n"
	       "kernel void scan(device uint* counter [[buffer(0)]], device uint* data [[buffer(1)]], device uint* flags [[buffer(2)]],\n"
	       "                 device uint* out [[buffer(3)]], device atomic_uint* cut [[buffer(4)]], uint lid [[thread_index_in_threadgroup]])\n{\n"
	       "    threadgroup uint tile_s;\n"
	       "    if (lid == 0u) tile_s = atomic_fetch_add_explicit((device atomic_uint*)counter, 1u, memory_order_relaxed);\n"
	       "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
	       "    uint tile = tile_s;\n"
	       "    if (lid == 0u) { " + store_data + "; " + fence + " " + store_flag + "; }\n"
	       "    uint psm_budget = " + std::to_string(kBudget) + "u;\n"
	       "    uint sum = tile + 1u;\n"
	       "    bool ok = true;\n"
	       "    for (int p = int(tile) - 1; p >= 0 && ok; --p) {\n"
	       "        uint f = " + load_flag + ";\n"
	       "        for (;;) {\n"
	       "            if (f != 0u) break;\n"
	       "            if (psm_budget == 0u) { ok = false; break; }\n"
	       "            psm_budget--;\n"
	       "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_texture);\n"
	       "            f = " + load_flag + ";\n"
	       "        }\n"
	       "        " + fence + "\n"
	       "        if (ok) sum += " + load_data + ";\n"
	       "    }\n"
	       "    if (lid == 0u) { out[tile] = sum; if (!ok) atomic_fetch_add_explicit(cut, 1u, memory_order_relaxed); }\n"
	       "}\n";
}

struct Result {
	bool     ran   = false;
	uint32_t cut   = 0;
	uint32_t wrong = 0;
	double   ms    = 0;
};

Result Scan(Form form) {
	Result r;
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) return r;
	id<MTLLibrary> library = PsmTest::Library([NSString stringWithUTF8String:Kernel(form).c_str()]);
	if (library == nil) return r;
	NSError*                    error    = nil;
	id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"scan"] error:&error];
	PSM_CHECK(pipeline != nil);
	if (pipeline == nil) return r;
	id<MTLBuffer> counter = PsmTest::Buffer(nullptr, 4);
	id<MTLBuffer> data    = PsmTest::Buffer(nullptr, kGroups * 4);
	id<MTLBuffer> flags   = PsmTest::Buffer(nullptr, kGroups * 4);
	id<MTLBuffer> out     = PsmTest::Buffer(nullptr, kGroups * 4);
	id<MTLBuffer> cut     = PsmTest::Buffer(nullptr, 4);
	__block id<MTLCommandBuffer> done = nil;
	r.ran = PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		[enc setComputePipelineState:pipeline];
		for (NSUInteger i = 0; i < 5; ++i) {
			[enc setBuffer:(@[counter, data, flags, out, cut])[i] offset:0 atIndex:i];
		}
		[enc dispatchThreadgroups:MTLSizeMake(kGroups, 1, 1) threadsPerThreadgroup:MTLSizeMake(kLanes, 1, 1)];
		[enc endEncoding];
		done = cb;
	});
	if (!r.ran) return r;
	r.ms  = (done.GPUEndTime - done.GPUStartTime) * 1000.0;
	r.cut = *static_cast<const uint32_t*>(cut.contents);
	const auto* sums = static_cast<const uint32_t*>(out.contents);
	for (uint32_t t = 0; t < kGroups; ++t) {
		r.wrong += sums[t] != (t + 1u) * (t + 2u) / 2u ? 1u : 0u;
	}
	std::printf("  %s: %.3f ms, budget cut in %u of %u groups, %u wrong sums\n", Name(form), r.ms, r.cut,
	            kGroups, r.wrong);
	return r;
}

} // namespace

// The word's form: every group sees its predecessors' flags, no loop reaches the budget, every prefix sum is right.
PSM_TEST(atomic_poll_sees_other_workgroups) {
	const auto r = Scan(Form::Atomic);
	if (!r.ran) return;
	PSM_EQ(r.cut, 0u);
	PSM_EQ(r.wrong, 0u);
}

// The old form, measured (not asserted: whether Metal hoists the plain load is the compiler's choice). It must at least
// finish under the budget guard; the line says whether it was cut, which is what the game's 80 ms dispatch looks like.
PSM_TEST(plain_poll_is_bounded_by_the_budget) {
	const auto r = Scan(Form::Plain);
	if (!r.ran) return;
	PSM_CHECK(r.cut <= kGroups);
}

// KYTY_INDIRECT_COHERENT's text (a `coherent device` pointer, no atomics, no fence): measured, it decides whether that
// word is enough on Metal.
PSM_TEST(coherent_pointer_poll_measured) {
	const auto r = Scan(Form::Coherent);
	if (!r.ran) return;
	PSM_CHECK(r.cut <= kGroups);
}

PSM_TEST_MAIN()
