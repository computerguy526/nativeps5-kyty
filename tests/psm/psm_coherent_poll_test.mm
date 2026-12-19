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

// BufferCoherent / BufferAtomicX2: the DESCRIPTOR-buffer forms (KYTY_COHERENT_BUFFER_ATOMIC). The first is the
// Coherent + Volatile storage-buffer block the emitter made for a GLC buffer_load_dword (a `volatile coherent device`
// access through the bound buffer); the second is what the word makes of a DWORDX2 {flag, payload} slot: one relaxed
// device atomic load per dword, the flag dword polled, a device fence, then the payload dword.
enum class Form { Plain, Coherent, Atomic, BufferCoherent, BufferAtomicX2 };
const char* Name(Form f) {
	switch (f) {
		case Form::Plain: return "plain   ";
		case Form::Coherent: return "coherent";
		case Form::Atomic: return "atomic  ";
		case Form::BufferCoherent: return "buf glc ";
		case Form::BufferAtomicX2: return "buf atom";
	}
	return "?";
}

std::string Kernel(Form form) {
	const bool x2            = form == Form::BufferAtomicX2;
	const bool atomic_access = form == Form::Atomic || x2;
	const bool buffer_glc    = form == Form::BufferCoherent;
	// The slot of workgroup i: flags[i] / data[i], or dwords 2i / 2i+1 of one buffer for the DWORDX2 form.
	auto flag_ref = [&](const char* i) { return x2 ? std::string("data[2u * uint(") + i + ")]" : std::string("flags[") + i + "]"; };
	auto data_ref = [&](const char* i) { return x2 ? std::string("data[2u * uint(") + i + ") + 1u]" : std::string("data[") + i + "]"; };
	const std::string pf = flag_ref("p"), pd = data_ref("p"), tf = flag_ref("tile"), td = data_ref("tile");
	// Coherent: the text SPIRV-Cross makes for a Coherent + Volatile PhysicalStorageBuffer access (KYTY_INDIRECT_COHERENT).
	std::string at = buffer_glc ? "(*reinterpret_cast<volatile coherent device uint*>(&" : form == Form::Coherent ? "(reinterpret_cast<coherent device uint*>(&" : "(";
	std::string ae = buffer_glc ? "))" : form == Form::Coherent ? "))[0]" : ")";
	std::string load_flag  = atomic_access ? "atomic_load_explicit((device atomic_uint*)&" + pf + ", memory_order_relaxed)" : at + pf + ae;
	std::string load_data  = atomic_access ? "atomic_load_explicit((device atomic_uint*)&" + pd + ", memory_order_relaxed)" : at + pd + ae;
	std::string store_data = atomic_access ? "atomic_store_explicit((device atomic_uint*)&" + td + ", tile + 1u, memory_order_relaxed)"
	                                       : at + td + ae + " = tile + 1u";
	std::string store_flag = atomic_access ? "atomic_store_explicit((device atomic_uint*)&" + tf + ", 1u, memory_order_relaxed)"
	                                       : at + tf + ae + " = 1u";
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
	id<MTLBuffer> data    = PsmTest::Buffer(nullptr, kGroups * 8);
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

// A GLC buffer_load_dword poll through the descriptor buffer (the emitter's Coherent + Volatile block): measured like the
// BDA forms. Without the word the look-back scan loses prefixes (cuts, wrong sums) when Metal keeps the flag cached.
PSM_TEST(buffer_glc_poll_measured) {
	const auto r = Scan(Form::BufferCoherent);
	if (!r.ran) return;
	PSM_CHECK(r.cut <= kGroups);
}

// The word's descriptor-buffer form with a DWORDX2 {flag, payload} slot: correct sums, no budget cut.
PSM_TEST(buffer_atomic_x2_poll_sees_other_workgroups) {
	const auto r = Scan(Form::BufferAtomicX2);
	if (!r.ran) return;
	PSM_EQ(r.cut, 0u);
	PSM_EQ(r.wrong, 0u);
}

PSM_TEST_MAIN()
