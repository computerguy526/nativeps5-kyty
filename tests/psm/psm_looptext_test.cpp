// psm-src: src/graphics/psm/psm_segptr.cpp
// The bounds on kernels' loops in the generated text (psm_spirv.h, NPS5_PSM_BOUNDS) and the count of those that ran out
// (NPS5_PSM_LOOP_COUNT, psm_loops.h). The converter alone: no GPU. Made-up programs.
// psm-src: src/graphics/psm/psm_spirv.cpp
// psm-flags: -I/opt/homebrew/opt/spirv-cross/include -DXXH_INLINE_ALL
// psm-flags: /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-msl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-glsl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-core.a
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_loops.h"
#include "graphics/psm/psm_spirv.h"

#include "psm_shader_spv.inc"
#include "psm_test.h"

#include <string>

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;

namespace {

size_t Count(const std::string& text, const std::string& part) {
	size_t n = 0;
	for (size_t at = 0; (at = text.find(part, at)) != std::string::npos; at += part.size()) n++;
	return n;
}
bool Has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

std::string Text(std::span<const uint32_t> spirv, uint32_t flags, ShaderType stage = ShaderType::Compute) {
	const auto r = SpirvToMsl(spirv, stage, flags);
	PSM_CHECK(r.ok);
	return r.msl;
}

constexpr const char* Say = "psm_loops_ended(psm_loop_hits, psm_budget_given - psm_budget, psm_budget == 0u, psm_swaps_out);";

} // namespace

PSM_TEST(the_bounds_are_off_by_default) {
	PSM_CHECK(!BoundsDefault);
	PSM_CHECK((ShaderFlagBounds & ((ShaderOptDefault & ShaderOptMask) << ShaderOptShift)) == 0);
	// One word for the three bits of NPS5_PSM_SHADER_OPT.
	PSM_CHECK(ShaderFlagBounds == (65536u + 131072u + 262144u) << ShaderOptShift);
	// The count is none of them: its flag cannot be asked for there.
	PSM_CHECK((ShaderFlagLoopCount & (ShaderOptMask << ShaderOptShift)) == 0);
	const auto plain = Text(LoopComp, 0);
	for (const char* part: {"psm_loops_ended", "psm_loop_hits", "psm_dispatch_record", "psm_retry"}) PSM_CHECK(!Has(plain, part));
}

PSM_TEST(a_kernel_with_all_bounds) {
	const auto loop = SpirvToMsl(LoopComp, ShaderType::Compute, ShaderFlagBounds);
	PSM_CHECK(loop.ok && loop.refl.loop_words != 0);
	PSM_CHECK(Has(loop.msl, "u, psm_dispatch_record.w);"));
	const auto swap = SpirvToMsl(AtomComp, ShaderType::Compute, ShaderFlagBounds);
	PSM_CHECK(swap.ok && Has(swap.msl, "uint psm_retry = 1024u;"));
	// Only kernels have them: a picture's programs keep their texts (and what was built of those).
	PSM_CHECK(Text(LoopComp, ShaderFlagBounds & ~ShaderFlagSwapCap, ShaderType::Vertex) == Text(LoopComp, 0, ShaderType::Vertex));
	PSM_CHECK(Text(LoopComp, ShaderFlagLoopCount, ShaderType::Vertex) == Text(LoopComp, 0, ShaderType::Vertex));
}

PSM_TEST(each_thread_says_how_its_loops_ended) {
	for (const uint32_t bounds: {0u, uint32_t {ShaderFlagBounds}, uint32_t {ShaderFlagDispatchBudget | ShaderFlagLoopExit}}) {
		const auto without = Text(LoopComp, bounds), with = Text(LoopComp, bounds | ShaderFlagLoopCount);
		PSM_CHECK(Has(with, "kernel void main0(device atomic_uint* psm_loop_hits [[buffer(2)]], "));
		PSM_CHECK(Count(with, "const uint psm_budget_given = psm_budget;") == 1);
		// At the end of the entry point, once more for each return in it, and nowhere in the functions it calls.
		PSM_CHECK(Count(with, Say) == 1 + Count(without.substr(without.find("main0(")), "return;"));
		PSM_CHECK(with.find(Say) > with.find(" main0("));
		// Nothing else is another one: without what was added it is the text without the flag.
		PSM_CHECK(Count(with, "psm_budget--") == Count(without, "psm_budget--") && Count(with, "psm_budget == 0u") == Count(without, "psm_budget == 0u") + Count(with, Say));
	}
	// The dispatch's budget is taken first: what is counted as used is of that one.
	const auto both = Text(LoopComp, ShaderFlagBounds | ShaderFlagLoopCount);
	PSM_CHECK(both.find("psm_dispatch_record.w);") < both.find("psm_budget_given = psm_budget"));
	// A kernel without loops is not touched. With a budget for each nest of loops (not a thread's) nothing is said.
	PSM_CHECK(Text(LongComp, ShaderFlagLoopCount) == Text(LongComp, 0));
	PSM_CHECK(Text(LoopComp, ShaderFlagLoopReset | ShaderFlagLoopCount) == Text(LoopComp, ShaderFlagLoopReset));
}

PSM_TEST(a_swap_that_gives_up_is_counted) {
	const auto text = Text(AtomComp, ShaderFlagSwapCap | ShaderFlagLoopCount);
	PSM_CHECK(Has(text, "if (psm_retry == 0u) { psm_swaps_out++; break; }"));
	PSM_CHECK(!Has(text, "if (psm_retry == 0u) break;"));
	PSM_CHECK(Count(text, "uint psm_swaps_out = 0u;") == 1);
	// Without the cap a swap spends the thread's budget, and that is counted.
	const auto plain = Text(AtomComp, ShaderFlagLoopCount);
	PSM_CHECK(Has(plain, Say) && !Has(plain, "psm_swaps_out++"));
}

PSM_TEST(the_step_by_itself) {
	const std::string head = "#include <metal_stdlib>\nusing namespace metal;\n\n";
	std::string       text = head + "void f(thread uint& psm_budget)\n{\n    uint psm_retry = 4u;\n    do\n    {\n        if (psm_retry == 0u) break;\n    } while (false);\n    return;\n}\n\n"
	                        "kernel void main0(constant A& a [[buffer(0)]])\n{\n    uint psm_budget = 8u;\n    if (a.x)\n    {\n        return;\n    }\n    f(psm_budget);\n}\n";
	uint32_t uncounted = 7;
	PSM_CHECK(MslLoopCount(text, &uncounted));
	PSM_CHECK(Count(text, Say) == 2); // the return and the end
	PSM_CHECK(Has(text, "        psm_loops_ended(psm_loop_hits, psm_budget_given - psm_budget, psm_budget == 0u, psm_swaps_out);\n        return;\n"));
	PSM_CHECK(text.ends_with("    f(psm_budget);\n    " + std::string(Say) + "\n}\n"));
	PSM_CHECK(Count(text, "if (psm_retry == 0u) break;") == 1 && uncounted == 1); // (a function's: it is said that it is not seen)
	// Not the expected form: the text stays.
	for (std::string other: {std::string("kernel void main0(constant A& a [[buffer(0)]])\n{\n    uint psm_budget = 8u;\n}\n"), // no "using namespace"
	                         head + "kernel void main0(constant A& a [[buffer(0)]])\n{\n    a.x;\n}\n",                          // no budget
	                         head + "kernel void main0()\n{\n    uint psm_budget = 8u;\n}\n",                                    // nothing bound
	                         std::string()}) {
		const auto before = other;
		PSM_CHECK(!MslLoopCount(other) && other == before);
	}
}

PSM_TEST(the_bound_of_a_dispatch) {
	namespace C = Compute;
	// Threads x iterations x words stay within the work; small dispatches keep the converter's own budget.
	PSM_CHECK(C::DefaultDispatchWork == uint64_t {1} << 43u);
	PSM_CHECK(C::DispatchLoopBudget(64, 64, 4096, C::DefaultDispatchWork) > C::SharedLoopBudget);
	const uint32_t full = C::DispatchLoopBudget(130560, 64, 4096, C::DefaultDispatchWork); // a 4K picture
	PSM_CHECK(full >= 200 && uint64_t {full} * 130560 * 64 * 4096 <= C::DefaultDispatchWork);
	PSM_CHECK(C::DispatchLoopBudget(1u << 22u, 1024, 1u << 20u, C::DefaultDispatchWork) == 1);
	// The sized one: never under 4,096 iterations, never over the converter's own.
	PSM_CHECK(SizedComputeBudget(0) == 262144 && SizedComputeBudget(1) == 262144 && SizedComputeBudget(1u << 30u) == 4096);
	PSM_CHECK(SizedComputeBudget(8192) == 65536);
}

PSM_TEST(the_bounds_leave_real_work_alone) {
	// A fog kernel: 240 groups of 32 threads, its outer loop 67,045 words. It goes through 64 slices, and in each one through
	// 9 volumes, 4 cascades and the lights of its tile, which it takes at most 64 of; each loop looks once more than it runs.
	const auto Runs = [](uint32_t slices, uint32_t volumes, uint32_t cascades, uint32_t lights) {
		return (slices + 1) + slices * ((volumes + 1) + (cascades + 1) + (lights + 1));
	};
	PSM_CHECK(Runs(64, 9, 4, 64) == 5185);
	const uint32_t bound = std::min(SizedComputeBudget(67045), Compute::DispatchLoopBudget(240, 32, 67045, Compute::DefaultDispatchWork));
	PSM_CHECK(bound == 8007 && bound > Runs(64, 9, 4, 64) && bound > Runs(64, 53, 4, 64) && bound < Runs(64, 54, 4, 64));
	// Its twin, and the largest loop that is known: the least, over what either is seen to need (5,185, 30).
	PSM_CHECK(SizedComputeBudget(67035) >= 8007 && SizedComputeBudget(253491) == 4096);
	// A loop that never ends stays within the dispatch's bound.
	PSM_CHECK(uint64_t {bound} * 240 * 32 * 67045 < Compute::DefaultDispatchWork);
}

PSM_TEST(what_a_text_is_stored_under) {
	constexpr uint32_t Words = 1u << 29u;
	PSM_CHECK(SizedBudgetWords() == Words); // (NPS5_PSM_SIZED_BUDGET_WORDS is not set here)
	// Without the sized budget the keys are what they were: what is stored for all the other texts stays found.
	const auto Mix = [](uint64_t h, uint64_t v) {
		h ^= v + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
		h = (h ^ (h >> 30u)) * 0xbf58476d1ce4e5b9ull;
		h = (h ^ (h >> 27u)) * 0x94d049bb133111ebull;
		return h ^ (h >> 31u);
	};
	for (const uint32_t flags: {0u, ShaderOptDefault << ShaderOptShift, 12591u << ShaderOptShift, uint32_t {ShaderFlagSwapCap}}) {
		const auto before = Mix(Mix(ConverterVersion(flags), flags), 0);
		PSM_CHECK(TextKey(flags, 0, 0, Words) == before && TextKey(flags, 0, 77, 1) == before);
		PSM_CHECK(TextKey(flags | ShaderFlagRayLimit, 0, 77, Words) == Mix(Mix(Mix(ConverterVersion(flags), flags | ShaderFlagRayLimit), 0), 77));
	}
	// With it they depend on its words: the old texts (2^26) are not taken for new ones, nor a test's for a run's.
	for (const uint32_t flags: {uint32_t {ShaderFlagSizedBudget}, uint32_t {ShaderFlagBounds}, 471343u << ShaderOptShift}) {
		PSM_CHECK((flags & ShaderFlagSizedBudget) != 0);
		const auto key = TextKey(flags, 0, 0, Words);
		PSM_CHECK(key == TextKey(flags, 0, 0, Words) && key != TextKey(flags, 0, 0, 1u << 26u) && key != TextKey(flags, 0, 0, 1));
		PSM_CHECK(key != Mix(Mix(ConverterVersion(flags), flags), 0)); // (what they were stored under without it)
		PSM_CHECK(key != TextKey(flags & ~ShaderFlagSizedBudget, 0, 0, Words) && key != TextKey(flags, 1, 0, Words));
	}
}

// ShaderFlagNodeCall: the node test of a ray kernel is called, not inlined; nothing else of the text changes, and a text without one
// stays as it is.
PSM_TEST(the_node_test_is_called) {
	const std::string head = "#include <metal_stdlib>\n\nstatic inline __attribute__((always_inline))\nulong get_bda_pointer(ulong a)\n{\n    return a;\n}\n\n";
	const std::string node = "static inline __attribute__((always_inline))\nuint4 bvh_node_test(uint _1, float _2)\n{\n    return uint4(_1);\n}\n\n";
	const std::string tail = "kernel void main0(uint i [[thread_index_in_threadgroup]])\n{\n    uint4 r = bvh_node_test(i, 1.0);\n}\n";
	std::string       msl  = head + node + tail;
	PSM_CHECK(MslCallNodeTest(msl));
	PSM_CHECK(msl == head + "static __attribute__((noinline))\nuint4 bvh_node_test(uint _1, float _2)\n{\n    return uint4(_1);\n}\n\n" + tail);
	PSM_CHECK(!MslCallNodeTest(msl)); // (once)
	std::string plain = head + tail;
	PSM_CHECK(!MslCallNodeTest(plain) && plain == head + tail);
}

// ShaderFlagHelperCalls (NPS5_PSM_HELPER_CALLS): in a huge text the many-caller helpers are called, not inlined; other functions and
// smaller texts stay as they are.
PSM_TEST(huge_text_helpers_are_called) {
	const std::string in = "static inline __attribute__((always_inline))\n";
	const std::string out = "static __attribute__((noinline))\n";
	const auto fn = [](const std::string& attr, const std::string& sig) { return attr + sig + "\n{\n    return 0;\n}\n\n"; };
	const std::string bda   = "ulong get_bda_pointer(ulong _1, device _78& t, device _19& f)";
	const std::string raw   = "uint indirect_raw_u32(uint _1, device _78& t, device _19& f)";
	const std::string fmt   = "uint4 indirect_formatted_load_compact(uint _1, device _78& t, device _19& f)";
	const std::string node  = "uint4 bvh_node_test(uint _1, float _2)";
	const std::string read  = "uint bda_read_dword(ulong _1, device _78& t, device _19& f)"; // KYTY_BDA_READ_CALL
	const std::string other = "uint spvHelper(uint _1)";
	const std::string tail  = "kernel void main0(uint i [[thread_index_in_threadgroup]])\n{\n}\n";
	const std::string text  = fn(in, bda) + fn(in, raw) + fn(in, fmt) + fn(in, node) + fn(in, read) + fn(in, other) + tail;
	std::string msl = text;
	PSM_CHECK(MslCallHelpers(msl, msl.size() + 1) == 0 && msl == text); // below the size: unchanged
	PSM_CHECK(MslCallHelpers(msl, 0) == 5);
	PSM_CHECK(msl == fn(out, bda) + fn(out, raw) + fn(out, fmt) + fn(out, node) + fn(out, read) + fn(in, other) + tail);
	PSM_CHECK(MslCallHelpers(msl, 0) == 0); // (once)
	// a call of a helper on the line after the attribute of another function is no definition of it
	std::string call = in + "uint spvMix(uint a)\n{\n    return get_bda_pointer(a);\n}\n";
	const std::string kept = call;
	PSM_CHECK(MslCallHelpers(call, 0) == 0 && call == kept);
}

PSM_TEST_MAIN()
