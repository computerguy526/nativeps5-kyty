// psm-src: src/graphics/psm/psm_spirv.cpp
// psm-src: src/graphics/psm/psm_segptr.cpp
// psm-flags: -I/opt/homebrew/opt/spirv-cross/include -DXXH_INLINE_ALL
// psm-flags: /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-msl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-glsl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-core.a
// The compute text passes MslVectorRows (NPS5_PSM_VECTOR_ROWS) and MslBdaFast (NPS5_PSM_BDA_FAST), psm_spirv.h: which texts they
// change, and on the GPU that the changed text computes the same words as the original for every input, the edges included
// (rows that end behind the buffer, byte addresses that wrap, guest pages that are missing or outside the table). Made-up
// programs in the converter's shapes; no game data.
#include "graphics/psm/psm_spirv.h"

#include "psm_test.h"

#include <string>

using namespace Libs::Graphics::Psm;

namespace {

// One checked read of the recompiler's buffer loads (SPIRV-Cross form), at `indent` spaces.
std::string Element(const std::string& pad, const std::string& a, const std::string& i, const std::string& r, const std::string& address,
                    const std::string& array = "spvDescriptorSet0.buffers[0u]->_m0") {
	return pad + "uint " + a + " = " + address + ";\n" + pad + "uint " + i + " = ((" + a + " >= _c) ? " + a + " : 4294967295u) >> 2u;\n" + pad + "uint " + r +
	       ";\n" + pad + "if (" + i + " < _n)\n" + pad + "{\n" + pad + "    " + r + " = " + array + "[" + i + "];\n" + pad + "}\n" + pad + "else\n" + pad +
	       "{\n" + pad + "    " + r + " = 0u;\n" + pad + "}\n";
}

// A kernel: thread t reads rows at X = xs[t] (three shapes of address) and stores what it read.
std::string RowsKernel(const std::string& reads, uint32_t outs) {
	return "#include <metal_stdlib>\n#include <simd/simd.h>\n\nusing namespace metal;\n\nstruct _B\n{\n    uint _m0[1];\n};\nstruct S0\n{\n    const device _B* "
	       "buffers[1];\n};\n\nkernel void main0(const device _B* in [[buffer(1)]], device uint* out [[buffer(0)]], const device uint* xs [[buffer(2)]], constant "
	       "uint2& prm [[buffer(3)]], uint t [[thread_position_in_grid]])\n{\n    S0 spvDescriptorSet0;\n    spvDescriptorSet0.buffers[0] = in;\n    uint _c = "
	       "prm.x;\n    uint _n = prm.y;\n    uint _x = xs[t];\n    uint _y = _x * 1u;\n" +
	       reads + "    out[t * " + std::to_string(outs) + "u + 0u] = _r0;\n" + [&] {
		       std::string s;
		       for (uint32_t k = 1; k < outs; k++) s += "    out[t * " + std::to_string(outs) + "u + " + std::to_string(k) + "u] = _r" + std::to_string(k) + ";\n";
		       return s;
	       }() + "}\n";
}

std::string Rows() {
	const std::string pad = "    ";
	std::string       s;
	// 3 in a row from X (first without an offset), 4 in a row from X + 16, 2 in a row of "(_y + 40u)" (a word before the offset)
	s += Element(pad, "_a0", "_i0", "_r0", "(_x) + _c") + Element(pad, "_a1", "_i1", "_r1", "((_x) + 4u) + _c") + Element(pad, "_a2", "_i2", "_r2", "((_x) + 8u) + _c");
	s += Element(pad, "_a3", "_i3", "_r3", "((_x) + 16u) + _c") + Element(pad, "_a4", "_i4", "_r4", "((_x) + 20u) + _c") +
	     Element(pad, "_a5", "_i5", "_r5", "((_x) + 24u) + _c") + Element(pad, "_a6", "_i6", "_r6", "((_x) + 28u) + _c");
	s += Element(pad, "_a7", "_i7", "_r7", "(_y + 40u) + _c") + Element(pad, "_a8", "_i8", "_r8", "(_y + 44u) + _c");
	return s;
}

PSM_TEST(vector_rows_text) {
	std::string text = RowsKernel(Rows(), 9);
	const auto  rows = MslVectorRows(text);
	PSM_EQ(rows, 3u);
	PSM_CHECK(text.find("psm_vrow3(&spvDescriptorSet0.buffers[0u]->_m0[_i0])") != std::string::npos);
	PSM_CHECK(text.find("psm_vrow4(&spvDescriptorSet0.buffers[0u]->_m0[_i3])") != std::string::npos);
	PSM_CHECK(text.find("psm_vrow2(&spvDescriptorSet0.buffers[0u]->_m0[_i7])") != std::string::npos);
	PSM_CHECK(text.find("if ((_a0 >= _c) && (_a0 <= 4294967279u) && ((_i0 + 2u) < _n))") != std::string::npos);
	// The original reads stay in the else branch.
	PSM_CHECK(text.find("        if (_i2 < _n)\n") != std::string::npos);
	// Again: nothing left to do.
	std::string again = text;
	PSM_EQ(MslVectorRows(again), 0u);
	PSM_CHECK(again == text);
}

PSM_TEST(vector_rows_refused) {
	const std::string pad = "    ";
	// offsets not 4 apart, other buffers, other bounds: no row
	for (const auto& reads: {Element(pad, "_a0", "_i0", "_r0", "(_x) + _c") + Element(pad, "_a1", "_i1", "_r1", "((_x) + 8u) + _c"),
	                         Element(pad, "_a0", "_i0", "_r0", "(_x) + _c") +
	                             Element(pad, "_a1", "_i1", "_r1", "((_x) + 4u) + _c", "spvDescriptorSet0.buffers[1u]->_m0"),
	                         Element(pad, "_a0", "_i0", "_r0", "(_x) + _c") + Element(pad, "_a1", "_i1", "_r1", "((_y) + 4u) + _c")}) {
		std::string text = RowsKernel(reads, 2);
		const auto  copy = text;
		PSM_EQ(MslVectorRows(text), 0u);
		PSM_CHECK(text == copy);
	}
	// A base that is a read of the row itself (data-dependent address): no row.
	{
		std::string text = RowsKernel(Element(pad, "_a0", "_i0", "_r0", "(_r0) + _c") + Element(pad, "_a1", "_i1", "_r1", "((_r0) + 4u) + _c"), 2);
		const auto  copy = text;
		PSM_EQ(MslVectorRows(text), 0u);
		PSM_CHECK(text == copy);
	}
	// A volatile buffer anywhere: the text stays.
	{
		std::string text = RowsKernel(Rows(), 9);
		text.insert(text.find("kernel void"), "// volatile device\n");
		const auto copy = text;
		PSM_EQ(MslVectorRows(text), 0u);
		PSM_CHECK(text == copy);
	}
}

// Runs the kernel text over every xs value, returns the words it stored.
std::vector<uint32_t> RunRows(const std::string& text, const std::vector<uint32_t>& xs, uint32_t c, uint32_t n, uint32_t outs) {
	id<MTLLibrary> lib = PsmTest::Library([NSString stringWithUTF8String:text.c_str()]);
	if (lib == nil) return {};
	NSError*                    error = nil;
	id<MTLComputePipelineState> pso   = [PsmTest::Device() newComputePipelineStateWithFunction:[lib newFunctionWithName:@"main0"] error:&error];
	PSM_CHECK(pso != nil);
	if (pso == nil) return {};
	std::vector<uint32_t> data(n + 64); // the buffer: n dwords the kernel may read (+ room the original never reads)
	for (size_t k = 0; k < data.size(); k++) data[k] = 0x9e3779b9u * static_cast<uint32_t>(k + 1);
	const uint32_t  prm[2] = {c, n};
	id<MTLBuffer>   in = PsmTest::Buffer(data.data(), data.size() * 4), x = PsmTest::Buffer(xs.data(), xs.size() * 4);
	id<MTLBuffer>   out = PsmTest::Buffer(nullptr, xs.size() * outs * 4), p = PsmTest::Buffer(prm, sizeof(prm));
	std::memset(out.contents, 0xcd, out.length);
	PsmTest::Run(^(id<MTLCommandBuffer> cb) {
	  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	  [e setComputePipelineState:pso];
	  [e setBuffer:out offset:0 atIndex:0];
	  [e setBuffer:in offset:0 atIndex:1];
	  [e setBuffer:x offset:0 atIndex:2];
	  [e setBuffer:p offset:0 atIndex:3];
	  [e dispatchThreads:MTLSizeMake(xs.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
	  [e endEncoding];
	});
	const auto* w = static_cast<const uint32_t*>(out.contents);
	return {w, w + xs.size() * outs};
}

PSM_TEST(vector_rows_gpu_exact) {
	if (PsmTest::Device() == nil) return;
	const std::string original = RowsKernel(Rows(), 9);
	std::string       rows     = original;
	PSM_EQ(MslVectorRows(rows), 3u);
	for (const uint32_t c: {0u, 8u, 6u, 0xfffffff0u}) {
		for (const uint32_t n: {64u, 13u, 1u}) {
			std::vector<uint32_t> xs;
			for (uint32_t x = 0; x < 300; x += 2) xs.push_back(x); // aligned, unaligned, rows ending behind n
			for (uint32_t d = 1; d <= 64; d++) xs.push_back(0u - d); // X + 4k and (X + 4k) + c wrap
			for (const uint32_t x: {0x7ffffffcu, 0xffffffefu - c, 0xfffffff0u - c, 4u * n - 8u, 4u * n - 12u - c}) xs.push_back(x);
			while (xs.size() % 32 != 0) xs.push_back(xs.size());
			const auto a = RunRows(original, xs, c, n, 9), b = RunRows(rows, xs, c, n, 9);
			PSM_CHECK(!a.empty() && a == b);
			uint32_t first = 0;
			for (; first < a.size() && first < b.size() && a[first] == b[first]; first++) {
			}
			if (a != b && !a.empty() && !b.empty()) std::printf("  c %u n %u: first difference at word %u (thread %u): %08x vs %08x\n", c, n, first, first / 9, a[first], b[first]);
		}
	}
}

// The recompiler's page-table helper (SPIRV-Cross form, made a called function by ShaderFlagHelperCalls) and a kernel calling it.
const char* BdaKernel = R"(#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

struct _78
{
    ulong _m0[1];
};

struct _19
{
    uint _m0[1];
};

static __attribute__((noinline))
ulong get_bda_pointer(ulong _678, device _78& bda_pagetable, device _19& fault_buffer)
{
    ulong _681 = _678 >> 14ul;
    bool _684 = _681 < 67108864ul;
    uint _687 = _684 ? uint(_681) : 0u;
    ulong _690 = bda_pagetable._m0[_687];
    ulong _692 = _684 ? _690 : 0ul;
    ulong _711;
    if (_692 == 0ul)
    {
        if (_684)
        {
            uint _707 = atomic_fetch_or_explicit((device atomic_uint*)&fault_buffer._m0[_687 >> 5u], 1u << (_687 & 31u), memory_order_relaxed);
        }
        _711 = 0ul;
    }
    else
    {
        _711 = _692 + (_678 & 16383ul);
    }
    return _711;
}

kernel void main0(device _78& bda_pagetable [[buffer(0)]], device _19& fault_buffer [[buffer(1)]], const device ulong* addr [[buffer(2)]], device ulong* out [[buffer(3)]], uint t [[thread_position_in_grid]])
{
    out[t] = get_bda_pointer(addr[t], bda_pagetable, fault_buffer) ^ get_bda_pointer(addr[t] + 4ul, bda_pagetable, fault_buffer);
}
)";

PSM_TEST(bda_fast_text) {
	std::string text = BdaKernel;
	PSM_CHECK(MslBdaFast(text));
	PSM_CHECK(text.find("static __attribute__((noinline))\nulong psm_bda_miss(ulong _678, device _78& bda_pagetable, device _19& fault_buffer)") !=
	          std::string::npos);
	PSM_CHECK(text.find("static inline __attribute__((always_inline))\nulong get_bda_pointer(ulong psm_a, device _78& bda_pagetable, device _19& fault_buffer)") !=
	          std::string::npos);
	PSM_CHECK(text.find("if (psm_e != 0ul) return psm_e + (psm_a & 16383ul);") != std::string::npos);
	std::string again = text;
	PSM_CHECK(!MslBdaFast(again)); // (now inline: nothing to do)
	// An inline helper (no HelperCalls), or another body (segment pointers): the text stays.
	std::string inl = BdaKernel;
	inl.replace(inl.find("static __attribute__((noinline))"), 32, "static inline __attribute__((always_inline))");
	const auto copy = inl;
	PSM_CHECK(!MslBdaFast(inl) && inl == copy);
	std::string other = BdaKernel;
	other.replace(other.find("16383ul);"), 9, "4095ul);\n    _711 = _711;");
	const auto copy2 = other;
	PSM_CHECK(!MslBdaFast(other) && other == copy2);
}

PSM_TEST(bda_fast_gpu_exact) {
	if (PsmTest::Device() == nil) return;
	std::string fast = BdaKernel;
	PSM_CHECK(MslBdaFast(fast));
	// table: 64 pages, every third one missing; addresses in, at the edge of, and outside the table (page >= 2^26)
	std::vector<uint64_t> table(64), addr;
	for (uint32_t p = 0; p < table.size(); p++) table[p] = p % 3 == 1 ? 0 : 0x100000000ull + p * 0x10000ull;
	for (uint64_t p = 0; p < 64; p++) {
		for (const uint64_t o: {0ull, 4ull, 16380ull, 16383ull, 777ull}) addr.push_back(p * 16384 + o);
	}
	for (const uint64_t a: {(1ull << 40) - 4, 1ull << 40, (1ull << 40) + 16384, ~0ull, ~0ull - 3}) addr.push_back(a);
	while (addr.size() % 32 != 0) addr.push_back(addr.size() * 4);
	std::vector<std::vector<uint64_t>> outs;
	std::vector<std::vector<uint32_t>> faults;
	for (const std::string* text: {static_cast<const std::string*>(nullptr), static_cast<const std::string*>(&fast)}) {
		const std::string src = text == nullptr ? std::string(BdaKernel) : *text;
		id<MTLLibrary>    lib = PsmTest::Library([NSString stringWithUTF8String:src.c_str()]);
		if (lib == nil) return;
		NSError*                    error = nil;
		id<MTLComputePipelineState> pso   = [PsmTest::Device() newComputePipelineStateWithFunction:[lib newFunctionWithName:@"main0"] error:&error];
		PSM_CHECK(pso != nil);
		if (pso == nil) return;
		std::vector<uint64_t> big(1u << 16); // the original reads entry 0 for pages outside; the table is read only below 64 here
		std::copy(table.begin(), table.end(), big.begin());
		id<MTLBuffer> t = PsmTest::Buffer(big.data(), big.size() * 8), f = PsmTest::Buffer(nullptr, 4096), a = PsmTest::Buffer(addr.data(), addr.size() * 8);
		id<MTLBuffer> o = PsmTest::Buffer(nullptr, addr.size() * 8);
		std::memset(f.contents, 0, f.length);
		PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
		  [e setComputePipelineState:pso];
		  [e setBuffer:t offset:0 atIndex:0];
		  [e setBuffer:f offset:0 atIndex:1];
		  [e setBuffer:a offset:0 atIndex:2];
		  [e setBuffer:o offset:0 atIndex:3];
		  [e dispatchThreads:MTLSizeMake(addr.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
		  [e endEncoding];
		});
		const auto* ow = static_cast<const uint64_t*>(o.contents);
		const auto* fw = static_cast<const uint32_t*>(f.contents);
		outs.emplace_back(ow, ow + addr.size());
		faults.emplace_back(fw, fw + 1024);
	}
	PSM_CHECK(outs.size() == 2 && outs[0] == outs[1]);
	PSM_CHECK(faults.size() == 2 && faults[0] == faults[1]);
	PSM_CHECK(faults.size() == 2 && faults[0][0] != 0); // (the missing pages were noted)
}

} // namespace

PSM_TEST_MAIN()
