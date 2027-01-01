// psm-src: tests/psm/psm_dispcap_stub.mm
// psm-src: tests/psm/psm_ptrcap_stub.cpp
// psm_vbuf.mm: V# fields, vertex formats, and vertex/index buffers over synthetic guest memory.
#define PSM_MEMORY_TESTS 1
#include "graphics/psm/psm_memory.mm"
#include "graphics/psm/psm_vbuf.mm"
#include "psm_test.h"

namespace Guest {
uint64_t g_bias = 0;
uint64_t (*g_call_guest)(uint64_t, const uint64_t*) = nullptr;
} // namespace Guest

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
using BFmt = Prospero::BufferFormat;

PSM_TEST(vsharp_fields) {
	// base 0x12_3456_7890, stride 24, 100 records, format 32_32_32 float, dst_sel x y z 1.
	const uint32_t w[4] = {0x34567890u, 0x0012u | (24u << 16u), 100u,
	                       4u | (5u << 3u) | (6u << 6u) | (1u << 9u) | (74u << 12u) | (2u << 21u) | (1u << 23u) |
	                           (3u << 28u)};
	const auto v = DecodeVSharp(w);
	PSM_EQ(v.address, 0x1234567890ull);
	PSM_EQ(v.stride, 24u);
	PSM_EQ(v.num_records, 100u);
	PSM_EQ(v.Bytes(), 2400u);
	PSM_EQ(v.format, uint32_t(BFmt::k32_32_32Float));
	PSM_EQ(int(v.dst_sel[0]), 4);
	PSM_EQ(int(v.dst_sel[3]), 1);
	PSM_EQ(int(v.index_stride), 2);
	PSM_CHECK(v.add_tid && !v.swizzle && !v.IsNull());
	PSM_EQ(int(v.out_of_bounds), 3);
	const ShaderBufferResource r {{w[0], w[1], w[2], w[3]}};
	PSM_EQ(v.address, r.Base48()); // the same fields as the recompiler's own decoding
	PSM_EQ(v.Bytes(), r.GetSize());
	const uint32_t raw[4] = {0x1000u, 2u, 4096u, 0};
	PSM_EQ(DecodeVSharp(raw).Bytes(), 4096u); // stride 0: records are bytes
	const uint32_t null[4] = {};
	PSM_CHECK(DecodeVSharp(null).IsNull());
}

PSM_TEST(vertex_formats) {
	const auto is = [](BFmt f, uint32_t n, MTLVertexFormat m, uint32_t bytes) {
		const auto i = VertexFormat(f, n);
		return i.format == uint32_t(m) && i.bytes == bytes;
	};
	PSM_CHECK(is(BFmt::k32_32_32Float, 3, MTLVertexFormatFloat3, 12));
	PSM_CHECK(is(BFmt::k32_32_32_32Float, 3, MTLVertexFormatFloat3, 12)); // only what is fetched
	PSM_CHECK(is(BFmt::k32_32Float, 4, MTLVertexFormatFloat2, 8));
	PSM_CHECK(is(BFmt::k32Float, 1, MTLVertexFormatFloat, 4));
	PSM_CHECK(is(BFmt::k16_16_16_16Float, 4, MTLVertexFormatHalf4, 8));
	PSM_CHECK(is(BFmt::k16_16Float, 2, MTLVertexFormatHalf2, 4));
	PSM_CHECK(is(BFmt::k16_16SNorm, 2, MTLVertexFormatShort2Normalized, 4));
	PSM_CHECK(is(BFmt::k8_8_8_8UNorm, 4, MTLVertexFormatUChar4Normalized, 4));
	PSM_CHECK(is(BFmt::k8_8_8_8SNorm, 4, MTLVertexFormatChar4Normalized, 4));
	PSM_CHECK(is(BFmt::k8_8_8_8UInt, 4, MTLVertexFormatUChar4, 4));
	PSM_CHECK(is(BFmt::k16_16_16_16UInt, 4, MTLVertexFormatUShort4, 8));
	PSM_CHECK(is(BFmt::k32UInt, 1, MTLVertexFormatUInt, 4));
	PSM_CHECK(is(BFmt::k32_32_32_32SInt, 4, MTLVertexFormatInt4, 16));
	PSM_CHECK(is(BFmt::k10_10_10_2UNorm, 4, MTLVertexFormatUInt1010102Normalized, 4));
	PSM_CHECK(is(BFmt::k11_11_10Float, 3, MTLVertexFormatFloatRG11B10, 4));
	// Fewer than the element has: only where the Vulkan renderer's lists have them so.
	PSM_CHECK(is(BFmt::k16_16_16_16Float, 2, MTLVertexFormatHalf2, 4));
	PSM_CHECK(is(BFmt::k16_16_16_16Float, 3, MTLVertexFormatHalf4, 8));
	PSM_CHECK(is(BFmt::k16_16_16_16SNorm, 3, MTLVertexFormatShort4Normalized, 8));
	PSM_CHECK(is(BFmt::k16_16_16_16SNorm, 2, MTLVertexFormatShort4Normalized, 8));
	PSM_CHECK(is(BFmt::k16_16SNorm, 1, MTLVertexFormatShort2Normalized, 4));
	PSM_CHECK(is(BFmt::k8_8_8_8UNorm, 1, MTLVertexFormatUCharNormalized, 1));
	PSM_CHECK(is(BFmt::k8_8_8_8UNorm, 3, MTLVertexFormatUChar4Normalized, 4));
	PSM_CHECK(is(BFmt::k8_8_8_8SNorm, 2, MTLVertexFormatChar2Normalized, 2));
	PSM_CHECK(is(BFmt::k8_8_8_8SNorm, 1, MTLVertexFormatChar4Normalized, 4));
	PSM_CHECK(is(BFmt::k8_8_8_8UInt, 2, MTLVertexFormatUChar2, 2));
	PSM_CHECK(is(BFmt::k32_32_32_32Float, 1, MTLVertexFormatFloat, 4));
	PSM_CHECK(is(BFmt::k32_32_32Float, 2, MTLVertexFormatFloat2, 8));
	PSM_CHECK(is(BFmt::k32_32Float, 1, MTLVertexFormatFloat2, 8));
	PSM_CHECK(is(BFmt::k32_32_32_32UInt, 2, MTLVertexFormatUInt4, 16));
	PSM_CHECK(VertexFormat(BFmt::k8_8_8_8UScaled).scaled && !VertexFormat(BFmt::k8_8_8_8UInt).scaled);
	PSM_EQ(VertexFormat(BFmt::k2_10_10_10UNorm).format, 0u); // Metal has none
	PSM_EQ(VertexFormat(BFmt::kInvalid).format, 0u);
	PSM_EQ(BufferFormatBytes(BFmt::k32_32_32Float), 12u);
	PSM_EQ(BufferFormatBytes(BFmt::k2_10_10_10UNorm), 4u);
	PSM_EQ(BufferFormatBytes(BFmt::k8UNorm), 1u);
	PSM_EQ(VerticesInside(100, 24, 12), 4u); // 0, 24, 48, 72 end at 84; 96 does not fit
	PSM_EQ(VerticesInside(8, 24, 12), 0u);
}

PSM_TEST(buffers) {
	if (PsmTest::Device() == nil) return;
	constexpr uint64_t base = 0x300000000ull, size = 1u << 20u;
	void* p = mmap(nullptr, size * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
	Guest::g_bias = reinterpret_cast<uint64_t>(p) - base;
	Memory::Init(PsmTest::Device(), PsmTest::Queue());
	Memory::OnMap(base, size); // the second MiB stays unmapped for the guest

	uint32_t w[4] = {0, 3u | (16u << 16u), 64u, 0};
	const auto v  = BindBuffer(w);
	PSM_CHECK(!v.null && v.ref.size == 1024 && v.asked == 1024);
	w[2]          = 1u << 20u; // 16 MiB: runs past the mapping
	const auto cut = BindBuffer(w);
	PSM_CHECK(!cut.null && cut.ref.size == size && cut.asked == 16u << 20u);
	const uint32_t null[4] = {};
	PSM_CHECK(BindBuffer(null).null && BindBuffer(null).ref.buffer != nil);
	const uint32_t wild[4] = {0x1000u, 0x55u, 64u, 0};
	PSM_CHECK(BindBuffer(wild).null); // not mapped

	// Vertices: in place; a misaligned buffer and one whose end is missing are copied.
	auto* bytes = static_cast<uint8_t*>(p);
	for (uint64_t i = 0; i < size; i++) bytes[i] = uint8_t(i * 7);
	ShaderVertexInputBuffer vb;
	vb.addr        = base + 4096;
	vb.stride      = 16;
	vb.num_records = 100;
	PSM_EQ(BindVertexBuffer(vb).ref.gpu_address, Memory::GpuAddress(base + 4096));
	vb.addr = base + 4097;
	const auto odd = BindVertexBuffer(vb);
	PSM_CHECK(odd.ref.offset % 4 == 0 && odd.ref.gpu_address != Memory::GpuAddress(base + 4097));
	PSM_CHECK(std::memcmp(static_cast<uint8_t*>(odd.ref.buffer.contents) + odd.ref.offset, bytes + 4097, 1600) == 0);
	vb.addr         = base + size - 160; // ten vertices left
	const auto tail = BindVertexBuffer(vb, 20);
	PSM_EQ(tail.ref.size, 320u);
	const auto* t = static_cast<const uint8_t*>(tail.ref.buffer.contents) + tail.ref.offset;
	PSM_CHECK(std::memcmp(t, bytes + size - 160, 160) == 0 && t[160] == 0 && t[319] == 0);

	// Indices.
	bytes[0] = 1, bytes[1] = 2, bytes[2] = 255, bytes[3] = 7;
	const auto i8 = BindIndexBuffer(base, 4, 2, true);
	PSM_CHECK(i8.type == MTLIndexTypeUInt16 && i8.count == 4 && i8.address == 0);
	const auto* wide = reinterpret_cast<const uint16_t*>(static_cast<uint8_t*>(i8.buffer.contents) + i8.offset);
	PSM_CHECK(wide[0] == 1 && wide[2] == 0xffff && wide[3] == 7);
	const auto plain = BindIndexBuffer(base, 4, 2);
	PSM_EQ(int(reinterpret_cast<const uint16_t*>(static_cast<uint8_t*>(plain.buffer.contents) + plain.offset)[2]), 255);
	PSM_EQ(IndexedVertexCount(base, 4, 2), 8u);
	const auto i16 = BindIndexBuffer(base + 16, 10, 0);
	PSM_CHECK(i16.address == base + 16 && i16.type == MTLIndexTypeUInt16 && i16.offset % 2 == 0);
	const auto i32 = BindIndexBuffer(base + 18, 10, 1); // misaligned
	PSM_CHECK(i32.type == MTLIndexTypeUInt32 && i32.offset % 4 == 0 && i32.address == 0);
	PSM_EQ(BindIndexBuffer(base + size - 8, 100, 0).count, 4u); // cut at the mapping
	PSM_CHECK(BindIndexBuffer(base + size + 16, 4, 0).buffer == nil);
	Memory::Shutdown();
}

PSM_TEST_MAIN()
