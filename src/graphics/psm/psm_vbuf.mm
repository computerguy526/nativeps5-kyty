// psm: V#s, vertex, index and constant buffers -> guest memory on the GPU (psm_vbuf.h).

#import <Metal/Metal.h>

#include "graphics/psm/psm_vbuf.h"

#ifdef PSM_MEMORY_TESTS
#include "common/guestAddress.h"
#else
#include "kernel/memory.h"
#endif

#include <algorithm>
#include <cstring>

namespace Libs::Graphics::Psm {

namespace {

using BF = Prospero::BufferFormat;

// How a buffer format lays out one element.
enum class Kind : uint8_t { None, UNorm, SNorm, UScaled, SScaled, UInt, SInt, Float };
struct Layout {
	uint8_t bits       = 0; // of each component (0: packed)
	uint8_t components = 0;
	Kind    kind       = Kind::None;
};

// The first (UNorm/UInt) format of each run and the kinds that follow it, in the order the
// hardware numbers them.
Layout LayoutOf(BF format) {
	const auto f    = static_cast<uint32_t>(format);
	const auto norm = [&](BF first, uint8_t bits, uint8_t components) {
		static constexpr Kind kinds[] = {Kind::UNorm,   Kind::SNorm, Kind::UScaled, Kind::SScaled,
		                                 Kind::UInt,    Kind::SInt,  Kind::Float};
		return Layout {bits, components, kinds[f - static_cast<uint32_t>(first)]};
	};
	const auto wide = [&](BF first, uint8_t components) {
		static constexpr Kind kinds[] = {Kind::UInt, Kind::SInt, Kind::Float};
		return Layout {32, components, kinds[f - static_cast<uint32_t>(first)]};
	};
	const auto in = [&](BF first, BF last) {
		return f >= static_cast<uint32_t>(first) && f <= static_cast<uint32_t>(last);
	};
	if (in(BF::k8UNorm, BF::k8SInt)) return norm(BF::k8UNorm, 8, 1);
	if (in(BF::k16UNorm, BF::k16Float)) return norm(BF::k16UNorm, 16, 1);
	if (in(BF::k8_8UNorm, BF::k8_8SInt)) return norm(BF::k8_8UNorm, 8, 2);
	if (in(BF::k32UInt, BF::k32Float)) return wide(BF::k32UInt, 1);
	if (in(BF::k16_16UNorm, BF::k16_16Float)) return norm(BF::k16_16UNorm, 16, 2);
	if (in(BF::k8_8_8_8UNorm, BF::k8_8_8_8SInt)) return norm(BF::k8_8_8_8UNorm, 8, 4);
	if (in(BF::k32_32UInt, BF::k32_32Float)) return wide(BF::k32_32UInt, 2);
	if (in(BF::k16_16_16_16UNorm, BF::k16_16_16_16Float)) return norm(BF::k16_16_16_16UNorm, 16, 4);
	if (in(BF::k32_32_32UInt, BF::k32_32_32Float)) return wide(BF::k32_32_32UInt, 3);
	if (in(BF::k32_32_32_32UInt, BF::k32_32_32_32Float)) return wide(BF::k32_32_32_32UInt, 4);
	return {};
}

// MTLVertexFormat of `n` components.
MTLVertexFormat Pick(const MTLVertexFormat (&formats)[4], uint32_t n) {
	return formats[n - 1];
}

const uint8_t* HostBytes(uint64_t address, uint64_t size) {
#ifdef PSM_MEMORY_TESTS
	(void)size;
	return Guest::Ptr<const uint8_t>(address);
#else
	return static_cast<const uint8_t*>(LibKernel::Memory::GuestReadPtr(address, size));
#endif
}

BufferView NullView() {
	BufferView view;
	view.ref  = Memory::Null();
	view.null = true;
	return view;
}

} // namespace

VSharp DecodeVSharp(const uint32_t* w) {
	VSharp v;
	v.address       = (uint64_t {w[1] & 0xffffu} << 32u) | w[0];
	v.stride        = (w[1] >> 16u) & 0x3fffu;
	v.swizzle       = (w[1] >> 31u) != 0;
	v.num_records   = w[2];
	v.dst_sel[0]    = w[3] & 7u;
	v.dst_sel[1]    = (w[3] >> 3u) & 7u;
	v.dst_sel[2]    = (w[3] >> 6u) & 7u;
	v.dst_sel[3]    = (w[3] >> 9u) & 7u;
	v.format        = (w[3] >> 12u) & 0x7fu;
	v.index_stride  = (w[3] >> 21u) & 3u;
	v.add_tid       = ((w[3] >> 23u) & 1u) != 0;
	v.out_of_bounds = (w[3] >> 28u) & 3u;
	return v;
}

VertexFormatInfo VertexFormat(Prospero::BufferFormat format, uint32_t components) {
	VertexFormatInfo info;
	switch (format) {
		case BF::k10_10_10_2UNorm: return {uint32_t(MTLVertexFormatUInt1010102Normalized), 4, false};
		case BF::k10_10_10_2SNorm: return {uint32_t(MTLVertexFormatInt1010102Normalized), 4, false};
		case BF::k11_11_10Float: return {uint32_t(MTLVertexFormatFloatRG11B10), 4, false};
		case BF::k9_9_9_5Float: return {uint32_t(MTLVertexFormatFloatRGB9E5), 4, false};
		default: break;
	}
	const auto layout = LayoutOf(format);
	if (layout.components == 0) return info;
	// Fewer components than the guest's element has, where the Vulkan renderer reads fewer
	// (shaders.cpp NarrowInputFormat): the pipelines of its lists are a draw's then.
	const auto fewest = [&]() -> uint32_t {
		switch (format) {
			case BF::k32_32_32_32Float:
			case BF::k32_32_32Float: return 1;
			case BF::k16_16_16_16Float:
			case BF::k8_8_8_8UNorm:
			case BF::k8_8_8_8UInt: return components <= 2u ? 1 : 4;
			case BF::k8_8_8_8SNorm: return components == 2u ? 2 : 4;
			default: return 4;
		}
	}();
	const uint32_t n = std::min<uint32_t>(std::max(std::clamp<uint32_t>(components, 1, 4), fewest), layout.components);
	info.bytes       = n * layout.bits / 8u;
	info.scaled      = layout.kind == Kind::UScaled || layout.kind == Kind::SScaled;

	static constexpr MTLVertexFormat un8[] = {MTLVertexFormatUCharNormalized, MTLVertexFormatUChar2Normalized,
	                                          MTLVertexFormatUChar3Normalized, MTLVertexFormatUChar4Normalized};
	static constexpr MTLVertexFormat sn8[] = {MTLVertexFormatCharNormalized, MTLVertexFormatChar2Normalized,
	                                          MTLVertexFormatChar3Normalized, MTLVertexFormatChar4Normalized};
	static constexpr MTLVertexFormat u8[]  = {MTLVertexFormatUChar, MTLVertexFormatUChar2, MTLVertexFormatUChar3,
	                                          MTLVertexFormatUChar4};
	static constexpr MTLVertexFormat s8[]  = {MTLVertexFormatChar, MTLVertexFormatChar2, MTLVertexFormatChar3,
	                                          MTLVertexFormatChar4};
	static constexpr MTLVertexFormat un16[] = {
	    MTLVertexFormatUShortNormalized, MTLVertexFormatUShort2Normalized, MTLVertexFormatUShort3Normalized,
	    MTLVertexFormatUShort4Normalized};
	static constexpr MTLVertexFormat sn16[] = {MTLVertexFormatShortNormalized, MTLVertexFormatShort2Normalized,
	                                           MTLVertexFormatShort3Normalized, MTLVertexFormatShort4Normalized};
	static constexpr MTLVertexFormat u16[]  = {MTLVertexFormatUShort, MTLVertexFormatUShort2,
	                                           MTLVertexFormatUShort3, MTLVertexFormatUShort4};
	static constexpr MTLVertexFormat s16[]  = {MTLVertexFormatShort, MTLVertexFormatShort2,
	                                           MTLVertexFormatShort3, MTLVertexFormatShort4};
	static constexpr MTLVertexFormat f16[]  = {MTLVertexFormatHalf, MTLVertexFormatHalf2,
	                                           MTLVertexFormatHalf3, MTLVertexFormatHalf4};
	static constexpr MTLVertexFormat u32[]  = {MTLVertexFormatUInt, MTLVertexFormatUInt2, MTLVertexFormatUInt3,
	                                           MTLVertexFormatUInt4};
	static constexpr MTLVertexFormat s32[]  = {MTLVertexFormatInt, MTLVertexFormatInt2, MTLVertexFormatInt3,
	                                           MTLVertexFormatInt4};
	static constexpr MTLVertexFormat f32[]  = {MTLVertexFormatFloat, MTLVertexFormatFloat2,
	                                           MTLVertexFormatFloat3, MTLVertexFormatFloat4};
	MTLVertexFormat host = MTLVertexFormatInvalid;
	const bool      narrow = layout.bits == 8, half = layout.bits == 16;
	switch (layout.kind) {
		case Kind::UNorm: host = narrow ? Pick(un8, n) : Pick(un16, n); break;
		case Kind::SNorm: host = narrow ? Pick(sn8, n) : Pick(sn16, n); break;
		case Kind::UScaled:
		case Kind::UInt: host = narrow ? Pick(u8, n) : half ? Pick(u16, n) : Pick(u32, n); break;
		case Kind::SScaled:
		case Kind::SInt: host = narrow ? Pick(s8, n) : half ? Pick(s16, n) : Pick(s32, n); break;
		case Kind::Float: host = half ? Pick(f16, n) : Pick(f32, n); break;
		case Kind::None: break;
	}
	info.format = uint32_t(host);
	return info;
}

uint32_t BufferFormatBytes(Prospero::BufferFormat format) {
	const auto f = static_cast<uint32_t>(format);
	if (f >= static_cast<uint32_t>(BF::k11_11_10UNorm) && f <= static_cast<uint32_t>(BF::k10_10_10_2SInt)) {
		return 4;
	}
	switch (format) {
		case BF::k9_9_9_5Float:
		case BF::k8_8_8_8Srgb:
		case BF::k10_10_10_2Float: return 4;
		case BF::k5_6_5UNorm:
		case BF::k5_5_5_1UNorm:
		case BF::k1_5_5_5UNorm:
		case BF::k4_4_4_4UNorm:
		case BF::k8_8Srgb: return 2;
		case BF::k8Srgb: return 1;
		default: break;
	}
	const auto layout = LayoutOf(format);
	return uint32_t(layout.components) * layout.bits / 8u;
}

uint32_t VerticesInside(uint64_t bytes, uint32_t stride, uint32_t attribute_end) {
	if (bytes < attribute_end) return 0;
	if (stride == 0) return UINT32_MAX;
	return uint32_t(std::min<uint64_t>((bytes - attribute_end) / stride + 1u, UINT32_MAX));
}

BufferView BindBuffer(const uint32_t* words, Memory::Access access, uint64_t max_bytes) {
	const auto v     = DecodeVSharp(words);
	uint64_t   bytes = v.Bytes();
	// A zero-stride payload V# checks nothing but num_records == 0: the shader may read on.
	if (v.stride == 0 && v.out_of_bounds == 2 && bytes != 0) bytes = std::max(bytes, max_bytes);
	if (v.IsNull()) return NullView();
	// Unbounded ("the rest of memory"): what the shader can reach, when that is known.
	if (v.num_records == UINT32_MAX && max_bytes != 0) bytes = std::min(bytes, max_bytes);
	return BindRange(v.address, bytes, access);
}

BufferView BindRange(uint64_t address, uint64_t bytes, Memory::Access access) {
	if (address == 0 || bytes == 0) return NullView();
	BufferView view;
	view.ref     = Memory::Resolve(address, bytes, access);
	view.address = address;
	view.asked   = bytes;
	if (!view.ref) return NullView();
	return view;
}

BufferView BindVertexBuffer(const ShaderVertexInputBuffer& binding, uint32_t vertices) {
	const uint64_t stride = binding.stride;
	uint64_t       bytes  = stride == 0 ? std::max<uint64_t>(binding.num_records, 16) : stride * binding.num_records;
	if (binding.addr == 0 || binding.num_records == 0) return NullView();
	// A huge record count says nothing: what the draw reads is all that has to be there.
	if (vertices != 0 && stride != 0) bytes = std::min(bytes, stride * vertices);
	auto view = BindRange(binding.addr, bytes);
	if (view.null) return view;
	const bool short_buffer = vertices != 0 && stride != 0 && view.ref.size < stride * vertices;
	const bool misaligned   = (view.ref.offset & 3u) != 0;
	if (!short_buffer && !misaligned) return view;
	// Copied, with zeroes for the vertices the buffer does not have.
	const uint64_t wanted = short_buffer ? stride * vertices : view.ref.size;
	if (wanted > (uint64_t {16} << 20u)) return view;
	const auto copy = Memory::Alloc(wanted, 16);
	if (copy.cpu == nullptr) return view;
	std::memset(copy.cpu, 0, wanted);
	(void)Memory::Read(binding.addr, copy.cpu, std::min<uint64_t>(view.ref.size, wanted));
	view.ref.buffer      = copy.buffer;
	view.ref.offset      = copy.offset;
	view.ref.gpu_address = copy.gpu_address;
	view.ref.size        = wanted;
	return view;
}

IndexView BindIndexBuffer(uint64_t address, uint32_t count, uint32_t index_type, bool restart) {
	IndexView view;
	if (address == 0 || count == 0) return view;
	const uint32_t bytes = index_type == 1 ? 4 : index_type == 2 ? 1 : 2;
	const auto     ref   = Memory::Resolve(address, uint64_t {count} * bytes);
	if (!ref) return view;
	view.count = uint32_t(std::min<uint64_t>(count, ref.size / bytes));
	view.type  = index_type == 1 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
	if (view.count == 0) return view;
	if (index_type == 2) {
		const auto up = Memory::Alloc(uint64_t {view.count} * 2, 4);
		if (up.cpu == nullptr) return view;
		const auto* from = HostBytes(address, view.count);
		auto*       to   = static_cast<uint16_t*>(up.cpu);
		for (uint32_t i = 0; i < view.count; i++) {
			to[i] = restart && from[i] == 0xffu ? uint16_t {0xffffu} : uint16_t {from[i]};
		}
		view.buffer = up.buffer;
		view.offset = up.offset;
		return view;
	}
	if (ref.offset % bytes != 0) {
		const auto up = Memory::Alloc(uint64_t {view.count} * bytes, 4);
		if (up.cpu == nullptr) return view;
		(void)Memory::Read(address, up.cpu, uint64_t {view.count} * bytes);
		view.buffer = up.buffer;
		view.offset = up.offset;
		return view;
	}
	view.buffer  = ref.buffer;
	view.offset  = ref.offset;
	view.address = address;
	return view;
}

uint32_t IndexedVertexCount(uint64_t address, uint32_t count, uint32_t index_type) {
	if (address == 0 || count == 0 || count > 65536) return 0;
	const uint32_t bytes = index_type == 1 ? 4 : index_type == 2 ? 1 : 2;
	if (Memory::MappedSpan(address, uint64_t {count} * bytes) < uint64_t {count} * bytes ||
	    Memory::IsGpuWritten(address, uint64_t {count} * bytes)) {
		return 0;
	}
	const auto* data = HostBytes(address, uint64_t {count} * bytes);
	uint32_t    top  = 0;
	bool        any  = false;
	for (uint32_t i = 0; i < count; i++) {
		uint32_t value = 0, restart = 0;
		if (bytes == 4) {
			std::memcpy(&value, data + i * 4u, 4);
			restart = 0xffffffffu;
		} else if (bytes == 2) {
			uint16_t v16 = 0;
			std::memcpy(&v16, data + i * 2u, 2);
			value   = v16;
			restart = 0xffffu;
		} else {
			value   = data[i];
			restart = 0xffu;
		}
		if (value == restart) continue;
		top = std::max(top, value);
		any = true;
	}
	return any ? top + 1u : 0;
}

} // namespace Libs::Graphics::Psm
