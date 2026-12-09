#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RTHOSTPLAN_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RTHOSTPLAN_H_

// KYTY_RT_HW host side (nativeRayTracing.cpp): the pure decisions of a patched dispatch's
// preparation, header-only so tests/RtHostPlanTests.cpp runs them without a GPU or guest memory.
//   - the guest user data pointer of a site (the SGPR pair, bounds-checked) and the 48-bit address;
//   - the TLAS header the host reads from guest memory (the walk's hint) for both site layouts;
//   - the guest TLAS ranges PrefaultNativeRayTracing makes resident before the BDA pass;
//   - the instance capacity of a preparation's TLAS build and the once-per-frame reuse;
//   - the BLAS table entry layout and states shared with rt_tlas_walk.comp.
// Memory is reached through callbacks: read(va, out, size) -> false when the bytes are not
// host-readable, readable(va, size) -> whether a buffer maps them, resident(va, size).
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace Libs::Graphics::RtHost {

// TlasSource::vsharp_offset of a site whose user data pointer points at the TLAS header address
// itself (NativeRayTracing::DirectHeader, Decoder::DirectHeaderSource).
constexpr uint32_t DirectHeader = 0xffffffffu;

constexpr uint64_t Address48(uint64_t value) noexcept {
	return value & 0xffffffffffffull;
}

// The user data pointer of a site: the SGPR pair user_sgpr, user_sgpr + 1 (low dword first), as a
// 48-bit address. False when the pair is not inside user_data, also for a user_sgpr whose + 1
// wraps (NoRegister).
constexpr bool UserPointer(std::span<const uint32_t> user_data, uint32_t user_sgpr,
                           uint64_t& address) noexcept {
	if (uint64_t {user_sgpr} + 1u >= user_data.size()) {
		return false;
	}
	address =
	    Address48(uint64_t {user_data[user_sgpr]} | (uint64_t {user_data[user_sgpr + 1u]} << 32u));
	return true;
}

// A header the TLAS walk can use: non-zero and 256-byte aligned (rt_tlas_walk.comp; the walk also
// needs a buffer behind it).
constexpr bool UsableHeader(uint64_t header) noexcept {
	return header != 0 && (header & 255u) == 0;
}

// The V# base address (48 bits) of a Psr 2.0 site's first two V# dwords.
constexpr uint64_t VsharpBase(uint32_t dword0, uint32_t dword1) noexcept {
	return uint64_t {dword0} | (uint64_t {dword1 & 0xffffu} << 32u);
}

// PrepareNativeRayTracingDispatch: the TLAS header address as the guest wrote it, where its memory
// is mapped by a buffer and holds no newer GPU writes, else 0 (the walk then reads it on the GPU).
// Direct-header sites read it at user + header_offset; Psr 2.0 sites read the V# at user +
// vsharp_offset, then the header at its base + header_offset. Not masked: the walk compares it with
// the shader's own value.
template <typename Readable, typename Read>
uint64_t HeaderHint(uint64_t user, uint32_t vsharp_offset, uint32_t header_offset,
                    Readable&& readable, Read&& read) {
	uint64_t header = 0;
	if (user == 0) {
		return 0;
	}
	if (vsharp_offset == DirectHeader) {
		if (readable(user + header_offset, 8) && !read(user + header_offset, &header, 8)) {
			header = 0;
		}
		return header;
	}
	if (!readable(user + vsharp_offset, 16)) {
		return 0;
	}
	uint32_t vsharp[2] {};
	if (!read(user + vsharp_offset, vsharp, 8)) {
		vsharp[0] = vsharp[1] = 0;
	}
	const uint64_t base = VsharpBase(vsharp[0], vsharp[1]);
	if (base != 0 && readable(base + header_offset, 8) && !read(base + header_offset, &header, 8)) {
		header = 0;
	}
	return header;
}

// PrefaultNativeRayTracing's sizes. Direct-header (Playroom) sites: the header, its 64-byte nodes
// and the 160-byte instance records (the array at header + [header + 40], the node count at header
// + 80), at least PrefaultDirectMin, when both words are readable and plausible; Psr 2.0 sites:
// the header's first PrefaultPsr bytes. Never more than PrefaultMax.
constexpr uint64_t PrefaultPsr             = 256;
constexpr uint64_t PrefaultDirectMin       = 64u * 1024u;
constexpr uint64_t PrefaultMax             = uint64_t {8} << 20u;
constexpr uint64_t PrefaultMaxInstanceBase = uint64_t {16} << 20u;
constexpr uint32_t PrefaultMaxNodes        = 1u << 20u;
constexpr uint32_t DirectRecordBytes       = 160;
constexpr uint64_t HeaderInstanceBase      = 40;
constexpr uint64_t HeaderNodeCount         = 80;

constexpr uint64_t PrefaultBytes(bool direct, bool counts_read, uint64_t instance_base,
                                 uint32_t nodes) noexcept {
	if (!direct) {
		return PrefaultPsr;
	}
	uint64_t extent = PrefaultDirectMin;
	if (counts_read && instance_base < PrefaultMaxInstanceBase && nodes < PrefaultMaxNodes) {
		extent = std::max<uint64_t>(extent, instance_base + uint64_t {nodes} * DirectRecordBytes);
	}
	return std::min(extent, PrefaultMax);
}

// PrefaultNativeRayTracing: what is made resident before a patched dispatch's BDA pass (a page
// without a cached buffer reads as zeros through the page table, for the walk and the guest loop
// alike): the word holding the header address (direct) or the V# (Psr 2.0), then the TLAS. Stops
// where the bytes are not host-readable or the header is unusable.
template <typename Resident, typename Read>
void PrefaultTlas(uint64_t user, uint32_t vsharp_offset, uint32_t header_offset,
                  Resident&& resident, Read&& read) {
	if (user == 0) {
		return;
	}
	const bool direct = vsharp_offset == DirectHeader;
	uint64_t   header = 0;
	if (direct) {
		resident(user + header_offset, 8);
		if (!read(user + header_offset, &header, 8)) {
			return;
		}
	} else {
		uint32_t vsharp[2] {};
		resident(user + vsharp_offset, 16);
		if (!read(user + vsharp_offset, vsharp, 8)) {
			return;
		}
		const uint64_t base = VsharpBase(vsharp[0], vsharp[1]);
		if (base == 0 || !read(base + header_offset, &header, 8)) {
			return;
		}
	}
	header = Address48(header);
	if (!UsableHeader(header)) {
		return;
	}
	uint64_t   instance_base = 0;
	uint32_t   nodes         = 0;
	const bool counts        = direct && read(header + HeaderInstanceBase, &instance_base, 8) &&
	                           read(header + HeaderNodeCount, &nodes, 4);
	resident(header, PrefaultBytes(direct, counts, instance_base, nodes));
}

// The instance capacity of a preparation's TLAS build from the last instance count of its source:
// a quarter more, rounded up to 256, at least 1024, at most the TLAS capacity (64-bit arithmetic: a
// count near 2^32 must not wrap to a small capacity).
constexpr uint32_t TlasInstances(uint32_t last, uint32_t capacity) noexcept {
	const uint64_t grown = (uint64_t {last} + last / 4u + 255u) & ~uint64_t {255};
	return static_cast<uint32_t>(std::min<uint64_t>(capacity, std::max<uint64_t>(1024u, grown)));
}

// KYTY_RT_HW_ONCE_PER_FRAME: a dispatch traces the TLAS the context holds again when the host read
// the same header as the last preparation's, in the same frame, and the context is valid. Without a
// host-read header (0) every dispatch prepares.
constexpr bool ReuseInFrame(bool once_per_frame, bool context_valid, uint64_t header_hint,
                            uint64_t prepared_header, uint64_t frame,
                            uint64_t prepared_frame) noexcept {
	return once_per_frame && context_valid && header_hint != 0 && header_hint == prepared_header &&
	       frame == prepared_frame;
}

// The BLAS table entry (rt_tlas_walk.comp TableEntry, 16 bytes): the key and the slot are valid
// while the state is EntryLive; the walk changes the state with 32-bit compare-and-swaps only
// (Metal has no 64-bit buffer compare-and-swap). The host clears the table to zeros (EntryEmpty),
// writes the slot + 1 at TableSlotOffset once it allocated the slot, and releases an entry with
// TableTombstone (key 0, no slot, EntryTombstone).
struct TableEntry {
	uint64_t key   = 0;
	uint32_t slot  = 0;
	uint32_t state = 0;
};
static_assert(sizeof(TableEntry) == 16);
constexpr uint32_t                TableStride     = 16;
constexpr uint32_t                TableSlotOffset = 8;
constexpr uint32_t                TableStateDword = 3;
constexpr uint32_t                EntryEmpty      = 0;
constexpr uint32_t                EntryBusy       = 1;
constexpr uint32_t                EntryLive       = 2;
constexpr uint32_t                EntryTombstone  = 3;
constexpr std::array<uint32_t, 4> TableTombstone {0u, 0u, 0u, EntryTombstone};

} // namespace Libs::Graphics::RtHost

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RTHOSTPLAN_H_
