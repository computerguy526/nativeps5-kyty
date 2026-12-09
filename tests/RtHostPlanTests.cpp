// KYTY_RT_HW host side: unit tests of the pure decisions of a patched dispatch's preparation
// (renderer/rtHostPlan.h). Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/RtHostPlanTests.cpp -o /tmp/rt_host_plan_tests && /tmp/rt_host_plan_tests
// CMake target: rt_host_plan_tests. SYNTHETIC guest memory, addresses and counts only.
#include "graphics/host_gpu/renderer/rtHostPlan.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace RtHost = Libs::Graphics::RtHost;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

namespace {

// Synthetic guest memory: one window of bytes, ranges no buffer maps (readable() false) and ranges
// whose bytes are not host-readable (GPU-written: read() false). Counts the reads.
struct Memory {
	uint64_t                                   base = 0x100000;
	std::vector<uint8_t>                       bytes = std::vector<uint8_t>(0x40000, 0);
	std::vector<std::pair<uint64_t, uint64_t>> unmapped;
	std::vector<std::pair<uint64_t, uint64_t>> dirty;
	int                                        reads = 0;

	static bool Overlaps(const std::vector<std::pair<uint64_t, uint64_t>>& ranges, uint64_t va,
	                     uint64_t size) {
		for (const auto& [begin, length]: ranges) {
			if (va < begin + length && begin < va + size) {
				return true;
			}
		}
		return false;
	}
	[[nodiscard]] bool Inside(uint64_t va, uint64_t size) const {
		return va >= base && va + size <= base + bytes.size();
	}
	bool Readable(uint64_t va, uint64_t size) const {
		return Inside(va, size) && !Overlaps(unmapped, va, size);
	}
	bool Read(uint64_t va, void* out, uint64_t size) {
		reads++;
		if (!Inside(va, size) || Overlaps(dirty, va, size)) {
			return false;
		}
		std::memcpy(out, bytes.data() + (va - base), size);
		return true;
	}
	void Put64(uint64_t va, uint64_t value) { std::memcpy(bytes.data() + (va - base), &value, 8); }
	void Put32(uint64_t va, uint32_t value) { std::memcpy(bytes.data() + (va - base), &value, 4); }
};

auto Reader(Memory& m) {
	return [&m](uint64_t va, void* out, uint64_t size) { return m.Read(va, out, size); };
}
auto Mapper(const Memory& m) {
	return [&m](uint64_t va, uint64_t size) { return m.Readable(va, size); };
}

using Calls = std::vector<std::pair<uint64_t, uint64_t>>;
auto Recorder(Calls& calls) {
	return [&calls](uint64_t va, uint64_t size) { calls.emplace_back(va, size); };
}

} // namespace

// Compile-time checks: the plan is usable in constant expressions and the table entry layout is the
// one rt_tlas_walk.comp declares (std430: key u64 at 0, slot at 8, state at 12).
static_assert(RtHost::UsableHeader(0x1000) && !RtHost::UsableHeader(0x1080));
static_assert(RtHost::TlasInstances(0, 65536) == 1024);
static_assert(offsetof(RtHost::TableEntry, key) == 0);
static_assert(offsetof(RtHost::TableEntry, slot) == RtHost::TableSlotOffset);
static_assert(offsetof(RtHost::TableEntry, state) == RtHost::TableStateDword * 4);
static_assert(sizeof(RtHost::TableEntry) == RtHost::TableStride);
static_assert(sizeof(RtHost::TableTombstone) == RtHost::TableStride);

int main() {
	// The user data pointer: an SGPR pair inside the user data, 48 bits.
	{
		const uint32_t data[4] = {0x89abcdefu, 0xffff1234u, 0x10u, 0x0u};
		uint64_t       user    = 0;
		CHECK(RtHost::UserPointer(data, 0, user));
		CHECK(user == 0x123489abcdefull);  // the high 16 bits are not address bits
		CHECK(RtHost::UserPointer(data, 2, user) && user == 0x10);
		CHECK(!RtHost::UserPointer(data, 3, user));  // the pair's second SGPR is outside
		CHECK(!RtHost::UserPointer(data, 4, user));
		// NoRegister (0xffffffff): + 1 wraps to 0 in 32 bits; the pair must still be refused
		// (the check was `user_sgpr + 1u >= size`, which passes for it and reads data[0xffffffff]).
		CHECK(!RtHost::UserPointer(data, 0xffffffffu, user));
		CHECK(!RtHost::UserPointer(data, 0xfffffffeu, user));
		CHECK(!RtHost::UserPointer(std::span<const uint32_t>(), 0, user));
		std::vector<uint32_t> wide(16, 0);
		wide[14] = 0x2000;
		CHECK(RtHost::UserPointer(wide, 14, user) && user == 0x2000);
		CHECK(!RtHost::UserPointer(wide, 15, user));
		CHECK(!RtHost::UserPointer(wide, 0xffffffffu, user));
	}
	// Headers the walk accepts: non-zero, 256-byte aligned.
	{
		CHECK(!RtHost::UsableHeader(0));
		CHECK(RtHost::UsableHeader(0x100));
		CHECK(!RtHost::UsableHeader(0x180));
		CHECK(!RtHost::UsableHeader(0x1001));
		CHECK(RtHost::UsableHeader(0x7fff00000000ull));
		CHECK(RtHost::Address48(0xabcd123456789a00ull) == 0x123456789a00ull);
		CHECK(RtHost::VsharpBase(0x1000, 0xffff0002u) == 0x200001000ull);  // stride bits ignored
	}
	// The header hint of a direct-header site: the word at user + header_offset where a buffer maps
	// it and its bytes are host-readable; otherwise 0 (the walk reads it on the GPU).
	{
		Memory         m;
		const uint64_t user = m.base + 0x100;
		m.Put64(user + 8, 0x123400ull);
		CHECK(RtHost::HeaderHint(user, RtHost::DirectHeader, 8, Mapper(m), Reader(m)) == 0x123400);
		// Not masked or checked: the walk compares it with the shader's own header register.
		m.Put64(user + 8, 0xffff000000000123ull);
		CHECK(RtHost::HeaderHint(user, RtHost::DirectHeader, 8, Mapper(m), Reader(m)) ==
		      0xffff000000000123ull);
		m.Put64(user + 8, 0x123400ull);
		m.unmapped.push_back({user, 16});
		m.reads = 0;
		CHECK(RtHost::HeaderHint(user, RtHost::DirectHeader, 8, Mapper(m), Reader(m)) == 0);
		CHECK(m.reads == 0);  // no buffer: not even read
		m.unmapped.clear();
		m.dirty.push_back({user + 8, 8});
		CHECK(RtHost::HeaderHint(user, RtHost::DirectHeader, 8, Mapper(m), Reader(m)) == 0);
		m.dirty.clear();
		m.reads = 0;
		CHECK(RtHost::HeaderHint(0, RtHost::DirectHeader, 8, Mapper(m), Reader(m)) == 0);
		CHECK(m.reads == 0);
	}
	// The header hint of a Psr 2.0 site: the V# at user + vsharp_offset, its base, the header at
	// base + header_offset; each step needs a mapped, readable word.
	{
		Memory         m;
		const uint64_t user = m.base + 0x200;
		const uint64_t vbuf = m.base + 0x1000;
		m.Put32(user + 0x30, static_cast<uint32_t>(vbuf));
		m.Put32(user + 0x34, static_cast<uint32_t>(vbuf >> 32u) | 0x00ab0000u);  // stride bits
		m.Put64(vbuf + 0x18, 0x5000ull);
		CHECK(RtHost::HeaderHint(user, 0x30, 0x18, Mapper(m), Reader(m)) == 0x5000);
		m.unmapped.push_back({user + 0x30, 16});
		m.reads = 0;
		CHECK(RtHost::HeaderHint(user, 0x30, 0x18, Mapper(m), Reader(m)) == 0);
		CHECK(m.reads == 0);
		m.unmapped.clear();
		m.dirty.push_back({user + 0x30, 8});  // the V# itself is GPU-written: base 0, no header
		m.reads = 0;
		CHECK(RtHost::HeaderHint(user, 0x30, 0x18, Mapper(m), Reader(m)) == 0);
		CHECK(m.reads == 1);
		m.dirty.clear();
		m.unmapped.push_back({vbuf + 0x18, 8});
		CHECK(RtHost::HeaderHint(user, 0x30, 0x18, Mapper(m), Reader(m)) == 0);
		m.unmapped.clear();
		m.dirty.push_back({vbuf + 0x18, 8});
		CHECK(RtHost::HeaderHint(user, 0x30, 0x18, Mapper(m), Reader(m)) == 0);
		m.dirty.clear();
		m.Put32(user + 0x30, 0);
		m.Put32(user + 0x34, 0x00ab0000u);  // a null V# base
		CHECK(RtHost::HeaderHint(user, 0x30, 0x18, Mapper(m), Reader(m)) == 0);
	}
	// The prefault extents.
	{
		// Psr 2.0: the header's first 256 bytes, whatever the counts say.
		CHECK(RtHost::PrefaultBytes(false, true, 0x1000, 1000) == 256);
		CHECK(RtHost::PrefaultBytes(false, false, 0, 0) == 256);
		// Direct header: at least 64 KiB; the records' end when both words were read.
		CHECK(RtHost::PrefaultBytes(true, false, 0x10000, 1000) == 64 * 1024);
		CHECK(RtHost::PrefaultBytes(true, true, 0x1000, 10) == 64 * 1024);
		CHECK(RtHost::PrefaultBytes(true, true, 0x10000, 1000) == 0x10000 + 1000 * 160);
		// Implausible words (a TLAS the guest is rewriting): the floor only.
		CHECK(RtHost::PrefaultBytes(true, true, uint64_t {16} << 20u, 10) == 64 * 1024);
		CHECK(RtHost::PrefaultBytes(true, true, 0x1000, 1u << 20u) == 64 * 1024);
		// Never more than 8 MiB.
		CHECK(RtHost::PrefaultBytes(true, true, (uint64_t {16} << 20u) - 1, (1u << 20u) - 1) ==
		      (uint64_t {8} << 20u));
		CHECK(RtHost::PrefaultBytes(true, true, 0, 60000) == (uint64_t {8} << 20u));
		for (uint32_t nodes = 0; nodes < (1u << 20u); nodes += 4099) {
			const auto bytes = RtHost::PrefaultBytes(true, true, 0x2000, nodes);
			CHECK(bytes >= 64 * 1024 && bytes <= (uint64_t {8} << 20u));
		}
	}
	// What PrefaultTlas makes resident, in order.
	{
		Memory         m;
		const uint64_t user   = m.base + 0x100;
		const uint64_t header = m.base + 0x2000;
		m.Put64(user + 8, header | 0xabcd000000000000ull);  // tag bits above the 48 address bits
		m.Put64(header + RtHost::HeaderInstanceBase, 0x3000);
		m.Put32(header + RtHost::HeaderNodeCount, 400);
		Calls calls;
		RtHost::PrefaultTlas(user, RtHost::DirectHeader, 8, Recorder(calls), Reader(m));
		CHECK(calls.size() == 2);
		CHECK(calls.size() == 2 && calls[0] == std::make_pair(user + 8, uint64_t {8}));
		CHECK(calls.size() == 2 && calls[1] == std::make_pair(header, uint64_t {0x3000 + 400 * 160}));
		// The counts are GPU-written: the 64 KiB floor.
		calls.clear();
		m.dirty.push_back({header + RtHost::HeaderNodeCount, 4});
		RtHost::PrefaultTlas(user, RtHost::DirectHeader, 8, Recorder(calls), Reader(m));
		CHECK(calls.size() == 2 && calls[1] == std::make_pair(header, uint64_t {64 * 1024}));
		m.dirty.clear();
		// The header word is GPU-written: only that word is made resident.
		calls.clear();
		m.dirty.push_back({user + 8, 8});
		RtHost::PrefaultTlas(user, RtHost::DirectHeader, 8, Recorder(calls), Reader(m));
		CHECK(calls.size() == 1);
		m.dirty.clear();
		// A header that is not 256-byte aligned, or null: nothing past the word.
		for (const uint64_t bad: {header + 0x40, uint64_t {0}, uint64_t {0xffff000000000000ull}}) {
			calls.clear();
			m.Put64(user + 8, bad);
			RtHost::PrefaultTlas(user, RtHost::DirectHeader, 8, Recorder(calls), Reader(m));
			CHECK(calls.size() == 1);
		}
		// No user data pointer: nothing.
		calls.clear();
		RtHost::PrefaultTlas(0, RtHost::DirectHeader, 8, Recorder(calls), Reader(m));
		CHECK(calls.empty());
	}
	{
		Memory         m;
		const uint64_t user   = m.base + 0x200;
		const uint64_t vbuf   = m.base + 0x1000;
		const uint64_t header = m.base + 0x8000;
		m.Put32(user + 0x30, static_cast<uint32_t>(vbuf));
		m.Put32(user + 0x34, static_cast<uint32_t>(vbuf >> 32u));
		m.Put64(vbuf + 0x18, header);
		Calls calls;
		RtHost::PrefaultTlas(user, 0x30, 0x18, Recorder(calls), Reader(m));
		CHECK(calls.size() == 2 && calls[0] == std::make_pair(user + 0x30, uint64_t {16}));
		CHECK(calls.size() == 2 && calls[1] == std::make_pair(header, uint64_t {256}));
		calls.clear();
		m.dirty.push_back({vbuf + 0x18, 8});
		RtHost::PrefaultTlas(user, 0x30, 0x18, Recorder(calls), Reader(m));
		CHECK(calls.size() == 1);
		m.dirty.clear();
		calls.clear();
		m.Put32(user + 0x30, 0);
		m.Put32(user + 0x34, 0);
		RtHost::PrefaultTlas(user, 0x30, 0x18, Recorder(calls), Reader(m));
		CHECK(calls.size() == 1);  // a null V# base
	}
	// The instance capacity of a TLAS build.
	{
		CHECK(RtHost::TlasInstances(0, 65536) == 1024);
		CHECK(RtHost::TlasInstances(819, 65536) == 1024);
		CHECK(RtHost::TlasInstances(820, 65536) == 1280);
		CHECK(RtHost::TlasInstances(1000, 65536) == 1280);
		CHECK(RtHost::TlasInstances(60000, 65536) == 65536);
		CHECK(RtHost::TlasInstances(100, 512) == 512);  // a capacity below the 1024 floor wins
		// A count near 2^32 (the 32-bit sum wrapped to 0 here and gave 1024).
		CHECK(RtHost::TlasInstances(0xcccccccdu, 65536) == 65536);
		CHECK(RtHost::TlasInstances(0xffffffffu, 65536) == 65536);
		bool covers = true, rounded = true;
		for (uint64_t last = 0; last <= 0xffffffffull; last += 9973) {
			const auto n = RtHost::TlasInstances(static_cast<uint32_t>(last), 65536);
			covers       = covers && n >= std::min<uint64_t>(last, 65536);
			rounded      = rounded && (n % 256) == 0;
		}
		CHECK(covers);
		CHECK(rounded);
	}
	// KYTY_RT_HW_ONCE_PER_FRAME.
	{
		CHECK(RtHost::ReuseInFrame(true, true, 0x1000, 0x1000, 7, 7));
		CHECK(!RtHost::ReuseInFrame(false, true, 0x1000, 0x1000, 7, 7));  // the switch off
		CHECK(!RtHost::ReuseInFrame(true, false, 0x1000, 0x1000, 7, 7));  // invalid context
		CHECK(!RtHost::ReuseInFrame(true, true, 0, 0, 7, 7));             // no host-read header
		CHECK(!RtHost::ReuseInFrame(true, true, 0x1100, 0x1000, 7, 7));   // the other buffer
		CHECK(!RtHost::ReuseInFrame(true, true, 0x1000, 0x1000, 8, 7));   // the next frame
		// A double-buffered guest TLAS (A, B, A in one frame): the third preparation is a full one.
		CHECK(!RtHost::ReuseInFrame(true, true, 0x1000, 0x1100, 7, 7));
	}
	// The table entry the host writes and the walk reads.
	{
		CHECK(RtHost::EntryEmpty == 0);  // the host clears the table to zeros
		CHECK(RtHost::EntryBusy != RtHost::EntryEmpty && RtHost::EntryLive != RtHost::EntryBusy &&
		      RtHost::EntryTombstone != RtHost::EntryLive &&
		      RtHost::EntryTombstone != RtHost::EntryEmpty);
		RtHost::TableEntry entry {};
		std::memcpy(&entry, RtHost::TableTombstone.data(), sizeof(entry));
		CHECK(entry.key == 0 && entry.slot == 0 && entry.state == RtHost::EntryTombstone);
		// The slot + 1 the host writes (4 bytes at +8) never touches the state word.
		CHECK(RtHost::TableSlotOffset + 4 <= RtHost::TableStateDword * 4);
		CHECK(RtHost::TableStride == 16);
	}

	std::printf("rt_host_plan_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
