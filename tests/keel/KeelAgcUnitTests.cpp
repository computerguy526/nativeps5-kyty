// SPDX-License-Identifier: GPL-2.0-only
// Unit tests of keel_agc that need no Kyty: exact packet words, the command buffer's cursor rules,
// patch error codes, the GetSize / writer agreement, stream integrity over many random writers, the
// workload registry and the fatal-argument hook. (The differential test against Kyty's agc.cpp is
// KeelAgcDiffTests.cpp.) Packet words below were derived from the PM4 definitions in graphics/guest_gpu/pm4.h.

#include "check.h"

#include "keel/agc/agc.h"
#include "keel/agc/env.h"

#include "common/guestAddress.h"
#include "graphics/guest_gpu/pm4.h"

#include <csetjmp>
#include <cstring>
#include <vector>

namespace K  = Keel::Agc;
namespace Pm4 = Libs::Graphics::Pm4;

static sigjmp_buf g_jmp;
static bool       g_armed = false;
static int        g_fatal_count = 0;
static int        g_flips = 0;
static bool       g_trinity = false;

static void ResetEnv() {
	K::Env env;
	env.fatal = [](const char* e, const char* f, int l) {
		++g_fatal_count;
		if (!g_armed) std::fprintf(stderr, "unguarded fatal: %s (%s:%d)\n", e, f, l);
		if (g_armed) siglongjmp(g_jmp, 1);
		std::abort();
	};
	env.error            = [](const char*) {};
	env.note_flip_packet = [] { ++g_flips; };
	env.trinity_mode     = [] { return g_trinity; };
	K::Env::Set(env);
}

struct Buf {
	std::vector<uint32_t> mem;
	K::CommandBuffer      cb {};
	explicit Buf(uint32_t dw = 256, uint32_t used = 0, uint32_t reserved = 0) : mem(dw + 8, 0xdeadbeefu) {
		const uint64_t b = Guest::Bias();
		cb.bottom        = reinterpret_cast<uint32_t*>(reinterpret_cast<uint64_t>(mem.data()) - b);
		cb.top           = reinterpret_cast<uint32_t*>(reinterpret_cast<uint64_t>(mem.data() + dw) - b);
		cb.cursor_up     = reinterpret_cast<uint32_t*>(reinterpret_cast<uint64_t>(mem.data() + used) - b);
		cb.cursor_down   = cb.top;
		cb.reserved_dw   = reserved;
	}
	uint32_t Used() const { return static_cast<uint32_t>(Guest::Host(cb.cursor_up) - mem.data()); }
};

template <class F>
static bool Fatal(F&& f) {
	const int before = g_fatal_count;
	g_armed          = true;
	if (sigsetjmp(g_jmp, 1) == 0) f();
	g_armed = false;
	return g_fatal_count != before;
}

static void TestAllocation(uint64_t bias) {
	Guest::g_bias = bias;
	{ // plain allocation advances cursor_up and returns the host pointer
		Buf b(16);
		auto* p = b.cb.AllocateDW(4);
		CHECK(p == b.mem.data());
		CHECK_EQ(b.Used(), 4u);
		CHECK_EQ(b.cb.GetAvailableSizeDW(), 12u);
	}
	{ // exhaustion without a callback fails and moves nothing
		Buf b(8, 6);
		CHECK(b.cb.AllocateDW(3) == nullptr);
		CHECK_EQ(b.Used(), 6u);
		CHECK(b.cb.AllocateDW(2) != nullptr);
	}
	{ // zero-size allocation is refused
		Buf b(8);
		CHECK(b.cb.AllocateDW(0) == nullptr);
	}
	{ // reserved_dw is held back from the available size
		Buf b(16, 0, 10);
		CHECK_EQ(b.cb.GetAvailableSizeDW(), 6u);
		CHECK(b.cb.AllocateDW(7) == nullptr);
		CHECK(b.cb.AllocateDW(6) != nullptr);
	}
	{ // Kyty quirk, kept on purpose: cursor_down below cursor_up is read as a huge unsigned distance
		Buf b(16, 8);
		b.cb.cursor_down = reinterpret_cast<uint32_t*>(reinterpret_cast<uint64_t>(b.cb.cursor_up) - 16);
		CHECK(b.cb.GetAvailableSizeDW() > (1ull << 60));
	}
	{ // a growing callback is asked for need + reserved and may succeed
		static int calls = 0;
		calls = 0;
		Buf b(8, 6);
		b.cb.callback = [](K::CommandBuffer* c, uint32_t need, void*) {
			++calls;
			(void)need;
			c->cursor_down = c->top;
			return true;
		};
		b.cb.cursor_down = b.cb.cursor_up; // no space until the callback runs
		b.cb.top         = reinterpret_cast<uint32_t*>(reinterpret_cast<uint64_t>(b.cb.top));
		auto* p          = b.cb.AllocateDW(2);
		CHECK(p != nullptr);
		CHECK_EQ(calls, 1);
	}
	{ // a callback that claims success without room is an error
		Buf b(8, 6);
		b.cb.cursor_down = b.cb.cursor_up;
		b.cb.callback    = [](K::CommandBuffer*, uint32_t, void*) { return true; };
		CHECK(b.cb.AllocateDW(2) == nullptr);
	}
	{ // a failing callback is an error
		Buf b(8, 6);
		b.cb.cursor_down = b.cb.cursor_up;
		b.cb.callback    = [](K::CommandBuffer*, uint32_t, void*) { return false; };
		CHECK(b.cb.AllocateDW(2) == nullptr);
	}
	Guest::g_bias = 0;
}

static void TestExactPackets() {
	Guest::g_bias = 0;
	const auto Hdr = [](uint32_t len, uint32_t op, uint32_t r) { return KYTY_PM4(len, op, r); };
	{
		Buf b;
		auto* c = K::AgcCbNop(&b.cb, 5);
		CHECK(c == b.mem.data());
		CHECK_EQ(c[0], Hdr(5, Pm4::IT_NOP, Pm4::R_ZERO));
		CHECK_EQ(b.Used(), 5u);
		CHECK_EQ(K::AgcCbNopGetSize(5), 20u);
		CHECK(K::AgcCbNop(&b.cb, 0) == nullptr);
		CHECK(K::AgcCbNop(nullptr, 3) == nullptr);
	}
	{
		Buf b;
		auto* c = K::AgcCbDispatch(&b.cb, 7, 8, 9, 0xffffffffu);
		CHECK_EQ(c[0], Hdr(5, Pm4::IT_DISPATCH_DIRECT, 0));
		CHECK_EQ(c[1], 7u);
		CHECK_EQ(c[2], 8u);
		CHECK_EQ(c[3], 9u);
		CHECK_EQ(c[4], (0xffffffffu & 0xa038u) | 0x41u); // only the documented modifier bits pass
		CHECK_EQ(K::AgcCbDispatchGetSize(), 20u);
	}
	{
		Buf b;
		auto* c = K::AgcDcbPopMarker(&b.cb);
		CHECK_EQ(c[0], Hdr(2, Pm4::IT_NOP, Pm4::R_POP_MARKER));
		CHECK_EQ(c[1], 0u);
	}
	{
		Buf b;
		auto* c = K::AgcDcbPushMarker(&b.cb, "abcde", 0);
		// "abcde\0" = 6 bytes = 2 payload dwords + header
		CHECK_EQ(c[0], Hdr(3, Pm4::IT_NOP, Pm4::R_PUSH_MARKER));
		CHECK(std::memcmp(c + 1, "abcde", 6) == 0);
		CHECK_EQ(c[2] >> 16, 0u); // the rest of the payload is zeroed
		auto* e = K::AgcDcbPushMarker(&b.cb, nullptr, 0);
		CHECK_EQ(e[0], Hdr(2, Pm4::IT_NOP, Pm4::R_PUSH_MARKER)); // null text is the empty string
		CHECK_EQ(e[1], 0u);
	}
	{
		Buf b;
		auto* c = K::AgcDcbSetFlip(&b.cb, 3, -1, 2, 0x1122334455667788ll);
		CHECK_EQ(c[0], Hdr(6, Pm4::IT_NOP, Pm4::R_FLIP));
		CHECK_EQ(c[1], 3u);
		CHECK_EQ(c[2], 0xffffffffu);
		CHECK_EQ(c[3], 2u);
		CHECK_EQ(c[4], 0x55667788u);
		CHECK_EQ(c[5], 0x11223344u);
		CHECK_EQ(g_flips, 1);
	}
	{
		Buf b;
		auto* c = K::AgcDcbWaitUntilSafeForRendering(&b.cb, 5, 6);
		CHECK_EQ(c[0], Hdr(7, Pm4::IT_NOP, Pm4::R_WAIT_FLIP_DONE));
		CHECK_EQ(c[1], 5u);
		CHECK_EQ(c[2], 6u);
		CHECK_EQ(c[6], 0u);
	}
	{
		Buf b;
		auto* c = K::AgcDcbResetQueue(&b.cb, 0xfffu, 0xffu);
		CHECK_EQ(c[0], Hdr(2, Pm4::IT_CLEAR_STATE, 0));
		CHECK_EQ(c[1], 0xfu);
		CHECK(Fatal([&] { K::AgcDcbResetQueue(&b.cb, 0x1000u, 0); })); // op bits outside the mask are refused
		CHECK(Fatal([&] { K::AgcAcbResetQueue(&b.cb, 0x2u); }) == false);
		CHECK(Fatal([&] { K::AgcAcbResetQueue(&b.cb, 0x4u); }));
	}
	{
		Buf b;
		CHECK_EQ(K::AgcDcbContextStateOpGetSize(0), 20u);
		CHECK_EQ(K::AgcDcbContextStateOpGetSize(1), 108u);
		CHECK_EQ(K::AgcDcbContextStateOpGetSize(2), 108u);
		CHECK_EQ(K::AgcDcbContextStateOpGetSize(3), 128u);
		CHECK_EQ(K::AgcDcbContextStateOpGetSize(4), 0u);
		CHECK(K::AgcDcbContextStateOp(&b.cb, 4) == nullptr);
		auto* c = K::AgcDcbContextStateOp(&b.cb, 0);
		CHECK_EQ(c[0], Hdr(5, Pm4::IT_NOP, Pm4::R_CONTEXT_STATE));
		CHECK_EQ(c[1], 0u);
		CHECK_EQ(b.Used(), 5u);
		Buf b3;
		K::AgcDcbContextStateOp(&b3.cb, 3);
		CHECK_EQ(b3.Used(), 32u); // push+clear emits the full 32 dwords in several packets
	}
}

static void TestPatchers() {
	Guest::g_bias = 0;
	const uint32_t kInvalidPacket = 0x8a6c000cu;
	{ // write-data patch only touches an IT_WRITE_DATA packet
		uint32_t pkt[6] = {KYTY_PM4(6, Pm4::IT_WRITE_DATA, 0), 1, 2, 3, 4, 5};
		CHECK_EQ(K::AgcWriteDataPatchSetAddressOrOffset(pkt, 0x1122334455667788ull), 0);
		CHECK_EQ(pkt[2], 0x55667788u);
		CHECK_EQ(pkt[3], 0x11223344u);
		pkt[0] = KYTY_PM4(6, Pm4::IT_NOP, 0);
		CHECK_EQ(K::AgcWriteDataPatchSetAddressOrOffset(pkt, 1), static_cast<int>(kInvalidPacket));
	}
	{ // register-indirect patches: address keeps the low two flag bits, count is 14 bits
		uint32_t pkt[5] = {KYTY_PM4(5, Pm4::IT_SET_CONTEXT_REG_INDIRECT, 0), 0x3, 0, 0x80000000u, 10};
		CHECK_EQ(K::AgcSetCxRegIndirectPatchSetNumRegisters(pkt, 0x7fff), 0);
		CHECK_EQ(pkt[4], 0x3fffu);
		CHECK_EQ(K::AgcSetCxRegIndirectPatchAddRegisters(pkt, 2), 0);
		CHECK_EQ(pkt[4], 1u); // wraps in 14 bits
		K::ShaderRegister regs[2] = {};
		CHECK_EQ(K::AgcSetCxRegIndirectPatchSetAddress(pkt, regs), 0);
		CHECK_EQ(pkt[1] & 3u, 3u);
		const uint64_t a = reinterpret_cast<uint64_t>(regs);
		CHECK_EQ(pkt[1] & ~3u, static_cast<uint32_t>(a) & ~3u);
		CHECK_EQ(pkt[2], static_cast<uint32_t>(a >> 32));
		// the wrong register space is refused
		CHECK_EQ(K::AgcSetShRegIndirectPatchSetNumRegisters(pkt, 1), static_cast<int>(kInvalidPacket));
		CHECK_EQ(K::AgcSetUcRegIndirectPatchAddRegisters(pkt, 1), static_cast<int>(kInvalidPacket));
	}
	{ // predication and nop
		uint32_t pkt[3] = {KYTY_PM4(3, Pm4::IT_NOP, 0) | 1u, 0x68750005u, 0};
		CHECK_EQ(K::AgcSetPacketPredication(pkt, 0), 0);
		CHECK_EQ(pkt[0] & 1u, 0u);
		CHECK_EQ(K::AgcSetPacketPredication(pkt, 1), 0);
		CHECK_EQ(pkt[0] & 1u, 1u);
		CHECK_EQ(K::AgcSetPacketPredication(pkt, 0x100), 0); // only the low byte is looked at: 0x100 means off
		CHECK_EQ(pkt[0] & 1u, 0u);
		uint32_t w[3] = {KYTY_PM4(3, Pm4::IT_DISPATCH_DIRECT, 0) | 3u, 0x68750005u, 7};
		CHECK_EQ(K::AgcGetPacketSize(w), 3u);
		CHECK_EQ(K::AgcSetNop(w), 0);
		CHECK_EQ((w[0] >> 8) & 0xffu, Pm4::IT_NOP);
		CHECK_EQ(w[0] & 3u, 3u);   // the low two bits survive
		CHECK_EQ(w[1], 0x0005u);   // the disabled marker word is defused
	}
	{ // one-dword padding is size 1
		uint32_t pad = 0x3fff1000u;
		CHECK_EQ(K::AgcGetPacketSize(&pad), 1u);
	}
	{ // range predication walks guest addresses: it must work with a bias too
		for (uint64_t bias: {uint64_t {0}, uint64_t {0x10000000000ull}}) {
			Guest::g_bias = bias;
			std::vector<uint32_t> m {KYTY_PM4(3, Pm4::IT_NOP, 0), 0, 0, KYTY_PM4(2, Pm4::IT_NOP, 0), 0, KYTY_PM4(4, Pm4::IT_NOP, 0), 0, 0, 0};
			CHECK_EQ(K::AgcSetRangePredication(m.data(), m.data() + 9, 1), 0);
			CHECK_EQ(m[0] & 1u, 1u);
			CHECK_EQ(m[3] & 1u, 1u);
			CHECK_EQ(m[5] & 1u, 1u);
			CHECK_EQ(K::AgcSetRangePredication(m.data(), m.data() + 5, 0), 0); // stops before the third packet
			CHECK_EQ(m[0] & 1u, 0u);
			CHECK_EQ(m[3] & 1u, 0u);
			CHECK_EQ(m[5] & 1u, 1u);
			CHECK_EQ(K::AgcSetRangePredication(m.data() + 3, m.data(), 0), 0); // empty / reversed range
		}
		Guest::g_bias = 0;
	}
	{ // data packet payload helpers
		uint32_t pkt[8] = {KYTY_PM4(5, Pm4::IT_NOP, 0), 1, 2, 3, 4, 0, 0, 0};
		uint32_t* addr  = nullptr;
		CHECK_EQ(K::AgcGetDataPacketPayloadAddress(&addr, pkt, 0), 0);
		CHECK(addr == pkt + 1);
		CHECK_EQ(K::AgcGetDataPacketPayloadAddress(&addr, pkt, 1), 0);
		CHECK(addr == pkt + 2);
		K::MemoryRange range {};
		CHECK_EQ(K::AgcGetDataPacketPayloadRange(&range, pkt, 0), 0);
		CHECK(range.m_base == pkt + 1);
		CHECK_EQ(range.m_size, 16u); // 4 payload dwords
		CHECK_EQ(K::AgcGetDataPacketPayloadRange(&range, pkt, 1), 0);
		CHECK_EQ(range.m_size, 12u);
	}
}

// A buffer filled by many random writers must walk packet by packet to exactly cursor_up.
static void TestStreamIntegrity() {
	Guest::g_bias = 0x10000000000ull;
	uint64_t s = 99;
	auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<uint32_t>(s >> 33); };
	Buf b(1 << 15);
	int writes = 0;
	for (int i = 0; i < 3000 && b.cb.GetAvailableSizeDW() > 200; ++i) {
		uint32_t* c = nullptr;
		switch (rnd() % 14) {
			case 0: c = K::AgcCbNop(&b.cb, 2 + rnd() % 9); break;
			case 1: c = K::AgcCbDispatch(&b.cb, rnd() % 100, rnd() % 100, rnd() % 100, rnd()); break;
			case 2: c = K::AgcDcbSetNumInstances(&b.cb, rnd()); break;
			case 3: c = K::AgcDcbSetIndexCount(&b.cb, rnd()); break;
			case 4: c = K::AgcDcbDrawIndexAuto(&b.cb, rnd() % 1000, 0); break;
			case 5: c = K::AgcDcbDrawIndexOffset(&b.cb, rnd() % 100, rnd() % 1000, 0); break;
			case 6: c = K::AgcDcbSetIndexBuffer(&b.cb, ((static_cast<uint64_t>(rnd()) << 32) | rnd()) & ~1ull); break;
			case 7: c = K::AgcDcbPopMarker(&b.cb); break;
			case 8: c = K::AgcDcbPushMarker(&b.cb, "marker text of some length", 0); break;
			case 9: c = K::AgcDcbSetFlip(&b.cb, rnd() % 4, rnd() % 4, 0, rnd()); break;
			case 10: c = K::AgcDcbEventWrite(&b.cb, rnd() % 64, nullptr); break;
			case 11: c = K::AgcDcbAcquireMem(&b.cb, 0, 0, rnd() & 0xffff, nullptr, 0, 0); break;
			case 12: c = K::AgcDcbWaitUntilSafeForRendering(&b.cb, 1, 2); break;
			default: c = K::AgcDcbSetCxRegisterDirect(&b.cb, K::ShaderRegister {0x2000 + rnd() % 0x400, rnd()}); break;
		}
		if (c != nullptr) ++writes;
	}
	CHECK(writes > 1000);
	// walk
	const uint32_t used = b.Used();
	uint32_t at = 0, packets = 0;
	bool ok = true;
	while (at < used) {
		const uint32_t h = b.mem[at];
		if ((h >> 30) != 3u) { ok = false; break; }
		at += Pm4::PacketSizeDw(h);
		++packets;
	}
	CHECK(ok);
	CHECK_EQ(at, used);
	CHECK(packets >= static_cast<uint32_t>(writes));
	Guest::g_bias = 0;
}

// Writers that have a GetSize partner: the bytes written equal the size the game reserved.
static void TestSizesAgree() {
	Guest::g_bias = 0;
	struct Case { const char* name; uint64_t size; uint32_t words; };
	std::vector<Case> cases;
	auto run = [&](const char* name, uint64_t size, auto&& writer) {
		Buf b;
		writer(b.cb);
		cases.push_back({name, size, b.Used()});
	};
	run("CbNop", K::AgcCbNopGetSize(6), [](auto& c) { K::AgcCbNop(&c, 6); });
	run("CbDispatch", K::AgcCbDispatchGetSize(), [](auto& c) { K::AgcCbDispatch(&c, 1, 1, 1, 0); });
	run("DcbSetNumInstances", K::AgcDcbSetNumInstancesGetSize(), [](auto& c) { K::AgcDcbSetNumInstances(&c, 3); });
	run("DcbDrawIndexAuto", K::AgcDcbDrawIndexAutoGetSize(), [](auto& c) { K::AgcDcbDrawIndexAuto(&c, 3, 0); });
	run("DcbDrawIndexOffset", K::AgcDcbDrawIndexOffsetGetSize(), [](auto& c) { K::AgcDcbDrawIndexOffset(&c, 1, 3, 0); });
	run("DcbSetCxRegisterDirect", K::AgcDcbSetCxRegisterDirectGetSize(), [](auto& c) { K::AgcDcbSetCxRegisterDirect(&c, K::ShaderRegister {0x2001, 7}); });
	run("DcbDispatchIndirect", K::AgcDcbDispatchIndirectGetSize(), [](auto& c) { K::AgcDcbDispatchIndirect(&c, 0, 0); });
	run("DcbAcquireMem", K::AgcDcbAcquireMemGetSize(), [](auto& c) { K::AgcDcbAcquireMem(&c, 0, 0, 0, nullptr, 0, 0); });
	run("DcbEventWrite", K::AgcDcbEventWriteGetSize(0x16), [](auto& c) { K::AgcDcbEventWrite(&c, 0x16, nullptr); });
	run("DcbWriteData", K::AgcDcbWriteDataGetSize(3), [](auto& c) { static uint32_t d[3] = {1, 2, 3}; K::AgcDcbWriteData(&c, 1, 0, 0x1000, d, 3, 1, 0); });
	run("DcbDrawIndex", K::AgcDcbDrawIndexGetSize(), [](auto& c) { K::AgcDcbDrawIndex(&c, 3, reinterpret_cast<const void*>(0x1000), 0); });
	for (const auto& c: cases) {
		if (c.size != c.words * 4ull) std::printf("  size/words disagree: %s getsize %llu, written %u dwords\n", c.name, (unsigned long long)c.size, c.words);
		CHECK_EQ(c.size, c.words * 4ull);
	}
}

static void TestWorkloads() {
	Guest::g_bias = 0;
	K::ResetWorkloadStreams();
	uint8_t stream[32] = {1, 2, 3};
	CHECK_EQ(K::AgcDriverRegisterWorkloadStream(0, stream), static_cast<int>(0x8a6c0033u));  // id below range
	CHECK_EQ(K::AgcDriverRegisterWorkloadStream(32, stream), static_cast<int>(0x8a6c0033u)); // id above range
	CHECK_EQ(K::AgcDriverRegisterWorkloadStream(5, nullptr), static_cast<int>(0x8a6c0035u));
	CHECK_EQ(K::AgcDriverRegisterWorkloadStream(5, stream), 0);
	CHECK_EQ(K::AgcDriverRegisterWorkloadStream(5, stream), static_cast<int>(0x8a6c0033u)); // twice
	K::ResetWorkloadStreams();
	CHECK_EQ(K::AgcDriverRegisterWorkloadStream(5, stream), 0); // free again
	K::ResetWorkloadStreams();
}

static void TestFatalHook() {
	Guest::g_bias = 0;
	Buf b;
	CHECK(Fatal([&] { K::AgcSetCxRegIndirectPatchSetNumRegisters(nullptr, 1); }));
	CHECK(Fatal([&] { K::AgcWriteDataPatchSetAddressOrOffset(nullptr, 1); }));
	CHECK(Fatal([&] { K::AgcDcbDrawIndexMultiInstanced(&b.cb, 1, nullptr, nullptr, 3, 0); }));
	uint8_t t = 9;
	g_trinity = true;
	K::AgcGetIsTrinityMode(&t);
	CHECK_EQ(t, 1);
	g_trinity = false;
	K::AgcGetIsTrinityMode(&t);
	CHECK_EQ(t, 0);
	// the trinity flag lands in the R field of an unconfig-register indirect packet
	Buf u;
	g_trinity = true;
	static K::ShaderRegister regs[3] = {};
	auto* c = K::AgcDcbSetUcRegistersIndirect(&u.cb, regs, 3);
	if (c != nullptr) CHECK_EQ((c[0] >> 2) & (Pm4::R_NUM - 1u), 1u);
	g_trinity = false;
}

int main() {
	ResetEnv();
	TestAllocation(0);
	TestAllocation(0x10000000000ull);
	TestExactPackets();
	TestPatchers();
	TestStreamIntegrity();
	TestSizesAgree();
	TestWorkloads();
	TestFatalHook();
	return Finish("keel_agc_unit_tests");
}
