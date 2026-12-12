// A fake GPU library behind the KytyGpuApi table, for the keelcap tests: deterministic, records
// everything it was driven with into `trace` so a replay can be compared with the original session.
// arm64 macOS (the export thunks are assembly, like the bridge's).
#pragma once

#include "hybrid/kytyGpuApi.h"
#include "keel/cap/capFormat.h"

#include <cstring>
#include <mutex>
#include <vector>

extern "C" {
void* g_test_slots[3];
}
#define TEST_THUNK(i)                                                                              \
	__asm__(".text\n.p2align 2\n.globl _test_thunk_" #i "\n_test_thunk_" #i ":\n"                  \
	        "mov w16, #" #i "\n"                                                                   \
	        "adrp x17, _g_test_slots@PAGE\n"                                                       \
	        "add x17, x17, _g_test_slots@PAGEOFF\n"                                                \
	        "ldr x17, [x17, #(" #i "*8)]\n"                                                        \
	        "br x17\n");
TEST_THUNK(0)
TEST_THUNK(1)
TEST_THUNK(2)
extern "C" {
void test_thunk_0();
void test_thunk_1();
void test_thunk_2();
}

namespace Fake {

inline bool g_probe_main = false; // Start() asks the host for its main queue (survives Init)

struct State {
	int  main_rc = 99, main_ran = 0;
	KytyGpuHostCallbacks host {};
	KytyGpuHostInfo      info {};
	std::vector<uint64_t> trace; // every driven call, folded to numbers
	int      submit_result_override = 0; // nonzero: submit_dcb returns this
	bool     init_called = false;
	uint64_t sum = 0, fp_calls = 0, frame_calls = 0;
	int      faults = 0;
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
};
inline State g;

inline std::mutex g_trace_mu;
inline void T(uint64_t v) {
	std::lock_guard lock(g_trace_mu);
	g.trace.push_back(v);
}

extern "C" inline uint64_t FakeSum(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4,
                                   uint64_t a5, uint64_t a6, uint64_t a7, uint64_t s0, uint64_t s1) {
	const uint64_t r = a0 + 2 * a1 + 3 * a2 + 5 * a3 + 7 * a4 + 11 * a5 + 13 * a6 + 17 * a7 +
	                   19 * s0 + 23 * s1;
	{
		std::lock_guard lock(g_trace_mu);
		g.sum += r;
	}
	T(r);
	return r;
}
extern "C" inline void FakeFp(double a, double b, uint64_t x) {
	++g.fp_calls;
	uint64_t ba, bb;
	std::memcpy(&ba, &a, 8);
	std::memcpy(&bb, &b, 8);
	T(ba ^ bb ^ x);
}
extern "C" inline void FakeFrame() {
	++g.frame_calls;
	T(0xf4a3e);
}

inline int Init(const KytyGpuHostCallbacks* host) {
	g = {};
	g.init_called = true;
	std::memcpy(&g.host, host, std::min<size_t>(host->struct_size, sizeof(g.host)));
	if (g.host.host_info != nullptr) {
		g.info = *g.host.host_info(g.host.user);
	}
	g_test_slots[0] = reinterpret_cast<void*>(&FakeSum);
	g_test_slots[1] = reinterpret_cast<void*>(&FakeFp);
	g_test_slots[2] = reinterpret_cast<void*>(&FakeFrame);
	g.host.log(g.host.user, 0, "fake init");
	T(1);
	return 0;
}
inline int Start() {
	g.host.log(g.host.user, 0, "fake start");
	g.host.add_gpu_event(g.host.user, 5, KYTY_GPU_EVENT_EOP_INTERRUPT, 9, nullptr);
	if (g_probe_main) {
		g.main_rc = g.host.run_on_main_thread(g.host.user, [](void*) { ++g.main_ran; }, nullptr, 1);
	}
	T(2);
	return 0;
}
inline void Shutdown() {
	g.host.delete_gpu_event(g.host.user, 5, KYTY_GPU_EVENT_EOP_INTERRUPT, 9);
	T(3);
}
inline int Register(uint64_t base, uint64_t size, uint32_t flags, const void* alias) {
	g.ranges.push_back({base, size});
	if ((flags & KYTY_GPU_MEMORY_GPU_READ) != 0) {
		g.host.protect_guest(g.host.user, base, 4096, KYTY_GPU_WATCH_WRITE);
	}
	T(4 ^ base ^ size ^ flags ^ (alias != nullptr));
	return 0;
}
inline int Unregister(uint64_t base, uint64_t size) {
	T(5 ^ base ^ size);
	return 0;
}
inline int Invalidate(uint64_t base, uint64_t size) {
	T(6 ^ base ^ size);
	return 0;
}
inline int Protect(uint64_t base, uint64_t size, uint32_t flags) {
	T(7 ^ base ^ size ^ flags);
	return 0;
}
inline int Discard(uint64_t base, uint64_t size) {
	T(8 ^ base ^ size);
	return 1;
}
inline int GuestReady() {
	T(9);
	return 0;
}
inline int HandleFault(uint64_t addr, int w) {
	++g.faults;
	T(10 ^ addr ^ w);
	g.host.protect_guest(g.host.user, addr & ~4095ull, 4096, KYTY_GPU_WATCH_NONE);
	return w;
}
inline uint64_t SumPacket(const KytyGpuPacket* p) {
	uint64_t base, size;
	uint32_t flags;
	const void* alias = nullptr;
	uint64_t sum = 0;
	if (g.host.query_memory(g.host.user, reinterpret_cast<uint64_t>(p->addr), &base, &size, &flags,
	                        &alias) == 0 &&
	    alias != nullptr) {
		const auto* w = static_cast<const uint8_t*>(alias) + (reinterpret_cast<uint64_t>(p->addr) - base);
		for (uint32_t i = 0; i < p->dw_num * 4; ++i) {
			sum = sum * 131 + w[i];
		}
	}
	return sum;
}
inline int SubmitDcb(const KytyGpuPacket* p) {
	const uint64_t s = SumPacket(p);
	T(11 ^ s ^ p->dw_num);
	g.host.deliver_event(g.host.user, KYTY_GPU_EVENT_EOP_INTERRUPT, 9, s);
	return g.submit_result_override != 0 ? g.submit_result_override : 0;
}
inline int SubmitAcb(uint32_t q, const KytyGpuPacket* p) {
	const uint64_t s = SumPacket(p);
	T(12 ^ s ^ q);
	return static_cast<int>(q);
}

inline const char* kNids[3]  = {"NID_SUM", "NID_FP", "NID_FRAME"};
inline const char* kFns[3]   = {"FakeSum", "FakeFp", "AgcSuspendPoint"};
inline KytyGpuNidInfo kInfo[3] = {{"NID_SUM", "libFake.prx", "FakeSum", 2, 1},
                                  {"NID_FP", "libFake.prx", "FakeFp", 2, 1},
                                  {"NID_FRAME", "libFake.prx", "AgcSuspendPoint", 2, 1}};
inline uint32_t Count() {
	return 3;
}
inline const KytyGpuNidInfo* Info(uint32_t i) {
	return i < 3 ? &kInfo[i] : nullptr;
}
inline const KytyGpuNidInfo* Find(const char* n) {
	for (auto& i : kInfo) {
		if (std::strcmp(i.nid, n) == 0) {
			return &i;
		}
	}
	return nullptr;
}
inline void* Entry(const char* nid) {
	if (std::strcmp(nid, "NID_SUM") == 0) {
		return reinterpret_cast<void*>(&test_thunk_0);
	}
	if (std::strcmp(nid, "NID_FP") == 0) {
		return reinterpret_cast<void*>(&test_thunk_1);
	}
	if (std::strcmp(nid, "NID_FRAME") == 0) {
		return reinterpret_cast<void*>(&test_thunk_2);
	}
	return nullptr;
}

inline KytyGpuApi Api() {
	KytyGpuApi a {};
	a.struct_size   = sizeof(a);
	a.abi_version   = KYTY_GPU_ABI_VERSION;
	a.build         = "fake-1";
	a.init          = Init;
	a.start_graphics = Start;
	a.shutdown      = Shutdown;
	a.register_memory = Register;
	a.unregister_memory = Unregister;
	a.invalidate_memory = Invalidate;
	a.submit_dcb    = SubmitDcb;
	a.submit_acb    = SubmitAcb;
	a.nid_count     = Count;
	a.nid_info      = Info;
	a.find_nid      = Find;
	a.pointer_mode  = KYTY_GPU_POINTERS_GUEST;
	a.nid_entry     = Entry;
	a.handle_fault  = HandleFault;
	a.protect_memory = Protect;
	a.guest_ready   = GuestReady;
	a.discard_memory = Discard;
	return a;
}

// ---- the host side the session talks to ----
struct HostSide {
	KytyGpuHostInfo info {};
	int             logs = 0, adds = 0, dels = 0, delivers = 0, protects = 0;
	std::vector<std::pair<uint64_t, uint64_t>> mem; // base,size of registered ranges (for query)
	const void* alias_of(uint64_t) const { return nullptr; }
};

} // namespace Fake
