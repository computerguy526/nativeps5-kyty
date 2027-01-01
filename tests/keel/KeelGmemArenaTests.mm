// SPDX-License-Identifier: GPL-2.0-only
// keel/gmem synthetic fault and re-map cases on a REAL Mach test arena: a 64 MiB anonymous "physical" arena, a guest
// window, and a fake host that mimics the runtime's dm_alias / dm_detach (guest ranges are shared mach_vm_remap views of
// the arena, an unmapped piece gets fresh zero pages, the arena keeps its bytes), protect_guest = mprotect on the
// guest view, faults delivered from the real SIGSEGV / SIGBUS handler into keel_gmem_fault.
// Cases 1-8 and 10 of the design (9 and 11 are segment cases: they wait for the arena gate). Synthetic data only.
#import <Metal/Metal.h>
#include "check.h"
#include "keel/gmem.h"

#include <atomic>
#include <csetjmp>
#include <cstring>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

static const uint64_t MIB = 1 << 20, PAGE = 16384, GUEST_BASE = 0x2000000000ull, SZ = 64 * MIB, GSZ = 256 * MIB;
static uint8_t* g_arena;
static uint8_t* g_guest;
static uint64_t g_bias;

static std::vector<std::string> g_ev;

static uint8_t* GView(uint64_t v) { return g_guest + (v - GUEST_BASE); }

// dm_alias: guest [v, v+len) is a shared view of arena [phys, phys+len); registered with the arena as its alias.
static bool Alias(uint64_t v, uint64_t phys, uint64_t len, uint32_t flags = 3 | KEEL_GMEM_DIRECT) {
	if (v < GUEST_BASE || v - GUEST_BASE + len > GSZ || phys + len > SZ) { std::printf("test bug: mapping outside the windows\n"); abort(); }
	mach_vm_address_t t = reinterpret_cast<mach_vm_address_t>(GView(v));
	vm_prot_t cur, mx;
	kern_return_t kr = mach_vm_remap(mach_task_self(), &t, len, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(),
	                                 reinterpret_cast<mach_vm_address_t>(g_arena + phys), FALSE, &cur, &mx, VM_INHERIT_SHARE);
	if (kr != KERN_SUCCESS) return false;
	return keel_gmem_register(v, len, flags, g_arena + phys, KEEL_GMEM_NO_ARENA) == 0;
}
// dm_detach: unregister first (listeners hear it before the pages go), then fresh private zero pages.
static void Detach(uint64_t v, uint64_t len) {
	keel_gmem_unregister(v, len);
	mach_vm_address_t t = reinterpret_cast<mach_vm_address_t>(GView(v));
	mach_vm_map(mach_task_self(), &t, len, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, MEMORY_OBJECT_NULL, 0, FALSE,
	            VM_PROT_READ | VM_PROT_WRITE, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
}

static int HostProtect(void*, uint64_t addr, uint64_t size, uint32_t mode) {
	const int prot = mode == KEEL_WATCH_NONE ? PROT_READ | PROT_WRITE : mode == KEEL_WATCH_WRITE ? PROT_READ : PROT_NONE;
	return mprotect(GView(addr), size, prot);
}

// ---- fault delivery -------------------------------------------------------------------------------------------------
static sigjmp_buf g_jmp;
static std::atomic<int> g_in_test_catch {0};
static std::atomic<uint64_t> g_faults {0};
static struct sigaction g_old_segv, g_old_bus;

static void Handler(int sig, siginfo_t* si, void* uc) {
#ifdef GMEM_DBG
	{ char m[160]; int n = snprintf(m, sizeof m, "handler sig %d addr %p guest %p arena %p\n", sig, si->si_addr, (void*)g_guest, (void*)g_arena); write(2, m, n); }
#endif
	const uint8_t* a = static_cast<const uint8_t*>(si->si_addr);
	if (a >= g_guest && a < g_guest + GSZ) {
		const uint64_t gaddr = GUEST_BASE + static_cast<uint64_t>(a - g_guest);
		auto* ctx = static_cast<ucontext_t*>(uc);
		const bool is_write = (ctx->uc_mcontext->__es.__esr & (1u << 6)) != 0; // WnR
		g_faults++;
#ifdef GMEM_DBG
		{ char m[96]; int n = snprintf(m, sizeof m, "in range gaddr %llx write %d\n", (unsigned long long)gaddr, is_write); write(2, m, n); }
#endif
		if (keel_gmem_fault(gaddr, is_write)) return; // retry the access
		if (g_in_test_catch.load()) siglongjmp(g_jmp, 1);
	}
	struct sigaction* old = sig == SIGBUS ? &g_old_bus : &g_old_segv;
	sigaction(sig, old, nullptr); // not ours: default behaviour on return
}

// The renderer stand-in: a watched page opens when the CPU touches it, and the page's faults are counted.
static std::atomic<uint64_t> g_opened {0};
static bool OnFault(uint64_t addr, bool is_write) {
	(void)is_write;
	const uint64_t pg = addr & ~(PAGE - 1);
	const int rc = keel_gmem_watch(pg, PAGE, KEEL_WATCH_NONE);
#ifdef GMEM_DBG
	{ char m[96]; int n = snprintf(m, sizeof m, "onfault pg %llx rc %d\n", (unsigned long long)pg, rc); write(2, m, n); }
#endif
	if (rc != 0) return false;
	g_opened++;
	return true;
}
static void OnMap(uint64_t a, uint64_t s, uint32_t, uint64_t) { g_ev.push_back("map " + std::to_string(a) + "+" + std::to_string(s)); }
static void OnUnmap(uint64_t a, uint64_t s) { g_ev.push_back("unmap " + std::to_string(a) + "+" + std::to_string(s)); }

static void Setup() {
	keel_gmem_shutdown();
	g_arena = static_cast<uint8_t*>(mmap(nullptr, SZ, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0));
	g_guest = static_cast<uint8_t*>(mmap(nullptr, GSZ, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0));
	g_bias = reinterpret_cast<uint64_t>(g_guest) - GUEST_BASE;
	KeelGmemHost h {};
	h.bias = g_bias;
	h.host_page = PAGE;
	h.protect_guest = HostProtect;
	keel_gmem_init(&h);
	KeelGmemListener l {};
	l.on_fault = OnFault;
	l.on_map = OnMap;
	l.on_unmap = OnUnmap;
	keel_gmem_listen(&l);
	struct sigaction sa {};
	sa.sa_sigaction = Handler;
	sa.sa_flags = SA_SIGINFO | SA_NODEFER;
	sigemptyset(&sa.sa_mask);
	sigaction(SIGSEGV, &sa, &g_old_segv);
	sigaction(SIGBUS, &sa, &g_old_bus);
}
static void Teardown() {
	sigaction(SIGSEGV, &g_old_segv, nullptr);
	sigaction(SIGBUS, &g_old_bus, nullptr);
	keel_gmem_shutdown();
	munmap(g_arena, SZ);
	munmap(g_guest, GSZ);
}

static void Case1_MapTwice() {
	const uint64_t V1 = GUEST_BASE + 0x100000, V2 = GUEST_BASE + 0x900000;
	CHECK(Alias(V1, 0, 2 * MIB) && Alias(V2, 0, 2 * MIB));
	*GView(V1 + 0x1234) = 0xa5;
	CHECK_EQ(*GView(V2 + 0x1234), 0xa5);
	CHECK_EQ(g_arena[0x1234], 0xa5);
	uint8_t b = 0;
	CHECK(keel_gmem_copy_out(V2 + 0x1234, &b, 1) && b == 0xa5);
	CHECK(keel_gmem_read_ptr(V1 + 0x1234, 1) == g_arena + 0x1234); // through the alias = the arena
	const uint8_t w = 0x3c;
	CHECK(keel_gmem_write(V2 + 0x2000, &w, 1) && *GView(V1 + 0x2000) == 0x3c);
	Detach(V1, 2 * MIB);
	Detach(V2, 2 * MIB);
}

static void Case2_CutMiddle() {
	const uint64_t V = GUEST_BASE + 0x1000000;
	CHECK(Alias(V, 4 * MIB, 4 * MIB));
	for (uint64_t o = 0; o < 4 * MIB; o += PAGE) *GView(V + o) = static_cast<uint8_t>(o / PAGE + 1);
	g_ev.clear();
	Detach(V + MIB, MIB); // the middle megabyte
	CHECK(g_ev.size() == 1 && g_ev[0].rfind("unmap ", 0) == 0);
	KeelRange r;
	CHECK(keel_gmem_query(V, &r) && r.size == MIB && r.alias == nullptr);          // remainders lose the alias
	CHECK(keel_gmem_query(V + 2 * MIB, &r) && r.size == 2 * MIB && r.alias == nullptr);
	CHECK(!keel_gmem_query(V + MIB, &r));
	// the pieces keep their bytes (guest view), the cut piece reads zero in the guest view and old bytes in the arena
	CHECK_EQ(*GView(V + 2 * MIB), static_cast<uint8_t>(2 * MIB / PAGE + 1));
	CHECK_EQ(*GView(V + MIB), 0);
	CHECK_EQ(g_arena[4 * MIB + MIB], static_cast<uint8_t>(MIB / PAGE + 1));
	uint8_t b[2];
	CHECK(!keel_gmem_copy_out(V + MIB - 1, b, 2) && b[1] == 0); // part unmapped: zeroed
	Detach(V, MIB);
	Detach(V + 2 * MIB, 2 * MIB);
}

static void Case3_FixedRemap() {
	const uint64_t V = GUEST_BASE + 0x2000000;
	CHECK(Alias(V, 8 * MIB, MIB));
	*GView(V) = 0x11;
	g_ev.clear();
	CHECK(Alias(V, 10 * MIB, MIB)); // another physical range over the live mapping
	CHECK(g_ev.size() == 2 && g_ev[0].rfind("unmap ", 0) == 0 && g_ev[1].rfind("map ", 0) == 0); // unmap before map
	CHECK_EQ(g_arena[8 * MIB], 0x11); // the old physical bytes stay in the arena
	CHECK_EQ(*GView(V), 0);           // the guest now sees the new physical range
	KeelRange r;
	CHECK(keel_gmem_query(V, &r) && r.alias == g_arena + 10 * MIB);
	Detach(V, MIB);
}

static void Case4_UnmapRemapElsewhere() {
	const uint64_t V = GUEST_BASE + 0x3000000, W = GUEST_BASE + 0x3800000;
	CHECK(Alias(V, 12 * MIB, MIB));
	for (uint64_t o = 0; o < MIB; o += 4096) *GView(V + o) = static_cast<uint8_t>(o >> 12);
	const uint64_t n0 = [] { char b[200]; keel_gmem_format_stats(b, sizeof b); return strlen(b); }();
	(void)n0;
	Detach(V, MIB);
	CHECK(Alias(W, 12 * MIB, MIB)); // same physical range elsewhere
	bool same = true;
	for (uint64_t o = 0; o < MIB; o += 4096) same &= *GView(W + o) == static_cast<uint8_t>(o >> 12);
	CHECK(same); // bytes intact through the unmap and re-map
	KeelRange r;
	CHECK(keel_gmem_query(W, &r) && r.alias == g_arena + 12 * MIB); // one alias both before and after: same arena memory
	Detach(W, MIB);
}

// 5: write fault on a watched guest page while the arena is written from a second thread.
static void Case5_WriteFault() {
	const uint64_t V = GUEST_BASE + 0x4000000;
	CHECK(Alias(V, 14 * MIB, MIB));
	std::atomic<bool> stop {false};
	std::atomic<uint64_t> arena_writes {0};
	uint8_t* other = g_arena + 14 * MIB + 5 * PAGE; // same arena, a different host page than the watched one
	std::thread t([&] {
		uint64_t n = 0;
		while (!stop.load()) { reinterpret_cast<std::atomic<uint64_t>*>(other)->store(++n, std::memory_order_relaxed); arena_writes++; }
	});
	const int N = 100000;
	uint64_t lost = 0;
	const uint64_t o0 = g_opened.load();
	for (int i = 0; i < N; i++) {
		CHECK_EQ(keel_gmem_watch(V, PAGE, KEEL_WATCH_WRITE), 0);
		*reinterpret_cast<volatile uint64_t*>(GView(V) + 8) = static_cast<uint64_t>(i) + 1; // faults, opens, retries
		if (*reinterpret_cast<volatile uint64_t*>(g_arena + 14 * MIB + 8) != static_cast<uint64_t>(i) + 1) lost++;
		if (g_failed > 5) break;
	}
	stop = true;
	t.join();
	CHECK_EQ(lost, 0u);
	CHECK_EQ(g_opened.load() - o0, static_cast<uint64_t>(N));
	CHECK(arena_writes.load() > 0);
	Detach(V, MIB);
}

// 6: a read in ACCESS mode (PROT_NONE) faults, opens, retries.
static void Case6_ReadFault() {
	const uint64_t V = GUEST_BASE + 0x4800000;
	CHECK(Alias(V, 15 * MIB, MIB));
	g_arena[15 * MIB + 100] = 0x77;
	const uint64_t o0 = g_opened.load();
	for (int i = 0; i < 1000; i++) {
		keel_gmem_watch(V, PAGE, KEEL_WATCH_ACCESS);
		CHECK_EQ(*reinterpret_cast<volatile uint8_t*>(GView(V) + 100), 0x77);
	}
	CHECK_EQ(g_opened.load() - o0, 1000u);
	// copy_out through the alias never faults even while the page is armed
	keel_gmem_watch(V, PAGE, KEEL_WATCH_ACCESS);
	const uint64_t f0 = g_faults.load();
	uint8_t b = 0;
	CHECK(keel_gmem_copy_out(V + 100, &b, 1) && b == 0x77);
	CHECK_EQ(g_faults.load(), f0);
	keel_gmem_watch(V, PAGE, KEEL_WATCH_NONE);
	Detach(V, MIB);
}

// 7: a fault on an address that is not registered (unmapped while the handler runs): false, no crash.
static void Case7_UnmappedDuringHandler() {
	const uint64_t V = GUEST_BASE + 0x5000000;
	CHECK(Alias(V, 16 * MIB, MIB));
	CHECK(!keel_gmem_fault(V + 5 * MIB, true)); // nothing registered there
	keel_gmem_watch(V, PAGE, KEEL_WATCH_ACCESS);
	Detach(V, MIB); // unregister drops the watch; the pages are fresh zero pages again
	CHECK(!keel_gmem_fault(V, false));
	g_in_test_catch = 1;
	// a genuine fault the library does not own: the handler hands it back, the test recovers
	mprotect(GView(V), PAGE, PROT_NONE);
	if (sigsetjmp(g_jmp, 1) == 0) {
		volatile uint8_t x = *GView(V);
		(void)x;
		CHECK(false);
	} else {
		CHECK(true);
	}
	g_in_test_catch = 0;
	mprotect(GView(V), PAGE, PROT_READ | PROT_WRITE);
}

// 8: a block with three mappings released: all three views detach, the arena keeps the bytes.
static void Case8_ReleaseBlock() {
	const uint64_t Vs[3] = {GUEST_BASE + 0x6000000, GUEST_BASE + 0x6400000, GUEST_BASE + 0x6800000};
	for (int i = 0; i < 3; i++) CHECK(Alias(Vs[i], 20 * MIB, MIB));
	*GView(Vs[0] + 64) = 0x42;
	g_ev.clear();
	for (int i = 0; i < 3; i++) Detach(Vs[i], MIB); // release: every guest mapping of the block, one after the other
	CHECK_EQ(g_ev.size(), 3u);
	KeelRange r;
	for (int i = 0; i < 3; i++) CHECK(!keel_gmem_query(Vs[i], &r));
	CHECK_EQ(g_arena[20 * MIB + 64], 0x42);
	CHECK_EQ(*GView(Vs[1] + 64), 0);
}

// 10: with a Metal device: GPU fill through a no-copy buffer over the arena lands in both guest views, also while the
// guest view of the page is read-only.
static void Case10_Gpu() {
	id<MTLDevice> d = MTLCreateSystemDefaultDevice();
	if (!d) { std::printf("no Metal device: case 10 skipped\n"); return; }
	id<MTLCommandQueue> q = [d newCommandQueue];
	const uint64_t V1 = GUEST_BASE + 0x7000000, V2 = GUEST_BASE + 0x7400000;
	CHECK(Alias(V1, 24 * MIB, 2 * MIB) && Alias(V2, 24 * MIB, 2 * MIB));
	id<MTLBuffer> b = [d newBufferWithBytesNoCopy:g_arena + 24 * MIB length:2 * MIB options:MTLResourceStorageModeShared deallocator:nil];
	CHECK(b != nil);
	if (!b) return;
	for (int mode = 0; mode < 2; mode++) {
		if (mode == 1) CHECK_EQ(keel_gmem_watch(V1, PAGE, KEEL_WATCH_WRITE), 0); // V1's first page read-only
		id<MTLCommandBuffer> c = [q commandBuffer];
		id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
		[e fillBuffer:b range:NSMakeRange(256, 64) value:static_cast<uint8_t>(0x60 + mode)];
		[e endEncoding];
		[c commit];
		[c waitUntilCompleted];
		CHECK_EQ(g_arena[24 * MIB + 256], 0x60 + mode);
		CHECK_EQ(*GView(V2 + 256), 0x60 + mode);                      // the other view always sees it
		uint8_t x = 0;
		CHECK(keel_gmem_copy_out(V1 + 256, &x, 1) && x == 0x60 + mode); // through the alias, no fault, page still armed
	}
	CHECK_EQ(keel_gmem_watch(V1, PAGE, KEEL_WATCH_NONE), 0);
	CHECK_EQ(*GView(V1 + 256), 0x61);
	b = nil;
	Detach(V1, 2 * MIB);
	Detach(V2, 2 * MIB);
}

int main() {
	@autoreleasepool {
		Setup();
		Case1_MapTwice();
		Case2_CutMiddle();
		Case3_FixedRemap();
		Case4_UnmapRemapElsewhere();
		Case5_WriteFault();
		Case6_ReadFault();
		Case7_UnmappedDuringHandler();
		Case8_ReleaseBlock();
		Case10_Gpu();
		Teardown();
	}
	return Finish("KeelGmemArena");
}
