// SPDX-License-Identifier: GPL-2.0-or-later
// keel-gmem probes P1-P8 (design work/research/keel-gmem-design-2026-12-11.md section 5.1). Synthetic: no game, no game
// data. One TSV row per measurement: probe<TAB>key<TAB>value<TAB>note. Memory use is bounded by --max-gib (default 4;
// a 16 GB box with a game running should use 1 or 2). Virtual reservations are not counted; touched memory is.
//
//   clang++ -std=c++17 -O1 -fobjc-arc -framework Metal -framework Foundation tools/keel/gmem_probe.mm -o gmem_probe
//   gmem_probe [--max-gib N] [--p3-gib N] [--pressure-gib N (P3: touch N GiB of random bytes; only on an idle box)] [--probes P1,P2,...] | --selftest
//
// P3 touches --p3-gib GiB (default 1) and uses madvise(MADV_PAGEOUT) as the pressure (no system-wide pressure, so it is
// safe next to other work). P3 only runs when named in --probes or with --p3-gib.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <chrono>
#include <cerrno>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

static const uint64_t KIB = 1024, MIB = KIB * KIB, GIB = MIB * KIB;
static double g_max_gib = 4, g_p3_gib = 1, g_pressure_gib = 0;
static int g_fail;

static void row(const char* p, const std::string& k, const std::string& v, const char* note = "") {
    printf("%s\t%s\t%s\t%s\n", p, k.c_str(), v.c_str(), note);
    fflush(stdout);
}
static std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
static std::string fmt(const char* f, ...) {
    char b[256];
    va_list a;
    va_start(a, f);
    vsnprintf(b, sizeof b, f, a);
    va_end(a);
    return b;
}
static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct Foot { uint64_t phys_footprint, internal, compressed, resident; };
static Foot foot() {
    task_vm_info_data_t i;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    Foot f{};
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&i, &n) == KERN_SUCCESS) {
        f.phys_footprint = i.phys_footprint;
        f.internal = i.internal;
        f.compressed = i.compressed;
        f.resident = i.resident_size;
    }
    return f;
}
static uint64_t wired_bytes() {
    vm_statistics64_data_t v;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &n) != KERN_SUCCESS) return 0;
    return (uint64_t)v.wire_count * (uint64_t)vm_page_size;
}
static std::string mib(uint64_t b) { return fmt("%.1f", (double)b / MIB); }
static void foot_rows(const char* p, const char* step) {
    Foot f = foot();
    row(p, std::string(step) + ".footprint_mib", mib(f.phys_footprint));
    row(p, std::string(step) + ".compressed_mib", mib(f.compressed));
    row(p, std::string(step) + ".system_wired_mib", mib(wired_bytes()), "system-wide; other work moves it");
}

static void* reserve(uint64_t size) {
    void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
}
// A second, shared view of [src, src+size) (what dm_alias does).
static uint8_t* remap_view(const void* src, uint64_t size, mach_vm_address_t at = 0, bool fixed_overwrite = false) {
    mach_vm_address_t t = at;
    vm_prot_t cur, max;
    kern_return_t kr = mach_vm_remap(mach_task_self(), &t, size, 0,
                                     fixed_overwrite ? (VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE) : VM_FLAGS_ANYWHERE,
                                     mach_task_self(), (mach_vm_address_t)src, FALSE, &cur, &max, VM_INHERIT_SHARE);
    return kr == KERN_SUCCESS ? (uint8_t*)t : nullptr;
}
static id<MTLBuffer> nocopy(id<MTLDevice> d, void* p, uint64_t size) {
    return [d newBufferWithBytesNoCopy:p length:size options:MTLResourceStorageModeShared deallocator:nil];
}
static id<MTLBuffer> small_buf(id<MTLDevice> d, uint64_t n) { return [d newBufferWithLength:n options:MTLResourceStorageModeShared]; }

// GPU fill of [off, off+len) of `b`, waits.
static void gpu_fill(id<MTLCommandQueue> q, id<MTLBuffer> b, uint64_t off, uint64_t len, uint8_t v) {
    id<MTLCommandBuffer> c = [q commandBuffer];
    id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
    [e fillBuffer:b range:NSMakeRange(off, len) value:v];
    [e endEncoding];
    [c commit];
    [c waitUntilCompleted];
}
// GPU copy of `len` bytes of `b` at `off` into a small readback buffer; returns its first byte and last byte.
static bool gpu_read(id<MTLDevice> d, id<MTLCommandQueue> q, id<MTLBuffer> b, uint64_t off, uint8_t* out) {
    id<MTLBuffer> rb = small_buf(d, 256);
    memset(rb.contents, 0, 256);
    id<MTLCommandBuffer> c = [q commandBuffer];
    id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
    [e copyFromBuffer:b sourceOffset:off toBuffer:rb destinationOffset:0 size:16];
    [e endEncoding];
    [c commit];
    [c waitUntilCompleted];
    *out = ((uint8_t*)rb.contents)[0];
    return c.status == MTLCommandBufferStatusCompleted;
}

// ---- P1 ------------------------------------------------------------------------------------------------------------
static void p1(id<MTLDevice> d) {
    row("P1", "maxBufferLength_gib", fmt("%.2f", (double)d.maxBufferLength / GIB));
    row("P1", "maxBufferLength_bytes", fmt("%llu", (unsigned long long)d.maxBufferLength));
    double sizes[] = {1, 2, 4, 8, 13.5};
    for (double g : sizes) {
        if (g > g_max_gib) { row("P1", fmt("nocopy_%.1fgib", g), "skipped", "above --max-gib"); continue; }
        uint64_t sz = (uint64_t)(g * GIB) & ~16383ULL;
        void* p = reserve(sz);
        if (!p) { row("P1", fmt("nocopy_%.1fgib", g), "mmap_failed"); continue; }
        double t0 = now_ms();
        id<MTLBuffer> b = nocopy(d, p, sz);
        double ms = now_ms() - t0;
        row("P1", fmt("nocopy_%.1fgib", g), b ? "ok" : "refused", fmt("create_ms=%.2f ms_per_gib=%.2f", ms, ms / g).c_str());
        if (!b && g <= 1) g_fail++;
        b = nil;
        munmap(p, sz);
    }
}

// ---- P2 ------------------------------------------------------------------------------------------------------------
static void p2(id<MTLDevice> d, id<MTLCommandQueue> q) {
    double g = g_max_gib < 4 ? g_max_gib : 4;
    uint64_t sz = (uint64_t)(g * GIB);
    row("P2", "size_gib", fmt("%.1f", g));
    foot_rows("P2", "0.base");
    {   // one-time Metal cost of the first command buffer, so step 5 can be read net of it
        id<MTLBuffer> sb = small_buf(d, 4096);
        gpu_fill(q, sb, 0, 16, 1);
        foot_rows("P2", "0b.after_small_gpu_use");
    }
    void* p = reserve(sz);
    if (!p) { row("P2", "mmap", "failed"); return; }
    foot_rows("P2", "1.reserved");
    id<MTLBuffer> b = nocopy(d, p, sz);
    if (!b) { row("P2", "buffer", "refused"); return; }
    foot_rows("P2", "2.buffer");
    if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
        NSError* err = nil;
        id<MTLResidencySet> rs = [d newResidencySetWithDescriptor:rd error:&err];
        if (rs) {
            [rs addAllocation:b];
            [rs commit];
            foot_rows("P2", "3.rs_commit");
            [rs requestResidency];
            foot_rows("P2", "4.rs_request");
            [q addResidencySet:rs];
            gpu_fill(q, b, 0, 16, 0x11);
            foot_rows("P2", "5.first_gpu_use_16B");
            [q removeResidencySet:rs];
        } else {
            row("P2", "residency_set", "unavailable", err.localizedDescription.UTF8String ?: "");
        }
    } else {
        row("P2", "residency_set", "needs macOS 15");
    }
    b = nil;
    munmap(p, sz);
}

// ---- P3 ------------------------------------------------------------------------------------------------------------
static void touch_compressible(void* p, uint64_t sz) {
    // low-entropy but not zero pages (zero pages are free anyway): a repeating 64-byte pattern, distinct per 16 KiB.
    uint8_t* a = (uint8_t*)p;
    for (uint64_t o = 0; o < sz; o += 16384) {
        memset(a + o, 0x5a, 16384);
        a[o] = (uint8_t)(o >> 14);
    }
}
// mode 0: control (no buffer); 1: resident set + buffer; 2: buffer only (no residency set), queue kept busy
static void p3_once(id<MTLDevice> d, id<MTLCommandQueue> q, int mode) {
    bool resident = mode == 1;
    const char* tag = mode == 0 ? "control" : mode == 1 ? "resident" : "bufonly";
    uint64_t sz = (uint64_t)(g_p3_gib * GIB);
    void* p = reserve(sz);
    if (!p) { row("P3", fmt("%s.mmap", tag), "failed"); return; }
    touch_compressible(p, sz);
    id<MTLBuffer> b = nil;
    id rs = nil;
    uint64_t wr0 = wired_bytes();
    if (mode == 2) {
        b = nocopy(d, p, sz);
        double t0 = now_ms();
        while (now_ms() - t0 < 4000) {
            gpu_fill(q, b, 0, 16, 0x24);
            usleep(50 * 1000);
        }
        row("P3", "bufonly.wired_delta_after_4s_busy_mib", fmt("%.1f", ((double)wired_bytes() - (double)wr0) / MIB), "no residency set; GPU touches the buffer every 50 ms");
    }
    if (resident) {
        b = nocopy(d, p, sz);
        if (!b) { row("P3", "resident.buffer", "refused"); munmap(p, sz); return; }
        auto step = [&](const char* nm) {
            row("P3", fmt("resident.wired_delta_%s_mib", nm), fmt("%.1f", ((double)wired_bytes() - (double)wr0) / MIB));
        };
        step("after_nocopy_buffer");
        if (@available(macOS 15.0, *)) {
            rs = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
            [(id<MTLResidencySet>)rs addAllocation:b];
            [(id<MTLResidencySet>)rs commit];
            step("after_rs_commit");
            [(id<MTLResidencySet>)rs requestResidency];
            step("after_request_residency");
            [q addResidencySet:rs];
            gpu_fill(q, b, 0, 16, 0x22);
            step("after_first_gpu_use");
            // residency may be taken by a background thread: sample the wired count over time
            const double ts[] = {0.25, 0.5, 1, 2, 3, 5};
            double prev = 0;
            for (double t : ts) {
                usleep((useconds_t)((t - prev) * 1e6));
                prev = t;
                step(fmt("t%.2fs_idle", t).c_str());
            }
            // the same with the queue kept busy (a frame every 50 ms touching the buffer): is the wiring held?
            double t0 = now_ms();
            while (now_ms() - t0 < 6000) {
                gpu_fill(q, b, 0, 16, 0x23);
                usleep(50 * 1000);
                if ((int)(now_ms() - t0) % 1000 < 60) step(fmt("busy_t%.0fs", (now_ms() - t0) / 1000).c_str());
            }
        }
    }
    row("P3", fmt("%s.wired_delta_over_setup_mib", tag), fmt("%.1f", ((double)wired_bytes() - (double)wr0) / MIB),
        "system-wide, noisy: wiring of the touched pages would show as ~touched size");
    Foot f0 = foot();
    row("P3", fmt("%s.system_wired_mib", tag), mib(wired_bytes()), "after touch + (resident: request + first use)");
    // MADV_PAGEOUT asks the pager to move the pages out now; the compressor takes them unless they are wired.
    uint64_t w0 = wired_bytes();
    void* press = nullptr;
    if (g_pressure_gib > 0) {   // real pressure: incompressible pages until the pager has to compress the region above
        uint64_t ps = (uint64_t)(g_pressure_gib * GIB);
        press = reserve(ps);
        if (press) {
            uint32_t x = 12345;
            for (uint64_t o = 0; o < ps; o += 4) { x = x * 1664525u + 1013904223u; *(uint32_t*)((uint8_t*)press + o) = x; }
        }
    }
    int rc = madvise(p, sz, MADV_PAGEOUT);
    int er = rc ? errno : 0;
    kern_return_t bk = mach_vm_behavior_set(mach_task_self(), (mach_vm_address_t)p, sz, VM_BEHAVIOR_PAGEOUT);
    row("P3", fmt("%s.pageout_errno", tag), fmt("%d", er), fmt("mach_vm_behavior_set(PAGEOUT)=%d", bk).c_str());
    usleep(1500 * 1000);
    row("P3", fmt("%s.system_wired_delta_mib", tag), fmt("%.1f", ((double)wired_bytes() - (double)w0) / MIB));
    Foot f1 = foot();
    row("P3", fmt("%s.madvise_rc", tag), fmt("%d", rc));
    row("P3", fmt("%s.footprint_before_mib", tag), mib(f0.phys_footprint));
    row("P3", fmt("%s.footprint_after_mib", tag), mib(f1.phys_footprint));
    row("P3", fmt("%s.compressed_delta_mib", tag), fmt("%.1f", ((double)f1.compressed - (double)f0.compressed) / MIB));
    row("P3", fmt("%s.footprint_delta_mib", tag), fmt("%.1f", ((double)f1.phys_footprint - (double)f0.phys_footprint) / MIB));
    if (press) munmap(press, (uint64_t)(g_pressure_gib * GIB));
    if (rs) { if (@available(macOS 15.0, *)) [q removeResidencySet:(id<MTLResidencySet>)rs]; }
    b = nil;
    rs = nil;
    munmap(p, sz);
}
static void p3(id<MTLDevice> d, id<MTLCommandQueue> q) {
    row("P3", "touched_gib", fmt("%.2f", g_p3_gib));
    p3_once(d, q, 0);
    p3_once(d, q, 2);
    p3_once(d, q, 1);
}

// ---- P4 ------------------------------------------------------------------------------------------------------------
static void p4(id<MTLDevice> d, id<MTLCommandQueue> q) {
    uint64_t sz = 16 * MIB;
    uint8_t* A = (uint8_t*)reserve(sz);
    uint8_t* B = (uint8_t*)reserve(sz);
    if (!A || !B) { row("P4", "mmap", "failed"); return; }
    memset(A, 0xAA, sz);
    memset(B, 0xBB, sz);
    uint8_t* V = remap_view(A, sz);
    if (!V) { row("P4", "remap", "failed"); return; }
    id<MTLBuffer> b = nocopy(d, V, sz);
    uint8_t before = 0, after = 0;
    gpu_read(d, q, b, 0, &before);
    uint8_t* V2 = remap_view(B, sz, (mach_vm_address_t)V, true);
    row("P4", "remap_overwrite", V2 == V ? "ok" : "failed");
    gpu_read(d, q, b, 0, &after);
    row("P4", "gpu_sees_before", fmt("0x%02x", before));
    row("P4", "gpu_sees_after", fmt("0x%02x", after), after == 0xAA ? "OLD pages: buffers belong on the arena" : after == 0xBB ? "NEW pages" : "?");
    row("P4", "cpu_sees_after", fmt("0x%02x", V[0]));
    b = nil;
}

// ---- P5 / P6 -------------------------------------------------------------------------------------------------------
static void p5(id<MTLDevice> d, id<MTLCommandQueue> q) {
    uint64_t sz = 16 * MIB;
    uint8_t* arena = (uint8_t*)reserve(sz);
    if (!arena) return;
    memset(arena, 0, sz);
    uint8_t* v1 = remap_view(arena, sz);
    uint8_t* v2 = remap_view(arena, sz);
    id<MTLBuffer> b = nocopy(d, arena, sz);
    if (!v1 || !v2 || !b) { row("P5", "setup", "failed"); return; }
    gpu_fill(q, b, 0x4000, 256, 0x7e);
    row("P5", "gpu_write_seen_view1", v1[0x4000] == 0x7e ? "yes" : "NO");
    row("P5", "gpu_write_seen_view2", v2[0x4000] == 0x7e ? "yes" : "NO");
    v1[0x8000] = 0x31;
    uint8_t g = 0;
    gpu_read(d, q, b, 0x8000, &g);
    row("P5", "cpu_write_view1_seen_by_gpu", g == 0x31 ? "yes" : "NO");
    v2[0xc000] = 0x32;
    gpu_read(d, q, b, 0xc000, &g);
    row("P5", "cpu_write_view2_seen_by_gpu", g == 0x32 ? "yes" : "NO");
    // the same page through two buffers is the stale-read class: not done here (gnmtest 12-10 covers it)
    bool metal4 = false;
    if (@available(macOS 26.0, *)) metal4 = [d supportsFamily:MTLGPUFamilyMetal4];
    row("P5", "device_supports_metal4", metal4 ? "yes" : "no", "this probe drives the Metal 3 queue path only; MTL4 queue path not covered [U]");

    // P6: guest view read-only / PROT_NONE while the GPU writes through the arena buffer
    for (int mode = 0; mode < 2; mode++) {
        const char* nm = mode == 0 ? "view_readonly" : "view_prot_none";
        mprotect(v1, sz, mode == 0 ? PROT_READ : PROT_NONE);
        gpu_fill(q, b, 0x10000, 256, (uint8_t)(0x40 + mode));
        bool arena_ok = arena[0x10000] == 0x40 + mode;
        mprotect(v1, sz, PROT_READ | PROT_WRITE);
        bool view_ok = v1[0x10000] == 0x40 + mode;
        row("P6", fmt("%s.gpu_write_lands_in_arena", nm), arena_ok ? "yes" : "NO");
        row("P6", fmt("%s.gpu_write_seen_in_view_after", nm), view_ok ? "yes" : "NO");
        if (!arena_ok || !view_ok) g_fail++;
    }
    b = nil;
}

// ---- P7 ------------------------------------------------------------------------------------------------------------
static void p7_run(id<MTLDevice> d, int n, uint64_t win) {
    if (@available(macOS 15.0, *)) {
        uint8_t* base = (uint8_t*)reserve((uint64_t)n * win);
        if (!base) return;
        std::vector<id<MTLBuffer>> bs;
        for (int i = 0; i < n; i++) {
            base[(uint64_t)i * win] = 1; // one touched page each
            bs.push_back(nocopy(d, base + (uint64_t)i * win, win));
            if (!bs.back()) { row("P7", fmt("n%d", n), "buffer_refused"); return; }
        }
        id<MTLResidencySet> rs = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
        for (auto& b : bs) [rs addAllocation:b];
        [rs commit];
        std::vector<uint64_t> addr0;
        for (auto& b : bs) addr0.push_back(b.gpuAddress);
        const int iters = 1000;
        double t0 = now_ms();
        for (int i = 0; i < iters; i++) {
            id<MTLBuffer> b = bs[(size_t)i % bs.size()];
            [rs removeAllocation:b];
            [rs addAllocation:b];
            [rs commit];
        }
        double ms = now_ms() - t0;
        bool stable = true;
        for (size_t i = 0; i < bs.size(); i++) stable &= bs[i].gpuAddress == addr0[i];
        row("P7", fmt("n%d_win%lluMiB.ns_per_commit", n, (unsigned long long)(win / MIB)), fmt("%.0f", ms * 1e6 / iters));
        row("P7", fmt("n%d.gpuAddress_stable", n), stable ? "yes" : "NO");
        bs.clear();
        munmap(base, (uint64_t)n * win);
    } else {
        row("P7", "residency_set", "needs macOS 15");
    }
}
static void p7(id<MTLDevice> d) {
    p7_run(d, 25, 16 * MIB);
    p7_run(d, 160, 16 * MIB);
}

// ---- P8 ------------------------------------------------------------------------------------------------------------
static void p8() {
    double sizes[] = {1, 4, 16};
    for (double g : sizes) {
        if (g > g_max_gib) { row("P8", fmt("entry_%.0fgib", g), "skipped", "above --max-gib"); continue; }
        memory_object_size_t sz = (memory_object_size_t)(g * GIB), want = sz;
        mach_port_t port = MACH_PORT_NULL;
        kern_return_t kr = mach_make_memory_entry_64(mach_task_self(), &sz, 0, MAP_MEM_NAMED_CREATE | VM_PROT_READ | VM_PROT_WRITE, &port, MACH_PORT_NULL);
        if (kr != KERN_SUCCESS) { row("P8", fmt("entry_%.0fgib", g), fmt("create_failed_%d", kr)); continue; }
        row("P8", fmt("entry_%.0fgib.granted_bytes", g), fmt("%llu", (unsigned long long)sz), sz == want ? "full" : "CLAMPED");
        mach_vm_address_t a1 = 0, a2 = 0;
        kern_return_t k1 = mach_vm_map(mach_task_self(), &a1, sz, 0, VM_FLAGS_ANYWHERE, port, 0, FALSE, VM_PROT_READ | VM_PROT_WRITE, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
        kern_return_t k2 = mach_vm_map(mach_task_self(), &a2, sz, 0, VM_FLAGS_ANYWHERE, port, 0, FALSE, VM_PROT_READ | VM_PROT_WRITE, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
        bool shared = false;
        if (k1 == KERN_SUCCESS && k2 == KERN_SUCCESS) {
            ((uint8_t*)a1)[sz - 4096] = 0x6d;
            shared = ((uint8_t*)a2)[sz - 4096] == 0x6d;
        }
        row("P8", fmt("entry_%.0fgib.two_maps_share", g), (k1 == KERN_SUCCESS && k2 == KERN_SUCCESS) ? (shared ? "yes" : "NO") : "map_failed");
        if (k1 == KERN_SUCCESS) mach_vm_deallocate(mach_task_self(), a1, sz);
        if (k2 == KERN_SUCCESS) mach_vm_deallocate(mach_task_self(), a2, sz);
        mach_port_deallocate(mach_task_self(), port);
    }
}

// ---- self-test: the helpers the probes stand on --------------------------------------------------------------------
static int selftest() {
    int bad = 0;
    auto chk = [&](bool c, const char* w) { if (!c) { printf("SELFTEST FAIL %s\n", w); bad++; } };
    chk(foot().phys_footprint > 0, "task_vm_info readable");
    uint8_t* a = (uint8_t*)reserve(4 * MIB);
    chk(a != nullptr, "reserve");
    a[100] = 7;
    uint8_t* v = remap_view(a, 4 * MIB);
    chk(v && v != a && v[100] == 7, "remap view shares");
    v[200] = 9;
    chk(a[200] == 9, "remap view writes through");
    uint8_t* b = (uint8_t*)reserve(4 * MIB);
    memset(b, 0xBB, 4 * MIB);
    uint8_t* v2 = remap_view(b, 4 * MIB, (mach_vm_address_t)v, true);
    chk(v2 == v && v[100] == 0xBB && a[100] == 7, "fixed overwrite replaces the view only");
    chk(fmt("%.1f", 1.0) == "1.0", "fmt");
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        chk(d != nil, "metal device");
        if (d) {
            id<MTLCommandQueue> q = [d newCommandQueue];
            uint8_t* r = (uint8_t*)reserve(1 * MIB);
            id<MTLBuffer> bb = nocopy(d, r, 1 * MIB);
            chk(bb != nil, "nocopy 1 MiB");
            gpu_fill(q, bb, 0, 64, 0x33);
            chk(r[0] == 0x33 && r[63] == 0x33 && r[64] == 0, "gpu_fill range");
            r[512] = 0x44;
            uint8_t g = 0;
            chk(gpu_read(d, q, bb, 512, &g) && g == 0x44, "gpu_read");
        }
    }
    printf(bad ? "SELFTEST FAIL\n" : "SELFTEST OK\n");
    return bad;
}

int main(int argc, char** argv) {
    std::set<std::string> want;
    bool explicit_p3 = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--selftest") return selftest();
        if (a == "--max-gib" && i + 1 < argc) g_max_gib = atof(argv[++i]);
        else if (a == "--p3-gib" && i + 1 < argc) { g_p3_gib = atof(argv[++i]); explicit_p3 = true; }
        else if (a == "--pressure-gib" && i + 1 < argc) g_pressure_gib = atof(argv[++i]);
        else if (a == "--probes" && i + 1 < argc) {
            std::string s = argv[++i];
            size_t pos = 0;
            while (pos <= s.size()) {
                size_t e = s.find(',', pos);
                if (e == std::string::npos) e = s.size();
                want.insert(s.substr(pos, e - pos));
                pos = e + 1;
            }
        }
    }
    auto on = [&](const char* p) { return want.empty() ? strcmp(p, "P3") != 0 || explicit_p3 : want.count(p) > 0; };
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) { fprintf(stderr, "no Metal device\n"); return 2; }
        char model[64] = "?", os[64] = "?";
        size_t n = sizeof model;
        sysctlbyname("hw.model", model, &n, nullptr, 0);
        n = sizeof os;
        sysctlbyname("kern.osproductversion", os, &n, nullptr, 0);
        row("host", "device", d.name.UTF8String);
        row("host", "model", model);
        row("host", "macos", os);
        row("host", "page_size", fmt("%ld", (long)getpagesize()));
        row("host", "recommendedMaxWorkingSetSize_gib", fmt("%.2f", (double)d.recommendedMaxWorkingSetSize / GIB));
        row("host", "max_gib_arg", fmt("%.1f", g_max_gib));
        id<MTLCommandQueue> q = [d newCommandQueue];
        if (on("P1")) p1(d);
        if (on("P2")) p2(d, q);
        if (on("P3")) p3(d, q);
        if (on("P4")) p4(d, q);
        if (on("P5") || on("P6")) p5(d, q);
        if (on("P7")) p7(d);
        if (on("P8")) p8();
    }
    return g_fail ? 1 : 0;
}
