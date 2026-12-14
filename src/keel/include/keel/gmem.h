/* SPDX-License-Identifier: GPL-2.0-only
 * keel/gmem.h: guest memory for the GPU (design work/research/keel-gmem-design-2026-12-11.md section 3).
 * C API, usable from C++ and Objective-C++. Every address is a GUEST address. Any thread unless noted.
 * No function waits for the GPU. [sig]: async-signal-safe (no lock, no allocation).
 *
 * gmem owns the mechanism: which guest ranges the GPU may see, where their bytes can be read and written without
 * tripping a watch, folding of 4 KiB watch requests onto 16 KiB host pages, the route of a fault to its owner.
 * psm keeps the policy (versions, stamps, windows, pointer table, residency).
 *
 * Not in this header yet (arena windows A1 and segment pointers A2 wait for the gate table of the design): the range
 * carries an arena_off field that stays KEEL_GMEM_NO_ARENA until a runtime 2.0 ABI reports one. */
#ifndef KEEL_GMEM_H_
#define KEEL_GMEM_H_

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Same bit values as KYTY_GPU_MEMORY_* (hybrid/kytyGpuApi.h), so the bridge passes them through. */
#define KEEL_GMEM_GPU_READ  0x01u
#define KEEL_GMEM_GPU_WRITE 0x02u
#define KEEL_GMEM_DIRECT    0x04u
#define KEEL_GMEM_FLEXIBLE  0x08u
#define KEEL_GMEM_CPU_READ  0x10u
#define KEEL_GMEM_CPU_WRITE 0x20u
#define KEEL_GMEM_NO_ARENA  UINT64_MAX

typedef struct KeelRange {  /* one registered range, as cut by later registrations */
	uint64_t       base, size;
	uint32_t       flags, generation; /* generation: keel_gmem_generation() when this piece was last changed (low 32 bits) */
	const uint8_t* alias;             /* always read-write view of the same pages; NULL: read and write the guest view */
	uint64_t       arena_off;         /* KEEL_GMEM_NO_ARENA until a runtime reports one */
} KeelRange;

/* ---- set-up (bridge; once) ------------------------------------------------------------------------------------- */
typedef struct KeelGmemHost { /* filled from KytyGpuHostCallbacks; every pointer may be NULL (unit tests give fakes) */
	void*    user;
	uint64_t bias;      /* host address = guest + bias */
	uint32_t host_page; /* 16384 on Apple Silicon; 0 is taken as 16384 */
	int (*protect_guest)(void* user, uint64_t addr, uint64_t size, uint32_t watch); /* watch: KEEL_WATCH_*; 0 / <0 */
	int (*query_memory)(void* user, uint64_t addr, uint64_t* base, uint64_t* size, uint32_t* flags, const void** alias);
	/* shadow mode only (KEEL_GMEM=2): the reference's answer for a read, false = the reference cannot say */
	bool (*ref_copy_out)(void* user, uint64_t addr, void* dst, uint64_t size);
} KeelGmemHost;
void keel_gmem_init(const KeelGmemHost* host);
void keel_gmem_shutdown(void);

/* ---- the range table (bridge: register_memory / unregister_memory / protect_memory / discard_memory) ------------- */
/* register: replaces what overlaps (cuts it; remainders lose their alias). size 0: nothing. Returns 0. */
int      keel_gmem_register(uint64_t base, uint64_t size, uint32_t flags, const uint8_t* alias, uint64_t arena_off);
int      keel_gmem_unregister(uint64_t base, uint64_t size); /* partial: cuts; listeners hear on_unmap BEFORE the pages go */
int      keel_gmem_protect(uint64_t base, uint64_t size, uint32_t flags); /* the guest's own mprotect; < 0: nothing registered */
int      keel_gmem_discard(uint64_t base, uint64_t size); /* the host is about to overwrite all of it; 1: pages handed over */
bool     keel_gmem_query(uint64_t addr, KeelRange* out);  /* [sig] lock-free snapshot read */
uint64_t keel_gmem_mapped_span(uint64_t addr, uint64_t size); /* bytes mapped from addr on (<= size), 0: addr not mapped; [sig] */
uint64_t keel_gmem_generation(void);                          /* changes with every register / unregister / protect */
uint64_t keel_gmem_bias(void);

/* ---- CPU access around the watch --------------------------------------------------------------------------------- */
/* Through the alias; the guest view for a range without one. NULL when [addr, addr+size) is not inside one range, or
 * when the run crosses two ranges (then copy_out). Reading the guest view of a watched page can fault: the fault path
 * (handle_fault) serves it. */
const uint8_t* keel_gmem_read_ptr(uint64_t addr, uint64_t size);
bool           keel_gmem_copy_out(uint64_t addr, void* dst, uint64_t size); /* false: part unmapped (that part zeroed) */
bool           keel_gmem_write(uint64_t addr, const void* src, uint64_t size); /* alias, then listeners' on_cpu_write */
uint8_t*       keel_gmem_host(uint64_t addr); /* guest view (addr + bias): for code that WANTS the watch */

/* ---- watches (the renderer is the only owner after Kyty's tracker is gone) --------------------------------------- */
enum { KEEL_WATCH_NONE = 0, KEEL_WATCH_WRITE = 1, KEEL_WATCH_ACCESS = 2 };
/* Sets the watch of the 4 KiB pages [addr, addr+size) (both multiples of 4096). A host page is armed with the
 * strongest mode of its 4 KiB pages, opened when all are NONE; protect_guest is called only when that changes.
 * Returns 0, < 0: not registered or host refused. */
int keel_gmem_watch(uint64_t addr, uint64_t size, uint32_t mode);
/* abi handle_fault: asks the listeners in order, the first true wins. true = retry the access. [sig] */
bool keel_gmem_fault(uint64_t addr, bool is_write);

/* ---- listeners (psm_keel.mm registers Keel::Renderer's on_map / on_unmap / handle_fault / note_cpu_write / note_protection) */
typedef struct KeelGmemListener {
	void (*on_map)(uint64_t addr, uint64_t size, uint32_t flags, uint64_t arena_off);
	void (*on_unmap)(uint64_t addr, uint64_t size);
	void (*on_protect)(uint64_t addr, uint64_t size, bool read, bool write);
	bool (*on_cpu_write)(uint64_t addr, uint64_t size);
	bool (*on_fault)(uint64_t addr, bool is_write); /* [sig] */
} KeelGmemListener;
void keel_gmem_listen(const KeelGmemListener* listener); /* at most 4; set before the guest runs */

/* ---- shadow mode (KEEL_GMEM=2) ------------------------------------------------------------------------------------ */
/* Compares the range table against host.query_memory (the reference) for every piece after each change, and one in 64
 * read answers against host.ref_copy_out. Counts differences, prints the first eight, never changes an answer. */
void     keel_gmem_shadow_enable(bool on);
/* Deferred comparison of the range table with host.query_memory: a runtime that calls register / unregister / protect from inside
 * its own table lock would deadlock on a query made from inside the call. With defer on, the ranges are queued and
 * keel_gmem_shadow_poll() (a thread that holds none of the host's locks) compares them, asking again before it counts a
 * difference (the host's table and ours change in two steps). */
void     keel_gmem_shadow_defer(bool on);
void     keel_gmem_shadow_poll(void);
uint64_t keel_gmem_shadow_mismatches(void);
uint64_t keel_gmem_shadow_checks(void);

/* ---- statistics ---------------------------------------------------------------------------------------------------- */
int keel_gmem_format_stats(char* out, int size); /* "gmem rng 212 gen 9 watch 1841 fold 77 fault 12 shadow 0/645" */

#ifdef __cplusplus
}
#endif
#endif
