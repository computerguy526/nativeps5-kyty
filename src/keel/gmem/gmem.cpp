// SPDX-License-Identifier: GPL-2.0-only
// keel/gmem.h implementation: range table with lock-free snapshot readers (hazard slots), watch folding, CPU access
// around the watch, listeners, shadow comparison. See the header and work/research/keel-gmem-design-2026-12-11.md.
#include "keel/gmem.h"

#include "gmem_ranges.h"
#include "gmem_watch.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace {

using namespace Keel::Gmem;

struct Snap {
	std::vector<KeelRange> v;
};

constexpr int kHazards = 64;

struct State {
	std::mutex             mu; // writers; listeners run under it and must not register / unregister
	Table                  table;
	std::unique_ptr<WatchFold> watch;
	KeelGmemHost           host {};
	bool                   inited = false;
	std::vector<Snap*>     retired;
	std::atomic<uint64_t>  generation {1};
	std::atomic<Snap*>     snap {nullptr};
	std::atomic<Snap*>     haz[kHazards] {};
	KeelGmemListener       listeners[4] {};
	std::atomic<int>       nlisteners {0};
	std::atomic<uint64_t>  faults {0}, fault_handled {0}, cpu_writes {0};
	std::atomic<bool>      shadow {false};
	// Deferred shadow (keel_gmem_shadow_defer): a register / unregister / protect called from INSIDE the host's own table lock
	// (the runtime does this) must not call the host's query_memory, which takes that lock: the ranges to compare are queued
	// and keel_gmem_shadow_poll() compares them later from a thread that holds no lock of the host's.
	std::atomic<bool>      shadow_defer {false};
	std::mutex             sh_mu;
	std::vector<std::pair<uint64_t, uint64_t>> sh_queue;
	std::atomic<uint64_t>  shadow_checks {0}, shadow_bad {0}, read_calls {0};
};

State g;
Snap* const kClaim = reinterpret_cast<Snap*>(1);

// [sig] reader of the current snapshot: a hazard slot keeps it alive.
struct Reader {
	int  slot;
	Snap* s;
	Reader() {
		slot = -1;
		for (;;) {
			for (int i = 0; i < kHazards && slot < 0; i++) {
				Snap* expect = nullptr;
				if (g.haz[i].compare_exchange_strong(expect, kClaim, std::memory_order_acq_rel)) {
					slot = i;
				}
			}
			if (slot >= 0) {
				break;
			}
		}
		for (;;) {
			Snap* p = g.snap.load(std::memory_order_acquire);
			g.haz[slot].store(p == nullptr ? kClaim : p, std::memory_order_seq_cst);
			if (g.snap.load(std::memory_order_seq_cst) == p) {
				s = p;
				break;
			}
		}
	}
	~Reader() { g.haz[slot].store(nullptr, std::memory_order_release); }
	Reader(const Reader&)            = delete;
	Reader& operator=(const Reader&) = delete;
};

// Caller holds g.mu.
void Publish() {
	Snap* n = new Snap {g.table.Flatten()};
	Snap* old = g.snap.exchange(n, std::memory_order_seq_cst);
	if (old != nullptr) {
		g.retired.push_back(old);
	}
	for (size_t i = 0; i < g.retired.size();) {
		bool used = false;
		for (int h = 0; h < kHazards; h++) {
			if (g.haz[h].load(std::memory_order_seq_cst) == g.retired[i]) {
				used = true;
				break;
			}
		}
		if (used) {
			i++;
		} else {
			delete g.retired[i];
			g.retired[i] = g.retired.back();
			g.retired.pop_back();
		}
	}
}

uint32_t Gen() { return static_cast<uint32_t>(g.generation.load(std::memory_order_relaxed)); }

int ProtectThunk(void* user, uint64_t addr, uint64_t size, uint32_t mode) {
	(void)user;
	return g.host.protect_guest != nullptr ? g.host.protect_guest(g.host.user, addr, size, mode) : 0;
}

void Mismatch(const char* what, uint64_t addr, const char* detail) {
	const uint64_t n = g.shadow_bad.fetch_add(1) + 1;
	if (n <= 8) {
		std::fprintf(stderr, "[gmem-shadow] mismatch %llu: %s at 0x%llx %s\n", static_cast<unsigned long long>(n), what,
		             static_cast<unsigned long long>(addr), detail);
	}
}

// Compares our pieces near [base, base+size) with the reference's answers. Caller holds g.mu, table already updated.
void ShadowCheckRange(uint64_t base, uint64_t size) {
	if (!g.shadow.load(std::memory_order_relaxed) || g.host.query_memory == nullptr) {
		return;
	}
	if (g.shadow_defer.load(std::memory_order_relaxed)) {
		std::lock_guard qk(g.sh_mu);
		if (g.sh_queue.size() < 100000) {
			g.sh_queue.emplace_back(base, size);
		}
		return;
	}
	Pieces near;
	const uint64_t lo = base > 0 ? base - 1 : 0;
	g.table.Inside(lo, size + 2, &near);
	auto compare_at = [&](uint64_t addr) {
		uint64_t     rb = 0, rs = 0;
		uint32_t     rf = 0;
		const void*  ra = nullptr;
		const bool   ref_has = g.host.query_memory(g.host.user, addr, &rb, &rs, &rf, &ra) == 0;
		uint64_t     b = 0;
		const Piece* p = nullptr;
		const bool   ours = g.table.Find(addr, &b, &p);
		g.shadow_checks.fetch_add(1);
		char d[200];
		if (ref_has != ours) {
			std::snprintf(d, sizeof d, "registered: ours %d reference %d", ours, ref_has);
			Mismatch("range presence", addr, d);
		} else if (ours) {
			if (b != rb || p->size != rs || p->flags != rf || ((p->alias != nullptr) != (ra != nullptr))) {
				std::snprintf(d, sizeof d, "ours [0x%llx +0x%llx f%x a%d] ref [0x%llx +0x%llx f%x a%d]",
				              static_cast<unsigned long long>(b), static_cast<unsigned long long>(p->size), p->flags,
				              p->alias != nullptr, static_cast<unsigned long long>(rb), static_cast<unsigned long long>(rs),
				              rf, ra != nullptr);
				Mismatch("range piece", addr, d);
			}
		}
	};
	compare_at(lo);
	compare_at(base + size);
	for (const auto& [a, n]: near) {
		compare_at(a);
		compare_at(a + n - 1);
	}
}

void ShadowCheckRead(uint64_t addr, const void* got, uint64_t size) {
	if (!g.shadow.load(std::memory_order_relaxed) || g.host.ref_copy_out == nullptr || size == 0 || size > 4096) {
		return;
	}
	if ((g.read_calls.fetch_add(1) & 63) != 0) {
		return;
	}
	uint8_t ref[4096];
	if (!g.host.ref_copy_out(g.host.user, addr, ref, size)) {
		return;
	}
	g.shadow_checks.fetch_add(1);
	if (std::memcmp(ref, got, size) != 0) {
		Mismatch("read bytes", addr, "");
	}
}

const uint8_t* ViewOf(const KeelRange& r, uint64_t addr) {
	return r.alias != nullptr ? r.alias + (addr - r.base) : reinterpret_cast<const uint8_t*>(addr + g.host.bias);
}

} // namespace

extern "C" {

void keel_gmem_init(const KeelGmemHost* host) {
	std::lock_guard lk(g.mu);
	g.host = host != nullptr ? *host : KeelGmemHost {};
	if (g.host.host_page == 0) {
		g.host.host_page = 16384;
	}
	g.watch.reset(new WatchFold(g.host.host_page, ProtectThunk, nullptr));
	g.inited = true;
	if (g.snap.load() == nullptr) {
		Publish();
	}
}

void keel_gmem_shutdown(void) {
	std::lock_guard lk(g.mu);
	g.table = Table();
	g.watch.reset();
	Snap* old = g.snap.exchange(nullptr);
	delete old;
	for (Snap* s: g.retired) {
		delete s;
	}
	g.retired.clear();
	g.nlisteners.store(0);
	g.shadow.store(false);
	g.inited = false;
}

int keel_gmem_register(uint64_t base, uint64_t size, uint32_t flags, const uint8_t* alias, uint64_t arena_off) {
	std::lock_guard lk(g.mu);
	if (g.table.SwapAlias(base, size, flags, alias, arena_off, Gen() + 1)) {
		g.generation.fetch_add(1);
		Publish();
		ShadowCheckRange(base, size);
		return 0;
	}
	Pieces          before;
	g.table.Inside(base, size, &before);
	const int n = g.nlisteners.load();
	for (const auto& [a, b]: before) {
		for (int i = 0; i < n; i++) {
			if (g.listeners[i].on_unmap != nullptr) {
				g.listeners[i].on_unmap(a, b);
			}
		}
		if (g.watch) {
			g.watch->Forget(a, b);
		}
	}
	g.generation.fetch_add(1);
	if (!g.table.Register(base, size, flags, alias, arena_off, Gen(), nullptr)) {
		return -1;
	}
	Publish();
	for (int i = 0; i < n; i++) {
		if (g.listeners[i].on_map != nullptr) {
			g.listeners[i].on_map(base, size, flags, arena_off);
		}
	}
	ShadowCheckRange(base, size);
	return 0;
}

int keel_gmem_unregister(uint64_t base, uint64_t size) {
	std::lock_guard lk(g.mu);
	if (size == 0 || UINT64_MAX - base < size) {
		return -1;
	}
	Pieces inside;
	g.table.Inside(base, size, &inside);
	if (inside.empty()) {
		return 0;
	}
	const int n = g.nlisteners.load();
	for (const auto& [a, b]: inside) { // BEFORE the pages go
		for (int i = 0; i < n; i++) {
			if (g.listeners[i].on_unmap != nullptr) {
				g.listeners[i].on_unmap(a, b);
			}
		}
	}
	g.generation.fetch_add(1);
	g.table.Cut(base, size, nullptr, Gen());
	if (g.watch) {
		for (const auto& [a, b]: inside) {
			g.watch->Forget(a, b);
		}
	}
	Publish();
	ShadowCheckRange(base, size);
	return 0;
}

int keel_gmem_protect(uint64_t base, uint64_t size, uint32_t flags) {
	std::lock_guard lk(g.mu);
	if (!g.table.Covered(base, size)) {
		return -1;
	}
	g.generation.fetch_add(1);
	g.table.SetFlagsExact(base, size, flags, Gen());
	Publish();
	const int n = g.nlisteners.load();
	for (int i = 0; i < n; i++) {
		if (g.listeners[i].on_protect != nullptr) {
			g.listeners[i].on_protect(base, size, (flags & KEEL_GMEM_CPU_READ) != 0, (flags & KEEL_GMEM_CPU_WRITE) != 0);
		}
	}
	ShadowCheckRange(base, size);
	return 0;
}

int keel_gmem_discard(uint64_t base, uint64_t size) {
	std::lock_guard lk(g.mu);
	if (!g.watch || !g.table.Covered(base, size)) {
		return 0;
	}
	// Whole tracker pages inside the range become the CPU's; partial pages keep the fault path.
	const uint64_t lo = (base + kTrackerPage - 1) & ~(kTrackerPage - 1), hi = (base + size) & ~(kTrackerPage - 1);
	int            handed = 0;
	for (uint64_t a = lo; a < hi; a += kTrackerPage) {
		if (g.watch->Requested(a) != 0) {
			g.watch->Set(a, kTrackerPage, KEEL_WATCH_NONE);
			handed = 1;
		}
	}
	if (handed != 0) {
		const int n = g.nlisteners.load();
		for (int i = 0; i < n; i++) {
			if (g.listeners[i].on_cpu_write != nullptr) {
				g.listeners[i].on_cpu_write(lo, hi - lo);
			}
		}
	}
	return handed;
}

bool keel_gmem_query(uint64_t addr, KeelRange* out) {
	Reader          r;
	const KeelRange* p = r.s != nullptr ? FindIn(r.s->v, addr) : nullptr;
	if (p == nullptr) {
		return false;
	}
	if (out != nullptr) {
		*out = *p;
	}
	return true;
}

uint64_t keel_gmem_mapped_span(uint64_t addr, uint64_t size) {
	Reader r;
	if (r.s == nullptr) {
		return 0;
	}
	uint64_t at = addr;
	const uint64_t end = addr + size;
	while (at < end) {
		const KeelRange* p = FindIn(r.s->v, at);
		if (p == nullptr) {
			break;
		}
		at = p->base + p->size;
	}
	return (at < end ? at : end) - addr;
}

uint64_t keel_gmem_generation(void) { return g.generation.load(std::memory_order_acquire); }
uint64_t keel_gmem_bias(void) { return g.host.bias; }

const uint8_t* keel_gmem_read_ptr(uint64_t addr, uint64_t size) {
	Reader r;
	if (r.s == nullptr) {
		return nullptr;
	}
	const KeelRange* p = FindIn(r.s->v, addr);
	if (p == nullptr || size > p->size || addr - p->base > p->size - size) {
		return nullptr;
	}
	const uint8_t* v = ViewOf(*p, addr);
	ShadowCheckRead(addr, v, size);
	return v;
}

bool keel_gmem_copy_out(uint64_t addr, void* dst, uint64_t size) {
	Reader r;
	auto*  out = static_cast<uint8_t*>(dst);
	bool   all = true;
	uint64_t at = addr;
	const uint64_t end = addr + size;
	while (at < end) {
		const KeelRange* p = r.s != nullptr ? FindIn(r.s->v, at) : nullptr;
		if (p == nullptr) {
			// zero to the next piece start (or the end)
			uint64_t next = end;
			if (r.s != nullptr) {
				for (const auto& q: r.s->v) {
					if (q.base > at) {
						next = q.base < end ? q.base : end;
						break;
					}
				}
			}
			std::memset(out + (at - addr), 0, next - at);
			at  = next;
			all = false;
			continue;
		}
		const uint64_t stop = p->base + p->size < end ? p->base + p->size : end;
		std::memcpy(out + (at - addr), ViewOf(*p, at), stop - at);
		at = stop;
	}
	if (all) {
		ShadowCheckRead(addr, dst, size);
	}
	return all;
}

bool keel_gmem_write(uint64_t addr, const void* src, uint64_t size) {
	bool all = true;
	{
		Reader r;
		const auto* in = static_cast<const uint8_t*>(src);
		uint64_t at = addr;
		const uint64_t end = addr + size;
		while (at < end) {
			const KeelRange* p = r.s != nullptr ? FindIn(r.s->v, at) : nullptr;
			if (p == nullptr) {
				all = false;
				// skip to the next piece start
				uint64_t next = end;
				if (r.s != nullptr) {
					for (const auto& q: r.s->v) {
						if (q.base > at) {
							next = q.base < end ? q.base : end;
							break;
						}
					}
				}
				at = next;
				continue;
			}
			const uint64_t stop = p->base + p->size < end ? p->base + p->size : end;
			auto* dst = p->alias != nullptr ? const_cast<uint8_t*>(p->alias) + (at - p->base)
			                                : reinterpret_cast<uint8_t*>(at + g.host.bias);
			std::memcpy(dst, in + (at - addr), stop - at);
			at = stop;
		}
	}
	g.cpu_writes.fetch_add(1);
	const int n = g.nlisteners.load();
	for (int i = 0; i < n; i++) {
		if (g.listeners[i].on_cpu_write != nullptr) {
			g.listeners[i].on_cpu_write(addr, size);
		}
	}
	return all;
}

uint8_t* keel_gmem_host(uint64_t addr) { return reinterpret_cast<uint8_t*>(addr + g.host.bias); }

int keel_gmem_watch(uint64_t addr, uint64_t size, uint32_t mode) {
	std::lock_guard lk(g.mu);
	if (!g.watch || !g.table.Covered(addr, size)) {
		return -1;
	}
	return g.watch->Set(addr, size, mode);
}

bool keel_gmem_fault(uint64_t addr, bool is_write) {
	g.faults.fetch_add(1, std::memory_order_relaxed);
	const int n = g.nlisteners.load(std::memory_order_acquire);
	for (int i = 0; i < n; i++) {
		if (g.listeners[i].on_fault != nullptr && g.listeners[i].on_fault(addr, is_write)) {
			g.fault_handled.fetch_add(1, std::memory_order_relaxed);
			return true;
		}
	}
	return false;
}

void keel_gmem_listen(const KeelGmemListener* l) {
	std::lock_guard lk(g.mu);
	const int n = g.nlisteners.load();
	if (l == nullptr || n >= 4) {
		return;
	}
	g.listeners[n] = *l;
	g.nlisteners.store(n + 1, std::memory_order_release);
}

void keel_gmem_shadow_enable(bool on) { g.shadow.store(on); }
void keel_gmem_shadow_defer(bool on) { g.shadow_defer.store(on); }

namespace {
struct Probe {
	uint64_t addr = 0, b = 0, size = 0;
	uint32_t flags = 0;
	bool     ours = false, alias = false;
};
// Our answer at `addr`, under g.mu (a copy: the host is asked without it).
Probe OurAnswer(uint64_t addr) {
	Probe pr;
	pr.addr = addr;
	uint64_t     b = 0;
	const Piece* p = nullptr;
	if (g.table.Find(addr, &b, &p)) {
		pr.ours  = true;
		pr.b     = b;
		pr.size  = p->size;
		pr.flags = p->flags;
		pr.alias = p->alias != nullptr;
	}
	return pr;
}
// true: the host's answer agrees with the probe.
bool HostAgrees(const Probe& pr, char* detail, size_t n) {
	uint64_t    rb = 0, rs = 0;
	uint32_t    rf = 0;
	const void* ra = nullptr;
	const bool  ref_has = g.host.query_memory(g.host.user, pr.addr, &rb, &rs, &rf, &ra) == 0;
	if (ref_has != pr.ours) {
		std::snprintf(detail, n, "registered: ours %d reference %d", pr.ours, ref_has);
		return false;
	}
	if (pr.ours && (pr.b != rb || pr.size != rs || pr.flags != rf || pr.alias != (ra != nullptr))) {
		std::snprintf(detail, n, "ours [0x%llx +0x%llx f%x a%d] ref [0x%llx +0x%llx f%x a%d]", static_cast<unsigned long long>(pr.b),
		              static_cast<unsigned long long>(pr.size), pr.flags, pr.alias, static_cast<unsigned long long>(rb),
		              static_cast<unsigned long long>(rs), rf, ra != nullptr);
		return false;
	}
	return true;
}
} // namespace

void keel_gmem_shadow_poll(void) {
	std::vector<std::pair<uint64_t, uint64_t>> queue;
	{
		std::lock_guard qk(g.sh_mu);
		queue.swap(g.sh_queue);
	}
	if (queue.empty() || g.host.query_memory == nullptr || !g.shadow.load(std::memory_order_relaxed)) {
		return;
	}
	// Phase 1 under g.mu: the addresses (as ShadowCheckRange picks them) and our answers. Phase 2 without it: the host's.
	std::vector<Probe> probes;
	{
		std::lock_guard lk(g.mu);
		for (const auto& [base, size]: queue) {
			const uint64_t lo = base > 0 ? base - 1 : 0;
			Pieces         near;
			g.table.Inside(lo, size + 2, &near);
			probes.push_back(OurAnswer(lo));
			probes.push_back(OurAnswer(base + size));
			for (const auto& [a, n]: near) {
				probes.push_back(OurAnswer(a));
				probes.push_back(OurAnswer(a + n - 1));
			}
		}
	}
	for (const auto& pr: probes) {
		char d[200];
		g.shadow_checks.fetch_add(1);
		if (HostAgrees(pr, d, sizeof d)) {
			continue;
		}
		// The host's table and ours are changed by two calls of one operation: ask again, both sides fresh, before counting.
		Probe again;
		{
			std::lock_guard lk(g.mu);
			again = OurAnswer(pr.addr);
		}
		if (!HostAgrees(again, d, sizeof d)) {
			Mismatch("range check (deferred)", pr.addr, d);
		}
	}
}
uint64_t keel_gmem_shadow_mismatches(void) { return g.shadow_bad.load(); }
uint64_t keel_gmem_shadow_checks(void) { return g.shadow_checks.load(); }

int keel_gmem_format_stats(char* out, int size) {
	std::lock_guard lk(g.mu);
	return std::snprintf(out, static_cast<size_t>(size), "gmem rng %zu gen %llu watch %zu fold %llu hostcalls %llu fault %llu/%llu shadow %llu/%llu",
	                     g.table.Count(), static_cast<unsigned long long>(g.generation.load()), g.watch ? g.watch->Pages() : 0,
	                     static_cast<unsigned long long>(g.watch ? g.watch->Folded() : 0),
	                     static_cast<unsigned long long>(g.watch ? g.watch->ProtectCalls() : 0),
	                     static_cast<unsigned long long>(g.fault_handled.load()), static_cast<unsigned long long>(g.faults.load()),
	                     static_cast<unsigned long long>(g.shadow_bad.load()), static_cast<unsigned long long>(g.shadow_checks.load()));
}

} // extern "C"
