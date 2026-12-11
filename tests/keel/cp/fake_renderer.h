// SPDX-License-Identifier: GPL-2.0-only
// Fake renderer + fake ports for the keel_cp back tests and the replay parity rig (part back). Header-only, no Kyty.
// The fake completes ticks on a scripted schedule, so label / interrupt timing is exercised deterministically:
//   Immediate  a flushed tick completes inside flush()
//   OneLate    it completes at the next flush (or a drain)
//   NLate      it completes N flushes later (or a drain)
// `calls` is the digest of what the recording thread asked of the renderer (order matters; flush / waits / tick queries are
// timing dependent and excluded, as keel/trace does with stream_control=false); `guest` is guest memory; `events` is the order of
// guest-visible effects (writes, wakes, interrupts, flip completions) which must not depend on the schedule except for timing.
#ifndef KEEL_TESTS_CP_FAKE_RENDERER_H_
#define KEEL_TESTS_CP_FAKE_RENDERER_H_

#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <string>
#include <vector>

#include "keel/cp_ports.h"
#include "keel/render.h"

namespace Fake {

enum class Schedule { Immediate, OneLate, NLate };

struct Deferred { void (*fn)(void*); void* arg; uint64_t tick; bool priority; };

struct State {
	Schedule schedule = Schedule::Immediate;
	uint32_t late = 3;
	uint64_t tick = 1;           // the open recording
	std::atomic<uint64_t> gpu_tick {0};
	std::atomic<uint64_t> link_tick {1};
	bool pass_open_flag = false;
	std::vector<std::string> calls;   // schedule independent
	std::vector<std::string> events;  // guest-visible effects in order
	std::vector<std::string> timing;  // flush / drain / wait (schedule dependent)
	std::map<uint64_t, uint8_t> mem;  // guest memory
	std::map<uint64_t, uint8_t> gpu_written; // bytes the GPU owns (is_gpu_written)
	std::deque<Deferred> deferred;
	std::vector<uint64_t> pending_ticks; // flushed, not completed
	std::vector<uint64_t> take_query_clear_addrs; // addresses take_query_clear answers true for
	bool write_data_ok = false;
	bool draw_indirect_ok = true;
	uint64_t clock = 1000;
	uint32_t flip_req = 100;
	std::vector<std::string> flips;
	uint64_t flushes = 0;
	Keel::FlushAnswer slice_answer = Keel::FlushAnswer::Commit;
	uint64_t activity = 0;
	std::vector<bool> slice_idle_asked;
};
inline State* g = nullptr;

inline void Note(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
inline std::string Fmt(const char* fmt, va_list ap) { char b[256]; vsnprintf(b, sizeof b, fmt, ap); return b; }
inline void Note(const char* fmt, ...) { va_list ap; va_start(ap, fmt); g->calls.push_back(Fmt(fmt, ap)); va_end(ap); }
inline void Ev(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
inline void Ev(const char* fmt, ...) { va_list ap; va_start(ap, fmt); g->events.push_back(Fmt(fmt, ap)); va_end(ap); }

inline void RunUpTo(uint64_t done) {
	// priority first, in order, then the rest (renderer.h: defer_priority is ordered ahead of defer)
	for (int pass = 0; pass < 2; pass++) {
		for (size_t i = 0; i < g->deferred.size();) {
			auto d = g->deferred[i];
			if (d.tick <= done && (pass == 0) == d.priority) { g->deferred.erase(g->deferred.begin() + static_cast<long>(i)); d.fn(d.arg); i = 0; }
			else i++;
		}
	}
	if (done > g->gpu_tick) { g->gpu_tick = done; }
}
inline void CompleteAll() { RunUpTo(g->tick); }

inline uint64_t Flush(Keel::FlushCause c, bool force) {
	g->timing.push_back(std::string("flush ") + (force ? "force" : "soft") + (c == Keel::FlushCause::SliceEnd ? " slice" : " other"));
	g->flushes++;
	const uint64_t closed = g->tick++;
	g->link_tick = g->tick;
	g->pending_ticks.push_back(closed);
	size_t keep = g->schedule == Schedule::Immediate ? 0 : g->schedule == Schedule::OneLate ? 1 : g->late;
	while (g->pending_ticks.size() > keep) { uint64_t t = g->pending_ticks.front(); g->pending_ticks.erase(g->pending_ticks.begin()); RunUpTo(t); }
	return closed;
}

inline const Keel::Renderer* Table() {
	static Keel::Renderer r;
	using namespace Keel;
	r = Renderer{};
	r.shutdown = [] {};
	r.draw_auto = [](uint64_t id, const Regs&, const DrawAuto& d) { Note("draw_auto id=%llu v=%u i=%u fv=%u fi=%u oa=%d", (unsigned long long)id, d.vertex_count, d.instance_count, d.first_vertex, d.first_instance, d.offsets_from_args); };
	r.draw_index = [](uint64_t id, const Regs&, const DrawIndex& d) { Note("draw_index id=%llu n=%u a=%llx i=%u t=%u bv=%d fi=%u oa=%d", (unsigned long long)id, d.index_count, (unsigned long long)d.index_addr, d.instance_count, d.index_type, d.base_vertex, d.first_instance, d.offsets_from_args); };
	r.draw_indirect = [](uint64_t, const Regs&, const DrawIndirect& d) { Note("draw_indirect a=%llx s=%u m=%u c=%llx ix=%d", (unsigned long long)d.args_addr, d.stride, d.max_count, (unsigned long long)d.count_addr, d.indexed); return g->draw_indirect_ok; };
	r.dispatch = [](uint64_t, const Regs&, const Dispatch& d) { Note("dispatch %u %u %u m=%u ia=%llx async=%d", d.groups[0], d.groups[1], d.groups[2], d.mode, (unsigned long long)d.indirect_addr, d.async); };
	r.fill = [](uint64_t dst, uint64_t n, uint32_t v, bool gds) { Note("fill %llx %llu %u gds=%d", (unsigned long long)dst, (unsigned long long)n, v, gds); };
	r.copy = [](uint64_t dst, uint64_t src, uint64_t n, bool dg, bool sg) { Note("copy %llx %llx %llu %d %d", (unsigned long long)dst, (unsigned long long)src, (unsigned long long)n, dg, sg); };
	r.write_data = [](uint64_t dst, const void*, uint64_t n) { Note("write_data %llx %llu ok=%d", (unsigned long long)dst, (unsigned long long)n, g->write_data_ok); return g->write_data_ok; };
	r.read_gds = [](uint32_t* dst, uint32_t off, uint32_t n) { Note("read_gds %u %u", off, n); for (uint32_t i = 0; i < n; i++) dst[i] = 0xc0de0000u + off + i; };
	r.on_map = [](uint64_t, uint64_t) {}; r.on_unmap = [](uint64_t, uint64_t) {};
	r.handle_fault = [](uint64_t, bool) { return false; };
	r.note_cpu_write = [](uint64_t, uint64_t) { return true; };
	r.is_mapped = [](uint64_t, uint64_t) { return true; };
	r.on_cpu_read = [](uint64_t a, uint64_t n) { Note("on_cpu_read %llx %llu", (unsigned long long)a, (unsigned long long)n); return true; };
	r.gpu_write_pending = [](uint64_t, uint64_t) { return false; };
	r.wait_idle = [](WaitReason) {};
	r.present = [](const PresentInfo& p) { Note("present %llx", (unsigned long long)p.address); };
	r.connect = [](const StreamLink&) {}; r.disconnect = [] {};
	r.current_tick = [] { return g->tick; };
	r.known_gpu_tick = [] { return g->gpu_tick.load(); };
	r.activity = [] { return g->activity; };
	r.lazy_lead = [] { return int64_t {0}; };
	r.wait_tick = [](uint64_t t) { g->timing.push_back("wait_tick"); RunUpTo(t); };
	r.flush = Flush;
	r.slice_end = [](bool idle) { g->slice_idle_asked.push_back(idle); return g->slice_answer; };
	r.backlog = [] { return uint64_t {0}; };
	r.note_flush_held = [] {};
	r.set_progress_hook = [](void (*)(void*), void*) {};
	r.defer_priority = [](void (*fn)(void*), void* arg, DeferKind) { g->deferred.push_back({fn, arg, g->tick, true}); };
	r.defer = [](void (*fn)(void*), void* arg) { g->deferred.push_back({fn, arg, g->tick, false}); };
	r.pop_ready = [] {}; r.pop_pending = [] {};
	r.drain_priority = [] { g->timing.push_back("drain_priority"); CompleteAll(); };
	r.wait_priority = [](uint64_t t) { RunUpTo(t); };
	r.drain_draws = [] { g->timing.push_back("drain_draws"); };
	r.drain_draws_for_label = [] { g->timing.push_back("drain_draws_for_label"); };
	r.end_rendering = [] {};
	r.barrier = [](BarrierKind k) { Note("barrier %d", static_cast<int>(k)); };
	r.label_fill = [](uint64_t, uint64_t, uint32_t) { return false; };
	r.take_query_clear = [](uint64_t dst, uint64_t) {
		for (auto a : g->take_query_clear_addrs) if (a == dst) { Note("query_clear %llx", (unsigned long long)dst); return true; }
		return false;
	};
	r.is_gpu_written = [](uint64_t, uint64_t) { return false; };
	r.log_guest_write = [](const char*, uint64_t, uint64_t) {};
	r.presents = [] { return uint64_t {0}; };
	return &r;
}

inline void Wr(uint64_t a, const void* d, uint64_t n) { for (uint64_t i = 0; i < n; i++) g->mem[a + i] = static_cast<const uint8_t*>(d)[i]; }
inline uint64_t Rd(uint64_t a, uint32_t n = 8) { uint64_t v = 0; for (uint32_t i = 0; i < n; i++) { auto it = g->mem.find(a + i); v |= uint64_t {it == g->mem.end() ? uint8_t {0} : it->second} << (8 * i); } return v; }

inline const Keel::Cp::Ports* PortsTable() {
	static Keel::Cp::Ports p;
	p = {};
	p.size = sizeof(p);
	p.interrupt = [](int id, uint32_t ctx) { Ev("interrupt %d %u", id, ctx); };
	p.wake_address = [](uint64_t a) { Ev("wake %llx", (unsigned long long)a); };
	p.flip_submit = [](int h, int i, int m, int64_t arg, uint64_t* req) { *req = ++g->flip_req; g->flips.push_back("submit"); (void)h; (void)i; (void)m; (void)arg; return 0; };
	p.flip_wait_slot = [](int) {};
	p.flip_complete = [](uint64_t r) { Ev("flip_complete %llu", (unsigned long long)r); };
	p.flip_done = [](int, int) { return true; };
	p.flip_prepare = [](uint64_t) {};
	p.flip_pending = [](int, int, uint64_t) { return false; };
	p.flip_next_request_id = [] { return uint64_t {1}; };
	p.read_ptr = [](uint64_t, uint64_t) -> const uint8_t* { return nullptr; };
	p.copy_out = [](uint64_t a, void* dst, uint64_t n) { Note("copy_out %llx %llu", (unsigned long long)a, (unsigned long long)n); for (uint64_t i = 0; i < n; i++) { auto it = g->mem.find(a + i); static_cast<uint8_t*>(dst)[i] = it == g->mem.end() ? 0 : it->second; } return true; };
	p.write = [](uint64_t a, const void* s, uint64_t n) { Wr(a, s, n); Ev("write %llx %llu v=%llx", (unsigned long long)a, (unsigned long long)n, (unsigned long long)Rd(a, n > 8 ? 8 : (uint32_t)n)); return true; };
	p.reference_clock = [] { return g->clock += 10; };
	p.now_ns = [] { return uint64_t {1}; };
	return &p;
}

} // namespace Fake
#endif
