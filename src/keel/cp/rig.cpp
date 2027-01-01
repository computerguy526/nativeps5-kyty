// SPDX-License-Identifier: GPL-2.0-only
#include "keel/cp/rig.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>

#include "keel/trace/digest.h"
#include "keel/trace/traceRenderer.h"

namespace Keel::Cp::rig {

namespace {
struct Deferred { void (*fn)(void*); void* arg; uint64_t tick; bool priority; };
struct State {
	Config                 cfg;
	std::mutex             mu;
	uint64_t               tick = 1;
	std::atomic<uint64_t>  gpu_tick {0};
	std::deque<Deferred>   deferred;
	std::deque<uint64_t>   pending;
	Trace::Digest*         digest = nullptr;
	const Cp::Ports*       inner_ports = nullptr;
	Cp::Ports              ports {};
	Renderer               fake {};
	bool                   pass_open = false;
	// guest-visible effects: which frame a completion lands in depends on the schedule, so they are not per frame. One chain per
	// address (write order per address is a rule), one for interrupts, one for flip completions.
	std::map<uint64_t, uint64_t> chains;
	std::mutex             fx_mu;
	void Fx(uint64_t key, uint64_t a, uint64_t b, uint64_t c) {
		std::lock_guard lock(fx_mu);
		const uint64_t v[3] = {a, b, c};
		chains[key] = Cap::Hash64(v, sizeof(v), chains[key] + 1);
	}
};
State* S() { static State s; return &s; }

enum Tag : uint32_t { kDeferPrio = 100, kDefer, kWrite, kWake };
constexpr uint64_t kInterruptKey = ~0ull, kFlipKey = ~0ull - 1;

void RunUpTo(uint64_t done) {
	State* s = S();
	for (;;) {
		Deferred d {}; bool found = false;
		{
			std::lock_guard lock(s->mu);
			for (int pass = 0; pass < 2 && !found; pass++) {
				for (size_t i = 0; i < s->deferred.size(); i++) {
					if (s->deferred[i].tick <= done && (pass == 0) == s->deferred[i].priority) { d = s->deferred[i]; s->deferred.erase(s->deferred.begin() + static_cast<long>(i)); found = true; break; }
				}
			}
		}
		if (!found) break;
		d.fn(d.arg);
	}
	uint64_t g = s->gpu_tick.load();
	while (done > g && !s->gpu_tick.compare_exchange_weak(g, done)) {}
}
uint64_t Flush(FlushCause, bool) {
	State* s = S();
	uint64_t closed;
	size_t keep = s->cfg.schedule == Schedule::Immediate ? 0 : s->cfg.schedule == Schedule::OneLate ? 1 : s->cfg.late;
	std::deque<uint64_t> ready;
	{
		std::lock_guard lock(s->mu);
		closed = s->tick++;
		s->pending.push_back(closed);
		while (s->pending.size() > keep) { ready.push_back(s->pending.front()); s->pending.pop_front(); }
	}
	for (uint64_t t : ready) RunUpTo(t);
	return closed;
}
} // namespace

Schedule ParseSchedule(const char* t, uint32_t* late) noexcept {
	if (t != nullptr && std::strcmp(t, "late1") == 0) return Schedule::OneLate;
	if (t != nullptr && std::strncmp(t, "late", 4) == 0 && t[4] != 0) { if (late) *late = static_cast<uint32_t>(std::strtoul(t + 4, nullptr, 10)); return Schedule::NLate; }
	return Schedule::Immediate;
}
bool ConfigFromEnv(Config* out) {
	const char* on = std::getenv("KEEL_RIG");
	if (on == nullptr || std::strcmp(on, "1") != 0) return false;
	out->schedule = ParseSchedule(std::getenv("KEEL_RIG_SCHEDULE"), &out->late);
	if (out->late == 0) out->late = 3;
	if (const char* d = std::getenv("KEEL_RIG_DIGEST")) out->digest_path = d;
	const char* c = std::getenv("KEEL_RIG_CALLS");
	out->keep_calls = c != nullptr && std::strcmp(c, "1") == 0;
	return true;
}

const Renderer* Install(const Config& cfg, void (*regs_hash)(const Regs&, uint64_t*, uint64_t*)) {
	State* s = S();
	s->cfg = cfg; s->tick = 1; s->gpu_tick = 0; s->deferred.clear(); s->pending.clear();
	delete s->digest;
	s->digest = new Trace::Digest(cfg.keep_calls);
	s->chains.clear();
	Renderer& r = s->fake;
	r = Renderer {};
	r.shutdown = [] {};
	r.draw_auto = [](uint64_t, const Regs&, const DrawAuto&) {};
	r.draw_index = [](uint64_t, const Regs&, const DrawIndex&) {};
	r.draw_indirect = [](uint64_t, const Regs&, const DrawIndirect&) { return true; };
	r.dispatch = [](uint64_t, const Regs&, const Dispatch&) {};
	r.fill = [](uint64_t, uint64_t, uint32_t, bool) {}; r.copy = [](uint64_t, uint64_t, uint64_t, bool, bool) {};
	r.write_data = [](uint64_t, const void*, uint64_t) { return false; };
	r.read_gds = [](uint32_t* d, uint32_t, uint32_t n) { for (uint32_t i = 0; i < n; i++) d[i] = 0; };
	r.on_map = [](uint64_t, uint64_t) {}; r.on_unmap = [](uint64_t, uint64_t) {};
	r.handle_fault = [](uint64_t, bool) { return false; };
	r.note_cpu_write = [](uint64_t, uint64_t) { return true; };
	r.is_mapped = [](uint64_t, uint64_t) { return true; };
	r.on_cpu_read = [](uint64_t, uint64_t) { return true; };
	r.gpu_write_pending = [](uint64_t, uint64_t) { return false; };
	r.wait_idle = [](WaitReason) {};
	r.present = [](const PresentInfo&) {};
	r.connect = [](const StreamLink&) {}; r.disconnect = [] {};
	r.current_tick = [] { return S()->tick; };
	r.known_gpu_tick = [] { return S()->gpu_tick.load(); };
	r.activity = [] { return uint64_t {0}; };
	r.lazy_lead = [] { return int64_t {0}; };
	r.wait_tick = [](uint64_t t) { RunUpTo(t); };
	r.flush = Flush;
	r.slice_end = [](bool) { return FlushAnswer::Commit; };
	r.backlog = [] { return uint64_t {0}; };
	r.note_flush_held = [] {};
	r.set_progress_hook = [](void (*)(void*), void*) {};
	r.defer_priority = [](void (*fn)(void*), void* arg, DeferKind k) {
		State* st = S();
		st->digest->Ordered(kDeferPrio, {static_cast<uint64_t>(k)});
		std::lock_guard lock(st->mu); st->deferred.push_back({fn, arg, st->tick, true});
	};
	r.defer = [](void (*fn)(void*), void* arg) {
		State* st = S();
		st->digest->Ordered(kDefer, {});
		std::lock_guard lock(st->mu); st->deferred.push_back({fn, arg, st->tick, false});
	};
	r.pop_ready = [] {}; r.pop_pending = [] {};
	r.drain_priority = [] { RunUpTo(S()->tick); };
	r.wait_priority = [](uint64_t t) { RunUpTo(t); };
	r.drain_draws = [] {}; r.drain_draws_for_label = [] {}; r.end_rendering = [] {};
	r.barrier = [](BarrierKind) {};
	r.label_fill = [](uint64_t, uint64_t, uint32_t) { return false; };
	r.take_query_clear = [](uint64_t, uint64_t) { return false; };
	r.is_gpu_written = [](uint64_t, uint64_t) { return false; };
	r.log_guest_write = [](const char*, uint64_t, uint64_t) {};
	r.presents = [] { return uint64_t {0}; };
	Trace::TraceOptions opt;
	opt.regs = regs_hash != nullptr; opt.regs_hash = regs_hash; opt.stream_control = false;
	return Trace::WrapRenderer(&s->fake, s->digest, opt);
}

const Cp::Ports* WrapPorts(const Cp::Ports* inner) {
	State* s = S();
	s->inner_ports = inner;
	Cp::Ports& p = s->ports;
	p = *inner;
	p.interrupt = [](int id, uint32_t ctx) { S()->Fx(kInterruptKey, static_cast<uint64_t>(id), ctx, 0); S()->inner_ports->interrupt(id, ctx); };
	p.wake_address = [](uint64_t a) { S()->Fx(a, kWake, 0, 0); S()->inner_ports->wake_address(a); };
	p.flip_complete = [](uint64_t r) { S()->Fx(kFlipKey, r, 0, 0); S()->inner_ports->flip_complete(r); };
	p.write = [](uint64_t a, const void* d, uint64_t n) {
		S()->Fx(a, kWrite, n, Cap::Hash64(d, static_cast<size_t>(n), 0));
		return S()->inner_ports->write(a, d, n);
	};
	return &p;
}

void Drain() { RunUpTo(UINT64_MAX / 2); }
size_t Finish() {
	State* s = S();
	if (s->digest == nullptr) return 0;
	Drain();
	s->digest->EndFrame();
	const std::string text = s->digest->ToText();
	if (!s->cfg.digest_path.empty()) {
		if (FILE* f = std::fopen(s->cfg.digest_path.c_str(), "wb")) { std::fwrite(text.data(), 1, text.size(), f); std::fclose(f); }
		const std::string fx = EffectsText();
		if (FILE* f = std::fopen((s->cfg.digest_path + ".fx").c_str(), "wb")) { std::fwrite(fx.data(), 1, fx.size(), f); std::fclose(f); }
	}
	return s->digest->Frames().size();
}
std::string EffectsText() {
	State* s = S();
	std::lock_guard lock(s->fx_mu);
	std::string out = "keel-effects v1\n";
	char t[64];
	for (auto& kv : s->chains) { std::snprintf(t, sizeof t, "%016llx %016llx\n", (unsigned long long)kv.first, (unsigned long long)kv.second); out += t; }
	return out;
}
std::string DigestText() { return S()->digest != nullptr ? S()->digest->ToText() : std::string(); }

} // namespace Keel::Cp::rig
