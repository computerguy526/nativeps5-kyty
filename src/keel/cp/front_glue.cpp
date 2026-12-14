// SPDX-License-Identifier: GPL-2.0-only
// keel_cp front glue. One Front per queue (the register files, bases and instance view of a queue persist across its submissions);
// one Execution per in-flight submission (its buffer stack survives a suspended slice). Ops are executed by Back the moment the front
// emits them (the recorder parses directly: cfg.cp_seq / the parser thread is a later stage; the ring form uses the same Front).
#include "keel/cp/front_glue.h"

#include <cstdio>
#include <cstring>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
#include <memory>
#include <unordered_map>

#include "keel/cp/bundle.h"
#include "keel/cp/front.h"
#include "keel/cp/shadow.h"

namespace Keel::Cp {
uint64_t& FrontGuestBias() noexcept; // front.cpp (front_compat.h: the ported handlers' HostPtr uses the same word)
namespace {
// Host pointer of a guest address the front parses from.
const uint32_t* HostWords(uint64_t guest_addr) noexcept {
	return guest_addr != 0 ? reinterpret_cast<const uint32_t*>(guest_addr + FrontGuestBias()) : nullptr;
}
RegsHasher g_hasher = nullptr; // shadow::HashRegs of keel_gpu (shadow_kyty.cpp); null in standalone builds
}
namespace {

// ---- the sink that executes ----
class ExecSink final : public OpSink {
public:
	back::Back*      back = nullptr;
	Front*           front = nullptr;
	bool             async_queue = false, other_runnable = false;
	int              event_id = 0;
	// results of the slice so far
	bool             lockstep_pending = false, yield = false;
	OpKind           lockstep_kind = OpKind::Count;
	Result           lockstep_result {};
	uint64_t         ops = 0;

	uint64_t Emit(const OpHeader& h, const void* payload, const void* data) override {
		OpHeader hh = h;
		hh.sequence = ops++;
		OpView v;
		v.header = &hh; v.payload = static_cast<const uint8_t*>(payload); v.data = static_cast<const uint8_t*>(data);
		back::Env env;
		Keel::Regs regs;
		if ((h.flags & FlagHasSnapshot) != 0) { // the state at this op is the draw's state: bound for the call only
			regs.ctx = &front->State().ctx; regs.uc = &front->State().ucfg; regs.sh = &front->State().sh;
			regs.dirty = h.dirty; regs.serial = front->State().serial;
			env.regs = &regs;
		}
		env.async_queue = async_queue; env.other_queue_runnable = other_runnable; env.event_id = event_id;
		const back::Outcome o = back->Execute(v, env);
		if (IsLockstep(h.kind)) { lockstep_pending = true; lockstep_kind = h.kind; lockstep_result = o.result; }
		if (o.yield_slice) yield = true;
		return hh.sequence;
	}
};

class BackReader final : public GuestReader {
public:
	back::Back* back = nullptr;
	bool Read(uint64_t addr, uint64_t size, void* dst) override { return back->ReadGuestForCp(addr, dst, size); }
	bool GpuOwes(uint64_t addr, uint64_t size) override {
		const Renderer* r = back->Rend();
		if (r == nullptr || r->is_gpu_written == nullptr) return false;
		if (r->NothingGpuWritten()) return false; // the usual case (no uncompleted tick writes guest memory): no call
		return r->is_gpu_written(addr, size);
	}
};

struct QueueFront {
	ExecSink   sink;
	BackReader reader;
	Front      front;
	QueueFront(back::Back* b, uint32_t queue, const FrontConfig& cfg) : front(sink, reader, queue, cfg) {
		sink.back = b; sink.front = &front; reader.back = b;
	}
};

struct SubState {
	Execution exec;
	bool      began = false;
	uint64_t  blocked_since_ns = 0; // diagnostic: first blocked slice without progress since the last progress
	bool      blocked_said = false;
};

struct Glue {
	glue::Runtime*                                          rt = nullptr;
	std::unordered_map<uint32_t, std::unique_ptr<QueueFront>> queues;
	std::unordered_map<uint64_t, SubState>                  subs; // by admission sequence
	bool                                                    logged_ce = false;
	int                                                     blocked_lines = 0; // diagnostic lines printed (blocked submissions)
};
Glue g_glue;

// KYTY_BUNDLE_COMPACT: the front asks this at every direct dispatch (Kyty CommandProcessor::DispatchDirect); a match becomes a
// BundleCompact op that Back executes on the CPU. The code bytes are read through the ports of the live runtime.
bundle::KernelMatcher g_bundle_kernels;
bool IsBundleKernel(uint64_t cs_code_addr) {
	const glue::Runtime* rt = g_glue.rt;
	if (rt == nullptr || rt->ports == nullptr) return false;
	bool first = false;
	const bool match = g_bundle_kernels.Is(cs_code_addr, rt->ports->copy_out, &first);
	if (first) std::fprintf(stderr, "[keel-cp] bundle compaction kernel at 0x%010llx: CPU stand-in on\n", static_cast<unsigned long long>(cs_code_addr));
	return match;
}

FrontConfig MakeConfig(const glue::Runtime& rt) {
	FrontConfig c;
	if (rt.config != nullptr) {
		c.indirect_runs = true; // the live profiles: KYTY_INDIRECT_RUNS default on
		c.callee_copy   = rt.config->callee_copy;
		if (rt.config->bundle_compact) c.is_bundle_kernel = &IsBundleKernel;
	}
	return c;
}

sched::SliceResult Slice(void*, sched::Submission& s, glue::Runtime& rt) { return RunFrontSlice(s, rt); }

// ---- shadow FrontRef: Keel's front as the reference of a Kyty stream (KEEL_CP=2) ----
class KeelFrontRef final : public shadow::FrontRef {
public:
	KeelFrontRef() : m_front(m_sink, m_reader, 0, Cfg()) {}
	void Begin(const shadow::KeelFrontStart& s) override {
		m_reader.fn = s.guest_read;
		FrontState& st = m_front.State();
		st.ctx = *s.regs.ctx; st.ucfg = *s.regs.uc; st.sh = *s.regs.sh;
		if (s.context_state_pushed && s.saved_regs.ctx != nullptr) st.saved_ctx = *s.saved_regs.ctx;
		st.context_state_pushed = s.context_state_pushed;
		st.user_data_marker = static_cast<Libs::Graphics::HW::UserSgprType>(s.user_data_marker);
		st.index_type_and_size = s.index_type_and_size; st.index_buffer_size = s.index_buffer_size; st.index_base_addr = s.index_base_addr;
		st.draw_indirect_args_base_addr = s.draw_indirect_base; st.dispatch_indirect_args_base_addr = s.dispatch_indirect_base;
		st.indirect.draw_base = s.draw_indirect_base; st.indirect.dispatch_base = s.dispatch_indirect_base;
		st.num_instances = s.front_num_instances; st.instances_known = s.front_instances_known;
		st.predicate_skip = s.predicate_skip; st.de_count = s.de_count; st.ce_count = s.ce_count; st.ce_complete = s.ce_complete;
		m_front.BeginStream(m_exec, std::span<const uint32_t>(s.commands, s.dwords));
		m_sink.ops.clear();
	}
	Step Next(shadow::Tuple* op, bool* has_regs, shadow::RegsDigest* regs, uint64_t* dirty, bool* read_race) override {
		*has_regs = false; *read_race = false;
		for (;;) {
			if (!m_sink.ops.empty()) break;
			if (m_exec.Done()) return Step::End;
			if (!m_front.Step(m_exec)) {
				if (m_exec.exit_requested || m_sink.ops.empty()) return Step::Suspended;
			}
		}
		Rec r = std::move(m_sink.ops.front());
		m_sink.ops.erase(m_sink.ops.begin());
		OpView v; v.header = &r.h; v.payload = r.payload.data(); v.data = r.data.empty() ? nullptr : r.data.data();
		*op = shadow::MakeTuple(v);
		if ((r.h.flags & FlagHasSnapshot) != 0) {
			*dirty = r.h.dirty;
			if (g_hasher != nullptr) { *regs = g_hasher(m_front.State().ctx, m_front.State().ucfg, m_front.State().sh); *has_regs = true; }
		}
		return Step::Op;
	}
	void Answer(OpKind kind, uint64_t value) override { m_front.Answer(kind, value); }

private:
	struct Rec { OpHeader h; std::vector<uint8_t> payload, data; };
	struct Sink final : OpSink {
		std::vector<Rec> ops;
		uint64_t Emit(const OpHeader& h, const void* payload, const void* data) override {
			Rec r; r.h = h; r.h.sequence = ops.size();
			r.payload.assign(static_cast<const uint8_t*>(payload), static_cast<const uint8_t*>(payload) + PayloadSize(h.kind));
			if (data != nullptr && h.data_size != 0) r.data.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + h.data_size);
			ops.push_back(std::move(r));
			return r.h.sequence;
		}
	};
	struct Reader final : GuestReader {
		// The shadow reads the guest memory Kyty is about to read. A page that is not readable right now (a tracked or unmapped
		// range) must not take the process down: the copy fails, the front sees zeros ("stopping") and the ReadCheck hash then
		// differs from Kyty's, which is counted as a read divergence, not a crash.
		bool (*fn)(uint64_t, uint64_t, void*) = nullptr;
		bool Read(uint64_t addr, uint64_t size, void* dst) override {
			if (fn != nullptr) return fn(addr, size, dst);
#if defined(__APPLE__)
			mach_vm_size_t out = 0;
			if (mach_vm_read_overwrite(mach_task_self(), addr, size, reinterpret_cast<mach_vm_address_t>(dst), &out) != KERN_SUCCESS || out != size) {
				++failed_reads;
				if (failed_reads == 1) std::fprintf(stderr, "[keel-shadow-detail] cp: guest read of %llu bytes at 0x%llx failed (page not readable), zero-filled\n", (unsigned long long)size, (unsigned long long)addr);
				return false;
			}
			return true;
#else
			std::memcpy(dst, reinterpret_cast<const void*>(addr), size); return true;
#endif
		}
		uint64_t failed_reads = 0;
	};
	static FrontConfig Cfg() { FrontConfig c; c.read_check = true; return c; }
	Sink      m_sink;
	Reader    m_reader;
	Front     m_front;
	Execution m_exec;
};
shadow::FrontRef* MakeFrontRef() { return new KeelFrontRef(); }

} // namespace

void ResetFrontGlue() { g_glue = Glue {}; }

uint64_t CompletedTick(const glue::Runtime& rt) noexcept {
	const Renderer* r = rt.renderer;
	if (r == nullptr) return 0;
	if (rt.config != nullptr && rt.config->frame_tick && r->recorded_tick != nullptr) return r->recorded_tick();
	return r->current_tick != nullptr ? r->current_tick() : 0;
}
void SetGuestBias(uint64_t bias) noexcept { FrontGuestBias() = bias; }
uint64_t GuestBias() noexcept { return FrontGuestBias(); }

sched::SliceResult RunFrontSlice(sched::Submission& s, glue::Runtime& rt) {
	if (g_glue.rt != &rt) { g_glue = Glue {}; g_glue.rt = &rt; }
	back::Back& back = *rt.back;
	sched::SliceResult result;
	if (s.kind == sched::Kind::FlipPreparation) { // a CPU flip, ordered on queue 0 at its admission position
		back.FlushCarry();
		rt.core->PrepareCpuFlip(back, s.request_id);
		result.end = sched::SliceEnd::Complete; result.progress = true;
		result.tick = CompletedTick(rt);
		return result;
	}
	auto& slot = g_glue.queues[s.queue];
	if (!slot) slot = std::make_unique<QueueFront>(&back, s.queue_id, MakeConfig(rt));
	QueueFront& q = *slot;
	SubState& ss = g_glue.subs[s.sequence];
	const bool graphics = s.kind == sched::Kind::Graphics;
	if (!ss.began) {
		ss.began = true;
		if (s.addr2 != 0 && s.dwords2 != 0 && !g_glue.logged_ce) { // AGC submits no constant stream; none is parsed in v1 (design 4.1)
			g_glue.logged_ce = true;
			std::fprintf(stderr, "[keel-cp] constant-engine buffer ignored (not used by AGC submissions)\n");
		}
		if (graphics && s.reset_processor) q.front.Reset();
		q.front.ResetDeCe();
		q.front.SetFlip({});
		q.front.SetFlipWatermark(s.flip_watermark);
		back.BeginSubmission();
		if (!graphics && back.CarryPending()) stats::Global().Add(stats::Ctr::CarryAtCompute);
		if (!graphics) back.FlushCarry(); // a carried graphics recording goes out before this queue's first dispatch
		// s.addr is a GUEST address (Scheduler::Submit keeps what the game gave); the bytes are at guest + bias.
		q.front.BeginStream(ss.exec, std::span<const uint32_t>(HostWords(s.addr), s.dwords));
	}
	q.sink.async_queue = !graphics;
	q.sink.event_id = static_cast<int>(s.queue_id);
	q.sink.other_runnable = graphics && rt.sched != nullptr && rt.sched->HasRunnableComputeWork();
	q.sink.yield = false; q.sink.lockstep_pending = false;
	bool blocked = false, yielded = false;
	uint64_t packets_before = ss.exec.packets;
	while (!ss.exec.Done()) {
		const bool ok = q.front.Step(ss.exec);
		if (ss.exec.exit_requested) { // KEEL_CP_BAD_PACKET=exit / too many bad buffers: end the submission, the owner reports it
			std::fprintf(stderr, "[keel-cp] %s: bad packets, submission %llu ended\n", decode::kBadExitName, (unsigned long long)s.sequence);
			ss.exec.stack.clear();
			break;
		}
		if (!ok) {
			if (q.sink.lockstep_pending) {
				q.sink.lockstep_pending = false;
				if (q.sink.lockstep_result.suspended) { blocked = true; break; } // the packet is parsed (and its op emitted) again at the retry
				q.front.Answer(q.sink.lockstep_kind, q.sink.lockstep_result.value);
				continue;
			}
			blocked = true; // a front-only wait (constant-engine counters, REWIND)
			break;
		}
		if (q.sink.yield) { q.sink.yield = false; yielded = true; break; }
	}
	const bool progressed = ss.exec.packets != packets_before;
	const bool complete = ss.exec.Done();
	// Diagnostic: a submission that stays blocked for 2 s says once where it stands (the packet it cannot pass and the words before it).
	if (progressed || complete) { ss.blocked_since_ns = 0; }
	else if (blocked && rt.ports != nullptr && rt.ports->now_ns != nullptr && !ss.blocked_said) {
		const uint64_t now = rt.ports->now_ns();
		if (ss.blocked_since_ns == 0) ss.blocked_since_ns = now;
		else if (now - ss.blocked_since_ns >= 2'000'000'000ull && !ss.exec.stack.empty() && g_glue.blocked_lines < 8) {
			ss.blocked_said = true; ++g_glue.blocked_lines; // at most 8 lines a run (a paused game blocks its compute queues for good reason)
			const Cursor& cur = ss.exec.stack.back();
			std::fprintf(stderr, "[keel-cp] submission %llu of queue 0x%x (guest 0x%llx, %u dwords) blocked 2 s at packet %llu, depth %zu, offset %u of %zu:",
			             (unsigned long long)s.sequence, s.queue_id, (unsigned long long)s.addr, s.dwords, (unsigned long long)ss.exec.packets, ss.exec.stack.size(), cur.offset_dw, cur.commands.size());
			const uint32_t from = cur.offset_dw >= 24 ? cur.offset_dw - 24 : 0;
			for (uint32_t i = from; i < cur.commands.size() && i < cur.offset_dw + 12; i++) std::fprintf(stderr, "%s%08x", i == cur.offset_dw ? " | " : " ", cur.commands[i]);
			std::fprintf(stderr, "\n");
			char line[1024];
			if (rt.sched != nullptr && rt.sched->FormatStats(line, sizeof(line)) > 0) std::fprintf(stderr, "[keel-cp] %s\n", line);
		}
	}
	result.progress = progressed;
	// KEEL_CP_WAIT_ASK: a wait on a word the GPU owes asked for the slice rule instead of a commit; a slice without progress asks too
	// (its question is then "idle" when the recording was held and nothing was added: psm commits unless the GPU has enough).
	const bool ask = back.TakeAsk();
	if (progressed) (void)glue::EndSlice(rt, true);
	else if (ask) { stats::Global().Add(stats::Ctr::AsksNoProgress); (void)glue::EndSlice(rt, true); }
	if (complete) {
		back.EndSubmission();
		g_glue.subs.erase(s.sequence);
		result.end = sched::SliceEnd::Complete;
		result.tick = CompletedTick(rt);
	} else {
		result.end = blocked ? sched::SliceEnd::Blocked : (yielded ? sched::SliceEnd::Yielded : sched::SliceEnd::Blocked);
	}
	return result;
}

void RegisterFront(RegsHasher hasher) {
	if (hasher != nullptr) g_hasher = hasher;
	static glue::Front front;
	front.run_slice = &Slice;
	glue::SetFront(&front);
	shadow::SetFrontRefFactory(&MakeFrontRef);
}

} // namespace Keel::Cp
