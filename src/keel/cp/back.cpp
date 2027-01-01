// SPDX-License-Identifier: GPL-2.0-only
// keel_cp back (part back). Behaviour reference: Kyty's CommandProcessor::Exec* under the live configuration
// (graphics/guest_gpu/graphicsRun.cpp, command_processor/pm4Handlers.cpp ExecReleaseMem, psm/psm_seam_sync.mm Sync::). Ports of
// those functions say so at the function.
#include "keel/cp/back.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "keel/cp/bundle.h"
#include "keel/cp/waits.h"

namespace Keel::Cp::back {

using stats::Ctr;
namespace {
stats::Counters& C() { return stats::Global(); }
constexpr uint64_t kNullPage = 0x10000;
constexpr uint32_t kMaxQueuedIndirectRecords = 4096u;
constexpr uint32_t kUseThreadDimensions = 1u << 5u; // COMPUTE_DISPATCH_INITIATOR: the counts are threads, not groups

bool EnvFlag(const char* (*get)(const char*), const char* name, bool fallback) noexcept {
	const char* v = get != nullptr ? get(name) : nullptr;
	if (v == nullptr || *v == '\0') return fallback;
	return std::strtoll(v, nullptr, 0) != 0;
}
constexpr uint32_t kInstanceCountOffset = 4; // IndirectInstanceCountOffset: instance_count in a DrawIndirectArgs / DrawIndexedIndirectArgs record
struct DrawIndirectArgs { uint32_t vertex_count_per_instance, instance_count, start_vertex_location, start_instance_location; };
struct DrawIndexedIndirectArgs { uint32_t index_count_per_instance, instance_count, start_index_location; int32_t base_vertex_location; uint32_t start_instance_location; };

uint32_t IndexSize(uint32_t type_and_size) noexcept { return type_and_size == 0 ? 2u : type_and_size == 1 ? 4u : 1u; }
uint32_t IndexType(uint32_t type_and_size) noexcept { return type_and_size > 2 ? 0u : type_and_size; }
uint8_t  EncodeFlushAnswer(FlushAnswer a) noexcept {
	return a == FlushAnswer::Commit ? 1u : a == FlushAnswer::Hold ? 2u : 3u;
}

// Default ports -----------------------------------------------------------------------------------------------------------
class NullLabels final : public LabelsPort {
public:
	bool Write(Back& b, const LabelWrite& w) override {
		b.DeferGuestWrite(w.dst, w.value, w.bytes, w.interrupt, w.event_id, w.interrupt_context);
		return true;
	}
	bool PendingOverlaps(uint64_t, uint64_t) override { return false; }
	void NoteCpWrite(uint64_t, uint64_t) override {}
	void DropCpVisible(uint64_t, uint64_t) override {}
};
class NullWaits final : public WaitsPort {
public:
	Result WaitRegMem(Back&, const WaitRegMemOp&) override { return {}; }
	Result Predication(Back&, const PredicationOp&) override { return {}; }
	Result CondExec(Back&, const CondExecOp&) override { Result r; r.value = 1; return r; }
	Result Branch(Back&, const BranchOp&) override { return {}; }
};
class NullFlips final : public FlipsPort {
public:
	void Flip(Back& b, const FlipOp& op) override {
		if (b.Prt()->flip_submit == nullptr) return;
		uint64_t id = 0;
		while (b.Prt()->flip_submit(op.handle, op.index, op.flip_mode, op.flip_arg, &id) < 0) b.Prt()->flip_wait_slot(op.handle);
		b.EndOfPipeEffects(Keel::Front::EopVariant::OnlyFlip, 0, 0, id);
	}
	Result WaitFlipDone(Back&, const WaitFlipDoneOp&) override { return {}; }
	void   PrepareCpuFlip(Back& b, uint64_t id) override { if (b.Prt()->flip_prepare) b.Prt()->flip_prepare(id); }
};
NullLabels g_null_labels; NullWaits g_null_waits; NullFlips g_null_flips;
} // namespace

Options Options::From(const Config& c) noexcept {
	Options o;
	o.eop_flush_batch = c.eop_flush_batch ? c.eop_flush_batch : 1;
	o.gfx_slice_draws = c.gfx_slice_draws;
	o.lod_stats_gpu   = c.lod_stats_mode != 0;
	o.bundle_compact  = c.bundle_compact;
	o.indirect_threads = c.indirect_threads;
	o.stream_labels = c.stream_labels;
	o.draw_stage      = c.draw_stage;
	o.flush_ask       = c.flush_ask;
	o.slice_drain     = c.slice_drain;
	o.carry_ask       = c.carry_ask;
	o.query_order     = c.query_order;
	o.queue_indirect  = QueueIndirectFromGetter([](const char* n) -> const char* { return std::getenv(n); });
	o.ask_cache       = AskCacheFromGetter([](const char* n) -> const char* { return std::getenv(n); });
	return o;
}

bool QueueIndirectFromGetter(const char* (*get)(const char*)) noexcept {
	return EnvFlag(get, "NPS5_PSM_QUEUE_INDIRECT", false) && EnvFlag(get, "NPS5_PSM_NATIVE_INDIRECT", true);
}

bool AskCacheFromGetter(const char* (*get)(const char*)) noexcept {
	// FlipNow can make a tick wanted by another thread without changing any mirrored counter.
	return EnvFlag(get, "KEEL_CP_ASK_CACHE", false) && !EnvFlag(get, "NPS5_PSM_FLIP_NOW", false);
}

bool IndirectOpCanKeepFence(OpKind k, const DrawIndirectOp& op, bool has_regs, bool has_draw_indirect) noexcept {
	if (k != OpKind::DrawIndirect && k != OpKind::DrawIndirectMulti) return false;
	if (!has_regs || !has_draw_indirect) return false;
	const bool multi = k == OpKind::DrawIndirectMulti;
	if (multi && op.count_addr != 0) return false;
	const uint64_t args = op.args_base + op.data_offset;
	if (op.args_base == 0 || args < kNullPage) return false;
	const uint32_t records = multi ? op.max_count_or_count : std::max(op.max_count_or_count, 1u);
	return records != 0 && records <= kMaxQueuedIndirectRecords;
}

// ---- pure decode -----------------------------------------------------------------------------------------------------------
// Port of CommandProcessor::WriteAtEndOfPipe<T>'s selector tables (graphicsRun.cpp). Forms it EXITs on come back ok = false.
EopDecision DecodeEop(const EndOfPipeOp& op, bool async_queue) noexcept {
	using V = Keel::Front::EopVariant;
	EopDecision d;
	if (op.cache_policy != 0 || op.event_write_dest != 0) return d;
	const bool is32 = op.size == 4;
	bool       ordered_sel1 = false;
	switch (op.interrupt_selector) {
		case 0: case 3: d.interrupt = false; break;
		case 1: if (!async_queue) { ordered_sel1 = true; d.interrupt = true; } else d.interrupt = true; break;
		case 2: d.interrupt = true; break;
		default: return d;
	}
	const uint32_t src = op.event_write_source, type = op.eop_event_type, idx = op.event_index, act = op.cache_action;
	auto label = [&](uint8_t bytes, bool wb, bool clock) {
		d.ok = true; d.kind = EopDecision::Kind::Label; d.bytes = bytes; d.writeback = wb; d.clock = clock;
		if (bytes == 4) d.variant = d.interrupt ? (wb ? V::InterruptWriteBack32 : V::Interrupt32) : (wb ? V::WriteBack32 : V::Write32);
		else d.variant = d.interrupt ? (wb ? V::InterruptWriteBack64 : V::Interrupt64) : (wb ? V::WriteBack64 : V::Write64);
	};
	if (ordered_sel1) { // graphics queue, INT_SEL=1: the "dropped label" form when there is a label, else an interrupt only
		uint32_t size = 0; bool clock = false;
		if (is32) size = src == 2 ? 4u : 0u;
		else if (src == 1) size = 4; else if (src == 2) size = 8; else if (src == 4) { size = 8; clock = true; }
		if (size != 0 && op.dst != 0) { label(static_cast<uint8_t>(size), false, clock); d.dropped = true; return d; }
		d.ok = true; d.kind = EopDecision::Kind::InterruptOnly; d.variant = V::Interrupt32; return d;
	}
	if (src == 1) {
		if (is32) {
			if (type == 0x2f && act == 0 && idx == 6) {
				d.ok = true; d.kind = EopDecision::Kind::Gds; d.variant = V::WriteGds32;
				d.gds_offset = static_cast<uint32_t>(op.value) & 0xffffu; d.gds_dwords = static_cast<uint32_t>(op.value) >> 16u;
			}
		} else if (type == 4 && act == 0 && idx == 5) {
			label(4, false, false);
		}
		return d;
	}
	if (src == 2 || src == 4) {
		if (is32) {
			if (src == 2 && type == 0x2f && idx == 6) { if (act == 0) label(4, false, false); else if (act == 0x38) label(4, true, false); }
			return d;
		}
		const bool clock = src == 4;
		bool wb = false, hit = false;
		switch (act) {
			case 0x00:
				switch (type) {
					case 0x04: hit = idx == 5; break;
					case 0x14: case 0x28: case 0x2f: hit = idx == 0; break;
					case 0x2b: case 0x2d: case 0x30: hit = idx == 0 && !d.interrupt; break;
					default: break;
				}
				break;
			case 0x38:
				wb = true;
				switch (type) {
					case 0x04: case 0x28: hit = idx == 5 || idx == 0; break;
					case 0x14: hit = idx == 0; break;
					case 0x2b: case 0x2d: hit = idx == 0 && !d.interrupt; break;
					case 0x2f: hit = idx == 6 && !d.interrupt; break;
					default: break;
				}
				break;
			case 0x3b: wb = true; hit = type == 4 && idx == 5 && d.interrupt; break;
			default: break;
		}
		if (hit) label(8, wb, clock);
	}
	return d;
}

// Port of CommandProcessor::ExecReleaseMem.
ReleaseMemPlan DecodeReleaseMem(const ReleaseMemOp& op) noexcept {
	ReleaseMemPlan p;
	const uint32_t* b = op.body;
	constexpr uint32_t Gl2MetaInv = 1u << 1, Gl0 = 1u << 2, Gl1 = 1u << 3, Gl2Inv = 1u << 8, Gl2Wb = 1u << 9;
	uint32_t cache_policy = (b[0] >> 25u) & 3u, type = b[0] & 0x3fu, idx = (b[0] >> 8u) & 7u, gcr = (b[0] >> 12u) & 0xfffu;
	const uint32_t release_dst = (b[1] >> 16u) & 3u;
	uint32_t       data_sel = (b[1] >> 29u) & 7u;
	const uint32_t isel = (b[1] >> 24u) & 7u;
	p.dst = b[2] | (static_cast<uint64_t>(b[3]) << 32u);
	p.value = b[4] | (static_cast<uint64_t>(b[5]) << 32u);
	p.context = b[6] & 0x07ffffffu; p.data_sel = data_sel; p.interrupt_selector = isel;
	(void)cache_policy;
	if (release_dst > 1 || !(data_sel <= 3 || data_sel == 5)) { p.ok = false; return p; }
	if (isel > 4) { p.ok = false; return p; }
	const bool needs_barrier = type != 0x28u || (gcr & (Gl2MetaInv | Gl0 | Gl1 | Gl2Inv | Gl2Wb)) != 0;
	const bool wb = (gcr & Gl2Wb) != 0;
	if (data_sel == 0 || isel == 4) {
		p.barrier = type != 0x28u || gcr != 0;
		if (isel == 4 && data_sel != 0 && data_sel <= 3 && p.dst != 0) { p.form = ReleaseMemPlan::Form::DroppedLabel; p.flush_after = true; return p; }
		p.form = ReleaseMemPlan::Form::InterruptOnly; p.flush_after = isel == 1 || isel == 2 || isel == 4; return p;
	}
	if (release_dst == 0 && p.dst == 0) {
		p.barrier = type != 0x28u || gcr != 0; p.form = ReleaseMemPlan::Form::InterruptOnly; p.flush_after = isel == 1 || isel == 2 || isel == 4; return p;
	}
	p.barrier = needs_barrier;
	uint32_t action = wb ? 0x38u : 0u;
	EndOfPipeOp& e = p.eop;
	e.dst = p.dst; e.interrupt_selector = isel; e.interrupt_context_id = p.context;
	p.form = ReleaseMemPlan::Form::EndOfPipe;
	if (data_sel == 1) { e.eop_event_type = 0x2f; e.event_index = 6; e.event_write_source = 2; e.cache_action = action; e.value = static_cast<uint32_t>(p.value); e.size = 4; p.flush_after = true; return p; }
	if (data_sel == 5) { e.eop_event_type = 0x2f; e.event_index = 6; e.event_write_source = 1; e.cache_action = wb ? 0u : action; e.value = static_cast<uint32_t>(p.value); e.size = 4; p.flush_after = isel == 1; return p; }
	const bool keep = (type == 0x04 && action == 0) || (type == 0x2f && idx == 6 && action == 0x38);
	e.eop_event_type = type; e.cache_action = action; e.value = p.value; e.size = 8;
	e.event_index = keep ? idx : 0;
	e.event_write_source = data_sel == 2 ? 2u : 4u;
	return p;
}

// ---- flush policy ----------------------------------------------------------------------------------------------------------
bool FlushPolicy::OnEop() noexcept {
	return ++m_eop_requests >= m_o.eop_flush_batch;
}
bool FlushPolicy::OnDraw(bool, uint64_t tick, uint64_t gpu_tick, bool in_pass) noexcept {
	const uint32_t min_draws = m_o.idle_flush_draws;
	if (min_draws == 0) return false;
	if (tick != m_idle_tick) { m_idle_tick = tick; m_idle_draws = 0; }
	if (++m_idle_draws < min_draws) return false;
	if (in_pass && m_idle_draws < min_draws * 4u) return false;
	return gpu_tick + 1 >= tick; // the GPU has finished everything already submitted
}
bool FlushPolicy::OnSliceDraw(bool other_runnable) noexcept {
	const uint32_t limit = m_o.gfx_slice_draws;
	if (limit == 0) return false;
	if (++m_slice < limit || (m_slice % limit) != 0) return false;
	return other_runnable;
}

// ---- Back --------------------------------------------------------------------------------------------------------------------
Back::Back(const Renderer* r, const Ports* p, const Options& o, const Deps& d)
    : m_r(r), m_p(p), m_o(o), m_d(d), m_flush(o), m_null_labels(&g_null_labels), m_null_waits(&g_null_waits), m_null_flips(&g_null_flips) {
	if (m_d.labels == nullptr) m_d.labels = m_null_labels;
	if (m_d.waits == nullptr) m_d.waits = m_null_waits;
	if (m_d.flips == nullptr) m_d.flips = m_null_flips;
}
Back::~Back() = default;

void Back::BeginSubmission() noexcept {
	InvalidateAskCache();
	m_submit_id++;
	C().Add(Ctr::Submissions);
}
void Back::EndSubmission() noexcept {
	if (PassOpen()) { m_carry = true; m_carry_tick = OpenTick(); C().Add(Ctr::Carries); }
}

FlushAnswer Back::SliceEnd() noexcept {
	if (m_r->slice_end == nullptr) { InvalidateAskCache(); return FlushAnswer::Commit; }
	if (m_o.ask_cache && m_ask_invalidated.exchange(false, std::memory_order_acquire)) m_ask_cache.valid = false;
	if (m_o.ask_cache && m_ask_cache.valid && m_ask_cache.op_seq == m_ask_op_seq && HasAskCacheSources()) {
		const uint64_t activity = m_r->activity();
		const uint64_t tick     = OpenTick();
		const uint64_t gpu      = GpuTick();
		const bool     pass     = PassOpen();
		const int64_t  lazy     = m_r->lazy_lead != nullptr ? m_r->lazy_lead() : 2;
		// Check again after the callbacks in case the front settled while we sampled the key.
		if (m_ask_cache.pass_serial == PassSerial() &&
		    AskCacheCanReuse(m_ask_cache, m_hold.held, pass, activity, tick, gpu, m_ask_op_seq, lazy) &&
		    !m_ask_invalidated.load(std::memory_order_acquire)) {
			// A repeated idle loop must still enter the renderer's wait/progress path.
			m_ask_cache.valid = false;
			C().Add(Ctr::AskCacheHits);
			C().Add(Ctr::FlushesHeld);
			return FlushAnswer::Hold;
		}
	}
	if (m_o.slice_drain && m_r->drain_draws != nullptr) { C().Add(Ctr::DrainsDraws); stats::Timed t(stats::Tm::Drain); m_r->drain_draws(); } // the pass state first (Kyty CommandScheduler::Flush)
	const uint64_t activity = m_r->activity != nullptr ? m_r->activity() : 0;
	const bool     idle     = m_hold.Idle(activity);
	FlushAnswer    a;
	{ stats::Timed t(stats::Tm::Ask); a = m_r->slice_end(idle); }
	m_hold.OnAnswer(a, activity);
	if (auto* tr = waits::ActiveWaitTrace()) [[unlikely]] {
		const auto& ctx = waits::CurrentWaitTraceContext();
		waits::WaitTraceEntry e {};
		e.q = ctx.q; e.sub = ctx.sub; e.packet = ctx.packet;
		e.op = waits::WaitTraceOp::SliceEnd;
		e.tick = OpenTick(); e.ask = idle ? 1u : 0u; e.answer = EncodeFlushAnswer(a);
		e.held = m_hold.held ? 1u : 0u; e.carry = (m_carry && a != FlushAnswer::Commit) ? 1u : 0u;
		e.frame_fence = ctx.frame_fence; e.oldest_inflight = ctx.oldest_inflight;
		tr->Record(e);
	}
	if (m_o.ask_cache) {
		if (a == FlushAnswer::Hold && HasAskCacheSources()) {
			m_ask_cache = {true, PassOpen(), activity, OpenTick(), GpuTick(), m_ask_op_seq, PassSerial()};
		} else {
			m_ask_cache.valid = false;
		}
	}
	if (a == FlushAnswer::Hold) { C().Add(Ctr::FlushesHeld); if (m_r->note_flush_held) m_r->note_flush_held(); }
	else if (a == FlushAnswer::Commit) { C().Add(Ctr::FlushesTaken); m_flush.OnFlushTaken(); m_carry = false; NoteFlushed(); }
	return a;
}

// GET_LOD_STATS (Kyty ExecLodStats): body = {buffer size, dst low (64-byte aligned), dst high, control}. gpu mode: the renderer reports
// (render.h lod_report; psm answers with NPS5_PSM_LODSTATS=1 and does nothing otherwise). Other modes: the "zero" fallback (no data
// yet: the streamer does not thrash, textures decay), written through the ports so the renderer hears about it.
void Back::LodStats(const LodStatsOp& op) {
	const uint32_t size = op.body[0];
	const uint64_t dst  = (op.body[1] & 0xffffffc0u) | (static_cast<uint64_t>(op.body[2]) << 32u);
	if (dst == 0 || size == 0) return;
	if (m_o.lod_stats_gpu) {
		if (m_r->lod_report != nullptr) m_r->lod_report(dst, size, op.body[3]);
		return;
	}
	static const uint8_t zeros[4096] = {};
	for (uint64_t off = 0; off < size; off += sizeof(zeros)) CpWrite(dst + off, zeros, std::min<uint64_t>(sizeof(zeros), size - off));
}

// Port of CommandProcessor::ExecBundleCompact (KYTY_BUNDLE_COMPACT): the front turned the compaction kernel's dispatch into this
// op (its user data); the CPU reads the index + record input, the bins' dispatch arguments and the output region (the trailer
// lives there), compacts, and writes the output back as a CP write. The reads settle what the GPU owes (the arguments are GPU
// written). A layout that is not plausible, or memory that cannot be read, is skipped and counted, never walked.
void Back::BundleCompact(const BundleCompactOp& op) {
	namespace BC = Libs::Graphics::BundleCompact;
	const BC::Params p = BC::Decode(op.user_data);
	if (!BC::Valid(p)) {
		C().Add(Ctr::BadPackets);
		std::fprintf(stderr, "[keel-cp] bundle compact: implausible layout n=%u r=%u trailer=%u, skipped\n", p.n, p.r, p.trailer);
		return;
	}
	std::vector<uint8_t> input(BC::InputBytes(p));
	bool ok = ReadGuestForCp(p.input, input.data(), input.size());
	const uint64_t       args_extent = ok ? BC::ArgsExtent(p, input.data()) : 0;
	std::vector<uint8_t> args(std::max<uint64_t>(args_extent, 16u));
	if (ok && args_extent != 0) ok = ReadGuestForCp(p.args, args.data(), args_extent);
	std::vector<uint8_t> output(BC::OutputBytes(p));
	ok = ok && ReadGuestForCp(p.output, output.data(), output.size());
	if (!ok) {
		C().Add(Ctr::BadPackets);
		if (m_bundle_lines < 16) { m_bundle_lines++; std::fprintf(stderr, "[keel-cp] bundle compact: memory not readable (in %llx args %llx out %llx), skipped\n", static_cast<unsigned long long>(p.input), static_cast<unsigned long long>(p.args), static_cast<unsigned long long>(p.output)); }
		return;
	}
	const uint32_t k = BC::Compact(p, input.data(), args.data(), output.data());
	CpWrite(p.output, output.data(), output.size());
	C().Add(Ctr::BundleCompacts);
	if (m_bundle_lines < 16) {
		m_bundle_lines++;
		std::fprintf(stderr, "[keel-cp] bundle compact: %u of %u records (R=%u, trailer %u) args 0x%010llx in 0x%010llx out 0x%010llx\n", k, p.n, p.r, p.trailer,
		             static_cast<unsigned long long>(p.args), static_cast<unsigned long long>(p.input), static_cast<unsigned long long>(p.output));
	}
}

void Back::ReleaseHeld() noexcept {
	if (!m_hold.held) return;
	m_hold.Release();
	m_ask_cache.valid = false;
	if (m_r->flush != nullptr) { stats::Scope s(stats::Region::Flush); stats::Timed t(stats::Tm::Flush); m_r->flush(FlushCause::SliceEnd, true); C().Add(Ctr::FlushesTaken); m_flush.OnFlushTaken(); NoteFlushed(); }
	m_carry = false;
}

void Back::FlushCarry() noexcept {
	if (!m_carry) return;
	if (m_o.carry_ask) {
		if (!CarryTickOpen()) { m_carry = false; m_ask_cache.valid = false; C().Add(Ctr::CarryStale); return; } // a commit since took it
		C().Add(Ctr::CarryAsks);
		(void)SliceEnd(); // Kyty: FlushCarry -> BufferFlush -> CommandScheduler::Flush (the slice rule; Commit clears the carry)
		return;
	}
	m_carry = false;
	m_hold.Release();
	m_ask_cache.valid = false;
	if (m_r->end_rendering != nullptr) m_r->end_rendering();
	C().Add(Ctr::CarryFlushes);
	if (m_r->flush != nullptr) { stats::Scope s(stats::Region::Flush); stats::Timed t(stats::Tm::Flush); m_r->flush(FlushCause::Other, true); C().Add(Ctr::FlushesTaken); m_flush.OnFlushTaken(); NoteFlushed(); }
}

bool Back::PassOpen() const noexcept { return m_link != nullptr && m_link->pass_open != nullptr && *m_link->pass_open; }

bool Back::MaybeFlush(FlushCause c, bool force) noexcept {
	if (m_r->flush == nullptr) return false;
	if (!force && PassOpen()) { C().Add(Ctr::FlushesSkippedInPass); return false; }
	if (!force && m_o.flush_ask && m_r->slice_end != nullptr) {
		// An optional submit (idle GPU, end-of-pipe batch): the renderer decides, as at a slice end. Kyty's BufferFlush does the
		// same under psm; a direct commit here was 15 extra command buffers a frame on ASTRO. The request counts as made.
		stats::Scope s(stats::Region::Flush);
		m_flush.OnFlushTaken();
		return SliceEnd() == FlushAnswer::Commit;
	}
	stats::Scope s(stats::Region::Flush);
	if (force) C().Add(Ctr::FlushForcedOther); // every forced MaybeFlush (the wait sources are counted at their call)
	stats::Timed t(stats::Tm::Flush);
	m_r->flush(c, force);
	m_hold.Release();
	m_ask_cache.valid = false;
	m_flush.OnFlushTaken();
	C().Add(Ctr::FlushesTaken);
	NoteFlushed();
	return true;
}

bool Back::ReadGuestForCp(uint64_t addr, void* dst, uint64_t size) {
	// KEEL_CP_READ_LOG=n (diagnostic, off): n lines naming the CP-side guest reads whose bytes the GPU still owes (the read settles
	// GPU work): the op being executed (none = the front's own read), address, size.
	static int64_t left = [] { const char* v = std::getenv("KEEL_CP_READ_LOG"); return v != nullptr ? std::strtoll(v, nullptr, 10) : 0LL; }();
	if (left > 0 && m_r->gpu_write_pending != nullptr && m_r->gpu_write_pending(addr, size)) [[unlikely]] {
		left--;
		std::fprintf(stderr, "[keel-cp] read owed: op %s addr %llx size %llu\n", m_cur_kind == OpKind::Count ? "none" : OpKindName(m_cur_kind),
		             static_cast<unsigned long long>(addr), static_cast<unsigned long long>(size));
	}
	if (m_r->on_cpu_read != nullptr) {
		C().Add(Ctr::CpuReadSettles);
		if (m_r->on_cpu_read(addr, size)) InvalidateAskCache();
	}
	return m_p->copy_out != nullptr && m_p->copy_out(addr, dst, size);
}

bool Back::ReadGuestNow(uint64_t addr, void* dst, uint64_t size) {
	C().Add(Ctr::CpuReadsNow);
	return m_p->copy_out != nullptr && m_p->copy_out(addr, dst, size);
}

bool Back::CpWrite(uint64_t addr, const void* data, uint64_t size) {
	InvalidateAskCache();
	const bool ok = m_p->write != nullptr && m_p->write(addr, data, size);
	m_d.labels->NoteCpWrite(addr, size);
	return ok;
}

namespace {
struct DeferredWrite {
	Back* back; uint64_t addr, value; uint32_t bytes; bool interrupt; int event_id; uint32_t context;
};
void RunDeferredWrite(void* arg) {
	std::unique_ptr<DeferredWrite> w(static_cast<DeferredWrite*>(arg));
	const Ports* p = w->back->Prt();
	if (w->bytes != 0) { p->write(w->addr, &w->value, w->bytes); if (p->wake_address) p->wake_address(w->addr); }
	if (w->interrupt) p->interrupt(w->event_id, w->context);
}
struct DeferredInterrupt { const Ports* p; int event_id; uint32_t context; uint64_t flip; Keel::Front::EopPlan plan; };
void RunDeferredEop(void* arg) {
	std::unique_ptr<DeferredInterrupt> d(static_cast<DeferredInterrupt*>(arg));
	if (d->plan.flip) d->p->flip_complete(d->flip);
	if (d->plan.interrupt) d->p->interrupt(d->event_id, d->plan.interrupt_before_flip_ctx0 ? 0u : d->context);
}
} // namespace

void Back::DeferGuestWrite(uint64_t addr, uint64_t value, uint32_t bytes, bool interrupt, int event_id, uint32_t context) {
	InvalidateAskCache();
	auto* w = new DeferredWrite {this, addr, value, bytes, interrupt, event_id, context};
	m_r->defer_priority(&RunDeferredWrite, w, interrupt ? DeferKind::EopInterrupt : DeferKind::Generic);
	C().Add(Ctr::Labels);
}

// Keel::Front::EopPlanFor run (psm_seam_sync.mm RunEop): barrier now, interrupt and/or flip completion when the tick completed.
void Back::EndOfPipeEffects(Keel::Front::EopVariant v, int event_id, uint32_t context_id, uint64_t flip_request) {
	InvalidateAskCache();
	const auto plan = Keel::Front::EopPlanFor(v);
	if (plan.barrier && m_r->barrier != nullptr) m_r->barrier(BarrierKind::GfxEop);
	if (!plan.interrupt && !plan.flip) return;
	auto* d = new DeferredInterrupt {m_p, event_id, context_id, flip_request, plan};
	m_r->defer_priority(&RunDeferredEop, d, plan.eop_kind ? DeferKind::EopInterrupt : DeferKind::Generic);
	if (plan.interrupt) C().Add(Ctr::Interrupts);
}

uint32_t Back::NumInstances() noexcept {
	if (m_pending.empty()) return m_num_instances;
	for (auto it = m_pending.rbegin(); it != m_pending.rend(); ++it) {
		uint32_t count = it->max_count;
		if (it->count_addr != 0) {
			if (m_r->is_mapped != nullptr && !m_r->is_mapped(it->count_addr, 4)) break;
			count = std::min(ReadGuestForCp<uint32_t>(it->count_addr), it->max_count);
		}
		if (count == 0) continue;
		const uint64_t a = it->args_addr + static_cast<uint64_t>(count - 1u) * it->stride + kInstanceCountOffset;
		if (m_r->is_mapped != nullptr && !m_r->is_mapped(a, 4)) break;
		m_num_instances = ReadGuestForCp<uint32_t>(a);
		break;
	}
	m_pending.clear();
	return m_num_instances;
}

void Back::AfterDraw(bool dispatch, const Env& env, Outcome& out) {
	const bool in_pass = PassOpen();
	uint64_t   gpu = 0, cur = m_r->current_tick != nullptr ? m_r->current_tick() : 0;
	gpu = (m_link != nullptr && m_link->gpu_tick != nullptr) ? m_link->gpu_tick->load(std::memory_order_relaxed)
	                                                         : (m_r->known_gpu_tick != nullptr ? m_r->known_gpu_tick() : 0);
	// A held submit goes out once the GPU is down to its last submission (Kyty MaybeReleaseHeldFlush: asked every 16 draws or 4 dispatches).
	if (m_o.flush_ask && m_hold.held && (m_held_checks += dispatch ? 4u : 1u) >= 16u) {
		m_held_checks = 0;
		if (m_r->backlog == nullptr || m_r->backlog() <= 1) (void)MaybeFlush(FlushCause::Other, false);
	} else if (m_flush.OnDraw(dispatch, cur, gpu, in_pass)) MaybeFlush(FlushCause::Other, false);
	if (!env.async_queue && m_flush.OnSliceDraw(env.other_queue_runnable)) {
		C().Add(Ctr::SliceYields);
		out.yield_slice = true;
	}
}

Outcome Back::DrawIndex(const OpView& v, const Env& env) {
	const auto& op = v.As<DrawIndexOp>();
	Outcome out;
	if (env.regs == nullptr || m_r->draw_index == nullptr) return out;
	Keel::DrawIndex d;
	d.index_count = op.index_count; d.index_addr = op.index_addr; d.instance_count = op.instance_count;
	d.index_type = IndexType(op.index_type_and_size); d.base_vertex = op.base_vertex; d.first_instance = op.first_instance;
	d.offsets_from_args = op.offset_source != 0; d.rt_slice_offset = op.render_target_slice_offset;
	if ((v.header->flags & FlagInheritInstances) != 0) {
		if (!m_pending.empty() && m_r->drain_draws != nullptr) { C().Add(Ctr::DrainsDraws); m_r->drain_draws(); }
		d.instance_count = NumInstances();
	}
	m_r->draw_index(m_submit_id, *env.regs, d);
	C().Add(Ctr::Draws);
	AfterDraw(false, env, out);
	return out;
}

Outcome Back::DrawAuto(const OpView& v, const Env& env) {
	const auto& op = v.As<DrawAutoOp>();
	Outcome out;
	if (env.regs == nullptr || m_r->draw_auto == nullptr) return out;
	Keel::DrawAuto d;
	d.vertex_count = op.vertex_count; d.instance_count = op.instance_count; d.first_vertex = op.first_vertex;
	d.first_instance = op.first_instance; d.offsets_from_args = op.offset_source != 0; d.rt_slice_offset = op.render_target_slice_offset;
	if ((v.header->flags & FlagInheritInstances) != 0) {
		if (!m_pending.empty() && m_r->drain_draws != nullptr) { C().Add(Ctr::DrainsDraws); m_r->drain_draws(); }
		d.instance_count = NumInstances();
	}
	m_r->draw_auto(m_submit_id, *env.regs, d);
	C().Add(Ctr::Draws);
	AfterDraw(false, env, out);
	return out;
}

// Port of ExecDrawIndirect's CPU path: the record is read through the settle, expanded to a direct draw.
void Back::CpuIndirectOne(const DrawIndirectOp& op, const Env& env, uint64_t args_addr) {
	const bool indexed = (op.flags & IndirectFlagIndexed) != 0;
	m_pending.clear();
	C().Add(Ctr::IndirectCpuPath);
	if (env.regs == nullptr) return;
	// AfterDraw may have cached a Hold between records of this same packet.
	if (m_o.ask_cache) ++m_ask_op_seq;
	Outcome ignored;
	if (!indexed) {
		const auto a = ReadGuestForCp<DrawIndirectArgs>(args_addr);
		m_num_instances = a.instance_count;
		Keel::DrawAuto d;
		d.vertex_count = a.vertex_count_per_instance; d.instance_count = a.instance_count;
		d.first_vertex = a.start_vertex_location; d.first_instance = a.start_instance_location; d.offsets_from_args = true;
		m_r->draw_auto(m_submit_id, *env.regs, d);
	} else {
		const auto a = ReadGuestForCp<DrawIndexedIndirectArgs>(args_addr);
		const uint32_t count = op.index_buffer_size != 0 ? std::min(a.index_count_per_instance, op.index_buffer_size) : a.index_count_per_instance;
		m_num_instances = a.instance_count;
		Keel::DrawIndex d;
		d.index_count = count; d.index_addr = op.index_base_addr + static_cast<uint64_t>(a.start_index_location) * IndexSize(op.index_type_and_size);
		d.instance_count = a.instance_count; d.index_type = IndexType(op.index_type_and_size); d.base_vertex = a.base_vertex_location;
		d.first_instance = a.start_instance_location; d.offsets_from_args = true;
		m_r->draw_index(m_submit_id, *env.regs, d);
	}
	C().Add(Ctr::Draws);
	AfterDraw(false, env, ignored);
}

void Back::DrawIndirect(const OpView& v, const Env& env, bool multi, bool fence_kept) {
	const auto& op = v.As<DrawIndirectOp>();
	C().Add(Ctr::Indirect);
	if ((op.flags & IndirectFlagSetInstances) != 0) { m_num_instances = op.num_instances; m_pending.clear(); }
	const bool indexed = (op.flags & IndirectFlagIndexed) != 0;
	const uint32_t record = indexed ? sizeof(DrawIndexedIndirectArgs) : sizeof(DrawIndirectArgs);
	const uint64_t args = op.args_base + op.data_offset;
	const uint32_t records = multi ? op.max_count_or_count : std::max(op.max_count_or_count, 1u);
	const uint32_t stride = multi ? op.stride : record;
	if (op.args_base == 0 || args < kNullPage) { C().Add(Ctr::IndirectSkipped); return; } // null / null-page: skipped, counted, never read
	if (m_r->draw_indirect != nullptr && env.regs != nullptr) {
		Keel::DrawIndirect d;
		d.args_addr = args; d.stride = stride; d.max_count = multi ? op.max_count_or_count : records; d.count_addr = multi ? op.count_addr : 0;
		d.indexed = indexed; d.index_base_addr = op.index_base_addr; d.index_buffer_size = op.index_buffer_size;
		d.index_type = IndexType(op.index_type_and_size);
		if (m_r->draw_indirect(m_submit_id, *env.regs, d)) {
			m_pending.push_back({args, stride, d.max_count, d.count_addr});
			C().Add(Ctr::Draws);
			Outcome o; AfterDraw(false, env, o);
			return;
		}
		if (fence_kept) {
			C().Add(Ctr::IndirectFenceFallback);
			if (m_o.draw_stage && m_r->draw_packet != nullptr) {
				stats::Timed t(stats::Tm::Fence);
				m_r->draw_packet(DrawPacketFence(v.Kind()));
			}
		}
	}
	// CPU path: every record of a KYTY_INDIRECT_RUNS run (records consecutive packets; Kyty ExecDrawIndirect run_records), or every
	// record of a multi draw. A run drawn as its first record only lost the other packets' draws when the renderer declined it.
	uint32_t n = records;
	if (multi && op.count_addr != 0) n = std::min(ReadGuestForCp<uint32_t>(op.count_addr), op.max_count_or_count);
	for (uint32_t i = 0; i < n; i++) CpuIndirectOne(op, env, args + static_cast<uint64_t>(i) * stride);
}

void Back::Dispatch(const OpView& v, const Env& env) {
	if (env.regs == nullptr || m_r->dispatch == nullptr) return;
	Keel::Dispatch d;
	if (v.Kind() == OpKind::DispatchDirect) {
		const auto& op = v.As<DispatchDirectOp>();
		d.groups[0] = op.x; d.groups[1] = op.y; d.groups[2] = op.z; d.mode = op.mode;
	} else {
		const auto& op = v.As<DispatchIndirectOp>();
		d.mode = op.mode;
		if (m_o.indirect_threads && (op.mode & kUseThreadDimensions) != 0) {
			// Port of ExecDispatchIndirect's thread-count form: the renderer's indirect path takes the record for group counts, so
			// the CP reads it (through the settle) and sends a direct dispatch that keeps the thread bit.
			uint32_t counts[3] {};
			ReadGuestForCp(op.args_addr, counts, sizeof(counts));
			d.groups[0] = counts[0]; d.groups[1] = counts[1]; d.groups[2] = counts[2];
			C().Add(Ctr::IndirectThreadReads);
		} else {
			d.indirect_addr = op.args_addr;
		}
	}
	d.async = env.async_queue;
	m_r->dispatch(m_submit_id, *env.regs, d);
	C().Add(Ctr::Dispatches);
	Outcome o; AfterDraw(true, env, o);
}

void Back::EndOfPipe(const EndOfPipeOp& op, const Env& env) {
	C().Add(Ctr::Eop);
	const EopDecision d = DecodeEop(op, env.async_queue);
	if (!d.ok) { C().Add(Ctr::BadPackets); return; }
	if (d.kind == EopDecision::Kind::InterruptOnly) {
		EndOfPipeEffects(Keel::Front::EopVariant::Interrupt32, env.event_id, op.interrupt_context_id, 0);
		return;
	}
	if (d.kind == EopDecision::Kind::Gds) {
		if (m_r->drain_draws != nullptr) { C().Add(Ctr::DrainsDraws); m_r->drain_draws(); }
		std::vector<uint32_t> buf(d.gds_dwords);
		if (d.gds_dwords != 0 && m_r->read_gds != nullptr) m_r->read_gds(buf.data(), d.gds_offset, d.gds_dwords);
		if (m_r->barrier != nullptr) m_r->barrier(BarrierKind::GfxEop);
		if (op.dst != 0 && d.gds_dwords != 0) CpWrite(op.dst, buf.data(), uint64_t {d.gds_dwords} * 4u);
		if (d.interrupt) m_p->interrupt(env.event_id, op.interrupt_context_id);
		return;
	}
	const uint64_t value = d.clock && m_p->reference_clock != nullptr ? m_p->reference_clock() : op.value;
	LabelWrite w;
	w.dst = op.dst; w.value = d.bytes == 4 ? (value & 0xffffffffu) : value; w.bytes = d.bytes;
	w.tick = m_r->current_tick != nullptr ? m_r->current_tick() : 0; w.source = LabelSource::Eop;
	w.interrupt = d.interrupt; w.interrupt_context = op.interrupt_context_id; w.event_id = env.event_id; w.clock = d.clock;
	const bool deferred = m_d.labels->Write(*this, w);
	if (d.dropped) { // no barrier; the label carried the interrupt, or it is written now and the interrupt rides the tick
		if (!deferred) {
			CpWrite(w.dst, &w.value, w.bytes);
			EndOfPipeEffects(Keel::Front::EopVariant::Interrupt32, env.event_id, op.interrupt_context_id, 0);
		}
		return;
	}
	if (deferred) { // label (and its interrupt) are the port's; only the barrier remains: the non-interrupt variant of the plan
		EndOfPipeEffects(d.bytes == 4 ? (d.writeback ? Keel::Front::EopVariant::WriteBack32 : Keel::Front::EopVariant::Write32)
		                              : (d.writeback ? Keel::Front::EopVariant::WriteBack64 : Keel::Front::EopVariant::Write64),
		                 env.event_id, op.interrupt_context_id, 0);
		return;
	}
	CpWrite(w.dst, &w.value, w.bytes);
	EndOfPipeEffects(d.variant, env.event_id, op.interrupt_context_id, 0);
}

void Back::ReleaseMem(const ReleaseMemOp& op, const Env& env) {
	const ReleaseMemPlan p = DecodeReleaseMem(op);
	if (!p.ok) { C().Add(Ctr::BadPackets); return; }
	if (p.barrier && m_r->barrier != nullptr) m_r->barrier(BarrierKind::ComputeRelease);
	auto flush = [&] { if (m_flush.OnEop()) MaybeFlush(FlushCause::Other, false); C().Add(Ctr::FlushRequests); };
	switch (p.form) {
		case ReleaseMemPlan::Form::InterruptOnly:
			if (p.interrupt_selector == 1 || p.interrupt_selector == 2 || p.interrupt_selector == 4) {
				EndOfPipeEffects(Keel::Front::EopVariant::Interrupt32, env.event_id, p.context, 0);
			}
			if (p.flush_after) flush();
			return;
		case ReleaseMemPlan::Form::DroppedLabel: {
			LabelWrite w;
			w.dst = p.dst; w.bytes = p.data_sel == 1 ? 4u : 8u; w.clock = p.data_sel == 3;
			w.value = w.clock && m_p->reference_clock != nullptr ? m_p->reference_clock() : (w.bytes == 4 ? (p.value & 0xffffffffu) : p.value);
			w.tick = m_r->current_tick != nullptr ? m_r->current_tick() : 0; w.interrupt = true;
			w.interrupt_context = p.context; w.event_id = env.event_id;
			if (!m_d.labels->Write(*this, w)) {
				CpWrite(w.dst, &w.value, w.bytes);
				EndOfPipeEffects(Keel::Front::EopVariant::Interrupt32, env.event_id, p.context, 0);
			}
			flush();
			return;
		}
		case ReleaseMemPlan::Form::EndOfPipe:
			EndOfPipe(p.eop, env);
			if (p.flush_after) flush();
			return;
	}
}

void Back::EventWrite(const EventWriteOp& op, const Env&) {
	C().Add(Ctr::Events);
	const bool valid_cache_index = op.event_index == 0 || op.event_index == 7;
	auto barrier = [&](BarrierKind k) { if (m_r->barrier != nullptr) m_r->barrier(k); };
	switch (op.event_type) {
		case 0x07: barrier(BarrierKind::CsPartialFlush); break;
		case 0x0f: case 0x10: barrier(BarrierKind::PsPartialFlush); break;
		case 0x16: case 0x31: case 0x2a: case 0x2c: case 0x2e:
			if (!valid_cache_index) { C().Add(Ctr::BadPackets); break; }
			barrier(BarrierKind::AcquireMem); break; // (noted only), psm_seam_sync.mm GuestBarrierKind::CbDb/MetaWriteback
		case 0x0d: case 0x0e: case 0x12: case 0x17: case 0x18: case 0x19: case 0x1a: case 0x1b: case 0x38: case 0x3a: break; // ignored as Kyty does
		case 0x39: { // occlusion counter dump: the always-visible publication of Kyty's performance mode (or psm's ordered answer).
			if (op.event_index != 1 || op.address == 0 || (op.address & 7u) != 0) { C().Add(Ctr::BadPackets); break; }
			constexpr uint64_t ready = 1ull << 63u;
			const uint64_t value = ready | m_synthetic_occlusion;
			m_synthetic_occlusion = (m_synthetic_occlusion + 1u) & (ready - 1u);
			// KEEL_CP_QUERY_ORDER: the renderer takes the answer onto the GPU timeline (psm: ordered after a recorded write of that
			// memory, batched, written before anything may read it); taken: the CP writes nothing (Kyty ExecEventWrite under psm).
			if (m_o.query_order && m_r->query_result != nullptr && m_r->query_result(op.address, value)) { C().Add(Ctr::QueryResults); break; }
			// The PS5 layout holds one interleaved begin/end pair per DB (16): the answer goes into every DB's slot, 16 bytes apart, as
			// Kyty's ExecEventWrite writes it (a single 8-byte write left 15 DBs at the clear's zeros: "not visible", conformance
			// query_answers_alone). The bytes between the slots (the other counter of each pair) are left alone.
			for (uint32_t db = 0; db < 16u; db++) CpWrite(op.address + uint64_t {db} * 16u, &value, sizeof(value));
			break;
		}
		default: break; // unknown event types are counted by Events, not fatal (design 4.1)
	}
}

// KEEL_CP_QUERY_ORDER: a WRITE_DATA that is not "one address" may be the game's clear of an occlusion-query block; the renderer
// queues it with its batched answers (psm Sync::QueueQueryClear: zeros over memory it has answered queries in) and Back::WriteData
// then finds it taken (take_query_clear). Only packets WriteData would execute are offered.
bool Back::QueueQueryClear(const WriteDataOp& op, const uint32_t* src) {
	if (m_r->queue_query_clear == nullptr || src == nullptr || op.dw_num == 0) return false;
	const uint32_t dst_sel = ((op.write_control >> 30u) & 1u) | ((op.write_control >> 7u) & 0x1eu);
	const bool     one     = ((op.write_control >> 16u) & 1u) != 0;
	if (one || !(dst_sel == 0 || dst_sel == 2 || dst_sel == 4 || dst_sel == 5 || dst_sel == 6)) return false;
	if (!m_r->queue_query_clear(op.dst, src, uint64_t {op.dw_num} * 4u)) return false;
	C().Add(Ctr::QueryClears);
	return true;
}

void Back::WriteData(const WriteDataOp& op, const uint32_t* src) {
	const uint32_t dst_sel = ((op.write_control >> 30u) & 1u) | ((op.write_control >> 7u) & 0x1eu);
	const bool     one = ((op.write_control >> 16u) & 1u) != 0;
	if (!(dst_sel == 0 || dst_sel == 2 || dst_sel == 4 || dst_sel == 5 || dst_sel == 6)) { C().Add(Ctr::BadPackets); return; }
	if (op.dw_num == 0 || src == nullptr) return;
	C().Add(Ctr::WriteData);
	const uint32_t* data = one ? src + (op.dw_num - 1u) : src;
	const uint64_t  bytes = one ? 4u : uint64_t {op.dw_num} * 4u;
	if (!one && m_r->take_query_clear != nullptr && m_r->take_query_clear(op.dst, bytes)) return;
	bool gpu = true;
	if (m_o.stream_labels && (bytes == 4 || bytes == 8)) { // a label word: the policy first (psm_seam_sync TryWriteDataGpu)
		const LabelsPort::Word w = m_d.labels->WriteWord(*this, op.dst, data, static_cast<uint32_t>(bytes));
		if (w == LabelsPort::Word::Done) { m_d.labels->NoteTimelineWrite(op.dst, data, bytes); return; }
		gpu = w == LabelsPort::Word::Gpu;
	}
	if (gpu && m_r->write_data != nullptr && m_r->write_data(op.dst, data, bytes)) { m_d.labels->DropCpVisible(op.dst, bytes); m_d.labels->NoteTimelineWrite(op.dst, data, bytes); return; }
	C().Add(Ctr::WriteDataCpu);
	if (bytes <= 8 && m_d.labels->PendingOverlaps(op.dst, bytes)) {
		LabelWrite w;
		w.dst = op.dst; w.bytes = static_cast<uint32_t>(bytes); w.source = LabelSource::WriteData;
		std::memcpy(&w.value, data, bytes);
		w.tick = m_r->current_tick != nullptr ? m_r->current_tick() : 0;
		if (m_d.labels->Write(*this, w)) return;
	}
	CpWrite(op.dst, data, bytes); // repeated writes to one address end with the last dword
}

void Back::ReferenceClock(const ReferenceClockOp& op) {
	if (op.dst == 0 || (op.num_bytes != 4 && op.num_bytes != 8) || (op.dst & (op.num_bytes - 1u)) != 0) { C().Add(Ctr::BadPackets); return; }
	const uint64_t v = m_p->reference_clock != nullptr ? m_p->reference_clock() : 0;
	CpWrite(op.dst, &v, op.num_bytes);
}

void Back::DmaData(const DmaDataOp& op) {
	if (op.num_bytes == 0) return;
	if (op.engine > 1 || op.dst_cache_policy > 3 || op.src_cache_policy > 3 || op.wait_for_previous > 1 || op.write_confirm > 1 || op.block_engine > 1) { C().Add(Ctr::BadPackets); return; }
	if (static_cast<uint32_t>(op.dst) == 0x3022cu) return;
	C().Add(Ctr::Dma);
	auto gds = [](uint8_t sel, bool& is) { if (sel == 0 || sel == 3) { is = false; return true; } if (sel == 1) { is = true; return true; } return false; };
	if (op.dst_sel == 2) { if (op.src_sel != 3) C().Add(Ctr::BadPackets); return; }
	bool dst_gds = false, src_gds = false;
	if (!gds(op.dst_sel, dst_gds)) { C().Add(Ctr::BadPackets); return; }
	if (op.src_sel == 2) {
		const uint32_t value = static_cast<uint32_t>(op.src & 0xffffffffu);
		if (!dst_gds && m_o.stream_labels && op.num_bytes <= 8 && m_d.labels->Fill(*this, op.dst, op.num_bytes, value)) return; // a label word
		if (m_r->fill) m_r->fill(op.dst, op.num_bytes, value, dst_gds);
		return;
	}
	if (!gds(op.src_sel, src_gds) || (src_gds && dst_gds)) { C().Add(Ctr::BadPackets); return; }
	if (m_r->copy) m_r->copy(op.dst, op.src, op.num_bytes, dst_gds, src_gds);
}

Outcome Back::Execute(const OpView& v, const Env& env) {
	const OpKind k = v.Kind();
	stats::Scope scope(stats::RegionOf(k));
	stats::Global().NoteOp(k);
	if (m_o.ask_cache) {
		// Even a passing wait can be the first op after resuming another queue.
		if (v.header->queue != m_ask_queue || env.async_queue != m_ask_async || env.event_id != m_event_id ||
		    env.other_queue_runnable != m_ask_other_runnable) {
			m_ask_cache.valid = false;
			m_ask_queue = v.header->queue;
			m_ask_async = env.async_queue;
			m_ask_other_runnable = env.other_queue_runnable;
		}
		if (OpInvalidatesAskCache(k)) ++m_ask_op_seq;
	}
	m_event_id = env.event_id;
	m_cur_kind = k;
	struct CurKind { OpKind& k; ~CurKind() { k = OpKind::Count; } } cur_kind {m_cur_kind};
	uint32_t fence = DrawPacketFence(k);
	bool     indirect_kept = false;
	if (m_o.query_order && k == OpKind::WriteData && QueueQueryClear(v.As<WriteDataOp>(), reinterpret_cast<const uint32_t*>(v.data)))
		fence = kDrawPacketKeeps; // a queued clear of query memory drains nothing (Kyty ExecuteOp: query_clear keeps)
	if (m_o.draw_stage && m_o.queue_indirect && (k == OpKind::DrawIndirect || k == OpKind::DrawIndirectMulti) &&
	    IndirectOpCanKeepFence(k, v.As<DrawIndirectOp>(), env.regs != nullptr, m_r->draw_indirect != nullptr)) {
		fence         = kDrawPacketKeeps;
		indirect_kept = true;
		C().Add(Ctr::IndirectFenceKept);
	}
	if (m_o.draw_stage && m_r->draw_packet != nullptr) {
		if (fence == kDrawPacketKeeps) m_r->draw_packet(fence);
		else { stats::Timed t(stats::Tm::Fence); m_r->draw_packet(fence); }
	}
	Outcome out;
	switch (k) {
		case OpKind::DrawIndex: return DrawIndex(v, env);
		case OpKind::DrawAuto: return DrawAuto(v, env);
		case OpKind::DrawIndirect: DrawIndirect(v, env, false, indirect_kept); break;
		case OpKind::DrawIndirectMulti: DrawIndirect(v, env, true, indirect_kept); break;
		case OpKind::DispatchDirect: case OpKind::DispatchIndirect: Dispatch(v, env); break;
		case OpKind::EndOfPipe: EndOfPipe(v.As<EndOfPipeOp>(), env); break;
		case OpKind::ReleaseMem: ReleaseMem(v.As<ReleaseMemOp>(), env); break;
		case OpKind::EventWrite: EventWrite(v.As<EventWriteOp>(), env); break;
		case OpKind::WriteData: WriteData(v.As<WriteDataOp>(), reinterpret_cast<const uint32_t*>(v.data)); break;
		case OpKind::ReferenceClock: ReferenceClock(v.As<ReferenceClockOp>()); break;
		case OpKind::DmaData: DmaData(v.As<DmaDataOp>()); break;
		case OpKind::DumpConstRam: {
			const auto& op = v.As<DumpConstRamOp>();
			if (op.dst != 0 && op.dw_num != 0 && v.data != nullptr) CpWrite(op.dst, v.data, uint64_t {op.dw_num} * 4u);
			break;
		}
		case OpKind::Flip: C().Add(Ctr::Flips); m_d.flips->Flip(*this, v.As<FlipOp>()); break;
		case OpKind::WaitRegMem: {
			out.result = m_d.waits->WaitRegMem(*this, v.As<WaitRegMemOp>());
			C().Add(out.result.suspended ? Ctr::WaitsReg : Ctr::WaitsPassed);
			break;
		}
		case OpKind::WaitFlipDone: {
			out.result = m_d.flips->WaitFlipDone(*this, v.As<WaitFlipDoneOp>());
			C().Add(out.result.suspended ? Ctr::WaitsFlip : Ctr::WaitsPassed);
			break;
		}
		case OpKind::Predication: C().Add(Ctr::Predication); out.result = m_d.waits->Predication(*this, v.As<PredicationOp>()); break;
		case OpKind::CondExec: C().Add(Ctr::CondExec); out.result = m_d.waits->CondExec(*this, v.As<CondExecOp>()); break;
		case OpKind::Branch: C().Add(Ctr::Branch); out.result = m_d.waits->Branch(*this, v.As<BranchOp>()); break;
		case OpKind::LodStats: C().Add(Ctr::LodStats); LodStats(v.As<LodStatsOp>()); break;
		case OpKind::MemSemaphore: { // async compute: signal sets (write) or bumps the counter; wait suspends while it is zero, else takes one
			const auto& m = v.As<MemSemaphoreOp>();
			uint32_t c = ReadGuestForCp<uint32_t>(m.counter_addr);
			if (m.signal != 0) { c = m.write != 0 ? 1u : c + 1u; CpWrite(m.counter_addr, &c, sizeof(c)); }
			else if (c == 0) out.result.suspended = true;
			else { c--; CpWrite(m.counter_addr, &c, sizeof(c)); }
			break;
		}
		case OpKind::BundleCompact: BundleCompact(v.As<BundleCompactOp>()); break;
		case OpKind::ReadCheck: case OpKind::StreamBegin: case OpKind::StreamEnd: case OpKind::LockstepRead: case OpKind::Count: break;
	}
	return out;
}

} // namespace Keel::Cp::back
