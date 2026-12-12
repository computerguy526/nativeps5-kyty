// SPDX-License-Identifier: GPL-2.0-only
// keel_cp front: the register state machine (design 2, 4). Step() is Kyty's reference front (CommandProcessor::ProcessPacket in
// FrontMode::Reference) over decode's Classify; the front methods below are the ones graphicsRun.cpp gives the handlers
// (DrawIndex, DispatchDirect, WaitRegMem ...), each reduced to "update the front state, emit one op". Nothing here touches a
// renderer, a wait or a thread. Handlers: front_handlers.cpp (pm4Handlers.cpp), tables: front_dispatch.cpp (pm4Dispatch.cpp).
#define XXH_INLINE_ALL
#include "xxhash.h"

#include "keel/cp/front.h"
#include "keel/cp/front_compat.h"
#include "keel/cp/front_dispatch.h"

#include <array>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstring>

#include "keel/agc/internal.h"

namespace Keel::Cp {

// ---- services of the ported handlers (front_compat.h) ----
static thread_local const uint32_t* g_last_packet = nullptr;
[[noreturn]] void FrontFatal(const char* file, int line, const char* what) {
	if (g_last_packet != nullptr)
		std::fprintf(stderr, "[keel-cp front] packet %08x %08x %08x %08x %08x\n", g_last_packet[0], g_last_packet[1], g_last_packet[2], g_last_packet[3], g_last_packet[4]);
	std::fprintf(stderr, "[keel-cp front] fatal: %s (%s:%d)\n", what, file, line);
	std::abort();
}
void FrontLog(const char* fmt, ...) {
	if (std::getenv("KEEL_CP_FRONT_LOG") == nullptr) return;
	va_list args;
	va_start(args, fmt);
	std::vfprintf(stderr, fmt, args);
	va_end(args);
}
uint64_t& FrontGuestBias() noexcept {
	static uint64_t bias = 0;
	return bias;
}
// A copy of keel/agc AgcIsInternalDataPacket (keel_cp must not link keel_agc): the AGC driver's own markers inside SET_UCONFIG_REG.
bool FrontIsInternalDataPacket(uint32_t cmd_id, const uint32_t* payload) {
	using namespace Keel::Agc;
	if (payload == nullptr || ((cmd_id >> 8u) & 0xffu) != Libs::Graphics::Pm4::IT_SET_UCONFIG_REG || KEEL_PM4_R(cmd_id) != 1u ||
	    payload[0] != AGC_INTERNAL_DATA_REGISTER) {
		return false;
	}
	const auto size_dw = KEEL_PM4_LEN(cmd_id);
	if (size_dw == AGC_WAIT_USER_DATA_BEGIN_DW) {
		const auto tag = payload[1] & 0xffff0000u;
		return tag == AGC_WAIT_USER_DATA_BEGIN_32_TAG || tag == AGC_WAIT_USER_DATA_BEGIN_64_TAG ||
		       tag == AGC_MEM_SEMAPHORE_SIGNAL_BEGIN_TAG || tag == AGC_MEM_SEMAPHORE_WAIT_BEGIN_TAG;
	}
	return size_dw == AGC_INTERNAL_DATA_PACKET_SIZE_DW &&
	       (payload[1] == AGC_WAIT_USER_DATA_END_TAG || payload[1] == AGC_MEM_SEMAPHORE_END_TAG ||
	        payload[1] == AGC_DRAW_INDIRECT_MULTI_BEGIN_TAG || payload[1] == AGC_DRAW_INDIRECT_MULTI_END_TAG);
}

// ---- register groups (regs_groups.inc) ----
namespace {
struct GroupTables {
	std::array<uint8_t, Libs::Graphics::Pm4::CX_NUM> cx {};
	std::array<uint8_t, Libs::Graphics::Pm4::SH_NUM> sh {};
	std::array<uint8_t, Libs::Graphics::Pm4::UC_NUM> uc {};
};
constexpr GroupTables MakeGroupTables() {
	GroupTables t;
	t.cx.fill(kGroupOther); t.sh.fill(kGroupOther); t.uc.fill(kGroupOther);
	auto put = [](auto& table, uint32_t first, uint32_t last, uint32_t group) {
		for (uint32_t i = first; i <= last && i < table.size(); i++) table[i] = static_cast<uint8_t>(group);
	};
#define KEEL_CP_RANGE(space, first, last, group) put(KEEL_CP_TBL_##space, first, last, kGroup##group);
#define KEEL_CP_TBL_CX t.cx
#define KEEL_CP_TBL_SH t.sh
#define KEEL_CP_TBL_UC t.uc
#include "keel/cp/regs_groups.inc"
#undef KEEL_CP_RANGE
	return t;
}
constexpr GroupTables kGroups = MakeGroupTables();
} // namespace

uint32_t RegisterGroup(Front::Space space, uint32_t offset) noexcept {
	switch (space) {
		case Front::Space::Cx: return offset < kGroups.cx.size() ? kGroups.cx[offset] : kGroupOther;
		case Front::Space::Sh: return offset < kGroups.sh.size() ? kGroups.sh[offset] : kGroupOther;
		case Front::Space::Uc: return offset < kGroups.uc.size() ? kGroups.uc[offset] : kGroupOther;
	}
	return kGroupOther;
}

void Front::MarkDirty(Space space, uint32_t first, uint32_t count) {
	uint64_t mask = 0;
	for (uint32_t i = 0; i < count; i++) mask |= uint64_t {1} << RegisterGroup(space, first + i);
	if (count == 0) mask = uint64_t {1} << RegisterGroup(space, first);
	s_.dirty |= mask;
}

// ---- construction, streams ----
Front::Front(OpSink& sink, GuestReader& reader, uint32_t queue, const FrontConfig& config)
    : sink_(sink), reader_(reader), cfg_(config), queue_(queue) {
	GraphicsInitJmpTables();
	GraphicsInitJmpTablesCxIndirect();
	GraphicsInitJmpTablesShIndirect();
	GraphicsInitJmpTablesUcIndirect();
}

void Front::BeginStream(Execution& e, std::span<const uint32_t> root) {
	e = Execution {};
	if (!root.empty()) e.stack.push_back({root, 0});
	s_.dirty = kAllGroups; // a submission start: the consumer has no basis for "unchanged"
	exec_ = &e;
}

bool Front::Run(Execution& e) {
	while (!e.Done()) {
		if (!Step(e)) return false;
	}
	return true;
}

static void CountPacket(Execution& e) {
	e.zero_retries = 0;
	e.packets++;
	e.made_progress = true;
}

bool Front::Step(Execution& e) {
	exec_ = &e;
	if (e.stack.empty()) return true;
	Cursor& cursor = e.stack.back();
	if (cursor.offset_dw > cursor.commands.size()) FrontFatal(__FILE__, __LINE__, "cursor past its buffer");
	if (cursor.offset_dw == cursor.commands.size()) {
		e.stack.pop_back();
		return true;
	}
	const auto remaining = cursor.commands.subspan(cursor.offset_dw);
	const uint32_t* const packet = remaining.data();
	auto verdict = decode::Classify(remaining);
	if (verdict.Bad() && packet[0] == 0 && e.zero_retries < cfg_.zero_header_retries) {
		// A zero header is memory the writer has not filled yet (a ring chunk, a buffer still being built): suspend, parse it again at
		// the next slice. Kyty exits on it (opcode 0); a stream that really holds zeros is abandoned after the retries below.
		e.zero_retries++;
		e.suspended = true;
		return false;
	}
	if (verdict.Bad()) {
		// Design 4.6: settle, re-read that header once; still bad -> the policy abandons this buffer level (or stops).
		reader_.Settle(packet);
		std::atomic_thread_fence(std::memory_order_seq_cst);
		const auto reread = decode::Classify(cursor.commands.subspan(cursor.offset_dw));
		switch (BadPolicy().OnBad(verdict, reread)) {
			case decode::BadAction::Resume: return true; // parsed again with the new bytes at the next Step
			case decode::BadAction::Abandon:
				e.bad_packets++;
				e.stack.pop_back();
				e.suspended = false;
				return true;
			case decode::BadAction::Exit:
				e.bad_packets++;
				e.exit_requested = true;
				return false;
		}
		return false;
	}
	const uint32_t header = packet[0];
	if (verdict.kind != decode::Kind::Packet) { // type-2 filler or the one-word NOP reservation
		cursor.offset_dw++;
		CountPacket(e);
		return true;
	}
	const uint32_t packet_dw  = verdict.total_words;
	const uint32_t total_dw   = static_cast<uint32_t>(cursor.commands.size());
	const uint32_t remaining_dw = static_cast<uint32_t>(remaining.size());
	if ((header & 1u) != 0 && s_.predicate_skip) { // predicated packet skipped (SET_PREDICATION state)
		cursor.offset_dw += packet_dw;
		CountPacket(e);
		return true;
	}
	const auto handler = g_cp_op_func[(header >> 8u) & 0xffu];
	if (handler == nullptr) { // decode accepted the row, but this front has no handler: counted, packet skipped
		++unsupported_;
		cursor.offset_dw += packet_dw;
		CountPacket(e);
		return true;
	}
	e.suspended = false;
	g_last_packet = packet; // for the fatal message (the packet words after the header may run past the buffer: padded read only in the message)
	const uint32_t consumed = handler(*this, header & ~1u, packet + 1, remaining_dw, total_dw) + 1u;
	if (consumed > remaining_dw) FrontFatal(__FILE__, __LINE__, "handler consumed past the buffer");
	if (e.suspended) { // the packet runs again when the owner steps again; a choice made from a placeholder answer is dropped
		e.next_buffer = {};
		e.next_copy.reset();
		e.chain       = false;
		return false;
	}
	cursor.offset_dw += consumed;
	CountPacket(e);
	if (!e.next_buffer.empty()) {
		// Chains and taken branches reuse the fetcher; only calls retain a return cursor.
		if (e.chain) {
			cursor = Cursor {e.next_buffer, 0, std::move(e.next_copy)};
		} else {
			e.stack.push_back({e.next_buffer, 0, std::move(e.next_copy)});
		}
		e.next_buffer = {};
		e.next_copy.reset();
	}
	return true;
}

void Front::ProcessIndirectBuffer(std::span<const uint32_t> commands, bool chain) {
	if (!exec_->next_buffer.empty()) FrontFatal(__FILE__, __LINE__, "two buffer switches in one packet");
	exec_->next_buffer = commands;
	exec_->chain       = chain;
}

void Front::CallIndirect(uint64_t guest_addr, uint32_t num_dw, bool chain) {
	const auto* host = HostPtr(reinterpret_cast<const uint32_t*>(guest_addr));
	const uint64_t bytes = uint64_t {num_dw} * sizeof(uint32_t);
	if (cfg_.callee_copy && reader_.GpuOwes(guest_addr, bytes)) {
		// Commands a shader (or a DMA on the GPU timeline) wrote earlier in this stream: the words in memory are not the ones the
		// GPU will have written by the time this packet executes. Read them in order (settles that GPU work), parse the copy
		// (Kyty CheckCommandBytes / LockstepRead; conformance cpseq_commands_a_shader_wrote).
		auto copy = std::make_shared<std::vector<uint32_t>>(num_dw);
		if (reader_.Read(guest_addr, bytes, copy->data())) {
			++callee_copies_;
			// Diagnostic: the 1st, 2nd, 4th, ... copy of the process (address, words) on stderr.
			static std::atomic<uint64_t> s_copies {0};
			const uint64_t n = s_copies.fetch_add(1, std::memory_order_relaxed) + 1u;
			if ((n & (n - 1u)) == 0) std::fprintf(stderr, "[keel-cp] callee copy #%llu: 0x%llx %u words (the GPU owed it)\n",
			                                      static_cast<unsigned long long>(n), static_cast<unsigned long long>(guest_addr), num_dw);
			ProcessIndirectBuffer({copy->data(), num_dw}, chain);
			exec_->next_copy = std::move(copy);
			return;
		}
	}
	ProcessIndirectBuffer({host, num_dw}, chain);
}

// ---- op emission ----
Result Front::Submit(OpKind kind, const void* payload, const void* data, uint32_t data_size) {
	if (IsLockstep(kind) && answered_) { // the packet parsed again after its op was executed
		if (answer_kind_ != kind) FrontFatal(__FILE__, __LINE__, "answer for another op kind");
		answered_ = false;
		return {false, answer_value_};
	}
	OpHeader h;
	h.flags     = pending_flags_;
	pending_flags_ = 0;
	h.kind      = kind;
	h.data_size = data_size;
	h.packet    = exec_ != nullptr ? exec_->packets : 0;
	h.queue     = queue_;
	if (kind == OpKind::DrawIndex || kind == OpKind::DrawAuto || kind == OpKind::DrawIndirect || kind == OpKind::DrawIndirectMulti ||
	    kind == OpKind::DispatchDirect || kind == OpKind::DispatchIndirect) {
		// The register state at this op is the sink's snapshot (it copies State() inside Emit); the mask is what changed since
		// the previous snapshot. A skipped op (no Emit) leaves the accumulator alone.
		h.flags = static_cast<uint16_t>(h.flags | FlagHasSnapshot);
		h.dirty = s_.dirty;
		s_.dirty = 0;
		s_.serial++;
	}
	sink_.Emit(h, payload, data);
	return {IsLockstep(kind), 0};
}

// ---- state-only front methods ----
void Front::Reset() {
	s_.sh.Reset();
	s_.ucfg.Reset();
	s_.ctx.Reset();
	s_.saved_ctx.Reset();
	s_.context_state_pushed = false;
	s_.index_type_and_size  = 0;
	s_.index_buffer_size    = 0;
	s_.user_data_marker     = Libs::Graphics::HW::UserSgprType::Unknown;
	// The indirect-args bases persist across a reset like the index base (SET_BASE is CP state that lives until the next
	// SET_BASE; rc65 died on a base set in an earlier command buffer).
	std::memset(s_.const_ram, 0, sizeof(s_.const_ram));
	s_.dirty = kAllGroups;
}

void Front::ApplyContextStateOperation(ContextStateOperation operation) {
	switch (operation) {
		case ContextStateOperation::Clear: s_.ctx.Reset(); break;
		case ContextStateOperation::Push:
			EXIT_IF(s_.context_state_pushed);
			s_.saved_ctx            = s_.ctx;
			s_.context_state_pushed = true;
			break;
		case ContextStateOperation::Pop:
			EXIT_IF(!s_.context_state_pushed);
			s_.ctx                  = s_.saved_ctx;
			s_.saved_ctx            = {};
			s_.context_state_pushed = false;
			break;
		case ContextStateOperation::PushClear:
			EXIT_IF(s_.context_state_pushed);
			s_.saved_ctx            = s_.ctx;
			s_.context_state_pushed = true;
			s_.ctx.Reset();
			break;
		default: FrontFatal(__FILE__, __LINE__, "unknown context state operation");
	}
	s_.dirty = kAllGroups;
	// KYTY_CONTEXT_CLEAR_DEFAULTS: a clear loads the register defaults, not zeros (registers the front does not model are skipped).
	if ((operation == ContextStateOperation::Clear || operation == ContextStateOperation::PushClear) && !cfg_.context_clear_defaults.empty()) {
		for (const auto& [offset, value] : cfg_.context_clear_defaults) {
			if (offset < Libs::Graphics::Pm4::CX_NUM && g_hw_ctx_indirect_func[offset] != nullptr) g_hw_ctx_indirect_func[offset](*this, offset, value);
		}
	}
}

void Front::NoteIndirectDispatchSkipped(uint32_t) { s_.indirect.skipped_dispatches++; }

void Front::SetNumInstances(uint32_t n) {
	if (n == 0) n = 1;
	// Front state; the back applies it with the next indirect draw (num_instances / instances_known).
	s_.num_instances   = n;
	s_.instances_known = true;
}

void Front::ResetDeCe() { s_.de_count = 0; s_.ce_count = 0; s_.ce_complete = false; }
void Front::WaitCe() {
	if (s_.ce_count <= s_.de_count && !s_.ce_complete) SuspendPm4();
}
void Front::WaitDeDiff(uint32_t diff) {
	EXIT_IF(s_.de_count > s_.ce_count);
	if (s_.ce_count - s_.de_count >= diff) SuspendPm4();
}
void Front::WaitForRewind(bool valid) {
	if (!valid) SuspendPm4();
}
void Front::WriteConstRam(uint32_t offset, const uint32_t* src, uint32_t dw_num) {
	std::memcpy(s_.const_ram + offset / 4, src, static_cast<size_t>(dw_num) * 4);
}
// MEM_SEMAPHORE (async compute): signal sets / bumps the counter, wait suspends while it is zero. As Kyty's Direct front (compute
// queues only; Kyty exits on any other front), the back executes it in order as a lockstep op.
void Front::MemSemaphore(uint64_t* counter, bool signal, bool write) {
	if (queue_ < 0x20u) { ++unsupported_; return; }
	EXIT_IF(counter == nullptr);
	MemSemaphoreOp op;
	op.counter_addr = reinterpret_cast<uint64_t>(counter); op.signal = signal ? 1u : 0u; op.write = write ? 1u : 0u;
	if (Submit(OpKind::MemSemaphore, &op).suspended) SuspendPm4();
}

// ---- op-emitting front methods ----
void Front::DrawIndex(const DrawIndexArgs& args) {
	DrawIndexOp op;
	uint16_t    flags = 0;
	op.index_addr                 = reinterpret_cast<uint64_t>(args.index_addr);
	op.index_count                = args.index_count;
	op.instance_count             = args.instance_count;
	op.index_type_and_size        = s_.index_type_and_size;
	op.base_vertex                = args.base_vertex;
	op.first_instance             = args.first_instance;
	op.render_target_slice_offset = args.render_target_slice_offset;
	op.offset_source              = static_cast<uint32_t>(args.offset_source);
	if (args.instance_count == 0) {
		if (s_.instances_known) op.instance_count = s_.num_instances;
		else flags |= FlagInheritInstances;
	}
	pending_flags_ = flags;
	(void)Submit(OpKind::DrawIndex, &op);
}

void Front::DrawIndexOffset(uint32_t index_offset, uint32_t index_count) {
	uint64_t index_size = 0;
	switch (s_.index_type_and_size) {
		case 0: index_size = 2; break;
		case 1: index_size = 4; break;
		case 2: index_size = 1; break;
		default: FrontFatal(__FILE__, __LINE__, "unknown index_type_and_size");
	}
	DrawIndexArgs args;
	args.index_count = index_count;
	args.index_addr  = reinterpret_cast<const void*>(s_.index_base_addr + static_cast<uint64_t>(index_offset) * index_size);
	DrawIndex(args);
}

void Front::DrawIndexAuto(const DrawAutoArgs& args) {
	DrawAutoOp op;
	uint16_t   flags = 0;
	op.vertex_count               = args.vertex_count;
	op.instance_count             = args.instance_count;
	op.first_vertex               = args.first_vertex;
	op.first_instance             = args.first_instance;
	op.offset_source              = static_cast<uint32_t>(args.offset_source);
	op.render_target_slice_offset = args.render_target_slice_offset;
	if (args.instance_count == 0) {
		if (s_.instances_known) op.instance_count = s_.num_instances;
		else flags |= FlagInheritInstances;
	}
	pending_flags_ = flags;
	(void)Submit(OpKind::DrawAuto, &op);
}

bool Front::IndirectDrawOp(uint32_t data_offset, uint32_t draw_initiator, bool indexed, DrawIndirectOp& op) {
	const auto verdict = IndirectBase::ClassifyDraw(s_.draw_indirect_args_base_addr, draw_initiator, indexed);
	if (verdict != IndirectBase::DrawVerdict::Draw) { // no usable base (null page) or an initiator that is not this record kind
		s_.indirect.skipped_draws++;
		return false;
	}
	op.args_base           = s_.draw_indirect_args_base_addr;
	op.index_base_addr     = s_.index_base_addr;
	op.index_buffer_size   = s_.index_buffer_size;
	op.index_type_and_size = s_.index_type_and_size;
	op.data_offset         = data_offset;
	op.draw_initiator      = draw_initiator;
	op.flags               = indexed ? IndirectFlagIndexed : 0u;
	if (s_.instances_known) {
		// The back's count still predates the last SET_NUM_INSTANCES: apply it first.
		op.flags |= IndirectFlagSetInstances;
		op.num_instances = s_.num_instances;
	}
	// From here on the count is back state (read from the arguments, maybe GPU data).
	s_.instances_known = false;
	return true;
}

void Front::DrawIndirect(uint32_t data_offset, IndirectDrawRegisters, uint32_t draw_initiator, bool indexed, uint32_t records) {
	DrawIndirectOp op;
	if (!IndirectDrawOp(data_offset, draw_initiator, indexed, op)) return;
	if (records > 1) { // KYTY_INDIRECT_RUNS: the run's records
		op.max_count_or_count = records;
		op.stride             = static_cast<uint32_t>(indexed ? 20u : 16u);
	}
	pending_flags_ = 0;
	(void)Submit(OpKind::DrawIndirect, &op);
}

void Front::DrawIndirectMulti(uint32_t data_offset, uint32_t max_count_or_count, const volatile uint32_t* count_addr, uint32_t stride_in_bytes,
                              IndirectDrawRegisters, uint32_t draw_initiator, bool indexed, int32_t draw_index_sgpr) {
	DrawIndirectOp op;
	if (!IndirectDrawOp(data_offset, draw_initiator, indexed, op)) return;
	op.count_addr         = reinterpret_cast<uint64_t>(count_addr);
	op.max_count_or_count = max_count_or_count;
	op.stride             = stride_in_bytes;
	if (draw_index_sgpr >= 0 && cfg_.indirect_draw_index) op.draw_index_sgpr = static_cast<uint32_t>(draw_index_sgpr) + 1u;
	pending_flags_ = 0;
	(void)Submit(OpKind::DrawIndirectMulti, &op);
}

void Front::DispatchDirect(uint32_t x, uint32_t y, uint32_t z, uint32_t mode) {
	// The wave size is register state: the front sets it, the op's execution reads it.
	s_.sh.SetCsWaveSize(Libs::Graphics::Pm4::ComputeWaveSize(mode));
	MarkGroups(uint64_t {1} << kGroupPgmCs);
	if (cfg_.is_bundle_kernel != nullptr && cfg_.is_bundle_kernel(s_.sh.GetCs().cs_regs.data_addr)) {
		BundleCompactOp bundle;
		std::memcpy(bundle.user_data, s_.sh.GetCs().cs_user_sgpr.value, sizeof(bundle.user_data));
		(void)Submit(OpKind::BundleCompact, &bundle);
		return;
	}
	DispatchDirectOp op;
	op.x = x; op.y = y; op.z = z; op.mode = mode;
	pending_flags_ = 0;
	(void)Submit(OpKind::DispatchDirect, &op);
}

void Front::DispatchIndirect(uint64_t args_addr, uint32_t mode) {
	if (args_addr == 0 || (args_addr & 3u) != 0) FrontFatal(__FILE__, __LINE__, "indirect dispatch args address");
	s_.sh.SetCsWaveSize(Libs::Graphics::Pm4::ComputeWaveSize(mode));
	MarkGroups(uint64_t {1} << kGroupPgmCs);
	DispatchIndirectOp op;
	op.args_addr = args_addr;
	op.mode      = mode;
	pending_flags_ = 0;
	(void)Submit(OpKind::DispatchIndirect, &op);
}

void Front::GetLodStats(const uint32_t* body) {
	LodStatsOp op;
	std::memcpy(op.body, body, sizeof(op.body));
	(void)Submit(OpKind::LodStats, &op);
}

template <typename T>
void Front::WriteAtEndOfPipe(uint32_t cache_policy, uint32_t event_write_dest, uint32_t eop_event_type, uint32_t cache_action, uint32_t event_index,
                             uint32_t event_write_source, void* dst, T value, uint32_t interrupt_selector, uint32_t interrupt_context_id) {
	EndOfPipeOp op;
	op.dst = reinterpret_cast<uint64_t>(dst);
	op.value = static_cast<uint64_t>(value);
	op.cache_policy = cache_policy; op.event_write_dest = event_write_dest; op.eop_event_type = eop_event_type;
	op.cache_action = cache_action; op.event_index = event_index; op.event_write_source = event_write_source;
	op.interrupt_selector = interrupt_selector; op.interrupt_context_id = interrupt_context_id; op.size = sizeof(T);
	(void)Submit(OpKind::EndOfPipe, &op);
}
void Front::WriteAtEndOfPipe32(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f, void* dst, uint32_t value, uint32_t g, uint32_t h) {
	WriteAtEndOfPipe<uint32_t>(a, b, c, d, e, f, dst, value, g, h);
}
void Front::WriteAtEndOfPipe64(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f, void* dst, uint64_t value, uint32_t g, uint32_t h) {
	WriteAtEndOfPipe<uint64_t>(a, b, c, d, e, f, dst, value, g, h);
}

void Front::ReleaseMem(const uint32_t* body) {
	ReleaseMemOp op;
	std::memcpy(op.body, body, 7 * sizeof(uint32_t));
	(void)Submit(OpKind::ReleaseMem, &op);
}

void Front::TriggerEvent(uint32_t event_type, uint32_t event_index, uint64_t event_address) {
	EventWriteOp op;
	op.address = event_address; op.event_type = event_type; op.event_index = event_index;
	(void)Submit(OpKind::EventWrite, &op);
}

static FlipOp MakeFlip(const FrontState::Flip& f, FlipVariant variant, void* dst, uint32_t value, uint32_t eop_event_type, uint32_t cache_action) {
	FlipOp op;
	op.flip_arg = f.flip_arg; op.dst = reinterpret_cast<uint64_t>(dst);
	op.handle = f.handle; op.index = f.index; op.flip_mode = f.flip_mode;
	op.variant = static_cast<uint32_t>(variant); op.value = value; op.eop_event_type = eop_event_type; op.cache_action = cache_action;
	return op;
}
void Front::Flip() { const auto op = MakeFlip(s_.flip, FlipVariant::Plain, nullptr, 0, 0, 0); (void)Submit(OpKind::Flip, &op); }
void Front::Flip(void* dst, uint32_t value) { const auto op = MakeFlip(s_.flip, FlipVariant::Label, dst, value, 0, 0); (void)Submit(OpKind::Flip, &op); }
void Front::FlipWithInterrupt(uint32_t eop_event_type, uint32_t cache_action, void* dst, uint32_t value) {
	const auto op = MakeFlip(s_.flip, FlipVariant::LabelInterrupt, dst, value, eop_event_type, cache_action);
	(void)Submit(OpKind::Flip, &op);
}

void Front::DumpConstRam(uint32_t* dst, uint32_t offset, uint32_t dw_num) {
	DumpConstRamOp op;
	op.dst = reinterpret_cast<uint64_t>(dst); op.offset = offset; op.dw_num = dw_num;
	// The front's constant RAM travels with the op.
	(void)Submit(OpKind::DumpConstRam, &op, s_.const_ram + offset / 4, dw_num * static_cast<uint32_t>(sizeof(uint32_t)));
}

template <typename T>
void Front::WaitRegMem(uint32_t func, const T* addr, T ref, T mask, uint32_t poll, uint32_t wait_op) {
	EXIT_IF(addr == nullptr);
	if ((wait_op & ~1u) != 0) FrontFatal(__FILE__, __LINE__, "unsupported wait_reg_mem operation");
	WaitRegMemOp op;
	op.addr = reinterpret_cast<uint64_t>(addr); op.ref = static_cast<uint64_t>(ref); op.mask = static_cast<uint64_t>(mask);
	op.func = func; op.poll = poll; op.wait_op = wait_op; op.size = static_cast<uint32_t>(sizeof(T));
	if (Submit(OpKind::WaitRegMem, &op).suspended) SuspendPm4();
}
template void Front::WaitRegMem<uint32_t>(uint32_t, const uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t);
template void Front::WaitRegMem<uint64_t>(uint32_t, const uint64_t*, uint64_t, uint64_t, uint32_t, uint32_t);

void Front::WaitFlipDone(uint32_t handle, uint32_t index) {
	WaitFlipDoneOp op;
	op.video_out_handle = handle; op.display_buffer_index = index; op.flip_watermark = s_.flip_watermark;
	if (Submit(OpKind::WaitFlipDone, &op).suspended) SuspendPm4();
}

void Front::WriteData(uint32_t* dst, const uint32_t* src, uint32_t dw_num, uint32_t write_control) {
	WriteDataOp op;
	op.dst = reinterpret_cast<uint64_t>(dst); op.dw_num = dw_num; op.write_control = write_control;
	(void)Submit(OpKind::WriteData, &op, src, dw_num * static_cast<uint32_t>(sizeof(uint32_t)));
}

void Front::WriteReferenceClock(uint64_t dst_address, uint32_t num_bytes) {
	ReferenceClockOp op;
	op.dst = dst_address; op.num_bytes = num_bytes;
	(void)Submit(OpKind::ReferenceClock, &op);
}

void Front::DmaData(uint8_t engine, uint8_t dst_sel, uint8_t dst_cache_policy, uint64_t dst, uint8_t src_sel, uint8_t src_cache_policy, uint64_t src,
                    uint32_t num_bytes, uint8_t wait_for_previous, uint8_t write_confirm, uint8_t block_engine) {
	DmaDataOp op;
	op.dst = dst; op.src = src; op.num_bytes = num_bytes; op.engine = engine; op.dst_sel = dst_sel; op.dst_cache_policy = dst_cache_policy;
	op.src_sel = src_sel; op.src_cache_policy = src_cache_policy; op.wait_for_previous = wait_for_previous; op.write_confirm = write_confirm;
	op.block_engine = block_engine;
	(void)Submit(OpKind::DmaData, &op);
}

void Front::SetPredication(uint32_t condition, uint32_t op, uint32_t wait_op, const volatile void* address, uint32_t count_in_dwords) {
	if (op == 0x00) {
		s_.predicate_skip = false;
		return;
	}
	PredicationOp payload;
	payload.address = reinterpret_cast<uint64_t>(address); payload.condition = condition; payload.op = op; payload.wait_op = wait_op;
	payload.count_in_dwords = count_in_dwords;
	const auto result = Submit(OpKind::Predication, &payload);
	if (result.suspended) {
		SuspendPm4();
		return;
	}
	s_.predicate_skip = result.value != 0;
}

bool Front::CondExec(uint64_t address) {
	CondExecOp op;
	op.address = address;
	const auto result = Submit(OpKind::CondExec, &op);
	if (result.suspended) { // the condition arrives with the owner's answer
		SuspendPm4();
		return false;
	}
	return result.value != 0;
}

bool Front::Branch(uint64_t compare_addr, uint64_t mask, uint64_t reference, uint32_t function) {
	BranchOp op;
	op.compare_addr = compare_addr; op.mask = mask; op.reference = reference; op.function = function;
	const auto result = Submit(OpKind::Branch, &op);
	if (result.suspended) {
		SuspendPm4();
		return false;
	}
	return result.value != 0;
}

const uint32_t* Front::ReadRegisterPairs(uint64_t address, uint32_t num_regs) {
	pairs_.resize(static_cast<size_t>(num_regs) * 2u);
	const uint64_t bytes = static_cast<uint64_t>(pairs_.size()) * sizeof(uint32_t);
	if (!reader_.Read(address, bytes, pairs_.data())) std::memset(pairs_.data(), 0, bytes); // stopping
	if (cfg_.read_check) {
		ReadCheckOp op;
		op.address = address; op.size = bytes; op.hash = XXH3_64bits(pairs_.data(), bytes);
		(void)Submit(OpKind::ReadCheck, &op);
	}
	return pairs_.data();
}

} // namespace Keel::Cp
