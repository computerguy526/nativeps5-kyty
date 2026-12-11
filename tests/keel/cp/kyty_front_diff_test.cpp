// SPDX-License-Identifier: GPL-2.0-only
// M2 differential: keel_cp's front against Kyty's front, over random VALID PM4 streams (tests/keel/cp/gen, seed printed).
//
// The Kyty side is Kyty's OWN front code: the unmodified command_processor/pm4Handlers.cpp + pm4Dispatch.cpp (the packet handlers and
// register tables), a CommandProcessor in FrontMode::Reference (the mode KYTY_CP_SEQ_VERIFY uses: it captures its ops), and the
// CommandProcessor front methods of graphicsRun.cpp reproduced below for the reference path (graphicsRun.cpp itself drags in the
// whole renderer; this test links no Kyty object but those two files). Every op of one front must equal the other's (shadow's
// canonical tuple: kind, packet index, payload values, inline data), and the register files (HW:: objects, hashed field by field with
// shadow::HashRegs) must be equal at every draw/dispatch op and at the end of each stream. Lockstep ops are answered identically.
// Build: tests/keel/cp/build_kyty_front_diff.sh (b1). Usage: kyty_front_diff_test [streams] [first seed]
#define XXH_INLINE_ALL
#include "xxhash.h"
#include <unistd.h>
#include <fmt/color.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#define private public
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#undef private
#include "graphics/guest_gpu/command_processor/pm4Dispatch.h"
#include "graphics/guest_gpu/pm4.h"

#include "../check.h"
#include "front_test_util.h"
#include "gen.h"
#include "keel/cp/shadow.h"
#include "keel/diag.h"
namespace Keel::Cp { bool FrontIsInternalDataPacket(uint32_t cmd_id, const uint32_t* payload); }

namespace K = Libs::Graphics::CpSeq;
namespace KC = Keel::Cp;
namespace KS = Keel::Cp::shadow;
namespace gen = Keel::Cp::gen;
namespace HW = Libs::Graphics::HW;

__attribute__((constructor(101))) static void EarlyMark() { const char m[] = "early ctor\n"; (void)!write(2, m, sizeof m - 1); }
// ===== stubs of the Kyty services the two handler files reference (never active in reference mode) =============================
namespace Profiler::Detail {
std::atomic<int8_t> g_frames_only {0}, g_detailed {0}, g_shared_counters {0};
std::atomic<bool> g_zones {false};
constinit thread_local ThreadCounters* t_counters = nullptr;
ThreadCounters& AcquireThreadCounters() noexcept { static thread_local ThreadCounters c; t_counters = &c; return c; }
bool ReadFramesOnly() noexcept { return false; }
bool ReadDetailed() noexcept { return false; }
bool ReadSharedCounters() noexcept { return false; }
void CountFrameWorkShared(FrameWork) noexcept {}
} // namespace Profiler::Detail
namespace Common {
void DbgExitHandler(const char* f, int l, std::string_view m) { std::fprintf(stderr, "[kyty ref] EXIT %s:%d %.*s\n", f, l, (int)m.size(), m.data()); std::abort(); }
void DbgExitIfHandler(const char* c, const char* f, int l) { std::fprintf(stderr, "[kyty ref] EXIT_IF(%s) %s:%d\n", c, f, l); std::abort(); }
void DbgNotImplementedHandler(const char* c, const char* f, int l) { std::fprintf(stderr, "[kyty ref] not implemented (%s) %s:%d\n", c, f, l); std::abort(); }
} // namespace Common
namespace Guest { uint64_t g_bias = 0; }
namespace Libs::Graphics {
bool GuestSyncBarriersEnabled() { return false; }
namespace Gen5 {
const std::vector<std::pair<uint32_t, uint32_t>>& AgcContextClearDefaults() { static const std::vector<std::pair<uint32_t, uint32_t>> none; return none; }
bool AgcIsInternalDataPacket(uint32_t cmd_id, const uint32_t* payload) { return KC::FrontIsInternalDataPacket(cmd_id, payload); }
} // namespace Gen5
void GraphicsDbgDumpDcb(const char*, uint32_t, const uint32_t*) {}
void NoteCpWrite(uint64_t, uint64_t) {}
namespace PassCensus { bool Enabled() { return false; } bool LabelsEnabled() { return false; } void Marker(const void*, const char*) {} void Packet(const void*, bool) {} }
} // namespace Libs::Graphics
namespace Log {
bool IsSilent() { return true; }
void Write(fmt::text_style, std::string_view) {}
void WriteToConsoleAndLog(std::string_view) {}
}
namespace HangTrace { void ArmLodReportWatch(const void*, unsigned) {} void DisarmLodReportWatch() {} void RecordLodStats(const void*, unsigned, unsigned) {} }
namespace Profiler { bool LoadingEnabled() { return false; } void CountLoadingEvent(LoadingEvent, unsigned long long) {} }
namespace Libs::Graphics::StreamCopyDefer { void NoteGpuOnlyWrite(unsigned long long, unsigned long long) {} }
// keel/diag.h services the shadow tap's static initialiser reaches (the tap is never active here: KEEL_CP != 2)
namespace Keel::Diag {
void Log(const std::string&) {}
namespace Shadow {
int ModeOf(const char*, const char* (*)(const char*)) { return 0; }
std::string Line(std::string_view, uint64_t, uint64_t) { return {}; }
void Tally::Mismatch(const std::string&) { m_mismatches.fetch_add(1, std::memory_order_relaxed); }
} // namespace Shadow
} // namespace Keel::Diag

// ===== the Kyty reference front (graphicsRun.cpp, reference path) ==============================================================
namespace Libs::Graphics {
namespace {
struct Cap { K::OpKind kind; uint64_t packet; std::vector<uint8_t> bytes; uint32_t payload_size, data_size; };
std::deque<Cap> g_captured;
bool g_has_answer = false; K::OpKind g_ans_kind = K::OpKind::Count; uint64_t g_ans_value = 0;
Pm4Execution* g_exec = nullptr;
std::vector<uint8_t> g_arena_unused;
} // namespace

CommandProcessor::CommandProcessor(RenderContext& renderer, int id) : m_renderer(renderer), m_interrupt_event_id(id), m_front_mode(FrontMode::Reference) {}

K::Result CommandProcessor::Submit(K::OpKind kind, const void* payload, uint32_t payload_size, const void* data, uint32_t data_size) {
	if (K::IsLockstep(kind) && g_has_answer) { // Verifier::Capture
		g_has_answer = false;
		if (g_ans_kind != kind) { std::fprintf(stderr, "[kyty ref] answer kind mismatch\n"); std::abort(); }
		return K::Result {false, g_ans_value};
	}
	Cap c;
	c.kind = kind; c.packet = g_exec->m_packets; c.payload_size = payload_size; c.data_size = data_size;
	c.bytes.resize(size_t {payload_size} + data_size);
	std::memcpy(c.bytes.data(), payload, payload_size);
	if (data_size != 0) std::memcpy(c.bytes.data() + payload_size, data, data_size);
	g_captured.push_back(std::move(c));
	return K::Result {K::IsLockstep(kind), 0};
}

void CommandProcessor::Reset() {
	m_sh_ctx.Reset(); m_ucfg.Reset(); m_ctx.Reset(); m_saved_ctx.Reset();
	m_context_state_pushed = false; m_index_type_and_size = 0; m_index_buffer_size = 0; m_user_data_marker = HW::UserSgprType::Unknown;
	m_indirect.OnReset();
	std::memset(m_const_ram, 0, sizeof(m_const_ram));
}
void CommandProcessor::ApplyContextStateOperation(ContextStateOperation operation) {
	switch (operation) {
		case ContextStateOperation::Clear: m_ctx.Reset(); break;
		case ContextStateOperation::Push: EXIT_IF(m_context_state_pushed); m_saved_ctx = m_ctx; m_context_state_pushed = true; break;
		case ContextStateOperation::Pop: EXIT_IF(!m_context_state_pushed); m_ctx = m_saved_ctx; m_saved_ctx = {}; m_context_state_pushed = false; break;
		case ContextStateOperation::PushClear: EXIT_IF(m_context_state_pushed); m_saved_ctx = m_ctx; m_context_state_pushed = true; m_ctx.Reset(); break;
		default: EXIT("unknown context state operation\n");
	}
}
void CommandProcessor::SetIndexType(uint32_t v) { m_index_type_and_size = v & 0x3u; }
void CommandProcessor::SetIndexBaseAddress(uint64_t v) { m_index_base_addr = v; }
void CommandProcessor::SetIndexBufferSize(uint32_t v) { m_index_buffer_size = v; }
void CommandProcessor::SetDrawIndirectArgsBaseAddress(uint64_t v) { m_draw_indirect_args_base_addr = v; m_indirect.Set(0u, v); }
void CommandProcessor::SetDispatchIndirectArgsBaseAddress(uint64_t v) { m_dispatch_indirect_args_base_addr = v; m_indirect.Set(1u, v); }
void CommandProcessor::NoteIndirectDispatchSkipped(uint32_t) { m_indirect.skipped_dispatches++; }
void CommandProcessor::SetNumInstances(uint32_t n) { if (n == 0) n = 1; m_front_num_instances = n; m_front_instances_known = true; }
void CommandProcessor::SuspendPm4() { g_exec->m_suspended = true; }
void CommandProcessor::ProcessIndirectBuffer(std::span<const uint32_t> commands, bool chain) {
	EXIT_IF(!g_exec->m_next_buffer.empty());
	g_exec->m_next_buffer = commands; g_exec->m_chain = chain;
}
void CommandProcessor::SetPredication(uint32_t condition, uint32_t op, uint32_t wait_op, const volatile void* address, uint32_t count_in_dwords) {
	if (op == 0x00) { m_predicate_skip = false; return; }
	K::PredicationOp payload;
	payload.address = reinterpret_cast<uint64_t>(address); payload.condition = condition; payload.op = op; payload.wait_op = wait_op; payload.count_in_dwords = count_in_dwords;
	const auto result = Submit(payload);
	if (result.suspended) { SuspendPm4(); return; }
	m_predicate_skip = result.value != 0;
}
void CommandProcessor::DrawIndex(DrawIndexArgs args) {
	K::DrawIndexOp op;
	op.index_addr = reinterpret_cast<uint64_t>(args.index_addr); op.index_count = args.index_count; op.instance_count = args.instance_count;
	op.index_type_and_size = m_index_type_and_size; op.base_vertex = args.base_vertex; op.first_instance = args.first_instance;
	op.render_target_slice_offset = args.render_target_slice_offset; op.offset_source = static_cast<uint32_t>(args.offset_source);
	if (args.instance_count == 0) { if (m_front_instances_known) op.instance_count = m_front_num_instances; else op.flags |= K::DrawFlagInheritInstances; }
	(void)Submit(op);
}
void CommandProcessor::DrawIndexOffset(uint32_t index_offset, uint32_t index_count) {
	uint64_t index_size = 0;
	switch (m_index_type_and_size) { case 0: index_size = 2; break; case 1: index_size = 4; break; case 2: index_size = 1; break; default: EXIT("unknown index_type_and_size\n"); }
	auto* index_addr = reinterpret_cast<const void*>(m_index_base_addr + static_cast<uint64_t>(index_offset) * index_size);
	DrawIndex({.index_count = index_count, .index_addr = index_addr});
}
void CommandProcessor::DrawIndexAuto(DrawAutoArgs args) {
	K::DrawAutoOp op;
	op.vertex_count = args.vertex_count; op.instance_count = args.instance_count; op.first_vertex = args.first_vertex; op.first_instance = args.first_instance;
	op.offset_source = static_cast<uint32_t>(args.offset_source); op.render_target_slice_offset = args.render_target_slice_offset;
	if (args.instance_count == 0) { if (m_front_instances_known) op.instance_count = m_front_num_instances; else op.flags |= K::DrawFlagInheritInstances; }
	(void)Submit(op);
}
bool CommandProcessor::IndirectDrawOp(uint32_t data_offset, uint32_t draw_initiator, bool indexed, K::DrawIndirectOp& op) {
	const auto verdict = IndirectBase::ClassifyDraw(m_draw_indirect_args_base_addr, draw_initiator, indexed);
	if (verdict != IndirectBase::DrawVerdict::Draw) { m_indirect.skipped_draws++; return false; }
	op.args_base = m_draw_indirect_args_base_addr; op.index_base_addr = m_index_base_addr; op.index_buffer_size = m_index_buffer_size;
	op.index_type_and_size = m_index_type_and_size; op.data_offset = data_offset; op.draw_initiator = draw_initiator;
	op.flags = indexed ? K::IndirectFlagIndexed : 0u;
	if (m_front_instances_known) { op.flags |= K::IndirectFlagSetInstances; op.num_instances = m_front_num_instances; }
	m_front_instances_known = false;
	return true;
}
void CommandProcessor::DrawIndirect(uint32_t data_offset, IndirectDrawRegisters, uint32_t draw_initiator, bool indexed, uint32_t records) {
	K::DrawIndirectOp op;
	if (!IndirectDrawOp(data_offset, draw_initiator, indexed, op)) return;
	if (records > 1) { op.max_count_or_count = records; op.stride = static_cast<uint32_t>(indexed ? 20u : 16u); }
	(void)Submit(K::OpKind::DrawIndirect, &op, sizeof(op));
}
void CommandProcessor::DrawIndirectMulti(uint32_t data_offset, uint32_t max_count_or_count, const volatile uint32_t* count_addr, uint32_t stride, IndirectDrawRegisters,
                                         uint32_t draw_initiator, bool indexed, int32_t draw_index_sgpr) {
	K::DrawIndirectOp op;
	if (!IndirectDrawOp(data_offset, draw_initiator, indexed, op)) return;
	op.count_addr = reinterpret_cast<uint64_t>(count_addr); op.max_count_or_count = max_count_or_count; op.stride = stride;
	if (draw_index_sgpr >= 0) op.draw_index_sgpr = static_cast<uint32_t>(draw_index_sgpr) + 1u; // KYTY_INDIRECT_DRAW_INDEX default on
	(void)Submit(K::OpKind::DrawIndirectMulti, &op, sizeof(op));
}
void CommandProcessor::DispatchDirect(uint32_t x, uint32_t y, uint32_t z, uint32_t mode) {
	m_sh_ctx.SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	K::DispatchDirectOp op; op.x = x; op.y = y; op.z = z; op.mode = mode;
	(void)Submit(op);
}
void CommandProcessor::DispatchIndirect(uint64_t args_addr, uint32_t mode) {
	EXIT_NOT_IMPLEMENTED(args_addr == 0 || (args_addr & 3u) != 0);
	m_sh_ctx.SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	K::DispatchIndirectOp op; op.args_addr = args_addr; op.mode = mode;
	(void)Submit(op);
}
void CommandProcessor::GetLodStats(const uint32_t* body) { K::LodStatsOp op; std::memcpy(op.body, body, sizeof(op.body)); (void)Submit(op); }
void CommandProcessor::ReleaseMem(const uint32_t* body) { K::ReleaseMemOp op; std::memcpy(op.body, body, 7 * sizeof(uint32_t)); (void)Submit(op); }
static K::EndOfPipeOp Eop(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f, void* dst, uint64_t value, uint32_t g, uint32_t h, uint32_t size) {
	K::EndOfPipeOp op; op.dst = reinterpret_cast<uint64_t>(dst); op.value = value; op.cache_policy = a; op.event_write_dest = b; op.eop_event_type = c;
	op.cache_action = d; op.event_index = e; op.event_write_source = f; op.interrupt_selector = g; op.interrupt_context_id = h; op.size = size; return op;
}
void CommandProcessor::WriteAtEndOfPipe32(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f, void* dst, uint32_t value, uint32_t g, uint32_t h) { (void)Submit(Eop(a, b, c, d, e, f, dst, value, g, h, 4)); }
void CommandProcessor::WriteAtEndOfPipe64(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f, void* dst, uint64_t value, uint32_t g, uint32_t h) { (void)Submit(Eop(a, b, c, d, e, f, dst, value, g, h, 8)); }
void CommandProcessor::TriggerEvent(uint32_t type, uint32_t index, uint64_t address) { K::EventWriteOp op; op.address = address; op.event_type = type; op.event_index = index; (void)Submit(op); }
static K::FlipOp FlipPayload(const CommandProcessor::FlipInfo& flip, K::FlipVariant variant, void* dst, uint32_t value, uint32_t eop_event_type, uint32_t cache_action) {
	K::FlipOp op; op.flip_arg = flip.flip_arg; op.dst = reinterpret_cast<uint64_t>(dst); op.handle = flip.handle; op.index = flip.index; op.flip_mode = flip.flip_mode;
	op.variant = static_cast<uint32_t>(variant); op.value = value; op.eop_event_type = eop_event_type; op.cache_action = cache_action; return op;
}
void CommandProcessor::Flip() { (void)Submit(FlipPayload(m_flip, K::FlipVariant::Plain, nullptr, 0, 0, 0)); }
void CommandProcessor::Flip(void* dst, uint32_t value) { (void)Submit(FlipPayload(m_flip, K::FlipVariant::Label, dst, value, 0, 0)); }
void CommandProcessor::FlipWithInterrupt(uint32_t t, uint32_t c, void* dst, uint32_t value) { (void)Submit(FlipPayload(m_flip, K::FlipVariant::LabelInterrupt, dst, value, t, c)); }
void CommandProcessor::ResetDeCe() { m_de_count = 0; m_ce_count = 0; m_ce_complete = false; }
void CommandProcessor::WaitCe() { if (m_ce_count <= m_de_count && !m_ce_complete) SuspendPm4(); }
void CommandProcessor::WaitDeDiff(uint32_t diff) { EXIT_IF(m_de_count > m_ce_count); if (m_ce_count - m_de_count >= diff) SuspendPm4(); }
void CommandProcessor::WaitForRewind(bool valid) { if (!valid) SuspendPm4(); }
void CommandProcessor::IncrementDe() { m_de_count++; }
void CommandProcessor::IncrementCe() { m_ce_count++; }
void CommandProcessor::WriteConstRam(uint32_t offset, const uint32_t* src, uint32_t dw_num) { std::memcpy(m_const_ram + offset / 4, src, size_t {dw_num} * 4); }
void CommandProcessor::DumpConstRam(uint32_t* dst, uint32_t offset, uint32_t dw_num) {
	K::DumpConstRamOp op; op.dst = reinterpret_cast<uint64_t>(dst); op.offset = offset; op.dw_num = dw_num;
	(void)Submit(op, m_const_ram + offset / 4, dw_num * static_cast<uint32_t>(sizeof(uint32_t)));
}
template <typename T>
void CommandProcessor::WaitRegMem(uint32_t func, const T* addr, T ref, T mask, uint32_t poll, uint32_t wait_op) {
	EXIT_IF(addr == nullptr);
	if ((wait_op & ~1u) != 0) EXIT("unsupported wait_reg_mem operation\n");
	K::WaitRegMemOp op; op.addr = reinterpret_cast<uint64_t>(addr); op.ref = static_cast<uint64_t>(ref); op.mask = static_cast<uint64_t>(mask);
	op.func = func; op.poll = poll; op.wait_op = wait_op; op.size = static_cast<uint32_t>(sizeof(T));
	if (Submit(op).suspended) SuspendPm4();
}
template void CommandProcessor::WaitRegMem<uint32_t>(uint32_t, const uint32_t*, uint32_t, uint32_t, uint32_t, uint32_t);
template void CommandProcessor::WaitRegMem<uint64_t>(uint32_t, const uint64_t*, uint64_t, uint64_t, uint32_t, uint32_t);
void CommandProcessor::WaitFlipDone(uint32_t handle, uint32_t index) {
	K::WaitFlipDoneOp op; op.video_out_handle = handle; op.display_buffer_index = index; op.flip_watermark = m_flip_watermark;
	if (Submit(op).suspended) SuspendPm4();
}
void CommandProcessor::WriteData(uint32_t* dst, const uint32_t* src, uint32_t dw_num, uint32_t write_control) {
	K::WriteDataOp op; op.dst = reinterpret_cast<uint64_t>(dst); op.dw_num = dw_num; op.write_control = write_control;
	(void)Submit(op, src, dw_num * static_cast<uint32_t>(sizeof(uint32_t)));
}
void CommandProcessor::WriteReferenceClock(uint64_t dst, uint32_t num_bytes) { K::ReferenceClockOp op; op.dst = dst; op.num_bytes = num_bytes; (void)Submit(op); }
void CommandProcessor::DmaData(uint8_t engine, uint8_t dst_sel, uint8_t dcp, uint64_t dst, uint8_t src_sel, uint8_t scp, uint64_t src, uint32_t n, uint8_t wfp, uint8_t wc, uint8_t be) {
	K::DmaDataOp op; op.dst = dst; op.src = src; op.num_bytes = n; op.engine = engine; op.dst_sel = dst_sel; op.dst_cache_policy = dcp; op.src_sel = src_sel;
	op.src_cache_policy = scp; op.wait_for_previous = wfp; op.write_confirm = wc; op.block_engine = be; (void)Submit(op);
}
bool CommandProcessor::CondExec(uint64_t address) {
	K::CondExecOp op; op.address = address;
	const auto result = Submit(op);
	if (result.suspended) { SuspendPm4(); return false; }
	return result.value != 0;
}
bool CommandProcessor::Branch(uint64_t compare_addr, uint64_t mask, uint64_t reference, uint32_t function) {
	K::BranchOp op; op.compare_addr = compare_addr; op.mask = mask; op.reference = reference; op.function = function;
	const auto result = Submit(op);
	if (result.suspended) { SuspendPm4(); return false; }
	return result.value != 0;
}
const uint32_t* CommandProcessor::ReadRegisterPairs(uint64_t address, uint32_t num_regs) {
	m_register_pairs.resize(size_t {num_regs} * 2u);
	const auto bytes = static_cast<uint64_t>(m_register_pairs.size()) * sizeof(uint32_t);
	std::memcpy(m_register_pairs.data(), reinterpret_cast<const void*>(address), bytes); // the serial read (ReadGuestForCp): host memory in the test
	K::ReadCheckOp op; op.address = address; op.size = bytes; op.hash = XXH3_64bits(m_register_pairs.data(), bytes);
	(void)Submit(op);
	return m_register_pairs.data();
}
void CommandProcessor::MemSemaphore(uint64_t*, bool, bool) {} // MEM_SEMAPHORE: Kyty exits on a non-direct front; keel counts it (ops.h has no kind yet): neither emits an op
void CommandProcessor::ProcessPssr(const Pssr::Request&) { std::fprintf(stderr, "[kyty ref] PSSR\n"); std::abort(); }

// ProcessPacket, reference path (graphicsRun.cpp).
bool CommandProcessor::ProcessPacket(Pm4Execution& execution) {
	auto& cursor = execution.m_buffer_stack.back();
	EXIT_IF(cursor.offset_dw > cursor.commands.size());
	if (cursor.offset_dw == cursor.commands.size()) { execution.m_buffer_stack.pop_back(); return true; }
	const auto* const packet = cursor.commands.data() + cursor.offset_dw;
	const auto total_dw = static_cast<uint32_t>(cursor.commands.size());
	const auto remaining_dw = total_dw - cursor.offset_dw;
	const auto packet_header = packet[0];
	const auto opcode = (packet_header >> 8u) & 0xffu;
	if (packet_header == 0x80000000u || Pm4::PacketSizeDw(packet_header) == 1u) { cursor.offset_dw++; execution.m_made_progress = true; execution.m_packets++; return true; }
	EXIT_NOT_IMPLEMENTED(remaining_dw < 2);
	if ((packet_header & 1u) != 0 && ShouldSkipPredicatedPackets()) {
		auto packet_dw = KYTY_PM4_LEN(packet_header);
		EXIT_NOT_IMPLEMENTED(packet_dw == 0 || packet_dw > remaining_dw);
		cursor.offset_dw += packet_dw; execution.m_made_progress = true; execution.m_packets++; return true;
	}
	auto handler = g_cp_op_func[opcode];
	if (handler == nullptr) EXIT("unknown op\n");
	const auto packet_dw = handler(*this, packet_header & ~1u, packet + 1, remaining_dw, total_dw) + 1;
	EXIT_IF(packet_dw > remaining_dw);
	if (execution.m_suspended) { execution.m_next_buffer = {}; execution.m_chain = false; return false; }
	cursor.offset_dw += packet_dw; execution.m_made_progress = true; execution.m_packets++;
	if (!execution.m_next_buffer.empty()) {
		if (execution.m_chain) cursor = {execution.m_next_buffer}; else execution.m_buffer_stack.push_back({execution.m_next_buffer});
		execution.m_next_buffer = {};
	}
	return true;
}
bool CommandProcessor::ReferenceStep(Pm4Execution& execution) {
	g_exec = &execution;
	execution.m_suspended = false;
	(void)ProcessPacket(execution);
	return execution.m_suspended;
}
} // namespace Libs::Graphics

// ===== the differential =========================================================================================================
using namespace Keel::Cp::ftest;

namespace {

uint64_t AnswerFor(uint32_t kind /*Keel OpKind*/, uint64_t packet, bool may_skip) {
	switch (static_cast<KC::OpKind>(kind)) {
		case KC::OpKind::Predication: return may_skip ? (packet * 2654435761ull >> 7) & 1u : 0u;
		case KC::OpKind::CondExec: return (packet % 3) != 0;
		case KC::OpKind::Branch: return (packet & 1) != 0;
		default: return 0;
	}
}

struct Pair {
	alignas(16) unsigned char fake_renderer[64] {}; // (the reference holds a reference to it, so a Pair must outlive its CommandProcessor: pairs are leaked too) // a RenderContext& the reference never touches
	Libs::Graphics::CommandProcessor* ref = nullptr; // leaked on purpose: Kyty's destructor is not linked
	VecSink sink; HostReader reader; KC::Front* keel = nullptr; std::unique_ptr<KC::Front> keel_own;
	Pair() {
		ref = new Libs::Graphics::CommandProcessor(*reinterpret_cast<Libs::Graphics::RenderContext*>(fake_renderer), 0);
		KC::FrontConfig cfg; cfg.read_check = true;
		keel_own = std::make_unique<KC::Front>(sink, reader, 0, cfg); keel = keel_own.get();
	}
};

struct Totals { uint64_t streams = 0, ops = 0, reg_checks = 0, diffs = 0, packets = 0; uint32_t printed = 0; };

bool RegsEqual(Libs::Graphics::CommandProcessor& k, const KC::Front& f) {
	return KS::HashRegs(k.m_ctx, k.m_ucfg, k.m_sh_ctx) == KS::HashRegs(f.State().ctx, f.State().ucfg, f.State().sh);
}

// Runs one stream on both fronts in step. Returns false at the first difference (reported).
bool RunStream(Pair& p, uint64_t seed, uint32_t* mem, Totals& t, bool fresh_state) {
	using namespace Libs::Graphics;
	gen::Options o; o.seed = seed; o.arena_base = reinterpret_cast<uint64_t>(mem);
	const gen::Stream s = gen::Generate(o);
	std::memcpy(mem, s.arena.data(), gen::kArenaDwords * 4);
	bool may_skip = true;
	for (const auto& pk : s.packets) if (((pk.header >> 8) & 0xff) == 0x10 && ((pk.header >> 2) & 0x3f) == 0x1A) may_skip = false;
	std::span<const uint32_t> root(mem, s.root_dwords);
	(void)fresh_state;
	// the reference parses with its own Execution; the Keel front with its own
	Pm4Execution kexec; kexec.m_buffer_stack.push_back({root});
	g_captured.clear(); g_has_answer = false;
	KC::Execution e; p.keel->BeginStream(e, root);
	p.sink.ops.clear();
	std::string detail;
	uint32_t lastpkt[6] = {};
	auto fail = [&](const char* what, const KS::Diff* d, uint64_t packet) {
		t.diffs++;
		if (t.printed++ < 12) {
			std::printf("DIFF seed %llu: %s (packet %llu) %s\n", (unsigned long long)seed, what, (unsigned long long)packet, detail.c_str());
			(void)d;
		}
		return false;
	};
	uint64_t guard = 0;
	for (;;) {
		// --- Kyty: advance to its next captured op (Verifier::Advance)
		bool k_end = false;
		while (g_captured.empty()) {
			if (kexec.m_buffer_stack.empty()) { k_end = true; break; }
			if (!kexec.m_buffer_stack.empty()) { const auto& c = kexec.m_buffer_stack.back(); if (c.offset_dw < c.commands.size()) { for (int i = 0; i < 6; i++) lastpkt[i] = c.offset_dw + i < c.commands.size() ? c.commands[c.offset_dw + i] : 0; } }
			if (p.ref->ReferenceStep(kexec) && g_captured.empty()) return fail("kyty stopped at a wait without an op", nullptr, kexec.m_packets);
		}
		// --- Keel: advance to its next op
		bool f_end = false;
		const size_t have = p.sink.ops.size();
		while (p.sink.ops.empty() || p.sink.ops.size() == have) {
			if (e.Done()) { f_end = true; break; }
			if (!p.keel->Step(e)) { if (e.exit_requested || p.sink.ops.size() == have) return fail("keel stopped without an op", nullptr, e.packets); }
		}
		if (k_end || f_end) {
			if (k_end != f_end) return fail(k_end ? "keel has an op after the kyty stream ended" : "kyty has an op after the keel stream ended", nullptr, e.packets);
			break;
		}
		const Cap cap = std::move(g_captured.front()); g_captured.pop_front();
		const Rec& rec = p.sink.ops.back();
		KS::Tuple kt;
		if (!KS::KytyToTuple(static_cast<uint32_t>(cap.kind), cap.packet, 0, cap.bytes.data(), cap.bytes.data() + cap.payload_size, cap.data_size, &kt))
			return fail("kyty op kind not comparable", nullptr, cap.packet);
		KC::OpView v; v.header = &rec.h; v.payload = rec.payload.data(); v.data = rec.data.empty() ? nullptr : rec.data.data();
		const KS::Tuple ft = KS::MakeTuple(v);
		const KS::Diff d = KS::Compare(kt, ft);
		if (!d.Equal()) { detail = KS::Describe(d, kt, ft); return fail("op", &d, cap.packet); }
		t.ops++;
		if (rec.h.packet != cap.packet) return fail("packet index", nullptr, cap.packet);
		if (KC::IsDrawOrDispatch(rec.Kind()) && (rec.h.flags & KC::FlagHasSnapshot) != 0) {
			t.reg_checks++;
			if (!RegsEqual(*p.ref, *p.keel)) {
				const auto& st = p.keel->State();
				auto& k = *p.ref; const auto kh = KS::HashRegs(k.m_ctx, k.m_ucfg, k.m_sh_ctx);
				char b[256]; std::snprintf(b, sizeof b, "ctx %s ucfg %s sh %s; last kyty packet %08x %08x %08x %08x %08x %08x",
				    KS::HashRegs(st.ctx, k.m_ucfg, k.m_sh_ctx) == kh ? "same" : "DIFF", KS::HashRegs(k.m_ctx, st.ucfg, k.m_sh_ctx) == kh ? "same" : "DIFF",
				    KS::HashRegs(k.m_ctx, k.m_ucfg, st.sh) == kh ? "same" : "DIFF", lastpkt[0], lastpkt[1], lastpkt[2], lastpkt[3], lastpkt[4], lastpkt[5]);
				detail = b;
				{ auto sub = [&](const char* name, auto member) { auto t = k.m_sh_ctx; t.*member = st.sh.*member; if (KS::HashRegs(k.m_ctx, k.m_ucfg, t) != kh) { detail += " sh."; detail += name; detail += "-differs"; } };
				  sub("vs", &HW::Shader::m_vs); sub("ps", &HW::Shader::m_ps); sub("cs", &HW::Shader::m_cs);
				  { auto t = k.m_sh_ctx; t.m_vs.start_instance_user_sgpr = st.sh.m_vs.start_instance_user_sgpr; if (KS::HashRegs(k.m_ctx, k.m_ucfg, t) != kh) detail += " start_instance"; }
				  { auto t = k.m_sh_ctx; t.m_vs.indirect_vertex_base = st.sh.m_vs.indirect_vertex_base; t.m_vs.base_vertex_user_sgpr = st.sh.m_vs.base_vertex_user_sgpr; if (KS::HashRegs(k.m_ctx, k.m_ucfg, t) != kh) detail += " vertex_base"; }
				  { auto t = k.m_sh_ctx; t.m_vs.gs_user_sgpr = st.sh.m_vs.gs_user_sgpr; t.m_vs.hs_user_sgpr = st.sh.m_vs.hs_user_sgpr; if (KS::HashRegs(k.m_ctx, k.m_ucfg, t) != kh) detail += " vs_user_sgpr"; } }
				return fail("register files differ at a draw/dispatch", nullptr, cap.packet);
			}
		}
		if (K::IsLockstep(cap.kind)) { // answer both with the same value (Verifier::After)
			const uint64_t value = AnswerFor(static_cast<uint32_t>(rec.Kind()), cap.packet, may_skip);
			g_has_answer = true; g_ans_kind = cap.kind; g_ans_value = value;
			p.keel->Answer(rec.Kind(), value);
		}
		if (++guard > 5000000) return fail("runaway", nullptr, 0);
	}
	t.streams++; t.packets += e.packets;
	if (!RegsEqual(*p.ref, *p.keel)) return fail("register files differ at the end of the stream", nullptr, e.packets);
	t.reg_checks++;
	// the front-owned scalars too
	const auto& st = p.keel->State(); auto& k = *p.ref;
	if (st.index_type_and_size != k.m_index_type_and_size || st.index_buffer_size != k.m_index_buffer_size || st.index_base_addr != k.m_index_base_addr ||
	    st.draw_indirect_args_base_addr != k.m_draw_indirect_args_base_addr || st.dispatch_indirect_args_base_addr != k.m_dispatch_indirect_args_base_addr ||
	    st.num_instances != k.m_front_num_instances || st.instances_known != k.m_front_instances_known || st.predicate_skip != k.m_predicate_skip ||
	    st.de_count != k.m_de_count || st.ce_count != k.m_ce_count || st.context_state_pushed != k.m_context_state_pushed ||
	    std::memcmp(st.const_ram, k.m_const_ram, sizeof(k.m_const_ram)) != 0 || st.indirect.skipped_draws != k.m_indirect.skipped_draws)
		return fail("front scalars differ at the end of the stream", nullptr, e.packets);
	return true;
}

} // namespace

int main(int argc, char** argv) {
	setvbuf(stdout, nullptr, _IONBF, 0);
	uint64_t n = 2000, first = 1;
	if (const char* env = std::getenv("KEEL_CP_FRONT_N")) n = std::strtoull(env, nullptr, 10);
	if (argc > 1) n = std::strtoull(argv[1], nullptr, 10);
	if (argc > 2) first = std::strtoull(argv[2], nullptr, 10);
	std::printf("kyty_front_diff_test: seeds %llu..%llu (a pair of fronts carries its state over 8 consecutive streams)\n", (unsigned long long)first, (unsigned long long)(first + n - 1));
	Libs::Graphics::GraphicsInitJmpTables(); Libs::Graphics::GraphicsInitJmpTablesCxIndirect(); Libs::Graphics::GraphicsInitJmpTablesShIndirect(); Libs::Graphics::GraphicsInitJmpTablesUcIndirect();
	auto* mem = static_cast<uint32_t*>(std::aligned_alloc(4096, gen::kArenaDwords * 4));
	Totals t;
	std::unique_ptr<Pair> pair; // never destroyed with delete: Kyty's ~CommandProcessor is not linked
	struct Leak { void operator()(Pair*) const {} };
	for (uint64_t seed = first; seed < first + n; seed++) {
		if (!pair || (seed - first) % 8 == 0 || pair->ref->m_context_state_pushed) { (void)pair.release(); pair.reset(new Pair()); } // a push left outstanding would make the next stream's push fatal (Kyty too)
		if (!RunStream(*pair, seed, mem, t, false)) (void)pair.release(); // restart state after a difference
	}
	std::printf("streams %llu packets %llu ops %llu register checks %llu differences %llu\n", (unsigned long long)t.streams, (unsigned long long)t.packets,
	            (unsigned long long)t.ops, (unsigned long long)t.reg_checks, (unsigned long long)t.diffs);
	CHECK_EQ(t.diffs, 0u);
	CHECK(t.streams > 0);
	std::free(mem);
	return Finish("kyty_front_diff_test");
}
