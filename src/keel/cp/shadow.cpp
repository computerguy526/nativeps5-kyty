// SPDX-License-Identifier: GPL-2.0-only
// keel_cp shadow mode core (see shadow.h). Pure.
#include "keel/cp/shadow.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace Keel::Cp::shadow {

uint64_t Hash64(const void* data, size_t n, uint64_t seed) noexcept {
	// 64-bit FNV-1a over bytes, finalised with the Mix step (deterministic everywhere; not the xxh the render digest uses)
	const auto* p = static_cast<const uint8_t*>(data);
	uint64_t h = 0xcbf29ce484222325ull ^ seed;
	for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 0x100000001b3ull; }
	return Mix(h, n);
}

Tuple MakeTuple(OpKind kind, uint64_t packet, const void* payload, uint32_t payload_size, const void* data, uint32_t data_size, uint16_t flags) noexcept {
	Tuple t;
	t.kind = kind; t.packet = packet; t.flags = static_cast<uint16_t>(flags & kComparedFlags);
	t.payload_size = payload_size > kMaxPayload ? kMaxPayload : payload_size;
	if (payload != nullptr && t.payload_size != 0) std::memcpy(t.payload, payload, t.payload_size);
	t.data_size = data_size;
	t.data_hash = data_size != 0 && data != nullptr ? Hash64(data, data_size) : 0;
	return t;
}
Tuple MakeTuple(const OpView& v) noexcept {
	return MakeTuple(v.Kind(), v.header->packet, v.payload, PayloadSize(v.Kind()), v.data, v.DataSize(), v.header->flags);
}

#define KS_F(S, f) {#f, static_cast<uint32_t>(offsetof(S, f)), static_cast<uint32_t>(sizeof(S::f))}
namespace {
using namespace Keel::Cp;
constexpr FieldInfo kDrawIndex[] = {KS_F(DrawIndexOp, index_addr), KS_F(DrawIndexOp, index_count), KS_F(DrawIndexOp, instance_count), KS_F(DrawIndexOp, index_type_and_size), KS_F(DrawIndexOp, base_vertex), KS_F(DrawIndexOp, first_instance), KS_F(DrawIndexOp, render_target_slice_offset), KS_F(DrawIndexOp, offset_source), KS_F(DrawIndexOp, reserved)};
constexpr FieldInfo kDrawAuto[] = {KS_F(DrawAutoOp, vertex_count), KS_F(DrawAutoOp, instance_count), KS_F(DrawAutoOp, first_vertex), KS_F(DrawAutoOp, first_instance), KS_F(DrawAutoOp, offset_source), KS_F(DrawAutoOp, render_target_slice_offset)};
constexpr FieldInfo kDrawIndirect[] = {KS_F(DrawIndirectOp, args_base), KS_F(DrawIndirectOp, index_base_addr), KS_F(DrawIndirectOp, count_addr), KS_F(DrawIndirectOp, data_offset), KS_F(DrawIndirectOp, draw_initiator), KS_F(DrawIndirectOp, index_buffer_size), KS_F(DrawIndirectOp, index_type_and_size), KS_F(DrawIndirectOp, max_count_or_count), KS_F(DrawIndirectOp, stride), KS_F(DrawIndirectOp, flags), KS_F(DrawIndirectOp, num_instances), KS_F(DrawIndirectOp, draw_index_sgpr), KS_F(DrawIndirectOp, reserved)};
constexpr FieldInfo kDispatchDirect[] = {KS_F(DispatchDirectOp, x), KS_F(DispatchDirectOp, y), KS_F(DispatchDirectOp, z), KS_F(DispatchDirectOp, mode), KS_F(DispatchDirectOp, flags), KS_F(DispatchDirectOp, reserved)};
constexpr FieldInfo kDispatchIndirect[] = {KS_F(DispatchIndirectOp, args_addr), KS_F(DispatchIndirectOp, mode), KS_F(DispatchIndirectOp, flags)};
constexpr FieldInfo kEndOfPipe[] = {KS_F(EndOfPipeOp, dst), KS_F(EndOfPipeOp, value), KS_F(EndOfPipeOp, cache_policy), KS_F(EndOfPipeOp, event_write_dest), KS_F(EndOfPipeOp, eop_event_type), KS_F(EndOfPipeOp, cache_action), KS_F(EndOfPipeOp, event_index), KS_F(EndOfPipeOp, event_write_source), KS_F(EndOfPipeOp, interrupt_selector), KS_F(EndOfPipeOp, interrupt_context_id), KS_F(EndOfPipeOp, size), KS_F(EndOfPipeOp, reserved)};
constexpr FieldInfo kEventWrite[] = {KS_F(EventWriteOp, address), KS_F(EventWriteOp, event_type), KS_F(EventWriteOp, event_index)};
constexpr FieldInfo kWriteData[] = {KS_F(WriteDataOp, dst), KS_F(WriteDataOp, dw_num), KS_F(WriteDataOp, write_control)};
constexpr FieldInfo kRefClock[] = {KS_F(ReferenceClockOp, dst), KS_F(ReferenceClockOp, num_bytes), KS_F(ReferenceClockOp, reserved)};
constexpr FieldInfo kDma[] = {KS_F(DmaDataOp, dst), KS_F(DmaDataOp, src), KS_F(DmaDataOp, num_bytes), KS_F(DmaDataOp, engine), KS_F(DmaDataOp, dst_sel), KS_F(DmaDataOp, dst_cache_policy), KS_F(DmaDataOp, src_sel), KS_F(DmaDataOp, src_cache_policy), KS_F(DmaDataOp, wait_for_previous), KS_F(DmaDataOp, write_confirm), KS_F(DmaDataOp, block_engine), KS_F(DmaDataOp, reserved)};
constexpr FieldInfo kFlip[] = {KS_F(FlipOp, flip_arg), KS_F(FlipOp, dst), KS_F(FlipOp, handle), KS_F(FlipOp, index), KS_F(FlipOp, flip_mode), KS_F(FlipOp, variant), KS_F(FlipOp, value), KS_F(FlipOp, eop_event_type), KS_F(FlipOp, cache_action), KS_F(FlipOp, reserved)};
constexpr FieldInfo kWaitRegMem[] = {KS_F(WaitRegMemOp, addr), KS_F(WaitRegMemOp, ref), KS_F(WaitRegMemOp, mask), KS_F(WaitRegMemOp, func), KS_F(WaitRegMemOp, poll), KS_F(WaitRegMemOp, wait_op), KS_F(WaitRegMemOp, size)};
constexpr FieldInfo kWaitFlip[] = {KS_F(WaitFlipDoneOp, video_out_handle), KS_F(WaitFlipDoneOp, display_buffer_index), KS_F(WaitFlipDoneOp, flip_watermark)};
constexpr FieldInfo kDump[] = {KS_F(DumpConstRamOp, dst), KS_F(DumpConstRamOp, offset), KS_F(DumpConstRamOp, dw_num)};
constexpr FieldInfo kPred[] = {KS_F(PredicationOp, address), KS_F(PredicationOp, condition), KS_F(PredicationOp, op), KS_F(PredicationOp, wait_op), KS_F(PredicationOp, count_in_dwords)};
constexpr FieldInfo kCond[] = {KS_F(CondExecOp, address)};
constexpr FieldInfo kBranch[] = {KS_F(BranchOp, compare_addr), KS_F(BranchOp, mask), KS_F(BranchOp, reference), KS_F(BranchOp, function), KS_F(BranchOp, reserved)};
constexpr FieldInfo kReadCheck[] = {KS_F(ReadCheckOp, address), KS_F(ReadCheckOp, size), KS_F(ReadCheckOp, hash)};
// body-array payloads: one pseudo field per dword
constexpr FieldInfo kReleaseMem[] = {{"body0", 0, 4}, {"body1", 4, 4}, {"body2", 8, 4}, {"body3", 12, 4}, {"body4", 16, 4}, {"body5", 20, 4}, {"body6", 24, 4}, {"body7", 28, 4}};
constexpr FieldInfo kLod[] = {{"body0", 0, 4}, {"body1", 4, 4}, {"body2", 8, 4}, {"body3", 12, 4}};
constexpr FieldInfo kBundle[] = {{"user_data0", 0, 4}, {"user_data1", 4, 4}, {"user_data2", 8, 4}, {"user_data3", 12, 4}, {"user_data4", 16, 4}, {"user_data5", 20, 4}, {"user_data6", 24, 4}, {"user_data7", 28, 4}, {"user_data8", 32, 4}, {"user_data9", 36, 4}, {"user_data10", 40, 4}, {"user_data11", 44, 4}, {"user_data12", 48, 4}, {"user_data13", 52, 4}, {"user_data14", 56, 4}, {"user_data15", 60, 4}};
#define KS_T(a) a, static_cast<uint32_t>(sizeof(a) / sizeof(a[0]))
} // namespace

const FieldInfo* Fields(OpKind kind, uint32_t* count) noexcept {
	const FieldInfo* f = nullptr; uint32_t n = 0;
	auto set = [&](const FieldInfo* p, uint32_t c) { f = p; n = c; };
	switch (kind) {
		case OpKind::DrawIndex: set(KS_T(kDrawIndex)); break;
		case OpKind::DrawAuto: set(KS_T(kDrawAuto)); break;
		case OpKind::DrawIndirect: case OpKind::DrawIndirectMulti: set(KS_T(kDrawIndirect)); break;
		case OpKind::DispatchDirect: set(KS_T(kDispatchDirect)); break;
		case OpKind::DispatchIndirect: set(KS_T(kDispatchIndirect)); break;
		case OpKind::EndOfPipe: set(KS_T(kEndOfPipe)); break;
		case OpKind::ReleaseMem: set(KS_T(kReleaseMem)); break;
		case OpKind::EventWrite: set(KS_T(kEventWrite)); break;
		case OpKind::WriteData: set(KS_T(kWriteData)); break;
		case OpKind::ReferenceClock: set(KS_T(kRefClock)); break;
		case OpKind::DmaData: set(KS_T(kDma)); break;
		case OpKind::LodStats: set(KS_T(kLod)); break;
		case OpKind::Flip: set(KS_T(kFlip)); break;
		case OpKind::WaitRegMem: set(KS_T(kWaitRegMem)); break;
		case OpKind::WaitFlipDone: set(KS_T(kWaitFlip)); break;
		case OpKind::DumpConstRam: set(KS_T(kDump)); break;
		case OpKind::Predication: set(KS_T(kPred)); break;
		case OpKind::CondExec: set(KS_T(kCond)); break;
		case OpKind::Branch: set(KS_T(kBranch)); break;
		case OpKind::ReadCheck: set(KS_T(kReadCheck)); break;
		case OpKind::BundleCompact: set(KS_T(kBundle)); break;
		default: break;
	}
	if (count != nullptr) *count = n;
	return f;
}

static uint64_t ReadField(const uint8_t* p, uint32_t size) {
	uint64_t v = 0; std::memcpy(&v, p, size > 8 ? 8 : size); return v;
}

Diff Compare(const Tuple& ref, const Tuple& got) noexcept {
	Diff d;
	if (ref.kind != got.kind) { d.where = Diff::Where::Kind; d.a = static_cast<uint64_t>(ref.kind); d.b = static_cast<uint64_t>(got.kind); return d; }
	if (ref.packet != got.packet) { d.where = Diff::Where::Packet; d.a = ref.packet; d.b = got.packet; return d; }
	if (ref.flags != got.flags) { d.where = Diff::Where::Flags; d.a = ref.flags; d.b = got.flags; return d; }
	if (ref.payload_size != got.payload_size) { d.where = Diff::Where::PayloadSize; d.a = ref.payload_size; d.b = got.payload_size; return d; }
	if (std::memcmp(ref.payload, got.payload, ref.payload_size) != 0) {
		uint32_t n = 0; const FieldInfo* f = Fields(ref.kind, &n);
		for (uint32_t i = 0; i < n; i++) {
			if (f[i].offset + f[i].size > ref.payload_size) continue;
			if (std::memcmp(ref.payload + f[i].offset, got.payload + f[i].offset, f[i].size) != 0) {
				d.where = Diff::Where::Field; d.field = f[i].name; d.a = ReadField(ref.payload + f[i].offset, f[i].size); d.b = ReadField(got.payload + f[i].offset, f[i].size); return d;
			}
		}
		// differing bytes outside any named field (a layout change): report the first byte
		for (uint32_t i = 0; i < ref.payload_size; i++) if (ref.payload[i] != got.payload[i]) { d.where = Diff::Where::Field; d.field = "(unnamed byte)"; d.a = i; d.b = i; return d; }
	}
	if (ref.data_size != got.data_size) { d.where = Diff::Where::DataSize; d.a = ref.data_size; d.b = got.data_size; return d; }
	if (ref.data_hash != got.data_hash) { d.where = Diff::Where::DataHash; d.a = ref.data_hash; d.b = got.data_hash; return d; }
	return d;
}

std::string Describe(const Tuple& t) {
	char b[64]; std::string s = OpKindName(t.kind);
	std::snprintf(b, sizeof b, " pkt %llu flags 0x%x {", static_cast<unsigned long long>(t.packet), t.flags); s += b;
	uint32_t n = 0; const FieldInfo* f = Fields(t.kind, &n);
	for (uint32_t i = 0; i < n; i++) {
		if (f[i].offset + f[i].size > t.payload_size) continue;
		std::snprintf(b, sizeof b, "%s%s=0x%llx", i ? " " : "", f[i].name, static_cast<unsigned long long>(ReadField(t.payload + f[i].offset, f[i].size))); s += b;
	}
	std::snprintf(b, sizeof b, "} data %u bytes (hash 0x%llx)", t.data_size, static_cast<unsigned long long>(t.data_hash)); s += b;
	return s;
}

std::string Describe(const Diff& d, const Tuple& ref, const Tuple& got) {
	char b[256];
	switch (d.where) {
		case Diff::Where::None: return "equal";
		case Diff::Where::Kind: std::snprintf(b, sizeof b, "kind: ref %s vs got %s", OpKindName(ref.kind), OpKindName(got.kind)); break;
		case Diff::Where::Packet: std::snprintf(b, sizeof b, "packet index: ref %llu vs got %llu", (unsigned long long)d.a, (unsigned long long)d.b); break;
		case Diff::Where::Flags: std::snprintf(b, sizeof b, "flags: ref 0x%llx vs got 0x%llx", (unsigned long long)d.a, (unsigned long long)d.b); break;
		case Diff::Where::PayloadSize: std::snprintf(b, sizeof b, "payload size: ref %llu vs got %llu", (unsigned long long)d.a, (unsigned long long)d.b); break;
		case Diff::Where::Field: std::snprintf(b, sizeof b, "field %s: ref 0x%llx vs got 0x%llx", d.field, (unsigned long long)d.a, (unsigned long long)d.b); break;
		case Diff::Where::DataSize: std::snprintf(b, sizeof b, "inline data size: ref %llu vs got %llu", (unsigned long long)d.a, (unsigned long long)d.b); break;
		case Diff::Where::DataHash: std::snprintf(b, sizeof b, "inline data hash: ref 0x%llx vs got 0x%llx", (unsigned long long)d.a, (unsigned long long)d.b); break;
	}
	return b;
}

uint64_t UnsoundGroups(uint64_t dirty, const uint64_t* prev, const uint64_t* cur, uint32_t groups) noexcept {
	uint64_t bad = 0;
	for (uint32_t g = 0; g < groups && g < 64; g++) if (prev[g] != cur[g] && (dirty & (1ull << g)) == 0) bad |= 1ull << g;
	return bad;
}

// ---- comparator -------------------------------------------------------------------------------------------------------------
void Comparator::Say(bool match, const std::string& detail) { if (report_ != nullptr) report_(ctx_, match, detail); }

bool Comparator::Op(const Tuple& ref, const Tuple& got) {
	if (stopped_) return true;
	const uint64_t seq = ops_in_stream_++;
	++c_.ops;
	const Diff d = Compare(ref, got);
	if (d.Equal()) { Say(true, {}); return true; }
	++c_.op_mismatches; stopped_ = true;
	char b[96]; std::snprintf(b, sizeof b, "cp stream %llu op %llu: ", (unsigned long long)stream_, (unsigned long long)seq);
	Say(false, std::string(b) + Describe(d, ref, got) + " | ref " + Describe(ref) + " | got " + Describe(got));
	return false;
}

void Comparator::End(bool ref_more, bool got_more) {
	if (stopped_ || ref_more == got_more) return;
	++c_.stream_end_mismatches; stopped_ = true;
	char b[160]; std::snprintf(b, sizeof b, "cp stream %llu: %s has ops after the other's stream ended", (unsigned long long)stream_, ref_more ? "Kyty" : "Keel");
	Say(false, b);
}

bool Comparator::Regs(uint64_t packet, const RegsDigest& ref, const RegsDigest& got, uint64_t keel_dirty) {
	if (stopped_) return true;
	++c_.regs;
	bool ok = true;
	char b[200];
	if (!(ref == got)) {
		ok = false; ++c_.regs_mismatches; stopped_ = true;
		std::snprintf(b, sizeof b, "cp stream %llu pkt %llu: register hash ref 0x%llx (%u fields) vs got 0x%llx (%u fields)", (unsigned long long)stream_, (unsigned long long)packet,
		              (unsigned long long)ref.hash, ref.fields, (unsigned long long)got.hash, got.fields);
		Say(false, b);
	} else if (prev_valid_ && !DirtyCoarseSound(keel_dirty, prev_regs_, got)) {
		ok = false; ++c_.dirty_unsound;
		std::snprintf(b, sizeof b, "cp stream %llu pkt %llu: dirty mask 0 but the register state changed since the previous draw/dispatch", (unsigned long long)stream_, (unsigned long long)packet);
		Say(false, b);
	} else {
		Say(true, {});
	}
	prev_regs_ = ref; prev_valid_ = true;
	return ok;
}

// ---- text format ------------------------------------------------------------------------------------------------------------
std::string FormatOp(const Tuple& t) {
	std::string s = "op "; s += OpKindName(t.kind);
	char b[64]; std::snprintf(b, sizeof b, " pkt=%llu flags=%x psize=%u payload=", (unsigned long long)t.packet, t.flags, t.payload_size); s += b;
	for (uint32_t i = 0; i < t.payload_size; i++) { std::snprintf(b, sizeof b, "%02x", t.payload[i]); s += b; }
	if (t.payload_size == 0) s += "-";
	std::snprintf(b, sizeof b, " dsize=%u dhash=%llx", t.data_size, (unsigned long long)t.data_hash); s += b;
	return s;
}
std::string FormatRegs(uint64_t packet, const RegsDigest& d) {
	char b[96]; std::snprintf(b, sizeof b, "regs pkt=%llu hash=%llx fields=%u", (unsigned long long)packet, (unsigned long long)d.hash, d.fields); return b;
}

bool ParseLine(const std::string& line, Item* out) {
	char kind[48], payload[2 * kMaxPayload + 4]; unsigned long long pkt = 0, dh = 0, rh = 0; unsigned psize = 0, dsize = 0, fields = 0, flags = 0;
	if (line.rfind("regs ", 0) == 0) {
		if (std::sscanf(line.c_str(), "regs pkt=%llu hash=%llx fields=%u", &pkt, &rh, &fields) != 3) return false;
		out->is_regs = true; out->packet = pkt; out->regs.hash = rh; out->regs.fields = fields; return true;
	}
	if (line.rfind("op ", 0) != 0) return false;
	if (std::sscanf(line.c_str(), "op %47s pkt=%llu flags=%x psize=%u payload=%255s dsize=%u dhash=%llx", kind, &pkt, &flags, &psize, payload, &dsize, &dh) != 7) return false;
	if (psize > kMaxPayload) return false;
	Tuple t; bool found = false;
	for (uint32_t k = 0; k <= static_cast<uint32_t>(OpKind::Count); k++) if (std::strcmp(OpKindName(static_cast<OpKind>(k)), kind) == 0) { t.kind = static_cast<OpKind>(k); found = true; break; }
	if (!found) return false;
	if (std::strlen(payload) != (psize == 0 ? 1 : 2u * psize)) return false;
	for (uint32_t i = 0; i < psize; i++) { unsigned v; if (std::sscanf(payload + 2 * i, "%2x", &v) != 1) return false; t.payload[i] = static_cast<uint8_t>(v); }
	t.packet = pkt; t.flags = static_cast<uint16_t>(flags); t.payload_size = psize; t.data_size = dsize; t.data_hash = dh;
	out->is_regs = false; out->op = t; out->packet = pkt; return true;
}

FirstDiff CompareStreams(const std::vector<Item>& a, const std::vector<Item>& b) {
	FirstDiff r; const size_t n = a.size() < b.size() ? a.size() : b.size();
	char buf[96];
	for (size_t i = 0; i < n; i++) {
		const Item &x = a[i], &y = b[i];
		if (x.is_regs != y.is_regs) { r = {false, i, "item " + std::to_string(i) + ": one stream has a register digest where the other has an op"}; return r; }
		if (x.is_regs) {
			if (x.packet != y.packet || !(x.regs == y.regs)) {
				std::snprintf(buf, sizeof buf, "item %zu: register digest at pkt %llu: a 0x%llx (%u) vs b 0x%llx (%u)", i, (unsigned long long)x.packet, (unsigned long long)x.regs.hash, x.regs.fields, (unsigned long long)y.regs.hash, y.regs.fields);
				return {false, i, buf};
			}
		} else {
			const Diff d = Compare(x.op, y.op);
			if (!d.Equal()) { std::snprintf(buf, sizeof buf, "item %zu: ", i); return {false, i, std::string(buf) + Describe(d, x.op, y.op) + "\n  a: " + Describe(x.op) + "\n  b: " + Describe(y.op)}; }
		}
	}
	if (a.size() != b.size()) { std::snprintf(buf, sizeof buf, "stream a has %zu items, b has %zu (first extra item is %zu)", a.size(), b.size(), n); return {false, n, buf}; }
	return r;
}

static FrontRefFactory g_factory = nullptr;
void SetFrontRefFactory(FrontRefFactory f) noexcept { g_factory = f; }
FrontRefFactory GetFrontRefFactory() noexcept { return g_factory; }

} // namespace Keel::Cp::shadow
