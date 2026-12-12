// SPDX-License-Identifier: GPL-2.0-only
// keel_cp back: op execution against the fake renderer under three tick-completion schedules, pure decode tables, flush policy,
// statistics. Synthetic data only. Build: tests/keel/cp/build_cp_tests.sh <tree> <inc> out cp_back_test
#include <atomic>
#include <cstdarg>
#include <string>

#include "../check.h"
#include "fake_renderer.h"
#include "keel/cp/back.h"
#include "keel/cp/stats.h"

using namespace Keel;
using namespace Keel::Cp;
using namespace Keel::Cp::back;

namespace {
struct OpBuf {
	OpHeader h {};
	alignas(8) uint8_t payload[256] {};
	std::vector<uint8_t> data;
	template <typename T> static OpBuf Make(OpKind k, const T& p, const void* d = nullptr, uint32_t dsize = 0, uint16_t flags = 0) {
		OpBuf b; b.h.kind = k; b.h.flags = flags; b.h.data_size = dsize;
		static_assert(sizeof(T) <= 256);
		std::memcpy(b.payload, &p, sizeof(T));
		if (d != nullptr) b.data.assign(static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + dsize);
		return b;
	}
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = data.empty() ? nullptr : data.data(); return v; }
};

struct Rig {
	Fake::State st;
	Rig(Fake::Schedule s = Fake::Schedule::Immediate) { st.schedule = s; Fake::g = &st; }
	~Rig() { Fake::g = nullptr; }
};
Env WithRegs(const Regs* r) { Env e; e.regs = r; e.event_id = 7; return e; }
Regs g_regs { reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1), reinterpret_cast<Libs::Graphics::HW::Shader*>(1) };
size_t CountCalls(const Fake::State& s, const char* prefix) { size_t n = 0; for (auto& c : s.calls) if (c.rfind(prefix, 0) == 0) n++; return n; }

Options Opt() { Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0; return o; }

EndOfPipeOp Eop(uint32_t src, uint32_t type, uint32_t act, uint32_t idx, uint32_t size, uint32_t isel, uint64_t dst = 0x1000, uint64_t value = 0x55) {
	EndOfPipeOp e; e.dst = dst; e.value = value; e.event_write_source = src; e.eop_event_type = type; e.cache_action = act; e.event_index = idx; e.size = size; e.interrupt_selector = isel; e.interrupt_context_id = 9; return e;
}

void TestDecodeEop() {
	using V = Keel::Front::EopVariant;
	auto d = DecodeEop(Eop(2, 0x2f, 0, 6, 4, 0), false);
	CHECK(d.ok && d.bytes == 4 && !d.interrupt && d.variant == V::Write32 && !d.writeback);
	d = DecodeEop(Eop(2, 0x2f, 0x38, 6, 4, 2), false);
	CHECK(d.ok && d.writeback && d.interrupt && d.variant == V::InterruptWriteBack32);
	d = DecodeEop(Eop(2, 0x2f, 0, 0, 8, 0), false);
	CHECK(d.ok && d.bytes == 8 && d.variant == V::Write64);
	d = DecodeEop(Eop(4, 0x2f, 0, 0, 8, 0), false);
	CHECK(d.ok && d.clock && d.bytes == 8);
	d = DecodeEop(Eop(2, 0x2b, 0, 0, 8, 2), false);
	CHECK(!d.ok); // type 0x2b with an interrupt is not a form Kyty accepts
	d = DecodeEop(Eop(2, 0x2b, 0, 0, 8, 0), false);
	CHECK(d.ok);
	d = DecodeEop(Eop(2, 0x04, 0x3b, 5, 8, 2), false);
	CHECK(d.ok && d.writeback && d.interrupt && d.variant == V::InterruptWriteBack64);
	d = DecodeEop(Eop(1, 0x2f, 0, 6, 4, 0, 0x1000, (3u << 16) | 0x20), false);
	CHECK(d.ok && d.kind == EopDecision::Kind::Gds && d.gds_offset == 0x20 && d.gds_dwords == 3);
	d = DecodeEop(Eop(1, 0x04, 0, 5, 8, 0), false);
	CHECK(d.ok && d.bytes == 4);
	d = DecodeEop(Eop(2, 0x2f, 0, 6, 4, 1), false); // INT_SEL=1 on graphics: dropped label carrying the interrupt
	CHECK(d.ok && d.dropped && d.interrupt);
	d = DecodeEop(Eop(2, 0x2f, 0, 6, 4, 1), true); // async queue: ordinary interrupt label
	CHECK(d.ok && !d.dropped && d.interrupt);
	d = DecodeEop(Eop(0, 0x2f, 0, 6, 4, 1), false); // no label: interrupt only
	CHECK(d.ok && d.kind == EopDecision::Kind::InterruptOnly);
	auto bad = Eop(2, 0x2f, 0, 6, 4, 0); bad.cache_policy = 1;
	CHECK(!DecodeEop(bad, false).ok);
	CHECK(!DecodeEop(Eop(2, 0x2f, 0, 6, 4, 5), false).ok);
	CHECK(!DecodeEop(Eop(3, 0x2f, 0, 6, 4, 0), false).ok);
}

void TestDecodeReleaseMem() {
	auto mk = [](uint32_t type, uint32_t gcr, uint32_t data_sel, uint32_t isel, uint64_t dst, uint64_t val) {
		ReleaseMemOp o;
		o.body[0] = type | (gcr << 12);
		o.body[1] = (data_sel << 29) | (isel << 24);
		o.body[2] = static_cast<uint32_t>(dst); o.body[3] = static_cast<uint32_t>(dst >> 32);
		o.body[4] = static_cast<uint32_t>(val); o.body[5] = static_cast<uint32_t>(val >> 32); o.body[6] = 0x21;
		return o;
	};
	auto p = DecodeReleaseMem(mk(0x28, 0, 0, 2, 0, 0)); // no data, interrupt only, no barrier (type 0x28 gcr 0)
	CHECK(p.ok && p.form == ReleaseMemPlan::Form::InterruptOnly && !p.barrier && p.flush_after && p.context == 0x21);
	p = DecodeReleaseMem(mk(0x2f, 0, 0, 0, 0, 0));
	CHECK(p.form == ReleaseMemPlan::Form::InterruptOnly && p.barrier && !p.flush_after);
	p = DecodeReleaseMem(mk(0x2f, 0, 1, 4, 0x2000, 7)); // INT_SEL=4 with data: the dropped label form
	CHECK(p.form == ReleaseMemPlan::Form::DroppedLabel && p.flush_after);
	p = DecodeReleaseMem(mk(0x2f, 0x200, 1, 0, 0x2000, 7)); // data_sel 1: 32-bit label, GL2 writeback -> 0x38
	CHECK(p.form == ReleaseMemPlan::Form::EndOfPipe && p.eop.size == 4 && p.eop.cache_action == 0x38 && p.eop.eop_event_type == 0x2f && p.eop.event_index == 6 && p.eop.event_write_source == 2 && p.flush_after && p.barrier);
	p = DecodeReleaseMem(mk(0x2f, 0, 5, 1, 0x2000, 0x00030010)); // GDS
	CHECK(p.eop.event_write_source == 1 && p.eop.size == 4 && p.flush_after);
	p = DecodeReleaseMem(mk(0x04, 0, 3, 0, 0x2000, 0)); // clock: 64-bit, source 4, index forced to 0 unless native
	CHECK(p.eop.size == 8 && p.eop.event_write_source == 4 && p.eop.event_index == 0);
	p = DecodeReleaseMem(mk(0x04, 0, 2, 0, 0x2000, 1)); // type 4, action 0: native index kept
	CHECK(p.eop.event_write_source == 2);
	p = DecodeReleaseMem(mk(0x2f, 0, 4, 0, 0x2000, 1)); // data_sel 4: not implemented
	CHECK(!p.ok);
}

void TestFlushPolicy() {
	Options o; o.eop_flush_batch = 64; o.idle_flush_draws = 8; o.gfx_slice_draws = 4;
	FlushPolicy f(o);
	int n = 0;
	for (int i = 0; i < 63; i++) n += f.OnEop();
	CHECK_EQ(n, 0);
	CHECK(f.OnEop());
	f.OnFlushTaken();
	CHECK(!f.OnEop());
	// idle flush: needs 8 draws in one recording, GPU idle
	FlushPolicy g(o);
	bool any = false;
	for (int i = 0; i < 7; i++) any |= g.OnDraw(false, 5, 4, false);
	CHECK(!any);
	CHECK(g.OnDraw(false, 5, 4, false));    // 8th draw, gpu_tick + 1 >= tick
	FlushPolicy h(o);
	for (int i = 0; i < 8; i++) any |= h.OnDraw(false, 9, 4, false);
	CHECK(!any);                            // GPU still busy: no early submit
	FlushPolicy p(o);                       // inside a pass: 4x the draws
	bool early = false;
	for (int i = 0; i < 31; i++) early |= p.OnDraw(false, 5, 4, true);
	CHECK(!early);
	CHECK(p.OnDraw(false, 5, 4, true));
	FlushPolicy t(o);                       // a new tick restarts the count
	for (int i = 0; i < 7; i++) t.OnDraw(false, 5, 4, false);
	CHECK(!t.OnDraw(false, 6, 5, false));
	FlushPolicy s(o);                       // slice yield every 4th draw, only when another queue can run
	int y = 0;
	for (int i = 0; i < 8; i++) y += s.OnSliceDraw(true);
	CHECK_EQ(y, 2);
	FlushPolicy s2(o);
	for (int i = 0; i < 8; i++) y += s2.OnSliceDraw(false);
	CHECK_EQ(y, 2);
}

void TestDraws() {
	Rig r;
	Back b(Fake::Table(), Fake::PortsTable(), Opt());
	b.BeginSubmission();
	DrawIndexOp di; di.index_addr = 0x4000; di.index_count = 6; di.instance_count = 2; di.index_type_and_size = 1; di.base_vertex = -3; di.first_instance = 4;
	auto op = OpBuf::Make(OpKind::DrawIndex, di);
	b.Execute(op.View(), WithRegs(&g_regs));
	CHECK_EQ(r.st.calls.back(), std::string("draw_index id=1 n=6 a=4000 i=2 t=1 bv=-3 fi=4 oa=0"));
	DrawAutoOp da; da.vertex_count = 3; da.instance_count = 1; da.offset_source = 1;
	auto op2 = OpBuf::Make(OpKind::DrawAuto, da);
	b.Execute(op2.View(), WithRegs(&g_regs));
	CHECK_EQ(r.st.calls.back(), std::string("draw_auto id=1 v=3 i=1 fv=0 fi=0 oa=1"));
	// no snapshot: nothing is drawn
	size_t n = r.st.calls.size();
	b.Execute(op2.View(), Env {});
	CHECK_EQ(r.st.calls.size(), n);
	DispatchDirectOp dd; dd.x = 4; dd.y = 2; dd.z = 1; dd.mode = 5;
	Env ae = WithRegs(&g_regs); ae.async_queue = true;
	b.Execute(OpBuf::Make(OpKind::DispatchDirect, dd).View(), ae);
	CHECK_EQ(r.st.calls.back(), std::string("dispatch 4 2 1 m=5 ia=0 async=1"));
	DispatchIndirectOp dx; dx.args_addr = 0x9000;
	b.Execute(OpBuf::Make(OpKind::DispatchIndirect, dx).View(), WithRegs(&g_regs));
	CHECK_EQ(r.st.calls.back(), std::string("dispatch 1 1 1 m=0 ia=9000 async=0"));
}

void TestIndirectAndInstances() {
	Rig r;
	Back b(Fake::Table(), Fake::PortsTable(), Opt());
	b.BeginSubmission();
	// native: renderer encodes it; a later draw inherits the instance count the record holds (read at that draw)
	DrawIndirectOp di; di.args_base = 0x20000; di.data_offset = 0x40; di.index_base_addr = 0; di.flags = IndirectFlagSetInstances; di.num_instances = 5; di.max_count_or_count = 0;
	b.Execute(OpBuf::Make(OpKind::DrawIndirect, di).View(), WithRegs(&g_regs));
	CHECK_EQ(CountCalls(r.st, "draw_indirect a=20040 s=16 m=1"), size_t {1});
	uint32_t rec[4] = {10, 7, 0, 0};
	Fake::Wr(0x20040, rec, 16);
	DrawAutoOp da; da.vertex_count = 3;
	b.Execute(OpBuf::Make(OpKind::DrawAuto, da, nullptr, 0, FlagInheritInstances).View(), WithRegs(&g_regs));
	CHECK_EQ(r.st.calls.back(), std::string("draw_auto id=1 v=3 i=7 fv=0 fi=0 oa=0"));
	CHECK_EQ(b.InstancesKnown(), 7u);
	// CPU path: the renderer refuses; records are read after a settle and expanded
	r.st.draw_indirect_ok = false;
	r.st.calls.clear();
	uint32_t irec[5] = {6, 3, 2, static_cast<uint32_t>(-1), 9};
	Fake::Wr(0x30000, irec, 20);
	DrawIndirectOp ix; ix.args_base = 0x30000; ix.flags = IndirectFlagIndexed; ix.index_base_addr = 0x8000; ix.index_type_and_size = 0; ix.index_buffer_size = 4; ix.max_count_or_count = 0;
	b.Execute(OpBuf::Make(OpKind::DrawIndirect, ix).View(), WithRegs(&g_regs));
	CHECK(r.st.calls.size() >= 3);
	CHECK_EQ(r.st.calls[0], std::string("draw_indirect a=30000 s=20 m=1 c=0 ix=1"));
	CHECK_EQ(r.st.calls[1], std::string("on_cpu_read 30000 20"));
	CHECK_EQ(r.st.calls.back(), std::string("draw_index id=1 n=4 a=8004 i=3 t=0 bv=-1 fi=9 oa=1")); // clamped to INDEX_BUFFER_SIZE, start_index*2 bytes
	CHECK_EQ(b.InstancesKnown(), 3u);
	// null page: skipped, never read, counted
	const auto skipped = stats::Global().Get(stats::Ctr::IndirectSkipped);
	r.st.calls.clear();
	DrawIndirectOp nul; nul.args_base = 0; nul.data_offset = 0x10;
	b.Execute(OpBuf::Make(OpKind::DrawIndirect, nul).View(), WithRegs(&g_regs));
	CHECK(r.st.calls.empty());
	CHECK_EQ(stats::Global().Get(stats::Ctr::IndirectSkipped), skipped + 1);
	// multi, CPU path with a count buffer
	uint32_t cnt = 2; Fake::Wr(0x31000, &cnt, 4);
	uint32_t recs[8] = {3, 1, 0, 0, 5, 2, 1, 1};
	Fake::Wr(0x32000, recs, 32);
	DrawIndirectOp m; m.args_base = 0x32000; m.max_count_or_count = 8; m.stride = 16; m.count_addr = 0x31000;
	r.st.calls.clear();
	b.Execute(OpBuf::Make(OpKind::DrawIndirectMulti, m).View(), WithRegs(&g_regs));
	CHECK_EQ(CountCalls(r.st, "draw_auto"), size_t {2});
	// KYTY_INDIRECT_RUNS run of 3 DRAW_INDIRECT packets (records 3) that the renderer declines: the CPU path draws all three
	// consecutive records (keelreview 12-13: only the first was drawn), and the instance count is the last record's.
	uint32_t run[12] = {3, 1, 0, 0, 4, 2, 0, 0, 5, 6, 0, 0};
	Fake::Wr(0x34000, run, sizeof(run));
	DrawIndirectOp ru; ru.args_base = 0x34000; ru.max_count_or_count = 3; ru.stride = 16;
	r.st.calls.clear();
	b.Execute(OpBuf::Make(OpKind::DrawIndirect, ru).View(), WithRegs(&g_regs));
	CHECK_EQ(CountCalls(r.st, "draw_indirect a=34000 s=16 m=3"), size_t {1});
	CHECK_EQ(CountCalls(r.st, "draw_auto"), size_t {3});
	CHECK_EQ(CountCalls(r.st, "draw_auto id=1 v=3 i=1"), size_t {1});
	CHECK_EQ(CountCalls(r.st, "draw_auto id=1 v=4 i=2"), size_t {1});
	CHECK_EQ(CountCalls(r.st, "draw_auto id=1 v=5 i=6"), size_t {1});
	CHECK_EQ(b.InstancesKnown(), 6u);
	// a single packet (records 0) still draws one record
	r.st.calls.clear();
	DrawIndirectOp one; one.args_base = 0x34000; one.data_offset = 16;
	b.Execute(OpBuf::Make(OpKind::DrawIndirect, one).View(), WithRegs(&g_regs));
	CHECK_EQ(CountCalls(r.st, "draw_auto"), size_t {1});
	CHECK_EQ(CountCalls(r.st, "draw_auto id=1 v=4 i=2"), size_t {1});
}

void TestEndOfPipeSchedules() {
	for (auto sched : {Fake::Schedule::Immediate, Fake::Schedule::OneLate, Fake::Schedule::NLate}) {
		Rig r(sched);
		Back b(Fake::Table(), Fake::PortsTable(), Opt());
		b.BeginSubmission();
		Env e = WithRegs(&g_regs); e.event_id = 0x21;
		b.Execute(OpBuf::Make(OpKind::EndOfPipe, Eop(2, 0x2f, 0, 6, 4, 2, 0x5000, 0xabcd)).View(), e);
		CHECK_EQ(Fake::Rd(0x5000, 4), uint64_t {0}); // guest does not see the label before the tick completed
		CHECK_EQ(r.st.calls.back(), std::string("barrier 0"));
		CHECK_EQ(r.st.events.size() <= 3, true);
		Fake::Flush(FlushCause::SliceEnd, true);
		Fake::CompleteAll();
		CHECK_EQ(Fake::Rd(0x5000, 4), uint64_t {0xabcd});
		// order: write, wake, interrupt
		CHECK_EQ(r.st.events.size(), size_t {3});
		if (r.st.events.size() == 3) {
			CHECK(r.st.events[0].rfind("write 5000 4", 0) == 0);
			CHECK(r.st.events[1].rfind("wake 5000", 0) == 0);
			CHECK_EQ(r.st.events[2], std::string("interrupt 33 9"));
		}
	}
}

void TestEopNoLabelPaths() {
	Rig r;
	Back b(Fake::Table(), Fake::PortsTable(), Opt());
	Env e = WithRegs(&g_regs);
	// clock label takes the reference clock at record time
	b.Execute(OpBuf::Make(OpKind::EndOfPipe, Eop(4, 0x2f, 0, 0, 8, 0, 0x6000, 0)).View(), e);
	Fake::CompleteAll();
	CHECK_EQ(Fake::Rd(0x6000, 8), uint64_t {1010});
	// GDS label: drained, read, written now
	b.Execute(OpBuf::Make(OpKind::EndOfPipe, Eop(1, 0x2f, 0, 6, 4, 0, 0x7000, (2u << 16) | 4)).View(), e);
	CHECK_EQ(Fake::Rd(0x7000, 4), uint64_t {0xc0de0004});
	CHECK_EQ(Fake::Rd(0x7004, 4), uint64_t {0xc0de0005});
	// undecodable packet: counted, nothing executed
	size_t n = r.st.calls.size();
	const auto bad = stats::Global().Get(stats::Ctr::BadPackets);
	b.Execute(OpBuf::Make(OpKind::EndOfPipe, Eop(3, 0x2f, 0, 6, 4, 0)).View(), e);
	CHECK_EQ(r.st.calls.size(), n);
	CHECK_EQ(stats::Global().Get(stats::Ctr::BadPackets), bad + 1);
}

void TestReleaseMemFlushBatch() {
	Rig r;
	Options o = Opt(); o.eop_flush_batch = 2;
	Back b(Fake::Table(), Fake::PortsTable(), o);
	ReleaseMemOp rm; rm.body[0] = 0x28; rm.body[1] = 2u << 24; rm.body[6] = 1; // interrupt only, no barrier
	auto op = OpBuf::Make(OpKind::ReleaseMem, rm);
	b.Execute(op.View(), WithRegs(&g_regs));
	CHECK_EQ(r.st.flushes, uint64_t {0});
	b.Execute(op.View(), WithRegs(&g_regs));
	CHECK_EQ(r.st.flushes, uint64_t {1}); // every 2nd
	// inside an open pass the optional flush is skipped and counted
	std::atomic<uint64_t> t {1}, gt {0}; bool pass = true; uint64_t serial = 0;
	StreamLink link; link.tick = &t; link.gpu_tick = &gt; link.pass_open = &pass; link.pass_serial = &serial;
	b.SetLink(&link);
	b.Execute(op.View(), WithRegs(&g_regs)); b.Execute(op.View(), WithRegs(&g_regs));
	CHECK_EQ(r.st.flushes, uint64_t {1});
	pass = false;
	b.Execute(op.View(), WithRegs(&g_regs));
	CHECK_EQ(r.st.flushes, uint64_t {2}); // taken at the next boundary
}

void TestWriteData() {
	Rig r;
	Back b(Fake::Table(), Fake::PortsTable(), Opt());
	Env e = WithRegs(&g_regs);
	uint32_t v[2] = {0x11, 0x22};
	WriteDataOp w; w.dst = 0x8000; w.dw_num = 2; w.write_control = 0;
	b.Execute(OpBuf::Make(OpKind::WriteData, w, v, 8).View(), e);
	CHECK_EQ(Fake::Rd(0x8000, 4), uint64_t {0x11}); CHECK_EQ(Fake::Rd(0x8004, 4), uint64_t {0x22});
	// one address: the last dword lands
	w.dst = 0x8100; w.write_control = 1u << 16;
	b.Execute(OpBuf::Make(OpKind::WriteData, w, v, 8).View(), e);
	CHECK_EQ(Fake::Rd(0x8100, 4), uint64_t {0x22}); CHECK_EQ(Fake::Rd(0x8104, 4), uint64_t {0});
	// a query clear the renderer takes writes nothing
	r.st.take_query_clear_addrs.push_back(0x8200);
	w.dst = 0x8200; w.write_control = 0;
	b.Execute(OpBuf::Make(OpKind::WriteData, w, v, 8).View(), e);
	CHECK_EQ(Fake::Rd(0x8200, 4), uint64_t {0});
	// the GPU timeline takes it
	r.st.write_data_ok = true;
	w.dst = 0x8300;
	b.Execute(OpBuf::Make(OpKind::WriteData, w, v, 8).View(), e);
	CHECK_EQ(Fake::Rd(0x8300, 4), uint64_t {0});
	// bad destination selector: counted, ignored
	const auto bad = stats::Global().Get(stats::Ctr::BadPackets);
	w.write_control = 1u << 10; w.dst = 0x8400; r.st.write_data_ok = false;
	b.Execute(OpBuf::Make(OpKind::WriteData, w, v, 8).View(), e);
	CHECK_EQ(stats::Global().Get(stats::Ctr::BadPackets), bad + 1);
}

void TestDmaEventsClock() {
	Rig r;
	Back b(Fake::Table(), Fake::PortsTable(), Opt());
	Env e = WithRegs(&g_regs);
	DmaDataOp d; d.dst = 0x100; d.src = 0xdead0001; d.num_bytes = 64; d.src_sel = 2; d.dst_sel = 0;
	b.Execute(OpBuf::Make(OpKind::DmaData, d).View(), e);
	CHECK_EQ(r.st.calls.back(), std::string("fill 100 64 3735879681 gds=0"));
	d.src_sel = 0; d.src = 0x200; d.dst_sel = 1; d.dst = 0x10;
	b.Execute(OpBuf::Make(OpKind::DmaData, d).View(), e);
	CHECK_EQ(r.st.calls.back(), std::string("copy 10 200 64 1 0"));
	d.src_sel = 1; d.dst_sel = 1; // GDS to GDS: refused
	size_t n = r.st.calls.size();
	b.Execute(OpBuf::Make(OpKind::DmaData, d).View(), e);
	CHECK_EQ(r.st.calls.size(), n);
	d.dst_sel = 2; d.src_sel = 3; d.num_bytes = 8; // kNowhere
	b.Execute(OpBuf::Make(OpKind::DmaData, d).View(), e);
	CHECK_EQ(r.st.calls.size(), n);
	EventWriteOp ew; ew.event_type = 7;
	b.Execute(OpBuf::Make(OpKind::EventWrite, ew).View(), e);
	CHECK_EQ(r.st.calls.back(), std::string("barrier 3"));
	ew.event_type = 0x10; b.Execute(OpBuf::Make(OpKind::EventWrite, ew).View(), e);
	CHECK_EQ(r.st.calls.back(), std::string("barrier 4"));
	ew.event_type = 0x16; ew.event_index = 0; b.Execute(OpBuf::Make(OpKind::EventWrite, ew).View(), e);
	CHECK_EQ(r.st.calls.back(), std::string("barrier 2"));
	ew.event_type = 0x77; n = r.st.calls.size(); b.Execute(OpBuf::Make(OpKind::EventWrite, ew).View(), e); // unknown: counted, not fatal
	CHECK_EQ(r.st.calls.size(), n);
	ew.event_type = 0x39; ew.event_index = 1; ew.address = 0x900;
	b.Execute(OpBuf::Make(OpKind::EventWrite, ew).View(), e);
	b.Execute(OpBuf::Make(OpKind::EventWrite, ew).View(), e);
	CHECK_EQ(Fake::Rd(0x900, 8), uint64_t {(1ull << 63) | 1});
	ReferenceClockOp rc; rc.dst = 0xa00; rc.num_bytes = 8;
	b.Execute(OpBuf::Make(OpKind::ReferenceClock, rc).View(), e);
	CHECK_EQ(Fake::Rd(0xa00, 8), uint64_t {1010});
}

static uint64_t g_lod_dst = 0; static uint32_t g_lod_size = 0, g_lod_ctl = 0; static int g_lod_calls = 0;
void TestLodStats() {
	Rig r; Env e = WithRegs(nullptr);
	Fake::Wr(0xc000, "\x55\x55\x55\x55\x55\x55\x55\x55", 8);
	LodStatsOp op; op.body[0] = 64; op.body[1] = 0xc000u | 0x3f; op.body[2] = 0; op.body[3] = 0x80000u;
	{ Options o = Opt(); o.lod_stats_gpu = false; Back b(Fake::Table(), Fake::PortsTable(), o); // fallback: zero fill, 64-byte aligned dst
	  b.Execute(OpBuf::Make(OpKind::LodStats, op).View(), e);
	  CHECK_EQ(Fake::Rd(0xc000, 8), uint64_t {0}); }
	static Keel::Renderer rr; rr = *Fake::Table();
	rr.lod_report = [](uint64_t d, uint32_t s, uint32_t c) { g_lod_dst = d; g_lod_size = s; g_lod_ctl = c; g_lod_calls++; };
	{ Options o = Opt(); o.lod_stats_gpu = true; Back b(&rr, Fake::PortsTable(), o); // gpu: the renderer reports, nothing written
	  Fake::Wr(0xc000, "\x55\x55\x55\x55\x55\x55\x55\x55", 8);
	  b.Execute(OpBuf::Make(OpKind::LodStats, op).View(), e);
	  CHECK_EQ(g_lod_calls, 1); CHECK_EQ(g_lod_dst, uint64_t {0xc000}); CHECK_EQ(g_lod_size, 64u); CHECK_EQ(g_lod_ctl, 0x80000u);
	  CHECK_EQ(Fake::Rd(0xc000, 8), uint64_t {0x5555555555555555ull}); }
}

void TestMemSemaphore() {
	Rig r; Back b(Fake::Table(), Fake::PortsTable(), Opt()); Env e = WithRegs(nullptr);
	MemSemaphoreOp w; w.counter_addr = 0xb00; w.signal = 0;
	auto out = b.Execute(OpBuf::Make(OpKind::MemSemaphore, w).View(), e);
	CHECK(out.result.suspended);                       // counter 0: the wait suspends
	MemSemaphoreOp sg; sg.counter_addr = 0xb00; sg.signal = 1;
	b.Execute(OpBuf::Make(OpKind::MemSemaphore, sg).View(), e); b.Execute(OpBuf::Make(OpKind::MemSemaphore, sg).View(), e);
	CHECK_EQ(Fake::Rd(0xb00, 4), uint64_t {2});        // signals add
	out = b.Execute(OpBuf::Make(OpKind::MemSemaphore, w).View(), e);
	CHECK(!out.result.suspended); CHECK_EQ(Fake::Rd(0xb00, 4), uint64_t {1}); // a wait takes one
	sg.write = 1; b.Execute(OpBuf::Make(OpKind::MemSemaphore, sg).View(), e);
	CHECK_EQ(Fake::Rd(0xb00, 4), uint64_t {1});        // signal with write sets to 1
	CHECK(IsLockstep(OpKind::MemSemaphore)); CHECK_EQ(std::string(OpKindName(OpKind::MemSemaphore)), std::string("MemSemaphore"));
}

void TestReadGuestForCp() {
	Rig r;
	Back b(Fake::Table(), Fake::PortsTable(), Opt());
	uint32_t v = 0x1234; Fake::Wr(0x500, &v, 4);
	CHECK_EQ(b.ReadGuestForCp<uint32_t>(0x500), 0x1234u);
	CHECK_EQ(r.st.calls[0], std::string("on_cpu_read 500 4")); // settle first,
	CHECK_EQ(r.st.calls[1], std::string("copy_out 500 4"));    // then read
}

// Same op stream under three schedules: what the recorder asked of the renderer and the final memory are equal; effects keep their order.
std::map<std::string, std::vector<std::string>> PerAddress(const std::vector<std::string>& ev) {
	std::map<std::string, std::vector<std::string>> m;
	for (auto& e : ev) {
		const auto sp = e.find(' ');
		const auto sp2 = e.find(' ', sp + 1);
		m[e.rfind("interrupt", 0) == 0 ? "interrupts" : e.substr(sp + 1, sp2 - sp - 1)].push_back(e);
	}
	return m;
}
void RunMixed(Fake::State& st, Back& b) {
	Env e = WithRegs(&g_regs); e.event_id = 0x20;
	b.BeginSubmission();
	for (int frame = 0; frame < 3; frame++) {
		for (int i = 0; i < 5; i++) {
			DrawIndexOp di; di.index_addr = 0x4000 + i; di.index_count = 3 + i; di.instance_count = 1;
			b.Execute(OpBuf::Make(OpKind::DrawIndex, di).View(), e);
		}
		DispatchDirectOp dd; dd.x = frame + 1; dd.y = 1; dd.z = 1;
		b.Execute(OpBuf::Make(OpKind::DispatchDirect, dd).View(), e);
		b.Execute(OpBuf::Make(OpKind::EndOfPipe, Eop(2, 0x2f, 0, 6, 4, 2, 0x5000 + 16u * frame, 100 + frame)).View(), e);
		uint32_t wv = 7 + frame; WriteDataOp w; w.dst = 0x6000 + 4u * frame; w.dw_num = 1;
		b.Execute(OpBuf::Make(OpKind::WriteData, w, &wv, 4).View(), e);
		b.Execute(OpBuf::Make(OpKind::EndOfPipe, Eop(4, 0x2f, 0, 0, 8, 0, 0x7000 + 16u * frame, 0)).View(), e);
		ReleaseMemOp rm; rm.body[0] = 0x2f; rm.body[1] = (1u << 29) | (2u << 24); rm.body[2] = 0x8000 + 16u * frame; rm.body[4] = 500 + frame; rm.body[6] = 3;
		b.Execute(OpBuf::Make(OpKind::ReleaseMem, rm).View(), e);
		Fake::Flush(FlushCause::SliceEnd, true);
	}
	Fake::CompleteAll();
	(void)st;
}
void TestScheduleParity() {
	std::vector<std::string> calls0, events0; uint64_t mem0 = 0; bool first = true;
	for (auto sched : {Fake::Schedule::Immediate, Fake::Schedule::OneLate, Fake::Schedule::NLate}) {
		Rig r(sched);
		Back b(Fake::Table(), Fake::PortsTable(), Opt());
		RunMixed(r.st, b);
		uint64_t mem = 0;
		for (auto& kv : r.st.mem) mem = mem * 1099511628211ull + kv.first * 31 + kv.second;
		if (first) { calls0 = r.st.calls; events0 = r.st.events; mem0 = mem; first = false; CHECK(!events0.empty()); }
		else {
			CHECK(r.st.calls == calls0);   // the recorder's call stream does not depend on completion timing
			// A CPU write at record time and a deferred label land in a schedule dependent global order; per address and for
			// interrupts the order is fixed.
			CHECK(PerAddress(r.st.events) == PerAddress(events0));
			CHECK_EQ(mem, mem0);
		}
		CHECK_EQ(r.st.deferred.size(), size_t {0});
	}
}

// Named regressions (sched asks, design 3.2 rule 4): e289d19e5 a submission that ends inside a pass carries its recording to the next
// graphics slice; 10cc20d71 family: a slice end in a pass holds its flush, the next ask with nothing recorded since is "idle", a held
// flush is released before the recorder sleeps; 5ddd62288 optional submits are not taken inside a pass.
void TestCarryAndHold() {
	Rig r;
	Back b(Fake::Table(), Fake::PortsTable(), Opt());
	std::atomic<uint64_t> t {1}, gt {0}; bool pass = true; uint64_t serial = 0;
	StreamLink link; link.tick = &t; link.gpu_tick = &gt; link.pass_open = &pass; link.pass_serial = &serial;
	b.SetLink(&link);
	// carry
	b.BeginSubmission();
	b.EndSubmission();
	CHECK(b.CarryPending());
	b.BeginSubmission(); // the next graphics slice continues it: nothing flushed
	CHECK(b.CarryPending());
	CHECK_EQ(r.st.flushes, uint64_t {0});
	b.FlushCarry();
	CHECK(!b.CarryPending());
	CHECK_EQ(r.st.flushes, uint64_t {1});
	b.FlushCarry(); // idempotent
	CHECK_EQ(r.st.flushes, uint64_t {1});
	pass = false;
	b.EndSubmission(); // ended outside a pass: no carry
	CHECK(!b.CarryPending());
	// hold: Hold is remembered; with the activity counter unchanged the next ask is idle; a Commit answer ends the hold
	r.st.slice_answer = FlushAnswer::Hold; r.st.activity = 5;
	CHECK(b.SliceEnd() == FlushAnswer::Hold);
	CHECK(b.HeldFlushPending());
	CHECK(b.SliceEnd() == FlushAnswer::Hold);   // asked again at once
	CHECK(r.st.slice_idle_asked.size() == 2 && !r.st.slice_idle_asked[0] && r.st.slice_idle_asked[1]);
	r.st.activity = 6;                            // something was recorded since: not idle
	b.SliceEnd();
	CHECK(!r.st.slice_idle_asked.back());
	const uint64_t before = r.st.flushes;
	b.ReleaseHeld();                              // released before the recorder sleeps
	CHECK(!b.HeldFlushPending());
	CHECK_EQ(r.st.flushes, before + 1);
	b.ReleaseHeld();                              // nothing held: nothing happens
	CHECK_EQ(r.st.flushes, before + 1);
	r.st.slice_answer = FlushAnswer::Hold; b.SliceEnd();
	r.st.slice_answer = FlushAnswer::Commit; b.SliceEnd();
	CHECK(!b.HeldFlushPending());
	r.st.slice_answer = FlushAnswer::Wait; b.SliceEnd(); // Wait: unchanged
	CHECK(!b.HeldFlushPending());
	r.st.slice_answer = FlushAnswer::Hold; b.SliceEnd();
	b.MaybeFlush(FlushCause::Other, true);        // any real flush ends the hold
	CHECK(!b.HeldFlushPending());
}

// ---- stats ----------------------------------------------------------------------------------------------------------------
struct HookLog { static inline std::vector<std::string> v; };
void TestStats() {
	// scope hook: enter/leave nest in order and carry the region (CpGaps-backed in keel_gpu)
	static const stats::ScopeHook hook {
		[](stats::Region r, void*) { HookLog::v.push_back(std::string("+") + stats::RegionName(r)); },
		[](void*) { HookLog::v.push_back("-"); }, [] { HookLog::v.push_back("frame"); }, [] { HookLog::v.push_back("attach"); }};
	stats::SetScopeHook(&hook);
	{
		stats::Scope a(stats::Region::DrawOp);
		{ stats::Scope b(stats::Region::EndOfPipe); }
	}
	stats::NoteFrame(); stats::AttachRecorderThread();
	CHECK((HookLog::v == std::vector<std::string> {"+drawop", "+eop", "-", "-", "frame", "attach"}));
	stats::SetScopeHook(nullptr);
	{ stats::Scope off(stats::Region::DrawOp); } // no hook: nothing recorded
	CHECK_EQ(HookLog::v.size(), size_t {6});
	// the names the parsers in tools-host match, and Kyty's ExecuteOp scope per op kind
	CHECK_EQ(std::string(stats::RegionName(stats::RegionOf(OpKind::DrawIndirect))), std::string("drawop"));
	CHECK_EQ(std::string(stats::RegionName(stats::RegionOf(OpKind::ReleaseMem))), std::string("eop"));
	CHECK_EQ(std::string(stats::RegionName(stats::RegionOf(OpKind::DmaData))), std::string("dma"));
	CHECK_EQ(std::string(stats::RegionName(stats::RegionOf(OpKind::WaitFlipDone))), std::string("wait"));
	CHECK_EQ(std::string(stats::RegionName(stats::RegionOf(OpKind::Predication))), std::string("otherop"));
	CHECK_EQ(std::string(stats::RegionName(stats::Region::Idle)), std::string("idle"));
	CHECK_EQ(std::string(stats::RegionName(stats::Region::Starved)), std::string("starved"));
	// meter: exclusive time, nesting
	stats::Meter m;
	m.Enter(stats::Slot::Own, 100);
	m.Enter(stats::Slot::Renderer, 200);
	m.Enter(stats::Slot::WaitTick, 250);
	m.Leave(400);
	m.Leave(500);
	m.Flush(600);
	CHECK_EQ(m.Ns(stats::Slot::Own), uint64_t {100 + 100});
	CHECK_EQ(m.Ns(stats::Slot::Renderer), uint64_t {50 + 100});
	CHECK_EQ(m.Ns(stats::Slot::WaitTick), uint64_t {150});
	// the line
	stats::Counters c;
	stats::Meter rec, par;
	rec.Enter(stats::Slot::Renderer, 1); rec.Leave(2'000'001); par.Enter(stats::Slot::Own, 1); par.Leave(1'000'001);
	for (int i = 0; i < 10; i++) c.Add(stats::Ctr::Ops, 100);
	c.frames = 10;
	char line[768];
	stats::Snapshot z;
	stats::FormatStatsLine(stats::Take(c, rec, par), z, line, sizeof line);
	std::string s = line;
	CHECK(s.rfind("KeelCp 10f: rec own 0.000 renderer 0.200", 0) == 0);
	CHECK(s.find("parse 0.100 ms/f | ops/f 100.0") != std::string::npos);
	stats::FormatStatsLine(z, z, line, sizeof line);
	CHECK_EQ(std::string(line), std::string("KeelCp 0f"));
	stats::FormatSummary(c, line, sizeof line);
	CHECK(std::string(line).rfind("ops 1000 draws 0", 0) == 0);
	// counters by op kind
	c.NoteOp(OpKind::DrawIndex); c.NoteOp(OpKind::DrawIndex);
	CHECK_EQ(c.ops_by_kind[static_cast<size_t>(OpKind::DrawIndex)].load(), uint64_t {2});
	// ReportFrame prints every N frames
	static int printed = 0;
	stats::Global().Reset();
	for (int i = 0; i < 25; i++) stats::ReportFrame(10, [](const char*) { printed++; });
	CHECK_EQ(printed, 2);
}

// The text the parsers expect from a CpGaps line is produced by Kyty's CpGaps (unchanged, reused through the hook). What the back
// owns is that every Region name appears in the CpGaps category list the parsers know.
void TestParserCategoryNames() {
	const char* known[] = {"drawop", "disp.other", "eop", "eventwrite", "writedata", "dma", "wait", "flip", "otherop", "resolver", "starved", "service", "slice", "flush", "idle", "blocked", "recorder"};
	for (size_t i = 0; i < static_cast<size_t>(stats::Region::Count); i++) CHECK_EQ(std::string(stats::RegionName(static_cast<stats::Region>(i))), std::string(known[i]));
}
} // namespace

int main() {
	TestDecodeEop();
	TestDecodeReleaseMem();
	TestFlushPolicy();
	TestDraws();
	TestIndirectAndInstances();
	TestEndOfPipeSchedules();
	TestEopNoLabelPaths();
	TestReleaseMemFlushBatch();
	TestWriteData();
	TestDmaEventsClock();
	TestReadGuestForCp();
	TestMemSemaphore();
	TestLodStats();
	TestScheduleParity();
	TestCarryAndHold();
	TestStats();
	TestParserCategoryNames();
	return Finish("cp_back_test");
}
