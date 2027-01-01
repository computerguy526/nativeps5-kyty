// SPDX-License-Identifier: GPL-2.0-only
// keel_cp front: one test per packet family / named case, on synthetic streams (no Kyty object, no renderer).
#include "../check.h"
#include "front_test_util.h"

using namespace Keel::Cp;
using namespace Keel::Cp::ftest;

static bool SameCtx(const Front& a, const Front& b) { return std::memcmp(&a.State().ctx, &b.State().ctx, sizeof(a.State().ctx)) == 0; }
static bool SameSh(const Front& a, const Front& b) { return std::memcmp(&a.State().sh, &b.State().sh, sizeof(a.State().sh)) == 0; }

static void Fillers() {
	Rig r;
	Words w = {0x80000000u, 0xffff1000u /* one-word NOP reservation */, Hdr(3, 0x10), 1, 2};
	CHECK(r.Run(w));
	CHECK_EQ(r.sink.ops.size(), 0u);
	CHECK_EQ(r.exec.packets, 3u);
}

static void RegisterWritesAndDirty() {
	Rig r;
	Words w = SetSh(0x0C, {0x1234, 0x5678});       // PS user data 0, 1
	Cat(w, SetCx(0x200, {0x6}));                   // DB_DEPTH_CONTROL
	Cat(w, DrawAuto(6));
	Cat(w, DrawAuto(3));                           // nothing written in between
	CHECK(r.Run(w));
	CHECK_EQ(r.sink.ops.size(), 2u);
	CHECK(r.sink.ops[0].Kind() == OpKind::DrawAuto && r.sink.ops[1].Kind() == OpKind::DrawAuto);
	CHECK_EQ(r.front.State().sh.GetPs().ps_user_sgpr.value[0], 0x1234u);
	CHECK_EQ(r.front.State().sh.GetPs().ps_user_sgpr.value[1], 0x5678u);
	CHECK(r.sink.ops[0].h.dirty == ~0ull);          // a stream start sets every group
	CHECK_EQ(r.sink.ops[1].h.dirty, 0ull);          // nothing changed between the two draws
	CHECK((r.sink.ops[0].h.flags & FlagHasSnapshot) != 0);
	CHECK_EQ(r.front.State().serial, 2u);
	CHECK_EQ(r.sink.ops[0].As<DrawAutoOp>().vertex_count, 6u);
	// a second stream on the same front: all bits again, then exactly the groups written
	Words w2 = SetCx(0x200, {0x2});
	Cat(w2, DrawAuto());
	Cat(w2, SetSh(0x0C, {1}));
	Cat(w2, DrawAuto());
	r.sink.ops.clear();
	CHECK(r.Run(w2));
	CHECK(r.sink.ops[0].h.dirty == ~0ull);
	CHECK_EQ(r.sink.ops[1].h.dirty, uint64_t {1} << kGroupUdPs);
	// the depth control write alone
	Rig q;
	Words w3 = DrawAuto();
	Cat(w3, SetCx(0x200, {0x2}));
	Cat(w3, DrawAuto());
	CHECK(q.Run(w3));
	CHECK_EQ(q.sink.ops[1].h.dirty, uint64_t {1} << kGroupDepthStencil);
}

static void WaitIsLockstep() {
	Rig r;
	uint32_t mem = 0;
	Words w = WaitRegMem32(&mem, 1);
	Cat(w, DrawAuto());
	CHECK(!r.Run(w));                                // suspended at the wait
	CHECK_EQ(r.sink.ops.size(), 1u);
	CHECK(r.sink.ops[0].Kind() == OpKind::WaitRegMem);
	CHECK(!r.front.Step(r.exec));                    // stepping again re-emits the op (no answer yet)
	CHECK_EQ(r.sink.ops.size(), 2u);
	r.front.Answer(OpKind::WaitRegMem, 1);           // the wait passed
	CHECK(r.front.Run(r.exec));
	CHECK_EQ(r.sink.ops.size(), 3u);                 // no new wait op, then the draw
	CHECK(r.sink.ops[2].Kind() == OpKind::DrawAuto);
	CHECK_EQ(r.sink.ops[0].As<WaitRegMemOp>().size, 4u);
}

static void SetBaseAcrossReset() { // 85a4d56c9: the indirect-args bases survive a CP reset (rc65 died on a base set in an earlier buffer)
	Rig r;
	Words w = SetBase(0x20000, false);
	Cat(w, SetBase(0x30000, true));
	CHECK(r.Run(w));
	CHECK_EQ(r.front.State().indirect.draw_base, 0x20000ull);
	CHECK_EQ(r.front.State().indirect.dispatch_base, 0x30000ull);
	for (const Words& reset : {DispatchReset(), ClearState()}) {
		Words d = reset;
		Cat(d, DrawIndirect(8));
		r.sink.ops.clear();
		CHECK(r.Run(d));
		CHECK_EQ(r.front.State().indirect.draw_base, 0x20000ull);
		CHECK_EQ(r.sink.ops.size(), 1u);
		CHECK(r.sink.ops[0].Kind() == OpKind::DrawIndirect);
		CHECK_EQ(r.sink.ops[0].As<DrawIndirectOp>().args_base, 0x20000ull);
	}
	// a Reset does clear registers and the index state, and marks everything dirty
	Words x = SetCx(0x200, {2});
	Cat(x, DispatchReset());
	Cat(x, DrawAuto());
	r.sink.ops.clear();
	CHECK(r.Run(x));
	CHECK(r.sink.ops[0].h.dirty == ~0ull);
}

static void NullPageIndirect() { // dd99a0464: a base in the null page (or 0) is "no base": skipped, counted, never fatal
	for (uint64_t base : {0x0ull, 0x20ull, 0xfff8ull}) {
		Rig r;
		Words w = SetBase(base, false);
		Cat(w, DrawIndirect(0));
		Cat(w, DrawAuto());
		CHECK(r.Run(w));
		CHECK_EQ(r.sink.Count(OpKind::DrawIndirect), 0u);
		CHECK_EQ(r.sink.Count(OpKind::DrawAuto), 1u);
		CHECK_EQ(r.front.State().indirect.skipped_draws, 1u);
		CHECK(r.front.State().instances_known); // the skipped draw did not consume the instance state
	}
	Rig ok; Words w = SetBase(0x10000, false); Cat(w, DrawIndirect(0)); CHECK(ok.Run(w)); CHECK_EQ(ok.sink.Count(OpKind::DrawIndirect), 1u);
}

static void NumInstancesFrontView() {
	Rig r;
	Words w = {Hdr(2, 0x2F), 3};
	Cat(w, DrawAuto());               // known: the count travels in the op
	Cat(w, SetBase(0x10000, false));
	Cat(w, DrawIndirect(0));          // applies the pending count, then the count is back state
	Cat(w, DrawAuto());               // unknown now: inherits
	CHECK(r.Run(w));
	CHECK_EQ(r.sink.ops.size(), 3u);
	CHECK_EQ(r.sink.ops[0].As<DrawAutoOp>().instance_count, 3u);
	CHECK((r.sink.ops[0].h.flags & FlagInheritInstances) == 0);
	const auto ind = r.sink.ops[1].As<DrawIndirectOp>();
	CHECK((ind.flags & IndirectFlagSetInstances) != 0 && ind.num_instances == 3u);
	CHECK((r.sink.ops[2].h.flags & FlagInheritInstances) != 0);
}

static void IndirectBuffers() {
	Rig r;
	Words callee = DrawAuto(7);
	Words chain  = DrawAuto(9);
	Words w = {Hdr(4, 0x3F), static_cast<uint32_t>(Addr(callee.data())), static_cast<uint32_t>(Addr(callee.data()) >> 32), static_cast<uint32_t>(callee.size())};
	Cat(w, DrawAuto(1));
	w.insert(w.end(), {Hdr(4, 0x3F), static_cast<uint32_t>(Addr(chain.data())), static_cast<uint32_t>(Addr(chain.data()) >> 32), static_cast<uint32_t>(chain.size()) | (1u << 20)});
	Cat(w, DrawAuto(2)); // never reached: a chain does not return
	CHECK(r.Run(w));
	CHECK_EQ(r.sink.ops.size(), 3u);
	CHECK_EQ(r.sink.ops[0].As<DrawAutoOp>().vertex_count, 7u); // the call
	CHECK_EQ(r.sink.ops[1].As<DrawAutoOp>().vertex_count, 1u); // back in the caller
	CHECK_EQ(r.sink.ops[2].As<DrawAutoOp>().vertex_count, 9u); // the chain
}

// conformance cpseq_commands_a_shader_wrote (keelonecp 12-13): a callee the GPU still owes is read in order (GuestReader::Read)
// and parsed from that copy; one nobody owes is parsed in place without a read. Kyty: CheckCommandBytes -> LockstepRead.
static void CalleeTheGpuOwes() {
	Words callee = DrawAuto(7);                        // what memory holds when the packet is parsed (the GPU has not written yet)
	const Words written = DrawAuto(11);                // what the GPU's write puts there (the ordered read's answer)
	Words chain = DrawAuto(9);
	auto stream = [&] {
		Words w = {Hdr(4, 0x3F), static_cast<uint32_t>(Addr(callee.data())), static_cast<uint32_t>(Addr(callee.data()) >> 32), static_cast<uint32_t>(callee.size())};
		Cat(w, DrawAuto(1));
		w.insert(w.end(), {Hdr(4, 0x3F), static_cast<uint32_t>(Addr(chain.data())), static_cast<uint32_t>(Addr(chain.data()) >> 32), static_cast<uint32_t>(chain.size()) | (1u << 20)});
		return w;
	};
	{ // owed: copy, the caller resumes after it, the chain (not owed) is in place
		Rig r;
		r.reader.owes = [&](uint64_t a, uint64_t n) { return a == Addr(callee.data()) && n == callee.size() * 4u; };
		r.reader.script = {written};
		const Words w = stream();
		CHECK(r.Run(w));
		CHECK_EQ(r.sink.ops.size(), 3u);
		CHECK(r.sink.ops.size() == 3u && r.sink.ops[0].As<DrawAutoOp>().vertex_count == 11u);
		CHECK(r.sink.ops.size() == 3u && r.sink.ops[1].As<DrawAutoOp>().vertex_count == 1u);
		CHECK(r.sink.ops.size() == 3u && r.sink.ops[2].As<DrawAutoOp>().vertex_count == 9u);
		CHECK_EQ(r.reader.calls.size(), size_t {1});
		CHECK_EQ(r.front.CalleeCopies(), uint64_t {1});
	}
	{ // owed chain target: the copy replaces the cursor (no return)
		Rig r;
		r.reader.owes = [&](uint64_t a, uint64_t) { return a == Addr(chain.data()); };
		r.reader.script = {DrawAuto(13)};
		const Words w = stream();
		CHECK(r.Run(w));
		CHECK(r.sink.ops.size() == 3u && r.sink.ops[0].As<DrawAutoOp>().vertex_count == 7u);
		CHECK(r.sink.ops.size() == 3u && r.sink.ops[2].As<DrawAutoOp>().vertex_count == 13u);
	}
	{ // negative controls: nobody owes it -> in place, no read; word off -> in place even when owed
		Rig r;
		const Words w = stream();
		CHECK(r.Run(w));
		CHECK(r.sink.ops.size() == 3u && r.sink.ops[0].As<DrawAutoOp>().vertex_count == 7u);
		CHECK_EQ(r.reader.calls.size(), size_t {0});
		FrontConfig off; off.callee_copy = false;
		Rig q(off);
		q.reader.owes = [](uint64_t, uint64_t) { return true; };
		q.reader.script = {written};
		CHECK(q.Run(w));
		CHECK(q.sink.ops.size() == 3u && q.sink.ops[0].As<DrawAutoOp>().vertex_count == 7u);
		CHECK_EQ(q.front.CalleeCopies(), uint64_t {0});
	}
}

static void RegIndirectOrderAndGarbage() {
	// Reference: the same register written directly.
	Rig direct;
	Words dw = SetCx(0x1B3, {0x7});
	CHECK(direct.Run(dw));
	CHECK(!SameCtx(direct.front, Rig().front)); // the register is modelled

	// 1. The list is read in order: nothing is read before the wait before it has passed.
	uint32_t wait_mem = 0;
	alignas(8) uint32_t list[4] = {0x3f800000u, 5, 0xdeadbeefu, 1}; // garbage: floats / junk in the offset slots
	Rig r;
	Words w = WaitRegMem32(&wait_mem, 1);
	Cat(w, RegsIndirect(0x9F, list, 2));
	CHECK(!r.Run(w));
	CHECK_EQ(r.reader.calls.size(), 0u);          // no look-ahead parse, no read yet
	CHECK(!r.front.Step(r.exec));
	CHECK_EQ(r.reader.calls.size(), 0u);
	r.front.Answer(OpKind::WaitRegMem, 1);
	// 2. Garbage on the first read, the real pairs on the second (the game wrote them meanwhile): read once more, then apply.
	r.reader.script = {{}, {0x1B3, 0x7, 0xffffffffu, 0}};
	CHECK(r.front.Run(r.exec));
	CHECK_EQ(r.reader.calls.size(), 2u);
	CHECK_EQ(r.front.IndirectRereads(), 1u);
	CHECK(SameCtx(r.front, direct.front));
	CHECK_EQ(r.front.IndirectGarbage(), 0u);

	// 3. Still garbage after the re-read: unknown entries are skipped and counted, never fatal, nothing else changes.
	Rig g;
	Words w2 = RegsIndirect(0x9F, list, 2);
	CHECK(g.Run(w2));
	CHECK_EQ(g.reader.calls.size(), 2u);          // exactly one re-read
	CHECK_EQ(g.front.IndirectGarbage(), 1u);
	CHECK(SameCtx(g.front, Rig().front));
	// 4. A clean list is read once.
	alignas(8) uint32_t clean[2] = {0x1B3, 7};
	Rig c;
	Words w3 = RegsIndirect(0x9F, clean, 1);
	CHECK(c.Run(w3));
	CHECK_EQ(c.reader.calls.size(), 1u);
	CHECK(SameCtx(c.front, direct.front));
	CHECK_EQ(c.front.IndirectRereads(), 0u);
	// 5. The SH and UC lists behave the same (garbage skipped, no abort).
	for (uint32_t op : {0x63u, 0x64u}) {
		Rig s; Words w4 = RegsIndirect(op, list, 2);
		CHECK(s.Run(w4));
		CHECK_EQ(s.front.IndirectGarbage(), 1u);
	}
	// 6. SH list with a real entry and a junk entry: the real one lands, the junk one is skipped.
	alignas(8) uint32_t mixed[4] = {0x0C, 0x4321, 0x7fffffffu, 9};
	Rig m; Words w5 = RegsIndirect(0x63, mixed, 2);
	CHECK(m.Run(w5));
	CHECK_EQ(m.front.State().sh.GetPs().ps_user_sgpr.value[0], 0x4321u);
	CHECK_EQ(m.front.IndirectGarbage(), 1u);
}

static void ContextClearDefaults() { // KYTY_CONTEXT_CLEAR_DEFAULTS port
	static const std::pair<uint32_t, uint32_t> defaults[] = {{0x1B3, 7}, {0x3ff, 1} /* unmodelled: skipped */};
	FrontConfig cfg; cfg.context_clear_defaults = defaults;
	Rig d;
	CHECK(d.Run(SetCx(0x1B3, {7})));
	Rig a(cfg);
	Words w = {Hdr(5, 0x10, 0x1A), 0 /* Clear */, 0, 0, 0};
	CHECK(a.Run(w));
	CHECK(SameCtx(a.front, d.front));  // the clear loaded the default
	Rig b;                              // without the table: an empty file
	CHECK(b.Run(w));
	CHECK(SameCtx(b.front, Rig().front));
	// Push, then PushClear is refused by the Kyty rule (fatal); Pop restores
	Rig p(cfg);
	Words s = SetCx(0x1B3, {9});
	Cat(s, Words {Hdr(3, 0x10, 0x1A), 1, 0});  // Push
	Cat(s, Words {Hdr(3, 0x10, 0x1A), 2, 0});  // Pop
	CHECK(p.Run(s));
	Rig e; CHECK(e.Run(SetCx(0x1B3, {9})));
	CHECK(SameCtx(p.front, e.front));
}

static void BadHeader_f04ef148() { // the Rayman rc 65 fault: type 3, opcode 0xF1, 12,367 body words: not a packet
	Words w = DrawAuto(1);
	Cat(w, Words {0xf04ef148u, 0, 0});
	Cat(w, DrawAuto(2));
	Rig r;
	CHECK(r.Run(w));                     // abandons the buffer level, never fatal
	CHECK_EQ(r.sink.Count(OpKind::DrawAuto), 1u);
	CHECK_EQ(r.exec.bad_packets, 1u);
	CHECK_EQ(r.front.BadPolicy().Abandoned(), 1u);
	CHECK(r.reader.settles == 1u);       // settled before the single re-read
	// a race with a writer: the header is fine on the re-read -> resume with the new bytes
	Words w2 = DrawAuto(1); Cat(w2, Words {0xf04ef148u, 5, 0});
	Rig q;
	q.reader.on_settle = [&] { w2[3] = Hdr(3, 0x2d); w2[4] = 77; w2[5] = 0; };
	CHECK(q.Run(w2));
	CHECK_EQ(q.sink.Count(OpKind::DrawAuto), 2u);
	CHECK_EQ(q.sink.ops[1].As<DrawAutoOp>().vertex_count, 77u);
	CHECK_EQ(q.front.BadPolicy().Rereads(), 1u);
	// a call into a bad buffer returns to the caller
	Words bad = {0xf04ef148u, 0, 0};
	Words top = {Hdr(4, 0x3F), static_cast<uint32_t>(Addr(bad.data())), static_cast<uint32_t>(Addr(bad.data()) >> 32), 3};
	Cat(top, DrawAuto(4));
	Rig t;
	CHECK(t.Run(top));
	CHECK_EQ(t.sink.Count(OpKind::DrawAuto), 1u);
	// the named exit after too many abandoned buffers (KEEL_CP_BAD_PACKET=exit: at once)
	decode::BadPacketPolicy exit_now(decode::BadMode::Exit);
	FrontConfig cfg; cfg.bad_policy = &exit_now;
	Rig x(cfg);
	Words wx = {0xf04ef148u, 0, 0};
	CHECK(!x.Run(wx));
	CHECK(x.exec.exit_requested);
}

static void ZeroHeaderIsNotWrittenYet() { // sharpemu idea 2: a zero header means "not written yet", not a filler and not a bad packet
	Words w = DrawAuto(1);
	const size_t at = w.size();
	Cat(w, Words {0, 0, 0});
	Cat(w, DrawAuto(2));
	Rig r;
	CHECK(!r.Run(w));                                   // suspended at the zero word
	CHECK_EQ(r.sink.Count(OpKind::DrawAuto), 1u);
	CHECK_EQ(r.exec.bad_packets, 0u);
	CHECK(!r.front.Step(r.exec));                       // still unwritten
	w[at] = Hdr(3, 0x2d); w[at + 1] = 55; w[at + 2] = 0; // the writer finished the packet
	CHECK(r.front.Run(r.exec));
	CHECK_EQ(r.sink.Count(OpKind::DrawAuto), 3u);
	CHECK_EQ(r.sink.ops[1].As<DrawAutoOp>().vertex_count, 55u);
	// zeros that never get written: after the retries the buffer level is abandoned (counted), the parse ends
	Words z = DrawAuto(1); Cat(z, Words {0, 0, 0});
	Rig q;
	int slices = 0;
	bool done = q.Run(z);
	while (!done && ++slices < 20) done = q.front.Run(q.exec);
	CHECK(slices <= 6 && q.exec.Done());
	CHECK_EQ(q.exec.bad_packets, 1u);
}

static void CondExecAndPredication() {
	Rig r;
	alignas(8) uint32_t cond[4] = {1, 0, 0, 0};
	Words w = {Hdr(5, 0x22), static_cast<uint32_t>(Addr(cond)) & ~3u, static_cast<uint32_t>(Addr(cond) >> 32), 0, 1}; // guards 1 dword
	Cat(w, DrawAuto(1));
	Cat(w, DrawAuto(2));
	CHECK(!r.Run(w));
	CHECK(r.sink.ops.back().Kind() == OpKind::CondExec);
	r.front.Answer(OpKind::CondExec, 0); // condition zero: the guarded packets are skipped
	CHECK(r.front.Run(r.exec));
	CHECK(r.sink.Count(OpKind::DrawAuto) <= 1);
}

static void ConstRam() {
	Rig r;
	alignas(8) uint32_t dst[8] = {};
	Words w = {Hdr(4, 0x81), 16, 0xa, 0xb};          // WRITE_CONST_RAM two dwords at byte offset 16
	w.insert(w.end(), {Hdr(5, 0x83), 16, 2, static_cast<uint32_t>(Addr(dst)), static_cast<uint32_t>(Addr(dst) >> 32)}); // DUMP_CONST_RAM
	CHECK(r.Run(w));
	CHECK_EQ(r.sink.ops.size(), 1u);
	CHECK(r.sink.ops[0].Kind() == OpKind::DumpConstRam);
	CHECK_EQ(r.sink.ops[0].h.data_size, 8u);
	uint32_t got[2]; std::memcpy(got, r.sink.ops[0].data.data(), 8);
	CHECK(got[0] == 0xa && got[1] == 0xb);
}

static void MemSemaphoreOnComputeOnly() {
	alignas(8) uint64_t counter = 0;
	const auto lo = static_cast<uint32_t>(Addr(&counter)), hi = static_cast<uint32_t>(Addr(&counter) >> 32);
	Words sig = {Hdr(4, 0x39), lo, hi, 6u << 29}, wait = {Hdr(4, 0x39), lo, hi, 7u << 29};
	Rig gfx; CHECK(gfx.Run(sig)); CHECK_EQ(gfx.sink.ops.size(), 0u); CHECK_EQ(gfx.front.Unsupported(), 1u); // Kyty: only a direct (compute) front
	Rig cs({}, 0x20);
	CHECK(!cs.Run(sig));                                   // lockstep like a wait: the back answers (signal: not suspended)
	cs.front.Answer(OpKind::MemSemaphore, 0); CHECK(cs.front.Run(cs.exec));
	CHECK(cs.sink.ops.size() == 1 && cs.sink.ops[0].Kind() == OpKind::MemSemaphore);
	CHECK_EQ(cs.sink.ops[0].As<MemSemaphoreOp>().signal, 1u);
	Words both = wait; Cat(both, DrawAuto());
	Rig w({}, 0x20);
	CHECK(!w.Run(both));                                   // a wait is lockstep: suspended until answered
	CHECK_EQ(w.sink.ops[0].As<MemSemaphoreOp>().signal, 0u);
	w.front.Answer(OpKind::MemSemaphore, 0);
	CHECK(w.front.Run(w.exec));
	CHECK_EQ(w.sink.ops.size(), 2u);
}

int main() {
	MemSemaphoreOnComputeOnly();
	ZeroHeaderIsNotWrittenYet();
	Fillers();
	RegisterWritesAndDirty();
	WaitIsLockstep();
	SetBaseAcrossReset();
	NullPageIndirect();
	NumInstancesFrontView();
	IndirectBuffers();
	CalleeTheGpuOwes();
	RegIndirectOrderAndGarbage();
	ContextClearDefaults();
	BadHeader_f04ef148();
	CondExecAndPredication();
	ConstRam();
	return Finish("cp_front_test");
}
