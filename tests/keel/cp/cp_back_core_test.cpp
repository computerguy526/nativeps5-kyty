// SPDX-License-Identifier: GPL-2.0-only
// keel_cp back with the real cores (labels / waits / flip) behind EngineCore, against the fake renderer under three completion
// schedules. Synthetic data only.
#include <atomic>
#include <cstdarg>
#include <map>
#include <string>

#include "../check.h"
#include "fake_renderer.h"
#include "keel/cp/back.h"
#include "keel/cp/back_ports.h"
#include "keel/cp/stats.h"
#include "keel/stall.h"

using namespace Keel;
using namespace Keel::Cp;
using namespace Keel::Cp::back;

namespace {
struct OpBuf {
	OpHeader h {}; alignas(8) uint8_t payload[256] {}; std::vector<uint8_t> data;
	template <typename T> static OpBuf Make(OpKind k, const T& p, const void* d = nullptr, uint32_t dsize = 0) {
		OpBuf b; b.h.kind = k; b.h.data_size = dsize; std::memcpy(b.payload, &p, sizeof(T));
		if (d) b.data.assign(static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + dsize);
		return b;
	}
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = data.empty() ? nullptr : data.data(); return v; }
};
Regs g_regs { reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1), reinterpret_cast<Libs::Graphics::HW::Shader*>(1) };
Env E() { Env e; e.regs = &g_regs; e.event_id = 0x21; return e; }
Options Opt() { Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0; return o; }

struct Rig {
	Fake::State st;
	std::unique_ptr<Back> back;
	std::unique_ptr<EngineCore> core;
	explicit Rig(Fake::Schedule s) {
		st.schedule = s; Fake::g = &st;
		back = std::make_unique<Back>(Fake::Table(), Fake::PortsTable(), Opt());
		core = std::make_unique<EngineCore>(*back, CoreOptions {});
		back->SetDeps(core->AsDeps());
	}
	~Rig() { core.reset(); back.reset(); Fake::g = nullptr; }
	void Run(const OpBuf& b) { back->Execute(b.View(), E()); }
};

EndOfPipeOp Eop32(uint64_t dst, uint32_t value, uint32_t isel) {
	EndOfPipeOp e; e.dst = dst; e.value = value; e.event_write_source = 2; e.eop_event_type = 0x2f; e.event_index = 6; e.size = 4; e.interrupt_selector = isel; e.interrupt_context_id = 5; return e;
}
WaitRegMemOp Wait(uint64_t addr, uint64_t ref, uint32_t func = 3 /* equal */) { WaitRegMemOp w; w.addr = addr; w.ref = ref; w.mask = 0xffffffff; w.func = func; w.size = 4; return w; }

// The CP sees a label at once (before the tick completed); the game sees it at completion; then wake, then interrupt.
void TestSplitLabelVisibility(Fake::Schedule s) {
	Rig r(s);
	r.back->BeginSubmission();
	r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(0x5000, 0xfeed, 2)));
	CHECK_EQ(Fake::Rd(0x5000, 4), uint64_t {0});
	auto res = r.back->Execute(OpBuf::Make(OpKind::WaitRegMem, Wait(0x5000, 0xfeed)).View(), E());
	CHECK(!res.result.suspended);                       // passes on the pending CP-visible value
	res = r.back->Execute(OpBuf::Make(OpKind::WaitRegMem, Wait(0x5000, 0xbeef)).View(), E());
	CHECK(res.result.suspended);                        // a different value: suspends
	Fake::Flush(FlushCause::SliceEnd, true); Fake::CompleteAll();
	CHECK_EQ(Fake::Rd(0x5000, 4), uint64_t {0xfeed});
	res = r.back->Execute(OpBuf::Make(OpKind::WaitRegMem, Wait(0x5000, 0xfeed)).View(), E());
	CHECK(!res.result.suspended);                       // and from memory after completion
	CHECK(r.st.events.size() == 3 && r.st.events[1].rfind("wake 5000", 0) == 0 && r.st.events[2] == "interrupt 33 5");
}

// A CP write over a label a wait already passed on supersedes it (hardware wrote the label before the wait passed): the late
// label write must not clobber the newer CP value.
void TestSupersede(Fake::Schedule s) {
	Rig r(s);
	r.back->BeginSubmission();
	r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(0x5100, 1, 0)));
	auto w = r.back->Execute(OpBuf::Make(OpKind::WaitRegMem, Wait(0x5100, 1)).View(), E());
	CHECK(!w.result.suspended);
	uint32_t v = 0x99; WriteDataOp wd; wd.dst = 0x5100; wd.dw_num = 1;
	r.Run(OpBuf::Make(OpKind::WriteData, wd, &v, 4));
	Fake::Flush(FlushCause::SliceEnd, true); Fake::CompleteAll();
	CHECK_EQ(Fake::Rd(0x5100, 4), uint64_t {0x99});
}

// A WRITE_DATA over a pending label's bytes is deferred behind it (write order per address kept).
void TestWriteDataBehindLabel(Fake::Schedule s) {
	Rig r(s);
	r.back->BeginSubmission();
	r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(0x5200, 7, 0)));
	uint32_t v = 8; WriteDataOp wd; wd.dst = 0x5200; wd.dw_num = 1;
	r.Run(OpBuf::Make(OpKind::WriteData, wd, &v, 4));
	Fake::Flush(FlushCause::SliceEnd, true); Fake::CompleteAll();
	CHECK_EQ(Fake::Rd(0x5200, 4), uint64_t {8}); // the newer value wins, written after the label
}

void TestFlips(Fake::Schedule s) {
	Rig r(s);
	r.back->BeginSubmission();
	FlipOp f; f.handle = 1; f.index = 2; f.flip_mode = 1; f.flip_arg = 77; f.variant = static_cast<uint32_t>(FlipVariant::Plain);
	r.Run(OpBuf::Make(OpKind::Flip, f));
	CHECK_EQ(r.st.flips.size(), size_t {1});
	// (the flip part flushes at the frame boundary, so under the Immediate schedule the tick may already be complete here)
	Fake::Flush(FlushCause::SliceEnd, true); Fake::CompleteAll();
	CHECK_EQ(r.st.events.size(), size_t {1});
	CHECK_EQ(r.st.events[0], std::string("flip_complete 101"));
	// flip + label + interrupt: label deferred with the interrupt behind it
	f.variant = static_cast<uint32_t>(FlipVariant::LabelInterrupt); f.dst = 0x5300; f.value = 3; f.eop_event_type = 4; f.cache_action = 0x38;
	r.st.events.clear();
	r.Run(OpBuf::Make(OpKind::Flip, f));
	Fake::Flush(FlushCause::SliceEnd, true); Fake::CompleteAll();
	CHECK_EQ(Fake::Rd(0x5300, 4), uint64_t {3});
	bool wrote = false, flipped = false, intr = false;
	for (auto& e : r.st.events) { wrote |= e.rfind("write 5300", 0) == 0; flipped |= e.rfind("flip_complete", 0) == 0; intr |= e == "interrupt 33 0"; }
	CHECK(wrote && flipped && intr);
	// round 3: a deferred flip label retires the journal value under its word too (WRITE_DATA 0, flip label 7, wait == 7)
	r.st.write_data_ok = true;
	uint32_t zero = 0; WriteDataOp wd; wd.dst = 0x5500; wd.dw_num = 1;
	r.Run(OpBuf::Make(OpKind::WriteData, wd, &zero, 4));
	f.variant = static_cast<uint32_t>(FlipVariant::Label); f.dst = 0x5500; f.value = 7;
	r.Run(OpBuf::Make(OpKind::Flip, f));
	Fake::Flush(FlushCause::SliceEnd, true); Fake::CompleteAll();
	CHECK_EQ(Fake::Rd(0x5500, 4), uint64_t {7});
	auto res = r.back->Execute(OpBuf::Make(OpKind::WaitRegMem, Wait(0x5500, 7)).View(), E());
	CHECK(!res.result.suspended);
	r.st.write_data_ok = false;
}

void TestPredicationCondBranch(Fake::Schedule s) {
	Rig r(s);
	r.back->BeginSubmission();
	uint64_t one = 1, zero = 0; Fake::Wr(0x6000, &one, 8); Fake::Wr(0x6010, &zero, 8);
	PredicationOp p; p.address = 0x6000; p.condition = 0; p.op = 3; p.wait_op = 0;
	auto res = r.back->Execute(OpBuf::Make(OpKind::Predication, p).View(), E());
	CHECK_EQ(res.result.value, uint64_t {1});           // condition 0: skip when value != 0
	p.address = 0x6010;
	res = r.back->Execute(OpBuf::Make(OpKind::Predication, p).View(), E());
	CHECK_EQ(res.result.value, uint64_t {0});
	uint32_t c = 5; Fake::Wr(0x6020, &c, 4);
	CondExecOp ce; ce.address = 0x6020;
	CHECK_EQ(r.back->Execute(OpBuf::Make(OpKind::CondExec, ce).View(), E()).result.value, uint64_t {1});
	ce.address = 0x6030;
	CHECK_EQ(r.back->Execute(OpBuf::Make(OpKind::CondExec, ce).View(), E()).result.value, uint64_t {0});
	BranchOp br; br.compare_addr = 0x6000; br.mask = 0xffffffff; br.reference = 1; br.function = 3;
	CHECK_EQ(r.back->Execute(OpBuf::Make(OpKind::Branch, br).View(), E()).result.value, uint64_t {1});
	// occlusion predication: pending results suspend when wait_op == 0
	PredicationOp o; o.address = 0x7000; o.op = 1; o.wait_op = 0;
	CHECK(r.back->Execute(OpBuf::Make(OpKind::Predication, o).View(), E()).result.suspended);
	uint64_t res32[32];
	for (int i = 0; i < 16; i++) { res32[i * 2] = (1ull << 63) | 10; res32[i * 2 + 1] = (1ull << 63) | 14; }
	Fake::Wr(0x7000, res32, sizeof(res32));
	auto out = r.back->Execute(OpBuf::Make(OpKind::Predication, o).View(), E());
	CHECK(!out.result.suspended);
	CHECK_EQ(out.result.value, uint64_t {1});           // 16 * 4 != 0: skip (condition 0)
}

// The same op stream through the real cores gives the same guest-visible outcome under all schedules.
std::string RunStream(Fake::Schedule s) {
	Rig r(s);
	r.back->BeginSubmission();
	for (int f = 0; f < 4; f++) {
		r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(0x9000 + 16u * f, 100 + f, 2)));
		auto w = r.back->Execute(OpBuf::Make(OpKind::WaitRegMem, Wait(0x9000 + 16u * f, 100 + f)).View(), E());
		if (w.result.suspended) return "wait suspended";
		uint32_t v = 7 * f; WriteDataOp wd; wd.dst = 0x9100 + 4u * f; wd.dw_num = 1;
		r.Run(OpBuf::Make(OpKind::WriteData, wd, &v, 4));
		FlipOp fl; fl.variant = static_cast<uint32_t>(FlipVariant::Label); fl.dst = 0x9200 + 4u * f; fl.value = f + 1;
		r.Run(OpBuf::Make(OpKind::Flip, fl));
		Fake::Flush(FlushCause::SliceEnd, true);
	}
	Fake::CompleteAll();
	std::map<std::string, std::vector<std::string>> per;
	std::string out;
	for (auto& e : r.st.events) {
		if (e.rfind("interrupt", 0) == 0) per["interrupts"].push_back(e);
		else if (e.rfind("flip_complete", 0) == 0) per["flips"].push_back(e);
		else per[e.substr(e.find(' ') + 1, 4)].push_back(e);
	}
	for (auto& kv : per) { out += kv.first + ":"; for (auto& e : kv.second) out += e + ";"; out += "\n"; }
	for (auto& c : r.st.calls) out += c + "\n";
	for (auto& kv : r.st.mem) out += std::to_string(kv.first) + "=" + std::to_string(kv.second) + ",";
	return out;
}
} // namespace


// keelreview 12-13: a GPU-timeline WRITE_DATA leaves its value in the wait journal; a later end-of-pipe label over the same word
// must retire that value, or a WAIT_REG_MEM after the label completed reads the journal's old value and never passes.
void TestJournalLabelOver(Fake::Schedule s) {
	Rig r(s);
	r.st.write_data_ok = true; // the renderer takes WRITE_DATA onto the GPU timeline (fake: memory untouched)
	r.back->BeginSubmission();
	uint32_t zero = 0; WriteDataOp wd; wd.dst = 0x5300; wd.dw_num = 1;
	r.Run(OpBuf::Make(OpKind::WriteData, wd, &zero, 4));
	r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(0x5300, 1, 0)));
	Fake::Flush(FlushCause::SliceEnd, true); Fake::CompleteAll();
	CHECK_EQ(Fake::Rd(0x5300, 4), uint64_t {1});
	auto res = r.back->Execute(OpBuf::Make(OpKind::WaitRegMem, Wait(0x5300, 1)).View(), E());
	CHECK(!res.result.suspended);
	res = r.back->Execute(OpBuf::Make(OpKind::WaitRegMem, Wait(0x5300, 0)).View(), E());
	CHECK(res.result.suspended);
}

// Review round 2: a WRITE_DATA journaled AFTER the label (newer than it) is still the answer once the label completed.
void TestJournalNewerThanLabel(Fake::Schedule s) {
	Rig r(s);
	r.st.write_data_ok = true;
	r.back->BeginSubmission();
	r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(0x5400, 1, 0)));
	uint32_t two = 2; WriteDataOp wd; wd.dst = 0x5400; wd.dw_num = 1;
	r.Run(OpBuf::Make(OpKind::WriteData, wd, &two, 4));
	Fake::Flush(FlushCause::SliceEnd, true); Fake::CompleteAll();
	auto res = r.back->Execute(OpBuf::Make(OpKind::WaitRegMem, Wait(0x5400, 2)).View(), E());
	CHECK(!res.result.suspended);
}


// KEEL_STALL_WATCH: a suspended WAIT_REG_MEM holds one Label slot (with the tick that owes the word) from its first failure to its
// pass; the label debt names the oldest pending label; NPS5_STALL_INJECT=label drops one completion (the word is never written,
// the interrupt still comes) and the debt stays.
size_t LabelSlots(uint64_t addr, uint64_t* owed = nullptr) {
	Stall::WaitView v[Stall::kSlots];
	const size_t    n = Stall::Snapshot(v, Stall::kSlots, Stall::NowNs());
	size_t          k = 0;
	for (size_t i = 0; i < n; i++) {
		if (v[i].site == Stall::Site::Label && v[i].a == addr) {
			k++;
			if (owed != nullptr) *owed = v[i].owed;
		}
	}
	return k;
}
void TestStallLabelScope(Fake::Schedule s) {
	Stall::g_level.store(1);
	{
		Rig r(s);
		r.back->BeginSubmission();
		r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(0x5800, 0x11, 0)));
		CHECK_EQ(LabelSlots(0x5800), size_t {0});
		for (int i = 0; i < 3; i++) CHECK(r.back->Execute(OpBuf::Make(OpKind::WaitRegMem, Wait(0x5800, 0x22)).View(), E()).result.suspended);
		CHECK_EQ(LabelSlots(0x5800), size_t {1}); // one wait, not one per retry
		Stall::Debt d;
		const bool has = EngineCore::DebtThunk(r.core.get(), d);
		if (s == Fake::Schedule::Immediate) CHECK(!has); // completed at once: nothing owed
		else CHECK(has && d.address == 0x5800 && d.tick != 0);
		Fake::Flush(FlushCause::SliceEnd, true);
		Fake::CompleteAll();
		Stall::Debt none;
		CHECK(!EngineCore::DebtThunk(r.core.get(), none));
		r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(0x5800, 0x22, 0)));
		Fake::Flush(FlushCause::SliceEnd, true);
		Fake::CompleteAll();
		CHECK(!r.back->Execute(OpBuf::Make(OpKind::WaitRegMem, Wait(0x5800, 0x22)).View(), E()).result.suspended);
		CHECK_EQ(LabelSlots(0x5800), size_t {0}); // left at the pass
		// a wait nobody answers keeps its slot until the core goes (the c6 class), and the slot goes with the core
		CHECK(r.back->Execute(OpBuf::Make(OpKind::WaitRegMem, Wait(0x5900, 0x33)).View(), E()).result.suspended);
		uint64_t owed = 99;
		CHECK_EQ(LabelSlots(0x5900, &owed), size_t {1});
		CHECK_EQ(owed, uint64_t {0}); // nobody owes it
	}
	CHECK_EQ(LabelSlots(0x5900), size_t {0});
	// injection: the next CP-written label's completion is dropped
	{
		Rig r(s);
		Stall::Inject::Arm(Stall::Inject::Parse("label:0", "1"));
		r.back->BeginSubmission();
		r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(0x5a00, 0x44, 2)));
		Fake::Flush(FlushCause::SliceEnd, true);
		Fake::CompleteAll();
		CHECK_EQ(Fake::Rd(0x5a00, 4), uint64_t {0});           // never written
		CHECK(!r.st.events.empty() && r.st.events.back() == "interrupt 33 5"); // the interrupt still came
		Stall::Debt d;
		CHECK(EngineCore::DebtThunk(r.core.get(), d) && d.address == 0x5a00); // the debt the supervisor finds
		r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(0x5b00, 0x55, 0)));   // once only
		Fake::Flush(FlushCause::SliceEnd, true);
		Fake::CompleteAll();
		CHECK_EQ(Fake::Rd(0x5b00, 4), uint64_t {0x55});
		Stall::Inject::Arm({});
	}
	Stall::g_level.store(0);
}
// pg-drr 12-15: a label whose address lies outside the guest window (a misread packet; two 'psm completion' SIGSEGVs in
// KWrite on Rayman) completes without its guest write and wake; its interrupt still comes; labels inside the window
// (up to the last word below 2^40) are written as before.
void TestLabelOutsideGuestWindow(Fake::Schedule s) {
	CHECK(GuestWindow(0x5000, 4) && GuestWindow(GuestWindowLimit - 4, 4) && !GuestWindow(GuestWindowLimit - 2, 4));
	CHECK(!GuestWindow(0, 4) && !GuestWindow(0x5000, 0) && !GuestWindow(0x48662001e1a0ull, 4) && !GuestWindow(UINT64_MAX - 3, 4));
	Rig r(s);
	r.back->BeginSubmission();
	const uint64_t bad = 0x48662001e1a0ull, last = GuestWindowLimit - 8;
	r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(bad, 0x66, 2)));
	r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(last, 0x77, 0)));
	Fake::Flush(FlushCause::SliceEnd, true);
	Fake::CompleteAll();
	CHECK_EQ(Fake::Rd(bad, 4), uint64_t {0});        // never written
	CHECK_EQ(Fake::Rd(last, 4), uint64_t {0x77});    // the window's last words still are
	CHECK_EQ(r.core->RefusedWrites(), uint64_t {1});
	bool wrote_bad = false, woke_bad = false, interrupt = false;
	for (const auto& e: r.st.events) {
		wrote_bad |= e.rfind("write 48662001e1a0", 0) == 0;
		woke_bad |= e.rfind("wake 48662001e1a0", 0) == 0;
		interrupt |= e == "interrupt 33 5";
	}
	CHECK(!wrote_bad && !woke_bad && interrupt);
	CHECK(r.core->Completions() >= 2);
}
int main() {
	for (auto s : {Fake::Schedule::Immediate, Fake::Schedule::OneLate, Fake::Schedule::NLate}) {
		TestSplitLabelVisibility(s);
		TestSupersede(s);
		TestWriteDataBehindLabel(s);
		TestFlips(s);
		TestPredicationCondBranch(s);
		TestJournalLabelOver(s);
		TestJournalNewerThanLabel(s);
		TestStallLabelScope(s);
		TestLabelOutsideGuestWindow(s);
	}
	const std::string a = RunStream(Fake::Schedule::Immediate);
	CHECK(a.find("wait suspended") == std::string::npos);
	CHECK(RunStream(Fake::Schedule::OneLate) == a);
	CHECK(RunStream(Fake::Schedule::NLate) == a);
	return Finish("cp_back_core_test");
}
