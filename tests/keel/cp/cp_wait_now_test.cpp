// SPDX-License-Identifier: GPL-2.0-only
// KEEL_CP_WAIT_NOW: WAIT_REG_MEM reads its word without settling what the GPU owes (Kyty ReadDecision SiteWait -> ReadGuestNow).
// A failed wait on a word the GPU still owes asks for a flush (the slice rule decides) and suspends; the scheduler asks again and
// the wait passes once the value is there. Off: the read settles (Renderer::on_cpu_read) as before. Synthetic data only.
#include <algorithm>
#include <cstring>
#include <memory>
#include <set>
#include <string>

#include "../check.h"
#include "fake_renderer.h"
#include "keel/cp/back.h"
#include "keel/cp/back_ports.h"
#include "keel/cp/stats.h"

using namespace Keel;
using namespace Keel::Cp;
using namespace Keel::Cp::back;

namespace {
struct OpBuf {
	OpHeader h {}; alignas(8) uint8_t payload[256] {};
	template <typename T> static OpBuf Make(OpKind k, const T& p) { OpBuf b; b.h.kind = k; std::memcpy(b.payload, &p, sizeof(T)); return b; }
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = nullptr; return v; }
};
Regs g_regs { reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1), reinterpret_cast<Libs::Graphics::HW::Shader*>(1) };
Env E() { Env e; e.regs = &g_regs; e.event_id = 0x21; return e; }
Options Opt() { Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0; return o; }

std::set<uint64_t> g_owed; // words the GPU still owes (gpu_write_pending)

struct Rig {
	Fake::State st;
	Renderer rend;
	std::unique_ptr<Back> back;
	std::unique_ptr<EngineCore> core;
	explicit Rig(bool now, bool journal = true) {
		Fake::g = &st;
		rend = *Fake::Table();
		rend.gpu_write_pending = [](uint64_t a, uint64_t) { return g_owed.count(a) != 0; };
		back = std::make_unique<Back>(&rend, Fake::PortsTable(), Opt());
		CoreOptions co; co.wait_now = now; co.journal = journal;
		core = std::make_unique<EngineCore>(*back, co);
		back->SetDeps(core->AsDeps());
		g_owed.clear();
		back->BeginSubmission();
	}
	~Rig() { core.reset(); back.reset(); Fake::g = nullptr; g_owed.clear(); }
	bool Wait(uint64_t addr, uint32_t ref) {
		WaitRegMemOp w; w.addr = addr; w.ref = ref; w.mask = 0xffffffff; w.func = 3; w.size = 4;
		return back->Execute(OpBuf::Make(OpKind::WaitRegMem, w).View(), E()).result.suspended;
	}
	size_t Settles() const { return std::count_if(st.calls.begin(), st.calls.end(), [](const std::string& c) { return c.rfind("on_cpu_read", 0) == 0; }); }
};
uint64_t Ctr(stats::Ctr c) { return stats::Global().Get(c); }

// Off: every wait read settles, owed or not (the SAROS cost: a commit and a GPU wait a read).
void TestOffSettles() {
	Rig r(false);
	g_owed.insert(0x8000);
	CHECK(r.Wait(0x8000, 1));
	CHECK_EQ(r.Settles(), size_t {1});
	uint32_t one = 1; Fake::Wr(0x8000, &one, 4);
	CHECK(!r.Wait(0x8000, 1));
	CHECK_EQ(r.Settles(), size_t {2});
}

// On: no settle; an owed word that fails asks for a flush and suspends; the retry after the GPU wrote it passes.
void TestOnOwed() {
	Rig r(true);
	g_owed.insert(0x8100);
	const uint64_t flushes = Ctr(stats::Ctr::WaitNowFlushes), now = Ctr(stats::Ctr::CpuReadsNow);
	CHECK(r.Wait(0x8100, 7));
	CHECK_EQ(r.Settles(), size_t {0});
	CHECK_EQ(Ctr(stats::Ctr::WaitNowFlushes), flushes + 1);
	CHECK(Ctr(stats::Ctr::CpuReadsNow) > now);
	CHECK(r.Wait(0x8100, 7)); // still not there: suspends again, still no settle
	CHECK_EQ(r.Settles(), size_t {0});
	uint32_t v = 7; Fake::Wr(0x8100, &v, 4); g_owed.erase(0x8100); // the GPU finished
	CHECK(!r.Wait(0x8100, 7));
	CHECK_EQ(r.Settles(), size_t {0});
}

// On: a word nobody owes that fails suspends without a flush request; a passing one passes at once.
void TestOnNotOwed() {
	Rig r(true);
	const uint64_t flushes = Ctr(stats::Ctr::WaitNowFlushes);
	CHECK(r.Wait(0x8200, 3));
	CHECK_EQ(Ctr(stats::Ctr::WaitNowFlushes), flushes);
	uint32_t v = 3; Fake::Wr(0x8200, &v, 4);
	CHECK(!r.Wait(0x8200, 3));
	CHECK_EQ(r.Settles(), size_t {0});
}

// On: a pending end-of-pipe label is still seen at once (the label overlay comes before memory), with no settle.
void TestOnLabelOverlay() {
	Rig r(true);
	EndOfPipeOp e; e.dst = 0x8300; e.value = 0x55; e.event_write_source = 2; e.eop_event_type = 0x2f; e.event_index = 6; e.size = 4; e.interrupt_selector = 0;
	r.back->Execute(OpBuf::Make(OpKind::EndOfPipe, e).View(), E());
	g_owed.insert(0x8300);
	CHECK(!r.Wait(0x8300, 0x55));
	CHECK_EQ(r.Settles(), size_t {0});
}

// On, journal off: the read still goes to memory without a settle.
void TestOnNoJournal() {
	Rig r(true, false);
	uint32_t v = 9; Fake::Wr(0x8400, &v, 4);
	g_owed.insert(0x8400);
	CHECK(!r.Wait(0x8400, 9)); // the value is there although the GPU is said to owe it: passes without waiting
	CHECK_EQ(r.Settles(), size_t {0});
}

// Other CP reads (predication) keep settling under the word: only WAIT_REG_MEM is asked again.
void TestOtherReadsSettle() {
	Rig r(true);
	uint64_t one = 1; Fake::Wr(0x8500, &one, 8);
	PredicationOp p; p.address = 0x8500; p.condition = 0; p.op = 3; p.wait_op = 0;
	r.back->Execute(OpBuf::Make(OpKind::Predication, p).View(), E());
	CHECK(r.Settles() >= size_t {1});
}
} // namespace

int main() {
	TestOffSettles();
	TestOnOwed();
	TestOnNotOwed();
	TestOnLabelOverlay();
	TestOnNoJournal();
	TestOtherReadsSettle();
	return Finish("cp_wait_now_test");
}
