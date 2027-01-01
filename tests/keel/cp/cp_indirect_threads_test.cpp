// SPDX-License-Identifier: GPL-2.0-only
// KEEL_CP_INDIRECT_THREADS (bug fix, default on): a DISPATCH_INDIRECT whose record holds thread counts (initiator bit 5) is read by
// the CP and sent to the renderer as a direct dispatch that keeps the bit (Kyty ExecDispatchIndirect under psm; the renderer's
// indirect path takes a record for group counts). Group-count records still go by address. Synthetic data only.
#include <cstring>
#include <memory>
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
	OpHeader h {}; alignas(8) uint8_t payload[256] {};
	template <typename T> static OpBuf Make(OpKind k, const T& p) { OpBuf b; b.h.kind = k; std::memcpy(b.payload, &p, sizeof(T)); return b; }
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = nullptr; return v; }
};
Regs g_regs { reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1), reinterpret_cast<Libs::Graphics::HW::Shader*>(1) };
Env E(bool async = false) { Env e; e.regs = &g_regs; e.event_id = 0x21; e.async_queue = async; return e; }
uint64_t Ctr(stats::Ctr c) { return stats::Global().Get(c); }
constexpr uint32_t kThreads = 1u << 5u;

struct Rig {
	Fake::State st;
	std::unique_ptr<Back> back;
	explicit Rig(bool word) {
		Fake::g = &st;
		Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0; o.indirect_threads = word;
		back = std::make_unique<Back>(Fake::Table(), Fake::PortsTable(), o);
		back->BeginSubmission();
		const uint32_t xyz[3] = {640, 360, 1};
		Fake::Wr(0x5000, xyz, sizeof(xyz));
	}
	~Rig() { back.reset(); Fake::g = nullptr; }
	void Indirect(uint32_t mode, bool async = false) {
		DispatchIndirectOp op; op.args_addr = 0x5000; op.mode = mode;
		(void)back->Execute(OpBuf::Make(OpKind::DispatchIndirect, op).View(), E(async));
	}
	std::string Dispatch() const { for (auto& c : st.calls) if (c.rfind("dispatch", 0) == 0) return c; return {}; }
	size_t Count(const char* prefix) const { size_t n = 0; for (auto& c : st.calls) n += c.rfind(prefix, 0) == 0; return n; }
};

// Thread counts: read through the settle, sent direct with the thread bit kept.
void TestThreadsRead() {
	Rig r(true);
	const uint64_t reads = Ctr(stats::Ctr::IndirectThreadReads);
	r.Indirect(kThreads | 1u);
	CHECK_EQ(r.Dispatch(), std::string("dispatch 640 360 1 m=33 ia=0 async=0"));
	CHECK_EQ(r.Count("on_cpu_read 5000 12"), size_t {1});
	CHECK_EQ(Ctr(stats::Ctr::IndirectThreadReads), reads + 1);
	CHECK_EQ(Ctr(stats::Ctr::Dispatches) > 0, true);
}
// Group counts: by address, no CP read (the renderer reads the record on the GPU timeline).
void TestGroupsByAddress() {
	Rig r(true);
	const uint64_t reads = Ctr(stats::Ctr::IndirectThreadReads);
	r.Indirect(1u);
	CHECK_EQ(r.Dispatch(), std::string("dispatch 1 1 1 m=1 ia=5000 async=0"));
	CHECK_EQ(r.Count("on_cpu_read"), size_t {0});
	CHECK_EQ(Ctr(stats::Ctr::IndirectThreadReads), reads);
}
// Negative: the word off, thread counts go by address as before the fix.
void TestOff() {
	Rig r(false);
	const uint64_t reads = Ctr(stats::Ctr::IndirectThreadReads);
	r.Indirect(kThreads | 1u);
	CHECK_EQ(r.Dispatch(), std::string("dispatch 1 1 1 m=33 ia=5000 async=0"));
	CHECK_EQ(r.Count("on_cpu_read"), size_t {0});
	CHECK_EQ(Ctr(stats::Ctr::IndirectThreadReads), reads);
}
// An async compute queue keeps its flag; a direct dispatch with the thread bit is untouched.
void TestAsyncAndDirect() {
	Rig r(true);
	r.Indirect(kThreads, true);
	CHECK_EQ(r.Dispatch(), std::string("dispatch 640 360 1 m=32 ia=0 async=1"));
	Rig d(true);
	DispatchDirectOp op; op.x = 7; op.y = 8; op.z = 9; op.mode = kThreads;
	(void)d.back->Execute(OpBuf::Make(OpKind::DispatchDirect, op).View(), E());
	CHECK_EQ(d.Dispatch(), std::string("dispatch 7 8 9 m=32 ia=0 async=0"));
	CHECK_EQ(d.Count("on_cpu_read"), size_t {0});
}
} // namespace

int main() {
	TestThreadsRead();
	TestGroupsByAddress();
	TestOff();
	TestAsyncAndDirect();
	return Finish("cp_indirect_threads_test");
}
