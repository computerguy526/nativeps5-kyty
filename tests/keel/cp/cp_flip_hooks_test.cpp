// SPDX-License-Identifier: GPL-2.0-only
// KEEL_CP_FLIP_HOOKS: every flip form (plain, label, label + interrupt, CPU flip) ends at the frame boundary with the host's
// after-flip hooks (Ports::after_flip; Kyty: CpFlipHooks -> live switches, scene poll, foliage lever scene), exactly once, after
// the flip's flush, as Kyty's ExecFlip / PrepareCpuFlip run CpFlipHooks after GetScheduler().Flush(). Off: never. No hook: nothing.
// Synthetic data only.
#include <cstring>
#include <memory>
#include <string>
#include <vector>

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

// What the host hook saw: how often it ran and the renderer's flush count at each call.
std::vector<uint64_t> g_after;
void AfterFlip() { g_after.push_back(Fake::g->flushes); }

struct Rig {
	Fake::State st;
	Ports ports;
	std::unique_ptr<Back> back;
	std::unique_ptr<EngineCore> core;
	Rig(bool flip_hooks, bool with_hook) {
		Fake::g = &st;
		ports = *Fake::PortsTable();
		ports.after_flip = with_hook ? &AfterFlip : nullptr;
		back = std::make_unique<Back>(Fake::Table(), &ports, Opt());
		CoreOptions co; co.flip_hooks = flip_hooks;
		core = std::make_unique<EngineCore>(*back, co);
		back->SetDeps(core->AsDeps());
		g_after.clear();
	}
	~Rig() { core.reset(); back.reset(); Fake::g = nullptr; }
	void Run(const FlipOp& f) { back->Execute(OpBuf::Make(OpKind::Flip, f).View(), E()); }
};

FlipOp Plain() { FlipOp f; f.handle = 1; f.index = 2; f.flip_mode = 1; f.flip_arg = 77; f.variant = static_cast<uint32_t>(FlipVariant::Plain); return f; }
FlipOp Label(uint64_t dst) { FlipOp f = Plain(); f.variant = static_cast<uint32_t>(FlipVariant::Label); f.dst = dst; f.value = 5; return f; }
FlipOp LabelInt(uint64_t dst) { FlipOp f = Label(dst); f.variant = static_cast<uint32_t>(FlipVariant::LabelInterrupt); f.eop_event_type = 4; f.cache_action = 0x38; return f; }

// Each form: one call, after a flush (the flush count moved before the hook ran).
void TestEveryFormOnce() {
	const FlipOp forms[] = {Plain(), Label(0x7000), LabelInt(0x7100)};
	for (const auto& f : forms) {
		Rig r(true, true);
		r.back->BeginSubmission();
		const uint64_t before = r.st.flushes;
		r.Run(f);
		CHECK_EQ(g_after.size(), size_t {1});
		CHECK(!g_after.empty() && g_after[0] > before); // after the frame boundary's flush
		CHECK_EQ(r.st.flips.size(), size_t {1});
	}
}

// CPU flips (sceVideoOutSubmitFlip, PrepareCpuFlip) too, as Kyty's PrepareCpuFlip runs CpFlipHooks.
void TestCpuFlip() {
	Rig r(true, true);
	r.back->BeginSubmission();
	r.core->PrepareCpuFlip(*r.back, 9);
	CHECK_EQ(g_after.size(), size_t {1});
}

// Once per flip over a frame stream; draws and other ops never call it.
void TestStream() {
	Rig r(true, true);
	r.back->BeginSubmission();
	for (int i = 0; i < 5; i++) r.Run(i % 2 ? Plain() : Label(0x7200 + 4u * i));
	CHECK_EQ(g_after.size(), size_t {5});
	for (size_t i = 1; i < g_after.size(); i++) CHECK(g_after[i] > g_after[i - 1]);
}

// Word off: the flip works as before and the hook never runs.
void TestOff() {
	Rig r(false, true);
	r.back->BeginSubmission();
	r.Run(Plain()); r.Run(LabelInt(0x7300));
	r.core->PrepareCpuFlip(*r.back, 3);
	CHECK(g_after.empty());
	CHECK_EQ(r.st.flips.size(), size_t {2});
}

// No host hook (other hosts, the rig without Kyty): nothing happens, nothing breaks.
void TestNoHook() {
	Rig r(true, false);
	r.back->BeginSubmission();
	r.Run(Plain());
	r.core->PrepareCpuFlip(*r.back, 4);
	CHECK(g_after.empty());
	CHECK_EQ(r.st.flips.size(), size_t {1});
}

// A bad flip (unknown end-of-pipe event) stops before the frame boundary: no hook, as Kyty exits there.
void TestBadFlip() {
	Rig r(true, true);
	r.back->BeginSubmission();
	FlipOp f = LabelInt(0x7400); f.eop_event_type = 5;
	r.Run(f);
	CHECK(g_after.empty());
}
} // namespace

int main() {
	TestEveryFormOnce();
	TestCpuFlip();
	TestStream();
	TestOff();
	TestNoHook();
	TestBadFlip();
	return Finish("cp_flip_hooks_test");
}
