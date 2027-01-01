// SPDX-License-Identifier: GPL-2.0-only
// keel_cp EngineCore with label completions on a second thread, as under psm: the renderer's completion runner calls
// EngineCore::Complete while the recorder thread adds labels, writes over them and waits on them. The label table is a plain
// container; before the lock in EngineCore this test corrupted it (lost labels: a wait that never passes, or a crash).
// Run it under -fsanitize=thread as well (CPFLAGS). Synthetic data only.
#include <atomic>
#include <condition_variable>
#include <cstdarg>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>

#include "../check.h"
#include "fake_renderer.h"
#include "keel/cp/back.h"
#include "keel/cp/back_ports.h"
#include "keel/cp/stats.h"

using namespace Keel;
using namespace Keel::Cp;
using namespace Keel::Cp::back;

namespace {
constexpr uint64_t kBase = 0x700000;
constexpr uint32_t kWords = 64;

// Guest memory both threads touch, and the completion runner.
struct Shared {
	std::mutex mem_mu;
	uint32_t   mem[kWords] {};
	std::mutex              q_mu;
	std::condition_variable q_cv;
	std::deque<std::pair<void (*)(void*), void*>> q;
	bool                    stop = false;
	std::atomic<uint64_t>   queued {0}, ran {0}, wakes {0}, interrupts {0}, progress {0};
};
Shared* S = nullptr;

bool InRange(uint64_t a, uint64_t n) { return a >= kBase && a + n <= kBase + kWords * 4ull; }
bool MemWrite(uint64_t a, const void* src, uint64_t n) {
	if (!InRange(a, n)) return false;
	std::lock_guard<std::mutex> g(S->mem_mu);
	std::memcpy(reinterpret_cast<uint8_t*>(S->mem) + (a - kBase), src, n);
	return true;
}
bool MemRead(uint64_t a, void* dst, uint64_t n) {
	std::memset(dst, 0, n);
	if (!InRange(a, n)) return false;
	std::lock_guard<std::mutex> g(S->mem_mu);
	std::memcpy(dst, reinterpret_cast<const uint8_t*>(S->mem) + (a - kBase), n);
	return true;
}
void DeferToRunner(void (*fn)(void*), void* arg, DeferKind) {
	{ std::lock_guard<std::mutex> g(S->q_mu); S->q.emplace_back(fn, arg); }
	S->queued++;
	S->q_cv.notify_one();
}
void RunnerMain() {
	for (;;) {
		std::pair<void (*)(void*), void*> d;
		{
			std::unique_lock<std::mutex> g(S->q_mu);
			S->q_cv.wait(g, [] { return S->stop || !S->q.empty(); });
			if (S->q.empty()) return;
			d = S->q.front(); S->q.pop_front();
		}
		d.first(d.second);
		S->ran++;
	}
}
void WaitRunnerIdle() { while (S->ran.load() != S->queued.load()) std::this_thread::yield(); }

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

EndOfPipeOp Eop32(uint64_t dst, uint32_t value, uint32_t isel) {
	EndOfPipeOp e; e.dst = dst; e.value = value; e.event_write_source = 2; e.eop_event_type = 0x2f; e.event_index = 6; e.size = 4; e.interrupt_selector = isel; e.interrupt_context_id = 5; return e;
}
WaitRegMemOp Wait(uint64_t addr, uint64_t ref) { WaitRegMemOp w; w.addr = addr; w.ref = ref; w.mask = 0xffffffff; w.func = 3; w.size = 4; return w; }

struct Rig {
	Fake::State st;
	Shared      sh;
	Renderer    rend;
	Ports       ports;
	std::unique_ptr<Back> back;
	std::unique_ptr<EngineCore> core;
	std::thread runner;
	Rig() {
		Fake::g = &st; S = &sh;
		rend = *Fake::Table(); ports = *Fake::PortsTable();
		// what the two threads share is ours (the fake's vectors and maps are single-threaded)
		rend.defer_priority = DeferToRunner;
		rend.on_cpu_read = [](uint64_t, uint64_t) { return true; };
		rend.barrier = [](BarrierKind) {};
		ports.write = MemWrite; ports.copy_out = MemRead;
		ports.wake_address = [](uint64_t) { S->wakes++; };
		ports.interrupt = [](int, uint32_t) { S->interrupts++; };
		Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0;
		back = std::make_unique<Back>(&rend, &ports, o);
		CoreOptions co; co.notify_progress = [] { S->progress++; };
		core = std::make_unique<EngineCore>(*back, co);
		back->SetDeps(core->AsDeps());
		runner = std::thread(RunnerMain);
	}
	~Rig() {
		{ std::lock_guard<std::mutex> g(sh.q_mu); sh.stop = true; }
		sh.q_cv.notify_all(); runner.join();
		core.reset(); back.reset(); Fake::g = nullptr; S = nullptr;
	}
	Outcome Run(const OpBuf& b) { return back->Execute(b.View(), E()); }
};

// The GPU-sync shape of a game frame (reset the word, end-of-pipe label, wait for the label), over many words, while the
// runner completes the labels: every wait passes at once (on the pending label or on memory), no label is lost, memory ends
// with the last value of each word.
void TestLabelWaitWhileCompleting() {
	Rig r;
	r.back->BeginSubmission();
	uint32_t last[kWords] {};
	uint64_t suspended = 0;
	const uint32_t rounds = 40000;
	for (uint32_t i = 1; i <= rounds; i++) {
		const uint32_t w = (i * 7u) % kWords;
		const uint64_t addr = kBase + w * 4ull;
		if (i % 3 == 0) { // the reset before the label (a CPU write, or one deferred behind a pending label)
			uint32_t zero = 0; WriteDataOp wd; wd.dst = addr; wd.dw_num = 1;
			r.Run(OpBuf::Make(OpKind::WriteData, wd, &zero, 4));
		}
		r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(addr, i, i % 5 == 0 ? 2u : 0u)));
		if (r.Run(OpBuf::Make(OpKind::WaitRegMem, Wait(addr, i))).result.suspended) suspended++;
		last[w] = i;
		if (i % 1024 == 0) WaitRunnerIdle(); // let the table drain now and then (and grow in between)
	}
	WaitRunnerIdle();
	CHECK_EQ(suspended, uint64_t {0});
	{
		std::lock_guard<std::mutex> g(r.core->Mu());
		CHECK_EQ(r.core->Engine().table().Count(), size_t {0});
		CHECK_EQ(r.core->Engine().table().OrderInversions(), uint64_t {0});
	}
	bool same = true;
	for (uint32_t w = 0; w < kWords; w++) { uint32_t v = 0; MemRead(kBase + w * 4ull, &v, 4); same = same && v == last[w]; }
	CHECK(same);
	CHECK(r.core->Completions() >= rounds);            // every label came back (deferred resets add to it)
	CHECK_EQ(r.sh.interrupts.load(), uint64_t {rounds / 5});
	CHECK(r.sh.progress.load() >= rounds);
	CHECK_EQ(r.core->StuckReports(), uint64_t {0});
}

// A wait on a value nothing writes stays suspended, and a wait the runner answers later passes from memory.
void TestWaitAnsweredByCompletion() {
	Rig r;
	r.back->BeginSubmission();
	const uint64_t addr = kBase + 8;
	CHECK(r.Run(OpBuf::Make(OpKind::WaitRegMem, Wait(addr, 5))).result.suspended);
	r.Run(OpBuf::Make(OpKind::EndOfPipe, Eop32(addr, 5, 0)));
	WaitRunnerIdle();                                   // the label left the table, the word is in memory
	CHECK(!r.Run(OpBuf::Make(OpKind::WaitRegMem, Wait(addr, 5))).result.suspended);
	CHECK(r.Run(OpBuf::Make(OpKind::WaitRegMem, Wait(addr, 6))).result.suspended);
	CHECK_EQ(r.sh.wakes.load(), uint64_t {1});
}
} // namespace

int main() {
	TestLabelWaitWhileCompleting();
	TestWaitAnsweredByCompletion();
	return Finish("cp_core_threads_test");
}
