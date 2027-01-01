// SPDX-License-Identifier: GPL-2.0-only
// KYTY_BUNDLE_COMPACT under keel_cp: the compaction kernel's dispatch is found by its code bytes (bundle::KernelMatcher), becomes a
// BundleCompact op in the front, and Back compacts on the CPU (port of Kyty's ExecBundleCompact). Off (the word unset, or another
// kernel): the dispatch goes to the renderer as before. Layouts and records here are made up; the kernel bytes are the ones
// bundleCompact.h already holds.
#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../check.h"
#include "fake_renderer.h"
#include "front_test_util.h"
#include "keel/cp.h"
#include "keel/cp/back.h"
#include "keel/cp/back_ports.h"
#include "keel/cp/bundle.h"
#include "keel/cp/front_glue.h"
#include "keel/cp/stats.h"

using namespace Keel;
using namespace Keel::Cp;
using namespace Keel::Cp::back;
namespace BC = Libs::Graphics::BundleCompact;

namespace {
struct OpBuf {
	OpHeader h {}; alignas(8) uint8_t payload[256] {};
	template <typename T> static OpBuf Make(OpKind k, const T& p) { OpBuf b; b.h.kind = k; std::memcpy(b.payload, &p, sizeof(T)); return b; }
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = nullptr; return v; }
};
Regs g_regs { reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1), reinterpret_cast<Libs::Graphics::HW::Shader*>(1) };
back::Env E() { back::Env e; e.regs = &g_regs; e.event_id = 0x21; return e; }
Options Opt() { Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0; return o; }
uint64_t Ctr(stats::Ctr c) { return stats::Global().Get(c); }

constexpr uint64_t kIn = 0x100000, kArgs = 0x200000, kOut = 0x300000;
constexpr uint32_t kN = 4, kR = 8, kTrailer = 4, kArgsOffset = 4, kArgsStride = 16;

// A made-up layout: 4 bins of 8-byte records. Bin 0 -> args 0 (1,1,1) survives; bin 1 has no index; bin 2 -> args 2 (2,2,2) survives;
// bin 3 -> args 1 (0,5,5) is empty. The output region holds 0xee filler and a trailer after the four record slots.
BundleCompactOp Layout(uint32_t n = kN) {
	BundleCompactOp op;
	op.user_data[0] = n; op.user_data[1] = kR | 0xabcd0000u; op.user_data[2] = kTrailer; op.user_data[3] = kArgsOffset | (kArgsStride << 16u);
	op.user_data[4] = static_cast<uint32_t>(kArgs); op.user_data[8] = static_cast<uint32_t>(kIn); op.user_data[12] = static_cast<uint32_t>(kOut);
	const uint32_t index[kN] = {0, 0xffffffffu, 2, 1};
	Fake::Wr(kIn, index, sizeof(index));
	for (uint32_t i = 0; i < kN; i++) { uint8_t rec[kR]; std::memset(rec, 0x10 + static_cast<int>(i), kR); Fake::Wr(kIn + kN * 4u + i * kR, rec, kR); }
	const uint32_t xyz[3][3] = {{1, 1, 1}, {0, 5, 5}, {2, 2, 2}};
	for (uint32_t i = 0; i < 3; i++) Fake::Wr(kArgs + kArgsOffset + i * kArgsStride, xyz[i], 12);
	std::vector<uint8_t> out(8 + kN * kR + kTrailer, 0xee);
	const uint32_t trailer = 0x7a11e400u; std::memcpy(out.data() + 8 + kN * kR, &trailer, 4);
	Fake::Wr(kOut, out.data(), out.size());
	return op;
}

struct Rig {
	Fake::State st;
	Renderer rend;
	Ports ports;
	std::unique_ptr<Back> back;
	explicit Rig(const Options& o = Opt()) {
		Fake::g = &st;
		rend = *Fake::Table(); ports = *Fake::PortsTable();
		back = std::make_unique<Back>(&rend, &ports, o);
		back->BeginSubmission();
	}
	~Rig() { back.reset(); Fake::g = nullptr; }
	size_t Count(const char* prefix) const { size_t n = 0; for (auto& c : st.calls) n += c.rfind(prefix, 0) == 0; return n; }
	size_t Writes() const { size_t n = 0; for (auto& e : st.events) n += e.rfind("write", 0) == 0; return n; }
};

// The compaction itself: header (bytes, waves), the two surviving records in order, the trailer moved up behind them.
void TestCompacts() {
	Rig r;
	const auto op = Layout();
	const uint64_t done = Ctr(stats::Ctr::BundleCompacts), bad = Ctr(stats::Ctr::BadPackets);
	(void)r.back->Execute(OpBuf::Make(OpKind::BundleCompact, op).View(), E());
	CHECK_EQ(Ctr(stats::Ctr::BundleCompacts), done + 1);
	CHECK_EQ(Ctr(stats::Ctr::BadPackets), bad);
	CHECK_EQ(Fake::Rd(kOut, 4), uint64_t {2 * kR});          // survivors x record size
	CHECK_EQ(Fake::Rd(kOut + 4, 4), uint64_t {1});            // waves = ceil(n / 64)
	CHECK_EQ(Fake::Rd(kOut + 8, 8), 0x1010101010101010ull);   // bin 0
	CHECK_EQ(Fake::Rd(kOut + 16, 8), 0x1212121212121212ull);  // bin 2
	CHECK_EQ(Fake::Rd(kOut + 24, 4), uint64_t {0x7a11e400u}); // the trailer follows the survivors
	CHECK_EQ(r.Writes(), size_t {1});                         // one CP write of the whole region
	CHECK(!r.st.events.empty() && r.st.events[0].rfind("write 300000 44", 0) == 0);
	CHECK_EQ(r.Count("on_cpu_read 100000"), size_t {1});      // the reads settle what the GPU owes: input, arguments, output
	CHECK_EQ(r.Count("on_cpu_read 200000"), size_t {1});
	CHECK_EQ(r.Count("on_cpu_read 300000"), size_t {1});
	CHECK_EQ(r.Count("dispatch"), size_t {0});                // nothing goes to the renderer: the kernel has no program
}

// No survivor: an empty command region (the trailer only) still gets its header.
void TestAllEmpty() {
	Rig r;
	const auto op = Layout();
	const uint32_t none[kN] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
	Fake::Wr(kIn, none, sizeof(none));
	(void)r.back->Execute(OpBuf::Make(OpKind::BundleCompact, op).View(), E());
	CHECK_EQ(Fake::Rd(kOut, 4), uint64_t {0});
	CHECK_EQ(Fake::Rd(kOut + 8, 4), uint64_t {0x7a11e400u});
	CHECK_EQ(r.Count("on_cpu_read 200000"), size_t {0}); // no index reaches the arguments: they are not read
}

// A layout that is not plausible is skipped: counted, nothing read, nothing written.
void TestBadLayout() {
	Rig r;
	auto op = Layout();
	op.user_data[0] = 0; // n = 0
	const uint64_t done = Ctr(stats::Ctr::BundleCompacts), bad = Ctr(stats::Ctr::BadPackets);
	(void)r.back->Execute(OpBuf::Make(OpKind::BundleCompact, op).View(), E());
	CHECK_EQ(Ctr(stats::Ctr::BundleCompacts), done);
	CHECK_EQ(Ctr(stats::Ctr::BadPackets), bad + 1);
	CHECK_EQ(r.Writes(), size_t {0});
	CHECK_EQ(r.Count("on_cpu_read"), size_t {0});
	CHECK_EQ(Fake::Rd(kOut, 4), uint64_t {0xeeeeeeeeu});
}

// Memory that cannot be read: skipped and counted, the output keeps its bytes.
void TestUnreadable() {
	Rig r;
	const auto op = Layout();
	r.ports.copy_out = [](uint64_t, void*, uint64_t) { return false; };
	const uint64_t bad = Ctr(stats::Ctr::BadPackets);
	(void)r.back->Execute(OpBuf::Make(OpKind::BundleCompact, op).View(), E());
	CHECK_EQ(Ctr(stats::Ctr::BadPackets), bad + 1);
	CHECK_EQ(r.Writes(), size_t {0});
	CHECK_EQ(Fake::Rd(kOut, 4), uint64_t {0xeeeeeeeeu});
}

// The op reads and writes guest memory on the CPU: the renderer's draw stage records its queued draws first (Kyty ExecuteOp: a fence).
std::vector<uint32_t> g_fences;
void TestFence() {
	const uint32_t f = DrawPacketFence(OpKind::BundleCompact);
	CHECK(f != kDrawPacketKeeps && f != kDrawPacketLabel);
	CHECK_EQ(f, 32u + static_cast<uint32_t>(OpKind::BundleCompact));
	CHECK(f < 96u);
	Options o = Opt(); o.draw_stage = true;
	Rig r(o);
	g_fences.clear();
	r.rend.draw_packet = [](uint32_t fence) { g_fences.push_back(fence); };
	(void)r.back->Execute(OpBuf::Make(OpKind::BundleCompact, Layout()).View(), E());
	CHECK(g_fences.size() == 1 && g_fences[0] == f);
}

// The matcher: the kernel's bytes match, once read per address; other code, unreadable code and a null address do not.
std::atomic<int> g_copies {0};
uint64_t g_kernel_at = 0;
bool CopyCode(uint64_t addr, void* dst, uint64_t size) {
	g_copies.fetch_add(1);
	if (addr == 0xdead00) return false;
	std::memset(dst, 0x5a, size);
	if (addr == g_kernel_at && size == BC::kKernelCodeSize) std::memcpy(dst, BC::kKernelCode, size);
	return true;
}
void TestMatcher() {
	bundle::KernelMatcher m;
	g_kernel_at = 0x777700; g_copies = 0;
	bool first = false;
	CHECK(m.Is(0x777700, &CopyCode, &first) && first);
	CHECK(m.Is(0x777700, &CopyCode, &first) && !first); // the verdict is kept
	CHECK_EQ(g_copies.load(), 1);
	CHECK(!m.Is(0x888800, &CopyCode, &first) && !first);
	CHECK(!m.Is(0x888800, &CopyCode));
	CHECK_EQ(g_copies.load(), 2);
	CHECK(!m.Is(0xdead00, &CopyCode));
	CHECK(!m.Is(0, &CopyCode));
	CHECK(!m.Is(0x777700 + 0x100, nullptr));
	CHECK_EQ(m.Known(), size_t {3});
	// one changed byte is another kernel
	static uint8_t near_miss[BC::kKernelCodeSize];
	std::memcpy(near_miss, BC::kKernelCode, sizeof(near_miss)); near_miss[0x100] ^= 1u;
	CHECK(BC::MatchesKernel(BC::kKernelCode) && !BC::MatchesKernel(near_miss));
}
void TestMatcherThreads() {
	bundle::KernelMatcher m;
	g_kernel_at = 0x999900;
	std::atomic<int> hits {0}, firsts {0}, misses {0};
	std::vector<std::thread> t;
	for (int i = 0; i < 4; i++) t.emplace_back([&] {
		for (int n = 0; n < 2000; n++) {
			bool first = false;
			if (m.Is(0x999900, &CopyCode, &first)) hits++;
			if (first) firsts++;
			if (!m.Is(0xa00000 + static_cast<uint64_t>(n % 64) * 0x100, &CopyCode)) misses++;
		}
	});
	for (auto& x : t) x.join();
	CHECK_EQ(hits.load(), 8000);
	CHECK_EQ(misses.load(), 8000);
	CHECK_EQ(firsts.load(), 1); // the log line is said once
	CHECK_EQ(m.Known(), size_t {65});
}

// ---- through the front and the glue: a parsed stream with the kernel bound --------------------------------------------------
using namespace Keel::Cp::ftest;
struct GlueEnv {
	Fake::State                st;
	Config                     cfg;
	std::unique_ptr<back::Back> back;
	std::unique_ptr<back::EngineCore> core;
	glue::Runtime              rt;
	explicit GlueEnv(bool word) {
		Fake::g = &st;
		cfg.mode = Mode::Keel; cfg.bundle_compact = word;
		back = std::make_unique<back::Back>(Fake::Table(), Fake::PortsTable(), Opt());
		back::CoreOptions co;
		core = std::make_unique<back::EngineCore>(*back, co);
		back->SetDeps(core->AsDeps());
		rt.back = back.get(); rt.core = core.get(); rt.renderer = Fake::Table(); rt.ports = Fake::PortsTable(); rt.config = &cfg;
		ResetFrontGlue();
	}
	~GlueEnv() { core.reset(); back.reset(); Fake::g = nullptr; }
	size_t Count(const char* prefix) const { size_t n = 0; for (auto& c : st.calls) n += c.rfind(prefix, 0) == 0; return n; }
};
sched::Submission Sub(const Words& w, uint64_t seq) {
	sched::Submission s; s.kind = sched::Kind::Graphics; s.queue_id = 0; s.queue = sched::QueueIndex(0);
	s.addr = Addr(w.data()); s.dwords = static_cast<uint32_t>(w.size()); s.sequence = seq; return s;
}
// COMPUTE_PGM_LO / HI = code address >> 8 / >> 40, COMPUTE_USER_DATA_0.. = the kernel's parameters, then DISPATCH_DIRECT.
Words KernelStream(uint64_t code, const BundleCompactOp& op) {
	Words w = SetSh(0x20C, {static_cast<uint32_t>(code >> 8u), static_cast<uint32_t>(code >> 40u)});
	Words ud = {Hdr(2 + 16, 0x76), 0x240};
	for (uint32_t v : op.user_data) ud.push_back(v);
	Cat(w, ud);
	Cat(w, Words {Hdr(5, 0x15), 1, 1, 1, 1}); // DISPATCH_DIRECT 1 1 1
	return w;
}
void PutKernel(uint64_t code) { Fake::Wr(code, BC::kKernelCode, BC::kKernelCodeSize); }

void TestGlueOn() {
	GlueEnv e(true);
	const auto op = Layout();
	PutKernel(0x4100000);
	const Words w = KernelStream(0x4100000, op);
	auto s = Sub(w, 1);
	const uint64_t done = Ctr(stats::Ctr::BundleCompacts);
	const auto r = RunFrontSlice(s, e.rt);
	CHECK(r.end == sched::SliceEnd::Complete && r.progress);
	CHECK_EQ(e.Count("dispatch"), size_t {0}); // the kernel's dispatch never reaches the renderer
	CHECK_EQ(Ctr(stats::Ctr::BundleCompacts), done + 1);
	CHECK_EQ(Fake::Rd(kOut, 4), uint64_t {2 * kR});
	CHECK_EQ(Fake::Rd(kOut + 16, 8), 0x1212121212121212ull);
	// a second dispatch of the same kernel compacts again (new input), a dispatch of another program is a dispatch
	const uint32_t all[kN] = {0, 2, 2, 0};
	Fake::Wr(kIn, all, sizeof(all));
	Words w2 = KernelStream(0x4100000, op);
	Cat(w2, SetSh(0x20C, {static_cast<uint32_t>(0x4200000u >> 8u), 0}));
	Cat(w2, Words {Hdr(5, 0x15), 3, 4, 5, 1});
	auto s2 = Sub(w2, 2);
	(void)RunFrontSlice(s2, e.rt);
	CHECK_EQ(Ctr(stats::Ctr::BundleCompacts), done + 2);
	CHECK_EQ(Fake::Rd(kOut, 4), uint64_t {4 * kR});
	CHECK_EQ(e.Count("dispatch 3 4 5"), size_t {1});
}
// Negative: the word off, the same stream: the dispatch goes to the renderer and the output region is untouched.
void TestGlueOff() {
	GlueEnv e(false);
	const auto op = Layout();
	PutKernel(0x4300000);
	const Words w = KernelStream(0x4300000, op);
	auto s = Sub(w, 1);
	const uint64_t done = Ctr(stats::Ctr::BundleCompacts);
	(void)RunFrontSlice(s, e.rt);
	CHECK_EQ(e.Count("dispatch 1 1 1"), size_t {1});
	CHECK_EQ(Ctr(stats::Ctr::BundleCompacts), done);
	CHECK_EQ(Fake::Rd(kOut, 4), uint64_t {0xeeeeeeeeu});
}
// The word on, another program at the bound address: a plain dispatch.
void TestGlueOtherKernel() {
	GlueEnv e(true);
	const auto op = Layout();
	uint8_t other[BC::kKernelCodeSize]; std::memcpy(other, BC::kKernelCode, sizeof(other)); other[7] ^= 0x80u;
	Fake::Wr(0x4400000, other, sizeof(other));
	const Words w = KernelStream(0x4400000, op);
	auto s = Sub(w, 1);
	const uint64_t done = Ctr(stats::Ctr::BundleCompacts);
	(void)RunFrontSlice(s, e.rt);
	CHECK_EQ(e.Count("dispatch 1 1 1"), size_t {1});
	CHECK_EQ(Ctr(stats::Ctr::BundleCompacts), done);
	CHECK_EQ(Fake::Rd(kOut, 4), uint64_t {0xeeeeeeeeu});
}
// The recorder is its own thread in the live runtime: the same slice from another thread.
void TestGlueOtherThread() {
	GlueEnv e(true);
	const auto op = Layout();
	PutKernel(0x4500000);
	const Words w = KernelStream(0x4500000, op);
	auto s = Sub(w, 1);
	std::thread t([&] { (void)RunFrontSlice(s, e.rt); });
	t.join();
	CHECK_EQ(Fake::Rd(kOut, 4), uint64_t {2 * kR});
	CHECK_EQ(e.Count("dispatch"), size_t {0});
}
} // namespace

int main() {
	TestCompacts();
	TestAllEmpty();
	TestBadLayout();
	TestUnreadable();
	TestFence();
	TestMatcher();
	TestMatcherThreads();
	TestGlueOn();
	TestGlueOff();
	TestGlueOtherKernel();
	TestGlueOtherThread();
	return Finish("cp_bundle_test");
}
