// SPDX-License-Identifier: GPL-2.0-only
// keel_cp CPU bench (design 7.10, 8.2 step 3): ns an op through Back::Execute against a no-op renderer. CPU only. This says what
// the back's own overhead is per op; it is NOT a frame-time claim and says nothing about Kyty until the same ops are timed through
// Kyty's executor (tools/keel/cpdiff + the KEEL_CP_STATS line in both modes). Usage: cp_bench [ops=2000000]
// Further rows (decode + front ns a packet, op ring ns an op) come from the parts that own them.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "keel/cp/back.h"
#include "keel/cp/stats.h"

using namespace Keel;
using namespace Keel::Cp;

namespace {
uint64_t g_sink = 0;
Regs     g_regs {reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1),
             reinterpret_cast<Libs::Graphics::HW::Shader*>(1)};
uint64_t g_tick = 1;

const Renderer* NoopRenderer() {
	static Renderer r;
	r = Renderer {};
	r.draw_auto  = [](uint64_t, const Regs&, const DrawAuto& d) { g_sink += d.vertex_count; };
	r.draw_index = [](uint64_t, const Regs&, const DrawIndex& d) { g_sink += d.index_count; };
	r.draw_indirect = [](uint64_t, const Regs&, const DrawIndirect&) { return true; };
	r.dispatch   = [](uint64_t, const Regs&, const Dispatch& d) { g_sink += d.groups[0]; };
	r.fill = [](uint64_t, uint64_t, uint32_t, bool) {};
	r.copy = [](uint64_t, uint64_t, uint64_t, bool, bool) {};
	r.write_data = [](uint64_t, const void*, uint64_t) { return true; };
	r.on_cpu_read = [](uint64_t, uint64_t) { return true; };
	r.is_mapped = [](uint64_t, uint64_t) { return true; };
	r.current_tick = [] { return g_tick; };
	r.known_gpu_tick = [] { return g_tick; };
	r.flush = [](FlushCause, bool) { return g_tick++; };
	r.defer_priority = [](void (*fn)(void*), void* a, DeferKind) { fn(a); };
	r.barrier = [](BarrierKind) {};
	r.take_query_clear = [](uint64_t, uint64_t) { return false; };
	return &r;
}
const Ports* NoopPorts() {
	static Ports p;
	p = {};
	p.write = [](uint64_t, const void*, uint64_t) { return true; };
	p.wake_address = [](uint64_t) {};
	p.interrupt = [](int, uint32_t) {};
	p.copy_out = [](uint64_t, void*, uint64_t) { return true; };
	p.reference_clock = [] { return uint64_t {1}; };
	return &p;
}
struct Rec {
	OpHeader h {}; alignas(8) uint8_t payload[256] {}; std::vector<uint8_t> data;
	template <typename T> static Rec Make(OpKind k, const T& p, const void* d = nullptr, uint32_t n = 0) {
		Rec r; r.h.kind = k; r.h.data_size = n; std::memcpy(r.payload, &p, sizeof(T));
		if (d) r.data.assign(static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
		return r;
	}
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = data.empty() ? nullptr : data.data(); return v; }
};
double Time(back::Back& b, const Rec& r, const back::Env& e, uint64_t n) {
	const OpView v = r.View();
	for (uint64_t i = 0; i < n / 10; i++) b.Execute(v, e); // warm
	const auto t0 = std::chrono::steady_clock::now();
	for (uint64_t i = 0; i < n; i++) b.Execute(v, e);
	const auto t1 = std::chrono::steady_clock::now();
	return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(n);
}
} // namespace

int main(int argc, char** argv) {
	const uint64_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 2000000;
	back::Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0;
	back::Back b(NoopRenderer(), NoopPorts(), o);
	b.BeginSubmission();
	back::Env e; e.regs = &g_regs;
	DrawIndexOp di; di.index_count = 6; di.instance_count = 1;
	DrawAutoOp da; da.vertex_count = 3; da.instance_count = 1;
	DispatchDirectOp dd; dd.x = dd.y = dd.z = 1;
	EndOfPipeOp eop; eop.dst = 0x1000; eop.value = 1; eop.event_write_source = 2; eop.eop_event_type = 0x2f; eop.event_index = 6; eop.size = 4;
	uint32_t wv = 7; WriteDataOp wd; wd.dst = 0x2000; wd.dw_num = 1;
	DmaDataOp dma; dma.dst = 0x3000; dma.src = 5; dma.src_sel = 2; dma.num_bytes = 64;
	EventWriteOp ew; ew.event_type = 7;
	struct { const char* name; Rec rec; } rows[] = {
	    {"DrawIndex", Rec::Make(OpKind::DrawIndex, di)}, {"DrawAuto", Rec::Make(OpKind::DrawAuto, da)},
	    {"DispatchDirect", Rec::Make(OpKind::DispatchDirect, dd)}, {"EndOfPipe (null labels)", Rec::Make(OpKind::EndOfPipe, eop)},
	    {"WriteData (timeline)", Rec::Make(OpKind::WriteData, wd, &wv, 4)}, {"DmaData fill", Rec::Make(OpKind::DmaData, dma)},
	    {"EventWrite barrier", Rec::Make(OpKind::EventWrite, ew)}};
	std::printf("keel_cp back bench: %llu ops a row, no-op renderer, null scope hook (ns an op; NOT a frame-time claim)\n", static_cast<unsigned long long>(n));
	for (auto& r : rows) {
		// the EOP row allocates a deferred closure per op (run inline by this renderer): its cost is part of the row
		std::printf("  %-28s %8.1f ns\n", r.name, Time(b, r.rec, e, n));
	}
	std::printf("sink %llu\n", static_cast<unsigned long long>(g_sink));
	return 0;
}
