// SPDX-License-Identifier: GPL-2.0-only
// keel_cp back, KEEL_CP_QUERY_ORDER: the occlusion-query routing of Kyty's command processor under psm.
//  - EVENT_WRITE 0x39 (ZPASS_DONE dump): Renderer::query_result(address, value) first; taken -> the CP writes nothing (psm orders
//    the synthetic "visible" answer on the GPU timeline and batches it); declined -> today's CP write.
//  - WRITE_DATA of zeros over query memory (the game's clear of a query block, not "one address"): queue_query_clear before
//    draw_packet; queued -> the op keeps the draw stage (fence 0xff instead of 32 + kind) and Back::WriteData finds the clear
//    taken (take_query_clear), so nothing is written twice.
// The model below is psm's: a clear is queued only over memory a query answer was taken for, and only for zeros; the queued
// clear is remembered for the one next take on the same thread. Synthetic data only.
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../check.h"
#include "fake_renderer.h"
#include "keel/cp/back.h"
#include "keel/cp/back_ports.h"

using namespace Keel;
using namespace Keel::Cp;
using namespace Keel::Cp::back;

namespace {
struct OpBuf {
	OpHeader h {}; alignas(8) uint8_t payload[256] {}; std::vector<uint32_t> words;
	template <typename T> static OpBuf Make(OpKind k, const T& p) { OpBuf b; b.h.kind = k; std::memcpy(b.payload, &p, sizeof(T)); return b; }
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = words.empty() ? nullptr : reinterpret_cast<const uint8_t*>(words.data()); return v; }
};
Regs g_regs { reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1), reinterpret_cast<Libs::Graphics::HW::Shader*>(1) };
Env E() { Env e; e.regs = &g_regs; e.event_id = 0x21; return e; }

struct Model { // psm Sync::QueryResult / QueueQueryClear / TakeQueryClear, reduced
	bool take_results = true;
	std::set<uint64_t> known; // 256-byte pieces a result was taken for
	std::vector<std::pair<uint64_t, uint64_t>> results, clears;
	std::pair<uint64_t, uint64_t> queued {0, 0};
	std::vector<uint32_t> fences;
	uint32_t takes = 0, taken = 0;
};
Model* s_m = nullptr;

constexpr uint64_t kSpan = (16u * 2u - 1u) * 8u; // 16 counters 16 bytes apart (psm QuerySpan)

struct Rig {
	Fake::State st;
	Model       m;
	Renderer    rend;
	std::unique_ptr<Back> back;
	std::unique_ptr<EngineCore> core;
	Rig(bool word, bool hooks = true, bool stage = true) {
		Fake::g = &st; s_m = &m;
		rend = *Fake::Table();
		rend.draw_packet = [](uint32_t f) { s_m->fences.push_back(f); };
		rend.take_query_clear = [](uint64_t dst, uint64_t bytes) {
			s_m->takes++;
			const bool q = bytes != 0 && s_m->queued == std::pair {dst, bytes};
			s_m->queued = {0, 0};
			if (q) s_m->taken++;
			return q;
		};
		if (hooks) {
			rend.query_result = [](uint64_t a, uint64_t v) {
				if (!s_m->take_results) return false;
				s_m->results.push_back({a, v});
				for (uint64_t p = a >> 8u; p <= (a + kSpan - 1u) >> 8u; p++) s_m->known.insert(p);
				return true;
			};
			rend.queue_query_clear = [](uint64_t dst, const void* data, uint64_t bytes) {
				s_m->queued = {0, 0};
				if (bytes < 16u || (bytes & 3u) != 0) return false;
				for (uint64_t p = dst >> 8u; p <= (dst + bytes - 1u) >> 8u; p++) if (!s_m->known.contains(p)) return false;
				const auto* w = static_cast<const uint32_t*>(data);
				for (uint64_t i = 0; i < bytes / 4u; i++) if (w[i] != 0) return false;
				s_m->queued = {dst, bytes}; s_m->clears.push_back({dst, bytes});
				return true;
			};
		}
		Options o; o.gfx_slice_draws = 0; o.eop_flush_batch = 1000; o.idle_flush_draws = 0; o.query_order = word; o.draw_stage = stage;
		back = std::make_unique<Back>(&rend, Fake::PortsTable(), o);
		core = std::make_unique<EngineCore>(*back, CoreOptions {});
		back->SetDeps(core->AsDeps());
		back->BeginSubmission();
	}
	~Rig() { core.reset(); back.reset(); Fake::g = nullptr; s_m = nullptr; }
	void Run(const OpBuf& b) { (void)back->Execute(b.View(), E()); }
	void Dump(uint64_t addr) { EventWriteOp e {}; e.event_type = 0x39; e.event_index = 1; e.address = addr; Run(OpBuf::Make(OpKind::EventWrite, e)); }
	// WRITE_DATA to memory (dst_sel 0 as Keel decodes it), n dwords of `value`; one = "write one address" (control bit 16)
	void Write(uint64_t dst, uint32_t n, uint32_t value, bool one = false) {
		WriteDataOp w; w.dst = dst; w.dw_num = n; w.write_control = one ? 1u << 16u : 0u;
		OpBuf b = OpBuf::Make(OpKind::WriteData, w); b.words.assign(n, value); Run(b);
	}
	uint32_t LastFence() const { return m.fences.empty() ? 0u : m.fences.back(); }
};
constexpr uint32_t kWriteDataFence = 32u + static_cast<uint32_t>(OpKind::WriteData);

// Word off: no question to the renderer; the dump is written by the CP (ready bit + counter); the clear drains the stage and
// is written by the CP. Exactly today's behaviour.
void TestOff() {
	Rig r(false);
	r.Dump(0x10000);
	CHECK(r.m.results.empty());
	CHECK_EQ(Fake::Rd(0x10000), (1ull << 63u) | 0u);
	r.Write(0x10000, 64, 0);
	CHECK(r.m.clears.empty());
	CHECK_EQ(r.LastFence(), kWriteDataFence);
	CHECK_EQ(r.m.taken, 0u);
	CHECK_EQ(Fake::Rd(0x10000), uint64_t {0}); // the CP wrote the zeros
}

// Word on, answer taken: no CP write of the dump, the counter still advances (the next declined dump shows it).
void TestDumpTaken() {
	Rig r(true);
	Fake::Wr(0x20000, "\x11\x11\x11\x11\x11\x11\x11\x11", 8);
	r.Dump(0x20000);
	CHECK_EQ(r.m.results.size(), size_t {1});
	CHECK(r.m.results.size() >= 1 && r.m.results[0].second == ((1ull << 63u) | 0u));
	CHECK_EQ(Fake::Rd(0x20000), 0x1111111111111111ull); // untouched by the CP
	r.Dump(0x20100);
	CHECK(r.m.results.size() >= 2 && r.m.results[1].second == ((1ull << 63u) | 1u));
	r.m.take_results = false; // declined: today's CP write, with the counter where it got to
	r.Dump(0x30000);
	CHECK_EQ(Fake::Rd(0x30000), (1ull << 63u) | 2u);
}

// Word on, a clear of answered memory: queued, the stage is kept (0xff), WriteData finds it taken: no guest write, no
// write_data call.
void TestClearQueued() {
	Rig r(true);
	r.Dump(0x40000);
	Fake::Wr(0x40000, "\x22\x22\x22\x22\x22\x22\x22\x22", 8);
	const size_t calls = r.st.calls.size();
	r.Write(0x40000, 64, 0);
	CHECK_EQ(r.m.clears.size(), size_t {1});
	CHECK(!r.m.clears.empty() && r.m.clears[0] == std::make_pair(uint64_t {0x40000}, uint64_t {256}));
	CHECK_EQ(r.LastFence(), kDrawPacketKeeps);
	CHECK_EQ(r.m.taken, 1u);
	CHECK_EQ(Fake::Rd(0x40000), 0x2222222222222222ull); // not written by the CP (psm writes it with the batch)
	CHECK_EQ(r.st.calls.size(), calls);                  // no write_data
}

// Word on, declined clears: memory with no answer, non-zero data, "one address": the stage is drained and the CP writes.
void TestClearDeclined() {
	Rig r(true);
	r.Write(0x50000, 64, 0); // no answer was taken there
	CHECK(r.m.clears.empty());
	CHECK_EQ(r.LastFence(), kWriteDataFence);
	CHECK_EQ(Fake::Rd(0x50000), uint64_t {0});
	r.Dump(0x60000);
	r.Write(0x60000, 8, 7); // not zeros
	CHECK(r.m.clears.empty());
	CHECK_EQ(Fake::Rd(0x60000, 4), uint64_t {7});
	r.Write(0x60000, 8, 0, true); // one address: never asked
	CHECK(r.m.clears.empty());
	CHECK_EQ(r.m.taken, 0u);
}

// The queued clear is for the one op that queued it: a later declined WRITE_DATA at the same address is written by the CP.
void TestClearNotReused() {
	Rig r(true);
	r.Dump(0x70000);
	r.Write(0x70000, 64, 0);
	CHECK_EQ(r.m.taken, 1u);
	r.Write(0x70000, 64, 5); // non-zero: declined, and the old queue entry is gone
	CHECK_EQ(r.m.taken, 1u);
	CHECK_EQ(Fake::Rd(0x70000, 4), uint64_t {5});
}

// A renderer without the hooks (ABI 4 table): the word changes nothing.
void TestNoHooks() {
	std::vector<std::string> ev[2];
	for (int w = 0; w < 2; w++) {
		Rig r(w == 1, false);
		r.Dump(0x80000); r.Write(0x80000, 64, 0); r.Dump(0x80100);
		CHECK_EQ(Fake::Rd(0x80100), (1ull << 63u) | 1u);
		ev[w] = r.st.calls;
		CHECK_EQ(r.LastFence(), kDrawPacketKeeps); // (the last op is a dump: events keep)
	}
	CHECK(ev[0] == ev[1]);
}

// Without the draw stage the clear is still queued and taken (the fence only matters with the stage).
void TestNoStage() {
	Rig r(true, true, false);
	r.Dump(0x90000);
	r.Write(0x90000, 64, 0);
	CHECK(r.m.fences.empty());
	CHECK_EQ(r.m.taken, 1u);
}

// conformance query_answers_alone (keelonecp 12-13): a declined (or unordered) dump publishes the answer into all 16 DB slots,
// 16 bytes apart, and leaves the other counter of each pair alone (Kyty ExecEventWrite). Negative control: before the fix only
// slot 0 was written, so slot 15 kept the clear's zeros.
void TestDumpAllDbs() {
	for (const bool word : {false, true}) {
		Rig r(word);
		r.m.take_results = false; // declined: the CP writes
		std::vector<uint8_t> marks(32u * 8u, 0x5a);
		Fake::Wr(0xa0000, marks.data(), marks.size());
		r.Dump(0xa0000);
		CHECK_EQ(Fake::Rd(0xa0008 + 15u * 16u), 0x5a5a5a5a5a5a5a5aull); // the other counter of a pair: untouched
		r.Dump(0xa0008); // the end counters, 8 bytes into the block
		for (uint32_t db = 0; db < 16u; db++) {
			CHECK_EQ(Fake::Rd(0xa0000 + db * 16u), (1ull << 63u) | 0u);
			CHECK_EQ(Fake::Rd(0xa0008 + db * 16u), (1ull << 63u) | 1u);
		}
		CHECK_EQ(Fake::Rd(0xa0000 + 32u * 8u, 1), uint64_t {0}); // nothing past the last end slot
	}
}
} // namespace

int main() {
	TestDumpAllDbs();
	TestOff();
	TestDumpTaken();
	TestClearQueued();
	TestClearDeclined();
	TestClearNotReused();
	TestNoHooks();
	TestNoStage();
	return Finish("cp_query_order_test");
}
