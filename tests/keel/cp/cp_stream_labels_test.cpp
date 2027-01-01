// SPDX-License-Identifier: GPL-2.0-only
// KEEL_CP_STREAM_LABELS (bug fix, default on): a DMA fill or WRITE_DATA of one 4/8-byte word goes through the label policy, as
// Kyty's psm seam does (psm_seam_sync.mm FillLabel / TryWriteDataGpu + WriteLabel; rules L11, L13, L15 of
// keel-cp-labels-rules): a reset under NPS5_PSM_LABELS=auto is written at record time, a write under a pending end-of-pipe label
// goes behind it, the rest takes Renderer::label_fill and becomes a timeline label. Before the fix every such word was a renderer
// fill / write_data (hundreds of GPU fills a frame in a UE5 title). Synthetic data only.
#include <algorithm>
#include <cstring>
#include <memory>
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
	OpHeader h {}; alignas(8) uint8_t payload[256] {}; uint32_t data[8] {};
	template <typename T> static OpBuf Make(OpKind k, const T& p) { OpBuf b; b.h.kind = k; std::memcpy(b.payload, &p, sizeof(T)); return b; }
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = reinterpret_cast<const uint8_t*>(data); return v; }
};
Regs g_regs { reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1), reinterpret_cast<Libs::Graphics::HW::Shader*>(1) };
Env E() { Env e; e.regs = &g_regs; e.event_id = 0x21; return e; }
uint64_t Ctr(stats::Ctr c) { return stats::Global().Get(c); }
bool g_label_fill_ok = false;

struct Rig {
	Fake::State st;
	Renderer rend;
	std::unique_ptr<Back> back;
	std::unique_ptr<EngineCore> core;
	Rig(bool auto_mode, bool word = true, bool label_fill_ok = true) {
		Fake::g = &st;
		st.schedule = Fake::Schedule::NLate; // labels stay pending until CompleteAll
		rend = *Fake::Table();
		g_label_fill_ok = label_fill_ok;
		rend.label_fill = +[](uint64_t a, uint64_t n, uint32_t v) { Fake::Note("label_fill %llx %llu %u ok=%d", (unsigned long long)a, (unsigned long long)n, v, g_label_fill_ok); return g_label_fill_ok; };
		Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0; o.stream_labels = word;
		back = std::make_unique<Back>(&rend, Fake::PortsTable(), o);
		CoreOptions co; co.labels_auto = auto_mode;
		core = std::make_unique<EngineCore>(*back, co);
		back->SetDeps(core->AsDeps());
		back->BeginSubmission();
	}
	~Rig() { Fake::CompleteAll(); core.reset(); back.reset(); Fake::g = nullptr; }
	void Fill(uint64_t dst, uint32_t bytes, uint32_t value, bool gds = false) {
		DmaDataOp d; d.dst = dst; d.src = value; d.num_bytes = bytes; d.src_sel = 2; d.dst_sel = gds ? 1 : 0;
		(void)back->Execute(OpBuf::Make(OpKind::DmaData, d).View(), E());
	}
	void Write(uint64_t dst, uint32_t dwords, uint32_t v0, uint32_t v1 = 0) {
		WriteDataOp w; w.dst = dst; w.dw_num = dwords;
		OpBuf b = OpBuf::Make(OpKind::WriteData, w); b.data[0] = v0; b.data[1] = v1;
		(void)back->Execute(b.View(), E());
	}
	void Eop(uint64_t dst, uint32_t value) {
		EndOfPipeOp e; e.dst = dst; e.value = value; e.event_write_source = 2; e.eop_event_type = 0x2f; e.event_index = 6; e.size = 4;
		(void)back->Execute(OpBuf::Make(OpKind::EndOfPipe, e).View(), E());
	}
	size_t Calls(const char* prefix) const { return static_cast<size_t>(std::count_if(st.calls.begin(), st.calls.end(), [&](const std::string& c) { return c.rfind(prefix, 0) == 0; })); }
	size_t Events(const char* prefix) const { return static_cast<size_t>(std::count_if(st.events.begin(), st.events.end(), [&](const std::string& c) { return c.rfind(prefix, 0) == 0; })); }
	size_t Labels() { std::lock_guard<std::mutex> g(core->Mu()); return core->Engine().table().Count(); }
};
void Put(uint64_t addr, uint32_t v) { Fake::Wr(addr, &v, 4); }
uint32_t Get(uint64_t addr) { return static_cast<uint32_t>(Fake::Rd(addr, 4)); }

// Auto: a reset (fill with 0) is written at record time: no renderer fill, no label, no wake.
void TestAutoResetNow() {
	Rig r(true);
	Put(0x5000, 7);
	const uint64_t now = Ctr(stats::Ctr::LabelCpuNow);
	r.Fill(0x5000, 4, 0);
	CHECK_EQ(Get(0x5000), 0u);
	CHECK_EQ(r.Calls("fill "), size_t {0});
	CHECK_EQ(r.Calls("label_fill"), size_t {0});
	CHECK_EQ(r.Events("write 5000 4"), size_t {1});
	CHECK_EQ(r.Events("wake"), size_t {0});
	CHECK_EQ(r.Labels(), size_t {0});
	CHECK_EQ(Ctr(stats::Ctr::LabelCpuNow), now + 1);
	// 8 bytes: both halves
	Put(0x5010, 7); Put(0x5014, 9);
	r.Fill(0x5010, 8, 0);
	CHECK_EQ(Get(0x5010), 0u); CHECK_EQ(Get(0x5014), 0u);
	CHECK_EQ(r.Calls("fill "), size_t {0});
}
// Split: the same reset takes the label path: Renderer::label_fill, a timeline label the CP sees at once, a wake at completion,
// and no guest write by the CP.
void TestSplitTimeline() {
	Rig r(false);
	Put(0x5100, 7);
	const uint64_t tl = Ctr(stats::Ctr::LabelTimeline);
	r.Fill(0x5100, 4, 0);
	CHECK_EQ(r.Calls("label_fill 5100 4 0"), size_t {1});
	CHECK_EQ(r.Calls("fill "), size_t {0});
	CHECK_EQ(Get(0x5100), 7u); // the GPU writes it, not the CP
	CHECK_EQ(r.Labels(), size_t {1});
	CHECK_EQ(Ctr(stats::Ctr::LabelTimeline), tl + 1);
	{ std::lock_guard<std::mutex> g(r.core->Mu()); uint32_t seen = 0xffffffffu; CHECK(r.core->Engine().table().CpVisibleValue(0x5100, 4, &seen)); CHECK_EQ(seen, 0u); }
	CHECK_EQ(r.Events("wake"), size_t {0});
	Fake::CompleteAll();
	CHECK_EQ(r.Events("wake 5100"), size_t {1});
	CHECK_EQ(r.Events("write"), size_t {0});
	CHECK_EQ(r.Labels(), size_t {0});
}
// The renderer refuses the label fill (GPU idle, bytes GPU-written): the general fill, no label.
void TestLabelFillRefused() {
	Rig r(false, true, false);
	r.Fill(0x5200, 4, 5);
	CHECK_EQ(r.Calls("label_fill 5200"), size_t {1});
	CHECK_EQ(r.Calls("fill 5200 4 5 gds=0"), size_t {1});
	CHECK_EQ(r.Labels(), size_t {0});
}
// A pending end-of-pipe label over the word: the fill goes behind it (guest order = packet order), in both modes.
void TestBehindLabel() {
	for (int mode = 0; mode < 2; mode++) {
		Rig r(mode == 1);
		Put(0x5300, 3);
		r.Eop(0x5300, 1);
		const uint64_t behind = Ctr(stats::Ctr::LabelBehind);
		r.Fill(0x5300, 4, 0);
		CHECK_EQ(Get(0x5300), 3u); // nothing reached the guest yet
		CHECK_EQ(r.Calls("fill "), size_t {0});
		CHECK_EQ(r.Calls("label_fill"), size_t {0});
		CHECK_EQ(r.Labels(), size_t {2});
		CHECK_EQ(Ctr(stats::Ctr::LabelBehind), behind + 1);
		Fake::CompleteAll();
		CHECK_EQ(Get(0x5300), 0u); // the label's 1, then the fill's 0
		CHECK_EQ(r.Labels(), size_t {0});
	}
}
// Not a label word: other sizes and GDS fills stay renderer fills.
void TestNotAWord() {
	Rig r(true);
	r.Fill(0x5400, 16, 0);
	r.Fill(0x5500, 12, 0);
	r.Fill(0x40, 4, 0, true);
	r.Fill(0x5600, 6, 0);
	CHECK_EQ(r.Calls("fill "), size_t {4});
	CHECK_EQ(r.Calls("fill 40 4 0 gds=1"), size_t {1});
	CHECK_EQ(r.Events("write"), size_t {0});
}
// Negative: the word off, every fill is a renderer fill (the behaviour before the fix).
void TestWordOff() {
	Rig r(true, false);
	Put(0x5700, 7);
	r.Fill(0x5700, 4, 0);
	r.Write(0x5710, 1, 0);
	CHECK_EQ(r.Calls("fill 5700 4 0 gds=0"), size_t {1});
	CHECK_EQ(Get(0x5700), 7u);
	CHECK_EQ(r.Calls("write_data 5710"), size_t {1});
	CHECK_EQ(r.Calls("label_fill"), size_t {0});
}
// Auto: a word the game's CPU writes too (memory holds a value the stream never wrote) is written at record time from then
// on, and a non-zero fill wakes sleepers.
void TestAutoCpuWord() {
	Rig r(true);
	r.Fill(0x5800, 4, 5); // first: timeline (label_fill)
	CHECK_EQ(r.Calls("label_fill 5800 4 5"), size_t {1});
	Fake::CompleteAll();
	Put(0x5800, 9); // the game wrote it
	r.Fill(0x5800, 4, 5);
	CHECK_EQ(r.Calls("label_fill 5800"), size_t {1}); // not again
	CHECK_EQ(Get(0x5800), 5u);
	CHECK_EQ(r.Events("wake 5800"), size_t {2}); // completion of the first + the record-time write
}
// GPU-written bytes are never read or written by the CP: timeline, whatever the value.
void TestGpuWritten() {
	Rig r(true);
	for (uint64_t i = 0; i < 4; i++) r.st.gpu_written[0x5900 + i] = 1;
	r.rend.is_gpu_written = +[](uint64_t a, uint64_t) { return Fake::g->gpu_written.count(a) != 0; };
	r.back = nullptr; r.core = nullptr; // rebuild on the changed table
	Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0;
	r.back = std::make_unique<Back>(&r.rend, Fake::PortsTable(), o);
	CoreOptions co; co.labels_auto = true;
	r.core = std::make_unique<EngineCore>(*r.back, co);
	r.back->SetDeps(r.core->AsDeps());
	r.back->BeginSubmission();
	r.Fill(0x5900, 4, 0);
	CHECK_EQ(r.Calls("label_fill 5900 4 0"), size_t {1});
	CHECK_EQ(r.Events("write"), size_t {0});
	CHECK_EQ(r.Calls("copy_out 5900"), size_t {0});
}
// WRITE_DATA of one word. Auto + zero: the CPU path (written now). Split: label_fill per dword and a timeline label that replaces
// the CP's view; refused -> Renderer::write_data as before. More dwords: never the label path.
void TestWriteData() {
	{
		Rig r(true);
		Put(0x6000, 7);
		const uint64_t cpu = Ctr(stats::Ctr::WriteDataCpu);
		r.Write(0x6000, 1, 0);
		CHECK_EQ(Get(0x6000), 0u);
		CHECK_EQ(r.Calls("write_data"), size_t {0});
		CHECK_EQ(r.Calls("label_fill"), size_t {0});
		CHECK_EQ(Ctr(stats::Ctr::WriteDataCpu), cpu + 1);
	}
	{
		Rig r(false);
		Put(0x6100, 7);
		r.Write(0x6100, 2, 0x11, 0x22);
		CHECK_EQ(r.Calls("label_fill 6100 4 17"), size_t {1});
		CHECK_EQ(r.Calls("label_fill 6104 4 34"), size_t {1});
		CHECK_EQ(r.Calls("write_data"), size_t {0});
		CHECK_EQ(Get(0x6100), 7u);
		CHECK_EQ(r.Labels(), size_t {1});
		{ std::lock_guard<std::mutex> g(r.core->Mu()); uint64_t seen = 0; CHECK(r.core->Engine().table().CpVisibleValue(0x6100, 8, &seen)); CHECK_EQ(seen, uint64_t {0x0000002200000011ull}); }
		Fake::CompleteAll();
		CHECK_EQ(r.Events("wake 6100"), size_t {1});
		CHECK_EQ(r.Events("write"), size_t {0});
	}
	{
		Rig r(false, true, false);
		r.st.write_data_ok = true;
		r.Write(0x6200, 1, 5);
		CHECK_EQ(r.Calls("label_fill 6200"), size_t {1});
		CHECK_EQ(r.Calls("write_data 6200 4 ok=1"), size_t {1});
		CHECK_EQ(r.Labels(), size_t {0});
	}
	{
		Rig r(true);
		r.st.write_data_ok = true;
		r.Write(0x6300, 4, 0);
		CHECK_EQ(r.Calls("label_fill"), size_t {0});
		CHECK_EQ(r.Calls("write_data 6300 16 ok=1"), size_t {1});
	}
	{ // behind a pending end-of-pipe label: deferred like a label, never the GPU path
		Rig r(false);
		r.st.write_data_ok = true;
		Put(0x6400, 3);
		r.Eop(0x6400, 1);
		r.Write(0x6400, 1, 2);
		CHECK_EQ(r.Calls("write_data"), size_t {0});
		CHECK_EQ(r.Calls("label_fill"), size_t {0});
		CHECK_EQ(Get(0x6400), 3u);
		Fake::CompleteAll();
		CHECK_EQ(Get(0x6400), 2u);
	}
}
// A frame's worth (what a UE5 title sends): 270 resets -> 270 record-time writes, no renderer fill at all.
void TestFrame() {
	Rig r(true);
	for (uint64_t i = 0; i < 270; i++) Put(0x8000 + i * 8, 1);
	for (uint64_t i = 0; i < 270; i++) r.Fill(0x8000 + i * 8, 4, 0);
	CHECK_EQ(r.Calls("fill "), size_t {0});
	CHECK_EQ(r.Calls("label_fill"), size_t {0});
	CHECK_EQ(r.Events("write"), size_t {270});
	bool zero = true;
	for (uint64_t i = 0; i < 270; i++) zero = zero && Get(0x8000 + i * 8) == 0;
	CHECK(zero);
	CHECK(r.st.timing.empty()); // no flush, no wait
}
} // namespace

int main() {
	TestAutoResetNow();
	TestSplitTimeline();
	TestLabelFillRefused();
	TestBehindLabel();
	TestNotAWord();
	TestWordOff();
	TestAutoCpuWord();
	TestGpuWritten();
	TestWriteData();
	TestFrame();
	return Finish("cp_stream_labels_test");
}
