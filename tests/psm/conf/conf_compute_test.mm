// psm-src: tests/psm/conf/conf_host.mm
// The library starts headless without a game; compute dispatches, CP memory packets and labels on guest memory.
#include "conf/conf_case.h"

#include <utility>
using namespace Conf;

PSM_TEST(conf_label_only) {
	if (!Start()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(SubmitAndWait({}));
}

PSM_TEST(conf_compute_writes_buffer) {
	if (!Start()) { PsmTest::Skipped() = true; return; }
	const uint64_t dst = Alloc(256 * 4);
	Cmd c;
	c.Cs(Shader(0, Sh::cs_fill, std::size(Sh::cs_fill)), Words({W(BufferSharp(dst, 4, 256, F32_UINT)), {1000u}}), 64, 1, 1, 1);
	c.Dispatch(4, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(dst, 256 * 4);
	const auto* p = HostAs<uint32_t>(dst);
	int bad = 0;
	for (uint32_t i = 0; i < 256; i++) bad += p[i] != 1000u + i;
	PSM_EQ(bad, 0);
}

static int WrongWords(uint64_t a, uint32_t n, uint32_t first, uint32_t step = 1) {
	CpuReads(a, uint64_t {n} * 4);
	const auto* p   = HostAs<uint32_t>(a);
	int         bad = 0;
	for (uint32_t i = 0; i < n; i++) {
		if (p[i] != first + i * step && bad++ == 0) {
			std::fprintf(stderr, "     word %u is 0x%x, expected 0x%x\n", i, p[i], first + i * step);
		}
	}
	return bad;
}
static void FillCs(Cmd& c, uint64_t dst, uint32_t n, uint32_t value) {
	c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(dst, 4, n, F32_UINT)), {value}}), 64, 1, 1, 1);
	c.Dispatch((n + 63) / 64, 1, 1);
}
static void CopyCs(Cmd& c, uint64_t src, uint64_t dst, uint32_t n, uint32_t exor = 0) {
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(src, 4, n, F32_UINT)), W(BufferSharp(dst, 4, n, F32_UINT)), {exor}}), 64, 1, 1, 1);
	c.Dispatch((n + 63) / 64, 1, 1);
}

PSM_TEST(conf_compute_vec4_store) {
	CONF_START();
	const uint64_t dst = Alloc(128 * 16);
	Cmd            c;
	c.Cs(CONF_CS(cs_vec4), W(BufferSharp(dst, 16, 128, F32x4_FLOAT)), 64, 1, 1, 1);
	c.Dispatch(2, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	const auto img = Fetch(dst, 128, 1);
	for (uint32_t i = 0; i < 128; i += 21) EXPECT_PX(img, i, 0, {{static_cast<float>(i), 1, 2, 3}});
}

// Two-dimensional groups and thread ids.
PSM_TEST(conf_compute_2d) {
	CONF_START();
	const uint64_t dst = Alloc(32 * 24 * 4);
	Cmd            c;
	c.Cs(CONF_CS(cs_2d), Words({W(BufferSharp(dst, 4, 32 * 24, F32_UINT)), {32u}}), 8, 8, 1, 2);
	c.Dispatch(4, 3, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(dst, 32 * 24 * 4);
	int bad = 0;
	for (uint32_t y = 0; y < 24; y++) for (uint32_t x = 0; x < 32; x++) bad += HostAs<uint32_t>(dst)[y * 32 + x] != (x | (y << 16u));
	PSM_EQ(bad, 0);
}

// Writes past the end of a V# are dropped, its neighbours stay.
PSM_TEST(conf_compute_bounds) {
	CONF_START();
	const uint64_t dst = Alloc(256 * 4, 256, 0xee);
	Cmd            c;
	c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(dst, 4, 100, F32_UINT)), {7u}}), 64, 1, 1, 1);
	c.Dispatch(4, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(dst, 100, 7), 0);
	PSM_EQ(WrongWords(dst + 400, 156, 0xeeeeeeeeu, 0), 0);
}

// The V# comes from a table in guest memory (the recompiler's resource walk).
PSM_TEST(conf_compute_descriptor_table) {
	CONF_START();
	const uint64_t dst = Alloc(128 * 4);
	uint32_t       table[8] {};
	const auto     v = BufferSharp(dst, 4, 128, F32_UINT);
	std::memcpy(table + 4, v.w, 16);
	const uint64_t t = Upload(table, sizeof table);
	Cmd            c;
	c.Cs(CONF_CS(cs_srt), {static_cast<uint32_t>(t), static_cast<uint32_t>(t >> 32u), 500u}, 64, 1, 1, 1);
	c.Dispatch(2, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(dst, 128, 500), 0);
}

PSM_TEST(conf_compute_lds) {
	CONF_START();
	const uint64_t dst = Alloc(128 * 4);
	Cmd            c;
	c.Cs(CONF_CS(cs_lds), W(BufferSharp(dst, 4, 128, F32_UINT)), 64, 1, 1, 1);
	c.Sh(Pm4::COMPUTE_PGM_RSRC2, (4u << 1u) | (1u << 7u) | (2u << 15u)); // one user id; LDS 256 dwords
	c.Dispatch(2, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(dst, 64, 63 * 3, static_cast<uint32_t>(-3)), 0);
	PSM_EQ(WrongWords(dst + 256, 64, 63 * 3, static_cast<uint32_t>(-3)), 0);
}

PSM_TEST(conf_compute_atomics) {
	CONF_START();
	const uint64_t dst = Alloc(64);
	Cmd            c;
	c.Cs(CONF_CS(cs_append), W(BufferSharp(dst, 4, 16, F32_UINT)), 64, 1, 1, 1);
	c.Dispatch(10, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(dst, 1, 640), 0);
}

// Read after write between dispatches of one submit, a chain of 8.
PSM_TEST(sync_dispatch_chain) {
	CONF_START();
	constexpr uint32_t N = 4096;
	uint64_t           a = Alloc(N * 4), b = Alloc(N * 4);
	Cmd                c;
	FillCs(c, a, N, 3);
	for (int i = 0; i < 8; i++) {
		c.Barrier();
		CopyCs(c, a, b, N, 0x10u << (i & 3));
		std::swap(a, b);
	}
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(a, N * 4);
	int bad = 0;
	for (uint32_t i = 0; i < N; i++) bad += HostAs<uint32_t>(a)[i] != 3 + i; // every xor twice
	PSM_EQ(bad, 0);
}

PSM_TEST(sync_dispatch_indirect) {
	CONF_START();
	const uint64_t dst    = Alloc(256 * 4);
	const uint32_t args[] = {4, 1, 1, 0};
	Cmd            c;
	c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(dst, 4, 256, F32_UINT)), {9u}}), 64, 1, 1, 1);
	c.DispatchIndirect(Upload(args, sizeof args));
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(dst, 256, 9), 0);
}

// The counts are written by a dispatch of the same submit.
PSM_TEST(sync_dispatch_indirect_gpu_args) {
	CONF_START();
	const uint64_t dst   = Alloc(256 * 4), args = Alloc(64);
	const uint32_t src[] = {4, 1, 1, 0};
	Cmd            c;
	CopyCs(c, Upload(src, sizeof src), args, 4);
	c.Barrier();
	c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(dst, 4, 256, F32_UINT)), {21u}}), 64, 1, 1, 1);
	c.DispatchIndirect(args);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(dst, 256, 21), 0);
}

// --- CP memory packets ----------------------------------------------------------------------------

PSM_TEST(cp_write_data) {
	CONF_START();
	const uint64_t dst = Alloc(64);
	Cmd            c;
	c.WriteData(dst, {11, 12, 13});
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(dst, 3, 11), 0);
}

// WRITE_DATA into the source of a later dispatch; and one that must win over an earlier dispatch's output.
PSM_TEST(cp_write_data_order) {
	CONF_START();
	const uint64_t src = Alloc(256), dst = Alloc(64 * 4);
	Cmd            c;
	c.WriteData(src, {100, 101, 102, 103});
	CopyCs(c, src, dst, 64);
	c.Barrier();
	c.WriteData(dst + 4, {77});
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(dst, 16);
	const auto* p = HostAs<uint32_t>(dst);
	PSM_EQ(p[0], 100u);
	PSM_EQ(p[1], 77u);
	PSM_EQ(p[2], 102u);
}

PSM_TEST(cp_dma_fill_copy) {
	CONF_START();
	const uint64_t a = Alloc(4096), b = Alloc(4096);
	Cmd            c;
	c.DmaFill(a, 0xabcd1234u, 4096);
	c.DmaCopy(b, a, 4096);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(a, 1024, 0xabcd1234u, 0), 0);
	PSM_EQ(WrongWords(b, 1024, 0xabcd1234u, 0), 0);
}

// DMA of bytes a dispatch of the same submit writes, then a dispatch reads what the DMA wrote.
PSM_TEST(cp_dma_order) {
	CONF_START();
	const uint64_t a = Alloc(1024), b = Alloc(1024), d = Alloc(1024);
	Cmd            c;
	FillCs(c, a, 256, 40);
	c.Barrier();
	c.DmaCopy(b, a, 1024);
	c.Barrier();
	CopyCs(c, b, d, 256, 0);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(b, 256, 40), 0);
	PSM_EQ(WrongWords(d, 256, 40), 0);
}

// --- what the command processor reads of the GPU's writes -----------------------------------------
// Each value is written by a dispatch of the same submit, in memory the CP has already read once (so that nothing it
// remembers about it may be old).

// A buffer whose first dwords a dispatch will overwrite; `probe`: the CP reads it first, through a harmless WAIT_REG_MEM.
static uint64_t CpBuffer(Cmd& c, uint32_t value) {
	const uint32_t init[64] = {value};
	const uint64_t a        = Upload(init, sizeof init, 4096);
	c.w.insert(c.w.end(), {0xc0053c00u, 0x13u, static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32u), value, 0xffffffffu, 10u});
	return a;
}

// WAIT_REG_MEM for a value a compute shader stores (the work before it has to be on its way to the GPU: no deadlock).
PSM_TEST(cp_waits_for_gpu_value) {
	CONF_START();
	const uint64_t dst = Alloc(256);
	Cmd            c;
	const uint64_t flag = CpBuffer(c, 1);
	FillCs(c, flag, 64, 777); // flag[0] = 777
	c.Barrier();
	c.w.insert(c.w.end(), {0xc0053c00u, 0x13u, static_cast<uint32_t>(flag), static_cast<uint32_t>(flag >> 32u), 777u, 0xffffffffu, 10u});
	FillCs(c, dst, 64, 50);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(dst, 64, 50), 0);
}

// SET_SH_REG_INDIRECT: register values a compute shader wrote. Not with KYTY_CP_SEQ=1 (the titles' words), where the
// packets are read ahead: that a shader writes a page is known from its second time on (conf_cpseq_test.mm), in both
// renderers, and this is the first.
PSM_TEST(cp_reads_gpu_registers) {
	CONF_START();
	if (const char* ahead = std::getenv("KYTY_CP_SEQ"); ahead != nullptr && *ahead == '1') { PsmTest::Skipped() = true; return; }
	const uint64_t dst = Alloc(1024), other = Alloc(1024);
	const auto     v   = W(BufferSharp(dst, 4, 64, F32_UINT));
	// Pairs: COMPUTE_USER_DATA_0..3 = the V# of dst, _4 = 4000.
	std::vector<uint32_t> pairs;
	for (uint32_t i = 0; i < 4; i++) pairs.insert(pairs.end(), {Pm4::COMPUTE_USER_DATA_0 + i, v[i]});
	pairs.insert(pairs.end(), {Pm4::COMPUTE_USER_DATA_0 + 4, 4000u});
	const uint64_t src = Upload(pairs.data(), pairs.size() * 4);
	Cmd            c;
	const uint64_t table = CpBuffer(c, 5);
	CopyCs(c, src, table, static_cast<uint32_t>(pairs.size()));
	c.Barrier();
	c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(other, 4, 64, F32_UINT)), {9u}}), 64, 1, 1, 1);
	c.Packet(Pm4::IT_SET_SH_REG_INDIRECT, {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u), 0u, static_cast<uint32_t>(pairs.size() / 2)}, 2u);
	c.Dispatch(1, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(dst, 64, 4000), 0);
}

// A shader's user data table (V#s the recompiler's resource walk reads on the CPU) written by a compute shader.
PSM_TEST(cp_reads_gpu_descriptors) {
	CONF_START();
	const uint64_t dst = Alloc(1024);
	uint32_t       table[8] {};
	const auto     v = BufferSharp(dst, 4, 64, F32_UINT);
	std::memcpy(table + 4, v.w, 16);
	Cmd            c;
	const uint64_t t = CpBuffer(c, 3);
	CopyCs(c, Upload(table, sizeof table), t, 8);
	c.Barrier();
	c.Cs(CONF_CS(cs_srt), {static_cast<uint32_t>(t), static_cast<uint32_t>(t >> 32u), 800u}, 64, 1, 1, 1);
	c.Dispatch(1, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(dst, 64, 800), 0);
}

// INDIRECT_BUFFER: a second command buffer called from the first, twice.
PSM_TEST(cp_indirect_buffer) {
	CONF_START();
	const uint64_t dst = Alloc(64);
	Cmd            inner;
	inner.Cs(CONF_CS(cs_append), W(BufferSharp(dst, 4, 16, F32_UINT)), 64, 1, 1, 1);
	inner.Dispatch(1, 1, 1);
	inner.Barrier();
	const uint64_t ib = Upload(inner.w.data(), inner.w.size() * 4, 256);
	Cmd            c;
	for (int i = 0; i < 2; i++) c.Packet(Pm4::IT_INDIRECT_BUFFER, {static_cast<uint32_t>(ib), static_cast<uint32_t>(ib >> 32u), static_cast<uint32_t>(inner.w.size())});
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(dst, 1, 128), 0);
}

// COND_EXEC on a dword a dispatch wrote: 0 skips the guarded packets, 1 does not.
PSM_TEST(cp_cond_exec) {
	CONF_START();
	const uint64_t dst = Alloc(1024);
	Cmd            guarded;
	FillCs(guarded, dst, 64, 70);
	Cmd            c;
	const uint32_t one[] = {1, 0, 0, 0};
	const uint64_t no = Alloc(64, 256), yes = Upload(one, sizeof one, 256);
	const auto     when = [&](uint64_t a, const Cmd& g) {
		c.Packet(Pm4::IT_COND_EXEC, {static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32u), 0u, static_cast<uint32_t>(g.w.size())});
		c.w.insert(c.w.end(), g.w.begin(), g.w.end());
	};
	when(yes, guarded);
	Cmd other;
	FillCs(other, dst, 64, 90000);
	when(no, other);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongWords(dst, 64, 70), 0);
}

// --- labels ---------------------------------------------------------------------------------------

// A label in the middle of a submit comes after the work before it. The library under test writes labels when the GPU
// is done (the reference writes them when they are recorded, so it is not checked there): as soon as the label's
// value is there, the bytes of the dispatch before it are, without asking for them.
PSM_TEST(sync_label_after_work) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	for (int round = 0; round < 10; round++) {
		constexpr uint32_t N     = 1u << 18u;
		const uint64_t     dst   = Alloc(N * 4), label = Alloc(8, 8), after = Alloc(N * 4);
		Cmd                c;
		FillCs(c, dst, N, 5);
		c.Label(label, 0x600du);
		FillCs(c, after, N, 6);
		Submit(c.w);
		PSM_CHECK(WaitValue(label, 0x600du));
		const auto* p   = HostAs<volatile uint32_t>(dst);
		int         bad = 0;
		for (uint32_t i = 0; i < N; i += 97) bad += p[i] != 5 + i;
		PSM_EQ(bad, 0);
		PSM_CHECK(SubmitAndWait({}));
	}
}

// Many small submits: every label arrives, in order.
PSM_TEST(sync_many_submits) {
	CONF_START();
	const uint64_t label = Alloc(8, 8), counter = Alloc(64);
	Cmd            c;
	c.Cs(CONF_CS(cs_append), W(BufferSharp(counter, 4, 16, F32_UINT)), 64, 1, 1, 1);
	c.Dispatch(1, 1, 1);
	c.Barrier();
	for (uint32_t i = 1; i <= 200; i++) {
		Cmd d = c;
		d.Label(label, i);
		Submit(d.w);
	}
	PSM_CHECK(WaitValue(label, 200));
	PSM_CHECK(SubmitAndWait({}));
	PSM_EQ(WrongWords(counter, 1, 200 * 64), 0);
}

// CPU writes between submits reach the GPU (and the GPU's reach the CPU), many times over.
PSM_TEST(sync_cpu_gpu_ping_pong) {
	CONF_START();
	const uint64_t a = Alloc(1024), b = Alloc(1024);
	int            bad = 0;
	for (uint32_t round = 0; round < 30; round++) {
		CpuReads(a, 1024);
		for (uint32_t i = 0; i < 256; i++) HostAs<uint32_t>(a)[i] = round * 1000 + i;
		CpuWrote(a, 1024);
		Cmd c;
		CopyCs(c, a, b, 256);
		PSM_CHECK(SubmitAndWait(c.w));
		bad += WrongWords(b, 256, round * 1000);
	}
	PSM_EQ(bad, 0);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
