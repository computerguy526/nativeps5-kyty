// psm-src: tests/psm/conf/conf_host.mm
// Guest state no one should send, and memory that comes and goes. The library may draw nothing; it may not crash, hang
// or stop the timeline, and what is drawn afterwards must be right.
#include "conf/conf_case.h"

#include <utility>
using namespace Conf;

// After the odd packets: a normal draw, which must come out.
static void StillAlive(Cmd& c, const char* name) {
	const auto t = NewTarget(32, 32);
	Cmd        d = Begin(t);
	Fill(d, {{0, 1, 0, 1}});
	c.w.insert(c.w.end(), d.w.begin(), d.w.end());
	EXPECT_ALL(Render(c, t, name), {{0, 1, 0, 1}});
}
static constexpr uint64_t Nowhere = 0x7000000000ull; // mapped by nobody

PSM_TEST(robust_null_descriptors) {
	CONF_START();
	const auto t = NewTarget(32, 32);
	Cmd        c = Begin(t);
	// A null V#, a null T#, a null S#: reads give 0.
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_cbuf), {0u, 0u, 0u, 0u});
	c.DrawAuto(3);
	c.Ps(CONF_PS(ps_tex), std::vector<uint32_t>(12, 0u));
	c.DrawAuto(3);
	c.Vs(CONF_VS(vs_pull), std::vector<uint32_t>(5, 0u));
	c.DrawAuto(3);
	c.Cs(CONF_CS(cs_copy), std::vector<uint32_t>(9, 0u), 64, 1, 1, 1);
	c.Dispatch(1, 1, 1);
	c.Cs(CONF_CS(cs_image_fill), std::vector<uint32_t>(12, 0u), 8, 8, 1, 2);
	c.Dispatch(1, 1, 1);
	StillAlive(c, "robust_null_descriptors");
}
PSM_TEST(robust_unmapped_buffers) {
	CONF_START();
	const auto t = NewTarget(32, 32);
	Cmd        c = Begin(t);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Nowhere, 3));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawAuto(3);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_cbuf), W(BufferSharp(Nowhere, 16, 2, F32x4_FLOAT)));
	c.DrawAuto(3);
	c.DrawIndexed(Nowhere, 3, 0); // an unmapped index buffer
	c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(Nowhere, 4, 256, F32_UINT)), {1u}}), 64, 1, 1, 1);
	c.Dispatch(4, 1, 1);
	// A V# that starts inside of mapped memory and runs far past its end.
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(ArenaBase + ArenaSize - 256, 4, 100000, F32_UINT)), W(BufferSharp(Alloc(4096), 4, 1024, F32_UINT)), {0u}}), 64, 1, 1, 1);
	c.Dispatch(16, 1, 1);
	StillAlive(c, "robust_unmapped_buffers");
}
PSM_TEST(robust_unmapped_textures) {
	CONF_START();
	const auto t = NewTarget(32, 32);
	Cmd        c = Begin(t);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	for (const uint32_t tile : {0u, 9u, 0x1bu}) {
		c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(Nowhere, 256, 256, F8888_UNORM, tile)), W(SamplerSharp(true))}));
		c.DrawAuto(3);
	}
	StillAlive(c, "robust_unmapped_textures");
}
// Draws and dispatches of nothing: zero counts, an empty scissor, a viewport of zero size, no shader output.
PSM_TEST(robust_empty_work) {
	CONF_START();
	const auto t = NewTarget(32, 32);
	Cmd        c = Begin(t);
	Fill(c, {{1, 0, 0, 1}});
	c.DrawAuto(0);
	c.Instances(0);
	c.DrawAuto(3);
	c.Instances(1);
	c.Scissor(4, 4, 0, 0);
	c.DrawAuto(3);
	c.Viewport(0, 0);
	c.DrawAuto(3);
	c.Viewport(32, 32);
	c.Cx(Pm4::CB_TARGET_MASK, 0u);
	c.DrawAuto(3);
	c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(Alloc(256), 4, 64, F32_UINT)), {1u}}), 64, 1, 1, 1);
	c.Dispatch(0, 1, 1);
	const uint32_t zero[] = {0, 0, 0, 0, 0};
	c.DispatchIndirect(Upload(zero, sizeof zero));
	c.DrawIndirect(Upload(zero, sizeof zero), false);
	StillAlive(c, "robust_empty_work");
}
// Indices past the vertex buffer: those vertices read as 0.
PSM_TEST(robust_wild_indices) {
	CONF_START();
	const auto     t     = NewTarget(32, 32);
	const uint32_t idx[] = {0, 1, 5000000, 70000, 2, 0xfffffffeu};
	Cmd            c     = Begin(t);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawIndexed(Upload(idx, sizeof idx), 6, 1);
	StillAlive(c, "robust_wild_indices");
}
// A huge dispatch count out of garbage memory must not hang the GPU (an indirect record is guest data).
PSM_TEST(robust_garbage_indirect) {
	CONF_START();
	// Not asked of the reference; and only on a machine without a display, or asked for (it could hang the desktop's GPU).
	if (!IsPsm() || (std::getenv("PSM_CONF_HEADLESS") == nullptr && std::getenv("PSM_CONF_GARBAGE") == nullptr)) { PsmTest::Skipped() = true; return; }
	const uint32_t garbage[] = {0xfffffff0u, 0xdeadbeefu, 0x7fffffffu, 0, 0};
	Cmd            c;
	c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(Alloc(256), 4, 64, F32_UINT)), {1u}}), 64, 1, 1, 1);
	c.DispatchIndirect(Upload(garbage, sizeof garbage));
	StillAlive(c, "robust_garbage_indirect");
}
// A bound target in unmapped memory, and one whose registers say nothing sensible.
PSM_TEST(robust_bad_targets) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	Cmd::Target t;
	t.w = t.h = 64;
	t.address = Nowhere;
	Cmd c = Begin(t);
	Fill(c, {{1, 1, 1, 1}});
	t = NewTarget(64, 64);
	t.layout = 15; // no such format
	c.Color(0, t);
	Fill(c, {{1, 1, 1, 1}});
	StillAlive(c, "robust_bad_targets");
}

// --- memory that comes and goes -------------------------------------------------------------------

// Streaming: a range is mapped, used as vertices, constants and a texture, unmapped, mapped again with other contents.
PSM_TEST(map_unmap_reuse) {
	CONF_START();
	constexpr uint64_t Size = 1ull << 20u;
	for (uint32_t round = 0; round < 6; round++) {
		PSM_CHECK(MapExtra(ExtraBase, Size));
		auto* texels = static_cast<uint32_t*>(Extra(ExtraBase));
		const uint32_t colour = 0xff000000u | ((round * 40u) << 8u) | (255u - round * 40u);
		for (uint32_t i = 0; i < 64 * 64; i++) texels[i] = colour;
		auto*        v = reinterpret_cast<Vertex*>(static_cast<uint8_t*>(Extra(ExtraBase)) + 0x20000);
		const Vertex q[] = {{{-1, 1, 0, 1}, {0, 0, 0, 1}}, {{1, 1, 0, 1}, {1, 0, 0, 1}}, {{-1, -1, 0, 1}, {0, 1, 0, 1}},
		                    {{-1, -1, 0, 1}, {0, 1, 0, 1}}, {{1, 1, 0, 1}, {1, 0, 0, 1}}, {{1, -1, 0, 1}, {1, 1, 0, 1}}};
		std::memcpy(v, q, sizeof q);
		CpuWrote(ExtraBase, Size);
		const auto t = NewTarget(64, 64);
		Cmd        c = Begin(t);
		c.Vs(CONF_VS(vs_pull), VertexSharp(ExtraBase + 0x20000, 6));
		c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(ExtraBase, 64, 64, F8888_UNORM, 0)), W(SamplerSharp(false))}));
		c.DrawAuto(6);
		EXPECT_ALL(Render(c, t, "map_unmap_reuse"), {{(255 - round * 40) / 255.0f, round * 40 / 255.0f, 0, 1}});
		UnmapExtra(ExtraBase, Size);
	}
}
// Unmapped while the GPU may still use it (the library waits or keeps the pages), and while another range stays.
PSM_TEST(map_unmap_under_work) {
	CONF_START();
	constexpr uint64_t Size = 1ull << 20u;
	const uint64_t     keep = Alloc(4096);
	for (uint32_t round = 0; round < 20; round++) {
		PSM_CHECK(MapExtra(ExtraBase + (round & 1) * 0x10000000ull, Size));
		const uint64_t a = ExtraBase + (round & 1) * 0x10000000ull;
		Cmd            c;
		for (int k = 0; k < 8; k++) {
			c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(a, 4, Size / 4, F32_UINT)), {round}}), 64, 1, 1, 1);
			c.Dispatch(Size / 4 / 64, 1, 1);
		}
		c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(keep, 4, 1024, F32_UINT)), {round * 10000}}), 64, 1, 1, 1);
		c.Dispatch(16, 1, 1);
		Submit(c.w);
		UnmapExtra(a, Size);
	}
	PSM_CHECK(SubmitAndWait({}));
	CpuReads(keep, 4096);
	int bad = 0;
	for (uint32_t i = 0; i < 1024; i++) bad += HostAs<uint32_t>(keep)[i] != 190000 + i;
	PSM_EQ(bad, 0);
}
// Two ranges mapped side by side; a texture and a buffer that cross the border.
PSM_TEST(map_neighbours) {
	CONF_START();
	constexpr uint64_t Size = 1ull << 16u;
	const uint64_t     base = ExtraBase + 0x40000000ull;
	PSM_CHECK(MapExtra(base, Size) && MapExtra(base + Size, Size));
	const uint64_t tex = base + Size - 8192; // 64 x 64 linear RGBA8 = 16 KiB, half in each range
	auto*          p   = static_cast<uint32_t*>(Extra(tex));
	for (uint32_t i = 0; i < 4096; i++) p[i] = 0xff000000u | (i / 64);
	CpuWrote(tex, 16384);
	Cmd::Target view;
	view.address = tex & ~0xffull, view.w = 64, view.h = 64, view.format = F8888_UNORM, view.tile = 0;
	const uint64_t out = Alloc(16384);
	Cmd            c;
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(tex, 4, 4096, F32_UINT)), W(BufferSharp(out, 4, 4096, F32_UINT)), {0u}}), 64, 1, 1, 1);
	c.Dispatch(64, 1, 1);
	const auto img = Render(c, view, "map_neighbours");
	CpuReads(out, 16384);
	PSM_EQ(std::memcmp(Host(out), p, 16384), 0);
	EXPECT_PX(img, 10, 5, {{5 / 255.0f, 0, 0, 1}});
	EXPECT_PX(img, 10, 60, {{60 / 255.0f, 0, 0, 1}});
	UnmapExtra(base, Size);
	UnmapExtra(base + Size, Size);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
