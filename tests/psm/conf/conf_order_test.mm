// psmetal conformance: what one encoder writes and the next one's vertex stages read (NPS5_PSM_VERTEX_WAIT=3: they wait
// for nothing else), what kernels read and overwrite (NPS5_PSM_COMPUTE_WAIT=1: the same for theirs), and dispatches of
// one encoder that depend on each other (NPS5_PSM_CONCURRENT=1).
// psm-src: tests/psm/conf/conf_host.mm
// Each picture shows a green quad in its left or right half, in turn: what was there the frame before is the other half.
// With NPS5_PSM_NO_WAITS=1, which leaves the waits out, these cases fail.
#include "conf/conf_case.h"

#include <cstdlib>
using namespace Conf;

// The library reads them once.
static const bool g_env = [] {
	setenv("NPS5_PSM_VERTEX_WAIT", "3", 0);
	setenv("NPS5_PSM_CONCURRENT", "1", 0);
	setenv("NPS5_PSM_COMPUTE_WAIT", "1", 0);
	return true;
}();

namespace {

constexpr int Frames = 6;

std::vector<uint32_t> Sharp(uint64_t address, uint32_t dwords) { return W(BufferSharp(address, 4, dwords, F32_UINT)); }

// Keeps the GPU's kernels busy for a while.
void Delay(Cmd& c, int rounds) {
	static const uint64_t slow = Alloc(4096 * 64 * 4, 65536);
	c.Cs(CONF_CS(cs_loop), W(BufferSharp(slow, 4, 4096 * 64, F32_UINT)), 64, 1, 1, 1);
	for (int i = 0; i < rounds; i++) c.Dispatch(4096, 1, 1);
}
void Copy(Cmd& c, uint64_t dst, uint64_t src, uint32_t dwords) {
	c.Cs(CONF_CS(cs_copy), Words({Sharp(src, dwords), Sharp(dst, dwords), {0u}}), 64, 1, 1, 1);
	c.Dispatch((dwords + 63) / 64, 1, 1);
	c.Barrier();
}
// dst = src, the long way: through large buffers, back and forth.
void SlowCopy(Cmd& c, uint64_t dst, uint64_t src, uint32_t dwords) {
	constexpr uint32_t    N = 1u << 20u;
	static const uint64_t a = Alloc(N * 4, 65536), b = Alloc(N * 4, 65536);
	Copy(c, a, src, dwords);
	for (int i = 0; i < 10; i++) {
		Copy(c, b, a, N);
		Copy(c, a, b, N);
	}
	Copy(c, dst, a, dwords);
}
// 12 vertices: a quad over the left half, then one over the right.
uint64_t BothQuads() {
	std::vector<Vertex> v;
	for (int k = 0; k < 2; k++) {
		const float                   x   = k == 0 ? -1.0f : 0.0f;
		const std::pair<float, float> q[] = {{0, 1}, {1, 1}, {0, -1}, {0, -1}, {1, 1}, {1, -1}};
		for (const auto& [dx, y]: q) v.push_back({{x + dx, y, 0, 1}, {0, 1, 0, 1}});
	}
	return Upload(v.data(), v.size() * sizeof(Vertex), 256);
}
void Target(Cmd& c, const Cmd::Target& t) {
	c.DrawDefaults();
	c.Viewport(static_cast<float>(t.w), static_cast<float>(t.h));
	c.Color(0, t);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
}
// The pass is open, with a draw that reads nothing, before the one that does.
void Out(Cmd& c, const Cmd::Target& t) {
	Target(c, t);
	Fill(c, {{0, 0, 1, 1}});
}
void Check(const char* file, int line, Cmd& c, const Cmd::Target& out, const std::string& name, bool left) {
	const auto img = Render(c, out, (name + (left ? "_left" : "_right")).c_str());
	ExpectRect(file, line, img, 0, 0, 32, 64, left ? V4f {{0, 1, 0, 1}} : V4f {{0, 0, 1, 1}});
	ExpectRect(file, line, img, 32, 0, 64, 64, left ? V4f {{0, 0, 1, 1}} : V4f {{0, 1, 0, 1}});
}
#define CHECK_HALF(c, out, name, left) Check(__FILE__, __LINE__, c, out, name, left)

} // namespace

// A kernel writes the vertices that the vertex shader loads from a buffer.
PSM_TEST(order_kernel_to_vertex_buffer) {
	CONF_START();
	PSM_CHECK(g_env);
	const uint64_t quads = BothQuads(), v = Alloc(6 * 32, 256);
	const auto     out   = NewTarget(64, 64);
	for (int frame = 0; frame < Frames; frame++) {
		const bool left = frame % 2 == 0;
		Cmd        c;
		SlowCopy(c, v, quads + (left ? 0 : 6 * 32), 48);
		Out(c, out);
		c.Vs(CONF_VS(vs_pull), VertexSharp(v, 6));
		c.Ps(CONF_PS(ps_attr), {0u});
		c.DrawAuto(6);
		CHECK_HALF(c, out, "order_vertex_buffer", left);
	}
}

// ... the vertices of a fetched vertex buffer (the host's vertex input).
PSM_TEST(order_kernel_to_vertex_input) {
	CONF_START();
	const uint64_t quads     = BothQuads(), v = Alloc(6 * 32, 256);
	const auto     sharps    = Words({W(BufferSharp(v, 32, 6, F32x4_FLOAT)), W(BufferSharp(v + 16, 32, 6, F32x4_FLOAT))});
	const uint64_t table     = Upload(sharps.data(), sharps.size() * 4);
	const uint32_t attribs[] = {0u | (311u << 5u), 1u | (311u << 5u)};
	const uint64_t at        = Upload(attribs, sizeof attribs);
	const auto     out       = NewTarget(64, 64);
	static const uint64_t vs = VertexTableShader(Sh::vs_table, std::size(Sh::vs_table), 0, 2, {0, 12});
	for (int frame = 0; frame < Frames; frame++) {
		const bool left = frame % 2 == 0;
		Cmd        c;
		SlowCopy(c, v, quads + (left ? 0 : 6 * 32), 48);
		Out(c, out);
		c.Vs(vs, {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u), static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u)});
		c.Ps(CONF_PS(ps_attr), {0u});
		c.DrawAuto(6);
		CHECK_HALF(c, out, "order_vertex_input", left);
	}
}

// ... the indices.
PSM_TEST(order_kernel_to_indices) {
	CONF_START();
	const uint32_t both[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
	const uint64_t quads = BothQuads(), from = Upload(both, sizeof both), idx = Alloc(6 * 4, 256);
	const auto     out   = NewTarget(64, 64);
	for (int frame = 0; frame < Frames; frame++) {
		const bool left = frame % 2 == 0;
		Cmd        c;
		SlowCopy(c, idx, from + (left ? 0 : 6 * 4), 6);
		Out(c, out);
		c.Vs(CONF_VS(vs_pull), VertexSharp(quads, 12));
		c.Ps(CONF_PS(ps_attr), {0u});
		c.DrawIndexed(idx, 6, 1);
		CHECK_HALF(c, out, "order_indices", left);
	}
}

// ... the arguments of an indirect draw.
PSM_TEST(order_kernel_to_arguments) {
	CONF_START();
	const uint32_t both[] = {6, 1, 0, 0, 6, 1, 6, 0};
	const uint64_t quads = BothQuads(), from = Upload(both, sizeof both), args = Alloc(64, 256);
	const auto     out   = NewTarget(64, 64);
	for (int frame = 0; frame < Frames; frame++) {
		const bool left = frame % 2 == 0;
		Cmd        c;
		SlowCopy(c, args, from + (left ? 0 : 16), 4);
		Out(c, out);
		c.Vs(CONF_VS(vs_pull), VertexSharp(quads, 12));
		c.Ps(CONF_PS(ps_attr), {0u});
		c.DrawIndirect(args, false);
		CHECK_HALF(c, out, "order_arguments", left);
	}
}

// ... an image that the vertex shader samples.
PSM_TEST(order_kernel_to_vertex_image) {
	CONF_START();
	const auto img = NewTarget(64, 64, Rgba16F), out = NewTarget(64, 64);
	for (int frame = 0; frame < Frames; frame++) {
		const bool  left = frame % 2 == 0;
		const float x0 = left ? -1.0f : 0.0f, x1 = x0 + 1.0f;
		Cmd         c;
		// The two ends of the quad, in two dispatches (one 8x8 group each would not tell the vertices apart): the left
		// column of texels is written by draws, what the kernel decides is the whole image's x.
		Target(c, img);
		const float p[6][2] = {{x0, 1}, {x1, 1}, {x0, -1}, {x0, -1}, {x1, 1}, {x1, -1}};
		for (int i = 0; i < 400; i++) Fill(c, {{9, 9, 0, 1}});
		for (uint32_t i = 0; i < 6; i++) {
			c.Scissor(i, 0, 1, 1);
			Fill(c, {{p[i][0], p[i][1], 0, 1}});
		}
		c.Barrier();
		Out(c, out);
		c.Vs(CONF_VS(vs_fetch), W(TextureSharp(img.address, img.w, img.h, img.format, img.tile)));
		c.Ps(CONF_PS(ps_color), W({0.0f, 1.0f, 0.0f, 1.0f}));
		c.DrawAuto(6);
		CHECK_HALF(c, out, "order_vertex_image", left);
	}
}

// The kernel's encoder is not the newest one: other kernels and passes are between it and the draw.
PSM_TEST(order_older_encoder) {
	CONF_START();
	const uint64_t quads = BothQuads(), v = Alloc(6 * 32, 256), other = Alloc(1024, 65536);
	const auto     out = NewTarget(64, 64), between = NewTarget(64, 64);
	for (int frame = 0; frame < Frames; frame++) {
		const bool left = frame % 2 == 0;
		Cmd        c;
		SlowCopy(c, v, quads + (left ? 0 : 6 * 32), 48);
		for (uint32_t i = 0; i < 3; i++) {
			Out(c, between);
			c.Barrier();
			c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(other, 4, 64, F32_UINT)), {i}}), 64, 1, 1, 1);
			c.Dispatch(1, 1, 1);
			c.Barrier();
		}
		Out(c, out);
		c.Vs(CONF_VS(vs_pull), VertexSharp(v, 6));
		c.Ps(CONF_PS(ps_attr), {0u});
		c.DrawAuto(6);
		CHECK_HALF(c, out, "order_older_encoder", left);
	}
}

// Two passes that read the same vertices, the first of which needs them as well; the kernels of the next round come after.
PSM_TEST(order_write_after_read) {
	CONF_START();
	const uint64_t quads = BothQuads(), v = Alloc(6 * 32, 256);
	const auto     first = NewTarget(64, 64), second = NewTarget(64, 64);
	Cmd            c;
	for (int round = 0; round < 4; round++) {
		const bool left = round % 2 == 0;
		SlowCopy(c, v, quads + (left ? 0 : 6 * 32), 48);
		for (const auto* t: {&first, &second}) {
			if (round < 2) {
				Out(c, *t);
			} else {
				Target(c, *t);
			}
			for (int i = 0; i < 50; i++) {
				c.Vs(CONF_VS(vs_pull), VertexSharp(v, 6));
				c.Ps(CONF_PS(ps_attr), {0u});
				c.DrawAuto(6);
			}
			c.Barrier();
		}
	}
	for (const auto* t: {&first, &second}) {
		const auto img = Render(c, *t, "order_write_after_read");
		EXPECT_ALL(img, {{0, 1, 0, 1}});
		c = {};
	}
}

// A vertex shader's own stores: the next pass's indirect draw takes its vertex count from them.
PSM_TEST(order_vertex_stores_to_arguments) {
	CONF_START();
	const uint32_t zero[] = {0, 1, 0, 0};
	const uint64_t quads = BothQuads(), from = Upload(zero, sizeof zero), args = Alloc(64, 256);
	const auto     out = NewTarget(64, 64), between = NewTarget(64, 64);
	for (int frame = 0; frame < Frames; frame++) {
		Cmd c;
		SlowCopy(c, args, from, 4);
		Out(c, between);
		c.Vs(CONF_VS(vs_counted), Sharp(args, 1));
		c.Ps(CONF_PS(ps_color), W({1.0f, 0.0f, 0.0f, 1.0f}));
		c.DrawAuto(3);
		c.DrawAuto(3);
		c.Barrier();
		Out(c, out);
		c.Vs(CONF_VS(vs_pull), VertexSharp(quads, 12));
		c.Ps(CONF_PS(ps_attr), {0u});
		c.DrawIndirect(args, false);
		CHECK_HALF(c, out, "order_vertex_stores", true);
	}
}

// Pixels to a kernel to pixels: a drawn image, read by a kernel into the constants of the next pass's pixel shader.
PSM_TEST(order_pixels_to_kernel_to_pixels) {
	CONF_START();
	const auto     img = NewTarget(1024, 1024, Rgba16F), out = NewTarget(64, 64);
	const uint64_t constants = Alloc(1024 * 16 * 8, 65536);
	for (int frame = 0; frame < Frames; frame++) {
		const bool odd = frame % 2 == 1;
		Cmd        c;
		Target(c, img);
		for (int i = 0; i < 60; i++) Fill(c, {{0.5f, 0.5f, 0.5f, 1}});
		Fill(c, odd ? V4f {{1, 0, 0, 1}} : V4f {{0, 1, 0, 1}});
		c.Barrier();
		c.Cs(CONF_CS(cs_image_to_buffer), Words({W(TextureSharp(img.address, img.w, img.h, img.format, img.tile)), W(BufferSharp(constants, 16, 8192, F32x4_FLOAT)), {1024u}}), 8, 8, 1, 2);
		c.Dispatch(1, 1, 1);
		c.Barrier();
		Out(c, out);
		c.Vs(CONF_VS(vs_full), W({0.0f}));
		c.Ps(CONF_PS(ps_cbuf), W(BufferSharp(constants, 16, 2, F32x4_FLOAT)));
		c.DrawAuto(3);
		const auto seen = Render(c, out, odd ? "order_pixels_odd" : "order_pixels_even");
		ExpectRect(__FILE__, __LINE__, seen, 0, 0, 64, 64, odd ? V4f {{1, 0, 0, 1}} : V4f {{0, 1, 0, 1}});
	}
}

// --- what a kernel overwrites ----------------------------------------------------------------------

namespace {

enum class What { VertexBuffer, VertexInput, Indices, Arguments };

// A pass whose last draw reads some memory, behind much other vertex work; then a kernel that overwrites the memory.
// The picture is of what was there. written: by a kernel, too (else by the CPU, and no kernel has touched it before).
void Overwritten(const char* name, What what, bool written) {
	CONF_START();
	const uint32_t both_indices[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
	const uint32_t both_args[]    = {6, 1, 0, 0, 6, 1, 6, 0};
	const uint64_t quads          = BothQuads();
	uint64_t       from           = quads;
	uint32_t       dwords         = 48;
	if (what == What::Indices) from = Upload(both_indices, sizeof both_indices), dwords = 6;
	if (what == What::Arguments) from = Upload(both_args, sizeof both_args), dwords = 4;
	const auto half = [&](bool left) { return from + (left ? 0u : dwords * 4u); };
	uint64_t   m    = Alloc(65536, 65536);
	const auto out  = NewTarget(64, 64);
	static const uint64_t vs = VertexTableShader(Sh::vs_table, std::size(Sh::vs_table), 0, 2, {0, 12});
	for (int frame = 0; frame < Frames; frame++) {
		const bool left = frame % 2 == 0;
		Cmd        c;
		if (written) {
			Copy(c, m, half(left), dwords);
		} else {
			m = Alloc(65536, 65536);
			std::memcpy(Host(m), Host(half(left)), dwords * 4u);
			CpuWrote(m, dwords * 4u);
		}
		Out(c, out);
		c.Scissor(0, 0, 1, 1);
		for (int i = 0; i < 4; i++) {
			c.Vs(CONF_VS(vs_full), W({0.0f}));
			c.Ps(CONF_PS(ps_color), W({0.0f, 0.0f, 1.0f, 1.0f}));
			c.DrawAuto(300000);
		}
		c.Scissor(0, 0, 64, 64);
		c.Vs(CONF_VS(vs_pull), VertexSharp(what == What::VertexBuffer ? m : quads, what == What::VertexBuffer ? 6 : 12));
		c.Ps(CONF_PS(ps_attr), {0u});
		switch (what) {
			case What::VertexBuffer: c.DrawAuto(6); break;
			case What::VertexInput: {
				const auto     sharps    = Words({W(BufferSharp(m, 32, 6, F32x4_FLOAT)), W(BufferSharp(m + 16, 32, 6, F32x4_FLOAT))});
				const uint64_t table     = Upload(sharps.data(), sharps.size() * 4);
				const uint32_t attribs[] = {0u | (311u << 5u), 1u | (311u << 5u)};
				const uint64_t at        = Upload(attribs, sizeof attribs);
				c.Vs(vs, {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u), static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u)});
				c.DrawAuto(6);
				break;
			}
			case What::Indices: c.DrawIndexed(m, 6, 1); break;
			case What::Arguments: c.DrawIndirect(m, false); break;
		}
		c.Barrier();
		Copy(c, m, half(!left), dwords);
		CHECK_HALF(c, out, name, left);
	}
}

} // namespace

PSM_TEST(order_overwritten_vertex_buffer) { Overwritten("order_overwritten_vertex_buffer", What::VertexBuffer, true); }
PSM_TEST(order_overwritten_vertex_input) { Overwritten("order_overwritten_vertex_input", What::VertexInput, true); }
PSM_TEST(order_overwritten_indices) { Overwritten("order_overwritten_indices", What::Indices, true); }
PSM_TEST(order_overwritten_arguments) { Overwritten("order_overwritten_arguments", What::Arguments, true); }
// The first kernel that writes there.
PSM_TEST(order_overwritten_cpu_vertices) { Overwritten("order_overwritten_cpu_vertices", What::VertexBuffer, false); }
PSM_TEST(order_overwritten_cpu_indices) { Overwritten("order_overwritten_cpu_indices", What::Indices, false); }

// What a vertex shader stored, read by a kernel; and a kernel in between that has nothing to do with either.
PSM_TEST(order_vertex_stores_to_kernel) {
	CONF_START();
	const uint32_t zero[64] = {};
	const uint64_t from = Upload(zero, sizeof zero), count = Alloc(65536, 65536), seen = Alloc(65536, 65536), other = Alloc(65536, 65536);
	const auto     out  = NewTarget(64, 64);
	for (uint32_t frame = 0; frame < 4; frame++) {
		Cmd c;
		Copy(c, count, from, 1);
		Copy(c, seen, from, 1);
		Out(c, out);
		c.Scissor(0, 0, 1, 1);
		c.Vs(CONF_VS(vs_counted), Sharp(count, 1));
		c.Ps(CONF_PS(ps_color), W({1.0f, 0.0f, 0.0f, 1.0f}));
		c.DrawAuto(300000);
		c.Barrier();
		Copy(c, other, from, 64);
		Target(c, out);
		Fill(c, {{0, 0, 1, 1}});
		c.Barrier();
		Copy(c, seen, count, 1);
		PSM_CHECK(SubmitAndWait(c.w));
		CpuReads(seen, 4);
		// (Metal may run a vertex more than once; never less.)
		PSM_CHECK(*HostAs<uint32_t>(seen) >= 99999u);
	}
}

// Kernels of two encoders, with passes between them and after.
PSM_TEST(order_kernels_across_passes) {
	CONF_START();
	const uint64_t quads = BothQuads(), a = Alloc(65536, 65536), v = Alloc(65536, 65536);
	const auto     out = NewTarget(64, 64), between = NewTarget(64, 64);
	for (int frame = 0; frame < Frames; frame++) {
		const bool left = frame % 2 == 0;
		Cmd        c;
		Copy(c, v, quads + (left ? 6 * 32 : 0), 48); // the wrong ones
		Out(c, between);
		c.Vs(CONF_VS(vs_pull), VertexSharp(v, 6));
		c.Ps(CONF_PS(ps_attr), {0u});
		c.DrawAuto(6);
		c.Barrier();
		SlowCopy(c, a, quads + (left ? 0 : 6 * 32), 48);
		Out(c, between);
		c.Barrier();
		Copy(c, v, a, 48);
		Out(c, out);
		c.Vs(CONF_VS(vs_pull), VertexSharp(v, 6));
		c.Ps(CONF_PS(ps_attr), {0u});
		c.DrawAuto(6);
		CHECK_HALF(c, out, "order_kernels_across_passes", left);
	}
}

// --- dispatches of one encoder --------------------------------------------------------------------

// Each kernel reads what the one before wrote.
PSM_TEST(order_kernels_in_a_chain) {
	CONF_START();
	constexpr uint32_t N = 65536;
	const uint64_t     a = Alloc(N * 4, 65536), b = Alloc(N * 4, 65536);
	for (uint32_t frame = 0; frame < 4; frame++) {
		Cmd c;
		c.Cs(CONF_CS(cs_fill), Words({Sharp(a, N), {frame * 1000u}}), 64, 1, 1, 1);
		c.Dispatch(N / 64, 1, 1);
		for (uint32_t i = 0; i < 12; i++) {
			c.Barrier();
			c.Cs(CONF_CS(cs_copy), Words({Sharp(i % 2 == 0 ? a : b, N), Sharp(i % 2 == 0 ? b : a, N), {1u << i}}), 64, 1, 1, 1);
			c.Dispatch(N / 64, 1, 1);
		}
		PSM_CHECK(SubmitAndWait(c.w));
		CpuReads(a, N * 4);
		uint32_t bad = 0;
		for (uint32_t i = 0; i < N; i++) bad += HostAs<uint32_t>(a)[i] != ((frame * 1000u + i) ^ 0xfffu) ? 1u : 0u;
		PSM_EQ(bad, 0u);
	}
}

// A kernel overwrites what the one before reads, and then the one before that wrote.
PSM_TEST(order_kernels_write_after) {
	CONF_START();
	constexpr uint32_t N = 65536;
	const uint64_t     a = Alloc(N * 4, 65536), b = Alloc(N * 4, 65536);
	for (uint32_t frame = 0; frame < 4; frame++) {
		Cmd        c;
		const auto fill = [&](uint32_t v) {
			c.Cs(CONF_CS(cs_fill), Words({Sharp(a, N), {v}}), 64, 1, 1, 1);
			c.Dispatch(N / 64, 1, 1);
			c.Barrier();
		};
		fill(frame + 1);
		Delay(c, 1);
		c.Cs(CONF_CS(cs_copy), Words({Sharp(a, N), Sharp(b, N), {0u}}), 64, 1, 1, 1);
		c.Dispatch(N / 64, 1, 1);
		c.Barrier();
		for (uint32_t i = 2; i < 8; i++) fill(frame + i * 10);
		PSM_CHECK(SubmitAndWait(c.w));
		CpuReads(a, N * 4);
		CpuReads(b, N * 4);
		uint32_t bad = 0;
		for (uint32_t i = 0; i < N; i++) {
			bad += HostAs<uint32_t>(b)[i] != frame + 1 + i || HostAs<uint32_t>(a)[i] != frame + 70 + i ? 1u : 0u;
		}
		PSM_EQ(bad, 0u);
	}
}

// Images and indirect arguments between the kernels of one encoder.
PSM_TEST(order_kernels_through_an_image) {
	CONF_START();
	constexpr uint32_t n = 512;
	const auto         img = NewTarget(n, n, Rgba16F);
	const uint64_t     out = Alloc(uint64_t {n} * n * 16, 65536), args = Alloc(64, 256);
	const auto         t   = TextureSharp(img.address, n, n, img.format, img.tile);
	for (uint32_t frame = 0; frame < 4; frame++) {
		const float    v      = 0.25f * static_cast<float>(frame + 1);
		const uint32_t size[] = {n / 8, n / 8, 1, 0};
		Cmd            c;
		for (int i = 0; i < 6; i++) {
			c.Cs(CONF_CS(cs_image_fill), Words({W(t), W({i == 5 ? v : 9.0f, 0.0f, 0.0f, 1.0f})}), 8, 8, 1, 2);
			c.Dispatch(n / 8, n / 8, 1);
			c.Barrier();
		}
		c.Cs(CONF_CS(cs_copy), Words({Sharp(Upload(size, sizeof size), 4), Sharp(args, 4), {0u}}), 64, 1, 1, 1);
		c.Dispatch(1, 1, 1);
		c.Barrier();
		c.Cs(CONF_CS(cs_image_to_buffer), Words({W(t), W(BufferSharp(out, 16, n * n, F32x4_FLOAT)), {n}}), 8, 8, 1, 2);
		c.DispatchIndirect(args);
		PSM_CHECK(SubmitAndWait(c.w));
		CpuReads(out, uint64_t {n} * n * 16);
		uint32_t bad = 0;
		for (uint32_t i = 0; i < n * n; i++) bad += HostAs<float>(out)[i * 4] != v ? 1u : 0u;
		PSM_EQ(bad, 0u);
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
