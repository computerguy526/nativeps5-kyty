// psm-src: tests/psm/conf/conf_host.mm
// A small image a kernel wrote once (an engine's lookup table, made at load) and the memory around it: CPU writes are
// seen by the 16 KiB page, so a write next to the image looks like one of it. It keeps what the GPU wrote until its own
// bytes change. Own process: it needs frames.
#include "conf/conf_case.h"
using namespace Conf;

// A flip: a frame of the library's.
static bool Flip() {
	static int handle = 0;
	static Cmd::Target buffer;
	if (handle == 0) {
		buffer.w = 320, buffer.h = 180, buffer.type = 6, buffer.format = 130;
		buffer.address           = Alloc(1024 * 1024, 65536);
		const uint64_t attribute = Alloc(128, 16), list = Alloc(64, 16);
		*HostAs<uint64_t>(list)  = buffer.address;
		CpuWrote(list, 64);
		using Open     = int (*)(int, int, int, const void*);
		using SetAttr  = void (*)(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, uint32_t, uint64_t);
		using Register = int (*)(int, int, int, uint64_t, int, uint64_t, int, uint64_t);
		const auto open = reinterpret_cast<Open>(Entry("VideoOutOpen"));
		const auto attr = reinterpret_cast<SetAttr>(Entry("VideoOutSetBufferAttribute2"));
		const auto reg  = reinterpret_cast<Register>(Entry("VideoOutRegisterBuffers2"));
		if (open == nullptr || attr == nullptr || reg == nullptr) return false;
		handle = open(255, 0, 0, nullptr);
		if (handle <= 0) return false;
		attr(attribute, 0x8000000022000000ull, 0, buffer.w, buffer.h, 0, 0, 0);
		if (reg(handle, 0, 0, list, 1, attribute, 0, 0) != 0) return false;
	}
	static uint32_t k = 0;
	Cmd             c = Begin(buffer);
	Fill(c, {{0, 0, 1, 1}});
	c.Barrier();
	c.w.insert(c.w.end(), {0xc004105cu, static_cast<uint32_t>(handle), 0u, 1u, k++, 0u});
	return SubmitAndWait(c.w);
}

namespace {

// 32x32 RGBA16F, linear: 8 KiB, the second half of a 16 KiB page.
struct Table {
	uint64_t    page = Alloc(16384, 16384);
	Cmd::Target image;
	Table() {
		image.w = image.h = 32;
		image.format      = F16x4_FLOAT;
		image.tile        = 0;
		image.address     = page + 8192;
	}
	void Make(V4f v) const {
		Cmd c;
		c.Cs(CONF_CS(cs_image_fill), Words({W(TextureSharp(image.address, 32, 32, image.format, image.tile)), W({v.v[0], v.v[1], v.v[2], v.v[3]})}), 8, 8, 1, 2);
		c.Dispatch(4, 4, 1);
		c.Barrier();
		PSM_CHECK(SubmitAndWait(c.w));
	}
	Image Read(const char* name) const {
		Cmd c;
		return Render(c, image, name);
	}
};
void Frames(int n) {
	for (int i = 0; i < n; i++) PSM_CHECK(Flip());
}

} // namespace

PSM_TEST(kept_next_to_cpu_writes) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const Table t;
	Frames(1);
	t.Make({{0.25f, 0.5f, 1, 1}});
	EXPECT_ALL(t.Read("kept_cpu_0"), {{0.25f, 0.5f, 1, 1}});
	Frames(6);
	for (int i = 0; i < 3; i++) { // a constant in front of the table, rewritten
		HostAs<uint32_t>(t.page)[16] = 1u + static_cast<uint32_t>(i);
		CpuWrote(t.page + 64, 4);
		Frames(2);
		EXPECT_ALL(t.Read("kept_cpu_1"), {{0.25f, 0.5f, 1, 1}});
	}
	// Its own bytes count.
	for (uint32_t i = 0; i < 8192 / 8; i++) HostAs<uint64_t>(t.image.address)[i] = 0x3c003c003800ull << 16u;
	CpuWrote(t.image.address, 8192);
	Frames(2);
	EXPECT_ALL(t.Read("kept_cpu_2"), {{0, 0.5f, 1, 1}});
}

PSM_TEST(kept_next_to_gpu_writes) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const Table t;
	Frames(1);
	t.Make({{0.25f, 0.5f, 1, 1}});
	Frames(6);
	for (uint32_t i = 0; i < 3; i++) { // a kernel fills a buffer in front of it
		Cmd c;
		c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(t.page, 4, 1024, F32_UINT)), {i + 7u}}), 64, 1, 1, 1);
		c.Dispatch(16, 1, 1);
		c.Barrier();
		PSM_CHECK(SubmitAndWait(c.w));
		Frames(2);
		EXPECT_ALL(t.Read("kept_gpu_1"), {{0.25f, 0.5f, 1, 1}});
	}
	// A kernel fills the table's own memory.
	Cmd c;
	c.Cs(CONF_CS(cs_fill_sdk), Words({W(BufferSharp(t.image.address, 4, 2048, F32_UINT)), {0x38003800u, 0x38003800u, 0x38003800u, 0x38003800u, 2048u}}), 64, 1, 1, 1);
	c.Dispatch(32, 1, 1);
	c.Barrier();
	PSM_CHECK(SubmitAndWait(c.w));
	EXPECT_ALL(t.Read("kept_gpu_2"), {{0.5f, 0.5f, 0.5f, 0.5f}});
}

// A kernel rewrites half of the table's memory through a buffer, every frame, and a draw of the same frame reads it: each
// frame shows that frame's values, not those of the first or the last one.
PSM_TEST(kept_yields_to_a_kernel_of_each_frame) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const Table t;
	Frames(1);
	t.Make({{0.25f, 0.5f, 1, 1}});
	Frames(6);
	const uint32_t half[5] = {0x38003800u, 0x3c003c00u, 0x34003400u, 0x40004000u, 0x38003800u};
	const float    value[5] = {0.5f, 1, 0.25f, 2, 0.5f};
	for (uint32_t i = 0; i < 5; i++) {
		Cmd c;
		c.Cs(CONF_CS(cs_fill_sdk), Words({W(BufferSharp(t.image.address + 4096, 4, 1024, F32_UINT)), {half[i], half[i], half[i], half[i], 1024u}}), 64, 1, 1, 1);
		c.Dispatch(16, 1, 1);
		c.Barrier();
		const auto img = Render(c, t.image, "kept_each_frame");
		EXPECT_RECT(img, 0, 16, 32, 32, {{value[i], value[i], value[i], value[i]}});
		Frames(1);
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) {
	setenv("NPS5_PSM_KEEP_SMALL", "1", 0); // the library reads it once
	return Conf::RunMain(argc, argv, Body);
}
