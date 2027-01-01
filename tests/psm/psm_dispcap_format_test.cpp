// psm-src: src/graphics/psm/psm_dispcap_format.cpp
// psm-flags: -lcompression
// NPS5_PSM_DISPCAP's file format and the capture's pure helpers (psm_dispcap_format.h), synthetic data only.
#include "graphics/psm/psm_dispcap_format.h"
#include "psm_test.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <unistd.h>

using namespace Libs::Graphics::Psm::DispCap;

namespace {

std::string TempPath(const char* name) {
	return (std::filesystem::temp_directory_path() / (std::string("dispcap_test_") + std::to_string(::getpid()) + "_" + name)).string();
}

std::vector<uint8_t> Pattern(size_t n, uint32_t seed) {
	std::vector<uint8_t> v(n);
	uint32_t             x = seed;
	for (auto& b: v) {
		x = x * 1664525u + 1013904223u;
		b = static_cast<uint8_t>(x >> 24);
	}
	return v;
}

// One file with every record kind.
void WriteAll(const std::string& path) {
	Writer w;
	PSM_CHECK(w.Open(path));
	ModuleRec m;
	m.hash = 0xea9c786442013593ull, m.key = 7, m.spirv_digest = 9, m.flags = 0x700;
	m.workgroup[0] = 128;
	m.spirv        = {0x07230203u, 1, 2, 3};
	PSM_CHECK(w.Module(m));
	DispatchRec d;
	d.seq = 1, d.hash = m.hash, d.present = 2039, d.index = 17;
	d.groups[0] = 2, d.groups[1] = 234, d.groups[2] = 1;
	d.threads[0] = 416;
	d.lds_dwords = 1152;
	d.budget[3]  = 1234;
	d.push       = {1, 2, 3, 4};
	PSM_CHECK(w.Dispatch(d));
	BindRec b;
	b.seq = 1;
	BindEntry e;
	e.kind = 0, e.element = 1, e.what = BindWhat::Buffer, e.flags = BindWritten, e.guest = 0x1234560, e.bytes = 4096;
	e.aux[0] = 0xdeadbeef;
	b.entries.push_back(e);
	BindEntry s;
	s.what = BindWhat::Sampler;
	SamplerFields f;
	f.min = 1, f.mag = 1, f.s = 2, f.lod_max = 3.5f, f.lod_bias = -0.25f;
	f.ToAux(s.aux);
	b.entries.push_back(s);
	PSM_CHECK(w.Bind(b));
	const auto page = Pattern(PageBytes, 3);
	std::vector<uint8_t> zero(PageBytes, 0), flat(PageBytes, 0x11);
	PSM_CHECK(w.Page(1, Phase::Pre, 0x10000000, page.data()));
	PSM_CHECK(w.Page(1, Phase::Pre, 0x10004000, zero.data()));
	PSM_CHECK(w.Page(1, Phase::Post, 0x10000000, flat.data()));
	ImageRec i;
	i.seq = 1, i.phase = Phase::Pre, i.bind = 1, i.type = 2, i.format = 115, i.w = 4, i.h = 3, i.d = 1, i.mips = 1, i.slices = 1, i.usage = 3;
	i.data = Pattern(4 * 3 * 8, 5);
	PSM_CHECK(w.Image(i));
	PSM_CHECK(w.Block({1, Phase::Pre, 0, {1, 2, 3, 4, 5, 6, 7, 8}}));
	TableRec t;
	t.seq     = 1;
	t.entries = {{0x10000000, 0}, {0x10004000, 0x10}};
	PSM_CHECK(w.Table(t));
	PSM_CHECK(w.Note(1, "hello"));
	PSM_CHECK(w.Close());
}

} // namespace

PSM_TEST(every_record_round_trips) {
	const auto path = TempPath("all");
	WriteAll(path);
	Capture     c;
	std::string error;
	bool        partial = true;
	PSM_CHECK(Read(path, c, error, &partial));
	PSM_CHECK(!partial);
	PSM_EQ(c.modules.size(), 1u);
	PSM_EQ(c.modules[0].spirv.size(), 4u);
	PSM_EQ(c.modules[0].workgroup[0], 128u);
	PSM_CHECK(c.Module(0xea9c786442013593ull) != nullptr);
	PSM_EQ(c.dispatches.size(), 1u);
	PSM_EQ(c.dispatches[0].groups[1], 234u);
	PSM_EQ(c.dispatches[0].budget[3], 1234u);
	PSM_EQ(c.dispatches[0].push.size(), 4u);
	PSM_EQ(c.dispatches[0].present, 2039u);
	PSM_EQ(c.dispatches[0].index, 17u);
	const auto* b = c.Bind(1);
	PSM_CHECK(b != nullptr && b->entries.size() == 2);
	PSM_CHECK(b->entries[0].what == BindWhat::Buffer && b->entries[0].guest == 0x1234560 && b->entries[0].aux[0] == 0xdeadbeef);
	SamplerFields f;
	f.FromAux(b->entries[1].aux);
	PSM_EQ(f.s, 2u);
	PSM_NEAR(f.lod_max, 3.5, 0);
	PSM_NEAR(f.lod_bias, -0.25, 0);
	PSM_EQ(c.pages.size(), 3u);
	PSM_CHECK(!c.pages[0].zero && c.pages[0].data == Pattern(PageBytes, 3));
	PSM_CHECK(c.pages[1].zero);
	PSM_EQ(c.images.size(), 1u);
	PSM_CHECK(c.images[0].data == Pattern(96, 5));
	PSM_CHECK(c.FindImage(1, 1, Phase::Pre) != nullptr && c.FindImage(1, 1, Phase::Post) == nullptr);
	PSM_CHECK(c.FindBlock(1, 0, Phase::Pre) != nullptr && c.FindBlock(1, 0, Phase::Pre)->data.size() == 8);
	PSM_CHECK(c.Table(1) != nullptr && c.Table(1)->entries[1].second == 0x10);
	PSM_EQ(c.notes.size(), 1u);
	PSM_CHECK(c.notes[0].text == "hello");
	std::filesystem::remove(path);
}

PSM_TEST(page_state_pre_and_post) {
	const auto path = TempPath("state");
	WriteAll(path);
	Capture     c;
	std::string error;
	PSM_CHECK(Read(path, c, error));
	std::vector<std::pair<uint64_t, size_t>> pre, post;
	c.PageState(1, false, pre);
	c.PageState(1, true, post);
	PSM_EQ(pre.size(), 2u);
	PSM_EQ(post.size(), 2u);
	PSM_EQ(pre[0].second, 0u);  // the PRE record of 0x10000000
	PSM_EQ(post[0].second, 2u); // its POST record
	// a later dispatch sees the POST bytes
	std::vector<std::pair<uint64_t, size_t>> later;
	c.PageState(2, false, later);
	PSM_EQ(later[0].second, 2u);
	std::filesystem::remove(path);
}

PSM_TEST(truncated_file_keeps_head_and_says_so) {
	const auto path = TempPath("trunc");
	WriteAll(path);
	const auto size = std::filesystem::file_size(path);
	std::filesystem::resize_file(path, size - 7);
	Capture     c;
	std::string error;
	bool        partial = false;
	PSM_CHECK(Read(path, c, error, &partial));
	PSM_CHECK(partial);
	PSM_EQ(c.modules.size(), 1u);
	PSM_CHECK(c.notes.empty());
	std::filesystem::remove(path);
}

PSM_TEST(foreign_files_are_refused) {
	const auto path = TempPath("foreign");
	{
		std::ofstream o(path, std::ios::binary);
		o << "PTRCAP01" << std::string(8, '\0');
	}
	Capture     c;
	std::string error;
	PSM_CHECK(!Read(path, c, error));
	PSM_CHECK(!error.empty());
	PSM_CHECK(!Read(path + ".missing", c, error));
	std::filesystem::remove(path);
}

PSM_TEST(corrupt_record_is_an_error) {
	const auto path = TempPath("corrupt");
	{
		Writer w;
		PSM_CHECK(w.Open(path));
		w.Close();
		std::ofstream o(path, std::ios::binary | std::ios::app);
		const uint32_t kind = 2, zero = 0;
		const uint64_t len  = 3; // a DISPATCH of 3 bytes
		o.write(reinterpret_cast<const char*>(&kind), 4);
		o.write(reinterpret_cast<const char*>(&zero), 4);
		o.write(reinterpret_cast<const char*>(&len), 8);
		o.write("abc", 3);
	}
	Capture     c;
	std::string error;
	PSM_CHECK(!Read(path, c, error));
	PSM_CHECK(error.find("corrupt") != std::string::npos);
	std::filesystem::remove(path);
}

PSM_TEST(kernel_lists) {
	const auto k = ParseKernels("ea9c786442013593:3,bad108e74fb72e9f:8,zz,12:0,abc", 4);
	PSM_EQ(k.size(), 3u);
	PSM_EQ(k[0].first, 0xea9c786442013593ull);
	PSM_EQ(k[0].second, 3u);
	PSM_EQ(k[1].second, 8u);
	PSM_EQ(k[2].first, 0xabcull);
	PSM_EQ(k[2].second, 4u);
	PSM_CHECK(ParseKernels(nullptr, 4).empty());
	PSM_CHECK(ParseKernels("11111111111111111:2", 4).empty()); // 17 digits
	const auto p = ParsePresents("2039, 2800,x3");
	PSM_EQ(p.size(), 3u);
	PSM_CHECK(p.contains(2039) && p.contains(2800) && p.contains(3));
}

PSM_TEST(spread_pick) {
	// unknown count: the first n
	for (uint32_t k = 0; k < 10; k++) PSM_EQ(SpreadPick(k, 4, 0), k < 4);
	// 690 dispatches, 8 samples: exactly 8 picked, all different, spread over the frame
	uint32_t picked = 0, first = 999, last = 0;
	for (uint32_t k = 0; k < 690; k++) {
		if (SpreadPick(k, 8, 690)) {
			picked++;
			first = std::min(first, k);
			last  = std::max(last, k);
		}
	}
	PSM_EQ(picked, 8u);
	PSM_EQ(first, 0u);
	PSM_CHECK(last > 500);
	PSM_CHECK(!SpreadPick(0, 0, 10));
}

PSM_TEST(page_digest_sees_one_bit) {
	auto a = Pattern(PageBytes, 9);
	auto b = a;
	PSM_EQ(PageDigest(a.data()), PageDigest(b.data()));
	b[PageBytes - 1] ^= 1;
	PSM_CHECK(PageDigest(a.data()) != PageDigest(b.data()));
	b    = a;
	b[0] ^= 0x80;
	PSM_CHECK(PageDigest(a.data()) != PageDigest(b.data()));
}

PSM_TEST(row_bytes) {
	PSM_EQ(RowBytes(115, 416), 416u * 8u);  // RGBA16Float
	PSM_EQ(RowBytes(70, 3), 12u);           // RGBA8Unorm
	PSM_EQ(RowBytes(125, 1), 16u);          // RGBA32Float
	PSM_EQ(RowBytes(130, 5), 16u);          // BC1: 2 blocks
	PSM_EQ(Rows(130, 5), 2u);
	PSM_EQ(Rows(115, 5), 5u);
	PSM_EQ(RowBytes(260, 4), 0u);           // Depth32Float_Stencil8: not read back
}

PSM_TEST_MAIN()
