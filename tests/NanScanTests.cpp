// nan_scan_tests: KYTY_NAN_SCAN v2 (graphics/host_gpu/renderer/cache/nanScan.h): format classification, the switch parser,
// the row / slice spread (short images read whole, tall ones spread over the full height incl. top and bottom), the read-back
// row stride, the half / B10G11R11 / single decoders and the per-texel census (NaN, Inf, huge, negative, max, bounding box,
// first texel). CPU only, synthetic data.
#include "graphics/host_gpu/renderer/cache/nanScan.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace Libs::Graphics::NanScan;

namespace {

int g_failed = 0;
int g_checks = 0;

void Check(bool ok, const std::string& what) {
	g_checks++;
	if (!ok) {
		g_failed++;
		std::printf("FAIL: %s\n", what.c_str());
	}
}

uint32_t B10(uint32_t r11, uint32_t g11, uint32_t b10) { return r11 | (g11 << 11u) | (b10 << 22u); }

void TestClassify() {
	Check(Classify(true, false, 4, 3).kind == Kind::B10G11R11, "classify: packed 10/11/11");
	Check(Classify(false, true, 8, 4).kind == Kind::Half && Classify(false, true, 8, 4).comps == 4, "classify: RGBA16F");
	Check(Classify(false, true, 2, 1).kind == Kind::Half, "classify: R16F");
	Check(Classify(false, true, 4, 1).kind == Kind::Single, "classify: R32F");
	Check(Classify(false, true, 16, 4).kind == Kind::Single, "classify: RGBA32F");
	Check(Classify(false, false, 4, 4).kind == Kind::None, "classify: RGBA8 unorm is not scanned");
	Check(Classify(false, true, 0, 0).kind == Kind::None && Classify(false, true, 3, 1).kind == Kind::None,
	      "classify: degenerate formats");
}

void TestParse() {
	const auto d = ParseConfig(nullptr, nullptr, nullptr);
	Check(d.rows == 32 && d.slices == 8 && !d.verbose, "parse: defaults");
	const auto c = ParseConfig("64", "4", "1");
	Check(c.rows == 64 && c.slices == 4 && c.verbose, "parse: values");
	Check(ParseConfig("0", "65", "2").rows == 32 && ParseConfig("0", "65", "2").slices == 8 && !ParseConfig("0", "65", "2").verbose,
	      "parse: out of range -> defaults");
	Check(ParseConfig("12x", "", "1 ").rows == 32 && !ParseConfig("12x", "", "1 ").verbose, "parse: junk -> defaults");
	Check(ParseConfig("1024", "64", "0").rows == 1024 && ParseConfig("1024", "64", "0").slices == 64, "parse: upper bounds");
}

void TestSpread() {
	Check(Spread(0, 32).empty() && Spread(10, 0).empty(), "spread: empty");
	auto one = Spread(1, 32);
	Check(one.size() == 1 && one[0] == 0, "spread: 1x1 image is read (v1 skipped height < 2)");
	auto small = Spread(20, 32);
	bool all = small.size() == 20;
	for (uint32_t i = 0; all && i < 20; i++) all = small[i] == i;
	Check(all, "spread: short image read whole");
	auto rows = Spread(810, 32);
	bool inc = rows.size() == 32;
	for (size_t i = 1; inc && i < rows.size(); i++) inc = rows[i] > rows[i - 1];
	Check(inc, "spread: 32 distinct increasing rows of 810");
	Check(rows.front() < 20 && rows.back() > 790 && rows.back() < 810, "spread: covers the top and bottom of the frame");
	// the band the first rh-style NaN rectangle sat in (rows 720..809) and (106..255) are both hit
	bool hit_bottom = false, hit_top = false;
	for (auto r: rows) {
		hit_bottom |= r >= 720 && r <= 809;
		hit_top |= r >= 106 && r <= 255;
	}
	Check(hit_bottom && hit_top, "spread: bands outside v1's 30-60 % window are sampled");
	auto big = Spread(1000000, 7);
	Check(big.size() == 7 && big[0] == 71428 && big[6] == 928571, "spread: band centres");
	auto slices = Spread(64, 8);
	Check(slices.size() == 8 && slices[0] == 4 && slices[7] == 60, "spread: volume slices");
}

void TestStride() {
	Check(RowStride(1440, 4) == 5760, "stride: 4-byte texels");
	Check(RowStride(1441, 2) == 2884, "stride: odd width R16F aligned to 4");
	Check(RowStride(3, 8) == 24 && RowStride(5, 16) == 80, "stride: 8 / 16 bytes");
	Check(RowStride(5, 12) == 60 && RowStride(1, 12) == 12, "stride: 12-byte texels stay multiples of 12 and 4");
	Check(RowStride(7, 1) == 8 && RowStride(4, 0) == 0, "stride: 1 byte / degenerate");
}

void TestDecoders() {
	Check(Half(0x3c00) == 1.0 && Half(0xc000) == -2.0 && Half(0x7bff) == 65504.0, "half: 1, -2, max");
	Check(Half(0x0001) == std::ldexp(1.0, -24) && Half(0x0400) == std::ldexp(1.0, -14), "half: denormal, smallest normal");
	Check(std::isinf(Half(0x7c00)) && std::isnan(Half(0x7e00)) && std::isnan(Half(0xfc01)), "half: inf / nan");
	Check(Half(0x4100) == 2.5 && Half(0x4a00) == 12.0, "half: GI scale words");
	// B10G11R11: 11-bit 5e6m, 10-bit 5e5m
	Check(SmallFloat(15u << 6, 6) == 1.0 && SmallFloat(15u << 5, 5) == 1.0, "small float: 1.0");
	Check(SmallFloat((30u << 6) | 63u, 6) == 65024.0 && SmallFloat((30u << 5) | 31u, 5) == 64512.0, "small float: max finite");
	Check(std::isinf(SmallFloat(31u << 6, 6)) && std::isnan(SmallFloat((31u << 6) | 1u, 6)), "small float: inf / nan");
	Check(SmallFloat(1u, 6) == std::ldexp(1.0, -20), "small float: denormal");
	double v[4];
	const uint32_t t = B10(15u << 6, 16u << 6, 14u << 5);
	Check(Decode(Format {Kind::B10G11R11, 4, 3}, reinterpret_cast<const uint8_t*>(&t), v) == 3 && v[0] == 1.0 && v[1] == 2.0 &&
	          v[2] == 0.5,
	      "decode: B10G11R11 channel order r g b");
	const float f[2] = {-3.5f, 1e30f};
	Check(Decode(Format {Kind::Single, 8, 2}, reinterpret_cast<const uint8_t*>(f), v) == 2 && v[0] == -3.5 && v[1] == 1e30f,
	      "decode: single");
	const uint16_t h[4] = {0x3c00, 0x4000, 0x4200, 0x4400};
	Check(Decode(Format {Kind::Half, 8, 4}, reinterpret_cast<const uint8_t*>(h), v) == 4 && v[3] == 4.0, "decode: RGBA16F");
}

void TestCensus() {
	const Format fmt {Kind::B10G11R11, 4, 3};
	std::vector<uint32_t> row(16, B10(15u << 6, 15u << 6, 15u << 5)); // all 1.0
	row[3]  = B10((31u << 6) | 2u, 0, 0);                              // NaN in r
	row[7]  = B10(0, 31u << 6, 0);                                     // Inf in g
	row[9]  = B10(0, 0, (30u << 5) | 31u);                             // huge b (64512)
	row[10] = B10((31u << 6) | 1u, 31u << 6, 0);                       // NaN + Inf -> counted as NaN
	Census c;
	AddRow(c, fmt, reinterpret_cast<const uint8_t*>(row.data()), 16, 100, 2);
	Check(c.texels == 16 && c.nan == 2 && c.inf == 1 && c.huge == 1 && c.neg == 0, "census: per-texel classes");
	Check(c.Bad() && c.x0 == 3 && c.x1 == 10 && c.y0 == 100 && c.y1 == 100 && c.z0 == 2 && c.z1 == 2, "census: bad box");
	Check(c.max == 64512.0, "census: max finite");
	Check(c.have_first && c.first[0] == 1.0 && c.first[2] == 1.0, "census: first texel");
	// second row extends the box, a clean row does not
	std::vector<uint32_t> clean(16, 0);
	AddRow(c, fmt, reinterpret_cast<const uint8_t*>(clean.data()), 16, 300, 0);
	Check(c.texels == 32 && c.y1 == 100 && c.z0 == 2, "census: clean row leaves the box");
	row.assign(16, 0);
	row[15] = B10(31u << 6, 0, 0);
	AddRow(c, fmt, reinterpret_cast<const uint8_t*>(row.data()), 16, 500, 5);
	Check(c.inf == 2 && c.x1 == 15 && c.y1 == 500 && c.z1 == 5, "census: box grows");
	// halves: negative and huge
	const Format hf {Kind::Half, 4, 2};
	const uint16_t hv[6] = {0xbc00, 0x3c00, 0x7800 /* 32768 */, 0x0000, 0x7c01, 0x0000};
	Census h;
	AddRow(h, hf, reinterpret_cast<const uint8_t*>(hv), 3, 0, 0);
	Check(h.texels == 3 && h.neg == 1 && h.huge == 1 && h.nan == 1 && h.x0 == 1 && h.x1 == 2, "census: half neg / huge / nan");
	Check(h.first[0] == -1.0 && h.first[1] == 1.0, "census: half first texel");
	// clean image: nothing bad, empty box text
	Census z;
	const float zero[4] = {0.f, 0.25f, -0.f, 3.f};
	AddRow(z, Format {Kind::Single, 4, 1}, reinterpret_cast<const uint8_t*>(zero), 4, 7, 0);
	Check(!z.Bad() && z.max == 3.0 && z.neg == 0, "census: clean singles (-0 is not negative)");
	const auto text = Describe(z, true);
	Check(text.find("nan 0") != std::string::npos && text.find("bad") == std::string::npos &&
	          text.find("first 0,") != std::string::npos,
	      "describe: clean line");
	const auto bad = Describe(c, false);
	Check(bad.find("nan 2 inf 2 huge 1") != std::string::npos && bad.find("bad x3-15 y100-500 z2-5") != std::string::npos &&
	          bad.find("first") == std::string::npos,
	      "describe: bad line with box");
	// mutant guard: a decoder that ignored the mantissa (NaN read as Inf) must fail the class counts
	Census m;
	const uint32_t nanrow[1] = {B10((31u << 6) | 1u, 0, 0)};
	AddRow(m, fmt, reinterpret_cast<const uint8_t*>(nanrow), 1, 0, 0);
	Check(m.nan == 1 && m.inf == 0, "census: NaN is not Inf");
	Census none;
	AddRow(none, Format {}, reinterpret_cast<const uint8_t*>(nanrow), 1, 0, 0);
	Check(none.texels == 0, "census: unsupported format adds nothing");
}

void TestDrawDumpParse() {
	const auto a = ParseDrawDump("ef3b0f6e3c8c2a20;/tmp/x");
	Check(a.hashes.size() == 1 && a.hashes[0] == 0xef3b0f6e3c8c2a20ull && a.folder == "/tmp/x", "draw dump: one hash");
	const auto b = ParseDrawDump("1,abc,;dir");
	Check(b.hashes.size() == 2 && b.hashes[1] == 0xabc && b.folder == "dir", "draw dump: list, empty item skipped");
	Check(ParseDrawDump(nullptr).hashes.empty() && ParseDrawDump("abc").hashes.empty() && ParseDrawDump("abc;").hashes.empty(),
	      "draw dump: off without a folder");
	Check(ParseDrawDump("zz;d").hashes.empty() && ParseDrawDump("zz;d").folder.empty() && ParseDrawDump("0;d").hashes.empty(),
	      "draw dump: off without a valid hash");
	Check(ParseDrawDump("12x,34;d").hashes.size() == 1, "draw dump: junk item dropped");
	// KYTY_CS_DUMP_FULL uses the same syntax; KYTY_CS_DUMP_FULL_COUNT the count parser
	Check(ParseCount("8", 4, 1, 64) == 8 && ParseCount(nullptr, 4, 1, 64) == 4 && ParseCount("65", 4, 1, 64) == 4,
	      "cs dump full: count parse");
	// nps5 ryblack (port): KYTY_CS_DUMP_FULL_SKIP / _EVERY schedule
	const CsDumpSchedule def {};
	Check(CsDumpTake(1, def) && CsDumpTake(4, def) && !CsDumpTake(5, def) && !CsDumpTake(0, def),
	      "cs dump full: default = the first 4 dispatches (old behaviour)");
	const CsDumpSchedule s {10, 3, 2};
	Check(!CsDumpTake(10, s) && CsDumpTake(11, s) && !CsDumpTake(12, s) && !CsDumpTake(13, s) && CsDumpTake(14, s) &&
	          !CsDumpTake(17, s) && !CsDumpTake(20, s),
	      "cs dump full: skip 10, every 3rd, 2 dumps");
	Check(!CsDumpTake(5, CsDumpSchedule {0, 0, 4}) && !CsDumpTake(1, CsDumpSchedule {0, 1, 0}),
	      "cs dump full: every 0 / count 0 = never");
	const CsDumpSchedule big {100000000, 1000000, 64};
	Check(CsDumpTake(100000001ull, big) && CsDumpTake(100000001ull + 63ull * 1000000ull, big) &&
	          !CsDumpTake(100000001ull + 64ull * 1000000ull, big) && !CsDumpTake(100000000ull, big),
	      "cs dump full: the largest skip / every / count, no overflow");
	int taken = 0;
	for (uint64_t o = 1; o <= 5000; o++) taken += CsDumpTake(o, CsDumpSchedule {1000, 600, 16}) ? 1 : 0;
	Check(taken == 7, "cs dump full: skip 1000 every 600 over 5000 dispatches = 7 dumps");
}

} // namespace

int main() {
	TestDrawDumpParse();
	TestClassify();
	TestParse();
	TestSpread();
	TestStride();
	TestDecoders();
	TestCensus();
	std::printf("nan_scan_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
