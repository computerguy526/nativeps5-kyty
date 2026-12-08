// kill_exit_verify_tests: the pure part of KYTY_KILL_EXITS_VERIFY
// (graphics/host_gpu/renderer/killExitVerify.h): limits, the per-frame budget, the texel distance
// per format kind, the comparison of the frame form's and the other form's results (with
// mutants that must be caught), the report line and the skip census. CPU only, synthetic data.
#include "graphics/host_gpu/renderer/killExitVerify.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace Libs::Graphics::KillExitVerify;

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

void TestLimits() {
	const auto d = ParseLimits(nullptr);
	Check(d.per_frame == 2 && d.total == 256 && d.per_program == 16, "limits: defaults");
	const auto a = ParseLimits("5");
	Check(a.per_frame == 5 && a.total == 256 && a.per_program == 16, "limits: per frame only");
	const auto b = ParseLimits("1:10:3");
	Check(b.per_frame == 1 && b.total == 10 && b.per_program == 3, "limits: all three");
	const auto c = ParseLimits("x:7");
	Check(c.per_frame == 2 && c.total == 256, "limits: a bad first field keeps the defaults");
	const auto e = ParseLimits("0:0:0");
	Check(e.per_frame == 0 && e.total == 0 && e.per_program == 0, "limits: zeros (verify nothing)");
}

void TestBudget() {
	Budget b(Limits {2, 5, 3});
	Check(b.Take(1, 0xa) && b.Take(1, 0xa) && !b.Take(1, 0xa), "budget: 2 per frame");
	Check(b.Take(2, 0xa) && !b.Take(2, 0xa), "budget: 3 per program (third in frame 2), then refused");
	Check(b.Take(2, 0xb), "budget: another program in the same frame");
	Check(b.Take(3, 0xc) && !b.Take(4, 0xd), "budget: 5 in total");
	Check(b.Total() == 5, "budget: total counted");
	Budget none(Limits {0, 10, 10});
	Check(!none.Take(1, 1), "budget: per frame 0 admits nothing");
}

void TestKinds() {
	Check(KindOfVkFormat(97) == TexelKind::Half && KindOfVkFormat(76) == TexelKind::Half,
	      "kind: half formats");
	Check(KindOfVkFormat(109) == TexelKind::Float && KindOfVkFormat(100) == TexelKind::Float,
	      "kind: float formats");
	Check(KindOfVkFormat(122) == TexelKind::Ufloat11_10, "kind: B10G11R11");
	Check(KindOfVkFormat(37) == TexelKind::Bytes && KindOfVkFormat(44) == TexelKind::Bytes,
	      "kind: 8-bit colour formats are bytes");
}

void TestDistance() {
	Check(UlpDistance(0x3c00, 0x3c01, 16) == 1, "ulp: half next value");
	Check(UlpDistance(0x8000, 0x0000, 16) == 0, "ulp: half -0 and +0");
	Check(UlpDistance(0x8001, 0x0001, 16) == 2, "ulp: half across zero");
	Check(UlpDistance(0x3f800000u, 0x3f800003u, 32) == 3, "ulp: float");
	Check(UlpDistance(0xbf800000u, 0x3f800000u, 32) == 2u * 0x3f800000u, "ulp: float -1 to 1");
	const uint32_t p = (100u) | (200u << 11u) | (50u << 22u);
	const uint32_t q = (101u) | (190u << 11u) | (50u << 22u);
	Check(TexelDistance(reinterpret_cast<const uint8_t*>(&p), reinterpret_cast<const uint8_t*>(&q), 4,
	                    TexelKind::Ufloat11_10) == 10,
	      "distance: packed float takes the worst channel");
	const uint8_t x[4] = {10, 20, 30, 40};
	const uint8_t y[4] = {10, 25, 29, 40};
	Check(TexelDistance(x, y, 4, TexelKind::Bytes) == 5, "distance: bytes");
}

// A 4x3 RGBA16F image.
std::vector<uint8_t> HalfImage(uint16_t fill) {
	std::vector<uint8_t> v(4 * 3 * 8);
	for (size_t i = 0; i + 2 <= v.size(); i += 2) std::memcpy(v.data() + i, &fill, 2);
	return v;
}
void SetHalf(std::vector<uint8_t>& v, uint32_t x, uint32_t y, uint32_t c, uint16_t h) {
	std::memcpy(v.data() + (y * 4 + x) * 8 + c * 2, &h, 2);
}

void TestCompare() {
	const auto s = HalfImage(0x0000);
	auto       a = HalfImage(0x0000);
	SetHalf(a, 1, 1, 0, 0x3c00); // the draw wrote two texels
	SetHalf(a, 2, 2, 3, 0x3800);
	auto b = a;
	auto st = Compare(s.data(), a.data(), b.data(), 4, 3, 4 * 8, 8, TexelKind::Half, 0, 4);
	Check(st.texels == 12 && st.covered == 2 && st.differing == 0 && st.Pass(),
	      "compare: identical results pass with the covered count");
	// Mutant 1: one component one ULP off.
	SetHalf(b, 1, 1, 0, 0x3c01);
	st = Compare(s.data(), a.data(), b.data(), 4, 3, 4 * 8, 8, TexelKind::Half, 0, 4);
	Check(!st.Pass() && st.differing == 1 && st.beyond_tolerance == 1 && st.max_distance == 1,
	      "compare: a one-ULP mutant fails bit-exact");
	Check(st.first.size() == 1 && st.first[0].x == 1 && st.first[0].y == 1,
	      "compare: the mismatch position");
	st = Compare(s.data(), a.data(), b.data(), 4, 3, 4 * 8, 8, TexelKind::Half, 1, 4);
	Check(st.Pass() && st.differing == 1 && st.beyond_tolerance == 0,
	      "compare: the same mutant passes with tolerance 1");
	// Mutant 2: the other form drew a texel the frame form left alone (coverage differs).
	b = a;
	SetHalf(b, 0, 0, 3, 0x3c00);
	st = Compare(s.data(), a.data(), b.data(), 4, 3, 4 * 8, 8, TexelKind::Half, 100, 4);
	Check(!st.Pass() && st.beyond_tolerance == 1, "compare: an extra texel fails at any small tolerance");
	// Mutant 3: a NaN payload difference.
	b = a;
	SetHalf(a, 3, 0, 1, 0x7e00);
	SetHalf(b, 3, 0, 1, 0x7e01);
	st = Compare(s.data(), a.data(), b.data(), 4, 3, 4 * 8, 8, TexelKind::Half, 0, 4);
	Check(!st.Pass(), "compare: a NaN payload difference fails bit-exact");
	// Row pitch larger than the row.
	std::vector<uint8_t> s2(2 * 16, 0), a2(2 * 16, 0), b2(2 * 16, 0);
	a2[16 + 4] = 9;
	b2[16 + 4] = 9;
	b2[8]      = 7; // padding byte past the row: ignored
	st         = Compare(s2.data(), a2.data(), b2.data(), 2, 2, 16, 4, TexelKind::Bytes, 0, 4);
	Check(st.Pass() && st.covered == 1 && st.texels == 4, "compare: padding past the row ignored");
	// No coverage: vacuous.
	const auto z = HalfImage(0x1234);
	st           = Compare(z.data(), z.data(), z.data(), 4, 3, 4 * 8, 8, TexelKind::Half, 0, 4);
	Check(st.Pass() && st.covered == 0, "compare: an untouched target is vacuous");
	const auto line = ReportLine(0x1122334455667788ull, false, 9, 2, 0, 97, 4, 3, st, 0);
	Check(line.find("VACUOUS") != std::string::npos && line.find("1122334455667788") != std::string::npos,
	      "report: vacuous line");
}

void TestReport() {
	const auto s = HalfImage(0);
	auto       a = HalfImage(0);
	SetHalf(a, 0, 0, 0, 0x3c00);
	auto b = a;
	SetHalf(b, 0, 0, 0, 0x4000);
	const auto st   = Compare(s.data(), a.data(), b.data(), 4, 3, 32, 8, TexelKind::Half, 0, 4);
	const auto line = ReportLine(0xabcdull, true, 3, 1, 1, 97, 4, 3, st, 0);
	Check(line.find("FAIL") != std::string::npos && line.find("rewritten") != std::string::npos &&
	          line.find("(0,0)") != std::string::npos,
	      "report: fail line names the form and the texel");
}

void TestCensus() {
	SkipCensus c;
	std::string last;
	for (int i = 0; i < 3; i++) last = c.Note(Skip::Bindings, 4);
	Check(last.empty(), "census: silent before the period");
	last = c.Note(Skip::Clear, 4);
	Check(last.find("skipped 4") != std::string::npos && last.find("bindings 3") != std::string::npos &&
	          last.find("clear 1") != std::string::npos,
	      "census: line every period with the counts");
	Check(c.Count(Skip::Bindings) == 3 && c.Count(Skip::Budget) == 0, "census: counts");
}

} // namespace

int main() {
	TestLimits();
	TestBudget();
	TestKinds();
	TestDistance();
	TestCompare();
	TestReport();
	TestCensus();
	std::printf("kill_exit_verify_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
