// The CPU half of psm_shaderval: the loop budget, the verdicts, the captured-input file. Synthetic data.
#include "psm_test.h"
#include "shader_inputs.h"

using namespace val;

namespace {

// A compute module with one loop, made by hand: while (load(x) != 0) {}. exit_test false: no exit at all.
std::vector<uint32_t> LoopModule(bool exit_test) {
	std::vector<uint32_t> w = {0x07230203u, 0x10300u, 0, 40, 0};
	const auto            op = [&](uint32_t o, std::initializer_list<uint32_t> a) {
        w.push_back(uint32_t(a.size() + 1) << 16u | o);
        w.insert(w.end(), a);
	};
	op(17, {1});                       // Shader
	op(14, {0, 1});                    // memory model
	op(15, {5, 1, 0x6e69616du, 0});    // entry point "main"
	op(16, {1, 17, 1, 1, 1});          // local size
	op(19, {2});                       // void
	op(33, {3, 2});                    // void()
	op(21, {4, 32, 0});                // uint
	op(20, {5});                       // bool
	op(32, {6, 6, 4});                 // ptr Private uint
	op(43, {4, 7, 0});                 // 0
	op(59, {6, 8, 6});                 // x
	op(54, {2, 1, 0, 3});              // main
	op(248, {10});
	op(249, {11});
	op(248, {11});                     // loop header
	op(246, {14, 13, 0});
	op(249, {12});
	op(248, {12});
	if (exit_test) {
		op(61, {4, 20, 8});
		op(171, {5, 21, 20, 7});
		op(250, {21, 13, 14});
	} else {
		op(249, {13});
	}
	op(248, {13});                     // continue
	op(249, {11});
	op(248, {14});                     // merge
	op(253, {});
	op(56, {});
	return w;
}

struct Found { uint32_t stores = 0, compares = 0, branch_cond = 0; };
Found Scan(const std::vector<uint32_t>& w) {
	Found f;
	for (size_t i = 5; i < w.size(); i += w[i] >> 16u) {
		const uint32_t op = w[i] & 0xffffu;
		if (op == 62) f.stores++;
		if (op == 172) f.compares++;
		if (op == 250) f.branch_cond = w[i + 1];
		if ((w[i] >> 16u) == 0) break;
	}
	return f;
}

Cmp One(float r, float p) {
	Cmp c;
	CompareFloat(c, Bits(r), Bits(p), "x", 0);
	return c;
}

} // namespace

PSM_TEST(loop_budget_goes_into_the_exit) {
	auto        w      = LoopModule(true);
	const auto  before = Scan(w);
	std::string error;
	PSM_CHECK(LimitLoops(w, 64, error));
	const auto after = Scan(w);
	PSM_CHECK(after.stores == before.stores + 1);      // the header counts
	PSM_CHECK(after.compares == before.compares + 1);  // the exit tests the count
	PSM_CHECK(after.branch_cond != before.branch_cond); // and the branch uses it
	PSM_CHECK(w[3] > 40);
}

PSM_TEST(a_loop_without_an_exit_is_refused) {
	auto        w = LoopModule(false);
	std::string error;
	PSM_CHECK(!LimitLoops(w, 64, error));
	PSM_CHECK(!error.empty());
}

PSM_TEST(a_module_without_loops_is_left_alone) {
	std::vector<uint32_t> w = {0x07230203u, 0x10300u, 0, 5, 0, 2u << 16u | 19u, 2};
	const auto            before = w;
	std::string           error;
	PSM_CHECK(LimitLoops(w, 64, error));
	PSM_CHECK(w == before);
}

PSM_TEST(half_conversion) {
	for (uint32_t h = 0; h < 0x7c00u; h += 7) PSM_CHECK(Half(FromHalf(h)) == h);
	PSM_CHECK(Half(65519.0f) == 0x7bffu);
	PSM_CHECK(Half(65520.0f) == 0x7c00u);
	PSM_CHECK(Half(-0.0f) == 0x8000u);
}

PSM_TEST(verdicts) {
	const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
	PSM_CHECK(std::string(Verdict(One(1.0f, 1.0f))) == "IDENTICAL");
	PSM_CHECK(std::string(Verdict(One(nan, -nan))) == "IDENTICAL");          // a NaN is a NaN
	PSM_CHECK(One(1.0f, 1.0005f).half1 == 1);                                // within one half ulp
	PSM_CHECK(std::string(Verdict(One(1.0f, 1.0005f))) == "NEAR");
	PSM_CHECK(std::string(Verdict(One(1.0f, 1.5f))) == "DIFFERENT");
	PSM_CHECK(One(65504.0f, inf).inf_one == 1 && One(65504.0f, inf).diff == 1); // saturated against infinite
	PSM_CHECK(One(0.0f, nan).nan_one == 1 && One(0.0f, nan).diff == 1);
	PSM_CHECK(std::string(Verdict(Cmp {})) == "NOOUT");                      // nothing compared is not a pass
}

PSM_TEST(captured_inputs_replace_made_up_ones) {
	Inputs in;
	auto&  b = in.buffers[Slot(58, 1)];
	b.data.assign(16, 7u);
	b.range = 64;
	const std::vector<uint32_t> good = {0x49565350u, 1, 58, 1, 12, 3, 100, 101, 102, 0}, truncated = {0x49565350u, 1, 58, 1, 12, 300, 1}, other = {1, 2, 3};
	PSM_CHECK(OverlayCaptured(good, in));
	PSM_CHECK(b.range == 12 && b.data.size() == 3 && b.data[2] == 102);
	PSM_CHECK(!OverlayCaptured(truncated, in));
	PSM_CHECK(!OverlayCaptured(other, in));
}

PSM_TEST_MAIN()
