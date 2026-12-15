// What the count of used-up loop budgets says (psm_loops.h). No GPU.
#include "graphics/psm/psm_loops.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::Loops;

namespace {
bool Has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }
} // namespace

PSM_TEST(a_clean_run_says_so) {
	const Kernel kernels[] = {{}, {0xabc, 100, 262144, 1000, false}, {0xdef, 50, 262144, 4000, false}};
	const Slot   slots[]   = {{}, {0, 0, 16, 0}, {0, 0, 4, 0}};
	const auto   lines     = Report(kernels, slots, 43.0, 2);
	PSM_CHECK(lines.size() == 3);
	PSM_CHECK(Has(lines[0], "ran out: threads 0, swaps 0, in 0 of 2 kernels")); // (the first slot's is nobody's)
	PSM_CHECK(Has(lines[0], "most work of a dispatch 2^20.6 (bound 2^43.0)"));  // 1000 x 16 x 100
	PSM_CHECK(Has(lines[1], "cs 0000000000000abc most 16 iterations (the least bound 262144) of 100 words in 1000 threads = 2^20.6"));
	PSM_CHECK(Has(lines[2], "cs 0000000000000def") && !Has(lines[1], "RAN OUT"));
}

PSM_TEST(one_that_ran_out_comes_first) {
	const Kernel kernels[] = {{}, {0xabc, 100, 262144, 1u << 20, false}, {0xdef, 50, 5, 64, false}};
	const Slot   slots[]   = {{}, {0, 0, 1000, 0}, {64, 3, 5, 0}};
	const auto   lines     = Report(kernels, slots, 43.0, 1);
	PSM_CHECK(lines.size() == 2);
	PSM_CHECK(Has(lines[0], "ran out: threads 64, swaps 3, in 1 of 2 kernels"));
	PSM_CHECK(Has(lines[1], "cs 0000000000000def RAN OUT: threads 64, swaps 3; most 5 iterations (the least bound 5)"));
}

PSM_TEST(what_is_not_known_is_not_claimed) {
	// Without a bound there are no words: no work. A dispatch that only the GPU knows the size of.
	Kernel kernel {0xabc, 0, UINT32_MAX, 0, true};
	const Slot slot {0, 0, 7, 0};
	PSM_CHECK(Work(kernel, slot) < 0.0);
	PSM_CHECK(Line(kernel, slot) == "  cs 0000000000000abc most 7 iterations (some sizes unknown)");
	const auto lines = Report(std::span(&kernel, 1), std::span(&slot, 1), 43.0, 4);
	PSM_CHECK(lines.size() == 2 && !Has(lines[0], "most work") && Has(lines[0], "1 kernels with sizes unknown"));
	PSM_CHECK(Report({}, {}, 43.0, 4).size() == 1);
	// The largest dispatch and the least bound of all of them.
	kernel.Note(100, 500);
	kernel.Note(50, 1000);
	PSM_CHECK(kernel.threads == 100 && kernel.least == 500);
	// More kernels than places: the shared one is not named as a kernel.
	PSM_CHECK(Has(Line(Kernel {0, 0, UINT32_MAX, 10, false}, {1, 0, 3, 0}), "without a place of their own) RAN OUT: threads 1"));
}

PSM_TEST(page_groups_verify_says_pass_fail_or_vacuous) {
	const Kernel kernels[] = {{}, {0xabc, 100, 262144, 1000, false}, {0xdef, 50, 262144, 4000, false}};
	const Slot   clean[]   = {{}, {0, 0, 16, 300}, {0, 0, 4, 0}};
	auto         lines     = Report(kernels, clean, 43.0, 2, true);
	PSM_CHECK(Has(lines[0], "| page groups verify: 300 threads in 1 kernels compared, 0 mismatched -> PASS"));
	PSM_CHECK(Has(lines[1], "cs 0000000000000abc") && Has(lines[1], "; pages compared by 300 threads") && !Has(lines[1], "MISMATCH"));
	const Slot bad[] = {{}, {0, 0, 16, 300}, {0, 0, 4, PagesMismatch | 7}};
	lines            = Report(kernels, bad, 43.0, 1, true);
	PSM_CHECK(Has(lines[0], "307 threads in 2 kernels compared, 1 mismatched -> FAIL") && Has(lines[0], "in 1 of 2 kernels"));
	PSM_CHECK(Has(lines[1], "cs 0000000000000def") && Has(lines[1], "pages compared by 7 threads, PAGE MISMATCH")); // (first)
	const Slot none[] = {{}, {0, 0, 16, 0}, {0, 0, 4, 0}};
	PSM_CHECK(Has(Report(kernels, none, 43.0, 2, true)[0], "0 threads in 0 kernels compared, 0 mismatched -> VACUOUS"));
	PSM_CHECK(!Has(Report(kernels, none, 43.0, 2)[0], "page groups")); // (without the word: not said)
}

PSM_TEST_MAIN()
