// psm_readwho.h: the call chain of a CPU read that waits for the GPU (NPS5_PSM_READ_WHO).
#include "graphics/psm/psm_readwho.h"
#include "psm_test.h"

#include <execinfo.h>

using namespace Libs::Graphics::Psm::ReadWho;

PSM_TEST(symbol_of_a_mangled_line_is_demangled_and_short) {
	const std::string line =
	    "3   libkyty_gpu_psm.dylib               0x0000000102f3c8a4 _ZN4Libs8Graphics3Psm4Sync9OnCpuReadEyy + 132";
	PSM_CHECK(SymbolOf(line) == "Psm::Sync::OnCpuRead");
}

PSM_TEST(plain_c_symbol_stays) {
	PSM_CHECK(SymbolOf("0   libsystem_c.dylib   0x00000001800a1234 memcpy + 20") == "memcpy");
	PSM_CHECK(SymbolOf("1   ???                 0x0000000000001234 0x0 + 4660") == "0x0");
}

PSM_TEST(template_parens_are_not_the_parameter_list) {
	PSM_CHECK(Shorten("Libs::Graphics::Foo<int (*)(char)>::Bar(unsigned long)") == "Foo<int (*)(char)>::Bar");
	PSM_CHECK(Shorten("Other::Name(int)") == "Other::Name"); // only the Libs::Graphics:: prefix goes
}

// Negative controls: lines without a symbol field give "?", never a crash or a wrong name.
PSM_TEST(short_or_empty_lines_give_a_question_mark) {
	PSM_CHECK(SymbolOf("") == "?");
	PSM_CHECK(SymbolOf("3   lib") == "?");
	PSM_CHECK(SymbolOf("3   lib   0x1") == "?");
	PSM_CHECK(RawSymbol("3   lib   0x1   ").empty());
}

PSM_TEST(chain_joins_innermost_first_and_stops_at_most) {
	const std::vector<std::string> lines = {"0 a 0x1 first + 1", "1 a 0x2 second + 2", "2 a 0x3 third + 3"};
	PSM_CHECK(Chain(lines, 12) == "first <- second <- third");
	PSM_CHECK(Chain(lines, 2) == "first <- second");
	PSM_CHECK(Chain(lines, 0).empty());
	PSM_CHECK(Chain({}, 12).empty());
}

// The real backtrace_symbols format of this process: this test's own function is found in the chain.
static std::string __attribute__((noinline)) Here() {
	void* frames[8];
	const int n = backtrace(frames, 8);
	char** symbols = backtrace_symbols(frames, n);
	std::vector<std::string> lines(symbols, symbols + n);
	std::free(symbols);
	return Chain(lines, 8);
}

PSM_TEST(real_backtrace_names_this_function) {
	const auto chain = Here();
	PSM_CHECK(chain.find("Here") != std::string::npos);
	PSM_CHECK(chain.find(" <- ") != std::string::npos);
}

PSM_TEST_MAIN()

// NPS5_PSM_READ_WHO_MS: SlowReads takes reads at or over the threshold, a few per address, a bounded number in all.
PSM_TEST(slow_reads_threshold_and_bounds) {
	SlowReads off(0);
	PSM_CHECK(!off.On());
	PSM_CHECK(!off.Take(0x1000, 1'000'000'000u)); // off: never
	SlowReads slow(5'000'000u, 2, 2, 5);
	PSM_CHECK(slow.On());
	PSM_CHECK(!slow.Take(0x1000, 4'999'999u)); // under the threshold
	PSM_CHECK(slow.Take(0x1000, 5'000'000u));  // at it
	PSM_CHECK(slow.Take(0x1000, 9'000'000u));
	PSM_CHECK(!slow.Take(0x1000, 9'000'000u)); // per-address bound (2)
	PSM_CHECK(slow.Take(0x2000, 6'000'000u));
	PSM_CHECK(!slow.Take(0x3000, 6'000'000u)); // address bound (2)
	PSM_CHECK(slow.Take(0x2000, 6'000'000u));  // 4 lines so far
	PSM_CHECK(!slow.Take(0x2000, 6'000'000u)); // per address again
}

PSM_TEST(slow_reads_total_bound) {
	SlowReads slow(1, 10, 10, 3);
	PSM_CHECK(slow.Take(1, 1) && slow.Take(2, 1) && slow.Take(3, 1));
	PSM_CHECK(!slow.Take(4, 1)); // total bound (3)
	PSM_CHECK(!slow.Take(1, 1));
}
