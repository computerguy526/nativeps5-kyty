// SPIR-V F64 census (tests/psm/corpus/spirv_f64.h): which instructions of a kernel make or read doubles. Synthetic modules. No GPU.
#include "corpus/spirv_f64.h"
#include "psm_test.h"

#include <vector>

namespace F = Libs::Graphics::Psm::SpirvF64;

namespace {
uint32_t W(uint16_t op, uint32_t n) { return (n << 16u) | op; }
std::vector<uint32_t> Header() { return {0x07230203u, 0x00010300u, 0, 100, 0}; }
} // namespace

PSM_TEST(no_double_no_census) {
	auto m = Header();
	m.insert(m.end(), {W(22, 3), 1, 32, W(43, 4), 1, 2, 0x3f800000u, W(129, 5), 1, 3, 2, 2}); // f32 type, const, FAdd
	const auto c = F::Count(m);
	PSM_CHECK(!c.has_type && c.Total() == 0);
}

PSM_TEST(f64_results_and_operands) {
	auto m = Header();
	m.insert(m.end(), {W(22, 3), 1, 32,             // %1 f32
	                   W(22, 3), 2, 64,             // %2 f64
	                   W(23, 4), 3, 2, 2,           // %3 v2f64
	                   W(20, 2), 4,                 // %4 bool
	                   W(43, 4), 1, 10, 0x3f800000u, // %10 f32 1.0
	                   W(115, 4), 2, 11, 10,         // %11 = FConvert f64 %10      (result f64)
	                   W(129, 5), 2, 12, 11, 11,     // %12 = FAdd f64               (result f64)
	                   W(133, 5), 2, 13, 12, 11,     // %13 = FMul f64               (result f64)
	                   W(80, 5), 3, 14, 12, 13,      // %14 = CompositeConstruct v2f64 (result f64 vector)
	                   W(184, 5), 4, 15, 12, 13,     // %15 = FOrdLessThan bool %12 %13 (reads f64)
	                   W(115, 4), 1, 16, 13,         // %16 = FConvert f32 %13      (reads f64)
	                   W(129, 5), 1, 17, 16, 16});   // %17 = FAdd f32 (no double)
	const auto c = F::Count(m);
	PSM_CHECK(c.has_type);
	PSM_CHECK(c.results.at(115) == 1 && c.results.at(129) == 1 && c.results.at(133) == 1 && c.results.at(80) == 1);
	PSM_CHECK(c.operands.at(184) == 1 && c.operands.at(115) == 1);
	PSM_CHECK(c.Total() == 6);
	PSM_CHECK(c.results.count(129) == 1 && c.operands.count(129) == 0); // the f32 FAdd is not counted
}

PSM_TEST(f64_constant_is_a_value_not_an_instruction) {
	auto m = Header();
	m.insert(m.end(), {W(22, 3), 2, 64, W(20, 2), 4, W(43, 5), 2, 20, 0, 0x3ff00000u, W(186, 5), 4, 21, 20, 20});
	const auto c = F::Count(m);
	PSM_CHECK(c.results.empty() && c.operands.at(186) == 1);
	PSM_CHECK(F::Name(186) != nullptr && F::Name(9999) == nullptr);
}

PSM_TEST(truncated_module_stops) {
	auto m = Header();
	m.insert(m.end(), {W(22, 3), 2, 64, W(129, 9), 2, 5});
	const auto c = F::Count(m);
	PSM_CHECK(c.has_type && c.Total() == 0);
}

PSM_TEST_MAIN()
