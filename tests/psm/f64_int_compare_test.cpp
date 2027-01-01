// KYTY_F64_INT_COMPARE (recompiler frontend/translate/F64IntCompare.h): V_CMP_*_F64 on integer halves must give the host's
// double compare for every pair of a value set with NaNs, infinities, signed zeros, denormals and near neighbours. No GPU.
#include "graphics/shader/recompiler/frontend/translate/F64IntCompare.h"
#include "psm_test.h"

#include <bit>
#include <cmath>
#include <limits>
#include <vector>

namespace C = Libs::Graphics::ShaderRecompiler::Frontend::F64IntCompare;

namespace {
struct Plain {
	using U32 = uint32_t;
	using U1  = bool;
	U32  And(U32 a, U32 b) { return a & b; }
	U1   Eq(U32 a, U32 b) { return a == b; }
	U1   Ne(U32 a, U32 b) { return a != b; }
	U1   Ult(U32 a, U32 b) { return a < b; }
	U1   Ugt(U32 a, U32 b) { return a > b; }
	U1   LAnd(U1 a, U1 b) { return a && b; }
	U1   LOr(U1 a, U1 b) { return a || b; }
	U1   LNot(U1 a) { return !a; }
	U32  K(uint32_t v) { return v; }
};

bool Host(C::Kind k, double a, double b) {
	const bool u = std::isnan(a) || std::isnan(b);
	switch (k) {
		case C::Kind::OrdEq: return !u && a == b;
		case C::Kind::OrdNe: return !u && a != b;
		case C::Kind::OrdLt: return !u && a < b;
		case C::Kind::OrdLe: return !u && a <= b;
		case C::Kind::OrdGt: return !u && a > b;
		case C::Kind::OrdGe: return !u && a >= b;
		case C::Kind::UnordEq: return u || a == b;
		case C::Kind::UnordNe: return u || a != b;
		case C::Kind::UnordLt: return u || a < b;
		case C::Kind::UnordLe: return u || a <= b;
		case C::Kind::UnordGt: return u || a > b;
		case C::Kind::UnordGe: return u || a >= b;
		case C::Kind::Ordered: return !u;
		case C::Kind::Unordered: return u;
	}
	return false;
}

std::vector<double> Values() {
	const double inf = std::numeric_limits<double>::infinity();
	std::vector<double> v = {0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, inf, -inf, 1e300, -1e300, 1e-300, -1e-300,
	                         std::numeric_limits<double>::denorm_min(), -std::numeric_limits<double>::denorm_min(),
	                         std::numeric_limits<double>::max(), -std::numeric_limits<double>::max(),
	                         std::nextafter(1.0, 2.0), std::nextafter(1.0, 0.0), std::nextafter(-1.0, -2.0),
	                         std::bit_cast<double>(uint64_t {0x0000000100000000ull}), std::bit_cast<double>(uint64_t {0x00000000ffffffffull}),
	                         std::bit_cast<double>(uint64_t {0x7ff0000000000001ull}), std::bit_cast<double>(uint64_t {0xfff8000000000000ull}),
	                         std::bit_cast<double>(uint64_t {0x7ff8000000000000ull}), std::bit_cast<double>(uint64_t {0x7fffffffffffffffull})};
	uint64_t s = 0x9e3779b97f4a7c15ull;
	for (int i = 0; i < 200; i++) {
		s ^= s << 13u; s ^= s >> 7u; s ^= s << 17u;
		v.push_back(std::bit_cast<double>(s));
		v.push_back(static_cast<double>(static_cast<int64_t>(s >> 40u)) * 0.25);
	}
	return v;
}
} // namespace

PSM_TEST(every_kind_matches_the_host_on_all_pairs) {
	Plain p;
	C::Compare<Plain> cmp {p};
	const auto vs = Values();
	uint32_t wrong = 0;
	for (int k = 0; k <= static_cast<int>(C::Kind::Unordered); k++) {
		for (double a: vs) {
			for (double b: vs) {
				const auto ab = std::bit_cast<uint64_t>(a), bb = std::bit_cast<uint64_t>(b);
				const bool got = cmp(static_cast<C::Kind>(k), uint32_t(ab >> 32u), uint32_t(ab), uint32_t(bb >> 32u), uint32_t(bb));
				if (got != Host(static_cast<C::Kind>(k), a, b) && wrong++ < 5) {
					std::printf("  kind %d a %016llx b %016llx got %d\n", k, (unsigned long long)ab, (unsigned long long)bb, got);
				}
			}
		}
	}
	PSM_CHECK(wrong == 0);
}

PSM_TEST(wolverine_case_compare_with_zero) {
	Plain p;
	C::Compare<Plain> cmp {p};
	PSM_CHECK(cmp(C::Kind::OrdEq, 0x80000000u, 0u, 0u, 0u));           // -0 == 0
	PSM_CHECK(!cmp(C::Kind::OrdEq, 0x00000000u, 1u, 0u, 0u));          // smallest denormal != 0
	PSM_CHECK(!cmp(C::Kind::OrdEq, 0x7ff80000u, 0u, 0x7ff80000u, 0u)); // NaN != NaN
	PSM_CHECK(cmp(C::Kind::UnordEq, 0x7ff80000u, 0u, 0u, 0u));         // unordered with NaN
}

PSM_TEST_MAIN()
