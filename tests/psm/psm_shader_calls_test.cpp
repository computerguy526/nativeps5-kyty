// NPS5_PSM_SHADER_CALLS (psm_shader_calls.h): the glue psm_compute uses around the recompiler's call expander.
// Synthetic programs (made-up words and addresses), a stand-in for ShaderParams with the same fields.
#include "graphics/psm/psm_shader_calls.h"
#include "psm_test.h"

#include <array>
#include <span>

namespace SC = Libs::Graphics::Psm::ShaderCalls;

namespace {
struct Params { // the ShaderParams fields the glue touches
	std::span<const uint32_t> code;
	std::span<const uint32_t> back_code;
	uint64_t                  hash = 0, guest_base = 0, call_expansion = 0;
};
constexpr uint64_t Base = 0x9d36c00ull; // made-up guest address
const std::array<uint32_t, 4> Program  = {0xbe801d00u, 0xbf810000u, 0u, 0u};
const std::array<uint32_t, 9> Expanded = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 0xbf810000u};
} // namespace

PSM_TEST(word_needs_codegen_option) {
	PSM_CHECK(SC::ParseOn("1", true));
	PSM_CHECK(!SC::ParseOn("1", false)); // KYTY_SHADER_CALLS off: nothing to expand with
	PSM_CHECK(!SC::ParseOn("0", true));
	PSM_CHECK(!SC::ParseOn("", true));
	PSM_CHECK(!SC::ParseOn(nullptr, true));
}

PSM_TEST(eligible_programs) {
	Params p;
	PSM_CHECK(!SC::Eligible(p)); // no code
	p.code = Program;
	PSM_CHECK(SC::Eligible(p));
	p.back_code = Program; // a merged-stage program: not ours
	PSM_CHECK(!SC::Eligible(p));
}

PSM_TEST(key_separates_base_hash_size) {
	const auto k = SC::MayCallKey(Base, 0x65730dab35e283f7ull, 4);
	PSM_CHECK(k != SC::MayCallKey(Base + 0x100, 0x65730dab35e283f7ull, 4));
	PSM_CHECK(k != SC::MayCallKey(Base, 0xc4df2a00067e0666ull, 4));
	PSM_CHECK(k != SC::MayCallKey(Base, 0x65730dab35e283f7ull, 5));
	PSM_CHECK(k == SC::MayCallKey(Base, 0x65730dab35e283f7ull, 4));
}

PSM_TEST(memo_scans_once_per_key) {
	SC::MayCallMemo memo;
	int scans = 0;
	PSM_CHECK(memo.Lookup(1, [&] { scans++; return true; }));
	PSM_CHECK(memo.Lookup(1, [&] { scans++; return false; })); // cached answer, no second scan
	PSM_CHECK(!memo.Lookup(2, [&] { scans++; return false; }));
	PSM_CHECK(!memo.Lookup(2, [&] { scans++; return true; }));
	PSM_CHECK(scans == 2);
	PSM_CHECK(memo.Scans() == 2);
}

PSM_TEST(apply_replaces_code_and_key) {
	Params p;
	p.code = Program;
	p.hash = 0x65730dab35e283f7ull;
	SC::Apply(p, Base, Expanded, 0x1234567800000000ull);
	PSM_CHECK(p.code.data() == Expanded.data());
	PSM_CHECK(p.code.size() == Expanded.size());
	PSM_CHECK(p.guest_base == Base);                         // resources keep resolving from the original program
	PSM_CHECK(p.hash == 0x1234567800000001ull);              // bit 0 set: never 0
	PSM_CHECK(p.call_expansion == p.hash);
	SC::Apply(p, Base, Expanded, 0);                         // a zero digest still marks the program expanded
	PSM_CHECK(p.call_expansion == 1u);
}

PSM_TEST_MAIN()

PSM_TEST(journal_hash_names_expansions) {
	constexpr uint64_t even = 0x05746110e6857ec0ull, odd = 0xcbfc235dd5111691ull; // made-up digests
	PSM_CHECK(SC::HashNamesCode(even, false, even));
	PSM_CHECK(SC::HashNamesCode(even, false, even | 1u)); // the expansion key of an even digest
	PSM_CHECK(SC::HashNamesCode(odd, false, odd));
	PSM_CHECK(!SC::HashNamesCode(even, true, even | 1u)); // merged stages: exact only
	PSM_CHECK(!SC::HashNamesCode(even, false, even ^ 2u));
	PSM_CHECK(!SC::HashNamesCode(odd, false, odd & ~uint64_t {1})); // bit 0 is only ever set, never cleared
}
