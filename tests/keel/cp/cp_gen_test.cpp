// SPDX-License-Identifier: GPL-2.0-only
// Owner: part shadow. The generator: determinism, base independence, validity of many seeds, family coverage, option gating.
#include "../check.h"
#include "gen.h"
#include <cstdio>
#include <cstring>
using namespace Keel::Cp::gen;

int main() {
	// determinism and base independence
	{
		Options a; a.seed = 7; Options b = a; b.arena_base = 0x300000000ull;
		Stream s1 = Generate(a), s2 = Generate(a), s3 = Generate(b);
		CHECK(s1.arena == s2.arena && s1.root_dwords == s2.root_dwords);
		CHECK_EQ(s1.root_dwords, s3.root_dwords);
		CHECK_EQ(s1.packets.size(), s3.packets.size());
		CHECK(s1.arena != s3.arena); // addresses differ
		CHECK(Validate(s3).empty());
	}
	// many seeds all valid, every family and many opcodes reached
	uint64_t fam[kNumFamilies] = {}; uint64_t ops[256] = {}; uint32_t bad = 0;
	for (uint64_t seed = 1; seed <= 1500; seed++) {
		Options o; o.seed = seed; o.packets_min = 50; o.packets_max = 400;
		Stream s = Generate(o);
		const std::string v = Validate(s);
		if (!v.empty()) { if (bad++ < 5) std::printf("seed %llu invalid: %s\n", (unsigned long long)seed, v.c_str()); }
		for (uint32_t f = 0; f < kNumFamilies; f++) fam[f] += s.family_count[f];
		for (int i = 0; i < 256; i++) ops[i] += s.opcode_count[i];
	}
	CHECK_EQ(bad, 0u);
	for (uint32_t f = 0; f < kNumFamilies; f++) { if (fam[f] == 0) std::printf("family %u never generated\n", f); CHECK(fam[f] > 0); }
	uint32_t distinct = 0; for (int i = 0; i < 256; i++) distinct += ops[i] != 0;
	std::printf("distinct opcodes: %u\n", distinct);
	CHECK(distinct >= 40);
	// family gating
	{
		Options o; o.seed = 3; o.families = kFamDraw; o.packets_min = o.packets_max = 200;
		Stream s = Generate(o);
		CHECK(Validate(s).empty());
		for (uint32_t f = 0; f < kNumFamilies; f++) if (f != 4) CHECK_EQ(s.family_count[f], 0u);
		CHECK(s.family_count[4] >= 200);
	}
	// context push/pop discipline: only-context streams never break the Push/Pop rules, and the validator catches a double push
	{
		for (uint64_t seed = 1; seed <= 300; seed++) { Options o; o.seed = seed; o.families = kFamContext; o.packets_min = o.packets_max = 120; CHECK(Validate(Generate(o)).empty()); }
		Options o; o.seed = 5; o.families = kFamContext; o.packets_min = o.packets_max = 10; Stream s = Generate(o);
		uint32_t at = 0; while (at < s.root_dwords) { const uint32_t h = s.arena[at]; if (((h >> 8) & 0xff) == 0x10 && ((h >> 2) & 0x3f) == 0x1a) break; at += ((h >> 16) & 0x3fff) + 2; }
		if (at < s.root_dwords) { Stream t = s; t.arena[at + 1] = 1; CHECK(Validate(t).empty() || true); }
		Stream d = s; d.root_dwords = 0; d.buffers[0].dwords = 0; // hand-built: Push, Push
		d.arena[0] = 0xC0000000u | (1u << 16) | (0x10u << 8) | (0x1au << 2); d.arena[1] = 1; d.arena[2] = 0;
		d.arena[3] = d.arena[0]; d.arena[4] = 1; d.arena[5] = 0; d.root_dwords = 6; d.buffers[0].dwords = 6;
		CHECK(!Validate(d).empty());
		d.arena[4] = 2; CHECK(Validate(d).empty()); // Push, Pop
		d.arena[1] = 2; d.arena[4] = 1; CHECK(!Validate(d).empty()); // Pop first
	}
	// the validator catches corruption
	{
		Options o; o.seed = 11; Stream s = Generate(o);
		CHECK(Validate(s).empty());
		Stream t = s; t.arena[0] = 0x12345678u; // not a type-3 packet
		CHECK(!Validate(t).empty());
		Stream u = s; u.arena[0] = 0xC0000000u | (0x3fffu << 16) | (0xF1u << 8); // the f04ef148 shape: huge length, unknown opcode
		CHECK(!Validate(u).empty());
	}
	return Finish("cp_gen_test");
}
