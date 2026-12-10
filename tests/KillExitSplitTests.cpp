// kill_exit_split_tests: KYTY_KILL_EXITS_SHADERS (graphics/host_gpu/renderer/pipeline/killExitSplit.h)
// on hand-assembled pixel programs (tests/KillExitSplitFixture.h): the switch value, which
// programs are rewritten and which are left alone, that the rewritten CFG structures where the
// original falls back to the dispatcher loop, that the visible result is the same on an input
// grid (and that two broken rewrites are caught), and the MSL form of both. CPU only, no game data.
#include "graphics/host_gpu/renderer/pipeline/killExitSplit.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "KillExitSplitFixture.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace Common {
void DbgExitIfHandler(const char* e, const char*, int) {
	std::printf("EXIT_IF %s\n", e);
	std::_Exit(3);
}
void DbgNotImplementedHandler(const char* e, const char*, int) {
	std::printf("NOTIMPL %s\n", e);
	std::_Exit(3);
}
void DbgExitHandler(const char*, int, std::string_view text) {
	std::printf("EXIT %.*s\n", static_cast<int>(text.size()), text.data());
	std::_Exit(3);
}
void DbgExit(int) { std::abort(); }
} // namespace Common

using namespace Libs::Graphics;
namespace SR = Libs::Graphics::ShaderRecompiler;
using KillExitFixture::Variant;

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

bool Structures(const std::vector<uint32_t>& code) {
	SR::Decoder::Program program;
	SR::Decoder::DecodeProgram(code, program);
	auto graph = SR::CFG::BuildGraph(program);
	return !graph.irreducible && !graph.unsupported && SR::CFG::Structurize(graph);
}

void TestList() {
	const auto list = KillExits::ParseList("227b56e1c9a0820d, 0xA3042E120EA44953;bogus,xyz 12345678901234567");
	Check(!list.all && list.hashes.size() == 2u, "list: two valid hashes, the rest skipped");
	Check(list.Listed(0x227b56e1c9a0820dull) && list.Listed(0xa3042e120ea44953ull), "list: listed");
	Check(!list.Listed(0x4ee1e02eeae2da32ull), "list: not listed");
	const auto all = KillExits::ParseList(" * ");
	Check(all.all && all.Listed(1u) && !all.Empty(), "list: * lists every program");
	Check(KillExits::ParseList("").Empty() && KillExits::ParseList(",,").Empty(), "list: empty");
	// nps5 rylevels: `auto` = every program, the explicit offs, and an off that wins.
	const auto autom = KillExits::ParseList("auto");
	Check(autom.all && !autom.off && autom.Listed(0x1234u), "list: auto lists every program");
	for (const char* off: {"0", "off", "none", " off ", "auto,off", "227b56e1c9a0820d;0"}) {
		const auto l = KillExits::ParseList(off);
		Check(l.off && l.Empty() && !l.Listed(0x227b56e1c9a0820dull),
		      std::string("list: '") + off + "' is off");
	}
	Check(!KillExits::ParseList("00").Listed(0u) && KillExits::ParseList("00").Empty(),
	      "list: a zero hash is no program");
	// KYTY_KILL_EXITS_VERIFY: `1` = every program; the rest parses as the list.
	Check(KillExits::ParseVerifyList("1").all, "verify list: 1 = every program");
	Check(!KillExits::ParseVerifyList("10").all && KillExits::ParseVerifyList("10").Listed(0x10u),
	      "verify list: other numbers are hashes");
	Check(KillExits::ParseVerifyList("0").off && KillExits::ParseVerifyList("0").Empty(),
	      "verify list: 0 = off");
	// The form a preparation uses: the frame's choice, the other one inside an AltScope.
	Check(KillExits::UseRewrittenFor(true, false) && !KillExits::UseRewrittenFor(false, false),
	      "form: frame choice outside a scope");
	Check(!KillExits::UseRewrittenFor(true, true) && KillExits::UseRewrittenFor(false, true),
	      "form: the other one inside a scope");
	Check(!KillExits::AltActive(), "alt scope: off by default");
	{
		const KillExits::AltScope outer;
		Check(KillExits::AltActive(), "alt scope: on inside");
		{
			const KillExits::AltScope inner;
			Check(KillExits::AltActive(), "alt scope: nested");
		}
		Check(KillExits::AltActive(), "alt scope: still on after the nested one");
	}
	Check(!KillExits::AltActive(), "alt scope: restored");
}

void TestGlyphShape() {
	const auto code = KillExitFixture::Build(Variant::Glyph);
	Check(!Structures(code), "glyph shape: the original falls back to the dispatcher loop");
	const auto r = KillExits::Split(code);
	Check(r.applied, "glyph shape: rewritten (" + r.reason + ")");
	if (!r.applied) return;
	Check(r.sites == 3u && r.loop_sites == 1u && r.gateways == 1u && r.tail_copies == 2u,
	      "glyph shape: 3 kill branches, 1 in the loop, 1 gateway, 2 tail copies");
	Check(Structures(r.code) && r.blocks_after > 0u, "glyph shape: the rewritten CFG structures");
	Check(r.code.size() == code.size() + 10u, "glyph shape: 10 words added (gateway 2 + its tail 4, a tail copy 4)");
	// Every original instruction that is not a branch is still there, in the same order, and the
	// words after the code stay last.
	{
		SR::Decoder::Program a;
		SR::Decoder::Program b;
		SR::Decoder::DecodeProgram(code, a);
		SR::Decoder::DecodeProgram(r.code, b);
		size_t at      = 0;
		bool   ordered = true;
		for (const auto& inst: a.instructions) {
			if (inst.family == SR::Decoder::Family::SOPP) continue;
			while (at < b.instructions.size() &&
			       !std::equal(inst.raw, inst.raw + inst.word_count, b.instructions[at].raw)) {
				at++;
			}
			if (at == b.instructions.size()) ordered = false;
			else at++;
		}
		Check(ordered, "glyph shape: the original instructions keep their order");
	}
	Check(r.code[r.code.size() - 1] == code[code.size() - 1] && r.code[r.code.size() - 2] == code[code.size() - 2],
	      "glyph shape: the words after the code stay after the rewritten code");
	const auto again = KillExits::Split(r.code);
	Check(!again.applied && again.reason == "already structured", "glyph shape: idempotent");

	uint32_t   runs = 0, killed_in_loop = 0;
	const auto bad = KillExitFixture::CompareOnGrid(code, r.code, runs, killed_in_loop);
	std::printf("glyph shape: %u runs, %u with every lane discarded inside the loop, %u differ\n", runs,
	            killed_in_loop, bad);
	Check(bad == 0u && runs > 1000u && killed_in_loop > 0u, "glyph shape: same visible result on the grid");

	// Two broken rewrites must be caught by the same comparison.
	size_t gateway = 0;
	for (size_t i = 0; i < r.code.size(); i++) {
		if ((r.code[i] >> 16u) == 0xbf12u) { // S_CMP_EQ_U64 of the gateway
			gateway = i;
			break;
		}
	}
	Check(gateway != 0u, "glyph shape: gateway found");
	auto inverted_gateway = r.code;
	inverted_gateway[gateway + 1] = (inverted_gateway[gateway + 1] & 0xff00ffffu) | (0x05u << 16u); // SCC1
	Check(KillExitFixture::CompareOnGrid(code, inverted_gateway, runs, killed_in_loop) > 0u,
	      "mutant: a gateway that kills the live waves is caught");
	auto kill_live = r.code;
	for (size_t i = 0; i < gateway; i++) {
		if (r.code[i] == 0xbf800000u && code[i] != r.code[i]) { // the in-loop S_NOP
			const auto simm = static_cast<uint16_t>(static_cast<int32_t>(gateway + 2) - static_cast<int32_t>(i) - 1);
			kill_live[i]    = 0xbf850000u | simm; // S_CBRANCH_SCC1 to the gateway's tail
			break;
		}
	}
	Check(KillExitFixture::CompareOnGrid(code, kill_live, runs, killed_in_loop) > 0u,
	      "mutant: an in-loop kill on the wrong condition is caught");
}

void TestRefusals() {
	const auto masked = KillExits::Split(KillExitFixture::Build(Variant::MaskWritten));
	Check(!masked.applied && masked.reason == "the live mask is written outside the kill branches",
	      "refused: the live mask written in the loop (" + masked.reason + ")");
	const auto exported = KillExits::Split(KillExitFixture::Build(Variant::ExportInLoop));
	Check(!exported.applied && exported.reason == "a side effect in a loop with a kill branch",
	      "refused: an export in the loop (" + exported.reason + ")");
	const auto no_loop = KillExits::Split(KillExitFixture::Build(Variant::NoLoop));
	Check(!no_loop.applied && no_loop.reason == "already structured",
	      "left alone: a program that structures (" + no_loop.reason + ")");
	const std::vector<uint32_t> endpgm = {0xbf810000u};
	Check(!KillExits::Split(endpgm).applied, "left alone: S_ENDPGM only");
}

// The MSL back end: the original is the dispatcher switch loop, the rewritten one is not.
void TestMsl() {
	const auto code = KillExitFixture::Build(Variant::Glyph);
	const auto r    = KillExits::Split(code);
	if (!r.applied) return;
	ShaderPixelInputInfo pixel {};
	SR::CompileOptions   options;
	options.stage      = ShaderType::Pixel;
	options.wave_size  = 64;
	options.emit_msl   = true;
	options.emit_spirv = false;
	std::vector<uint32_t> ud(16, 0);
	options.user_data        = ud;
	options.input_info.pixel = &pixel;
	for (const bool rewritten: {false, true}) {
		const std::string tag = rewritten ? "rewritten" : "original";
		auto translated = SR::TranslateProgram(rewritten ? r.code : code, options);
		Check(translated.program.dispatcher_fallback == !rewritten, tag + ": dispatcher fallback");
		SR::IR::ResourceSpecialization spec;
		auto result = SR::CompileProgram(std::move(translated), options, spec, 0);
		const bool has_switch = result.msl.find("switch (blk)") != std::string::npos;
		Check(has_switch == !rewritten, tag + ": MSL control flow form");
		std::printf("msl %s: %zu bytes, dispatcher switch %s\n", tag.c_str(), result.msl.size(),
		            has_switch ? "yes" : "no");
	}
}

// nps5 rayreview: the program table's lookups (detail::*Locked on a local table, no switch): the
// per-hash index answers exactly what the old walk over every entry answered (first in insertion
// order), across thousands of programs, several code sizes per hash and entries without a rewrite.
void TestTableIndex() {
	using KillExits::Entry;
	namespace D = KillExits::detail;
	D::Table table;
	const auto make = [](uint64_t hash, size_t size, bool rewrite, uint32_t fill) {
		auto e  = std::make_unique<Entry>();
		e->hash = hash;
		e->original.assign(size, fill);
		if (rewrite) e->rewritten.assign(size + 10u, fill ^ 0xa5a5a5a5u);
		return e;
	};
	Check(D::FindOriginalLocked(table, 1, 4) == nullptr && D::FindEntryLocked(table, 1) == nullptr,
	      "table: empty table finds nothing");
	// 5000 programs, every third without a rewrite.
	std::vector<Entry*> raw;
	for (uint32_t i = 0; i < 5000u; i++) {
		raw.push_back(D::InsertLocked(table, make(0x1000u + i, 16u + (i % 7u), i % 3u != 0u, i)));
	}
	bool all = true;
	for (uint32_t i = 0; i < 5000u; i++) {
		all = all && D::FindOriginalLocked(table, 0x1000u + i, 16u + (i % 7u)) == raw[i];
		all = all && D::FindOriginalLocked(table, 0x1000u + i, 15u) == nullptr; // another size
		all = all && D::FindEntryLocked(table, 0x1000u + i) == (i % 3u != 0u ? raw[i] : nullptr);
	}
	Check(all, "table: every program found by (hash, size); entries without a rewrite are not entries of FindEntry");
	Check(D::FindOriginalLocked(table, 0x1000u + 5000u, 16u) == nullptr, "table: an unknown hash finds nothing");
	// pointer stability: the first entry's address is unchanged after 5000 insertions
	Check(table.entries.front().get() == raw.front() && table.entries.size() == 5000u,
	      "table: entries never move");
	// one hash, three code sizes (the program cache's identity is hash + size): the first without a
	// rewrite, the next two with one
	const uint64_t h  = 0xfeedu;
	auto*          s8 = D::InsertLocked(table, make(h, 8, false, 1));
	auto*          s9 = D::InsertLocked(table, make(h, 9, true, 2));
	auto*          sA = D::InsertLocked(table, make(h, 10, true, 3));
	Check(D::FindOriginalLocked(table, h, 8) == s8 && D::FindOriginalLocked(table, h, 9) == s9 &&
	          D::FindOriginalLocked(table, h, 10) == sA,
	      "table: one hash, three sizes, each its own entry");
	Check(D::FindEntryLocked(table, h) == s9, "table: FindEntry = the first entry of the hash WITH a rewrite");
	// FindRewritten: by content (a copy) and by identity (the entry's own words)
	const std::vector<uint32_t> copy10 = sA->rewritten;
	Check(D::FindRewrittenLocked(table, h, copy10) == sA, "table: rewritten code found by content");
	Check(D::FindRewrittenLocked(table, h, sA->rewritten) == sA, "table: rewritten code found by identity");
	Check(D::FindRewrittenLocked(table, h, sA->original) == nullptr, "table: original code is not a rewrite");
	Check(D::FindRewrittenLocked(table, h + 1u, copy10) == nullptr, "table: rewritten code of another hash");
	std::vector<uint32_t> changed = copy10;
	changed.back() ^= 1u;
	Check(D::FindRewrittenLocked(table, h, changed) == nullptr, "table: one word different = not the rewrite");
	Check(D::FindRewrittenLocked(table, h, std::span<const uint32_t> {}) == nullptr,
	      "table: empty code finds no rewrite");
	// mutant guard: an index that kept only the newest entry per hash would lose these
	Check(table.by_hash.at(h).size() == 3u && table.by_hash.at(h).front() == s8, "table: per-hash lists keep insertion order");
}

// Registered / FindRewritten / FindEntry / UseRewritten through the process switch
// (KYTY_KILL_EXITS_SHADERS=auto, set by main before anything reads it).
void TestRegisteredAuto() {
	Check(KillExits::EnvList().all && KillExits::AnyListed(), "auto: every program listed");
	const auto glyph = KillExitFixture::Build(Variant::Glyph);
	const auto plain = KillExitFixture::Build(Variant::NoLoop);
	KillExits::Result created;
	Check(KillExits::Registered(0x51u, glyph, false) == nullptr, "registered: unseen and create = false: null");
	const auto* g = KillExits::Registered(0x51u, glyph, true, &created);
	Check(g != nullptr && created.applied && !g->rewritten.empty() && g->original == glyph,
	      "registered: the glyph program is rewritten on first preparation");
	Check(KillExits::Registered(0x51u, glyph, true) == g && KillExits::Registered(0x51u, glyph, false) == g,
	      "registered: the second preparation finds the same entry (no second rewrite)");
	KillExits::Result kept;
	const auto*       p = KillExits::Registered(0x52u, plain, true, &kept);
	Check(p != nullptr && !kept.applied && p->rewritten.empty(), "registered: a structuring program gets an entry without a rewrite");
	Check(KillExits::FindEntry(0x51u) == g && KillExits::FindEntry(0x52u) == nullptr, "find entry: only programs with a rewrite");
	Check(KillExits::FindRewritten(0x51u, g->rewritten) == g && KillExits::FindRewritten(0x51u, glyph) == nullptr,
	      "find rewritten: the rewrite, not the original");
	Check(g->rewritten.size() != glyph.size() && KillExits::OriginalSize(0x51u, g->rewritten) == glyph.size() &&
	          KillExits::OriginalSize(0x51u, glyph) == glyph.size() && KillExits::OriginalSize(0x52u, plain) == plain.size() &&
	          KillExits::OriginalSize(0x99u, g->rewritten) == g->rewritten.size(),
	      "original size: the guest's program, for both forms; any other code its own");
	// the same hash with other code words of another size is another program-cache identity
	std::vector<uint32_t> longer = plain;
	longer.insert(longer.begin(), 0xbf800000u); // S_NOP first
	const auto* q = KillExits::Registered(0x51u, longer, true);
	Check(q != nullptr && q != g && KillExits::FindEntry(0x51u) == g, "registered: same hash, another size = its own entry");
	Check(KillExits::Registered(0x53u, std::span<const uint32_t> {}, true) == nullptr, "registered: empty code: null");
	// the frame's form, the other inside an AltScope
	Check(KillExits::UseRewritten(0x51u), "auto: the frame uses the rewritten form");
	{
		const KillExits::AltScope alt;
		Check(!KillExits::UseRewritten(0x51u), "auto: inside an AltScope the original form");
	}
	Check(KillExits::UseRewritten(0x51u), "auto: after the AltScope the frame form again");
	// many programs: every one found again (the index), none rewritten twice
	bool same = true;
	std::vector<const KillExits::Entry*> seen;
	for (uint64_t i = 0; i < 2000u; i++) seen.push_back(KillExits::Registered(0x10000u + i, plain, true));
	for (uint64_t i = 0; i < 2000u; i++) same = same && KillExits::Registered(0x10000u + i, plain, false) == seen[i];
	Check(same, "registered: 2000 programs found again by hash");
}

} // namespace

int main() {
	// before anything reads it (EnvList is read once); the other tests do not use the process switch
	setenv("KYTY_KILL_EXITS_SHADERS", "auto", 1);
	TestList();
	TestGlyphShape();
	TestRefusals();
	TestMsl();
	TestTableIndex();
	TestRegisteredAuto();
	std::printf("kill_exit_split_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
