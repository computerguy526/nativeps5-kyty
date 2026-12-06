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
	Check(r.code.size() == code.size() + 11u, "glyph shape: 11 words appended (gateway 3, tails 2 x 4)");
	// Only branch words of the original change (in place), and the trailer stays last.
	const size_t trailer = 2;
	bool         only_sopp = true;
	for (size_t i = 0; i + trailer < code.size(); i++) {
		if (code[i] != r.code[i] && (r.code[i] >> 23u) != 0x17fu) only_sopp = false;
	}
	Check(only_sopp, "glyph shape: only SOPP words of the original change");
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
	auto inverted_gateway = r.code;
	for (size_t i = 0; i + 1 < inverted_gateway.size(); i++) {
		if ((inverted_gateway[i] >> 16u) == 0xbf12u) { // S_CMP_EQ_U64
			inverted_gateway[i + 1] = (inverted_gateway[i + 1] & 0xff00ffffu) | (0x04u << 16u);
			break;
		}
	}
	Check(KillExitFixture::CompareOnGrid(code, inverted_gateway, runs, killed_in_loop) > 0u,
	      "mutant: a gateway that kills the live waves is caught");
	auto inverted_site = r.code;
	for (size_t i = 0; i < code.size(); i++) {
		if (code[i] != r.code[i] && r.code[i] == 0xbf800000u) { // the in-loop S_NOP
			inverted_site[i] = 0xbf850000u | (code[i] & 0xffffu); // S_CBRANCH_SCC1 to the tail
			break;
		}
	}
	Check(KillExitFixture::CompareOnGrid(code, inverted_site, runs, killed_in_loop) > 0u,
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

} // namespace

int main() {
	TestList();
	TestGlyphShape();
	TestRefusals();
	TestMsl();
	std::printf("kill_exit_split_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
