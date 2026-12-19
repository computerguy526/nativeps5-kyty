// nps5 cachekeys: the shader caches' codegen identity without diagnostic switches
// (graphics/host_gpu/renderer/pipeline/cacheIdentity.h). Synthetic fingerprints written the way
// ShaderRecompiler::CodegenFingerprint() ends (CodegenFingerprint.cpp): a prefix, then U32 switch
// count and per switch Text(name), U8(set), Text(value). No GPU, no recompiler.
#include "graphics/host_gpu/renderer/pipeline/cacheIdentity.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <vector>

using namespace Libs::Graphics;

static int g_failed = 0;
#define CHECK(expr)                                                                                \
	do {                                                                                           \
		if (!(expr)) {                                                                             \
			std::printf("CacheIdentityTests: FAILED: %s (line %d)\n", #expr, __LINE__);            \
			++g_failed;                                                                            \
		}                                                                                          \
	} while (0)

namespace {

using Env = std::map<std::string, std::string>;

// The switch list a build records (sorted string literals of the codegen source set), a few of each
// kind.
const char* const kSwitches[] = {"KYTY_BDA_FENCE",      "KYTY_BDA_FENCE_DIAG",
                                 "KYTY_FAST_MATH_DENY", "KYTY_FAST_MATH_LOG",
                                 "KYTY_GPU_ACCURACY",   "KYTY_IR_VALIDATE",
                                 "KYTY_PS_PER_VERTEX",  "KYTY_SHADER_CALLS_SPLIT_THREADS",
                                 "KYTY_TRANSLATE_STATS",
                                 // run-mode words (what a run does, not what it translates)
                                 "KYTY_PIPELINE_LIST_PREPARE", "KYTY_SHADER_PREPARE_ALWAYS",
                                 "NPS5_PSM_PREPARE_ALL", "KYTY_PIPELINE_PREFETCH_PROGRAMS",
                                 "KYTY_JOURNAL_GUEST_CODE",
                                 // a codegen switch whose name has the shape of a run-mode word
                                 "KYTY_SELECTOR_SHARED_LIST"};

// CodegenFingerprint's FingerprintSwitchValue: paths are not codegen, KYTY_BDA_FENCE verify/1
// alike.
std::string_view Normalize(std::string_view name, std::string_view value) {
	if (name == "KYTY_FAST_MATH_DENY") return {};
	if (name == "KYTY_BDA_FENCE")
		return value.empty() || value == "0" || value == "off" ? std::string_view() : "1";
	if (name == "KYTY_BDA_FENCE_DIAG") return {};
	return value;
}

void U32(std::vector<uint8_t>& out, uint32_t v) {
	for (int b = 0; b < 4; b++)
		out.push_back(static_cast<uint8_t>(v >> (8 * b))); // little-endian host
}
void Text(std::vector<uint8_t>& out, std::string_view t) {
	U32(out, static_cast<uint32_t>(t.size()));
	out.insert(out.end(), t.begin(), t.end());
}

// Written independently of cacheIdentity.h, as CodegenFingerprint() writes it.
std::vector<uint8_t> Fingerprint(const Env& env) {
	std::vector<uint8_t> out;
	Text(out, "KytyCodegenFingerprint/1");
	Text(out, "0123456789abcdef");
	for (int i = 0; i < 40; i++)
		out.push_back(static_cast<uint8_t>(i * 7)); // options, host state
	U32(out, static_cast<uint32_t>(std::size(kSwitches)));
	for (const char* name: kSwitches) {
		Text(out, name);
		const auto it = env.find(name);
		out.push_back(it != env.end() ? 1u : 0u);
		Text(out, it != env.end() ? Normalize(name, it->second) : std::string_view());
	}
	return out;
}

std::vector<uint8_t> Identity(const Env& env, CacheIdentity::Result* result = nullptr) {
	const auto fp = Fingerprint(env);
	return CacheIdentity::Neutralize(
	    fp, kSwitches,
	    [&](const char* name) -> const char* {
		    const auto it = env.find(name);
		    return it == env.end() ? nullptr : it->second.c_str();
	    },
	    Normalize, result);
}

} // namespace

int main() {
	const auto plain = Fingerprint({});

	// Nothing set: byte for byte the fingerprint (every existing cache keeps its identity).
	{
		CacheIdentity::Result r;
		CHECK(Identity({}, &r) == plain);
		CHECK(r.section_found && r.neutralized.empty());
	}
	// A diagnostic switch alone: the identity of an unset one, the fingerprint itself differs.
	for (const char* name: {"KYTY_TRANSLATE_STATS", "KYTY_FAST_MATH_LOG", "KYTY_BDA_FENCE_DIAG"}) {
		const Env             env {{name, "1"}};
		CacheIdentity::Result r;
		CHECK(Fingerprint(env) != plain);
		CHECK(Identity(env, &r) == plain);
		CHECK(r.neutralized.size() == 1 && r.neutralized[0] == name);
	}
	// Set to the value that means off: KYTY_IR_VALIDATE=0 and a worker count are not codegen;
	// KYTY_BDA_FENCE=0 / off / "" is the default (no fence code).
	CHECK(Identity({{"KYTY_IR_VALIDATE", "0"}}) == plain);
	CHECK(Identity({{"KYTY_SHADER_CALLS_SPLIT_THREADS", "2"}}) == plain);
	for (const char* off: {"0", "off", ""})
		CHECK(Identity({{"KYTY_BDA_FENCE", off}}) == plain);
	// ... but a fence that emits code still counts.
	CHECK(Identity({{"KYTY_BDA_FENCE", "1"}}) != plain);
	CHECK(Identity({{"KYTY_BDA_FENCE", "verify"}}) == Identity({{"KYTY_BDA_FENCE", "1"}}));

	// A codegen switch always counts, with or without diagnostics beside it.
	const Env codegen {{"KYTY_GPU_ACCURACY", "low"}};
	CHECK(Identity(codegen) != plain);
	CHECK(Identity(codegen) == Fingerprint(codegen));
	CHECK(Identity({{"KYTY_GPU_ACCURACY", "low"},
	                {"KYTY_TRANSLATE_STATS", "1"},
	                {"KYTY_FAST_MATH_LOG", "1"}}) == Fingerprint(codegen));
	CHECK(Identity({{"KYTY_GPU_ACCURACY", "low"}}) != Identity({{"KYTY_GPU_ACCURACY", "normal"}}));
	// A set path-valued list switch still counts by its presence (its content is hashed elsewhere).
	CHECK(Identity({{"KYTY_FAST_MATH_DENY", "/a/deny.txt"}}) != plain);
	CHECK(Identity({{"KYTY_FAST_MATH_DENY", "/a/deny.txt"}}) ==
	      Identity({{"KYTY_FAST_MATH_DENY", "/b/other.txt"}}));
	CHECK(Identity({{"KYTY_PS_PER_VERTEX", "unpack"}}) != Identity({{"KYTY_PS_PER_VERTEX", "1"}}));

	// Run-mode words (a prepare run, its list, prefetch, journals): never part of the identity, in any
	// combination and with a codegen word beside them: a prepare run's cache is the next run's.
	{
		const Env prepare {{"KYTY_PIPELINE_LIST_PREPARE", "1"},
		                   {"KYTY_SHADER_PREPARE_ALWAYS", "worldmap,hub_*"},
		                   {"NPS5_PSM_PREPARE_ALL", "1"},
		                   {"KYTY_PIPELINE_PREFETCH_PROGRAMS", "1"},
		                   {"KYTY_JOURNAL_GUEST_CODE", "1"}};
		CHECK(Fingerprint(prepare) != plain); // the raw fingerprint would have rekeyed
		CHECK(Identity(prepare) == plain);
		for (const auto& [name, value]: prepare) CHECK(Identity({{name, value}}) == plain);
		Env mixed = prepare;
		mixed["KYTY_GPU_ACCURACY"]      = "low";
		mixed["KYTY_TRANSLATE_STATS"] = "1";
		CHECK(Identity(mixed) == Identity({{"KYTY_GPU_ACCURACY", "low"}}));
		CHECK(Identity(mixed) != plain);
		// A codegen switch named like a run-mode word counts.
		CHECK(Identity({{"KYTY_SELECTOR_SHARED_LIST", "1"}}) != plain);
		CHECK(!CacheIdentity::IsRunModeSwitch("KYTY_SELECTOR_SHARED_LIST"));
		CHECK(CacheIdentity::IsRunModeSwitch("KYTY_PIPELINE_LIST_PREPARE"));
		CHECK(!CacheIdentity::IsRunModeSwitch("KYTY_GPU_ACCURACY"));
		CHECK(!CacheIdentity::IsRunModeSwitch("KYTY_BDA_FENCE"));
		// An identity from before this change (no run-mode word set, as every cache on disk was
		// written) is byte-equal: nothing already warm is lost.
		CHECK(Identity({}) == plain);
	}
	// Another fingerprint format (the tail is not the section these inputs give): unchanged.
	{
		auto other = Fingerprint({{"KYTY_TRANSLATE_STATS", "1"}});
		other.push_back(0x42); // a field after the switches
		CacheIdentity::Result r;
		const auto            out = CacheIdentity::Neutralize(
		    other, kSwitches,
		    [](const char* name) {
			    return std::strcmp(name, "KYTY_TRANSLATE_STATS") == 0 ? "1" : nullptr;
		    },
		    Normalize, &r);
		CHECK(out == other);
		CHECK(!r.section_found && r.neutralized.empty());
		// The environment disagrees with the bytes (another process' fingerprint): unchanged too.
		const auto fp = Fingerprint({});
		CHECK(CacheIdentity::Neutralize(
		          fp, kSwitches, [](const char*) { return "1"; }, Normalize, &r) == fp);
		CHECK(!r.section_found);
		// Too short.
		const std::vector<uint8_t> tiny {1, 2, 3};
		CHECK(CacheIdentity::Neutralize(
		          tiny, kSwitches, [](const char*) { return nullptr; }, Normalize, &r) == tiny);
	}

	// The list: sorted, unique, KYTY_ names; switches that change emitted code are not in it.
	for (size_t i = 0; i < std::size(CacheIdentity::NonCodegenSwitches); i++) {
		CHECK(CacheIdentity::NonCodegenSwitches[i].starts_with("KYTY_"));
		if (i > 0)
			CHECK(CacheIdentity::NonCodegenSwitches[i - 1] < CacheIdentity::NonCodegenSwitches[i]);
		CHECK(CacheIdentity::IsNonCodegenSwitch(CacheIdentity::NonCodegenSwitches[i]));
	}
	for (const char* emits: {"KYTY_BDA_STORE_LOG", "KYTY_INDIRECT_FORMAT_STORES_LOG",
	                         "KYTY_RT_NODE_STATS", "KYTY_SAROS_SAMPLE_DBG", "KYTY_DIAG_CODE_PATCH",
	                         "KYTY_CALL_TRACE_REACH", "KYTY_CALL_TRACE_WAVE32", "KYTY_SRT_TRACE",
	                         "KYTY_GPU_ACCURACY", "KYTY_BDA_FENCE", "KYTY_PROGRAM_CACHE"}) {
		CHECK(!CacheIdentity::IsNonCodegenSwitch(emits));
	}

	if (g_failed == 0) std::printf("CacheIdentityTests: all passed\n");
	return g_failed == 0 ? 0 : 1;
}
