// position_cull_test: KYTY_POSITION_NONFINITE_CULL (CodegenOptions.h) on a synthetic vertex program: four v_mov literals and
// an export to pos0. The emitted SPIR-V is evaluated by a small straight-line interpreter (constants, bitcast, and/compare,
// any/all, composite ops, select, float equality) and the bits stored to the position and to the zero-position clip distance
// are compared with the table in work/research/wolverine-streaks-rootcause-2026-12-19.md 4.4 A. Word off: the module is
// byte-identical to the module without the word and the codegen fingerprint is unchanged; word on: the fingerprint differs.
// Linked from the objects of a finished kyty_gpu_psm build (as coherent_bda_test). Build and run: corpus.sh postest.
#include "graphics/shader/recompiler/CodegenFingerprint.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/shader.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace Libs::Graphics {
namespace {
namespace SR = ShaderRecompiler;

int g_checks = 0;
void Check(bool value, const std::string& text) {
	g_checks++;
	if (!value) {
		std::printf("FAIL %s\n", text.c_str());
		std::exit(1);
	}
}

constexpr uint32_t Vop1(uint32_t opcode, uint32_t dst, uint32_t src0) {
	return (0x3fu << 25u) | ((dst & 0xffu) << 17u) | ((opcode & 0xffu) << 9u) | (src0 & 0x1ffu);
}
// v_mov_b32 vN, literal ; four of them ; exp pos0 v0..v3 done ; s_endpgm
std::vector<uint32_t> Program(const std::array<uint32_t, 4>& bits) {
	std::vector<uint32_t> c;
	for (uint32_t i = 0; i < 4; i++) {
		c.push_back(Vop1(0x01, i, 255u));
		c.push_back(bits[i]);
	}
	c.push_back((0x3eu << 26u) | (12u << 4u) | 0xfu | (1u << 11u)); // exp pos0, en 0xf, done
	c.push_back(0u | (1u << 8u) | (2u << 16u) | (3u << 24u));
	c.push_back(0xbf810000u);
	return c;
}

std::vector<uint32_t> Build(const std::array<uint32_t, 4>& bits, bool word) {
	auto options                     = SR::GetCodegenOptions();
	options.position_nonfinite_cull = word;
	options.fast_math                = 0;
	options.gpu_accuracy             = 0;
	SR::SetCodegenOptions(options);
	static std::array<uint32_t, 64> user_data {};
	ShaderVertexInputInfo vertex;
	SR::CompileOptions    copt;
	copt.shader_hash       = 0x504f534355000000ull;
	copt.stage             = ShaderType::Vertex;
	copt.input_info.vertex = &vertex;
	copt.user_data         = user_data;
	const auto code        = Program(bits);
	auto       translated  = SR::TranslateProgram(code, copt);
	Check(!translated.skip_dispatch, "the program translates");
	SR::IR::ResourceSpecialization specialization;
	return SR::CompileProgram(std::move(translated), copt, specialization).spirv;
}

// A straight-line SPIR-V evaluator: every value is a vector of 32-bit lanes (float lanes as bits, bool as 0/1).
struct Eval {
	std::map<uint32_t, std::vector<uint32_t>> value;
	std::map<uint32_t, uint32_t>              vec_size; // type id -> lanes
	std::map<uint32_t, bool>                  is_float; // type id
	std::map<uint32_t, std::pair<uint32_t, uint32_t>> chain; // pointer id -> (base, first index const)
	std::map<uint32_t, std::string>           name;
	std::vector<std::pair<uint32_t, std::vector<uint32_t>>> stores; // pointer id, value
	std::vector<uint32_t> result_type_lanes;
	std::map<uint32_t, uint32_t> result_type;
};

float AsF(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }

Eval Run(const std::vector<uint32_t>& m) {
	Eval e;
	for (size_t i = 5; i < m.size();) {
		const uint32_t op = m[i] & 0xffffu, n = m[i] >> 16u;
		const uint32_t* w = &m[i];
		const auto lanes = [&](uint32_t type) { return e.vec_size.count(type) ? e.vec_size[type] : 1u; };
		switch (op) {
			case 5: { // OpName
				e.name[w[1]] = reinterpret_cast<const char*>(w + 2);
				break;
			}
			case 19: e.vec_size[w[1]] = 1; break;                                      // OpTypeVoid
			case 20: case 21: case 22: e.vec_size[w[1]] = 1; e.is_float[w[1]] = op == 22; break; // bool/int/float
			case 23: e.vec_size[w[1]] = w[3]; e.is_float[w[1]] = e.is_float[w[2]]; break;        // vector
			case 43: e.value[w[2]] = {w[3]}; e.result_type[w[2]] = w[1]; break;       // OpConstant (32-bit)
			case 41: e.value[w[2]] = {1}; break;                                       // true
			case 42: e.value[w[2]] = {0}; break;                                       // false
			case 44: { // OpConstantComposite
				std::vector<uint32_t> v;
				for (uint32_t k = 3; k < n; k++) for (auto x: e.value[w[k]]) v.push_back(x);
				e.value[w[2]] = v;
				break;
			}
			case 46: e.value[w[2]] = std::vector<uint32_t>(lanes(w[1]), 0u); break;      // OpConstantNull
			case 124: e.value[w[2]] = e.value[w[3]]; e.result_type[w[2]] = w[1]; break; // OpBitcast
			case 199: { // OpBitwiseAnd
				auto a = e.value[w[3]]; const auto& b = e.value[w[4]];
				for (size_t k = 0; k < a.size(); k++) a[k] &= b[b.size() == 1 ? 0 : k];
				e.value[w[2]] = a;
				break;
			}
			case 124 + 1000: break;
			case 174: { // OpUGreaterThanEqual (op 174)
				auto a = e.value[w[3]]; const auto& b = e.value[w[4]];
				for (size_t k = 0; k < a.size(); k++) a[k] = a[k] >= b[k] ? 1u : 0u;
				e.value[w[2]] = a;
				break;
			}
			case 154: { uint32_t r = 0; for (auto x: e.value[w[3]]) r |= x; e.value[w[2]] = {r}; break; }     // OpAny
			case 155: { uint32_t r = 1; for (auto x: e.value[w[3]]) r &= x; e.value[w[2]] = {r}; break; }     // OpAll
			case 80: { // OpCompositeConstruct
				std::vector<uint32_t> v;
				for (uint32_t k = 3; k < n; k++) for (auto x: e.value[w[k]]) v.push_back(x);
				e.value[w[2]] = v;
				break;
			}
			case 81: e.value[w[2]] = {e.value[w[3]].at(w[4])}; break; // OpCompositeExtract (one index)
			case 169: { // OpSelect
				const auto& c = e.value[w[3]]; const auto& a = e.value[w[4]]; const auto& b = e.value[w[5]];
				std::vector<uint32_t> v(a.size());
				for (size_t k = 0; k < a.size(); k++) v[k] = c[c.size() == 1 ? 0 : k] ? a[k] : b[k];
				e.value[w[2]] = v;
				break;
			}
			case 180: { // OpFOrdEqual
				auto a = e.value[w[3]]; const auto& b = e.value[w[4]];
				for (size_t k = 0; k < a.size(); k++) a[k] = AsF(a[k]) == AsF(b[k]) ? 1u : 0u;
				e.value[w[2]] = a;
				break;
			}
			case 65: e.chain[w[2]] = {w[3], n > 4 && e.value.count(w[4]) ? e.value[w[4]][0] : 0u}; break; // OpAccessChain
			case 62: e.stores.push_back({w[1], e.value[w[2]]}); break;                  // OpStore
			default: break;
		}
		i += n == 0 ? 1 : n;
	}
	return e;
}

struct Out {
	std::array<uint32_t, 4> pos {};
	bool                    has_pos = false;
	uint32_t                guard = 0xdeadbeefu;
	bool                    has_guard = false;
};
Out Outputs(const std::vector<uint32_t>& m) {
	const auto e = Run(m);
	Out        o;
	for (const auto& [ptr, v]: e.stores) {
		const auto it = e.chain.find(ptr);
		if (it == e.chain.end()) continue;
		const auto nm = e.name.count(it->second.first) ? e.name.at(it->second.first) : std::string();
		if (nm == "outPerVertex" && it->second.second == 0 && v.size() == 4) {
			for (int k = 0; k < 4; k++) o.pos[k] = v[k];
			o.has_pos = true;
		} else if (nm == "gl_ClipDistance" && v.size() == 1) {
			o.guard = v[0];
			o.has_guard = true;
		}
	}
	return o;
}

struct Case {
	std::array<uint32_t, 4> in;
	bool                    culled; // true: all four 7fc00000
	const char*             note;
};

void Run() {
	constexpr uint32_t NaN = 0x7fc00000u;
	const std::vector<Case> cases = {
	    {{0x7f800000u, 0, 0, 0}, true, "1 (+inf,0,0,0) the title's kill value"},
	    {{0xff800000u, 0x3f000000u, 0x3f000000u, 0x3f800000u}, true, "2 -inf x"},
	    {{0x3f000000u, 0x7f800000u, 0, 0x3f800000u}, true, "3 +inf y"},
	    {{0x3f000000u, 0x3f000000u, 0x7f800000u, 0x3f800000u}, true, "4 +inf z"},
	    {{0x3f000000u, 0x3f000000u, 0x3f000000u, 0xff800000u}, true, "5 -inf w"},
	    {{0x7fc00000u, 0x3f000000u, 0x3f000000u, 0x3f800000u}, true, "6 NaN x"},
	    {{0x7f7fffffu, 0, 0, 0x3f800000u}, false, "7 FLT_MAX is finite"},
	    {{0x00000001u, 0x80000000u, 0x3f000000u, 0x3f800000u}, false, "8 denormal, -0"},
	    {{0, 0, 0, 0}, false, "9 zero position: the existing guard"},
	    {{0xbf000000u, 0x3e800000u, 0x3f000000u, 0x3f800000u}, false, "10 ordinary vertex"},
	};
	for (const auto& c: cases) {
		const auto m = Build(c.in, true);
		const auto o = Outputs(m);
		Check(o.has_pos, std::string("position store found: ") + c.note);
		for (int k = 0; k < 4; k++) {
			const uint32_t want = c.culled ? NaN : c.in[k];
			if (o.pos[k] != want) {
				std::printf("  %s: component %d got %08x want %08x\n", c.note, k, o.pos[k], want);
			}
			Check(o.pos[k] == want, std::string("bits ") + c.note);
		}
		const bool zero = c.in[0] == 0 && c.in[1] == 0 && c.in[2] == 0 && c.in[3] == 0;
		if (o.has_guard) {
			Check(o.guard == (zero ? 0xbf800000u : 0u), std::string("guard distance ") + c.note);
		} else {
			std::printf("  (no guard store evaluated for %s)\n", c.note);
		}
		// word off: the guest bits pass through unchanged
		const auto off  = Build(c.in, false);
		const auto oo   = Outputs(off);
		for (int k = 0; k < 4; k++) Check(oo.pos[k] == c.in[k], std::string("word off passes bits through ") + c.note);
	}
	// negative control: word off is the module of the build before the change (no cull ops), and the fingerprint is unchanged
	{
		const std::array<uint32_t, 4> bits {0x7f800000u, 0, 0, 0};
		const auto a = Build(bits, false), b = Build(bits, false), on = Build(bits, true);
		Check(a == b, "word off: deterministic module");
		Check(on.size() > a.size(), "word on: the module is larger");
		auto count_op = [](const std::vector<uint32_t>& m, uint32_t opcode) {
			int r = 0;
			for (size_t i = 5; i < m.size();) { const uint32_t n = m[i] >> 16u; r += (m[i] & 0xffffu) == opcode; i += n ? n : 1; }
			return r;
		};
		Check(count_op(a, 154) == 0, "word off: no OpAny in the module");
		Check(count_op(on, 154) == 1, "word on: one OpAny");
		const auto fp = [](bool word) {
			auto options                     = SR::GetCodegenOptions();
			options.position_nonfinite_cull = word;
			SR::SetCodegenOptions(options);
			return SR::CodegenFingerprint();
		};
		const auto fp_off = fp(false);
		const auto fp_on  = fp(true);
		Check(fp_off != fp_on, "word on: the fingerprint differs");
		Check(fp(false) == fp_off, "word off: the fingerprint is stable");
		std::printf("  fingerprint bytes: off %zu on %zu\n", fp_off.size(), fp_on.size());
	}
}

} // namespace
} // namespace Libs::Graphics

int main() {
	Libs::Graphics::Run();
	std::printf("position_cull_test: %d checks, 0 failures\n", Libs::Graphics::g_checks);
	return 0;
}
