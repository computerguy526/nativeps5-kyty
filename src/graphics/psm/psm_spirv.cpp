#include "graphics/psm/psm_spirv.h"
#include "graphics/psm/psm_merge.h"
#include "graphics/psm/psm_feedback_early.h"
#include "graphics/psm/psm_segptr.h"

#include "graphics/shader/recompiler/ir/BindlessBindings.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <exception>
#include <map>
#include <spirv_cross/spirv_msl.hpp>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics::Psm {

namespace {

using Kind  = ShaderRecompiler::IR::DescriptorBindingKind;
namespace IR = ShaderRecompiler::IR;

constexpr uint32_t KindCount = static_cast<uint32_t>(Kind::Count);
// The loop iterations one invocation may run, all its loops together (nested ones, those of the
// functions it calls): once they are used up every loop is left. An endless loop on the GPU can
// take the window server down with it. Compute has kernels that walk long lists in one thread.
// A pixel or vertex shader's loops run hundreds of iterations, and one endless loop runs on millions
// of pixels at once: the smaller budget.
constexpr uint32_t    LoopBudgetCompute  = 262144;
constexpr uint32_t    LoopBudgetGraphics = 4096;
// ShaderFlagSizedBudget: iterations = SizedBudgetWords() / (words of the largest loop), at least SizedBudgetMin.
// 2^26 and 1,024 cut real work: a fog kernel of 67,045 words that goes through 64 slices, and in each of them through 9
// volumes, 4 cascades and as many as 64 lights, runs 5,185 iterations. What so many words cost a thread is far less than they
// say: an iteration of an inner loop is charged as one of the whole. The time of a job is the dispatch's bound's to keep.
constexpr uint32_t    SizedBudgetDefault = 1u << 29u;
constexpr uint32_t    SizedBudgetMin     = 4096;
// ShaderFlagSwapCap: retries of one compare-and-swap.
constexpr uint32_t    SwapRetries        = 1024;
std::atomic<uint32_t> g_graphics_budget {LoopBudgetGraphics};
std::atomic<uint32_t> g_ray_nodes {0};
constexpr uint32_t    RecompilerRayNodes = 8192; // KYTY_RT_NODE_BUDGET's default, a lane's
constexpr const char* LoopBudgetName     = "psm_budget";

// What the pass over the module's words finds and rewrites.
struct ModuleScan {
	std::vector<uint32_t> words;
	std::vector<uint32_t> written_vars;   // variables (or 0xffffffff: a BDA pointer) stored to
	std::vector<uint32_t> image_read;     // image variables read (OpImageRead, atomics)
	std::vector<uint32_t> storage_vars;   // StorageBuffer variables
	std::unordered_map<uint32_t, uint32_t> binding_of; // variable -> binding number
	std::vector<uint32_t>                  bindless_vars; // variables of set 1
	uint32_t              halves = 0;     // pairs of half conversions replaced
	bool                  has_discard = false;
	bool                  has_array_length = false;
	bool                  exact = false; // NoContraction was there (stripped: the text says so)
	bool                  entry_exact = false;    // ... on an operation of the entry point itself
	bool                  pointer_params = false; // a function takes a pointer to a buffer
	uint32_t              loops = 0;      // OpLoopMerge count
	bool                  swaps = false;  // compare-and-swaps: SPIRV-Cross writes a retry loop
	uint32_t              budget_var = 0; // Private uint: the invocation's loop budget (loops != 0)
	bool                  array_values = false; // whole arrays are copied: no native C arrays
	uint32_t              ray_limits = 0; // comparisons with the ray budget replaced
	std::vector<uint32_t> atomics64;      // results of 64-bit read-modify-writes
	std::string           error;
};

constexpr uint32_t BdaVar = 0xffffffffu;

struct ScanOptions {
	bool unchecked = false, vertex = false;
	bool fast_half = false, near_unchecked = false, constant_reads = false;
	uint32_t loop_budget = LoopBudgetGraphics;
	bool     mesh        = false; // SPIRV-Cross adds loops of its own (the output copies)
	bool     short_flush = false;
	uint32_t ray_nodes   = 0; // a lane's node tests, 0: as the recompiler has it
	// The storage buffers that stay writable while every other one is read as constant (null: off).
	const std::vector<uint32_t>* device_vars = nullptr;
};

ModuleScan ScanModule(std::span<const uint32_t> in, const ScanOptions& options) {
	const bool unchecked = options.unchecked, vertex = options.vertex;
	ModuleScan s;
	if (in.size() < 5 || in[0] != spv::MagicNumber) {
		s.error = "not SPIR-V";
		return s;
	}
	std::unordered_map<uint32_t, uint32_t> base;      // pointer/image value -> variable
	std::unordered_map<uint32_t, uint32_t> type_of;   // value -> type
	std::unordered_map<uint32_t, uint32_t> ptr_class; // pointer type -> storage class
	struct Def {
		uint32_t op = 0, a = 0, b = 0, c = 0;
	};
	std::unordered_map<uint32_t, Def>      defs;      // fast_half: the integer instructions
	struct Half {
		uint32_t bits = 0, special = 0; // the f32's bits; the bool that it is an infinity or a NaN
	};
	std::unordered_map<uint32_t, Half>     half_of;   // f16 bits value -> where it came from
	uint32_t half_max = 0, half_min = 0;              // float constants 65504, -65504
	std::unordered_map<uint32_t, uint32_t> bound_of;  // u32 value -> its largest possible value
	std::unordered_map<uint32_t, uint32_t> constants; // 32-bit constants
	std::vector<uint32_t>                  lengths;   // OpArrayLength results
	uint32_t float_type = 0, vec2_type = 0, glsl = 0, true_id = 0, bool_type = 0;
	std::vector<uint32_t>                  bary;        // BaryCoord input variables
	std::unordered_set<uint32_t>           uncontracted; // results decorated NoContraction
	std::unordered_map<uint32_t, uint32_t> twin_of; // StorageBuffer pointer type -> its constant twin
	std::unordered_map<uint32_t, uint32_t> tiny_of; // bool: the f32 with these bits is tiny -> the bits
	std::unordered_map<uint32_t, uint32_t> flushed; // a flushed f32 (bits or float) -> the bits before
	uint32_t entry = 0, function_id = 0, tiny = 0;  // tiny: the constant FLT_MIN
	std::vector<uint32_t>                  array_types, long_types;
	uint32_t                               uint_type = 0, u0 = 0, u1 = 0, lane_var = 0;
	uint32_t                               bound     = in[3];
	uint32_t                               big_id    = 0;
	// ray_nodes: the recompiler's count of node tests (a variable of the entry point), its values, and the new
	// limits of an invocation of one lane and of two (which counts for both).
	uint32_t                               ray_count = 0, ray_limit[2] = {};
	std::unordered_set<uint32_t>           ray_counts;
	// The functions with loops: each gets a use of the budget variable, so that SPIRV-Cross hands it
	// to them (a Private variable becomes a reference parameter in MSL).
	std::vector<bool> function_loops;
	for (size_t i = 5; i < in.size() && (in[i] >> 16u) != 0; i += in[i] >> 16u) {
		const auto op = static_cast<spv::Op>(in[i] & 0xffffu);
		if (op == spv::OpFunction) function_loops.push_back(false);
		if ((op == spv::OpAtomicCompareExchange || op == spv::OpAtomicCompareExchangeWeak) &&
		    !function_loops.empty()) {
			function_loops.back() = s.swaps = true;
		}
		if (op == spv::OpLoopMerge && !function_loops.empty()) {
			function_loops.back() = true;
			s.loops++;
		}
	}
	if (options.mesh) function_loops.assign(function_loops.size(), true);
	size_t function   = 0;     // functions seen
	bool   in_entry   = false; // in the first block of a function, at its variables
	bool   label_seen = false;
	s.words.reserve(in.size() + 64);
	s.words.insert(s.words.end(), in.begin(), in.begin() + 5);
	const auto root = [&](uint32_t id) {
		const auto f = base.find(id);
		return f == base.end() ? 0u : f->second;
	};
	const auto note = [](std::vector<uint32_t>& list, uint32_t id) {
		if (id != 0 && std::ranges::find(list, id) == list.end()) list.push_back(id);
	};
	const auto is_bda = [&](uint32_t ptr) {
		const auto t = type_of.find(ptr);
		if (t == type_of.end()) return false;
		const auto c = ptr_class.find(t->second);
		return c != ptr_class.end() && c->second == spv::StorageClassPhysicalStorageBuffer;
	};
	for (size_t i = 5; i < in.size();) {
		const uint32_t count = in[i] >> 16u;
		const auto     op    = static_cast<spv::Op>(in[i] & 0xffffu);
		if (count == 0 || i + count > in.size()) {
			s.error = "truncated SPIR-V";
			return s;
		}
		const uint32_t* w = &in[i];
		bool has_result = false, has_type = false;
		spv::HasResultAndType(op, &has_result, &has_type);
		if (has_result && has_type && count >= 3) {
			type_of[w[2]] = w[1];
			if (op != spv::OpConstantComposite && op != spv::OpConstantNull && op != spv::OpUndef &&
			    std::ranges::find(array_types, w[1]) != array_types.end()) {
				s.array_values = true;
			}
		}
		const auto emit = [&](std::initializer_list<uint32_t> words) {
			s.words.insert(s.words.end(), words);
		};
		const auto head = [](uint32_t n, spv::Op o) { return (n << 16u) | static_cast<uint32_t>(o); };
		if (in_entry && op == spv::OpLabel) {
			label_seen = true;
		} else if (in_entry && label_seen && op != spv::OpVariable && op != spv::OpLine &&
		           op != spv::OpNoLine) {
			in_entry = label_seen = false;
			if (s.budget_var != 0 && function_loops[function - 1]) {
				const uint32_t value = bound++;
				emit({head(4, spv::OpLoad), uint_type, value, s.budget_var});
				emit({head(3, spv::OpStore), s.budget_var, value});
			}
		}
		bool       keep       = true;
		const auto constant   = [&](uint32_t id, uint32_t value) {
			const auto f = constants.find(id);
			return f != constants.end() && f->second == value;
		};
		const auto def_is = [&](uint32_t id, spv::Op o, Def& out) {
			const auto f = defs.find(id);
			if (f == defs.end() || f->second.op != static_cast<uint32_t>(o)) return false;
			out = f->second;
			return true;
		};
		if (options.near_unchecked && has_result && count >= 4) {
			const auto limit = [&](uint32_t id, uint32_t& value) {
				const auto f = bound_of.find(id);
				if (f == bound_of.end()) return false;
				value = f->second;
				return true;
			};
			uint32_t a = 0, b = 0;
			switch (op) {
				case spv::OpBitFieldUExtract:
					if (const auto f = constants.find(w[5]); f != constants.end() && f->second < 32) {
						bound_of[w[2]] = (1u << f->second) - 1u;
					}
					break;
				case spv::OpBitwiseAnd: {
					const bool x = limit(w[3], a), y = limit(w[4], b);
					if (x || y) bound_of[w[2]] = x && y ? std::min(a, b) : (x ? a : b);
					break;
				}
				case spv::OpShiftRightLogical:
					if (const auto f = constants.find(w[4]); f != constants.end() && f->second < 32) {
						bound_of[w[2]] = (limit(w[3], a) ? a : 0xffffffffu) >> f->second;
					}
					break;
				case spv::OpIAdd:
				case spv::OpBitwiseOr:
					if (limit(w[3], a) && limit(w[4], b) && a < 0x10000000u && b < 0x10000000u) {
						bound_of[w[2]] = a + b;
					}
					break;
				case spv::OpShiftLeftLogical:
					if (const auto f = constants.find(w[4]); f != constants.end() && f->second < 16 &&
					                                         limit(w[3], a) && a < 0x8000u) {
						bound_of[w[2]] = a << f->second;
					}
					break;
				case spv::OpSelect:
					if (limit(w[4], a) && limit(w[5], b)) bound_of[w[2]] = std::max(a, b);
					break;
				case spv::OpCopyObject:
					if (limit(w[3], a)) bound_of[w[2]] = a;
					break;
				default: break;
			}
		}
		if (has_result && has_type && function_id != 0 && function_id == entry &&
		    uncontracted.contains(w[2])) {
			s.entry_exact = true;
		}
		if ((options.fast_half || options.short_flush) && has_result && has_type && count >= 5 &&
		    count <= 6) {
			switch (op) {
				case spv::OpBitwiseAnd:
				case spv::OpShiftRightLogical:
				case spv::OpShiftLeftLogical:
				case spv::OpUGreaterThanEqual:
				case spv::OpSelect:
					defs[w[2]] = {static_cast<uint32_t>(op), w[3], w[4], count > 5 ? w[5] : 0u};
					break;
				default: break;
			}
		}
		if (options.ray_nodes != 0) {
			if (op == spv::OpName && count == 6 &&
			    std::strncmp(reinterpret_cast<const char*>(w + 2), "bvh_node_count", 15) == 0) {
				ray_count = w[1];
			} else if (op == spv::OpLoad && ray_count != 0 && w[3] == ray_count) {
				ray_counts.insert(w[2]);
			} else if ((op == spv::OpULessThan || op == spv::OpUGreaterThan) && ray_counts.contains(w[3])) {
				const bool two = constant(w[4], RecompilerRayNodes * 2u);
				if (ray_limit[0] != 0 && (two || constant(w[4], RecompilerRayNodes))) {
					emit({w[0], w[1], w[2], w[3], ray_limit[two ? 1 : 0]});
					s.ray_limits++;
					keep = false;
				}
			}
		}
		switch (op) {
			case spv::OpBitcast:
				if (std::ranges::find(lengths, w[3]) != lengths.end()) lengths.push_back(w[2]);
				if (const auto f = flushed.find(w[3]); f != flushed.end()) flushed[w[2]] = f->second;
				break;
			case spv::OpEntryPoint:
				if (entry == 0) entry = w[2];
				break;
			case spv::OpFunctionParameter: {
				const auto c = ptr_class.find(w[1]);
				s.pointer_params |= c != ptr_class.end() && c->second == spv::StorageClassStorageBuffer;
				break;
			}
			case spv::OpSelect:
				if (const auto t = tiny_of.find(w[3]); t != tiny_of.end() && t->second == w[5]) {
					flushed[w[2]] = w[5];
				}
				break;
			case spv::OpTypeBool: bool_type = w[1]; break;
			case spv::OpConstantTrue: true_id = w[2]; break;
			case spv::OpConstant:
				if (count == 4) {
					constants[w[2]] = w[3];
					if (w[1] == uint_type) bound_of[w[2]] = w[3];
				}
				break;
			case spv::OpExtInstImport:
				if (count >= 4 && std::strncmp(reinterpret_cast<const char*>(w + 2), "GLSL.std.450", 12) == 0) {
					glsl = w[1];
				}
				break;
			case spv::OpTypeFloat:
				if (w[2] == 32) float_type = w[1];
				break;
			case spv::OpTypeVector:
				if (w[2] == float_type && w[3] == 2) vec2_type = w[1];
				break;
			case spv::OpULessThan:
				if (options.near_unchecked && true_id != 0 &&
				    std::ranges::find(lengths, w[4]) != lengths.end()) {
					if (const auto f = bound_of.find(w[3]); f != bound_of.end() && f->second < 0x4000u) {
						emit({head(4, spv::OpCopyObject), w[1], w[2], true_id});
						keep = false;
					}
				}
				// (bits & 0x7fffffff) < 0x00800000: the f32 is a denormal or zero.
				if (Def mag; keep && options.short_flush && tiny != 0 && glsl != 0 &&
				             constant(w[4], 0x00800000u) && def_is(w[3], spv::OpBitwiseAnd, mag) &&
				             constant(mag.b, 0x7fffffffu)) {
					const uint32_t f = bound++, a = bound++;
					emit({head(4, spv::OpBitcast), float_type, f, mag.a});
					emit({head(6, spv::OpExtInst), float_type, a, glsl, 4u /* FAbs */, f});
					emit({head(5, spv::OpFOrdLessThan), w[1], w[2], a, tiny});
					tiny_of[w[2]] = mag.a;
					keep          = false;
				}
				break;
			case spv::OpBitwiseOr:
				if (options.fast_half) {
					// A half: select(abs >= 0x7f800000, special, ...) | (bits >> 16 & 0x8000).
					Def sel, sign, shift, test, mag;
					for (uint32_t side = 0; side < 2; side++) {
						const uint32_t l = w[3 + side], r = w[4 - side];
						if (def_is(r, spv::OpBitwiseAnd, sign) && constant(sign.b, 0x8000u) &&
						    def_is(sign.a, spv::OpShiftRightLogical, shift) && constant(shift.b, 16u) &&
						    def_is(l, spv::OpSelect, sel) && def_is(sel.a, spv::OpUGreaterThanEqual, test) &&
						    constant(test.b, 0x7f800000u) && def_is(test.a, spv::OpBitwiseAnd, mag) &&
						    constant(mag.b, 0x7fffffffu) && mag.a == shift.a) {
							half_of[w[2]] = {shift.a, sel.a};
							break;
						}
						// Two of them: half | (half << 16).
						if (half_of.contains(l) && def_is(r, spv::OpShiftLeftLogical, shift) &&
						    constant(shift.b, 16u) && half_of.contains(shift.a) && glsl != 0 &&
						    float_type != 0 && vec2_type != 0) {
							// Toward zero never overflows: a finite value past the range is 65504
							// (nearest would make it an infinity); infinities and NaNs stay.
							const auto saturated = [&](const Half& h) {
								const uint32_t f = bound++, c = bound++, r = bound++;
								emit({head(4, spv::OpBitcast), float_type, f, h.bits});
								emit({head(8, spv::OpExtInst), float_type, c, glsl, 43u /* FClamp */, f,
								      half_min, half_max});
								emit({head(6, spv::OpSelect), float_type, r, h.special, f, c});
								return r;
							};
							const uint32_t x = saturated(half_of[l]);
							const uint32_t y = saturated(half_of[shift.a]), v = bound++;
							emit({head(5, spv::OpCompositeConstruct), vec2_type, v, x, y});
							emit({head(6, spv::OpExtInst), w[1], w[2], glsl, 58u /* PackHalf2x16 */, v});
							s.halves++;
							keep = false;
							break;
						}
					}
				}
				break;
			case spv::OpTypeInt:
				if (w[2] == 32 && w[3] == 0) uint_type = w[1];
				if (w[2] == 64) long_types.push_back(w[1]);
				break;
			case spv::OpTypePointer:
				ptr_class[w[1]] = w[2];
				if (options.device_vars != nullptr && w[2] == spv::StorageClassStorageBuffer) {
					const uint32_t twin = bound++;
					twin_of[w[1]]       = twin;
					emit({w[0], twin, spv::StorageClassUniform, w[3]});
				}
				if (options.constant_reads && w[2] == spv::StorageClassStorageBuffer) {
					emit({w[0], w[1], spv::StorageClassUniform, w[3]});
					keep = false;
				}
				break;
			case spv::OpTypeArray: array_types.push_back(w[1]); break;
			case spv::OpExtInst:
				// Barycentrics at the centroid / a sample: Metal has them at the pixel only.
				if (count >= 6 && w[4] >= 76u && w[4] <= 78u &&
				    std::ranges::find(bary, w[5]) != bary.end()) {
					emit({head(4, spv::OpLoad), w[1], w[2], w[5]});
					keep = false;
				}
				if (count == 6 && w[3] == glsl && w[4] == 29u /* Exp2 */) {
					if (const auto f = flushed.find(w[5]); f != flushed.end()) {
						const uint32_t x = bound++;
						emit({head(4, spv::OpBitcast), float_type, x, f->second});
						emit({w[0], w[1], w[2], w[3], w[4], x});
						keep = false;
					}
				}
				break;
			// Metal has no subgroups in vertex functions: each vertex is its own.
			case spv::OpGroupNonUniformBallot:
				if (vertex) {
					const uint32_t bit = bound++;
					emit({head(6, spv::OpSelect), uint_type, bit, w[4], u1, u0});
					emit({head(7, spv::OpCompositeConstruct), w[1], w[2], bit, u0, u0, u0});
					keep = false;
				}
				break;
			case spv::OpGroupNonUniformBallotFindLSB:
			case spv::OpGroupNonUniformBallotFindMSB:
				if (vertex) {
					emit({head(4, spv::OpCopyObject), w[1], w[2], u0});
					keep = false;
				}
				break;
			case spv::OpGroupNonUniformElect:
				if (vertex) {
					emit({head(5, spv::OpIEqual), w[1], w[2], u0, u0});
					keep = false;
				}
				break;
			case spv::OpGroupNonUniformIAdd:
			case spv::OpGroupNonUniformUMin:
			case spv::OpGroupNonUniformUMax:
			case spv::OpGroupNonUniformBitwiseAnd:
			case spv::OpGroupNonUniformBitwiseOr:
				if (vertex && w[4] == spv::GroupOperationReduce) {
					emit({head(4, spv::OpCopyObject), w[1], w[2], w[5]});
					keep = false;
				}
				break;
			case spv::OpGroupNonUniformBroadcastFirst:
			case spv::OpGroupNonUniformShuffle:
				if (vertex) {
					emit({head(4, spv::OpCopyObject), w[1], w[2], w[4]});
					keep = false;
				}
				break;
			case spv::OpDecorate:
				if (count == 4 && w[2] == spv::DecorationBinding) s.binding_of[w[1]] = w[3];
				if (count == 4 && w[2] == spv::DecorationDescriptorSet && w[3] == IR::BindlessDescriptorSet) {
					s.bindless_vars.push_back(w[1]);
				}
				if (count == 4 && w[2] == spv::DecorationBuiltIn &&
				    (w[3] == spv::BuiltInBaryCoordKHR || w[3] == spv::BuiltInBaryCoordNoPerspKHR)) {
					bary.push_back(w[1]);
				}
				if (count == 4 && w[2] == spv::DecorationBuiltIn &&
				    w[3] == spv::BuiltInSubgroupLocalInvocationId) {
					lane_var = w[1];
				}
				if (count == 3 && w[2] == spv::DecorationNoContraction) {
					keep    = false;
					s.exact = true;
					uncontracted.insert(w[1]);
				}
				break;
			case spv::OpVariable:
				base[w[2]] = w[2];
				if (w[3] == spv::StorageClassStorageBuffer) {
					s.storage_vars.push_back(w[2]);
					if (options.device_vars != nullptr && twin_of.contains(w[1]) &&
					    std::ranges::find(*options.device_vars, w[2]) == options.device_vars->end()) {
						emit({w[0], twin_of[w[1]], w[2], spv::StorageClassUniform});
						keep = false;
					}
					if (options.constant_reads) {
						emit({w[0], w[1], w[2], spv::StorageClassUniform});
						keep = false;
					}
				}
				break;
			case spv::OpAccessChain:
			case spv::OpInBoundsAccessChain:
			case spv::OpCopyObject:
			case spv::OpLoad:
				if (op == spv::OpLoad && vertex && w[3] == lane_var && lane_var != 0) {
					emit({head(4, spv::OpCopyObject), w[1], w[2], u0});
					keep = false;
				}
				if (const auto r = root(w[3]); r != 0) {
					base[w[2]] = r;
					if (const auto t = twin_of.find(w[1]);
					    t != twin_of.end() &&
					    std::ranges::find(s.storage_vars, r) != s.storage_vars.end() &&
					    std::ranges::find(*options.device_vars, r) == options.device_vars->end()) {
						emit({w[0], t->second});
						s.words.insert(s.words.end(), w + 2, w + count);
						keep = false;
					}
				}
				break;
			case spv::OpImageTexelPointer:
				if (const auto r = root(w[3]); r != 0) {
					base[w[2]] = r;
					note(s.image_read, r);
				}
				break;
			case spv::OpImageRead:
			case spv::OpImageSparseRead: note(s.image_read, root(w[3])); break;
			case spv::OpImageWrite: note(s.written_vars, root(w[1])); break;
			case spv::OpStore: note(s.written_vars, is_bda(w[1]) ? BdaVar : root(w[1])); break;
			case spv::OpAtomicStore:
				note(s.written_vars, is_bda(w[1]) ? BdaVar : root(w[1]));
				break;
			case spv::OpAtomicExchange:
			case spv::OpAtomicCompareExchange:
			case spv::OpAtomicIIncrement:
			case spv::OpAtomicIDecrement:
			case spv::OpAtomicIAdd:
			case spv::OpAtomicISub:
			case spv::OpAtomicSMin:
			case spv::OpAtomicUMin:
			case spv::OpAtomicSMax:
			case spv::OpAtomicUMax:
			case spv::OpAtomicAnd:
			case spv::OpAtomicOr:
			case spv::OpAtomicXor:
				note(s.written_vars, is_bda(w[3]) ? BdaVar : root(w[3]));
				if (std::ranges::find(long_types, w[1]) != long_types.end()) s.atomics64.push_back(w[2]);
				break;
			case spv::OpKill:
			case spv::OpTerminateInvocation:
			case spv::OpDemoteToHelperInvocation: s.has_discard = true; break;
			case spv::OpFunction:
				function++;
				function_id = w[2];
				in_entry    = true;
				if (tiny == 0 && float_type != 0 && options.short_flush) {
					tiny = bound++;
					emit({head(4, spv::OpConstant), float_type, tiny, 0x00800000u});
				}
				if ((s.loops != 0 || s.swaps || options.mesh) && s.budget_var == 0) {
					if (uint_type == 0) {
						uint_type = bound++;
						emit({head(4, spv::OpTypeInt), uint_type, 32u, 0u});
					}
					const uint32_t pointer = bound++, initial = bound++;
					s.budget_var = bound++;
					emit({head(4, spv::OpTypePointer), pointer, spv::StorageClassPrivate, uint_type});
					emit({head(4, spv::OpConstant), uint_type, initial, options.loop_budget});
					emit({head(5, spv::OpVariable), pointer, s.budget_var, spv::StorageClassPrivate,
					      initial});
				}
				if (ray_count != 0 && ray_limit[0] == 0 && uint_type != 0) {
					for (uint32_t lanes = 1; lanes <= 2; lanes++) {
						ray_limit[lanes - 1] = bound++;
						emit({head(4, spv::OpConstant), uint_type, ray_limit[lanes - 1], options.ray_nodes * lanes});
					}
				}
				if (big_id == 0 && uint_type != 0) {
					big_id = bound++;
					u0     = bound++;
					u1     = bound++;
					emit({head(4, spv::OpConstant), uint_type, big_id, 0x40000000u});
					emit({head(4, spv::OpConstant), uint_type, u0, 0u});
					emit({head(4, spv::OpConstant), uint_type, u1, 1u});
					if (true_id == 0 && bool_type != 0 && options.near_unchecked) {
						true_id = bound++;
						emit({head(3, spv::OpConstantTrue), bool_type, true_id});
					}
					if (float_type != 0 && options.fast_half) {
						half_max = bound++;
						half_min = bound++;
						emit({head(4, spv::OpConstant), float_type, half_max, 0x477fe000u});
						emit({head(4, spv::OpConstant), float_type, half_min, 0xc77fe000u});
					}
					if (vec2_type == 0 && float_type != 0 && options.fast_half) {
						vec2_type = bound++;
						emit({head(4, spv::OpTypeVector), vec2_type, float_type, 2u});
					}
				}
				break;
			case spv::OpArrayLength:
				s.has_array_length = true;
				lengths.push_back(w[2]);
				if (unchecked && big_id != 0) {
					// A dword index is a byte address >> 2: always below 2^30.
					emit({head(4, spv::OpCopyObject), w[1], w[2], big_id});
					keep = false;
				}
				break;
			default: break;
		}
		if (keep) s.words.insert(s.words.end(), w, w + count);
		i += count;
	}
	s.words[3] = bound;
	if (unchecked) s.has_array_length = false;
	return s;
}

spv::ExecutionModel Model(ShaderType stage) {
	switch (stage) {
		case ShaderType::Pixel: return spv::ExecutionModelFragment;
		case ShaderType::Compute: return spv::ExecutionModelGLCompute;
		case ShaderType::Mesh: return spv::ExecutionModelMeshEXT;
		default: return spv::ExecutionModelVertex;
	}
}

// The words of the largest loop of a module: from its header block to its merge block (blocks are in structured
// order; a nested loop is part of the one around it). 0: no loop. What one unit of a loop budget can cost.
uint32_t LoopBodyWords(std::span<const uint32_t> in) {
	std::unordered_map<uint32_t, size_t> merges; // merge block id -> word index of the loop's header
	size_t                               label = 5, widest = 0;
	for (size_t i = 5; i < in.size() && (in[i] >> 16u) != 0; i += in[i] >> 16u) {
		const auto op = static_cast<spv::Op>(in[i] & 0xffffu);
		if (op == spv::OpLabel) {
			label = i;
			if (const auto it = merges.find(in[i + 1]); it != merges.end()) {
				widest = std::max(widest, i - it->second);
				merges.erase(it);
			}
		} else if (op == spv::OpLoopMerge) {
			merges[in[i + 1]] = label;
		}
	}
	return static_cast<uint32_t>(std::min<size_t>(widest, 0xffffffffu));
}

// ShaderFlagSizedBudget: a loop budget whose worst case does not grow with the program. One unit costs at most the
// loop's words, so the iterations a thread may spend are SizedBudgetWords() / words, between SizedBudgetMin and `most`.
uint32_t SizedLoopBudget(uint32_t body_words, uint32_t most) {
	if (body_words == 0) return most;
	return std::clamp<uint32_t>(SizedBudgetWords() / body_words, SizedBudgetMin, most);
}

// ShaderFlagSwapCap: a retry loop of a compare-and-swap (SPIRV-Cross's do { ... } while (!compare_exchange(...) && ...))
// gets a count of its own, SwapRetries, per execution of the loop, instead of the thread's shared budget. A cap that
// is spent leaves the loop as a swap that lost to nobody, which is what a never-ending retry would not do either.
// Returns the loops changed.
uint32_t MslSwapCap(std::string& msl) {
	std::vector<std::string> lines;
	{
		std::stringstream in(msl);
		for (std::string l; std::getline(in, l);) lines.push_back(l);
	}
	const auto indent = [&](const std::string& l) { return l.find_first_not_of(' '); };
	const std::string check = "if (psm_budget == 0u) break;", spend = "psm_budget--;";
	uint32_t changed = 0;
	for (size_t i = 0; i + 3 < lines.size(); i++) {
		const auto n = indent(lines[i]);
		if (n == std::string::npos || lines[i].substr(n) != "do" || lines[i + 1].substr(std::min(lines[i + 1].size(), n)) != "{") continue;
		size_t close = 0;
		for (size_t j = i + 2; j < lines.size(); j++) {
			if (indent(lines[j]) == n && lines[j].compare(n, 8, "} while ") == 0) {
				close = j;
				break;
			}
		}
		if (close == 0 || lines[close].find("compare_exchange") == std::string::npos) continue;
		const auto m = n + 4;
		if (lines[i + 2].substr(std::min(lines[i + 2].size(), m)) != check || lines[i + 3].substr(std::min(lines[i + 3].size(), m)) != spend) continue;
		lines[i + 2] = std::string(m, ' ') + "if (psm_retry == 0u) break;";
		lines[i + 3] = std::string(m, ' ') + "psm_retry--;";
		lines[i]     = std::string(n, ' ') + "uint psm_retry = " + std::to_string(SwapRetries) + "u;\n" + lines[i];
		changed++;
	}
	if (changed == 0) return 0;
	msl.clear();
	for (const auto& l: lines) msl += l + "\n";
	return changed;
}

// ShaderFlagDispatchBudget: the program's loop budget is also at most the dispatch's (psm_dispatch_record.w, one
// constant, read once into the thread's budget). Returns false: no budget to cap.
bool MslDispatchBudget(std::string& msl) {
	const std::string head = "uint psm_budget = ";
	const auto        at   = msl.find(head);
	const auto        main = msl.find(" main0(");
	if (at == std::string::npos || main == std::string::npos || at < main) return false;
	const auto end = msl.find("u;", at);
	if (end == std::string::npos) return false;
	const std::string number = msl.substr(at + head.size(), end - at - head.size());
	if (number.empty() || number.find_first_not_of("0123456789") != std::string::npos) return false;
	msl.replace(at, end + 2 - at, head + "min(" + number + "u, psm_dispatch_record.w);");
	msl.insert(main + 7, "constant uint4& psm_dispatch_record [[buffer(" + std::to_string(DispatchBudgetBufferIndex) + ")]], ");
	return true;
}

// Spends the loop budget: the first statement of every loop SPIRV-Cross wrote leaves it once the
// budget is 0. Line based: the loop keyword starts a line and its "{" is the next line (the form
// SPIRV-Cross writes). Returns the loops found in `found`, those given a check in `capped`.
std::string CapLoops(const std::string& in, uint32_t& found, uint32_t& capped) {
	std::string out;
	out.reserve(in.size() + in.size() / 16);
	found = capped = 0;
	const std::string name(LoopBudgetName);
	bool              pending = false;
	size_t            pos     = 0;
	while (pos < in.size()) {
		auto end = in.find('\n', pos);
		if (end == std::string::npos) end = in.size();
		std::string_view line(in.data() + pos, end - pos);
		const auto       first = line.find_first_not_of(" \t");
		const auto       body  = first == std::string_view::npos ? std::string_view() : line.substr(first);
		out.append(line);
		out += "\n";
		pos = end + 1;
		if (pending && body == "{") {
			out.append(first + 4, ' ');
			out += "if (" + name + " == 0u) break;\n";
			out.append(first + 4, ' ');
			out += name + "--;\n";
			capped++;
		}
		// "while (x);" ends a do loop: not a statement of its own. SPIRV-Cross's own array copy
		// helpers count to a template parameter.
		pending = (body.starts_with("for (") || body.starts_with("while (") || body == "do") &&
		          !body.ends_with(";") && !body.starts_with("for (uint i = 0; i < ");
		found += pending ? 1 : 0;
	}
	return out;
}

// Moves the budget check CapLoops wrote at the top of a loop into the loop's own exit: the condition
// of a for/while, or the first "if (...) { break; }" of its body when every iteration reaches it. One
// exit instead of two. A loop without such an exit keeps the check at its top. Returns the loops moved.
uint32_t MergeLoopExits(std::string& msl) {
	std::vector<std::string_view> lines;
	for (size_t pos = 0; pos < msl.size();) {
		auto end = msl.find('\n', pos);
		if (end == std::string::npos) end = msl.size();
		lines.emplace_back(msl.data() + pos, end - pos);
		pos = end + 1;
	}
	const auto indent = [&](size_t i) { return lines[i].find_first_not_of(' '); };
	const auto body   = [&](size_t i) {
		const auto n = indent(i);
		return n == std::string_view::npos ? std::string_view() : lines[i].substr(n);
	};
	const std::string                       name(LoopBudgetName);
	const std::string                       check = "if (" + name + " == 0u) break;";
	std::unordered_map<size_t, std::string> changed;
	uint32_t                                moved = 0;
	for (size_t i = 2; i + 1 < lines.size(); i++) {
		if (body(i) != check || body(i + 1) != name + "--;" || body(i - 1) != "{") continue;
		const auto head = body(i - 2);
		const auto n    = indent(i);
		if (n < 4) continue;
		if (head.starts_with("while (") && head.ends_with(")")) {
			changed[i - 2] = std::string(n - 4, ' ') + "while (psm_more(" +
			                 std::string(head.substr(7, head.size() - 8)) + ", " + name + "))";
		} else if (head == "for (;;)") {
			size_t exit = 0;
			for (size_t j = i + 2; j + 3 < lines.size(); j++) {
				const auto b = body(j);
				if (b.empty()) continue;
				if (indent(j) < n || b == "continue;" || b == "do" || b.starts_with("for (") ||
				    b.starts_with("while (") || b.starts_with("switch (")) {
					break;
				}
				if (indent(j) == n && b.starts_with("if (") && b.ends_with(")") && body(j + 1) == "{" &&
				    body(j + 2) == "break;" && indent(j + 2) == n + 4 && body(j + 3) == "}") {
					exit = j;
					break;
				}
			}
			if (exit == 0) continue;
			const auto b  = body(exit);
			changed[exit] = std::string(n, ' ') + "if (psm_last(" + std::string(b.substr(4, b.size() - 5)) +
			                ", " + name + "))";
		} else if (head.starts_with("for (") && head.ends_with(")")) {
			size_t at[2] = {}, found = 0;
			int    depth = 0;
			for (size_t k = 5; k + 1 < head.size(); k++) {
				if (head[k] == '(' || head[k] == '{' || head[k] == '[') depth++;
				if (head[k] == ')' || head[k] == '}' || head[k] == ']') depth--;
				if (head[k] == ';' && depth == 0) {
					if (found < 2) at[found] = k;
					found++;
				}
			}
			if (found != 2) continue;
			auto condition = head.substr(at[0] + 1, at[1] - at[0] - 1);
			while (condition.starts_with(" ")) condition.remove_prefix(1);
			if (condition.empty()) continue;
			changed[i - 2] = std::string(n - 4, ' ') + std::string(head.substr(0, at[0] + 1)) +
			                 " psm_more(" + std::string(condition) + ", " + name + ")" +
			                 std::string(head.substr(at[1]));
		} else {
			continue;
		}
		changed[i]     = std::string();
		changed[i + 1] = std::string();
		moved++;
	}
	const std::string use = "using namespace metal;\n";
	if (moved == 0 || msl.find(use) == std::string::npos) return 0;
	std::string out;
	out.reserve(msl.size() + 1024);
	for (size_t i = 0; i < lines.size(); i++) {
		const auto c = changed.find(i);
		if (c != changed.end() && c->second.empty()) continue;
		out += c != changed.end() ? std::string_view(c->second) : lines[i];
		out += "\n";
	}
	out.insert(out.find(use) + use.size(),
	           "static inline __attribute__((always_inline)) bool psm_last(bool leave, thread uint& budget)\n"
	           "{\n    if (leave || budget == 0u) return true;\n    budget--;\n    return false;\n}\n"
	           "static inline __attribute__((always_inline)) bool psm_more(bool go, thread uint& budget)\n"
	           "{\n    if (!go || budget == 0u) return false;\n    budget--;\n    return true;\n}\n");
	msl = std::move(out);
	return moved;
}

// Whether a result of `ids` is read by anything but a phi nobody reads.
bool AnyRead(std::span<const uint32_t> words, const std::vector<uint32_t>& ids) {
	std::unordered_set<uint32_t>                            watched(ids.begin(), ids.end());
	std::vector<std::pair<uint32_t, std::vector<uint32_t>>> phis; // result, operands
	std::unordered_set<uint32_t>                            read;
	for (size_t i = 5; i < words.size() && (words[i] >> 16u) != 0; i += words[i] >> 16u) {
		const uint32_t count = words[i] >> 16u;
		if (i + count > words.size()) break;
		const auto op = static_cast<spv::Op>(words[i] & 0xffffu);
		if (op == spv::OpPhi) {
			auto& phi = phis.emplace_back(words[i + 2], std::vector<uint32_t> {});
			for (uint32_t k = 3; k + 1 < count; k += 2) phi.second.push_back(words[i + k]);
			continue;
		}
		bool has_result = false, has_type = false;
		spv::HasResultAndType(op, &has_result, &has_type);
		switch (op) { // no operands that are values
			case spv::OpName:
			case spv::OpMemberName:
			case spv::OpString:
			case spv::OpLine:
			case spv::OpSource:
			case spv::OpExtension:
			case spv::OpExtInstImport:
			case spv::OpCapability:
			case spv::OpConstant:
			case spv::OpDecorate:
			case spv::OpMemberDecorate:
			case spv::OpExecutionMode:
			case spv::OpEntryPoint: continue;
			default: break;
		}
		for (uint32_t k = 1 + (has_result ? 1u : 0u) + (has_type ? 1u : 0u); k < count; k++) {
			read.insert(words[i + k]);
		}
	}
	for (bool more = true; more;) { // a phi that is read reads its operands
		more = false;
		for (auto& [result, operands]: phis) {
			if (operands.empty() || !read.contains(result)) continue;
			read.insert(operands.begin(), operands.end());
			operands.clear();
			more = true;
		}
	}
	return std::ranges::any_of(watched, [&](uint32_t id) { return read.contains(id); });
}

// The first line of a text with wave operations that are statements of their own (ShaderFlagWaveAll).
constexpr char WaveMark[] = "// wave operations in all lanes\n";

// What a lane gets from it depends on the lanes that run it with it.
bool IsWaveOperation(spv::Op op) {
	const auto code = static_cast<uint32_t>(op);
	return (code >= spv::OpGroupNonUniformElect && code <= spv::OpGroupNonUniformQuadSwap) ||
	       (code >= spv::OpSubgroupBallotKHR && code <= spv::OpSubgroupReadInvocationKHR) ||
	       code == spv::OpGroupNonUniformQuadAllKHR || code == spv::OpGroupNonUniformQuadAnyKHR;
}

// SPIRV-Cross's MSL plus the 64-bit atomics, which it refuses and Metal has in one form (Apple9):
// an unsigned minimum or maximum that returns nothing, on a buffer or on a texture2d<ulong> (an
// RG32Uint texture with MTLTextureUsageShaderAtomic). A constant or/xor/and that leaves one half of
// the value alone is exact as one 32-bit atomic. Any other form is refused (SpirvToMsl has already
// refused the modules that read a result).
class MslCompiler final : public spirv_cross::CompilerMSL {
public:
	explicit MslCompiler(std::vector<uint32_t> words, bool wave_all): CompilerMSL(std::move(words)), m_wave_all(wave_all) {}

	std::string refused;
	bool        waves = false; // wave operations were made statements of their own

protected:
	void emit_instruction(const spirv_cross::Instruction& instruction) override {
		const auto* ops  = stream(instruction);
		const auto  op   = static_cast<spv::Op>(instruction.op);
		const char* name = nullptr;
		// A wave operation is a statement of its own. As part of the one expression that uses it, it would be behind an
		// && or in a ?:, where Metal runs it only in the lanes for which the condition holds: the first lanes of each
		// row, which have no lane to add, were then missing from the ballot that the others look them up in, and a
		// prefix sum left them out.
		if (m_wave_all && IsWaveOperation(op)) {
			waves = true;
			forced_temporaries.insert(ops[1]);
		}
		switch (op) {
			case spv::OpAtomicUMax: name = "atomic_max"; break;
			case spv::OpAtomicUMin: name = "atomic_min"; break;
			case spv::OpAtomicOr: name = "atomic_fetch_or"; break;
			case spv::OpAtomicXor: name = "atomic_fetch_xor"; break;
			case spv::OpAtomicAnd: name = "atomic_fetch_and"; break;
			case spv::OpAtomicExchange:
			case spv::OpAtomicCompareExchange:
			case spv::OpAtomicIIncrement:
			case spv::OpAtomicIDecrement:
			case spv::OpAtomicIAdd:
			case spv::OpAtomicISub:
			case spv::OpAtomicSMin:
			case spv::OpAtomicSMax: name = ""; break;
			case spv::OpUConvert:
				if (expression_type(ops[2]).width == 32) m_widened[ops[1]] = ops[2];
				break;
			default: break;
		}
		if (name == nullptr || get<spirv_cross::SPIRType>(ops[0]).width != 64) {
			CompilerMSL::emit_instruction(instruction);
			return;
		}
		Atomic64(op, name, ops);
	}

private:
	void Atomic64(spv::Op op, const char* name, const uint32_t* ops) {
		const uint32_t type = ops[0], result = ops[1], pointer = ops[2];
		const auto     refuse = [&](const char* what) {
			refused = std::string("64-bit atomic ") + what + " (op " +
			          std::to_string(static_cast<uint32_t>(op)) + ")";
			emit_op(type, result, "0ul", true);
		};
		const bool min_max = op == spv::OpAtomicUMax || op == spv::OpAtomicUMin;
		const auto& space  = expression_type(pointer);
		if (*name == '\0') return refuse("Metal has not");
		if (space.storage == spv::StorageClassWorkgroup) return refuse("on threadgroup memory");
		flush_all_atomic_capable_variables();
		if (space.storage == spv::StorageClassImage) {
			if (!min_max) return refuse("on an image");
			check_atomic_image(pointer); // (the image is read and written)
			// SPIRV-Cross's pointer to a texel: "image@coordinates".
			const auto text = to_expression(pointer);
			const auto at   = text.find('@');
			const auto* var = maybe_get_backing_variable(pointer);
			if (is_forcing_recompilation()) { // (a pass whose text is thrown away: no expressions)
				emit_op(type, result, "0ul", true);
				return;
			}
			if (at == std::string::npos || var == nullptr) return refuse("on an unknown image");
			const auto& image = get<spirv_cross::SPIRType>(var->basetype).image;
			auto        coord = text.substr(at + 1);
			if (image.dim != spv::Dim2D) return refuse("on an image that is not 2D");
			if (image.arrayed) coord = "(" + coord + ").xy, (" + coord + ").z";
			statement(text.substr(0, at), ".", name, "(", coord, ", ulong4(", to_expression(ops[5]),
			          "));");
		} else if (min_max) {
			statement(name, "_explicit((device atomic_ulong*)", to_enclosed_pointer_expression(pointer),
			          ", ", to_expression(ops[5]), ", memory_order_relaxed);");
		} else {
			const auto  widened  = m_widened.find(ops[5]);
			const auto* constant = maybe_get<spirv_cross::SPIRConstant>(ops[5]);
			if (widened != m_widened.end() && op != spv::OpAtomicAnd) { // the upper half is 0
				statement(name, "_explicit((device atomic_uint*)", to_enclosed_pointer_expression(pointer),
				          ", uint(", to_expression(widened->second), "), memory_order_relaxed);");
				emit_op(type, result, "0ul", true);
				register_write(pointer);
				return;
			}
			if (constant == nullptr) return refuse("bitwise, of a variable");
			const uint64_t value   = constant->scalar_u64();
			const auto     low     = static_cast<uint32_t>(value);
			const auto     high    = static_cast<uint32_t>(value >> 32u);
			const uint32_t neutral = op == spv::OpAtomicAnd ? 0xffffffffu : 0u;
			if (low != neutral && high != neutral) return refuse("bitwise, of both halves");
			const bool upper = low == neutral;
			statement(name, "_explicit((device atomic_uint*)", to_enclosed_pointer_expression(pointer),
			          upper ? " + 1, " : ", ", std::to_string(upper ? high : low),
			          "u, memory_order_relaxed);");
		}
		emit_op(type, result, "0ul", true);
		register_write(pointer);
	}

	std::unordered_map<uint32_t, uint32_t> m_widened; // 64-bit value -> the 32-bit one it extends
	bool                                   m_wave_all = false;
};

bool WordChar(char c) {
	return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
}

uint32_t ArrayCount(const spirv_cross::SPIRType& type) {
	if (type.array.empty()) return 1;
	return type.array_size_literal.back() ? std::max<uint32_t>(type.array.back(), 1u) : 1u;
}

OutputType Component(const spirv_cross::SPIRType& type) {
	switch (type.basetype) {
		case spirv_cross::SPIRType::Int: return OutputType::Sint;
		case spirv_cross::SPIRType::UInt: return OutputType::Uint;
		default: return OutputType::Float;
	}
}

} // namespace

void SetGraphicsLoopBudget(uint32_t iterations) {
	g_graphics_budget.store(iterations != 0 ? iterations : LoopBudgetGraphics,
	                        std::memory_order_relaxed);
}

void SetRayNodeLimit(uint32_t nodes) {
	g_ray_nodes.store(nodes, std::memory_order_relaxed);
}

uint32_t RayNodeLimit() {
	return g_ray_nodes.load(std::memory_order_relaxed);
}

namespace {
// NPS5_PSM_FEEDBACK_EARLY: how many pixel texts were converted with each verdict; one line every 256 texts and at the 16th.
std::atomic<uint32_t> g_feedback_early[static_cast<uint32_t>(FeedbackEarly::Verdict::Count)] {};
void NoteFeedbackEarly(FeedbackEarly::Verdict v) {
	g_feedback_early[static_cast<uint32_t>(v)].fetch_add(1, std::memory_order_relaxed);
	uint32_t total = 0;
	for (const auto& c: g_feedback_early) total += c.load(std::memory_order_relaxed);
	if (total != 16 && total % 256 != 0) return;
	std::string line;
	for (uint32_t i = 0; i < static_cast<uint32_t>(FeedbackEarly::Verdict::Count); i++) {
		const auto n = g_feedback_early[i].load(std::memory_order_relaxed);
		if (n != 0) line += std::string(" ") + FeedbackEarly::Name(static_cast<FeedbackEarly::Verdict>(i)) + " " + std::to_string(n);
	}
	std::fprintf(stderr, "[psm] feedback early: %u pixel texts:%s\n", total, line.c_str());
}
} // namespace

// NPS5_PSM_FEEDBACK_DROP: texts seen / texts changed; one line at the 16th text and every 256.
static std::atomic<uint32_t> g_feedback_drop[2] {};
static std::atomic<uint32_t> g_feedback_drop_verdict[static_cast<uint32_t>(FeedbackEarly::Verdict::Count)] {};
static void NoteFeedbackDrop(const FeedbackEarly::Drop& d) {
	g_feedback_drop[d.dropped ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
	if (!d.dropped) g_feedback_drop_verdict[static_cast<uint32_t>(d.verdict)].fetch_add(1, std::memory_order_relaxed);
	const auto total = g_feedback_drop[0].load(std::memory_order_relaxed) + g_feedback_drop[1].load(std::memory_order_relaxed);
	if (total != 16 && total % 256 != 0) return;
	std::string line;
	for (uint32_t i = 0; i < static_cast<uint32_t>(FeedbackEarly::Verdict::Count); i++) {
		const auto n = g_feedback_drop_verdict[i].load(std::memory_order_relaxed);
		if (n != 0) line += std::string(" ") + FeedbackEarly::Name(static_cast<FeedbackEarly::Verdict>(i)) + " " + std::to_string(n);
	}
	std::fprintf(stderr, "[psm] feedback drop: %u pixel texts: dropped %u, kept%s\n", total,
	             g_feedback_drop[1].load(std::memory_order_relaxed), line.empty() ? " 0" : line.c_str());
}

uint32_t FeedbackEarlyCount(FeedbackEarly::Verdict v) {
	return g_feedback_early[static_cast<uint32_t>(v)].load(std::memory_order_relaxed);
}

// NPS5_PSM_FEEDBACK_EARLY=2: kill-form texts seen / changed; one line at the 16th text and every 256.
static std::atomic<uint32_t> g_kill_early[2] {};
static void NoteKillEarly(bool added, FeedbackEarly::Verdict v) {
	g_kill_early[added ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
	const auto total = g_kill_early[0].load(std::memory_order_relaxed) + g_kill_early[1].load(std::memory_order_relaxed);
	if (total != 16 && total % 256 != 0) return;
	std::fprintf(stderr, "[psm] feedback early kill form: %u pixel variants, early tests added to %u (last kept: %s)\n", total,
	             g_kill_early[1].load(std::memory_order_relaxed), added ? "-" : FeedbackEarly::Name(v));
}

uint32_t KillEarlyCount(bool added) {
	return g_kill_early[added ? 1 : 0].load(std::memory_order_relaxed);
}

uint32_t FeedbackDropCount(bool dropped) {
	return g_feedback_drop[dropped ? 1 : 0].load(std::memory_order_relaxed);
}

MslResult SpirvToMsl(std::span<const uint32_t> spirv, ShaderType stage, uint32_t flags,
                     uint32_t missing_inputs) {
	MslResult  result;
	const auto model = Model(stage);
	ScanOptions scan_options;
	scan_options.unchecked = (flags & ShaderFlagUnchecked) != 0;
	scan_options.vertex    = model == spv::ExecutionModelVertex;
	scan_options.mesh        = stage == ShaderType::Mesh;
	scan_options.loop_budget = stage == ShaderType::Compute || stage == ShaderType::Mesh
	                               ? LoopBudgetCompute
	                               : g_graphics_budget.load(std::memory_order_relaxed);
	if ((flags & ShaderFlagSizedBudget) != 0 && stage == ShaderType::Compute) {
		scan_options.loop_budget = SizedLoopBudget(LoopBodyWords(spirv), scan_options.loop_budget);
	}
	scan_options.fast_half   = (flags & ShaderFlagFastHalf) != 0;
	scan_options.short_flush = (flags & ShaderFlagShortFlush) != 0;
	scan_options.ray_nodes   = (flags & ShaderFlagRayLimit) != 0 ? RayNodeLimit() : 0;
	std::vector<uint32_t> device_vars;
	bool                  constant_pointers = false; // guest memory is not written: pointers read it as constant
	if ((flags & (ShaderFlagNearUnchecked | ShaderFlagConstantReads | ShaderFlagConstantSplit)) != 0) {
		const auto first  = ScanModule(spirv, scan_options);
		// memory_writes: to anything that can be guest memory (the GDS is a buffer of its own).
		bool       writes = false, guest_writes = false, memory_writes = false;
		for (const auto var: first.written_vars) {
			const bool storage =
			    std::ranges::find(first.storage_vars, var) != first.storage_vars.end();
			const auto binding = first.binding_of.find(var);
			const auto kind    = binding == first.binding_of.end()
			                         ? Kind::Buffers
			                         : static_cast<Kind>(binding->second % KindCount);
			writes |= var == BdaVar || storage;
			const bool guest = var == BdaVar ||
			                   (storage && kind != Kind::MipStats && kind != Kind::FaultBuffer &&
			                    std::ranges::find(first.bindless_vars, var) == first.bindless_vars.end());
			guest_writes |= guest;
			memory_writes |= guest && (var == BdaVar || kind != Kind::Gds);
		}
		scan_options.near_unchecked =
		    ((flags & ShaderFlagConstantSplit) != 0 ? !memory_writes : !guest_writes) &&
		    (flags & ShaderFlagNearUnchecked) != 0;
		scan_options.constant_reads = !writes && (flags & ShaderFlagConstantReads) != 0;
		if ((flags & ShaderFlagConstantSplit) != 0 && !memory_writes && stage != ShaderType::Mesh) {
			constant_pointers = true;
			if (!scan_options.constant_reads && !first.pointer_params && first.bindless_vars.empty()) {
				device_vars              = first.written_vars;
				scan_options.device_vars = &device_vars;
			}
		}
	}
	auto scan = ScanModule(spirv, scan_options);
	if (!scan.error.empty()) {
		result.error = scan.error;
		return result;
	}
	if (!scan.atomics64.empty() && AnyRead(spirv, scan.atomics64)) {
		result.error = "64-bit atomic whose result is read";
		return result;
	}
	if ((flags & ShaderFlagFeedbackDrop) != 0 && stage == ShaderType::Pixel) {
		// NPS5_PSM_FEEDBACK_DROP (psm_feedback_early.h): no feedback stores in pixel programs (heaps resolved whole instead).
		NoteFeedbackDrop(FeedbackEarly::DropFeedback(scan.words, IR::BindlessDescriptorSet, IR::BindlessFeedback));
	}
	if ((flags & ShaderFlagFeedbackEarly) != 0 && stage == ShaderType::Pixel) {
		// NPS5_PSM_FEEDBACK_EARLY (psm_feedback_early.h): early tests where the bindless feedback is the only write.
		const auto check = FeedbackEarly::Check(scan.words, IR::BindlessDescriptorSet, IR::BindlessFeedback);
		bool       added = check.verdict == FeedbackEarly::Verdict::Early && FeedbackEarly::AddEarlyTests(scan.words, check.entry);
		NoteFeedbackEarly(added ? FeedbackEarly::Verdict::Early
		                        : (check.verdict == FeedbackEarly::Verdict::Early ? FeedbackEarly::Verdict::Malformed : check.verdict));
	}
	if ((flags & ShaderFlagKillEarly) != 0 && stage == ShaderType::Pixel) {
		// NPS5_PSM_FEEDBACK_EARLY=2 (psm_feedback_early.h KillEarlyOk): the per-draw variant of a program with a discard, for draws
		// that write neither depth nor stencil. Anything else is left as it is (the variant then has the plain text).
		const auto check = FeedbackEarly::Check(scan.words, IR::BindlessDescriptorSet, IR::BindlessFeedback);
		const bool added = FeedbackEarly::KillEarlyOk(check) && FeedbackEarly::AddEarlyTests(scan.words, check.entry);
		NoteKillEarly(added, check.verdict);
	}
	try {
		MslCompiler compiler(std::move(scan.words), (flags & ShaderFlagWaveAll) != 0);

		auto common                   = compiler.get_common_options();
		common.vertex.fixup_clipspace = (flags & ShaderFlagFixupClipSpace) != 0;
		common.vertex.flip_vert_y     = (flags & ShaderFlagFlipY) != 0;
		compiler.set_common_options(common);

		auto options     = compiler.get_msl_options();
		options.platform = spirv_cross::CompilerMSL::Options::macOS;
		options.set_msl_version(3, 2);
		options.argument_buffers      = true;
		options.argument_buffers_tier = spirv_cross::CompilerMSL::Options::ArgumentBuffersTier::Tier2;
		options.force_active_argument_buffer_resources = true;
		options.force_native_arrays                    = !scan.array_values;
		options.enable_clip_distance_user_varying      = false;
		options.fixed_subgroup_size = model == spv::ExecutionModelVertex ? 0 : 32;
		options.buffer_size_buffer_index               = 3;
		options.swizzle_buffer_index                   = 4;
		options.indirect_params_buffer_index           = 5;
		compiler.set_msl_options(options);

		auto&      refl      = result.refl;
		const auto resources = compiler.get_shader_resources();
		refl.stage           = stage;

		struct Item {
			uint32_t  set = 0, binding = 0, count = 0, id = 0;
			SlotClass cls = SlotClass::Buffer;
			spirv_cross::SPIRType::BaseType base = spirv_cross::SPIRType::Struct;
		};
		std::vector<Item> items;
		const auto add = [&](const auto& list, SlotClass cls, spirv_cross::SPIRType::BaseType base) {
			for (const auto& r: list) {
				Item item;
				item.set     = compiler.get_decoration(r.id, spv::DecorationDescriptorSet);
				item.binding = compiler.get_decoration(r.id, spv::DecorationBinding);
				item.count   = ArrayCount(compiler.get_type(r.type_id));
				item.id      = r.id;
				item.cls     = cls;
				item.base    = base;
				items.push_back(item);
			}
		};
		add(resources.storage_buffers, SlotClass::Buffer, spirv_cross::SPIRType::Struct);
		add(resources.uniform_buffers, SlotClass::Buffer, spirv_cross::SPIRType::Struct);
		add(resources.separate_images, SlotClass::Texture, spirv_cross::SPIRType::Image);
		add(resources.storage_images, SlotClass::StorageTexture, spirv_cross::SPIRType::Image);
		add(resources.separate_samplers, SlotClass::Sampler, spirv_cross::SPIRType::Sampler);
		std::ranges::stable_sort(items, {}, [](const Item& i) {
			return (uint64_t {i.set} << 32u) | i.binding;
		});

		uint32_t slot = 0;
		std::map<uint32_t, uint32_t> slot_of; // set 0 binding -> first slot
		for (const auto& item: items) {
			if (item.set == IR::BindlessDescriptorSet && item.binding <= IR::BindlessRuntimeRequests &&
			    item.binding != IR::BindlessSamplers) {
				// Bindless images: outside the argument buffer, each binding a buffer of its own
				// (an image array is a buffer of resource ids).
				if (!refl.uses_bindless) compiler.add_discrete_descriptor_set(item.set);
				refl.uses_bindless = true;
				spirv_cross::MSLResourceBinding b;
				b.stage      = model;
				b.basetype   = item.base;
				b.desc_set   = item.set;
				b.binding    = item.binding;
				b.count      = item.cls == SlotClass::Buffer ? 1 : 0; // 0: a runtime array
				b.msl_buffer = b.msl_texture = b.msl_sampler = BindlessBufferIndex + item.binding;
				compiler.add_msl_resource_binding(b);
				continue;
			}
			if (item.set != 0) {
				result.error = "descriptor set " + std::to_string(item.set) + " binding " +
				               std::to_string(item.binding);
				return result;
			}
			const auto kind  = static_cast<Kind>(item.binding % KindCount);
			const bool alias = slot_of.contains(item.binding); // buffers_u8 ... of `buffers`
			if (!alias) {
				slot_of[item.binding] = slot;
				refl.bindings.push_back({kind, item.cls, static_cast<uint16_t>(slot),
				                         static_cast<uint16_t>(item.count)});
				spirv_cross::MSLResourceBinding b;
				b.stage       = model;
				b.basetype    = item.base;
				b.desc_set    = 0;
				b.binding     = item.binding;
				b.count       = item.count;
				b.msl_buffer  = slot;
				b.msl_texture = slot;
				b.msl_sampler = slot;
				compiler.add_msl_resource_binding(b);
				slot += item.count;
			}
			if (item.cls == SlotClass::StorageTexture &&
			    std::ranges::find(scan.image_read, item.id) == scan.image_read.end()) {
				compiler.set_decoration(item.id, spv::DecorationNonReadable);
			}
			if (std::ranges::find(scan.written_vars, item.id) != scan.written_vars.end() &&
			    kind != Kind::MipStats && kind != Kind::FaultBuffer) {
				refl.writes_memory = true;
			}
			if (kind == Kind::BdaPagetable) refl.uses_bda = true;
		}
		if (std::ranges::find(scan.written_vars, BdaVar) != scan.written_vars.end()) {
			refl.writes_memory = true;
		}
		if (scan.has_array_length) {
			refl.sizes_slot = static_cast<int16_t>(slot);
			spirv_cross::MSLResourceBinding b;
			b.stage      = model;
			b.basetype   = spirv_cross::SPIRType::UInt;
			b.desc_set   = 0;
			b.binding    = spirv_cross::kBufferSizeBufferBinding;
			b.count      = 1;
			b.msl_buffer = slot;
			compiler.add_msl_resource_binding(b);
			slot++;
		}
		refl.slot_count = static_cast<uint16_t>(slot);
		{
			spirv_cross::MSLResourceBinding b;
			b.stage      = model;
			b.basetype   = spirv_cross::SPIRType::Struct;
			b.desc_set   = 0;
			b.binding    = spirv_cross::kArgumentBufferBinding;
			b.count      = 1;
			b.msl_buffer = ArgsBufferIndex;
			compiler.add_msl_resource_binding(b);
			b.desc_set   = spirv_cross::kPushConstDescSet;
			b.binding    = spirv_cross::kPushConstBinding;
			b.msl_buffer = PushBufferIndex;
			compiler.add_msl_resource_binding(b);
		}
		refl.uses_push   = !resources.push_constant_buffers.empty();
		refl.has_discard = scan.has_discard;

		const auto& entry = compiler.get_entry_points_and_stages().front();
		const auto& modes = compiler.get_execution_mode_bitset();
		refl.early_tests  = modes.get(spv::ExecutionModeEarlyFragmentTests);
		refl.writes_depth = modes.get(spv::ExecutionModeDepthReplacing);
		if (stage == ShaderType::Compute || stage == ShaderType::Mesh) {
			for (uint32_t i = 0; i < 3; i++) {
				refl.workgroup[i] =
				    std::max(compiler.get_execution_mode_argument(spv::ExecutionModeLocalSize, i), 1u);
			}
		}
		if (stage == ShaderType::Mesh) {
			refl.mesh_vertices = compiler.get_execution_mode_argument(spv::ExecutionModeOutputVertices);
			refl.mesh_primitives =
			    compiler.get_execution_mode_argument(spv::ExecutionModeOutputPrimitivesEXT);
		}
		if (model == spv::ExecutionModelVertex || model == spv::ExecutionModelMeshEXT) {
			for (const auto& out: resources.stage_outputs) {
				const auto location = compiler.get_decoration(out.id, spv::DecorationLocation);
				if (location < 32) refl.output_locations |= 1u << location;
			}
		}
		if (model == spv::ExecutionModelVertex) {
			for (const auto& in: resources.stage_inputs) {
				const auto location = compiler.get_decoration(in.id, spv::DecorationLocation);
				if (location < 32) {
					refl.attributes |= 1u << location;
					refl.attribute_type[location] = Component(compiler.get_type(in.base_type_id));
				}
			}
		}
		if (stage == ShaderType::Pixel) {
			for (const auto& in: resources.stage_inputs) {
				const auto location = compiler.get_decoration(in.id, spv::DecorationLocation);
				if (location < 32) refl.input_locations |= 1u << location;
			}
			for (const auto& out: resources.stage_outputs) {
				const auto location = compiler.get_decoration(out.id, spv::DecorationLocation);
				if (location < 8) {
					refl.color_type[location] = Component(compiler.get_type(out.base_type_id));
				}
				if (compiler.has_decoration(out.id, spv::DecorationIndex) &&
				    compiler.get_decoration(out.id, spv::DecorationIndex) == 1) {
					refl.dual_source = true;
				}
			}
		}

		compiler.rename_entry_point(entry.name, "main0", entry.execution_model);
		if (scan.budget_var != 0) compiler.set_name(scan.budget_var, LoopBudgetName);
		uint32_t    found = 0, capped = 0;
		std::string msl = CapLoops(compiler.compile(), found, capped);
		if (!compiler.refused.empty()) {
			result.error = compiler.refused;
			return result;
		}
		if (found != capped || found < scan.loops || (found != 0 && scan.budget_var == 0)) {
			// Never run a loop the budget does not reach.
			result.error = "loop budget: " + std::to_string(capped) + " of " + std::to_string(found) +
			               " loops (" + std::to_string(scan.loops) + " in the SPIR-V)";
			return result;
		}
		if (model == spv::ExecutionModelVertex) { // (pixel and compute shaders gain nothing)
			if ((flags & ShaderFlagVectorReads) != 0) MslVectorReads(msl);
			if ((flags & ShaderFlagSelectReads) != 0) MslSelectReads(msl);
		}
		if (stage == ShaderType::Compute && (flags & ShaderFlagVectorRows) != 0) (void)MslVectorRows(msl);
		if ((flags & ShaderFlagSwapCap) != 0) MslSwapCap(msl);
		// (NPS5_PSM_PAGE_GROUPS=verify: only where the loop count's slot is there to say what it found.)
		const bool counted     = (flags & ShaderFlagLoopCount) != 0 && (flags & ShaderFlagLoopReset) == 0 && stage == ShaderType::Compute && scan.budget_var != 0;
		const bool page_verify = (flags & ShaderFlagPageVerify) != 0;
		const bool page_strict = (flags & ShaderFlagPageStrict) != 0; // (=strict: exactly the reads verify compares, nothing else)
		if ((flags & ShaderFlagPageGroups) != 0 && ((!page_verify && !page_strict) || counted)) MslGroupPages(msl, page_verify, page_strict);
		if ((flags & ShaderFlagSegmentPtr) != 0 && refl.uses_bda) MslSegmentPointers(msl, SegmentPointerCount);
		if ((flags & ShaderFlagLoopReset) != 0) MslResetLoopBudget(msl, scan_options.loop_budget);
		if ((flags & ShaderFlagLoopExit) != 0) MergeLoopExits(msl);
		if ((flags & ShaderFlagDispatchBudget) != 0 && (flags & ShaderFlagLoopReset) == 0 && stage == ShaderType::Compute &&
		    scan.budget_var != 0 && MslDispatchBudget(msl)) {
			refl.loop_words = std::max<uint32_t>(LoopBodyWords(spirv), 1u);
		}
		if (counted) {
			MslLoopCount(msl, nullptr, page_verify && (flags & ShaderFlagPageGroups) != 0);
		}
		if (constant_pointers) {
			const std::string from = "reinterpret_cast<device ", to = "reinterpret_cast<constant ";
			for (size_t at = 0; (at = msl.find(from, at)) != std::string::npos; at += to.size()) {
				msl.replace(at, from.size(), to);
			}
		}
		if ((flags & ShaderFlagLocalExact) != 0) {
			const std::string slow = "[[clang::optnone]] T spvMulExtended(";
			if (const auto at = msl.find(slow); at != std::string::npos) {
				msl.replace(at, slow.size(), "inline T spvMulExtended(");
			}
		}
		const auto fast = [&](std::initializer_list<const char*> functions) {
			for (const char* what: functions) {
				const auto from = std::string("precise::") + what, to = std::string("fast::") + what;
				for (size_t at = 0; (at = msl.find(from, at)) != std::string::npos; at += to.size()) {
					msl.replace(at, from.size(), to);
				}
			}
		};
		if ((flags & ShaderFlagFastTrig) != 0) fast({"sin(", "cos("});
		if ((flags & ShaderFlagFastRoots) != 0) fast({"rsqrt(", "sqrt("});
		if ((flags & ShaderFlagNodeCall) != 0) (void)MslCallNodeTest(msl);
		if ((flags & ShaderFlagHelperCalls) != 0) (void)MslCallHelpers(msl, HelperCallMinBytes);
		if (stage == ShaderType::Compute && (flags & ShaderFlagBdaFast) != 0) (void)MslBdaFast(msl);
		if ((flags & ShaderFlagNoDepthExport) != 0 && stage == ShaderType::Pixel && MslDropDepthExport(msl)) refl.writes_depth = false;
		if ((scan_options.constant_reads || scan_options.device_vars != nullptr) && scan.has_array_length) {
			// SPIRV-Cross declares the size tables of storage buffers only.
			const auto main_at = msl.find(" main0(");
			const auto body    = main_at == std::string::npos ? main_at : msl.find("\n{\n", main_at);
			if (body != std::string::npos) {
				std::string lines;
				for (const auto& item: items) {
					if (item.cls != SlotClass::Buffer || item.set != 0) continue;
					// An 8/16/64-bit view of `buffers` has a name of its own, without the prefix.
					const auto plain = compiler.get_name(item.id) + "BufferSize";
					for (const auto& token: {"spvDescriptorSet0_" + plain, plain}) {
						size_t use = msl.find(token + "[");
						while (use != std::string::npos && use != 0 && WordChar(msl[use - 1])) {
							use = msl.find(token + "[", use + 1);
						}
						if (use != std::string::npos &&
						    msl.find("constant uint* " + token) == std::string::npos) {
							lines += "    constant uint* " + token +
							         " = &spvDescriptorSet0.spvBufferSizeConstants[" +
							         std::to_string(slot_of[item.binding]) + "];\n";
						}
					}
				}
				msl.insert(body + 3, lines);
			}
		}
		if (stage == ShaderType::Mesh && scan.has_array_length && MeshEntrySizesOn()) {
			// NPS5_PSM_MESH_ENTRY_SIZES: a mesh entry passes the size tables of `buffers` and its views on to the
			// functions it calls, but SPIRV-Cross declares none of them in it (Metal: undeclared identifier).
			std::vector<std::pair<std::string, uint32_t>> sizes;
			for (const auto& item: items) {
				if (item.cls != SlotClass::Buffer || item.set != 0) continue;
				const auto plain = compiler.get_name(item.id) + "BufferSize";
				sizes.emplace_back("spvDescriptorSet0_" + plain, slot_of[item.binding]);
				sizes.emplace_back(plain, slot_of[item.binding]);
			}
			(void)MslDeclareEntrySizes(msl, sizes);
		}
		if (stage == ShaderType::Mesh) {
			// The counts are the guest program's: its outputs are copied up to the declared maximum.
			const auto cap = [&](const char* size, uint32_t limit) {
				const std::string with = "min(" + std::string(size) + ", " + std::to_string(limit) + "u)";
				for (const auto* use: {"spvVI < ", "spvPI < ", "set_primitive_count("}) {
					const auto what = std::string(use) + size;
					for (size_t at = 0; (at = msl.find(what, at)) != std::string::npos;) {
						msl.replace(at, what.size(), use + with);
						at += std::strlen(use) + with.size();
					}
				}
			};
			cap("spvMeshSizes.x", refl.mesh_vertices);
			cap("spvMeshSizes.y", refl.mesh_primitives);
			(void)MslMeshClipDistance(msl);
		}
		if (missing_inputs != 0 && !MslDropInputs(msl, missing_inputs)) {
			result.error = "missing inputs: unexpected MSL";
			return result;
		}
		if ((flags & ShaderFlagRectList) != 0 && !MslRectList(msl)) {
			result.error = "rect list: unexpected MSL";
			return result;
		}
		if ((flags & ShaderFlagMergedGroups) != 0 && stage != ShaderType::Pixel) { // (pixel: the bit is ShaderFlagKillEarly)
			std::string why;
			if (stage != ShaderType::Compute || refl.loop_words != 0 || !Merge::MslMergeGroups(msl, &why)) {
				result.error = "merged groups: " + (why.empty() ? std::string("not a plain compute kernel") : why);
				return result;
			}
		}
		if (scan.exact) {
			// NoContraction: the exact programs (vertex positions) are compiled uncontracted as a
			// whole instead of through SPIRV-Cross's optnone helper functions.
			msl.insert(0, "#pragma METAL fp contract(off)\n");
			if ((flags & ShaderFlagLocalExact) != 0 && !scan.entry_exact &&
			    (stage == ShaderType::Compute || stage == ShaderType::Pixel)) {
				// The exact operations are all in functions: those stay uncontracted, the rest is not.
				const char* keyword = stage == ShaderType::Compute ? "\nkernel " : "\nfragment ";
				if (const auto at = msl.find(keyword); at != std::string::npos) {
					msl.insert(at + 1, "#pragma METAL fp contract(fast)\n");
				}
			}
		}
		if (compiler.waves) msl.insert(0, WaveMark);
		result.msl = std::move(msl);
		result.ok  = true;
	} catch (const std::exception& e) {
		result.error = e.what();
	}
	return result;
}

// -------------------------------------------------------------------------------------------------
// Text steps

namespace {

void ReplaceAll(std::string& text, size_t from, const std::string& what, const std::string& with) {
	for (size_t at = from; (at = text.find(what, at)) != std::string::npos;) {
		const bool start = at == 0 || (!WordChar(text[at - 1]) && text[at - 1] != '.');
		const bool end   = at + what.size() >= text.size() || !WordChar(text[at + what.size()]);
		if (start && end) {
			text.replace(at, what.size(), with);
			at += with.size();
		} else {
			at += what.size();
		}
	}
}

struct Member {
	std::string type, name;
	size_t      line = 0, length = 0; // of its line in the text ('\n' included)
};

// The members of `struct <name>` ("    type name [[...]] ...;" lines).
bool StructMembers(const std::string& msl, const std::string& name, std::vector<Member>& out,
                   size_t& begin, size_t& end) {
	begin = msl.find("struct " + name + "\n{\n");
	if (begin == std::string::npos) return false;
	size_t pos = begin + name.size() + 10;
	while (pos < msl.size()) {
		const auto eol = msl.find('\n', pos);
		if (eol == std::string::npos) return false;
		const std::string line = msl.substr(pos, eol - pos);
		if (line == "};") {
			end = eol + 1;
			return true;
		}
		auto stop = line.find(" [[");
		if (stop == std::string::npos) stop = line.find_first_of("[;");
		if (stop == std::string::npos) return false;
		const auto first = line.find_first_not_of(' ');
		const auto space = line.find_last_of(' ', stop - 1);
		if (first == std::string::npos || space == std::string::npos || space <= first) return false;
		out.push_back({line.substr(first, space - first), line.substr(space + 1, stop - space - 1),
		               pos, eol + 1 - pos});
		pos = eol + 1;
	}
	return false;
}

} // namespace

uint32_t SizedBudgetWords() {
	static const uint32_t words = [] {
		const char* env = std::getenv("NPS5_PSM_SIZED_BUDGET_WORDS");
		return env != nullptr && *env != 0 ? static_cast<uint32_t>(std::min<unsigned long long>(std::strtoull(env, nullptr, 0), UINT32_MAX))
		                                   : SizedBudgetDefault;
	}();
	return words;
}

uint32_t SizedComputeBudget(uint32_t loop_words) {
	return SizedLoopBudget(loop_words, LoopBudgetCompute);
}

bool MslLoopCount(std::string& msl, uint32_t* uncounted, bool page_verify) {
	const std::string use = "using namespace metal;\n", entry = " main0(", budget = "    uint psm_budget = ";
	const auto        main = msl.find(entry);
	const auto        own  = main == std::string::npos ? main : msl.find(budget, main);
	const auto        line = own == std::string::npos ? own : msl.find('\n', own);
	const auto        end  = line == std::string::npos ? line : msl.find("\n}", line);
	if (end == std::string::npos || msl.find(use) == std::string::npos || msl.find(use) > main || msl.compare(main + entry.size(), 1, ")") == 0) {
		return false;
	}
	const std::string say = std::string("psm_loops_ended(psm_loop_hits, psm_budget_given - psm_budget, psm_budget == 0u, psm_swaps_out);") +
	                        (page_verify ? " psm_pages_ended(psm_loop_hits, psm_pages_checked);\n" : "\n");
	std::string       out = msl.substr(0, line + 1) + "    const uint psm_budget_given = psm_budget;\n    uint psm_swaps_out = 0u;\n" +
	                  (page_verify ? "    uint psm_pages_checked = 0u;\n" : "");
	const std::string spent = "if (psm_retry == 0u) break;";
	uint32_t          swaps = 0;
	for (size_t pos = line + 1; pos <= end; ) { // the entry point's lines
		const auto             stop   = msl.find('\n', pos);
		const std::string_view text(msl.data() + pos, stop - pos);
		const auto             indent = text.find_first_not_of(' ');
		const auto             body   = indent == std::string_view::npos ? std::string_view() : text.substr(indent);
		if (body == "return;") {
			out.append(indent, ' ');
			out += say;
		}
		if (body == spent) {
			out.append(indent, ' ');
			out += "if (psm_retry == 0u) { psm_swaps_out++; break; }\n";
			swaps++;
		} else {
			out.append(text);
			out += "\n";
		}
		pos = stop + 1;
	}
	out += "    " + say;
	out += msl.substr(end + 1);
	if (uncounted != nullptr) {
		*uncounted = 0;
		for (size_t at = 0; (at = msl.find(spent, at)) != std::string::npos; at += spent.size()) {
			(*uncounted)++;
		}
		*uncounted -= swaps;
	}
	out.insert(main + entry.size(), "device atomic_uint* psm_loop_hits [[buffer(" + std::to_string(LoopCountBufferIndex) + ")]], ");
	out.insert(out.find(use) + use.size(),
	           "static inline __attribute__((always_inline)) void psm_loops_ended(device atomic_uint* hits, uint used, bool out, uint swaps)\n"
	           "{\n"
	           "    if (out) atomic_fetch_add_explicit(hits, 1u, memory_order_relaxed);\n"
	           "    if (swaps != 0u) atomic_fetch_add_explicit(hits + 1, swaps, memory_order_relaxed);\n"
	           "    if (used > atomic_load_explicit(hits + 2, memory_order_relaxed)) atomic_fetch_max_explicit(hits + 2, used, memory_order_relaxed);\n"
	           "}\n" +
	               std::string(page_verify ? "static inline __attribute__((always_inline)) void psm_pages_ended(device atomic_uint* hits, uint checked)\n"
	                                         "{\n"
	                                         "    if (checked != 0u && (atomic_load_explicit(hits + 3, memory_order_relaxed) & 0x7fffffffu) < 0x40000000u)\n"
	                                         "        atomic_fetch_add_explicit(hits + 3, 1u, memory_order_relaxed);\n"
	                                         "}\n"
	                                       : ""));
	msl = std::move(out);
	return true;
}

uint32_t MslResetLoopBudget(std::string& msl, uint32_t total) {
	const std::string name(LoopBudgetName);
	const auto        entry = msl.find(" main0(");
	const auto        start = entry == std::string::npos ? entry : msl.find("\n{\n", entry);
	if (start == std::string::npos) return 0;
	std::vector<size_t> heads; // where the line of each outermost loop begins
	std::vector<size_t> open;  // the indents of the loops around the line
	for (size_t pos = start + 3; pos < msl.size();) {
		auto end = msl.find('\n', pos);
		if (end == std::string::npos) end = msl.size();
		const std::string_view line(msl.data() + pos, end - pos);
		const auto             indent = line.find_first_not_of(' ');
		const auto             body   = indent == std::string_view::npos ? std::string_view() : line.substr(indent);
		if (!open.empty() && body.starts_with("}") && indent == open.back()) open.pop_back();
		// The loops CapLoops gave a check: "{" on the next line, the check on the one after.
		const bool loop = (body.starts_with("for (") || body.starts_with("while (") || body == "do") && !body.ends_with(";");
		if (loop) {
			const std::string head = "\n" + std::string(indent, ' ') + "{\n" + std::string(indent + 4, ' ') + "if (" + name + " == 0u) break;\n";
			if (msl.compare(end, head.size(), head) == 0) {
				if (open.empty()) heads.push_back(pos);
				open.push_back(indent);
			}
		}
		if (body == "}" && indent == 0) break; // the end of the entry point
		pos = end + 1;
	}
	// More than one loop nest: half of it each, so one that never ends costs less than it did.
	const uint32_t each = heads.size() > 1 ? total / 2 : total;
	for (size_t i = heads.size(); i-- > 0;) {
		const auto indent = msl.find_first_not_of(' ', heads[i]) - heads[i];
		msl.insert(heads[i], std::string(indent, ' ') + name + " = " + std::to_string(each) + "u;\n");
	}
	return static_cast<uint32_t>(heads.size());
}

namespace {

// A bounds-checked read of one dword, as SPIRV-Cross writes it:
//   uint _2;
//   if (_1 < <dwords>)
//   {
//       _2 = <array>[_1];
//   }
//   else
//   {
//       _2 = 0u;
//   }
struct CheckedRead {
	std::string_view name, index, dwords, array; // _2, _1, the size in dwords, "spvDescriptorSet0.buffers[1u]->_m0"
};
constexpr size_t CheckedReadLines = 9;

struct TextLines {
	std::vector<std::string_view> lines;
	explicit TextLines(const std::string& text) {
		for (size_t pos = 0; pos < text.size();) {
			auto end = text.find('\n', pos);
			if (end == std::string::npos) end = text.size();
			lines.emplace_back(text.data() + pos, end - pos);
			pos = end + 1;
		}
	}
	[[nodiscard]] size_t Indent(size_t i) const { return i < lines.size() ? lines[i].find_first_not_of(' ') : std::string_view::npos; }
	// The line without its indent, which has to be `indent`.
	[[nodiscard]] std::string_view At(size_t i, size_t indent) const {
		return indent != std::string_view::npos && Indent(i) == indent ? lines[i].substr(indent) : std::string_view();
	}
	bool Read(size_t i, size_t indent, CheckedRead& r) const {
		const auto name = At(i, indent), test = At(i + 1, indent), read = At(i + 3, indent + 4);
		if (!name.starts_with("uint _") || !name.ends_with(";") || !test.starts_with("if (_") || !test.ends_with(")")) return false;
		r.name = name.substr(5, name.size() - 6);
		const auto less = test.find(" < ");
		if (less == std::string_view::npos || !std::ranges::all_of(r.name, WordChar)) return false;
		r.index  = test.substr(4, less - 4);
		r.dwords = test.substr(less + 3, test.size() - less - 4);
		if (!std::ranges::all_of(r.index, WordChar) || At(i + 2, indent) != "{" || At(i + 4, indent) != "}" || At(i + 5, indent) != "else" ||
		    At(i + 6, indent) != "{" || At(i + 7, indent + 4) != std::string(r.name) + " = 0u;" || At(i + 8, indent) != "}") {
			return false;
		}
		const auto start = std::string(r.name) + " = ", stop = "._m0[" + std::string(r.index) + "];", stop2 = "->_m0[" + std::string(r.index) + "];";
		if (!read.starts_with(start) || (!read.ends_with(stop) && !read.ends_with(stop2))) return false;
		r.array = read.substr(start.size(), read.size() - start.size() - r.index.size() - 3); // up to "_m0"
		return r.array.starts_with("spvDescriptorSet0.") || r.array.starts_with("(*spvDescriptorSet0.");
	}
};

// The reads' helpers. The first dword of a binding can always be read (psm_bind.mm: an empty one is
// 16 zero bytes).
void InsertReadHelpers(std::string& msl, bool vectors) {
	const std::string use = "using namespace metal;\n";
	if (msl.find("uint psm_read(") != std::string::npos && !vectors) return;
	std::string helper;
	for (const std::string space: {"constant", "device"}) {
		const std::string start = "static inline __attribute__((always_inline)) ";
		if (msl.find(start + "uint psm_read(" + space) == std::string::npos) {
			helper += start + "uint psm_read(" + space + " const uint* p, uint i, uint n)\n"
			          "{\n    const bool inside = i < n;\n    const uint v = p[select(0u, i, inside)];\n    return select(0u, v, inside);\n}\n";
		}
		for (uint32_t width = 2; vectors && width <= 4; width++) {
			const auto  w = std::to_string(width);
			std::string steps;
			for (uint32_t k = 0; k < width; k++) steps += std::string(k != 0 ? ", " : "") + std::to_string(k) + "u";
			// (A row that ends behind the buffer reads at most 12 bytes there, and leaves them out.)
			helper += start + "uint" + w + " psm_read" + w + "(" + space + " const uint* p, bool row, uint i, uint n)\n{\n" +
			          "    const bool first = row && i < n;\n" +
			          "    const uint" + w + " v = uint" + w + "(*(" + space + " const packed_uint" + w + "*)(p + select(0u, i, first)));\n" +
			          "    return select(uint" + w + "(0u), v, first && (i + uint" + w + "(" + steps + ") < n));\n}\n";
		}
	}
	msl.insert(msl.find(use) + use.size(), helper);
}

} // namespace

bool MslFits(const std::string& msl, uint32_t flags) {
	const bool all = (flags & ShaderFlagWaveAll) != 0;
	if (msl.compare(0, sizeof(WaveMark) - 1, WaveMark) == 0) {
		return all;
	}
	if (!all) {
		return true;
	}
	for (size_t at = 0; (at = msl.find("simd_", at)) != std::string::npos; at += 5) {
		// (Not a wave operation, and our own.)
		if (msl.compare(at + 5, 16, "is_helper_thread") != 0) return false;
	}
	return msl.find("quad_") == std::string::npos;
}

uint32_t MslSelectReads(std::string& msl) {
	if (msl.find("using namespace metal;\n") == std::string::npos) return 0;
	const TextLines text(msl);
	uint32_t        found = 0;
	std::string     out;
	out.reserve(msl.size() + 1024);
	for (size_t i = 0; i < text.lines.size(); i++) {
		const auto  indent = text.Indent(i);
		CheckedRead r;
		if (text.Read(i, indent, r)) {
			out.append(indent, ' ').append("uint ").append(r.name).append(" = psm_read(").append(r.array).append(", ").append(r.index).append(", ").append(r.dwords).append(");\n");
			found++;
			i += CheckedReadLines - 1;
		} else {
			out.append(text.lines[i]).append("\n");
		}
	}
	if (found == 0) return 0;
	msl = std::move(out);
	InsertReadHelpers(msl, false);
	return found;
}

uint32_t MslVectorReads(std::string& msl) {
	if (msl.find("using namespace metal;\n") == std::string::npos) return 0;
	const TextLines text(msl);
	// One read with the lines before it that work out its index:
	//   uint _a = ((<p>) + (<y> + 8u)) + <c>;
	//   uint _1 = ((_a >= <c>) ? _a : 4294967295u) >> 2u;      or      uint _1 = ((<p> + 8u) >> 2u) + (<c> >> 2u);
	struct Element {
		CheckedRead read;
		size_t      lines = 0;
		std::string key;         // what two reads of a row have in common
		uint32_t    offset = 0;  // in bytes
		std::string row;         // whether the first read's index is followed by the others'
	};
	const auto number = [](std::string_view s, uint32_t& value) { // "8u"
		if (s.size() < 2 || s.size() > 7 || !s.ends_with("u")) return false;
		value = 0;
		for (const char c: s.substr(0, s.size() - 1)) {
			if (c < '0' || c > '9') return false;
			value = value * 10 + uint32_t(c - '0');
		}
		return true;
	};
	// "<rest> + 8u" -> its parts.
	const auto plus = [&](std::string_view s, std::string_view& rest, uint32_t& value) {
		const auto at = s.rfind(" + ");
		if (at == std::string_view::npos || !number(s.substr(at + 3), value)) return false;
		rest = s.substr(0, at);
		return true;
	};
	const auto word = [](std::string_view s) { return !s.empty() && std::ranges::all_of(s, WordChar); };
	const auto define = [&](size_t i, size_t indent, std::string_view& name, std::string_view& value) { // "uint _1 = <value>;"
		const auto line = text.At(i, indent);
		const auto eq   = line.find(" = ");
		if (!line.starts_with("uint _") || !line.ends_with(";") || eq == std::string_view::npos) return false;
		name  = line.substr(5, eq - 5);
		value = line.substr(eq + 3, line.size() - eq - 4);
		return word(name);
	};
	const auto parse = [&](size_t i, size_t indent, Element& e) {
		std::string_view name, value, name2, value2;
		if (!define(i, indent, name, value)) return false;
		if (define(i + 1, indent, name2, value2) && text.Read(i + 2, indent, e.read) && e.read.index == name2) {
			const auto at = value.rfind(" + ");
			if (at == std::string_view::npos) return false;
			const auto c = value.substr(at + 3);
			auto       p = value.substr(0, at);
			if (!word(c) || !p.starts_with("(") || !p.ends_with(")") ||
			    value2 != "((" + std::string(name) + " >= " + std::string(c) + ") ? " + std::string(name) + " : 4294967295u) >> 2u") {
				return false;
			}
			p = p.substr(1, p.size() - 2); // "<x> + _y" or "<x> + (_y + 8u)"
			std::string_view y;
			e.offset = 0;
			if (p.ends_with("u)")) {
				const auto open = p.rfind('(');
				if (open == std::string_view::npos || !plus(p.substr(open + 1, p.size() - open - 2), y, e.offset) || !word(y)) return false;
				e.key = std::string(p.substr(0, open)) + std::string(y);
			} else {
				e.key = std::string(p);
			}
			e.key += "|" + std::string(c);
			e.row   = std::string(name) + " >= " + std::string(c);
			e.lines = 2 + CheckedReadLines;
		} else if (text.Read(i + 1, indent, e.read) && e.read.index == name) {
			// "((<p> + 8u) >> 2u) + (<c> >> 2u)"
			const auto mid = value.find(" >> 2u) + (");
			if (mid == std::string_view::npos || !value.starts_with("((") || !value.ends_with(" >> 2u)") || value.find(')') != mid - 1) return false;
			std::string_view p;
			if (!plus(value.substr(2, mid - 3), p, e.offset) || !word(p)) return false;
			e.key   = std::string(p) + value.data()[0] + std::string(value.substr(mid));
			e.row   = std::string(p) + " <= " + std::to_string(0xffffffffu - e.offset - 16u) + "u";
			e.lines = 1 + CheckedReadLines;
		} else {
			return false;
		}
		e.key += "|" + std::string(e.read.array) + "|" + std::string(e.read.dwords);
		return true;
	};
	uint32_t    rows = 0;
	std::string out;
	out.reserve(msl.size() + 4096);
	for (size_t i = 0; i < text.lines.size();) {
		const auto           indent = text.Indent(i);
		std::vector<Element> row;
		size_t               next = i;
		for (Element e; row.size() < 4 && indent != std::string_view::npos && parse(next, indent, e); e = {}) {
			if (!row.empty() && (e.key != row[0].key || e.offset != row[0].offset + 4 * row.size())) break;
			next += e.lines;
			row.push_back(std::move(e));
		}
		if (row.size() < 2) {
			out.append(text.lines[i]).append("\n");
			i++;
			continue;
		}
		const std::string pad(indent, ' '), n = std::to_string(rows++), width = std::to_string(row.size());
		for (size_t at = i; const auto& e: row) { // (the indices stay: something else may use them)
			for (size_t k = 0; k + CheckedReadLines < e.lines; k++) out.append(text.lines[at + k]).append("\n");
			at += e.lines;
		}
		out += pad + "const uint" + width + " psm_row" + n + " = psm_read" + width + "(" + std::string(row[0].read.array) + ", " + row[0].row + ", " +
		       std::string(row[0].read.index) + ", " + std::string(row[0].read.dwords) + ");\n";
		for (size_t k = 0; k < row.size(); k++) out += pad + "uint " + std::string(row[k].read.name) + " = psm_row" + n + "[" + std::to_string(k) + "];\n";
		i = next;
	}
	if (rows == 0) return 0;
	msl = std::move(out);
	InsertReadHelpers(msl, true);
	return rows;
}

uint32_t MslVectorRows(std::string& msl) {
	const std::string use = "using namespace metal;\n";
	if (msl.find(use) == std::string::npos || msl.find("volatile device") != std::string::npos) return 0;
	const TextLines text(msl);
	const auto      word = [](std::string_view s) { return !s.empty() && (s[0] == '_' || std::isalpha(static_cast<unsigned char>(s[0]))) && std::ranges::all_of(s, WordChar); };
	const auto      balanced = [](std::string_view s) {
		int depth = 0;
		for (const char c: s) {
			depth += c == '(' ? 1 : c == ')' ? -1 : 0;
			if (depth < 0) return false;
		}
		return depth == 0;
	};
	const auto strip = [&](std::string_view s) {
		while (s.size() >= 2 && s.front() == '(' && s.back() == ')' && balanced(s.substr(1, s.size() - 2))) s = s.substr(1, s.size() - 2);
		return s;
	};
	// Whether `id` occurs in `s` as a whole token.
	const auto uses = [](std::string_view s, std::string_view id) {
		for (size_t at = s.find(id); at != std::string_view::npos; at = s.find(id, at + 1)) {
			const bool before = at == 0 || !WordChar(s[at - 1]), after = at + id.size() >= s.size() || !WordChar(s[at + id.size()]);
			if (before && after) return true;
		}
		return false;
	};
	struct Element {
		std::string_view address, index, base, c; // _a, _i, X, c
		uint32_t         offset = 0;
		CheckedRead      read;
	};
	constexpr size_t ElementLines = 2 + CheckedReadLines;
	//   uint _a = (X) + c;   or   uint _a = ((X) + 8u) + c;
	//   uint _i = ((_a >= c) ? _a : 4294967295u) >> 2u;
	//   <checked read of _i>
	const auto parse = [&](size_t i, size_t indent, Element& e) {
		const auto first = text.At(i, indent), second = text.At(i + 1, indent);
		if (!first.starts_with("uint _") || !first.ends_with(";") || !second.starts_with("uint _") || !second.ends_with(";")) return false;
		const auto eq = first.find(" = ");
		if (eq == std::string_view::npos) return false;
		e.address        = first.substr(5, eq - 5);
		const auto value = first.substr(eq + 3, first.size() - eq - 4);
		const auto plus  = value.rfind(" + ");
		if (!word(e.address) || plus == std::string_view::npos) return false;
		e.c       = value.substr(plus + 3);
		auto base = value.substr(0, plus);
		if (!word(e.c) || base.size() < 2 || base.front() != '(' || base.back() != ')' || !balanced(base.substr(1, base.size() - 2))) return false;
		base     = base.substr(1, base.size() - 2);
		e.offset = 0;
		if (const auto inner = base.rfind(" + "); inner != std::string_view::npos && base.ends_with("u") && balanced(base.substr(0, inner))) {
			const auto digits = base.substr(inner + 3, base.size() - inner - 4);
			if (!digits.empty() && digits.size() <= 6 && std::ranges::all_of(digits, [](char c) { return c >= '0' && c <= '9'; })) {
				const auto rest = base.substr(0, inner);
				if (word(rest) || (rest.size() >= 2 && rest.front() == '(' && rest.back() == ')' && balanced(rest.substr(1, rest.size() - 2)))) {
					e.offset = 0;
					for (const char c: digits) e.offset = e.offset * 10 + uint32_t(c - '0');
					base = rest;
				}
			}
		}
		e.base = strip(base);
		if (e.base.empty()) return false;
		const auto eq2 = second.find(" = ");
		if (eq2 == std::string_view::npos) return false;
		e.index = second.substr(5, eq2 - 5);
		const std::string a(e.address), c(e.c);
		if (!word(e.index) || second.substr(eq2 + 3) != "((" + a + " >= " + c + ") ? " + a + " : 4294967295u) >> 2u;") return false;
		return text.Read(i + 2, indent, e.read) && e.read.index == e.index;
	};
	uint32_t    rows = 0;
	std::string out;
	out.reserve(msl.size() + msl.size() / 4);
	for (size_t i = 0; i < text.lines.size();) {
		const auto           indent = text.Indent(i);
		std::vector<Element> row;
		for (Element e; row.size() < 4 && indent != std::string_view::npos && parse(i + row.size() * ElementLines, indent, e); e = {}) {
			if (!row.empty()) {
				const auto& f = row[0];
				if (e.base != f.base || e.c != f.c || e.read.array != f.read.array || e.read.dwords != f.read.dwords || e.offset != f.offset + 4 * row.size()) break;
			}
			row.push_back(e);
		}
		// What every element evaluates again must not be something the row itself defines.
		while (row.size() >= 2) {
			bool clash = false;
			for (const auto& e: row) {
				for (const std::string_view own: {e.address, e.index, e.read.name}) {
					clash = clash || uses(row[0].base, own) || uses(row[0].c, own) || uses(row[0].read.dwords, own) || uses(row[0].read.array, own);
				}
			}
			if (!clash) break;
			row.clear();
		}
		if (row.size() < 2) {
			out.append(text.lines[i]).append("\n");
			i++;
			continue;
		}
		const std::string pad(indent, ' '), n = std::to_string(rows++), width = std::to_string(row.size());
		const auto&       f = row[0];
		for (size_t k = 0; k < row.size(); k++) { // the addresses and indices stay (something else may use them)
			out.append(text.lines[i + k * ElementLines]).append("\n").append(text.lines[i + k * ElementLines + 1]).append("\n");
		}
		for (const auto& e: row) out += pad + "uint " + std::string(e.read.name) + ";\n";
		out += pad + "if ((" + std::string(f.address) + " >= " + std::string(f.c) + ") && (" + std::string(f.address) + " <= 4294967279u) && ((" + std::string(f.index) +
		       " + " + std::to_string(row.size() - 1) + "u) < " + std::string(f.read.dwords) + "))\n" + pad + "{\n";
		out += pad + "    const uint" + width + " psm_vr" + n + " = psm_vrow" + width + "(&" + std::string(f.read.array) + "[" + std::string(f.index) + "]);\n";
		for (size_t k = 0; k < row.size(); k++) out += pad + "    " + std::string(row[k].read.name) + " = psm_vr" + n + "[" + std::to_string(k) + "];\n";
		out += pad + "}\n" + pad + "else\n" + pad + "{\n";
		for (size_t k = 0; k < row.size(); k++) {
			const size_t at = i + k * ElementLines + 2; // the read's declaration; its if / else stays as it was
			for (size_t l = 1; l < CheckedReadLines; l++) out.append("    ").append(text.lines[at + l]).append("\n");
		}
		out += pad + "}\n";
		i += row.size() * ElementLines;
	}
	if (rows == 0) return 0;
	if (!out.empty() && msl.back() != '\n') out.pop_back();
	std::string helper;
	for (const char* space: {"const device", "constant"}) {
		for (uint32_t w = 2; w <= 4; w++) {
			const auto ws = std::to_string(w);
			helper += std::string("static inline __attribute__((always_inline)) uint") + ws + " psm_vrow" + ws + "(" + space + " uint* p)\n{\n    return uint" + ws +
			          "(*reinterpret_cast<" + space + " packed_uint" + ws + "*>(p));\n}\n";
		}
	}
	out.insert(out.find(use) + use.size(), helper);
	msl = std::move(out);
	return rows;
}

bool MslBdaFast(std::string& msl) {
	const std::string attr = "static __attribute__((noinline))\nulong ", name = "get_bda_pointer(";
	const auto        at   = msl.find(attr + name);
	if (at == std::string::npos) return false;
	const size_t params_at = at + attr.size() + name.size();
	const auto   sig_end   = msl.find(")\n{\n", params_at);
	const auto   end       = sig_end == std::string::npos ? sig_end : msl.find("\n}\n", sig_end);
	if (end == std::string::npos || msl.find('\n', params_at) < sig_end) return false;
	// "ulong _678, device _78& bda_pagetable, device _19& fault_buffer"
	const std::string        params = msl.substr(params_at, sig_end - params_at);
	const std::string        body   = msl.substr(sig_end + 4, end - (sig_end + 4));
	std::vector<std::string> p;
	for (size_t from = 0;;) {
		const auto comma = params.find(", ", from);
		p.push_back(params.substr(from, comma == std::string::npos ? std::string::npos : comma - from));
		if (comma == std::string::npos) break;
		from = comma + 2;
	}
	const std::string table = "& bda_pagetable", fault = "& fault_buffer";
	if (p.size() != 3 || !p[0].starts_with("ulong _") || !p[1].starts_with("device ") || !p[2].starts_with("device ") || !p[1].ends_with(table) || !p[2].ends_with(fault)) {
		return false;
	}
	const std::string a = p[0].substr(6);
	// The recompiler's helper as SPIRV-Cross writes it (names differ by module):
	//   ulong _p = <a> >> 14ul;  bool _in = _p < 67108864ul;  uint _q = _in ? uint(_p) : 0u;  ulong _e = bda_pagetable._m0[_q];
	//   ulong _f = _in ? _e : 0ul;  ulong _r;  if (_f == 0ul) { if (_in) { <fault bit> } _r = 0ul; } else { _r = _f + (<a> & 16383ul); }  return _r;
	const TextLines t(body);
	const auto      line = [&](size_t i) { return i < t.lines.size() ? std::string(t.lines[i]) : std::string(); };
	const auto      def  = [](const std::string& l, const char* type, std::string& n, std::string& v) {
        const std::string start = std::string("    ") + type + " ";
        const auto        eq    = l.find(" = ");
        if (!l.starts_with(start) || eq == std::string::npos || !l.ends_with(";")) return false;
        n = l.substr(start.size(), eq - start.size());
        v = l.substr(eq + 3, l.size() - eq - 4);
        return true;
	};
	const auto number = [](const std::string& s) { // "16383ul"
		return s.size() >= 3 && s.size() <= 22 && s.ends_with("ul") && std::ranges::all_of(s.substr(0, s.size() - 2), [](char c) { return c >= '0' && c <= '9'; });
	};
	std::string page, pv, in, iv, q, qv, e, ev, f, fv;
	if (t.lines.size() != 19 || !def(line(0), "ulong", page, pv) || !def(line(1), "bool", in, iv) || !def(line(2), "uint", q, qv) || !def(line(3), "ulong", e, ev) ||
	    !def(line(4), "ulong", f, fv) || !line(5).starts_with("    ulong _") || !line(5).ends_with(";")) {
		return false;
	}
	const std::string r = line(5).substr(10, line(5).size() - 11), shift_s = a + " >> ", limit_s = page + " < ";
	const std::string shift = pv.starts_with(shift_s) ? pv.substr(shift_s.size()) : "", limit = iv.starts_with(limit_s) ? iv.substr(limit_s.size()) : "";
	const std::string hit = "        " + r + " = " + f + " + (" + a + " & ";
	if (!number(shift) || !number(limit) || qv != in + " ? uint(" + page + ") : 0u" || ev != "bda_pagetable._m0[" + q + "]" || fv != in + " ? " + e + " : 0ul" ||
	    line(6) != "    if (" + f + " == 0ul)" || line(8) != "        if (" + in + ")" || line(10).find("atomic_fetch_or_explicit(") == std::string::npos ||
	    line(10).find("&fault_buffer._m0[") == std::string::npos || line(12) != "        " + r + " = 0ul;" || line(14) != "    else" || !line(16).starts_with(hit) ||
	    !line(16).ends_with(");") || line(18) != "    return " + r + ";") {
		return false;
	}
	const std::string mask = line(16).substr(hit.size(), line(16).size() - hit.size() - 2);
	if (!number(mask)) return false;
	const std::string tt = p[1].substr(0, p[1].size() - table.size()), ft = p[2].substr(0, p[2].size() - fault.size());
	const std::string fast = "\nstatic inline __attribute__((always_inline))\nulong get_bda_pointer(ulong psm_a, " + tt + "& bda_pagetable, " + ft +
	                         "& fault_buffer)\n{\n    const ulong psm_p = psm_a >> " + shift + ";\n    if (psm_p < " + limit +
	                         ")\n    {\n        const ulong psm_e = bda_pagetable._m0[uint(psm_p)];\n        if (psm_e != 0ul) return psm_e + (psm_a & " + mask +
	                         ");\n    }\n    return psm_bda_miss(psm_a, bda_pagetable, fault_buffer);\n}\n";
	msl.insert(end + 3, fast);
	msl.replace(at + attr.size(), name.size() - 1, "psm_bda_miss");
	return true;
}

uint32_t MslGroupPages(std::string& msl, bool verify, bool behind_budget) {
	constexpr uint32_t    PageBytes = 16384, MinReads = 3;
	const std::string     call = " = get_bda_pointer(", table = ", (*spvDescriptorSet0.bda_pagetable), ";
	if (msl.find(call) == std::string::npos) return 0;
	std::vector<std::string> lines;
	for (size_t pos = 0; pos < msl.size();) {
		auto end = msl.find('\n', pos);
		if (end == std::string::npos) end = msl.size();
		lines.push_back(msl.substr(pos, end - pos));
		pos = end + 1;
	}
	struct Read {
		size_t      line = 0, next = 0;
		std::string name;
		uint32_t    offset = 0;
	};
	struct Run {
		size_t      indent = 0;
		std::string base, tail; // tail: ", <table>, <fault buffer>);"
		std::vector<std::string_view> inputs; // views into the original lines
		bool uses(std::string_view id) const { return std::ranges::find(inputs, id) != inputs.end(); }
	};
	const auto identifier = [](std::string_view s) {
		return !s.empty() && !std::isdigit(static_cast<unsigned char>(s.front())) && std::ranges::all_of(s, WordChar);
	};
	// One operand before the offset. Keep its spelling for comparison and emission.
	// Parse only pure integer expressions: no arbitrary calls, memory references,
	// comma operators or side effects, even inside the outer parentheses.
	const auto parse_base = [&](std::string_view s, Run& run) {
		if (identifier(s)) {
			run.inputs.push_back(s);
			return true;
		}
		if (!s.starts_with('(') || !s.ends_with(')')) return false;
		s = s.substr(1, s.size() - 2);
		const auto take = [&](std::string_view token) {
			if (!s.starts_with(token)) return false;
			s.remove_prefix(token.size());
			return true;
		};
		bool compound = false;
		const auto expression = [&](auto& self, unsigned depth) -> bool {
			if (depth > 32) return false;
			for (;;) {
				if (take("uint2(")) {
					compound = true;
					if (!self(self, depth + 1) || !take(", ") || !self(self, depth + 1) || !take(")")) return false;
				} else if (take("as_type<ulong>(") || take("ulong(") || take("uint(")) {
					compound = true;
					if (!self(self, depth + 1) || !take(")")) return false;
				} else if (take("(")) {
					if (!self(self, depth + 1) || !take(")")) return false;
				} else {
					size_t n = 0;
					while (n < s.size() && WordChar(s[n])) n++;
					auto word = s.substr(0, n);
					if (identifier(word)) {
						run.inputs.push_back(word);
					} else {
						if (word.ends_with("ul")) word.remove_suffix(2);
						else if (word.ends_with('u')) word.remove_suffix(1);
						if (word.empty() || word.find_first_not_of("0123456789") != std::string_view::npos) return false;
					}
					s.remove_prefix(n);
				}
				if (!take(" + ") && !take(" & ") && !take(" | ") && !take(" ^ ") && !take(" - ") &&
				    !take(" * ") && !take(" << ") && !take(" >> ")) return true;
				compound = true;
			}
		};
		return expression(expression, 0) && s.empty() && compound && !run.inputs.empty();
	};
	// Accept only a direct scalar load into a new local. A cast alone could also make
	// a writable pointer, and a call taking the address could retain it.
	struct Load {
		std::string_view type, name, address;
	};
	const auto parse_load = [&](std::string_view body) -> Load {
		if (body.starts_with("const ")) body.remove_prefix(6);
		const auto type = body.substr(0, body.find(' '));
		if (type != "uint" && type != "int" && type != "float" && type != "ulong") return {};
		const auto eq = body.find(" = ");
		if (eq == std::string_view::npos || eq <= type.size()) return {};
		const auto name = body.substr(type.size() + 1, eq - type.size() - 1);
		if (!identifier(name)) return {};
		auto rhs = body.substr(eq + 3);
		if (!rhs.ends_with(';')) return {};
		rhs.remove_suffix(1);
		if (rhs.starts_with("(*") && rhs.ends_with(')')) rhs = rhs.substr(1, rhs.size() - 2);
		if (rhs.starts_with('*')) {
			rhs.remove_prefix(1);
			if (rhs.starts_with('(') && rhs.ends_with(')')) rhs = rhs.substr(1, rhs.size() - 2);
		} else if (rhs.ends_with("[0]") || rhs.ends_with("[0u]")) {
			rhs = rhs.substr(0, rhs.rfind('['));
		} else {
			return {};
		}
		constexpr std::string_view cast = "reinterpret_cast<device ";
		if (!rhs.starts_with(cast) || !rhs.ends_with(')')) return {};
		rhs.remove_prefix(cast.size());
		if (rhs.starts_with("const ")) rhs.remove_prefix(6);
		if (!rhs.starts_with(type)) return {};
		rhs.remove_prefix(type.size());
		if (!rhs.starts_with("*>(")) return {};
		const auto address = rhs.substr(3, rhs.size() - 4);
		return identifier(address) ? Load{type, name, address} : Load{};
	};
	// Count whole tokens across the original shader, including uses after the run.
	// Only the declaration, recognized loads and an optional matched guard may use the address.
	struct Uses {
		size_t mentions = 0, loads = 0;
	};
	std::unordered_map<std::string_view, Uses> uses;
	std::vector<Load> loads(lines.size());
	for (size_t i = 0; i < lines.size(); i++) {
		const std::string_view line = lines[i];
		const auto first = line.find_first_not_of(' ');
		if (first == std::string_view::npos) continue;
		loads[i] = parse_load(line.substr(first));
		if (!loads[i].address.empty()) uses[loads[i].address].loads++;
		for (size_t at = first; at < line.size();) {
			if (!WordChar(line[at])) {
				at++;
				continue;
			}
			const auto start = at++;
			while (at < line.size() && WordChar(line[at])) at++;
			uses[line.substr(start, at - start)].mentions++;
		}
	}
	// Consume the whole guard or none of it, including on the last lookup.
	// The only assignments allowed are the emitter's copy/zero pair to a uint
	// declared immediately before the if. No writes to existing locals or memory.
	const auto guard = [&](const Run& run, Read& r, size_t count) {
		size_t i = r.next;
		const auto at = [&](size_t indent) -> std::string_view {
			if (i >= lines.size() || lines[i].find_first_not_of(' ') != indent) return {};
			return std::string_view(lines[i]).substr(indent);
		};
		const auto take = [&](std::string_view body, size_t indent) {
			if (at(indent) != body) return false;
			i++;
			return true;
		};
		const auto pad = run.indent, inner = pad + 4;
		std::string result;
		const auto decl = at(pad);
		if (decl.starts_with("uint ") && decl.ends_with(';')) {
			result = decl.substr(5, decl.size() - 6);
			if (!identifier(result) || run.uses(result) || count != 1) return false;
			i++;
		}
		if (!take("if (" + r.name + " != 0ul)", pad) || !take("{", pad)) return false;
		// All the address's loads must be inside this block.
		for (size_t n = 0; n < count; n++) {
			if (at(inner).empty()) return false;
			const auto& load = loads[i++];
			if (load.address != r.name || run.uses(load.name)) return false;
			if (!result.empty()) {
				if (load.type != "uint" || load.name == result || !take(result + " = " + std::string(load.name) + ";", inner)) return false;
			}
		}
		if (!take("}", pad)) return false;
		if (!result.empty()) {
			if (!take("else", pad) || !take("{", pad) || !take(result + " = 0u;", inner) || !take("}", pad)) return false;
		} else if (at(pad).starts_with("else")) {
			return false;
		}
		r.next = i;
		return true;
	};
	// "ulong _1 = get_bda_pointer(base + 8ul, <table>, <fault buffer>);"
	const auto parse = [&](size_t i, Run& run, Read& r) {
		const std::string_view line = lines[i];
		const auto indent = line.find_first_not_of(' ');
		if (indent == std::string_view::npos || !line.substr(indent).starts_with("ulong ") || !line.ends_with(");")) return false;
		const auto at = line.find(call, indent + 6), end = line.find(table);
		if (at == std::string_view::npos || end == std::string_view::npos || end <= at + call.size()) return false;
		const auto name = line.substr(indent + 6, at - indent - 6);
		if (!identifier(name)) return false;
		const auto& use = uses.at(name);
		if (use.loads == 0) return false;

		const auto expr = line.substr(at + call.size(), end - at - call.size());
		const auto plus = expr.rfind(" + ");
		if (plus == std::string_view::npos || !expr.ends_with("ul")) return false;
		const auto digits = expr.substr(plus + 3, expr.size() - plus - 5);
		if (digits.empty() || digits.size() > 5 || (digits.size() > 1 && digits.front() == '0') ||
		    digits.find_first_not_of("0123456789") != std::string_view::npos) return false;

		const auto base = expr.substr(0, plus), tail = line.substr(end);
		if (run.base.empty()) {
			if (!parse_base(base, run)) return false;
			// The repeated tail must not hide another expression or a second statement.
			auto fault = line.substr(end + table.size(), line.size() - end - table.size() - 2);
			if (fault.starts_with("(*") && fault.ends_with(')')) fault = fault.substr(2, fault.size() - 3);
			constexpr std::string_view set = "spvDescriptorSet0.";
			if (fault.starts_with(set)) fault.remove_prefix(set.size());
			else run.inputs.push_back(fault);
			if (!identifier(fault)) return false;
			run.inputs.push_back("spvDescriptorSet0");
			run.indent = indent;
			run.base   = base;
			run.tail   = tail;
		} else if (indent != run.indent || base != run.base || tail != run.tail) {
			return false;
		}
		if (run.uses(name)) return false;

		r.line   = i;
		r.next   = i + 1;
		r.name   = name;
		r.offset = 0;
		for (char digit: digits) r.offset = r.offset * 10 + (digit - '0');
		return use.mentions == use.loads + 1 || (use.mentions == use.loads + 2 && guard(run, r, use.loads));
	};
	// Outside a matched guard, only blanks and direct loads may separate lookups.
	// Neither the declaration nor the cast may refer to a base operand.
	const auto passes = [&](size_t i, const Run& run) {
		const auto& line = lines[i];
		const auto indent = line.find_first_not_of(' ');
		if (indent == std::string::npos) return true;
		const auto& load = loads[i];
		return indent == run.indent && !load.address.empty() && !run.uses(load.name) && !run.uses(load.address);
	};
	// verify / strict: only reads of the entry point behind its budget's line (where MslLoopCount declares psm_pages_checked).
	size_t from = 0;
	if (verify || behind_budget) {
		from = lines.size();
		for (size_t i = 0, main = lines.size(); i < lines.size(); i++) {
			if (main == lines.size() && lines[i].find(" main0(") != std::string::npos) main = i;
			if (main != lines.size() && lines[i].starts_with("    uint psm_budget = ")) {
				from = i + 1;
				break;
			}
		}
	}
	uint32_t                                             groups = 0;
	std::unordered_map<size_t, std::vector<std::string>> before;
	std::unordered_map<size_t, std::string>              changed;
	for (size_t i = 0; i < lines.size(); i++) {
		Run  run;
		Read first;
		if (i < from || changed.contains(i) || !parse(i, run, first)) continue;
		std::vector<Read> reads {first};
		for (size_t j = first.next; j < lines.size() && !changed.contains(j);) {
			Read next;
			if (parse(j, run, next)) {
				j = next.next;
				reads.push_back(std::move(next));
			} else {
				if (!passes(j, run)) break;
				j++;
			}
		}
		uint32_t low = first.offset, high = first.offset;
		for (const auto& r: reads) {
			low  = std::min(low, r.offset);
			high = std::max(high, r.offset);
		}
		if (reads.size() < MinReads || high - low >= PageBytes) continue;
		const auto n = std::to_string(groups++), pad = std::string(run.indent, ' '), span = std::to_string(high - low);
		before[i] = {
		    pad + "const ulong psm_lo" + n + " = (" + run.base + ") + " + std::to_string(low) + "ul;",
		    pad + "const ulong psm_first" + n + call + "psm_lo" + n + run.tail,
		    pad + "ulong psm_last" + n + " = psm_first" + n + ";",
		    pad + "if ((uint(psm_lo" + n + ") & 16383u) + " + span + "u > 16383u)",
		    pad + "{",
		    pad + "    const ulong psm_end" + n + call + "psm_lo" + n + " + " + span + "ul" + run.tail,
		    pad + "    psm_last" + n + " = psm_end" + n + " != 0ul ? psm_end" + n + " - " + span + "ul : 0ul;",
		    pad + "}",
		};
		for (const auto& r: reads) {
			const auto grouped = "psm_in_page(psm_first" + n + ", psm_last" + n + ", uint(psm_lo" + n + ") & 16383u, " + std::to_string(r.offset - low) + "u)";
			changed[r.line]    = verify ? lines[r.line] + "\n" + pad + "psm_pages_checked += psm_page_check(psm_loop_hits, " + r.name + ", " + grouped + ");"
			                            : pad + "ulong " + r.name + " = " + grouped + ";";
		}
	}
	const std::string use = "using namespace metal;\n";
	if (groups == 0 || msl.find(use) == std::string::npos) return 0;
	std::string out;
	out.reserve(msl.size() + 4096);
	for (size_t i = 0; i < lines.size(); i++) {
		if (const auto b = before.find(i); b != before.end()) {
			for (const auto& line: b->second) out += line + "\n";
		}
		const auto c = changed.find(i);
		out += (c != changed.end() ? c->second : lines[i]) + "\n";
	}
	// `first`/`last`: the GPU address the guest pointer psm_lo has by its own page's entry / by that
	// of the page the last read is on; 0: the page is missing. The reads span less than a page.
	out.insert(out.find(use) + use.size(),
	           "static inline __attribute__((always_inline)) ulong psm_in_page(ulong first, ulong last, uint offset, uint d)\n"
	           "{\n    const ulong page = offset + d < 16384u ? first : last;\n"
	           "    return page != 0ul ? page + ulong(d) : 0ul;\n}\n" +
	               std::string(verify ? "static inline __attribute__((always_inline)) uint psm_page_check(device atomic_uint* hits, ulong own, ulong grouped)\n"
	                                    "{\n"
	                                    "    if (own != grouped) atomic_fetch_or_explicit(hits + 3, 0x80000000u, memory_order_relaxed);\n"
	                                    "    return 1u;\n}\n"
	                                  : ""));
	msl = std::move(out);
	return groups;
}

bool MslDropInputs(std::string& msl, uint32_t missing_inputs) {
	std::vector<Member> members;
	size_t              begin = 0, end = 0;
	if (!StructMembers(msl, "main0_in", members, begin, end)) return true; // no inputs at all
	size_t left   = members.size();
	bool   helper = false;
	for (size_t i = members.size(); i-- > 0;) {
		const auto& m    = members[i];
		const auto  line = msl.substr(m.line, m.length);
		const auto  at   = line.find("user(locn");
		if (at == std::string::npos) continue;
		const auto location = static_cast<uint32_t>(std::strtoul(line.c_str() + at + 9, nullptr, 10));
		if (location >= 32 || (missing_inputs >> location & 1u) == 0) continue;
		std::string zero = m.type + "(0)";
		if (m.type.starts_with("interpolant<")) {
			const auto comma = m.type.find(',');
			zero             = "psm_missing<" + m.type.substr(12, comma - 12) + ">()";
			helper           = true;
		}
		ReplaceAll(msl, end, "in." + m.name, zero);
		msl.erase(m.line, m.length);
		end -= m.length;
		left--;
	}
	if (left == 0) {
		// An empty [[stage_in]] struct is refused: drop the parameter too.
		for (const char* text: {"main0_in in [[stage_in]], ", "main0_in in [[stage_in]]"}) {
			const auto at = msl.find(text);
			if (at != std::string::npos) {
				msl.erase(at, std::strlen(text));
				break;
			}
		}
	}
	if (helper) {
		msl.insert(begin,
		           "template<typename T> struct psm_missing\n{\n"
		           "    T interpolate_at_center() const thread { return T(0); }\n"
		           "    T interpolate_at_centroid() const thread { return T(0); }\n"
		           "    T interpolate_at_sample(uint) const thread { return T(0); }\n"
		           "    T interpolate_at_offset(float2) const thread { return T(0); }\n};\n\n");
	}
	return true;
}

namespace {

// "float" 1 .. "float4" 4; 0: another type.
uint32_t FloatWidth(const std::string& type) {
	if (type == "float") return 1;
	return type.size() == 6 && type.starts_with("float") && type[5] >= '2' && type[5] <= '4' ? uint32_t(type[5] - '0') : 0u;
}

// The N of a member's "[[user(locnN)...]]"; -1: it has none. rest: what follows inside the brackets (", flat").
int UserLocation(const std::string& line, std::string* rest = nullptr) {
	const auto at = line.find("[[user(locn");
	if (at == std::string::npos) return -1;
	char*      end   = nullptr;
	const auto value = std::strtoul(line.c_str() + at + 11, &end, 10);
	const auto stop  = line.find("]]", at);
	if (*end != ')' || stop == std::string::npos || value >= 32) return -1;
	if (rest != nullptr) *rest = line.substr(static_cast<size_t>(end + 1 - line.c_str()), stop - static_cast<size_t>(end + 1 - line.c_str()));
	return static_cast<int>(value);
}

// The components of "in.<name>" that the text reads from `from` on (bit 0: x).
uint32_t ReadComponents(const std::string& msl, size_t from, const std::string& name, uint32_t width) {
	const auto what = "in." + name;
	uint32_t   mask = 0;
	for (size_t at = from; (at = msl.find(what, at)) != std::string::npos;) {
		const bool start = at == 0 || (!WordChar(msl[at - 1]) && msl[at - 1] != '.');
		at += what.size();
		if (!start || (at < msl.size() && WordChar(msl[at]))) continue;
		const uint32_t all = (1u << width) - 1u;
		if (width == 1 || at >= msl.size() || msl[at] != '.') {
			mask |= all;
			continue;
		}
		size_t   end   = at + 1;
		uint32_t found = 0;
		for (; end < msl.size() && WordChar(msl[end]); end++) {
			const auto c = std::string_view("xyzw").find(msl[end]);
			found |= c != std::string_view::npos && c < width ? 1u << c : ~0u;
		}
		mask |= found == 0 || found > all ? all : found;
	}
	return mask;
}

// ".x" .. ".w"; "" for a float.
std::string Component(uint32_t width, uint32_t c) {
	return width == 1 ? std::string() : std::string(".") + "xyzw"[c];
}

} // namespace

namespace {
// The function that starts with `entry` ("vertex main0_out main0("): where its parameters end and its body begins
// (behind "{\n"). False: there is none.
bool EntryPoint(const std::string& msl, const std::string& entry, size_t& parameters_end, size_t& body) {
	const auto at = msl.find(entry);
	if (at == std::string::npos || msl.find(entry, at + 1) != std::string::npos) return false;
	parameters_end = msl.find(")\n{\n", at);
	if (parameters_end == std::string::npos) return false;
	body = parameters_end + 4;
	return true;
}
} // namespace

bool MslWriteIds(std::string& vertex, std::string& pixel) {
	static const std::string VertexEntry = "vertex main0_out main0(", Out = "struct main0_out\n{\n",
	                         In = "struct main0_in\n{\n", Declared = "    main0_out out = {};\n", Number = "in.psm_id + psm_triangle";
	std::string v = vertex, p = pixel;
	size_t      end = 0, body = 0;
	if (!EntryPoint(v, VertexEntry, end, body) || v.find("[[buffer(5)]]") != std::string::npos) return false;
	const auto declared = v.find(Declared, body);
	if (declared == std::string::npos) return false;
	v.insert(declared + Declared.size(), "    out.psm_id = psm_ids[gl_InstanceIndex - gl_BaseInstance];\n");
	std::string more = ", constant uint* psm_ids [[buffer(5)]]";
	if (v.find("uint gl_InstanceIndex [[instance_id]]") == std::string::npos) more += ", uint gl_InstanceIndex [[instance_id]]";
	if (v.find("uint gl_BaseInstance [[base_instance]]") == std::string::npos) more += ", uint gl_BaseInstance [[base_instance]]";
	if (v[end - 1] == '(') more.erase(0, 2);
	v.insert(end, more);
	const auto out = v.find(Out);
	if (out == std::string::npos) return false;
	v.insert(out + Out.size(), "    uint psm_id [[user(psmid)]];\n");

	const bool        nothing    = p.find("fragment void main0(") != std::string::npos; // else outputs that the pass has no target for
	const std::string PixelEntry = nothing ? "fragment void main0(" : "fragment main0_out main0(";
	if (!EntryPoint(p, PixelEntry, end, body) || p.find("[[primitive_id]]") != std::string::npos || p.find("[[color(7)") != std::string::npos ||
	    (p.find("[[ early_fragment_tests ]]") != std::string::npos && p.find("discard_fragment()") != std::string::npos)) {
		return false;
	}
	const auto last = p.rfind("}\n"); // the function's own: it is the text's last
	if (last == std::string::npos || last < body || p[last - 1] != '\n') return false;
	std::string code = p.substr(body, last - body);
	if (nothing) {
		ReplaceAll(code, 0, "return;", "return psm_out { " + Number + " };");
		code += "    return psm_out { " + Number + " };\n";
	} else {
		const auto declared_out = code.find(Declared);
		if (declared_out == std::string::npos) return false;
		code.insert(declared_out + Declared.size(), "    out.psm_id = " + Number + ";\n");
	}
	p.replace(body, last - body, code);
	const bool inputs = p.find("main0_in in [[stage_in]]") != std::string::npos;
	p.insert(end, std::string(p[end - 1] == '(' ? "" : ", ") + (inputs ? "" : "main0_in in [[stage_in]], ") + "uint psm_triangle [[primitive_id]]");
	auto entry = p.find(PixelEntry);
	if (nothing) p.replace(entry, PixelEntry.size(), "fragment psm_out main0(");
	if (const auto tests = p.rfind("[[ early_fragment_tests ]] ", entry); tests != std::string::npos && tests + 27 == entry) entry = tests;
	p.insert(entry, std::string(inputs ? "" : "struct main0_in\n{\n    uint psm_id [[user(psmid), flat]];\n};\n\n") +
	                    (nothing ? "struct psm_out\n{\n    uint id [[color(7)]];\n};\n\n" : ""));
	if (!nothing) {
		const auto outputs = p.find(Out);
		if (outputs == std::string::npos) return false;
		p.insert(outputs + Out.size(), "    uint psm_id [[color(7)]];\n");
	}
	if (inputs) {
		const auto in = p.find(In);
		if (in == std::string::npos) return false;
		p.insert(in + In.size(), "    uint psm_id [[user(psmid), flat]];\n");
	}
	vertex = std::move(v);
	pixel  = std::move(p);
	return true;
}

bool MslOneInstance(std::string& vertex) {
	static const std::string Entry = "vertex main0_out main0(", Id = "uint gl_InstanceIndex [[instance_id]]";
	size_t                   end = 0, body = 0;
	if (!EntryPoint(vertex, Entry, end, body) || vertex.find("[[buffer(5)]]") != std::string::npos) return false;
	const auto id = vertex.find(Id);
	if (id == std::string::npos) return true; // all instances are alike
	if (id > end) return false;
	vertex.insert(body, "    uint gl_InstanceIndex = psm_instance;\n");
	vertex.replace(id, Id.size(), "constant uint& psm_instance [[buffer(5)]]");
	return true;
}

bool MslSwapOutputs(std::string& pixel, uint32_t a, uint32_t b) {
	const std::string first = "[[color(" + std::to_string(a) + ")]]", second = "[[color(" + std::to_string(b) + ")]]";
	if (a == b || pixel.find(second) == std::string::npos || pixel.find("), index(") != std::string::npos) return false;
	ReplaceAll(pixel, 0, first, "[[psm_color]]");
	ReplaceAll(pixel, 0, second, first);
	ReplaceAll(pixel, 0, "[[psm_color]]", second);
	return true;
}

bool MslLink(std::string& vertex, std::string& pixel, LinkStats* stats) {
	std::vector<Member> outputs, inputs;
	size_t              out_begin = 0, out_end = 0, in_begin = 0, in_end = 0;
	if (!StructMembers(vertex, "main0_out", outputs, out_begin, out_end) || !StructMembers(pixel, "main0_in", inputs, in_begin, in_end)) {
		return false;
	}
	// One way in and one way out of both.
	static const std::string Begin = "\n{\n", Declared = "    main0_out out = {};\n", Return = "    return out;\n";
	const auto vertex_entry = vertex.find("vertex main0_out main0(", out_end);
	const auto pixel_entry  = pixel.find(" main0(main0_in in [[stage_in]]", in_end);
	if (vertex_entry == std::string::npos || pixel_entry == std::string::npos) return false;
	const auto vertex_body = vertex.find(Begin, vertex_entry), pixel_body = pixel.find(Begin, pixel_entry);
	if (vertex_body == std::string::npos || pixel_body == std::string::npos) return false;
	const auto declared = vertex.find(Declared, vertex_body), returned = vertex.find(Return, vertex_body);
	if (declared == std::string::npos || returned == std::string::npos || returned < declared || vertex.find(" return", vertex_body) != returned + 3 ||
	    vertex.find(" return", returned + 4) != std::string::npos) {
		return false;
	}
	// What the pixel function reads, by the way it is interpolated.
	struct Input {
		const Member* member = nullptr;
		const Member* output = nullptr;
		uint32_t      width = 0, components = 0; // (a mask)
	};
	std::map<int, const Member*> written;
	for (const auto& m: outputs) {
		if (const int location = UserLocation(vertex.substr(m.line, m.length)); location >= 0 && FloatWidth(m.type) != 0) written[location] = &m;
	}
	std::vector<std::pair<std::string, std::vector<Input>>> ways;
	std::unordered_set<const Member*>                       stay; // outputs that inputs of another type read as they are
	LinkStats                                               s;
	for (const auto& m: inputs) {
		std::string way;
		const int   location = UserLocation(pixel.substr(m.line, m.length), &way);
		if (location < 0) {
			if (pixel.substr(m.line, m.length).find("[[user(") != std::string::npos) return false;
			continue; // (barycentrics)
		}
		const auto output = written.find(location);
		if (output == written.end()) return false;
		const auto width = FloatWidth(m.type);
		if (width == 0) {
			stay.insert(output->second); // interpolant<>: the function chooses the place itself
			continue;
		}
		Input input {&m, output->second, width, ReadComponents(pixel, pixel_body, m.name, width)};
		if (input.components >> FloatWidth(output->second->type) != 0) return false;
		s.slots_before++;
		s.components_before += width;
		auto at = std::ranges::find(ways, way, &std::pair<std::string, std::vector<Input>>::first);
		if (at == ways.end()) at = ways.insert(ways.end(), {way, {}});
		at->second.push_back(input);
	}
	// Component by component into the new parameters: whole ones first, then those that fill one up together.
	struct Part {
		const Input* input = nullptr;
		uint32_t     component = 0;
	};
	struct Slot {
		std::string       way;
		std::vector<Part> parts;
	};
	std::vector<Slot> slots;
	for (auto& [way, list]: ways) {
		std::vector<const Input*> sizes[5], order;
		for (const auto& input: list) sizes[std::popcount(input.components)].push_back(&input);
		const auto take = [&](uint32_t n) {
			order.push_back(sizes[n].front());
			sizes[n].erase(sizes[n].begin());
		};
		while (!sizes[4].empty()) take(4);
		while (!sizes[3].empty() && !sizes[1].empty()) take(3), take(1);
		while (!sizes[2].empty()) take(2);
		while (!sizes[1].empty()) take(1);
		while (!sizes[3].empty()) take(3);
		bool open = false;
		for (const auto* input: order) {
			for (uint32_t c = 0; c < 4; c++) {
				if ((input->components >> c & 1u) == 0) continue;
				if (!open || slots.back().parts.size() == 4) slots.push_back({way, {}});
				open = true;
				slots.back().parts.push_back({input, c});
				s.components_after++;
			}
		}
	}
	s.slots_after = static_cast<uint32_t>(slots.size());
	if (slots.empty() || (s.slots_after >= s.slots_before && s.components_after >= s.components_before)) return false;

	// Both structures get the new parameters in place of the old ones, which become plain variables.
	std::string in_fields, out_fields, fill, unpack;
	for (size_t n = 0; n < slots.size(); n++) {
		const auto&    slot  = slots[n];
		const uint32_t width = static_cast<uint32_t>(slot.parts.size());
		const auto     name = "psm_l" + std::to_string(n), type = "float" + (width == 1 ? std::string() : std::to_string(width));
		out_fields += "    " + type + " " + name + " [[user(psm" + std::to_string(n) + ")]];\n";
		in_fields += "    " + type + " " + name + " [[user(psm" + std::to_string(n) + ")" + slot.way + "]];\n";
		std::string value;
		for (uint32_t k = 0; k < width; k++) {
			const auto& [input, c] = slot.parts[k];
			value += (k == 0 ? "" : ", ") + ("psm_out." + input->output->name) + Component(FloatWidth(input->output->type), c);
			unpack += "    psm_in." + input->member->name + Component(input->width, c) + " = in." + name + Component(width, k) + ";\n";
		}
		fill += "    out." + name + " = " + (width == 1 ? value : type + "(" + value + ")") + ";\n";
	}
	const auto rewrite = [&](std::string& msl, const std::vector<Member>& members, const std::string& variables, const std::string& variable,
	                         const std::string& fields, const auto& moves) {
		std::string plain, kept;
		for (const auto& m: members) {
			if (moves(m)) plain += "    " + m.type + " " + m.name + ";\n";
			else kept += msl.substr(m.line, m.length);
		}
		const auto first = members.front().line, last = members.back().line + members.back().length;
		const auto begin = msl.rfind("struct ", first);
		for (const auto& m: members) {
			if (moves(m)) ReplaceAll(msl, last, variable + "." + m.name, "psm_" + variable + "." + m.name);
		}
		msl.replace(first, last - first, kept + fields);
		msl.insert(begin, "struct " + variables + "\n{\n" + plain + "};\n\n");
	};
	// (From the end of a text to its front: the places found above stay right.)
	vertex.insert(returned, fill);
	vertex.insert(declared + Declared.size(), "    psm_outputs psm_out = {};\n");
	pixel.insert(pixel_body + Begin.size(), "    psm_inputs psm_in = {};\n" + unpack);
	rewrite(vertex, outputs, "psm_outputs", "out", out_fields,
	        [&](const Member& m) { return UserLocation(vertex.substr(m.line, m.length)) >= 0 && FloatWidth(m.type) != 0 && !stay.contains(&m); });
	rewrite(pixel, inputs, "psm_inputs", "in", in_fields,
	        [&](const Member& m) { return UserLocation(pixel.substr(m.line, m.length)) >= 0 && FloatWidth(m.type) != 0; });
	if (stats != nullptr) *stats = s;
	return true;
}

namespace {

// A line "    name[index] = value;" of a text.
struct StoreLine {
	size_t      line = 0, length = 0; // ('\n' included)
	std::string index, value;
};
std::vector<StoreLine> StoresTo(const std::string& msl, const std::string& name) {
	std::vector<StoreLine> out;
	const auto             what = name + "[";
	for (size_t at = 0; (at = msl.find(what, at)) != std::string::npos; at += what.size()) {
		const auto line = msl.rfind('\n', at) + 1; // (npos + 1: 0)
		const auto eol  = msl.find('\n', at), close = msl.find("] = ", at);
		if (msl.find_first_not_of(' ', line) != at || eol == std::string::npos || close == std::string::npos || close > eol || msl[eol - 1] != ';') {
			continue;
		}
		out.push_back({line, eol + 1 - line, msl.substr(at + what.size(), close - at - what.size()), msl.substr(close + 4, eol - 1 - close - 4)});
	}
	return out;
}

// How often a text has "name[".
size_t Uses(const std::string& msl, const std::string& name) {
	const auto what  = name + "[";
	size_t     count = 0;
	for (size_t at = 0; (at = msl.find(what, at)) != std::string::npos; at += what.size()) {
		count += at == 0 || (!WordChar(msl[at - 1]) && msl[at - 1] != '.') ? 1 : 0;
	}
	return count;
}

// A mesh function's array of an output that only the copy at its end reads: without its stores, one element long;
// the copy ("spvV.name = name[spvVI];") becomes `copy` (""  : it is gone). False: something else reads it.
bool DropMeshArray(std::string& msl, const std::string& name, const std::string& variable, const std::string& index, const std::string& copy) {
	const auto stores  = StoresTo(msl, name);
	const auto source  = "        " + variable + "." + name + " = " + name + "[" + index + "];\n";
	const auto at      = msl.find(source);
	const auto declare = msl.find("    threadgroup ");
	if (at == std::string::npos || declare == std::string::npos || Uses(msl, name) != stores.size() + 2) { // (the copy, the declaration)
		return false;
	}
	std::string text = msl;
	text.replace(at, source.size(), copy);
	for (size_t i = stores.size(); i-- > 0;) { // (the stores are in front of the copy)
		if (stores[i].line > at) {
			return false;
		}
		text.erase(stores[i].line, stores[i].length);
	}
	uint32_t shrunk = 0; // the declaration, and the parameter of the function that stored it
	for (const auto& [before, after]: {std::pair<std::string, std::string> {" " + name + "[", "];\n"}, {"(&" + name + ")[", "]"}}) {
		for (size_t from = 0; (from = text.find(before, from)) != std::string::npos;) {
			const auto digits = from + before.size();
			const auto end    = text.find_first_not_of("0123456789", digits);
			from              = digits;
			if (end == std::string::npos || end == digits || text.compare(end, after.size(), after) != 0) {
				continue;
			}
			text.replace(digits, end - digits, "1");
			shrunk++;
		}
	}
	if (shrunk == 0) {
		return false;
	}
	msl = std::move(text);
	return true;
}

// What a primitive's output is made from, where that is its vertices' values in threadgroup memory: it is made at
// the end from those (the primitive's indices: spvI) instead of being kept for each. "": it is something else.
std::string LatePrimitiveValue(const std::string& msl, const std::string& name) {
	std::unordered_set<std::string> arrays; // in threadgroup memory
	const auto entry = msl.find("[[mesh]] void main0(");
	for (size_t at = entry; entry != std::string::npos && (at = msl.find("\n    threadgroup ", at)) != std::string::npos; at++) {
		const auto eol = msl.find('\n', at + 1), open = msl.find('[', at);
		if (eol != std::string::npos && open != std::string::npos && open < eol) {
			const auto space = msl.rfind(' ', open);
			arrays.insert(msl.substr(space + 1, open - space - 1));
		}
	}
	std::string result;
	for (const auto& store: StoresTo(msl, name)) {
		const auto what = "gl_PrimitiveTriangleIndicesEXT[" + store.index + "] = uint3(";
		const auto at   = msl.find(what);
		const auto end  = at != std::string::npos ? msl.find(");\n", at) : at;
		if (end == std::string::npos) {
			return {};
		}
		std::string value = store.value, corners = msl.substr(at + what.size(), end - at - what.size());
		for (const char* corner: {"x", "y", "z"}) {
			const auto comma = corners.find(", ");
			const auto word  = corners.substr(0, comma);
			if (word.empty() || !std::ranges::all_of(word, WordChar) || (comma == std::string::npos) != (*corner == 'z')) {
				return {};
			}
			ReplaceAll(value, 0, word, std::string("spvI.") + corner);
			corners = comma != std::string::npos ? corners.substr(comma + 2) : std::string();
		}
		if (!result.empty() && value != result) {
			return {};
		}
		result = std::move(value);
	}
	// Nothing in it but those arrays at those indices.
	for (size_t at = 0; at < result.size();) {
		if (!WordChar(result[at])) {
			at++;
			continue;
		}
		auto end = at;
		while (end < result.size() && WordChar(result[end])) end++;
		const auto word   = result.substr(at, end - at);
		const bool member = at > 0 && result[at - 1] == '.';
		const bool array  = arrays.contains(word) && result.compare(end, 6, "[spvI.") == 0;
		const bool type   = word == "as_type" || word == "spvI" || FloatWidth(word) != 0 || word == "uint" || word == "uint2" || word == "uint3" || word == "uint4";
		if (!member && !array && !type) {
			return {};
		}
		at = end;
	}
	return result;
}

} // namespace

bool MeshEntrySizesOn() { // NPS5_PSM_MESH_ENTRY_SIZES (default off; PPSA03671 profile row)
	static const bool on = [] {
		const char* value = std::getenv("NPS5_PSM_MESH_ENTRY_SIZES");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

uint32_t MslDeclareEntrySizes(std::string& msl, std::span<const std::pair<std::string, uint32_t>> sizes) {
	const auto main_at = msl.find(" main0(");
	const auto body    = main_at == std::string::npos ? main_at : msl.find("\n{\n", main_at);
	if (body == std::string::npos) return 0;
	const auto used_as_word = [&](const std::string& name, size_t from, size_t to) {
		for (size_t at = from; (at = msl.find(name, at)) != std::string::npos && at < to; at += name.size()) {
			const bool start = at == 0 || (!WordChar(msl[at - 1]) && msl[at - 1] != '.');
			const bool end   = at + name.size() >= msl.size() || !WordChar(msl[at + name.size()]);
			if (start && end) return true;
		}
		return false;
	};
	std::string lines;
	uint32_t    added = 0;
	for (const auto& [name, slot]: sizes) {
		if (name.empty() || used_as_word(name, main_at, body) ||                  // a parameter of the entry
		    msl.find("constant uint* " + name + " = ", body) != std::string::npos || // declared in its body
		    !used_as_word(name, body, msl.size())) {
			continue;
		}
		lines += "    constant uint* " + name + " = &spvDescriptorSet0.spvBufferSizeConstants[" + std::to_string(slot) + "];\n";
		added++;
	}
	msl.insert(body + 3, lines);
	return added;
}

bool MslMeshClipDistance(std::string& msl) {
	// SPIRV-Cross declares a mesh output's per-vertex block member with the array's own dimensions in front
	// ("float gl_ClipDistance [[clip_distance]] [32][1];": vertices, then distances), which Metal refuses, and it
	// leaves the member out of the copy into the vertex. One vertex's member is the distances alone.
	static const std::string Mark = " [[clip_distance]] [";
	const auto               block = msl.find("struct spvPerVertex");
	const auto               open  = block != std::string::npos ? msl.find("\n{\n", block) : block;
	const auto               close = open != std::string::npos ? msl.find("\n};", open) : open;
	if (close == std::string::npos) return false;
	const auto mark = msl.find(Mark, open);
	if (mark == std::string::npos || mark > close) return false;
	const auto line = msl.rfind('\n', mark) + 1, eol = msl.find('\n', mark);
	const auto name_end = mark, name_begin = msl.rfind(' ', name_end - 1) + 1;
	const auto first = mark + Mark.size();
	const auto vertices_end = msl.find_first_not_of("0123456789", first);
	if (name_begin <= line + 6 || msl.compare(line, name_begin - line, "    float ") != 0 || vertices_end == first ||
	    vertices_end == std::string::npos || msl.compare(vertices_end, 2, "][") != 0) {
		return false;
	}
	const auto count_begin = vertices_end + 2;
	const auto count_end   = msl.find_first_not_of("0123456789", count_begin);
	if (count_end == count_begin || count_end == std::string::npos || msl.compare(count_end, 2, "];") != 0 || count_end + 2 != eol) {
		return false;
	}
	const auto name  = msl.substr(name_begin, name_end - name_begin);
	const auto count = msl.substr(count_begin, count_end - count_begin);
	static const std::string Make = "        spvPerVertex spvV = {};\n";
	const auto               make = msl.find(Make, close);
	if (make == std::string::npos || msl.find("spvV." + name, make) != std::string::npos) return false; // (a copy is there)
	// (the copy goes in first: it is after the declaration)
	msl.insert(make + Make.size(), "        for (uint spvC = 0u; spvC < " + count + "u; spvC++) spvV." + name + "[spvC] = " + name + "[spvVI][spvC];\n");
	msl.erase(first, count_begin - first);
	return true;
}

bool MslFitMesh(std::string& msl, uint32_t pixel_inputs) {
	std::vector<Member> vertex, primitive;
	size_t              begin = 0, end = 0;
	if (!StructMembers(msl, "spvPerVertex", vertex, begin, end) || !StructMembers(msl, "spvPerPrimitive", primitive, begin, end)) {
		return false;
	}
	std::string text    = msl;
	bool        changed = false;
	const auto  drop    = [&](const Member& m, const std::string& line, const char* variable, const char* index) {
		const auto at = text.find(line);
		if (at == std::string::npos || !DropMeshArray(text, m.name, variable, index, "")) {
			return false;
		}
		text.erase(text.find(line), line.size());
		changed = true;
		return true;
	};
	for (const auto& m: vertex) {
		const auto line = msl.substr(m.line, m.length);
		if (const int location = UserLocation(line); location >= 0 && (pixel_inputs >> location & 1u) == 0) {
			(void)drop(m, line, "spvV", "spvVI");
		}
	}
	static const std::string Begin = "        spvPerPrimitive spvP = {};\n", Corners = "        const uint3 spvI = gl_PrimitiveTriangleIndicesEXT[spvPI];\n";
	size_t left = primitive.size();
	for (const auto& m: primitive) {
		const auto line     = msl.substr(m.line, m.length);
		const int  location = UserLocation(line);
		if (location < 0) {
			continue;
		}
		if ((pixel_inputs >> location & 1u) == 0) {
			left -= left > 1 && drop(m, line, "spvP", "spvPI") ? 1 : 0;
			continue;
		}
		const auto value = LatePrimitiveValue(text, m.name);
		const auto at    = text.find(Begin);
		if (value.empty() || at == std::string::npos || !DropMeshArray(text, m.name, "spvP", "spvPI", "        spvP." + m.name + " = " + value + ";\n")) {
			continue;
		}
		if (text.find(Corners) == std::string::npos) {
			text.insert(text.find(Begin) + Begin.size(), Corners);
		}
		changed = true;
	}
	if (changed) {
		msl = std::move(text);
	}
	return changed;
}

bool MslCallNodeTest(std::string& msl) {
	const std::string inlined = "static inline __attribute__((always_inline))\nuint4 bvh_node_test(";
	const auto        at      = msl.find(inlined);
	if (at == std::string::npos) return false;
	msl.replace(at, inlined.size(), "static __attribute__((noinline))\nuint4 bvh_node_test(");
	return true;
}

// ShaderFlagNoDepthExport: the text's depth export becomes a local that nothing reads. (SPIRV-Cross's
// mask_stage_output_by_builtin left the guest texts' writes to an undeclared gl_FragDepth: wv120.) True: there was one.
bool MslDropDepthExport(std::string& msl) {
	const auto member = msl.find("    float gl_FragDepth [[depth(");
	if (member == std::string::npos) return false;
	const auto end = msl.find('\n', member);
	if (end == std::string::npos) return false;
	msl.erase(member, end + 1 - member);
	const std::string decl = "main0_out out = {};";
	if (const auto at = msl.find(decl); at != std::string::npos) msl.insert(at + decl.size(), "\n    float psm_frag_depth = 0.0;");
	const std::string use = "out.gl_FragDepth";
	for (size_t at = msl.find(use); at != std::string::npos; at = msl.find(use, at)) {
		msl.replace(at, use.size(), "psm_frag_depth");
	}
	return true;
}

uint32_t MslCallHelpers(std::string& msl, size_t min_bytes) {
	if (msl.size() < min_bytes) return 0;
	const std::string inlined = "static inline __attribute__((always_inline))\n", called = "static __attribute__((noinline))\n";
	const auto        helper  = [](std::string_view name) {
                return name == "get_bda_pointer" || name == "bda_read_dword" || name == "psm_ptr_table" || name == "bvh_node_test" || name.starts_with("indirect_");
	};
	uint32_t changed = 0;
	for (size_t at = 0; (at = msl.find(inlined, at)) != std::string::npos;) {
		// "<type> <name>(" on the next line
		const size_t line = at + inlined.size(), open = msl.find('(', line), eol = msl.find('\n', line);
		if (open == std::string::npos || open > eol) {
			at = line;
			continue;
		}
		const size_t space = msl.rfind(' ', open);
		if (space == std::string::npos || space < line || !helper(std::string_view(msl).substr(space + 1, open - space - 1))) {
			at = line;
			continue;
		}
		msl.replace(at, inlined.size(), called);
		at += called.size();
		changed++;
	}
	return changed;
}

bool MslRectList(std::string& msl) {
	std::vector<Member> members;
	size_t              begin = 0, end = 0;
	if (!StructMembers(msl, "main0_out", members, begin, end)) return false;
	const std::string start = "vertex main0_out main0(";
	const auto        at    = msl.find(start);
	if (at == std::string::npos) return false;
	const auto eol = msl.find('\n', at);
	const auto close = msl.rfind(')', eol);
	if (eol == std::string::npos || close == std::string::npos || close < at) return false;
	const auto params = msl.substr(at + start.size(), close - at - start.size());
	if (params.find("[[stage_in]]") != std::string::npos) return false;
	// Parameters, split at the commas outside brackets.
	std::vector<std::string> list;
	int                      depth = 0;
	std::string              item;
	for (const char c: params) {
		if (c == '(' || c == '[' || c == '<') depth++;
		if (c == ')' || c == ']' || c == '>') depth--;
		if (c == ',' && depth == 0) {
			list.push_back(item);
			item.clear();
			continue;
		}
		if (item.empty() && c == ' ') continue;
		item += c;
	}
	if (!item.empty()) list.push_back(item);
	std::string inner, outer, args[2]; // args: around the vertex id
	bool        has_id = false;
	for (const auto& p: list) {
		const auto attr = p.find(" [[");
		if (attr == std::string::npos) return false;
		const auto plain = p.substr(0, attr);
		const auto name  = plain.substr(plain.find_last_of(' ') + 1);
		if (!inner.empty()) inner += ", ";
		inner += plain;
		const auto which = has_id ? 1 : 0;
		if (p.find("[[vertex_id]]") != std::string::npos) {
			has_id = true;
			continue;
		}
		args[which] += which == 0 ? name + ", " : ", " + name;
		outer += p + ", ";
	}
	if (!has_id && !args[0].empty()) args[0].resize(args[0].size() - 2);
	outer += "uint psm_vid [[vertex_id]]";
	msl.replace(at, close - at, "static inline __attribute__((always_inline)) main0_out psm_guest_vertex(" + inner);
	const auto call = [&](const std::string& id) {
		return "psm_guest_vertex(" + args[0] + (has_id ? id : std::string()) + args[1] + ")";
	};
	std::string text = "\nvertex main0_out main0(" + outer + ")\n{\n"
	    "    const uint psm_base = 3u * (psm_vid / 6u);\n"
	    "    const uint psm_c = psm_vid % 6u;\n"
	    "    main0_out psm_p[3];\n";
	for (uint32_t n = 0; n < 3; n++) {
		text += "    psm_p[" + std::to_string(n) + "] = " + call("psm_base + " + std::to_string(n) + "u") + ";\n";
	}
	text += "    if (psm_c < 3u) return psm_p[psm_c];\n"
	        "    uint psm_i = 0u;\n"
	        "    for (uint n = 0u; n < 3u; n++)\n    {\n"
	        "        const float2 a = psm_p[n].gl_Position.xy, b = psm_p[(n + 1u) % 3u].gl_Position.xy, "
	        "c = psm_p[(n + 2u) % 3u].gl_Position.xy;\n"
	        "        if ((a.x == b.x && a.y == c.y) || (a.y == b.y && a.x == c.x)) { psm_i = n; break; }\n"
	        "    }\n"
	        "    const uint psm_j = (psm_i + 1u) % 3u, psm_k = (psm_i + 2u) % 3u;\n"
	        "    if (psm_c == 3u) return psm_p[psm_k];\n"
	        "    main0_out psm_o = psm_p[psm_j];\n"
	        "    if (psm_c == 4u) return psm_o;\n";
	for (const auto& m: members) {
		if (!m.type.starts_with("float") || m.name == "gl_ClipDistance") continue;
		text += "    psm_o." + m.name + " = psm_o." + m.name + " + psm_p[psm_k]." + m.name +
		        " - psm_p[psm_i]." + m.name + ";\n";
	}
	text += "    return psm_o;\n}\n";
	msl += text;
	return true;
}

// -------------------------------------------------------------------------------------------------
// Reflection bytes

namespace {

template <typename T>
void Put(std::vector<uint8_t>& out, const T& value) {
	const auto* p = reinterpret_cast<const uint8_t*>(&value);
	out.insert(out.end(), p, p + sizeof(T));
}

struct Reader {
	std::span<const uint8_t> bytes;
	size_t                   at = 0;
	bool                     ok = true;
	template <typename T>
	void Get(T& value) {
		if (!ok || bytes.size() - at < sizeof(T)) {
			ok = false;
			return;
		}
		std::memcpy(&value, bytes.data() + at, sizeof(T));
		at += sizeof(T);
	}
};

// Everything but the vectors.
template <typename Refl, typename Visit>
void VisitPlain(Refl& r, Visit&& visit) {
	visit(r.stage);
	visit(r.slot_count);
	visit(r.sizes_slot);
	visit(r.uses_push);
	visit(r.uses_bindless);
	visit(r.uses_bda);
	visit(r.writes_memory);
	visit(r.early_tests);
	visit(r.writes_depth);
	visit(r.has_discard);
	for (auto& v: r.workgroup) visit(v);
	visit(r.attributes);
	for (auto& v: r.attribute_type) visit(v);
	for (auto& v: r.color_type) visit(v);
	visit(r.input_locations);
	visit(r.output_locations);
	visit(r.dual_source);
	visit(r.mesh_vertices);
	visit(r.mesh_primitives);
}

} // namespace

std::vector<uint8_t> EncodeReflection(const ShaderReflection& refl) {
	std::vector<uint8_t> out;
	VisitPlain(refl, [&](const auto& v) { Put(out, v); });
	Put(out, static_cast<uint32_t>(refl.bindings.size()));
	for (const auto& b: refl.bindings) {
		Put(out, b.kind);
		Put(out, b.cls);
		Put(out, b.slot);
		Put(out, b.count);
	}
	if (refl.loop_words != 0) Put(out, refl.loop_words); // (after all the rest: caches made without it read the same)
	return out;
}

bool DecodeReflection(std::span<const uint8_t> bytes, ShaderReflection& refl) {
	Reader r {bytes};
	refl.loop_words = 0;
	VisitPlain(refl, [&](auto& v) { r.Get(v); });
	uint32_t count = 0;
	r.Get(count);
	if (!r.ok || count > KindCount) return false;
	refl.bindings.resize(count);
	for (auto& b: refl.bindings) {
		r.Get(b.kind);
		r.Get(b.cls);
		r.Get(b.slot);
		r.Get(b.count);
	}
	if (r.ok && r.at + sizeof(uint32_t) == bytes.size()) r.Get(refl.loop_words);
	return r.ok && r.at == bytes.size();
}

} // namespace Libs::Graphics::Psm
