#ifndef KYTY_TESTS_PSM_CORPUS_SPIRV_F64_H_
#define KYTY_TESTS_PSM_CORPUS_SPIRV_F64_H_

// Which SPIR-V instructions of a module make or take 64-bit floats (Metal has no double: "'double' is not supported in
// Metal"). Pure, header only; for psm_guest_tool translate --hash (F64 census of a kernel) and tests/psm/spirv_f64_test.cpp.

#include <cstdint>
#include <map>
#include <set>
#include <span>

namespace Libs::Graphics::Psm::SpirvF64 {

constexpr uint16_t OpTypeFloat = 22, OpTypeVector = 23, OpTypePointer = 32, OpConstant = 43, OpConstantComposite = 44;

struct Census {
	std::map<uint16_t, uint32_t> results;  // opcode -> instructions whose result type is f64 (scalar or vector)
	std::map<uint16_t, uint32_t> operands; // opcode -> instructions with a non-f64 result that read an f64 value (compares, converts)
	bool                         has_type = false;
	[[nodiscard]] uint32_t       Total() const {
		uint32_t n = 0;
		for (const auto& [op, c]: results) n += c;
		for (const auto& [op, c]: operands) n += c;
		return n;
	}
};

// Type declarations (OpTypeVoid 19 .. OpTypeForwardPointer 39) have their result id at word 1. Any other instruction whose
// word 1 is a declared type has a result type (word 1) and a result id (word 2).
[[nodiscard]] constexpr bool IsTypeDecl(uint16_t op) { return op >= 19 && op <= 39; }

[[nodiscard]] inline Census Count(std::span<const uint32_t> words) {
	Census out;
	if (words.size() < 5) return out;
	std::set<uint32_t> types, f64_types, f64_values;
	for (size_t i = 5; i < words.size();) {
		const uint16_t op = static_cast<uint16_t>(words[i] & 0xffffu);
		const uint32_t n  = words[i] >> 16u;
		if (n == 0 || i + n > words.size()) break;
		const auto in = words.subspan(i, n);
		if (IsTypeDecl(op) && n >= 2) types.insert(in[1]);
		if (op == OpTypeFloat && n >= 3 && in[2] == 64) {
			f64_types.insert(in[1]);
			out.has_type = true;
		} else if (op == OpTypeVector && n >= 3 && f64_types.contains(in[2])) {
			f64_types.insert(in[1]);
		} else if ((op == OpConstant || op == OpConstantComposite) && n >= 3 && f64_types.contains(in[1])) {
			f64_values.insert(in[2]);
		} else if (!IsTypeDecl(op) && n >= 3 && types.contains(in[1])) {
			if (f64_types.contains(in[1])) {
				f64_values.insert(in[2]);
				out.results[op]++;
			} else {
				for (uint32_t k = 3; k < n; k++) {
					if (f64_values.contains(in[k])) {
						out.operands[op]++;
						break;
					}
				}
			}
		}
		i += n;
	}
	return out;
}

// A few opcode names for the census lines (the rest print as numbers).
[[nodiscard]] inline const char* Name(uint16_t op) {
	switch (op) {
		case 12: return "ExtInst";
		case 57: return "FunctionCall";
		case 61: return "Load";
		case 79: return "VectorShuffle";
		case 80: return "CompositeConstruct";
		case 81: return "CompositeExtract";
		case 109: return "ConvertFToU";
		case 110: return "ConvertFToS";
		case 111: return "ConvertSToF";
		case 112: return "ConvertUToF";
		case 115: return "FConvert";
		case 124: return "Bitcast";
		case 127: return "FNegate";
		case 129: return "FAdd";
		case 131: return "FSub";
		case 133: return "FMul";
		case 136: return "FDiv";
		case 141: return "FMod";
		case 156: return "IsNan";
		case 157: return "IsInf";
		case 169: return "Select";
		case 180: return "FOrdEqual";
		case 182: return "FOrdNotEqual";
		case 184: return "FOrdLessThan";
		case 186: return "FOrdGreaterThan";
		case 188: return "FOrdLessThanEqual";
		case 190: return "FOrdGreaterThanEqual";
		case 183: return "FUnordNotEqual";
		case 245: return "Phi";
		default: return nullptr;
	}
}

} // namespace Libs::Graphics::Psm::SpirvF64

#endif // KYTY_TESTS_PSM_CORPUS_SPIRV_F64_H_
