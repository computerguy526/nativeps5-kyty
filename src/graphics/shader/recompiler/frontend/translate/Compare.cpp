#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/frontend/translate/F64IntCompare.h"
#include "graphics/shader/recompiler/frontend/translate/Translator.h"

#include <bit>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler::Frontend {

namespace {

// F64IntCompare's operations as IR.
struct IrOps {
	using U32 = IR::U32;
	using U1  = IR::U1;
	IR::IREmitter& ir;
	U32 And(U32 a, U32 b) { return ir.BitwiseAnd(a, b); }
	U1  Eq(U32 a, U32 b) { return ir.IEqual(a, b); }
	U1  Ne(U32 a, U32 b) { return ir.INotEqual(a, b); }
	U1  Ult(U32 a, U32 b) { return ir.ULessThan(a, b); }
	U1  Ugt(U32 a, U32 b) { return ir.UGreaterThan(a, b); }
	U1  LAnd(U1 a, U1 b) { return ir.LogicalAnd(a, b); }
	U1  LOr(U1 a, U1 b) { return ir.LogicalOr(a, b); }
	U1  LNot(U1 a) { return ir.LogicalNot(a); }
	U32 K(uint32_t v) { return U32(IR::Value(v)); }
};

// The F64IntCompare kind of an F64 compare opcode; -1: not one.
int F64Kind(IR::ValueOpcode opcode) {
	using K = F64IntCompare::Kind;
	switch (opcode) {
		case IR::ValueOpcode::FPOrdEqual64: return int(K::OrdEq);
		case IR::ValueOpcode::FPOrdNotEqual64: return int(K::OrdNe);
		case IR::ValueOpcode::FPOrdLessThan64: return int(K::OrdLt);
		case IR::ValueOpcode::FPOrdLessThanEqual64: return int(K::OrdLe);
		case IR::ValueOpcode::FPOrdGreaterThan64: return int(K::OrdGt);
		case IR::ValueOpcode::FPOrdGreaterThanEqual64: return int(K::OrdGe);
		case IR::ValueOpcode::FPUnordEqual64: return int(K::UnordEq);
		case IR::ValueOpcode::FPUnordNotEqual64: return int(K::UnordNe);
		case IR::ValueOpcode::FPUnordLessThan64: return int(K::UnordLt);
		case IR::ValueOpcode::FPUnordLessThanEqual64: return int(K::UnordLe);
		case IR::ValueOpcode::FPUnordGreaterThan64: return int(K::UnordGt);
		case IR::ValueOpcode::FPUnordGreaterThanEqual64: return int(K::UnordGe);
		default: return -1;
	}
}

} // namespace

IR::U1 Translator::F64IntCompareOf(const Decoder::Instruction& inst, int kind) {
	const auto a = ReadF64Pair(inst.src0);
	const auto b = ReadF64Pair(inst.src1);
	IrOps      ops {ir};
	F64IntCompare::Compare<IrOps> compare {ops};
	return compare(static_cast<F64IntCompare::Kind>(kind), a[1], a[0], b[1], b[0]);
}

void Translator::EmitCompareResult(const Decoder::Instruction& inst, IR::U1 value, bool scalar,
                                   bool cmpx) {
	if (scalar) {
		ir.SetScc(value);
		return;
	}
	const auto masked = ir.LogicalAnd(ir.GetExec(), value);
	if (cmpx) {
		const auto mask = VectorMask(masked);
		ir.SetExec(masked);
		ir.SetExecLo(mask[0]);
		ir.SetExecHi(mask[1]);
		return;
	}
	WriteMask(inst.dst, masked);
}

void Translator::EmitCompareConstant(const Decoder::Instruction& inst, bool value, bool scalar,
                                     bool cmpx) {
	EmitCompareResult(inst, IR::U1(IR::Value(value)), scalar, cmpx);
}

void Translator::EmitIntegerCompare(const Decoder::Instruction& inst, IR::ValueOpcode opcode,
                                    IR::Type type, bool scalar, bool cmpx, bool swap_operands) {
	// The equality compares share their IR opcode with the unsigned ones.
	const bool signed_64 = opcode == IR::ValueOpcode::SLessThan64 ||
	                       opcode == IR::ValueOpcode::SLessThanEqual64 ||
	                       inst.opcode == Decoder::Opcode::V_CMP_EQ_I64 ||
	                       inst.opcode == Decoder::Opcode::V_CMPX_EQ_I64 ||
	                       inst.opcode == Decoder::Opcode::V_CMP_NE_I64 ||
	                       inst.opcode == Decoder::Opcode::V_CMPX_NE_I64;
	const auto read = [&](const Decoder::Operand& operand) {
		// RDNA2 expands signed 64-bit integer literals by sign extension.
		if (signed_64 && operand.kind == Decoder::OperandKind::LiteralConstant) {
			return IR::Value(static_cast<uint64_t>(
			    static_cast<int64_t>(std::bit_cast<int32_t>(operand.value))));
		}
		return ReadOperand(operand, type);
	};
	auto lhs = read(inst.src0);
	auto rhs = read(inst.src1);
	if (swap_operands) {
		std::swap(lhs, rhs);
	}
	EmitCompareResult(inst, IR::U1(ir.Emit(opcode, {lhs, rhs})), scalar, cmpx);
}

void Translator::EmitInteger16Compare(const Decoder::Instruction& inst, IR::ValueOpcode opcode,
                                      bool signed_value, bool cmpx) {
	const auto lhs = ReadU16AsU32(inst.src0, signed_value);
	const auto rhs = ReadU16AsU32(inst.src1, signed_value);
	EmitCompareResult(inst, IR::U1(ir.Emit(opcode, {lhs, rhs})), false, cmpx);
}

void Translator::EmitFloatCompare(const Decoder::Instruction& inst, IR::ValueOpcode opcode,
                                  bool half, bool cmpx) {
	const auto type = IR::ArgTypeOf(opcode, 0);
	if (const int kind = F64Kind(opcode); type == IR::Type::F64 && kind >= 0 && GetCodegenOptions().f64_int_compare) {
		EmitCompareResult(inst, F64IntCompareOf(inst, kind), false, cmpx);
		return;
	}
	const auto lhs =
	    half ? IR::Value(ReadF16AsF32(inst.src0)) : ReadOperand(inst.src0, type);
	const auto rhs =
	    half ? IR::Value(ReadF16AsF32(inst.src1)) : ReadOperand(inst.src1, type);
	const IR::FPCompareFlags flags{
	    .flush_input_denorms = !half && type == IR::Type::F32 && flush_f32_inputs};
	EmitCompareResult(inst, IR::U1(ir.Emit(opcode, {lhs, rhs}, flags)), false, cmpx);
}

void Translator::EmitFloatOrderedCompare(const Decoder::Instruction& inst, bool ordered, bool cmpx,
                                         IR::Type type) {
	// V_CMP_U_F16 (b1f154a21): F16 operands are widened to F32 for the NaN test.
	if (type == IR::Type::F64 && GetCodegenOptions().f64_int_compare) {
		const auto kind = ordered ? F64IntCompare::Kind::Ordered : F64IntCompare::Kind::Unordered;
		EmitCompareResult(inst, F64IntCompareOf(inst, int(kind)), false, cmpx);
		return;
	}
	const auto is_nan_op =
	    type == IR::Type::F64 ? IR::ValueOpcode::FPIsNan64 : IR::ValueOpcode::FPIsNan32;
	// reprofix: BOTH operands are read before either NaN test, the emission order of every earlier
	// release. The IR value numbering (so the MSL text, so the sha256 of every verified Metal
	// override row) depends on it: reading src1 after isnan(src0) moved a BitCast past an IsNan and
	// broke reproduction of 263 of 553 verified rows.
	const auto read = [&](const Decoder::Operand& operand) {
		return type == IR::Type::F16 ? IR::Value(ReadF16AsF32(operand))
		                             : ReadOperand(operand, type);
	};
	const auto lhs       = read(inst.src0);
	const auto rhs       = read(inst.src1);
	const auto lhs_nan   = IR::U1(ir.Emit(is_nan_op, {lhs}));
	const auto unordered = ir.LogicalOr(lhs_nan, IR::U1(ir.Emit(is_nan_op, {rhs})));
	EmitCompareResult(inst, ordered ? ir.LogicalNot(unordered) : unordered, false, cmpx);
}

void Translator::EmitFloatClassCompare(const Decoder::Instruction& inst, bool cmpx, bool half) {
	const auto value = half ? IR::Value(Read16LaneBits(inst.src0, false))
	                        : ReadOperand(inst.src0, IR::Type::F32);
	const auto mask = half ? IR::Value(Read16LaneBits(inst.src1, false))
	                      : ReadOperand(inst.src1, IR::Type::U32);
	const auto opcode = half ? IR::ValueOpcode::FPCmpClass16 : IR::ValueOpcode::FPCmpClass32;
	EmitCompareResult(inst, IR::U1(ir.Emit(opcode, {value, mask})), false, cmpx);
}

} // namespace Libs::Graphics::ShaderRecompiler::Frontend
