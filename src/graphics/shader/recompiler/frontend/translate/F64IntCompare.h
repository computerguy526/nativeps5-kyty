#ifndef KYTY_GRAPHICS_SHADER_RECOMPILER_FRONTEND_TRANSLATE_F64INTCOMPARE_H_
#define KYTY_GRAPHICS_SHADER_RECOMPILER_FRONTEND_TRANSLATE_F64INTCOMPARE_H_

// KYTY_F64_INT_COMPARE=1 (default off): V_CMP_*_F64 / V_CMPX_*_F64 / V_CMP_O/U_F64 compare the two 64-bit IEEE patterns with
// 32-bit integer operations on their halves instead of OpFOrd*/OpFUnord* on doubles. Metal has no double ("'double' is not
// supported in Metal": Wolverine PPSA03671 RT kernel ba1a956430ad56db compares a register pair with 0.0 by V_CMP_EQ_F64), and the
// compare needs no arithmetic, so the result is exact: NaN unordered, +0 == -0, sign-magnitude order. Source modifiers (abs, neg)
// are applied to the high word before, as for the double path.
//
// One template for both users: the translator instantiates it with IR emitter operations, tests/psm/f64_int_compare_test.cpp
// with plain integers (checked against the host's double compares).

#include <cstdint>

namespace Libs::Graphics::ShaderRecompiler::Frontend::F64IntCompare {

enum class Kind : uint8_t {
	OrdEq, OrdNe, OrdLt, OrdLe, OrdGt, OrdGe, // false if either is NaN
	UnordEq, UnordNe, UnordLt, UnordLe, UnordGt, UnordGe, // true if either is NaN
	Ordered, Unordered, // V_CMP_O_F64 / V_CMP_U_F64
};

// Ops: U32 / U1 value types and And(u32,u32) Eq Ne Ult Ugt (u32,u32 -> u1), LAnd LOr (u1,u1), LNot(u1), K(uint32_t) -> u32.
template <typename Ops>
struct Compare {
	using U32 = typename Ops::U32;
	using U1  = typename Ops::U1;
	Ops& o;

	U1 IsNan(U32 hi, U32 lo) {
		const U32 mag = o.And(hi, o.K(0x7fffffffu));
		return o.LOr(o.Ugt(mag, o.K(0x7ff00000u)), o.LAnd(o.Eq(mag, o.K(0x7ff00000u)), o.Ne(lo, o.K(0u))));
	}
	U1 IsZero(U32 hi, U32 lo) { return o.LAnd(o.Eq(o.And(hi, o.K(0x7fffffffu)), o.K(0u)), o.Eq(lo, o.K(0u))); }
	U1 Negative(U32 hi) { return o.Ne(o.And(hi, o.K(0x80000000u)), o.K(0u)); }
	// (ah, al) < (bh, bl) as unsigned 64-bit numbers
	U1 Below(U32 ah, U32 al, U32 bh, U32 bl) { return o.LOr(o.Ult(ah, bh), o.LAnd(o.Eq(ah, bh), o.Ult(al, bl))); }

	// a < b for two non-NaN patterns
	U1 Less(U32 ah, U32 al, U32 bh, U32 bl) {
		const U1 both_zero = o.LAnd(IsZero(ah, al), IsZero(bh, bl));
		const U1 an = Negative(ah), bn = Negative(bh);
		// signs differ: a < b iff a is the negative one; both positive: magnitude order; both negative: reversed
		const U1 differ = o.LAnd(o.LOr(an, bn), o.LNot(o.LAnd(an, bn)));
		const U1 by_sign = o.LAnd(differ, an);
		const U1 pos     = o.LAnd(o.LAnd(o.LNot(an), o.LNot(bn)), Below(ah, al, bh, bl));
		const U1 neg     = o.LAnd(o.LAnd(an, bn), Below(bh, bl, ah, al));
		return o.LAnd(o.LNot(both_zero), o.LOr(by_sign, o.LOr(pos, neg)));
	}
	// a == b for two non-NaN patterns
	U1 Equal(U32 ah, U32 al, U32 bh, U32 bl) {
		return o.LOr(o.LAnd(o.Eq(ah, bh), o.Eq(al, bl)), o.LAnd(IsZero(ah, al), IsZero(bh, bl)));
	}

	U1 operator()(Kind kind, U32 ah, U32 al, U32 bh, U32 bl) {
		const U1 unordered = o.LOr(IsNan(ah, al), IsNan(bh, bl));
		const U1 ordered   = o.LNot(unordered);
		switch (kind) {
			case Kind::Ordered: return ordered;
			case Kind::Unordered: return unordered;
			case Kind::OrdEq: return o.LAnd(ordered, Equal(ah, al, bh, bl));
			case Kind::OrdNe: return o.LAnd(ordered, o.LNot(Equal(ah, al, bh, bl)));
			case Kind::OrdLt: return o.LAnd(ordered, Less(ah, al, bh, bl));
			case Kind::OrdGt: return o.LAnd(ordered, Less(bh, bl, ah, al));
			case Kind::OrdLe: return o.LAnd(ordered, o.LNot(Less(bh, bl, ah, al)));
			case Kind::OrdGe: return o.LAnd(ordered, o.LNot(Less(ah, al, bh, bl)));
			case Kind::UnordEq: return o.LOr(unordered, Equal(ah, al, bh, bl));
			case Kind::UnordNe: return o.LOr(unordered, o.LNot(Equal(ah, al, bh, bl)));
			case Kind::UnordLt: return o.LOr(unordered, Less(ah, al, bh, bl));
			case Kind::UnordGt: return o.LOr(unordered, Less(bh, bl, ah, al));
			case Kind::UnordLe: return o.LOr(unordered, o.LNot(Less(bh, bl, ah, al)));
			case Kind::UnordGe: return o.LOr(unordered, o.LNot(Less(ah, al, bh, bl)));
		}
		return unordered;
	}
};

} // namespace Libs::Graphics::ShaderRecompiler::Frontend::F64IntCompare

#endif // KYTY_GRAPHICS_SHADER_RECOMPILER_FRONTEND_TRANSLATE_F64INTCOMPARE_H_
