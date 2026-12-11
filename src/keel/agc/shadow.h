// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_AGC_SHADOW_H_
#define KEEL_AGC_SHADOW_H_

// KEEL_AGC=2: Kyty's function runs for real and its result is used; Keel's function runs on a copy of
// the memory it may write, and the words it wrote, its return value and its cursor movement are
// compared with Kyty's. Differences are counted and the first eight are printed.
//
// A command buffer whose grow callback is set is not shadowed (the callback is guest code with side
// effects and must run once): such calls only run Kyty's function and are counted as skipped.

#include "keel/agc/agc.h"

#include "common/guestAddress.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <vector>

namespace Keel::Agc::Shadow {

struct Counts {
	uint64_t calls, mismatches, skipped;
};
Counts GetCounts();
void   ResetCounts();                      // tests
void   NoteCall();
void   NoteSkipped();
// One difference: counts it and prints the first eight.
void   Report(const char* what, uint64_t detail);

template <class F> struct Sig;
template <class R, class... A> struct Sig<R (*)(A...)> {
	using Ret  = R;
	using Args = std::tuple<A...>;
};

// A Keel-typed argument as the type Kyty's function takes (same layout, different type name).
template <class To, class From>
inline To Conv(const From& v) {
	if constexpr (std::is_same_v<To, From>) {
		return v;
	} else if constexpr (std::is_pointer_v<To> && std::is_pointer_v<From>) {
		return (To)(v);
	} else if constexpr (std::is_arithmetic_v<To>) {
		return static_cast<To>(v);
	} else {
		static_assert(sizeof(To) == sizeof(From));
		To out;
		std::memcpy(&out, &v, sizeof(To));
		return out;
	}
}

template <class YFn, class Tup, size_t... I>
inline auto CallY(YFn y, Tup& t, std::index_sequence<I...>) {
	using YA = typename Sig<YFn>::Args;
	return y(Conv<std::tuple_element_t<I, YA>>(std::get<I>(t))...);
}

template <class R>
inline void CompareReturn(const R& keel, const R& kyty, const void* keel_base, const void* kyty_base) {
	if constexpr (std::is_pointer_v<R>) {
		if ((keel == nullptr) != (kyty == nullptr)) {
			Report("null / non-null result differs", 0);
		} else if (keel != nullptr &&
		           reinterpret_cast<const char*>(keel) - reinterpret_cast<const char*>(keel_base) !=
		               reinterpret_cast<const char*>(kyty) - reinterpret_cast<const char*>(kyty_base)) {
			Report("result offset differs", 0);
		}
	} else if constexpr (!std::is_void_v<R>) {
		if (keel != kyty) Report("return value differs", static_cast<uint64_t>(keel));
	}
}

template <auto KeelFn, auto KytyFn, class S = decltype(KeelFn)> struct CbShadow;
template <auto KeelFn, auto KytyFn, class R, class... A>
struct CbShadow<KeelFn, KytyFn, R (*)(CommandBuffer*, A...)> {
	static R Call(CommandBuffer* buf, A... rest) {
		std::tuple<CommandBuffer*, A...> args {buf, rest...};
		constexpr auto seq = std::index_sequence_for<CommandBuffer*, A...> {};
		NoteCall();
		if (buf == nullptr || buf->callback != nullptr) {
			NoteSkipped();
			return CallY(KytyFn, args, seq);
		}
		const uint64_t up   = reinterpret_cast<uint64_t>(buf->cursor_up);
		const uint64_t down = reinterpret_cast<uint64_t>(buf->cursor_down);
		const uint64_t span = down > up ? (down - up) / 4 : 0;
		// A copy of the free space: some packets are read-modify-write over what was there.
		const size_t          words = static_cast<size_t>(std::min<uint64_t>(span, 1u << 20));
		std::vector<uint32_t> scratch(words + 1, 0u);
		if (words != 0) std::memcpy(scratch.data(), Guest::Host(buf->cursor_up), words * 4);
		CommandBuffer clone = *buf;
		clone.cursor_up     = reinterpret_cast<uint32_t*>(reinterpret_cast<uint64_t>(scratch.data()) - Guest::Bias());
		clone.cursor_down   = clone.cursor_up + (scratch.size() - 1);
		clone.bottom        = clone.cursor_up;
		clone.top           = clone.cursor_down;
		clone.callback      = nullptr;
		uint32_t* const keel_start = clone.cursor_up;
		uint32_t* const real_start = Guest::Host(buf->cursor_up);
		R keel_ret = KeelFn(&clone, rest...);
		R ret      = CallY(KytyFn, args, seq);
		CompareReturn(keel_ret, ret, Guest::Host(keel_start), real_start);
		const uint64_t kw = clone.cursor_up - keel_start;
		const uint64_t yw = Guest::Host(buf->cursor_up) - real_start;
		if (kw != yw) {
			Report("words written differ", kw);
		} else if (kw != 0 && std::memcmp(Guest::Host(keel_start), real_start, kw * 4) != 0) {
			Report("packet words differ", kw);
		}
		return ret;
	}
};

// First argument is a packet to patch: Keel patches a copy of the packet's window.
template <auto KeelFn, auto KytyFn, class S = decltype(KeelFn)> struct PatchShadow;
template <auto KeelFn, auto KytyFn, class R, class... A>
struct PatchShadow<KeelFn, KytyFn, R (*)(uint32_t*, A...)> {
	static R Call(uint32_t* cmd, A... rest) {
		std::tuple<uint32_t*, A...> args {cmd, rest...};
		constexpr auto seq = std::index_sequence_for<uint32_t*, A...> {};
		NoteCall();
		if (cmd == nullptr) {
			NoteSkipped();
			return CallY(KytyFn, args, seq);
		}
		const uint32_t len = ((cmd[0] >> 16u) & 0x3fffu) + 2u;
		const uint32_t window = std::clamp<uint32_t>(len, 16u, 64u);
		std::vector<uint32_t> copy(cmd, cmd + window);
		R keel_ret = KeelFn(copy.data(), rest...);
		R ret      = CallY(KytyFn, args, seq);
		CompareReturn(keel_ret, ret, nullptr, nullptr);
		if (std::memcmp(copy.data(), cmd, window * 4) != 0) Report("patched words differ", 0);
		return ret;
	}
};

// Everything else (sizes, out-parameter helpers): both run, the returns are compared.
template <auto KeelFn, auto KytyFn, class S = decltype(KeelFn)> struct PlainShadow;
template <auto KeelFn, auto KytyFn, class R, class... A>
struct PlainShadow<KeelFn, KytyFn, R (*)(A...)> {
	static R Call(A... a) {
		std::tuple<A...> args {a...};
		NoteCall();
		if constexpr (std::is_void_v<R>) {
			CallY(KytyFn, args, std::index_sequence_for<A...> {});
		} else {
			R ret = CallY(KytyFn, args, std::index_sequence_for<A...> {});
			CompareReturn(KeelFn(a...), ret, nullptr, nullptr);
			return ret;
		}
	}
};

// Functions that cannot be shadowed on a copy: they walk memory beyond the packet they are given
// (the range predication patches every packet up to `end`). They run Kyty's code only.
template <auto Fn> inline constexpr bool kNoShadow = false;
template <> inline constexpr bool kNoShadow<&AgcSetRangePredication> = true;

template <auto KeelFn, auto KytyFn, class S = decltype(KeelFn)> struct KytyOnly;
template <auto KeelFn, auto KytyFn, class R, class... A>
struct KytyOnly<KeelFn, KytyFn, R (*)(A...)> {
	static R Call(A... a) {
		std::tuple<A...> args {a...};
		NoteCall();
		NoteSkipped();
		return CallY(KytyFn, args, std::index_sequence_for<A...> {});
	}
};

template <class T> struct First { using type = void; };
template <class A, class... R> struct First<std::tuple<A, R...>> { using type = A; };

template <auto KeelFn, auto KytyFn>
constexpr auto MakeShadow() {
	using F = typename First<typename Sig<decltype(KeelFn)>::Args>::type;
	if constexpr (kNoShadow<KeelFn>) {
		return &KytyOnly<KeelFn, KytyFn>::Call;
	} else if constexpr (std::is_same_v<F, CommandBuffer*>) {
		return &CbShadow<KeelFn, KytyFn>::Call;
	} else if constexpr (std::is_same_v<F, uint32_t*>) {
		return &PatchShadow<KeelFn, KytyFn>::Call;
	} else {
		return &PlainShadow<KeelFn, KytyFn>::Call;
	}
}

} // namespace Keel::Agc::Shadow

#endif /* KEEL_AGC_SHADOW_H_ */
