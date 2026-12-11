// SPDX-License-Identifier: GPL-2.0-only
// Differential test of keel_agc against Kyty's src/libs/agc.cpp (Libs::Graphics::Gen5).
//
// For every function keel_agc defines (src/keel/agc/functions.inc) the test builds random
// arguments, runs Kyty's function and Keel's function on two identical arenas of random words, and
// requires: the same return value (a pointer is compared as an offset into its arena), the same
// cursors, every word of the arena equal, and the same "fatal" outcome (Kyty: EXIT_NOT_IMPLEMENTED,
// Keel: Env::Fatal; both are turned into a longjmp here). Seeds are printed; KEEL_AGC_SEED and
// KEEL_AGC_ITERS override them.
//
// Built by tests/keel/build_agc_tests.sh (links Kyty's agc.cpp object with stubs for the process
// services it never reaches in these functions).

#include "keel/agc/agc.h"
#include "keel/agc/env.h"
#include "keel/agc/nids.h"
#include "keel/agc/shader_family.h"
#include "keel/agc/shadow.h"

#include "common/guestAddress.h"
#include "common/logging/log.h"
#include "libs/agc.h"
#include "graphics/shader/shader.h"
#include "graphics/guest_gpu/pm4.h"

#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace K = Keel::Agc;
namespace Y = Libs::Graphics::Gen5;

// ---- process stubs for Kyty's agc.cpp ----------------------------------------------------------

extern int g_kyty_flip_notes;
static int          g_keel_flip_notes = 0;
static int          g_init_seen = -1;
static bool         g_trinity = false;
static sigjmp_buf   g_jmp;
static bool         g_armed = false;
static bool         g_fatal = false;

[[noreturn]] static void Trip() {
	g_fatal = true;
	if (!g_armed) {
		std::fprintf(stderr, "unexpected fatal outside a guarded call\n");
		std::abort();
	}
	siglongjmp(g_jmp, 1);
}

namespace Common {
[[noreturn]] void DbgNotImplementedHandler(char const*, char const*, int) { Trip(); }
[[noreturn]] void DbgExitIfHandler(char const*, char const*, int) { Trip(); }
[[noreturn]] void DbgExitHandler(char const*, int, std::string_view) { Trip(); }
} // namespace Common

namespace Loader {
bool SystemContentIsTrinityMode() { return g_trinity; }
} // namespace Loader

// ---- random ------------------------------------------------------------------------------------

struct Rng {
	uint64_t s;
	uint64_t Next() {
		uint64_t z = (s += 0x9e3779b97f4a7c15ull);
		z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
		z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
		return z ^ (z >> 31);
	}
	uint32_t Below(uint32_t n) { return n == 0 ? 0 : static_cast<uint32_t>(Next() % n); }
	bool     Chance(uint32_t percent) { return Below(100) < percent; }
};

// A value of an integer type: mostly small, sometimes a bit mask, sometimes anything.
template <class T>
static T GenInt(Rng& r, bool small_only) {
	uint64_t v;
	const auto mode = small_only ? 0u : r.Below(10);
	if (mode < 5) {
		v = r.Below(20);
	} else if (mode < 7) {
		v = 1ull << r.Below(sizeof(T) * 8);
	} else if (mode < 8) {
		v = (1ull << r.Below(sizeof(T) * 8)) - 1;
	} else {
		v = r.Next();
	}
	return static_cast<T>(v);
}

// ---- arenas and the call harness ---------------------------------------------------------------

constexpr uint32_t kArenaDw = 1024;
constexpr uint32_t kSlack   = 64;

struct Arena {
	std::vector<uint32_t> words;
	Arena() : words(kArenaDw + 2 * kSlack) {}
	uint32_t* base() { return words.data() + kSlack; }
};

// Pool memory the functions read through real pointers (register lists, data, strings).
static std::vector<uint32_t> g_pool;

static void FillPool(Rng& r) {
	g_pool.assign(4096 + 64, 0);
	for (auto& w: g_pool) {
		const auto m = r.Below(4);
		w            = m == 0 ? r.Below(70) : m == 1 ? r.Below(4) * 0x01010101u : static_cast<uint32_t>(r.Next());
		if (r.Chance(12)) {
			w &= 0xff00ff00u;
		}
	}
	for (uint32_t i = 0; i < 64; ++i) {
		g_pool[4096 + i] = 0; // strings end
	}
	// register lists: make offsets ascending runs sometimes
	for (uint32_t i = 0; i + 1 < 4096; i += 2) {
		if (r.Chance(50)) {
			g_pool[i] = 0x2000 + (i / 2) % 32 + r.Below(2);
		}
	}
}

static void* PoolPtr(Rng& r, uint32_t keep_dw) {
	return g_pool.data() + r.Below(4096 - keep_dw);
}

struct Counters {
	uint64_t calls = 0, fatal = 0, ok = 0;
};
static std::map<std::string, Counters> g_counters;

static bool GrowCallbackKeel(K::CommandBuffer* cb, uint32_t need, void* user) {
	// user: 0 = fail; else grow by moving cursor_down up so that `need` dwords fit if the arena allows
	if (user == nullptr) {
		return false;
	}
	const uint64_t top = reinterpret_cast<uint64_t>(cb->top);
	const uint64_t up  = reinterpret_cast<uint64_t>(cb->cursor_up);
	const uint64_t want = up + (static_cast<uint64_t>(need) + 4) * 4;
	if (want > top) {
		return false;
	}
	cb->cursor_down = reinterpret_cast<uint32_t*>(want > reinterpret_cast<uint64_t>(cb->cursor_down) ? want : reinterpret_cast<uint64_t>(cb->cursor_down));
	return true;
}

struct Setup {
	uint64_t bias;
	uint32_t up, down, reserved;
	int      callback; // 0 none, 1 failing, 2 growing
	uint64_t pre_seed;
};

static void MakeBuffer(K::CommandBuffer& cb, Arena& a, const Setup& s) {
	const uint64_t b = s.bias;
	cb.bottom        = reinterpret_cast<uint32_t*>(reinterpret_cast<uint64_t>(a.base()) - b);
	cb.top           = reinterpret_cast<uint32_t*>(reinterpret_cast<uint64_t>(a.base() + kArenaDw) - b);
	cb.cursor_up     = reinterpret_cast<uint32_t*>(reinterpret_cast<uint64_t>(a.base() + s.up) - b);
	cb.cursor_down   = reinterpret_cast<uint32_t*>(reinterpret_cast<uint64_t>(a.base() + s.down) - b);
	cb.callback      = s.callback == 0 ? nullptr : GrowCallbackKeel;
	cb.user_data     = s.callback == 2 ? reinterpret_cast<void*>(1) : nullptr;
	cb.reserved_dw   = s.reserved;
}

template <class F> struct Traits;
template <class R, class... A> struct Traits<R (*)(A...)> {
	using Ret  = R;
	using Args = std::tuple<A...>;
};

// Keel argument -> Kyty argument.
template <class To, class From>
static To Conv(const From& v) {
	if constexpr (std::is_same_v<To, From>) {
		return v;
	} else if constexpr (std::is_pointer_v<To> && std::is_pointer_v<From>) {
		return reinterpret_cast<To>(v);
	} else if constexpr (sizeof(To) == sizeof(From) && std::is_trivially_copyable_v<To> && !std::is_arithmetic_v<To>) {
		To out;
		std::memcpy(&out, &v, sizeof(To));
		return out;
	} else {
		return static_cast<To>(v);
	}
}

enum class Kind { Cb, Patch, Scalar };

template <class... A>
constexpr Kind KindOf(std::tuple<A...>*) {
	if constexpr (sizeof...(A) == 0) {
		return Kind::Scalar;
	} else {
		using First = std::tuple_element_t<0, std::tuple<A...>>;
		if constexpr (std::is_same_v<First, K::CommandBuffer*>) return Kind::Cb;
		else if constexpr (std::is_same_v<First, uint32_t*>) return Kind::Patch;
		else return Kind::Scalar;
	}
}

// Functions whose pointer arguments are really read: they get pool pointers and small counts.
static bool ReadsPool(std::string n) {
	if (const auto s = n.find('['); s != std::string::npos) n.resize(s);
	return n == "AgcCbSetShRegisterRangeDirect" || n == "AgcCbSetShRegistersDirect" ||
	       n == "AgcCbSetUcRegistersDirect" || n == "AgcDcbSetWorkloadsActive" ||
	       n == "AgcDcbWriteData" || n == "AgcAcbWriteData" || n == "AgcDcbPushMarker" ||
	       n == "AgcDcbSetMarker" || n == "AgcAcbSetMarker" || n == "AgcAcbPushMarker" ||
	       n == "AgcDriverRegisterWorkloadStream" || n == "AgcIsInternalDataPacket";
}

template <class T>
static T GenArg(Rng& r, bool pool, bool small_counts) {
	if constexpr (std::is_same_v<T, K::ShaderRegister>) {
		return K::ShaderRegister {GenInt<uint32_t>(r, false), GenInt<uint32_t>(r, false)};
	} else if constexpr (std::is_pointer_v<T>) {
		if (pool) {
			return reinterpret_cast<T>(PoolPtr(r, 256));
		}
		const auto m = r.Below(4);
		uint64_t   v = m == 0 ? 0 : r.Next() & 0x0000ffffffffffffull;
		if (m != 0 && r.Chance(70)) {
			v &= ~uint64_t {3};
		}
		return reinterpret_cast<T>(v);
	} else {
		return GenInt<T>(r, small_counts);
	}
}

static uint64_t PtrToOffset(const void* p, Arena& a, uint64_t bias) {
	if (p == nullptr) {
		return ~0ull;
	}
	const auto host = reinterpret_cast<uint64_t>(p);
	const auto base = reinterpret_cast<uint64_t>(a.base());
	(void)bias;
	return host - base;
}

template <class R>
static uint64_t RetKey(const R& v, Arena& a, uint64_t bias) {
	if constexpr (std::is_pointer_v<R>) {
		return PtrToOffset(v, a, bias);
	} else if constexpr (std::is_void_v<R>) {
		return 0;
	} else {
		return static_cast<uint64_t>(v);
	}
}

// Calls a Kyty function with the arguments of the Keel signature converted one by one.
template <class Ret, class YF, class Tup>
static Ret CallConv(YF fn, Tup& t) {
	return CallConvImpl<Ret>(fn, t);
}

template <class YFn> struct YTraits;
template <class R, class... A> struct YTraits<R (*)(A...)> {
	using Args = std::tuple<A...>;
};

template <class Ret, class YF, class Tup>
static Ret CallConvImpl(YF fn, Tup& t) {
	using YA = typename YTraits<YF>::Args;
	return [&]<size_t... I>(std::index_sequence<I...>) -> Ret {
		return fn(Conv<std::tuple_element_t<I, YA>>(std::get<I>(t))...);
	}(std::make_index_sequence<std::tuple_size_v<YA>>());
}

static int g_failures = 0;

static void Fail(const char* name, uint64_t seed, const char* what) {
	if (++g_failures <= 20) {
		std::fprintf(stderr, "MISMATCH %s seed=%llu: %s\n", name, (unsigned long long)seed, what);
	}
}

template <class KF, class YF>
static void DiffImpl(const char* name, KF keel, YF kyty, uint64_t seed, uint32_t iters) {
	using KT   = Traits<KF>;
	using Args = typename KT::Args;
	using Ret  = typename KT::Ret;
	constexpr Kind kind = KindOf(static_cast<Args*>(nullptr));
	if (std::getenv("KEEL_AGC_VERBOSE")) std::fprintf(stderr, "  %s\n", name);
	Rng r {seed};
	auto& counters = g_counters[name];

	for (uint32_t it = 0; it < iters; ++it) {
		// shared pool state and per-iteration random data
		FillPool(r);
		const bool     no_bias = std::string(name).rfind("AgcSetRangePredication", 0) == 0; // Kyty steps through a guest address as a host pointer
		const uint64_t bias = (no_bias || r.Chance(50)) ? 0 : 0x10000000000ull;
		Guest::g_bias       = bias;
		g_trinity           = r.Chance(50);
		K::Env env;
		env.trinity_mode = [] { return g_trinity; };
		env.fatal        = [](const char*, const char*, int) { Trip(); };
		env.error        = [](const char*) {};
		env.note_flip_packet = [] { ++g_keel_flip_notes; };
		K::Env::Set(env);

		Arena ak, ay;
		for (uint32_t i = 0; i < ak.words.size(); ++i) {
			ak.words[i] = ay.words[i] = static_cast<uint32_t>(r.Next());
		}

		Setup s {};
		s.bias     = bias;
		s.up       = r.Below(kArenaDw / 2);
		const auto avail_mode = r.Below(4);
		const uint32_t avail  = avail_mode == 0 ? r.Below(8) : avail_mode == 1 ? r.Below(64) : 100 + r.Below(kArenaDw - s.up - 100);
		s.down     = std::min<uint32_t>(kArenaDw, s.up + avail);
		s.reserved = r.Chance(70) ? 0 : r.Below(12);
		s.callback = r.Chance(60) ? 0 : (r.Chance(50) ? 1 : 2);

		const bool pool        = ReadsPool(name);
		const bool small_count = pool;
		Args       args;
		// generate every argument
		std::apply([&](auto&... a) { ((a = GenArg<std::remove_reference_t<decltype(a)>>(r, pool, small_count)), ...); }, args);

		K::CommandBuffer cbk {}, cby {};
		uint32_t*        patch_k = nullptr;
		uint32_t*        patch_y = nullptr;
		if constexpr (kind == Kind::Cb) {
			MakeBuffer(cbk, ak, s);
			MakeBuffer(cby, ay, s);
			cby.callback = cbk.callback; // same callback function (layout-identical type)
			std::get<0>(args) = &cbk;
		} else if constexpr (kind == Kind::Patch) {
			const auto pos = r.Below(kArenaDw - 40);
			patch_k        = ak.base() + pos;
			patch_y        = ay.base() + pos;
			if (r.Chance(75)) {
				static const uint32_t ops[] = {0x10, 0x11, 0x12, 0x15, 0x32, 0x37, 0x3c, 0x3d, 0x46, 0x2d, 0x28, 0x84, 0x65};
				const auto op  = ops[r.Below(sizeof(ops) / sizeof(ops[0]))];
				const auto len = 2 + r.Below(16);
				const uint32_t hdr = 0xC0000000u | ((len - 2) << 16) | (op << 8) | (r.Below(32) << 2) | (r.Chance(20) ? 1u : 0u);
				ak.base()[pos] = ay.base()[pos] = hdr;
			}
			std::get<0>(args) = patch_k;
		}
		// AgcSetRangePredication walks [start, end): keep the end near the start.
		const bool is_range = std::string(name).rfind("AgcSetRangePredication", 0) == 0;
		uint32_t   range_len = r.Below(30);
		Args       args_y = args;
		if constexpr (kind == Kind::Cb) std::get<0>(args_y) = reinterpret_cast<K::CommandBuffer*>(&cby);
		if constexpr (kind == Kind::Patch) std::get<0>(args_y) = patch_y;
		if constexpr (std::tuple_size_v<Args> == 3 && kind == Kind::Patch) {
			if (is_range) {
				std::get<1>(args)   = reinterpret_cast<std::tuple_element_t<1, Args>>(patch_k + range_len);
				std::get<1>(args_y) = reinterpret_cast<std::tuple_element_t<1, Args>>(patch_y + range_len);
			}
		}

		Ret rk {}, ry {};
		bool fk = false, fy = false;
		auto run = [&](auto&& body, bool& fatal) {
			g_fatal = false;
			g_armed = true;
			if (sigsetjmp(g_jmp, 1) == 0) {
				body();
			}
			g_armed = false;
			fatal   = g_fatal;
		};

		run([&] { ry = CallConvImpl<Ret>(kyty, args_y); }, fy);
		run([&] { rk = std::apply(keel, args); }, fk);

		counters.calls++;
		if (std::string(name).find("[shadow]") == std::string::npos && g_keel_flip_notes != g_kyty_flip_notes) {
			Fail(name, seed + it, "flip notifications differ");
			g_keel_flip_notes = g_kyty_flip_notes = 0;
		}
		if (fk != fy) {
			Fail(name, seed + it, "fatal outcome differs");
			continue;
		}
		if (fk) {
			counters.fatal++;
			continue;
		}
		bool same = true;
		if (RetKey(rk, ak, bias) != RetKey(ry, ay, bias)) {
			Fail(name, seed + it, "return value differs");
			same = false;
		}
		if (ak.words != ay.words) {
			Fail(name, seed + it, "arena words differ");
			same = false;
		}
		if constexpr (kind == Kind::Cb) {
			const auto off = [bias](uint32_t* c, Arena& a) { return reinterpret_cast<uint64_t>(c) + bias - reinterpret_cast<uint64_t>(a.base()); };
			if (off(cbk.cursor_up, ak) != off(cby.cursor_up, ay) || off(cbk.cursor_down, ak) != off(cby.cursor_down, ay)) {
				Fail(name, seed + it, "cursors differ");
				same = false;
			}
		}
		if (same) {
			bool success = true;
			if constexpr (std::is_pointer_v<Ret>) {
				success = rk != nullptr;
			}
			counters.ok += success ? 1 : 0;
		}
	}
}


template <class KF, class YF>
static void DiffOne(const char* name, KF keel, YF kyty, uint64_t seed, uint32_t iters) {
	if constexpr (!std::is_void_v<typename Traits<KF>::Ret>) {
		DiffImpl(name, keel, kyty, seed, iters);
	}
}


// ---- shader family and register defaults: random worlds, Kyty on a snapshot, Keel on the same start ------------------

namespace LG = Libs::Graphics;

struct World {
	std::vector<uint64_t> mem = std::vector<uint64_t>(16384, 0); // 128 KiB, all objects live in it
	size_t                at  = 0;
	uint64_t              bias = 0;
	template <class T> T* Alloc(size_t count = 1) {
		const size_t bytes = (sizeof(T) * count + 15) & ~size_t {15};
		T* p = reinterpret_cast<T*>(reinterpret_cast<uint8_t*>(mem.data()) + at);
		at += bytes;
		return p;
	}
	template <class T> T* G(T* host) const { return host == nullptr ? nullptr : reinterpret_cast<T*>(reinterpret_cast<uint64_t>(host) - bias); }
};

static const uint32_t kGsCx[] = {Libs::Graphics::Pm4::VGT_GS_ONCHIP_CNTL, Libs::Graphics::Pm4::GE_NGG_SUBGRP_CNTL, Libs::Graphics::Pm4::SPI_VS_OUT_CONFIG, Libs::Graphics::Pm4::PA_CL_VS_OUT_CNTL, Libs::Graphics::Pm4::GE_MAX_OUTPUT_PER_SUBGROUP};

static uint32_t RandWord(Rng& r) { return r.Chance(30) ? static_cast<uint32_t>(r.Below(70)) : static_cast<uint32_t>(r.Next()); }

static LG::Shader* MakeShader(World& w, Rng& r, uint8_t type) {
	auto* s = w.Alloc<LG::Shader>();
	std::memset(s, 0, sizeof(*s));
	s->type = type;
	s->file_header = 0x34333231;
	s->version = 0x18;
	s->code = reinterpret_cast<const volatile void*>(r.Next() & 0x0000ffffff00ull);
	// specials: right offsets most of the time
	auto* sp = w.Alloc<LG::ShaderSpecialRegs>();
	std::memset(sp, 0, sizeof(*sp));
	const bool good = r.Chance(85);
	sp->ge_cntl.offset              = good ? Libs::Graphics::Pm4::GE_CNTL : r.Below(0x400);
	sp->ge_user_vgpr_en.offset      = good ? Libs::Graphics::Pm4::GE_USER_VGPR_EN : r.Below(0x400);
	sp->vgt_shader_stages_en.offset = good ? Libs::Graphics::Pm4::VGT_SHADER_STAGES_EN : r.Below(0x400);
	sp->vgt_gs_out_prim_type.offset = good ? Libs::Graphics::Pm4::VGT_GS_OUT_PRIM_TYPE : r.Below(0x400);
	sp->ge_cntl.value = RandWord(r);
	sp->ge_user_vgpr_en.value = RandWord(r);
	sp->vgt_shader_stages_en.value = static_cast<uint32_t>(r.Next()) & (r.Chance(50) ? 0xffffffffu : 0x00400020u);
	sp->vgt_gs_out_prim_type.value = RandWord(r);
	s->specials = w.G(sp);
	// cx registers for the GS occupancy maths
	const uint32_t ncx = 5 + r.Below(4);
	auto* cx = w.Alloc<LG::ShaderRegister>(ncx);
	for (uint32_t i = 0; i < ncx; ++i) cx[i] = {i < 5 ? kGsCx[(i + r.Below(5)) % 5] : 0x100u + i, RandWord(r)};
	// make the five required offsets present exactly once
	for (uint32_t i = 0; i < 5; ++i) cx[i].offset = kGsCx[i];
	for (uint32_t i = 0; i + 1 < ncx; ++i) if (r.Chance(30)) std::swap(cx[i], cx[ncx - 1 - i < ncx ? ncx - 1 - i : i]);
	s->cx_registers = w.G(cx);
	s->num_cx_registers = static_cast<uint8_t>(ncx);
	// sh registers for fuse: checksum twice, rsrc1/2 of both stages, program address pairs
	std::vector<LG::ShaderRegister> sh;
	for (uint32_t off: {Libs::Graphics::Pm4::SPI_SHADER_PGM_CHKSUM_GS, Libs::Graphics::Pm4::SPI_SHADER_PGM_CHKSUM_GS, Libs::Graphics::Pm4::SPI_SHADER_PGM_CHKSUM_HS, Libs::Graphics::Pm4::SPI_SHADER_PGM_CHKSUM_HS,
	                    Libs::Graphics::Pm4::SPI_SHADER_PGM_RSRC1_GS, Libs::Graphics::Pm4::SPI_SHADER_PGM_RSRC2_GS, Libs::Graphics::Pm4::SPI_SHADER_PGM_RSRC1_HS, Libs::Graphics::Pm4::SPI_SHADER_PGM_RSRC2_HS}) {
		sh.push_back({off, RandWord(r)});
	}
	sh.push_back({Libs::Graphics::Pm4::SPI_SHADER_PGM_LO_ES, RandWord(r)});
	sh.push_back({Libs::Graphics::Pm4::SPI_SHADER_PGM_LO_ES + 1, RandWord(r)});
	sh.push_back({Libs::Graphics::Pm4::SPI_SHADER_PGM_LO_LS, RandWord(r)});
	sh.push_back({Libs::Graphics::Pm4::SPI_SHADER_PGM_LO_LS + 1, RandWord(r)});
	for (size_t i = sh.size(); i > 1; --i) if (r.Chance(15)) std::swap(sh[i - 1], sh[r.Below(static_cast<uint32_t>(i))]);
	auto* shr = w.Alloc<LG::ShaderRegister>(sh.size());
	std::memcpy(shr, sh.data(), sh.size() * sizeof(LG::ShaderRegister));
	s->sh_registers = w.G(shr);
	s->num_sh_registers = static_cast<uint8_t>(sh.size());
	// semantics
	const uint32_t nin = r.Below(40), nout = r.Below(12);
	auto* in = w.Alloc<LG::ShaderSemantic>(std::max<uint32_t>(nin, 1));
	auto* out = w.Alloc<LG::ShaderSemantic>(std::max<uint32_t>(nout, 1));
	for (uint32_t i = 0; i < nin; ++i) { uint32_t v = static_cast<uint32_t>(r.Next()); if (r.Chance(60)) v = (v & ~0xffu) | r.Below(8); std::memcpy(&in[i], &v, 4); }
	for (uint32_t i = 0; i < nout; ++i) { uint32_t v = static_cast<uint32_t>(r.Next()); if (r.Chance(60)) v = (v & ~0xffu) | r.Below(8); std::memcpy(&out[i], &v, 4); }
	s->input_semantics = nin ? w.G(in) : (r.Chance(10) ? nullptr : w.G(in));
	s->output_semantics = nout ? w.G(out) : (r.Chance(10) ? nullptr : w.G(out));
	s->num_input_semantics = nin;
	s->num_output_semantics = static_cast<uint16_t>(nout);
	return s;
}

static uint8_t PickType(Rng& r, bool front_back) {
	(void)front_back;
	return static_cast<uint8_t>(r.Chance(85) ? r.Below(8) : r.Below(12));
}

template <class F>
static void DiffWorld(const char* name, uint64_t seed, uint32_t iters, F&& body) {
	// body(World&, Rng&, int which) runs the call: which 0 = Kyty, 1 = Keel; returns a return key.
	auto& counters = g_counters[name];
	if (std::getenv("KEEL_AGC_VERBOSE")) std::fprintf(stderr, "  %s\n", name);
	for (uint32_t it = 0; it < iters; ++it) {
		World w;
		w.bias = (it & 1) ? 0x10000000000ull : 0;
		Guest::g_bias = w.bias;
		Rng build {seed + it * 7919ull};
		// The call is described by the generator inside body via a copy of `build` taken at the same state for both runs.
		struct Snap { std::vector<uint64_t> mem; };
		Rng call_rng = build;
		// build the world once through a dry-run builder: body(w, rng, -1) builds and returns the call lambda
		auto call = body(w, call_rng);
		Snap s0 {w.mem};
		g_fatal = false; g_armed = true;
		int64_t ry = 0, rk = 0; bool fy = false, fk = false;
		if (sigsetjmp(g_jmp, 1) == 0) ry = call(0);
		fy = g_fatal; g_armed = false;
		Snap s1 {w.mem};
		w.mem = s0.mem;
		g_fatal = false; g_armed = true;
		if (sigsetjmp(g_jmp, 1) == 0) rk = call(1);
		fk = g_fatal; g_armed = false;
		counters.calls++;
		if (fy != fk) { Fail(name, seed + it, "fatal outcome differs"); continue; }
		if (fy) { counters.fatal++; continue; }
		if (ry != rk) Fail(name, seed + it, "return value differs");
		else if (std::memcmp(w.mem.data(), s1.mem.data(), w.mem.size() * 8) != 0) Fail(name, seed + it, "memory differs");
		else counters.ok++;
	}
	Guest::g_bias = 0;
}

static void DiffShaderFamily(uint64_t seed, uint32_t iters) {
	using KS = K::SizeAlign;
	DiffWorld("AgcGetFusedShaderSize", seed + 1, iters, [](World& w, Rng& r) {
		auto* front = MakeShader(w, r, PickType(r, true));
		auto* back = MakeShader(w, r, PickType(r, true));
		if (r.Chance(60)) { back->type = static_cast<uint8_t>(front->type == 4 ? 6 : front->type == 5 ? 7 : back->type); }
		auto* dst = w.Alloc<KS>();
		return [=](int which) -> int64_t {
			dst->m_size = 77; dst->m_align = 77;
			return which == 0 ? Y::AgcGetFusedShaderSize(reinterpret_cast<LG::SizeAlign*>(dst), front, back)
			                  : K::AgcGetFusedShaderSize(dst, front, back);
		};
	});
	for (int variant = 0; variant < 2; ++variant) {
		DiffWorld(variant ? "AgcFuseShaderHalves" : "AgcFuseShaderHalves_0200", seed + 2 + variant, iters, [variant](World& w, Rng& r) {
			const bool gs = r.Chance(50);
			auto* front = MakeShader(w, r, gs ? 4 : 5);
			auto* back = MakeShader(w, r, r.Chance(90) ? (gs ? 6 : 7) : r.Below(9));
			auto* fused = w.Alloc<LG::Shader>();
			std::memset(fused, 0, sizeof(*fused));
			void* scratch = r.Chance(50) ? static_cast<void*>(w.Alloc<LG::ShaderRegister>(32)) : nullptr;
			return [=](int which) -> int64_t {
				if (variant == 0) return which == 0 ? Y::AgcFuseShaderHalves_0200(fused, front, back, scratch) : K::AgcFuseShaderHalves_0200(fused, front, back, scratch);
				return which == 0 ? Y::AgcFuseShaderHalves(fused, front, back, scratch) : K::AgcFuseShaderHalves(fused, front, back, scratch);
			};
		});
	}
	DiffWorld("AgcCreatePrimState", seed + 4, iters, [](World& w, Rng& r) {
		auto* hs = r.Chance(40) ? MakeShader(w, r, r.Chance(90) ? 3 : 2) : nullptr;
		auto* gs = r.Chance(95) ? MakeShader(w, r, r.Chance(90) ? 2 : 3) : nullptr;
		auto* cx = r.Chance(85) ? w.Alloc<LG::ShaderRegister>(4) : nullptr;
		auto* uc = r.Chance(85) ? w.Alloc<LG::ShaderRegister>(4) : nullptr;
		const uint32_t prim = r.Chance(80) ? r.Below(24) : static_cast<uint32_t>(r.Next());
		return [=](int which) -> int64_t { return which == 0 ? Y::AgcCreatePrimState(cx, uc, hs, gs, prim) : K::AgcCreatePrimState(cx, uc, hs, gs, prim); };
	});
	DiffWorld("AgcUpdatePrimState", seed + 5, iters, [](World& w, Rng& r) {
		auto* cx = r.Chance(85) ? w.Alloc<LG::ShaderRegister>(4) : nullptr;
		auto* uc = r.Chance(85) ? w.Alloc<LG::ShaderRegister>(4) : nullptr;
		for (int i = 0; cx && i < 4; ++i) cx[i] = {r.Below(0x400), RandWord(r)};
		for (int i = 0; uc && i < 4; ++i) uc[i] = {r.Below(0x400), RandWord(r)};
		const uint32_t prim = r.Chance(80) ? r.Below(24) : static_cast<uint32_t>(r.Next());
		return [=](int which) -> int64_t { return which == 0 ? Y::AgcUpdatePrimState(cx, uc, prim) : K::AgcUpdatePrimState(cx, uc, prim); };
	});
	DiffWorld("AgcGetGsOversubscription", seed + 6, iters, [](World& w, Rng& r) {
		auto* gs = MakeShader(w, r, 2);
		auto* regs = w.Alloc<LG::ShaderRegister>(2);
		const uint32_t budget = r.Chance(10) ? 0 : r.Chance(10) ? 0xffffffffu : r.Chance(70) ? r.Below(5000) : static_cast<uint32_t>(r.Next());
		const float factor = static_cast<float>(r.Below(2000)) / 1000.0f;
		return [=](int which) -> int64_t { return which == 0 ? Y::AgcGetGsOversubscription(regs, gs, budget, factor) : K::AgcGetGsOversubscription(regs, gs, budget, factor); };
	});
	for (int variant = 0; variant < 2; ++variant) {
		DiffWorld(variant ? "AgcCreateInterpolantMapping2" : "AgcCreateInterpolantMapping", seed + 7 + variant, iters, [variant](World& w, Rng& r) {
			auto* gs = r.Chance(90) ? MakeShader(w, r, 2) : nullptr;
			auto* ps = r.Chance(90) ? MakeShader(w, r, 1) : nullptr;
			if (ps && ps->num_input_semantics > 32) ps->num_input_semantics = 32; // both would write past the 32 registers
			auto* regs = w.Alloc<LG::ShaderRegister>(40);
			for (int i = 0; i < 40; ++i) regs[i] = {r.Below(0x400), RandWord(r)};
			return [=](int which) -> int64_t {
				if (variant == 0) return which == 0 ? Y::AgcCreateInterpolantMapping(regs, gs, ps) : K::AgcCreateInterpolantMapping(regs, gs, ps);
				return which == 0 ? Y::AgcCreateInterpolantMapping2(regs, gs, ps) : K::AgcCreateInterpolantMapping2(regs, gs, ps);
			};
		});
	}
}

// Register defaults: Kyty and Keel build the same tables. Non-hosted: host pointer tables, compared by counts and the
// types words. Hosted: tables in guest memory at the same guest addresses (both bump allocators start at the same
// base and are called in lockstep), compared byte for byte plus the returned guest address.
extern bool g_stub_hosted;

struct RawDefaults { LG::ShaderRegister** tbl[4]; uint32_t cnt[4]; const uint32_t* types; uint32_t count; };
static_assert(sizeof(RawDefaults) == 0x40);

static void DiffRegisterDefaults() {
	std::vector<uint32_t> keel_versions;
	K::Env env;
	env.fatal            = [](const char*, const char*, int) { Trip(); };
	env.error            = [](const char*) {};
	env.hosted_active    = [] { return g_stub_hosted; };
	env.on_agc_init      = [](uint32_t v) { g_init_seen = static_cast<int>(v); };
	K::Env::Set(env);

	// AgcInit: the version reaches the host hook; return value equals Kyty's.
	for (uint32_t v = 0; v < 20; ++v) {
		g_init_seen = -1;
		const int rk = K::AgcInit(nullptr, v);
		const int ry = Y::AgcInit(nullptr, v);
		if (rk != ry || g_init_seen != static_cast<int>(v)) Fail("AgcInit", v, "differs");
		g_counters["AgcInit"].calls++;
		g_counters["AgcInit"].ok++;
	}
	// Non-hosted tables.
	g_stub_hosted = false;
	Guest::g_bias = 0;
	for (int internal = 0; internal < 2; ++internal) {
		const char* name = internal ? "AgcGetRegisterDefaults2Internal" : "AgcGetRegisterDefaults2";
		for (uint32_t v = 0; v < 20; ++v) {
			auto* ry = static_cast<RawDefaults*>(internal ? Y::AgcGetRegisterDefaults2Internal(v) : Y::AgcGetRegisterDefaults2(v));
			auto* rk = static_cast<RawDefaults*>(internal ? K::AgcGetRegisterDefaults2Internal(v) : K::AgcGetRegisterDefaults2(v));
			bool same = ry != nullptr && rk != nullptr && ry->count == rk->count;
			for (int tb = 0; same && tb < 4; ++tb) same = ry->cnt[tb] == rk->cnt[tb] && (ry->tbl[tb] == nullptr) == (rk->tbl[tb] == nullptr);
			if (same) same = (ry->types == nullptr) == (rk->types == nullptr) && (ry->types == nullptr || std::memcmp(ry->types, rk->types, ry->count * 3u * 4u) == 0);
			g_counters[name].calls++;
			if (!same) Fail(name, v, "non-hosted tables differ (counts / types words)"); else g_counters[name].ok++;
		}
	}
	// Hosted tables, in a guest region at a bias that maps 0x0fe0100000.. onto a real arena.
	static std::vector<uint8_t> region(0x200000 + 0x10000);
	uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uint64_t>(region.data()) + 0xffff) & ~uint64_t {0xffff});
	const uint64_t guest_base = 0x0fe0100000ull;
	Guest::g_bias = reinterpret_cast<uint64_t>(base) - guest_base;
	g_stub_hosted = true;
	std::vector<uint8_t> snap;
	for (int internal = 0; internal < 2; ++internal) {
		const char* name = internal ? "AgcGetRegisterDefaults2Internal" : "AgcGetRegisterDefaults2";
		for (uint32_t v = 0; v < 20; ++v) {
			// (lockstep: both allocators were fresh and receive the same request sequence)
			void* py = internal ? Y::AgcGetRegisterDefaults2Internal(v) : Y::AgcGetRegisterDefaults2(v);
			snap.assign(base, base + 0x100000);
			void* pk = internal ? K::AgcGetRegisterDefaults2Internal(v) : K::AgcGetRegisterDefaults2(v);
			g_counters[name].calls++;
			if (py != pk) Fail(name, v, "hosted table address differs");
			else if (std::memcmp(snap.data(), base, 0x100000) != 0) Fail(name, v, "hosted table bytes differ");
			else g_counters[name].ok++;
		}
	}
	g_stub_hosted = false;
	Guest::g_bias = 0;
}

// ---- out-parameter and stateful functions, checked by hand ------------------------------------

static void DiffOutParams(uint64_t seed, uint32_t iters) {
	Rng r {seed};
	for (uint32_t it = 0; it < iters; ++it) {
		Guest::g_bias = r.Chance(50) ? 0 : 0x10000000000ull;
		g_trinity     = r.Chance(50);
		K::Env env;
		env.trinity_mode = [] { return g_trinity; };
		env.fatal        = [](const char*, const char*, int) { Trip(); };
		K::Env::Set(env);

		uint8_t tk = 7, ty = 7;
		K::AgcGetIsTrinityMode(&tk);
		Y::AgcGetIsTrinityMode(&ty);
		if (tk != ty) Fail("AgcGetIsTrinityMode", seed + it, "differs");

		Arena ak, ay;
		for (uint32_t i = 0; i < ak.words.size(); ++i) ak.words[i] = ay.words[i] = static_cast<uint32_t>(r.Next());
		const auto pos = r.Below(kArenaDw - 40);
		if (r.Chance(70)) ak.base()[pos] = ay.base()[pos] = static_cast<uint32_t>(r.Next());
		const int type = r.Chance(50) ? 0 : static_cast<int>(r.Below(3));
		uint32_t* ak_out = reinterpret_cast<uint32_t*>(1);
		uint32_t* ay_out = reinterpret_cast<uint32_t*>(1);
		const int a1 = K::AgcGetDataPacketPayloadAddress(&ak_out, ak.base() + pos, type);
		const int a2 = Y::AgcGetDataPacketPayloadAddress(&ay_out, ay.base() + pos, type);
		if (a1 != a2 || reinterpret_cast<uint64_t>(ak_out) - reinterpret_cast<uint64_t>(ak.base()) !=
		                    reinterpret_cast<uint64_t>(ay_out) - reinterpret_cast<uint64_t>(ay.base())) {
			if (!(ak_out == nullptr && ay_out == nullptr)) Fail("AgcGetDataPacketPayloadAddress", seed + it, "differs");
		}
		K::MemoryRange mk {reinterpret_cast<void*>(5), 5};
		struct YR { void* b; uint64_t s; } my {reinterpret_cast<void*>(5), 5};
		const int b1 = K::AgcGetDataPacketPayloadRange(&mk, ak.base() + pos, type);
		const int b2 = Y::AgcGetDataPacketPayloadRange(reinterpret_cast<Libs::Graphics::MemoryRange*>(&my), ay.base() + pos, type);
		const bool null_k = mk.m_base == nullptr, null_y = my.b == nullptr;
		if (b1 != b2 || mk.m_size != my.s || null_k != null_y ||
		    (!null_k && reinterpret_cast<uint64_t>(mk.m_base) - reinterpret_cast<uint64_t>(ak.base()) !=
		                    reinterpret_cast<uint64_t>(my.b) - reinterpret_cast<uint64_t>(ay.base()))) {
			Fail("AgcGetDataPacketPayloadRange", seed + it, "differs");
		}
		uint64_t sk = 9, sy = 9;
		const auto q1 = K::AgcDriverQueryResourceRegistrationUserMemoryRequirements(&sk);
		const auto q2 = Y::AgcDriverQueryResourceRegistrationUserMemoryRequirements(&sy);
		if (q1 != q2 || sk != sy) Fail("AgcDriverQueryResourceRegistrationUserMemoryRequirements", seed + it, "differs");
		if (K::AgcDriverQueryResourceRegistrationUserMemoryRequirements(nullptr) !=
		    Y::AgcDriverQueryResourceRegistrationUserMemoryRequirements(nullptr)) Fail("QueryNull", seed + it, "differs");
	}
}

static bool Skipped(const std::string& n) {
	return n == "AgcGetIsTrinityMode" || n == "AgcGetDataPacketPayloadAddress" ||
	       n == "AgcGetDataPacketPayloadRange" ||
	       n == "AgcDriverQueryResourceRegistrationUserMemoryRequirements";
}

int main() {
	uint64_t seed  = 20261211;
	uint32_t iters = 20000;
	if (const char* s = std::getenv("KEEL_AGC_SEED")) seed = std::strtoull(s, nullptr, 10);
	if (const char* s = std::getenv("KEEL_AGC_ITERS")) iters = static_cast<uint32_t>(std::strtoul(s, nullptr, 10));
	std::printf("keel_agc differential: seed %llu, %u iterations per function\n", (unsigned long long)seed, iters);

	uint32_t functions = 0;
#define KEEL_AGC_FN(n) \
	if (!Skipped(#n)) { DiffOne(#n, &K::n, &Y::n, seed + (++functions) * 7919ull, iters); }
#include "keel/agc/functions.inc"
#undef KEEL_AGC_FN
	DiffOutParams(seed, iters);
	DiffShaderFamily(seed + 99, iters);
	DiffRegisterDefaults();

	// KEEL_AGC=2 wrappers: the shadow of every function must report no mismatch, and must report one
	// for a deliberately wrong Keel function.
	{
		K::Shadow::ResetCounts();
		const int before = g_failures;
#define KEEL_AGC_FN(n) \
	if (!Skipped(#n) && std::string(#n) != "AgcDriverRegisterWorkloadStream" && std::string(#n) != "AgcDcbSetWorkloadsActive") { \
		DiffOne(#n "[shadow]", K::Shadow::MakeShadow<&K::n, &Y::n>(), &Y::n, seed + 31 + (++functions) * 104729ull, iters / 4); \
	}
#include "keel/agc/functions.inc"
#undef KEEL_AGC_FN
		const auto c = K::Shadow::GetCounts();
		std::printf("shadow mode: %llu calls, %llu mismatches, %llu skipped (callback buffers)\n", (unsigned long long)c.calls, (unsigned long long)c.mismatches, (unsigned long long)c.skipped);
		if (c.mismatches != 0 || c.calls == 0 || g_failures != before) { std::printf("SHADOW MODE FAILED\n"); ++g_failures; }
		K::Shadow::ResetCounts();
		static auto broken = +[](K::CommandBuffer* b, uint32_t n) -> uint32_t* {
			auto* x = K::AgcCbNop(b, n);
			if (x != nullptr) x[0] ^= 4;
			return x;
		};
		auto* sh = K::Shadow::MakeShadow<+[](K::CommandBuffer* b, uint32_t n) -> uint32_t* {
			auto* x = K::AgcCbNop(b, n);
			if (x != nullptr) x[0] ^= 4;
			return x;
		}, &Y::AgcCbNop>();
		(void)broken;
		DiffOne("shadow-broken", sh, &Y::AgcCbNop, seed, 200);
		g_counters.erase("shadow-broken");
		g_failures = before;
		if (K::Shadow::GetCounts().mismatches == 0) { std::printf("SHADOW SELF-TEST FAILED\n"); ++g_failures; }
		else std::printf("shadow self-test: a wrong Keel function is reported\n");
		K::Shadow::ResetCounts();
	}

	// The NID table: every Keel function resolves in all modes; the not-ported list names the rest of
	// the bridge's AGC rows (checked against the generated rows).
	{
		struct Row { const char* nid; const char* lib; const char* fn; };
		static const Row rows[] = {
#define KYTY_GPU_NID(index, nid, library, function, binding) {nid, library, function},
#include "hybrid/kytyGpuNids.inc"
#undef KYTY_GPU_NID
		};
		size_t np = 0;
		const auto* list = K::NotPortedList(&np);
		uint32_t agc_rows = 0, ported = 0;
		for (const auto& row: rows) {
			if (std::strncmp(row.lib, "libSceAgc", 9) != 0) continue;
			++agc_rows;
			const bool in_keel = K::IsPorted(row.fn);
			bool in_list = false;
			for (size_t i = 0; i < np; ++i) in_list |= std::strcmp(list[i].function, row.fn) == 0;
			if (in_keel == in_list) {
				std::printf("NID TABLE: %s is %s\n", row.fn, in_keel ? "both ported and listed as not ported" : "neither ported nor listed");
				++g_failures;
			}
			if (in_keel) {
				++ported;
				if (K::Resolve(row.fn, K::Mode::Keel) == nullptr || K::Resolve(row.fn, K::Mode::Shadow) == nullptr || K::Resolve(row.fn, K::Mode::Kyty) != nullptr) {
					std::printf("NID TABLE: %s does not resolve per mode\n", row.fn);
					++g_failures;
				}
			}
		}
		std::printf("NID table: %u AGC rows, %u ported, %zu listed as staying with Kyty\n", agc_rows, ported, np);
	}

	// Self-test of the harness: a Keel function that differs by one bit must be caught.
	{
		const int before = g_failures;
		DiffOne("BrokenNop", +[](K::CommandBuffer* b, uint32_t n) -> uint32_t* {
			auto* c = K::AgcCbNop(b, n);
			if (c != nullptr) c[0] ^= 4;
			return c;
		}, &Y::AgcCbNop, seed, 200);
		const bool caught = g_failures > before;
		g_failures = before;
		g_counters.erase("BrokenNop");
		if (!caught) { std::printf("HARNESS SELF-TEST FAILED: a broken function was not detected\n"); ++g_failures; }
		else std::printf("harness self-test: a one-bit difference is detected\n");
	}
	if (std::getenv("KEEL_AGC_STATS")) {
		for (const auto& [name, c]: g_counters) {
			std::printf("%-58s calls %6llu fatal %6llu ok %6llu\n", name.c_str(), (unsigned long long)c.calls, (unsigned long long)c.fatal, (unsigned long long)c.ok);
		}
	}

	// Coverage: every function must have produced a non-fatal, non-null result at least once, or the
	// test proves nothing for it.
	int weak = 0;
	for (const auto& [name, c]: g_counters) {
		if (c.ok == 0) {
			std::printf("NO SUCCESS %s (calls %llu, fatal %llu)\n", name.c_str(), (unsigned long long)c.calls, (unsigned long long)c.fatal);
			++weak;
		}
	}
	std::printf("%u functions compared, %d without a successful call, %d mismatches\n", functions, weak, g_failures);
	return (g_failures == 0 && weak == 0) ? 0 : 1;
}
