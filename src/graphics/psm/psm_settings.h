#ifndef KYTY_GRAPHICS_PSM_SETTINGS_H_
#define KYTY_GRAPHICS_PSM_SETTINGS_H_

// psm: what a title profile's words (KYTY_*) mean for this renderer where none of its own words
// (NPS5_PSM_*) says otherwise. Pure functions of the words' text (null: not set), so every rule is
// unit tested without a GPU (tests/psm/psm_settings_test.cpp).

#include "graphics/host_gpu/renderer/cache/addressBases.h"
#include "graphics/host_gpu/renderer/cache/dmaPrefaultExtent.h"

#include "graphics/psm/psm_dissolve.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>

namespace Libs::Graphics::Psm::Settings {

[[nodiscard]] inline bool IsSet(const char* text) {
	return text != nullptr && *text != 0;
}
// As EnvBool (psm.h).
[[nodiscard]] inline bool On(const char* text, bool fallback) {
	return IsSet(text) ? std::strtoll(text, nullptr, 0) != 0 : fallback;
}

// NPS5_PSM_DISSOLVE=1 (off): halve instances of the measured 720p debris draw after
// NPS5_PSM_DISSOLVE_PASSES=1|2 (default 2) consecutive single-draw passes above
// NPS5_PSM_DISSOLVE_MS (pass GPU ms, default 12). Invalid or nonpositive limits disable it.
// The glow and depth of omitted particles are lost.
// NPS5_PSM_DISSOLVE_LOWRES=2|4 selects reduced resolution instead, taking precedence over cap/stride/skip.
// NPS5_PSM_DISSOLVE_STRIDE=2..8 and NPS5_PSM_DISSOLVE_SKIP=2..3 independently opt in and replace the half cap.
// NPS5_PSM_DISSOLVE_ALWAYS=1 applies the chosen reduction to every qualifying pass regardless of GPU time.
// No profile enables any of these. Dissolve::Config() reads all words once for draw and pass.
[[nodiscard]] inline double DissolveMs(const char* psm, const char* ms) {
	return Dissolve::Threshold(psm, ms);
}

// NPS5_PSM_PAGE_GROUPS (raygpu round 3, default off): ShaderFlagPageGroups (one page table look-up for a run of reads off one
// guest pointer, exact by construction; NPS5_PSM_SHADER_OPT bit 128 does it for every stage) for compute kernels only.
// "1"/"on": the grouped form. "verify": the reads keep their own look-ups and are compared with the grouped ones (needs
// NPS5_PSM_LOOP_COUNT=1; the "[psm] loops:" line says "page groups verify ... PASS|FAIL|VACUOUS"), a diagnostic, never a timing.
enum class PageGroups : uint8_t { Off, On, Verify, Strict };
[[nodiscard]] inline PageGroups ComputePageGroups(const char* text) {
	if (!IsSet(text)) {
		return PageGroups::Off;
	}
	if (std::strcmp(text, "verify") == 0 || std::strcmp(text, "2") == 0) {
		return PageGroups::Verify;
	}
	if (std::strcmp(text, "strict") == 0 || std::strcmp(text, "3") == 0) {
		return PageGroups::Strict; // (grouped only where verify compares: kernels with a loop budget, reads behind it; needs LOOP_COUNT)
	}
	return std::strcmp(text, "on") == 0 || On(text, false) ? PageGroups::On : PageGroups::Off;
}

// NPS5_PSM_CS_ONE_LANE (psmcs, default off): which wave64 compute programs the recompiler may run one guest
// lane per Metal thread (when it proves them lane-local) instead of two. psm decides per program when it
// translates it, so the recompiler's code generation (and its fingerprint) is the same either way; the
// choice is part of the program's own disk key (variant 1). Not set: as the profile's KYTY_LANE_LOCAL says,
// for all. "1" / "all": every program; "0": none; else a comma list of guest hashes in hex, a leading '-'
// leaves one out ("all,-1ee410d969a9880d"); a list of plain hashes alone means only those.
[[nodiscard]] inline bool CsOneLane(const char* psm, bool profile_default, uint64_t hash) {
	if (!IsSet(psm)) {
		return profile_default;
	}
	bool all = false, listed = false, denied = false;
	const char* p = psm;
	while (*p != 0) {
		const char* end = std::strchr(p, ',');
		const size_t n   = end != nullptr ? static_cast<size_t>(end - p) : std::strlen(p);
		if (n == 1 && (p[0] == '1' || p[0] == '0')) {
			all = p[0] == '1';
		} else if (n == 3 && std::strncmp(p, "all", 3) == 0) {
			all = true;
		} else if (n > 0) {
			const bool minus = p[0] == '-';
			char       buf[24] = {};
			std::strncpy(buf, p + (minus ? 1 : 0), std::min<size_t>(n - (minus ? 1 : 0), 20));
			const auto h = std::strtoull(buf, nullptr, 16);
			if (h == hash) {
				(minus ? denied : listed) = true;
			}
		}
		p += n + (end != nullptr ? 1 : 0);
	}
	if (denied) {
		return false;
	}
	return listed || all;
}

// Bindless images. NPS5_PSM_BINDLESS: 0, 1, or "profile" = as the profile's KYTY_BINDLESS says (not
// set: off). BindlessDefault stands in for it when it is not set: "profile" turns them on for every
// title whose profile has KYTY_BINDLESS=1, once one of them ran clean.
inline constexpr const char* BindlessDefault = "0";

[[nodiscard]] inline bool Bindless(const char* psm, const char* profile,
                                   const char* fallback = BindlessDefault) {
	const char* word = IsSet(psm) ? psm : fallback;
	if (std::strcmp(word, "profile") == 0) {
		return On(profile, false);
	}
	return On(word, false) && On(profile, true);
}

// How long a draw waits for a pipeline that is still being built, in ms: < 0 until it is built, 0
// not at all, NoFixedWait: the frame's budget decides (PipelineBudget). NPS5_PSM_PIPE_WAIT_MS, else
// KYTY_PIPELINE_SKIP=0: a draw is never left out (a lighting pass that is spoils the whole frame),
// but waits at most KYTY_PIPELINE_TAKE_TIMEOUT_MS.
inline constexpr int64_t NoFixedWait = INT64_MIN;

[[nodiscard]] inline int64_t DrawWaitMs(const char* psm, const char* skip, const char* timeout) {
	if (IsSet(psm)) {
		return std::strtoll(psm, nullptr, 0);
	}
	if (!IsSet(skip) || std::strcmp(skip, "0") != 0) {
		return NoFixedWait;
	}
	const auto limit = IsSet(timeout) ? std::strtoll(timeout, nullptr, 0) : 0;
	return limit > 0 ? limit : -1;
}

// A drawn image goes to guest memory before a dispatch reads that memory as a buffer (the surface
// copy kernels KYTY_COMPUTE_IMAGE_COPY was made for). NPS5_PSM_PUBLISH, else that word.
[[nodiscard]] inline bool Publish(const char* psm, const char* image_copy) {
	if (IsSet(psm)) {
		return On(psm, false);
	}
	return IsSet(image_copy) && std::strcmp(image_copy, "0") != 0;
}

// Ray kernels over a hierarchy that is not valid (a level that still streams): every ray runs to the recompiler's
// budget (KYTY_RT_NODE_BUDGET, 8192 nodes), seconds in all.
//   RayGuard (NPS5_PSM_RT_GUARD): ray kernels are left out for a while once rays ran out of their budget. On where the
//     profile has KYTY_RT_BUDGET_GUARD=1.
//   RayNodes (NPS5_PSM_RAY_NODES): another budget, 0 (default): the recompiler's. One that valid walks run out of makes
//     the guard leave the rays out all the time, and what they light is black: 1024 was too few.
[[nodiscard]] inline bool RayGuard(const char* psm, const char* profile) {
	return On(psm, On(profile, false));
}
[[nodiscard]] inline uint32_t RayNodes(const char* psm) {
	constexpr int64_t Most  = 1 << 16;
	const auto        nodes = IsSet(psm) ? std::strtoll(psm, nullptr, 0) : 0;
	return nodes < 0 ? 0u : static_cast<uint32_t>(nodes > Most ? Most : nodes);
}

// The guest memory a stage reads through pointers that goes into the page table before it runs
// (Memory::BackPointer), in bytes behind each base, 0: none. Without it the first read of a page
// nothing used yet gives 0: for a few frames, or for good in what a program that runs once makes
// (a colour table).
//   bases:  KYTY_BACK_ADDRESS_BASES=1, dispatches: the pointers the program loads from its tables
//   draws:  KYTY_BACK_ADDRESS_BASES_GFX=<KiB>, the same for draws
//   tables: KYTY_DMA_PREFAULT_EXTENT_KB=<KiB>, every stage: the 64 KiB aligned pointers of its user data
//   heaps:  KYTY_DMA_PREFAULT_BASES_KB=<KiB>, compute: every 64 KiB aligned pointer of its user data AND of its flattened SRT
//           that lies in mapped memory, once per mapping change (psm_heaps.h); mappings made later inside it follow
//   window: KYTY_BDA_FAULT_NEIGHBOURS_KB=<KiB>, a page a shader met missing brings its aligned window of that size
struct PointerWords {
	uint64_t bases = 0, draws = 0, tables = 0, heaps = 0, window = 0;
	[[nodiscard]] bool Any() const { return (bases | draws | tables | heaps) != 0; }
};

[[nodiscard]] inline PointerWords Pointers(const char* bases, const char* draws, const char* tables,
                                           const char* heaps = nullptr, const char* window = nullptr) {
	constexpr uint64_t Page = 16384;
	return {IsSet(bases) && std::strcmp(bases, "1") == 0 ? AddressBases::PagesPerBase * Page : 0,
	        AddressBases::ParseGfxBytes(draws, Page), DmaPrefaultExtent::ParseBytes(tables),
	        DmaPrefaultExtent::ParseBytes(heaps), DmaPrefaultExtent::ParseBytes(window)};
}

// f(address) for every pointer of a stage's user data (register pairs from an even register on) that
// can be the base of a table.
template <typename F>
void ForEachTableBase(std::span<const uint32_t> user, uint32_t user_data_base, F&& f) {
	for (size_t i = user_data_base % 2u; i + 1u < user.size(); i += 2u) {
		if ((user[i] & (DmaPrefaultExtent::BaseAlign - 1u)) == 0 && user[i + 1u] != 0 &&
		    user[i + 1u] <= 0xffu) {
			f(uint64_t {user[i]} | (uint64_t {user[i + 1u]} << 32u));
		}
	}
}

// NPS5_PSM_FAST=1: the words that together are the fastest measured (box 3, ASTRO, 2026-12-11: 51.9 ms a
// frame without any), each where the environment says nothing itself. Off by default.
struct Word {
	const char* name;
	const char* value;
};
inline constexpr Word FastWords[] = {
    {"NPS5_PSM_THREADS", "2"},              // draws recorded on a thread of their own
    {"NPS5_PSM_SRT_BATCH", "1"},            // a program's tables read in runs
    {"NPS5_PSM_VS_RESET", "1"},             // vertex inputs cleared as far as they were filled
    {"NPS5_PSM_CODE_HASH", "1"},            // program code hashed again only after a write
    {"NPS5_PSM_QUICK_RESOLVE", "1"},        // the window an address was in last
    {"NPS5_PSM_QUICK_BIND", "1"},           // the texture a descriptor was last
    {"NPS5_PSM_BIND_MEMO", "1"},            // what a stage bound last
    // Not NPS5_PSM_NATIVE_MESH_INDIRECT=3 (3 ms more): a title's ray kernel hung the GPU with it.
    {"NPS5_PSM_VERTEX_WAIT", "3"},          // a vertex stage waits only for what it reads
    {"NPS5_PSM_SHADER_OPT", "12591"},       // cheaper vertex shaders (the first start compiles all again)
    {"NPS5_PSM_DEPTH_FEEDBACK", "1"},       // a pass goes on when its depth is sampled
    {"NPS5_PSM_FLUSH_HOLD", "3"},           // fewer command buffers
    {"NPS5_PSM_MESH_RESTART", "1"},         // strips with restart markers
};

// get(name): the environment's text or null; set(name, value).
template <typename Get, typename Set>
void ApplyFast(Get&& get, Set&& set) {
	if (!On(get("NPS5_PSM_FAST"), false)) {
		return;
	}
	for (const auto& word: FastWords) {
		if (!IsSet(get(word.name))) {
			set(word.name, word.value);
		}
	}
}

// done: NPS5_PSM_FRAME_DONE=1, the game's end of a frame waits until the GPU is done with it (also where
// NPS5_PSM_NATIVE_MESH_INDIRECT=3 or the next word asks for it). flip_now: NPS5_PSM_FLIP_NOW=1, the game hears of a flip
// as soon as its frame is done. Never without the other one: what keeps a game from writing over a frame that the GPU
// still reads may be that it hears of its frames late. NPS5_PSM_FRAME_DONE=0: neither.
struct FrameWords {
	bool done = false, flip_now = false;
};
[[nodiscard]] inline FrameWords Frames(const char* done, const char* flip_now, const char* mesh_indirect) {
	const bool asked = On(flip_now, false);
	// The delayed mesh record is never without the wait, whatever the other word says: every GPU stall with that mode
	// (five runs, three levels) had it off, and the mode takes away the only other wait of a frame.
	// Mode 4 (meshdesign 12-13, the same-frame record) too: it was never run without the wait, and mode 1's two GPU faults
	// came before the wait existed.
	const auto mode    = IsSet(mesh_indirect) ? std::strtoll(mesh_indirect, nullptr, 0) : 0;
	const bool delayed = mode == 3 || mode == 4;
	const bool waits   = delayed || On(done, asked);
	return {waits, asked && waits};
}

// NPS5_PSM_MESH_TURNS (off, measurement): one run compares both arms in the same spot, in windows of `period` presents.
// 1: mode 4's GPU path only in odd windows (even ones draw from the CPU read as mode 0). 2: the same, and the frame-done wait
// (NPS5_PSM_FRAME_DONE, which NPS5_PSM_MESH_SAFE sets) with it, kept two presents into the next window so that no frame with
// mode-4 draws goes without it. 0 / unset: always on.
[[nodiscard]] constexpr bool MeshTurnOn(bool turns, uint64_t presents, uint64_t period = 200) {
	return !turns || period == 0 || (presents / period) % 2u == 1u;
}
[[nodiscard]] constexpr bool FrameDoneTurnOn(bool turns, uint64_t presents, uint64_t period = 200) {
	return MeshTurnOn(turns, presents, period) || (presents >= 2 && MeshTurnOn(turns, presents - 2, period));
}

// NPS5_PSM_MESH_SAFE=1 (off): the delayed mesh record (NPS5_PSM_NATIVE_MESH_INDIRECT=3, which somebody has to have set)
// with everything that keeps a GPU from the game's memory (psm_records.h). Not without the guard: no delayed record then.
// After ApplyPlay, which forbids that mode without this word. NPS5_PSM_MESH_SAFE=2 only watches: never with that mode, and nothing else is set.
template <typename Get, typename Set>
void ApplyMeshSafe(Get&& get, Set&& set) {
	const char* mesh = get("NPS5_PSM_NATIVE_MESH_INDIRECT");
	if (const char* safe = get("NPS5_PSM_MESH_SAFE"); IsSet(safe) && std::strtoll(safe, nullptr, 0) == 2) {
		if (On(mesh, false)) {
			set("NPS5_PSM_NATIVE_MESH_INDIRECT", "0");
		}
		return;
	}
	if (!On(get("NPS5_PSM_MESH_SAFE"), false) || !IsSet(mesh) ||
	    (std::strtoll(mesh, nullptr, 0) != 3 && std::strtoll(mesh, nullptr, 0) != 4)) { // (4: the same-frame record)
		return;
	}
	if (!On(get("NPS5_PSM_GUARD_ON"), false)) {
		set("NPS5_PSM_NATIVE_MESH_INDIRECT", "0");
		return;
	}
	set("NPS5_PSM_FRAME_DONE", "1");
	set("NPS5_PSM_CLAMP_DRAWS", "1");
	set("NPS5_PSM_DELAYED_ANYWAY", "0");
}

// NPS5_PSM_PLAY=1: what a person plays with, in one word (off by default). Before ApplyFast.
// Where the environment says nothing itself:
inline constexpr Word PlayWords[] = {
    {"NPS5_PSM_FAST", "1"},
    {"NPS5_PSM_LABELS", "auto"},      // the game hears that work is done when it is, without a command buffer for each
    {"NPS5_PSM_LINK", "1"},           // outputs that no pixel stage reads are left out
    {"NPS5_PSM_BINDLESS", "profile"}, // where the profile has KYTY_BINDLESS=1
    {"NPS5_PSM_LIST", "1"},           // the title's shader list (ListPath)
    {"NPS5_PSM_LODSTATS", "1"},       // full texture detail, where the profile has KYTY_LOD_STATS_MODE=gpu
    {"NPS5_PSM_FRAME_DONE", "1"},     // the game does not write over a frame that the GPU still reads
    {"NPS5_PSM_TOUCHED", "1"},        // tables that shaders write are not read one submission old (KYTY_CP_SEQ=1)
    {"KYTY_MACOS_MENUBAR", "1"},      // the menu that turns MetalFX off and on while playing
};
// And these whatever it says: the GPU is never left to a game without them.
inline constexpr Word PlaySafeWords[] = {
    {"NPS5_PSM_GUARD_ON", "1"},
    {"NPS5_PSM_NATIVE_MESH_INDIRECT", "0"}, // (3 stalled the GPU in some levels: only with NPS5_PSM_MESH_SAFE=1 beside it)
};
// What single titles need, in front of PlayWords.
struct PlayTitle {
	const char*           id;
	std::span<const Word> words;
};
inline constexpr Word PlayVirtualTextures[] = {
    {"NPS5_PSM_BLOCK_VIEWS", "1"}, // texture pages that a kernel writes as plain words
    {"KYTY_BACK_ADDRESS_BASES", "1"},
    {"KYTY_BACK_ADDRESS_BASES_GFX", "1"},
};
inline constexpr Word PlayQueries[] = {
    {"NPS5_PSM_FLIP_NOW", "1"},    // even motion for 0.7 ms a frame: the game's clock steps 1.0 ms instead of 3.7 (one level)
    {"NPS5_PSM_QUERY_BATCH", "1"}, // thousands of occlusion queries a frame, in one go: a hitch of 60 ms is one of 35
    {"NPS5_PSM_QUERY_SKIP", "1"},  // and their boxes are not prepared
};
inline constexpr Word PlayDry[] = {
    {"NPS5_PSM_FLUSH_DRY", "150"}, // a GPU that has run dry gets what is recorded: 3 to 4 ms a frame (three levels)
};
// MetalFX, off with KYTY_METALFX=off. How large the scene is drawn is not up to this library: the launcher and the title's
// own option have said so before it is loaded. (A title whose profile has KYTY_METALFX needs nothing here.)
inline constexpr Word PlayTemporal[] = {
    {"KYTY_METALFX", "temporal"},
    {"NPS5_PSM_METALFX_JITTER", "1"}, // the title's own is too small for it: grain
};
inline constexpr Word PlaySpatial[] = {
    {"KYTY_METALFX", "spatial"},
    {"KYTY_METALFX_PASS", "67008a703cf06422:input"}, // the last colour pass
    {"KYTY_METALFX_MAX_IN_W", "4096"},
};
// A level's first use of some data: kernels read it through pointers before it is in the page table, and see zeros (exploding
// characters for a frame). What these cost is not measured here; the old renderer went from 26.6 to 37.4 ms in its first form.
inline constexpr Word PlayHeaps[] = {
    {"KYTY_DMA_PREFAULT_BASES_KB", "16384"},
    {"KYTY_BDA_FAULT_NEIGHBOURS_KB", "4096"},
};
// The same title's images of two sizes take turns in one heap: a fast clear of the one that is not drawn last is made into
// its own texture when it is sampled (its menu's blur, a forest that was black every second frame).
inline constexpr Word PlayClearOwn[] = {
    {"NPS5_PSM_CLEAR_OWN", "1"},
};
// Ray kernels whose node test is a function of its own, called (psm_spirv.h ShaderFlagNodeCall): its four ray kernels build in
// 11-12 s instead of 18-20 s each (b2 M6, 2026-12-13: cold list 159.0 -> 146.4 s). The game runs with -noraytracing and has never
// dispatched them (none of them in a journal of 1,303 used programs), so no frame changes.
inline constexpr Word PlayNodeCall[] = {
    {"NPS5_PSM_NODE_CALL", "1"},
};
// Light cookies whose blocks a kernel makes: a block-compressed array of four slices, stored slice by slice through an
// image of plain words that has three of them. Read from guest memory the array is all zero and the lights that shine
// through it are off: no dappled light under the trees (2026-12-13: the old renderer's array has three pictures, this
// one's had none). 2: a target with only the first slices will do (psm_texture_limits.h BlockViewOf).
inline constexpr Word PlayBlockViewsFirst[] = {
    {"NPS5_PSM_BLOCK_VIEWS", "2"},
};
inline constexpr PlayTitle PlayTitles[] = {
    {"PPSA07631", PlayVirtualTextures},
    {"PPSA21567", PlayQueries},
    {"PPSA21567", PlayDry},
    {"PPSA21567", PlayTemporal},
    {"PPSA01325", PlayDry},
    {"PPSA01325", PlaySpatial},
    {"PPSA34056", PlayHeaps},
    {"PPSA34056", PlayClearOwn},
    {"PPSA34056", PlayNodeCall},
    {"PPSA34056", PlayBlockViewsFirst},
};

// Whether the environment itself asks for the safe form of the delayed mesh record: both words, as they are.
template <typename Get>
[[nodiscard]] bool MeshSafeAsked(Get&& get) {
	const char* mesh = get("NPS5_PSM_NATIVE_MESH_INDIRECT");
	const char* safe = get("NPS5_PSM_MESH_SAFE");
	return IsSet(mesh) && (std::strtoll(mesh, nullptr, 0) == 3 || std::strtoll(mesh, nullptr, 0) == 4) && IsSet(safe) &&
	       std::strtoll(safe, nullptr, 0) == 1;
}

// get, set: as ApplyFast. Whether the word is on.
template <typename Get, typename Set>
bool ApplyPlay(Get&& get, Set&& set) {
	if (!On(get("NPS5_PSM_PLAY"), false)) {
		return false;
	}
	const auto fill = [&](std::span<const Word> words) {
		for (const auto& word: words) {
			if (!IsSet(get(word.name))) {
				set(word.name, word.value);
			}
		}
	};
	// The delayed mesh record stays only where both of its words ask for it (ApplyMeshSafe then adds the rest).
	const bool delayed = MeshSafeAsked(get);
	for (const auto& word: PlaySafeWords) {
		if (delayed && std::strcmp(word.name, "NPS5_PSM_NATIVE_MESH_INDIRECT") == 0) {
			continue;
		}
		set(word.name, word.value);
	}
	const char* id = get("NPS5_TITLE_ID");
	id             = IsSet(id) ? id : get("ASTROHYBRID_CACHE_TITLE_ID");
	for (const auto& title: PlayTitles) {
		if (id != nullptr && std::strcmp(id, title.id) == 0) {
			fill(title.words);
		}
	}
	// A frame rate the profile holds the game to: the frames come on the screen at it too. (Not KYTY_FPS_LIMIT_MILLI,
	// which only limits: those are shown as soon as they are done.)
	if (const char* pacer = get("KYTY_PACER"); IsSet(pacer) && std::strtol(pacer, nullptr, 10) >= 10) {
		constexpr Word paced[] = {{"NPS5_PSM_PACING", "1"}};
		fill(paced);
	}
	fill(PlayWords);
	// What was built is kept (psm_device.mm's own folder; the translated programs go there only where the word says it).
	if (const char* home = get("HOME"); IsSet(home) && !IsSet(get("NPS5_PSM_CACHE_DIR"))) {
		if (!IsSet(get("NPS5_PSM_GUARD_DIR"))) { // (what the guard has learned stays where it was)
			set("NPS5_PSM_GUARD_DIR", (std::string(home) + "/.nps5/psm").c_str());
		}
		set("NPS5_PSM_CACHE_DIR", (std::string(home) + "/Library/Caches/nps5-psm").c_str());
	}
	return true;
}

// What no game runs without, whatever its words say, and for which it needs none. After ApplyPlay, before ApplyMeshSafe.
//   The guard (psm_guard.h). Its words turn it off only in this renderer's own tests (NPS5_PSM_TESTS=1, which tests/psm/conf
//   sets), and then InitDevice says so.
//   No mesh draw with a record that nobody has looked at: NPS5_PSM_NATIVE_MESH_INDIRECT=3 without NPS5_PSM_MESH_SAFE=1 is 0.
// What it was asked for and did not do:
struct Ignored {
	bool guard = false, mesh = false;
};
template <typename Get, typename Set>
Ignored ApplySafety(Get&& get, Set&& set) {
	Ignored    ignored;
	const bool tests = On(get("NPS5_PSM_TESTS"), false);
	if (!IsSet(get("NPS5_PSM_GUARD_ON"))) {
		set("NPS5_PSM_GUARD_ON", "1");
	}
	for (const char* name: {"NPS5_PSM_GUARD_ON", "NPS5_PSM_GUARD", "NPS5_PSM_GUARD_THREAD"}) {
		if (!tests && !On(get(name), true)) {
			ignored.guard = true;
			set(name, "1");
		}
	}
	const auto number = [&](const char* name) { return IsSet(get(name)) ? std::strtoll(get(name), nullptr, 0) : 0; };
	if ((number("NPS5_PSM_NATIVE_MESH_INDIRECT") == 3 || number("NPS5_PSM_NATIVE_MESH_INDIRECT") == 4) &&
	    number("NPS5_PSM_MESH_SAFE") != 1) {
		ignored.mesh = true;
		set("NPS5_PSM_NATIVE_MESH_INDIRECT", "0");
	}
	return ignored;
}

// All of these, when the library is loaded.
template <typename Get, typename Set>
Ignored Apply(Get&& get, Set&& set) {
	(void)ApplyPlay(get, set);
	const auto ignored = ApplySafety(get, set);
	ApplyMeshSafe(get, set);
	ApplyFast(get, set);
	return ignored;
}

// The pipeline list that NPS5_PSM_LIST=<path> | 1 means. 1: this title's, the first of these that is there:
//   <a folder of NPS5_PSM_LISTS>/<title id>.kyplst    folders with ':' between them
//   <library>/psm-lists/<title id>.kyplst             next to the renderer's library
//   KYTY_PIPELINE_LIST                                the launcher's, for the game and version it starts
// exists(path): it can be read. Empty: none; `why` (also empty: nobody asked for one).
template <typename Get, typename Exists>
std::string ListPath(Get&& get, Exists&& exists, const std::string& library, std::string& why) {
	why.clear();
	const char* word = get("NPS5_PSM_LIST");
	if (!IsSet(word) || std::strcmp(word, "0") == 0) {
		return {};
	}
	if (std::strcmp(word, "1") != 0) {
		if (!exists(std::string(word))) {
			why = std::string("NPS5_PSM_LIST=") + word + " cannot be read";
			return {};
		}
		return word;
	}
	const char* id = get("NPS5_TITLE_ID");
	id             = IsSet(id) ? id : get("ASTROHYBRID_CACHE_TITLE_ID");
	const char* dirs = get("NPS5_PSM_LISTS");
	if (IsSet(id)) {
		const auto file = std::string("/") + id + ".kyplst";
		for (std::string rest = IsSet(dirs) ? dirs : ""; !rest.empty();) {
			const auto colon = rest.find(':');
			const auto path  = rest.substr(0, colon) + file;
			if (colon != 0 && exists(path)) {
				return path;
			}
			rest = colon != std::string::npos ? rest.substr(colon + 1) : "";
		}
		if (const auto path = library + "/psm-lists" + file; !library.empty() && exists(path)) {
			return path;
		}
	}
	const char* launcher = get("KYTY_PIPELINE_LIST");
	if (IsSet(launcher) && std::strcmp(launcher, "0") != 0 && exists(std::string(launcher))) {
		return launcher;
	}
	why = std::string(IsSet(id) ? id : "no title id") + ", NPS5_PSM_LISTS=" + (IsSet(dirs) ? dirs : "") + ", KYTY_PIPELINE_LIST=" + (IsSet(launcher) ? launcher : "");
	return {};
}

} // namespace Libs::Graphics::Psm::Settings

#endif // KYTY_GRAPHICS_PSM_SETTINGS_H_
