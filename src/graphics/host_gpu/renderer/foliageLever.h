#pragma once

// nps5 foliage still (opt-in look/cost option for wind-animated foliage; default off, nothing is
// read and nothing runs without the switch):
//   KYTY_FOLIAGE_FILE=<table>   the vertex programs the option acts on and the const-buffer dwords
//                               it pins (game data stays in the title profile / the player's local
//                               file; this code names no game).
//   KYTY_FOLIAGE_START=still=1  the launch state (default off): the profile option.
//   Key (needs KYTY_SCENE_KEYS=1, which hosts the toast and the 4 help panel):
//     Shift+8  STILL toggle: the listed vertex programs read a pinned value for their listed
//              const-buffer dwords (e.g. the wind time of this frame and of the previous frame),
//              so the foliage stops moving and its motion vectors carry no sway.
//     Shift+7  FAST cycle (only with `fast` rows): off -> 1 -> 2 -> off.
//              1 = the listed programs' feedback atomic (a buffer atomic whose result the program
//                  never reads) is left out: the GPU keeps post-transform vertex reuse;
//              2 = 1 + the listed export words are aliased while STILL is on (e.g. the
//                  previous-frame pose exports this frame's pose: no second pose integration;
//                  motion vectors keep the camera and object motion, lose only the sway between
//                  two frames, which STILL has frozen). Without STILL level 2 acts as level 1:
//                  with sway on, a zero sway in the motion vectors would smear in temporal AA /
//                  motion blur.
//   KYTY_FOLIAGE_START=still=1|still=0|fast=0|fast=1|fast=2 (comma list, e.g. still=1,fast=2).
//   KYTY_WIND_STEPS=0|1|2|off  wind detail (only with `steps` rows; default 0 = the game's own): the
//              listed programs bend a branch in this many steps instead of the game's count (a
//              constant they read; see windSteps.h). Fewer = cheaper, straighter bends. off = no
//              sway: the wind factor of the rows that name it is 0 (a plant still bends when
//              something pushes it) and the bend takes 1 step.
//   KYTY_WIND_STEPS_KEY=1    (default off) the live key, and the prewarm of every state it reaches:
//     Shift+4  wind detail cycle: the game's -> 1 -> off -> the game's (plain 4 stays the panel).
//              Without it the prewarm builds only KYTY_WIND_STEPS' state, so a table with steps rows
//              prepares nothing more than before.
//
// Table (tab separated, # comments). Scene `*` = every scene; ps `-` = any pixel program:
//   still  <scene|*> <vs hex> <ps hex|-> <byte offset>[,<byte offset>...] [<value hex u32>]
//   fast   <scene|*> <vs hex> <ps hex|-> <op>[,<op>...]
//   steps  <scene|*> <vs hex> <ps hex|-> <byte offset> [<byte offset>]   (the const-buffer dword
//          with the count, the one with the wind factor)
// (value default 0). Ops: `nostore` (level 1), `<dst>=<src>` export word alias (level 2), words
// written <param><component> (e.g. 1w=0x: parameter 1 component w exports parameter 0's x; the
// source must be exported before the destination in the program; at most kMaxAlias).
// At most kMaxPins offsets per row (dword aligned). A pin acts on scalar const-buffer loads of that
// immediate byte offset (no SGPR offset) in the listed program only.
// This header is pure (no emulator, no GPU) so tests/FoliageLeverTests.cpp is a plain executable.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Libs::Graphics::FoliageLever {

inline constexpr size_t   kMaxRows = 128; // per scene (the draw path scans only the published ones)
inline constexpr uint32_t kMaxPins = 4;   // const-buffer dwords per program
inline constexpr uint32_t kMaxAlias = 4;  // export word aliases per program
// Fast ops (the same bits as ShaderVertexInputInfo::wind_ops).
inline constexpr uint32_t kOpNoStore = 1u;
inline constexpr uint32_t kOpAlias   = 2u;
inline constexpr uint32_t kFastMax   = 2u; // the cycle: 0 (off), 1 (nostore), 2 (nostore + alias)
// Wind detail (State::steps): 0 = the game's count, 1..kStepsMax = that count, kNoSway = no wind.
// A pin's offset word holds the code in its two low bits (windSteps.h PinWord: 1..2 the count, 3
// the zero factor); offsets are dword aligned, so a plain pin has 0 there.
inline constexpr uint32_t kStepsMax    = 2u;
inline constexpr uint32_t kNoSway      = 3u;
inline constexpr uint32_t kPinFactor   = 3u;
inline constexpr uint32_t kPinCodeMask = 3u;

// The pinned dwords of one program (also the static-key words of its variant).
struct Pins {
	uint32_t                       count = 0;
	// Byte offsets, dword aligned, ascending, unique; a wind detail pin carries its code in the two
	// low bits (windSteps.h).
	std::array<uint32_t, kMaxPins> offset {};
	uint32_t                       value = 0; // the dword every pinned load reads
	bool                           operator==(const Pins&) const = default;
};

// Export word aliases of one program (word = parameter * 4 + component).
struct Alias {
	uint32_t                       count = 0;
	std::array<uint8_t, kMaxAlias> dst {};
	std::array<uint8_t, kMaxAlias> src {};
	bool                           operator==(const Alias&) const = default;
};

enum class Kind : uint8_t { Still, Fast, Steps };

struct Row {
	std::string scene; // "*" = every scene
	uint64_t    vs     = 0;
	uint64_t    ps     = 0;
	bool        has_ps = false;
	Kind        kind   = Kind::Still;
	Pins        pins;       // still rows; steps rows: the count's offset
	uint32_t    factor = 0; // steps rows: the wind factor's offset (0 = none given)
	uint32_t    ops    = 0; // fast rows: kOp* bits
	Alias       alias;      // fast rows with kOpAlias
};

struct Table {
	std::vector<Row> rows;
	uint32_t         bad_lines = 0;
};

namespace Detail {

inline std::vector<std::string_view> Split(std::string_view s, char sep) {
	std::vector<std::string_view> out;
	size_t                        a = 0;
	for (;;) {
		const auto b = s.find(sep, a);
		if (b == std::string_view::npos) {
			out.push_back(s.substr(a));
			return out;
		}
		out.push_back(s.substr(a, b - a));
		a = b + 1;
	}
}

inline bool ParseHex(std::string_view s, uint64_t& out, size_t max_digits = 16) {
	if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s.remove_prefix(2);
	if (s.empty() || s.size() > max_digits) return false;
	uint64_t v = 0;
	for (const char c: s) {
		unsigned d;
		if (c >= '0' && c <= '9')
			d = static_cast<unsigned>(c - '0');
		else if (c >= 'a' && c <= 'f')
			d = static_cast<unsigned>(c - 'a') + 10u;
		else if (c >= 'A' && c <= 'F')
			d = static_cast<unsigned>(c - 'A') + 10u;
		else
			return false;
		v = (v << 4) | d;
	}
	out = v;
	return true;
}

inline bool ParseDec(std::string_view s, uint64_t& out) {
	if (s.empty() || s.size() > 9) return false;
	uint64_t v = 0;
	for (const char c: s) {
		if (c < '0' || c > '9') return false;
		v = v * 10 + static_cast<uint64_t>(c - '0');
	}
	out = v;
	return true;
}

inline bool SceneName(std::string_view s) {
	if (s == "*") return true;
	if (s.empty() || s.size() > 63 || s[0] == '.') return false;
	for (const char c: s) {
		const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
		                (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
		if (!ok) return false;
	}
	return true;
}

} // namespace Detail

// "196,200" -> ascending unique dword-aligned offsets (1..kMaxPins). false on anything else.
inline bool ParseOffsets(std::string_view s, Pins& out) {
	Pins p;
	for (const auto item: Detail::Split(s, ',')) {
		uint64_t o = 0;
		if (!Detail::ParseDec(item, o) || o % 4 != 0 || o >= 0x10000 || p.count >= kMaxPins)
			return false;
		for (uint32_t i = 0; i < p.count; i++)
			if (p.offset[i] == o) return false;
		p.offset[p.count++] = static_cast<uint32_t>(o);
	}
	for (uint32_t i = 1; i < p.count; i++) // insertion sort: the key is order-free
		for (uint32_t j = i; j > 0 && p.offset[j - 1] > p.offset[j]; j--)
			std::swap(p.offset[j - 1], p.offset[j]);
	out = p;
	return p.count != 0;
}

// "1w" -> 7 (parameter 1, component w). false on anything else (parameters 0..31).
inline bool ParseWord(std::string_view s, uint8_t& out) {
	if (s.size() < 2 || s.size() > 3) return false;
	const char c = s.back();
	uint32_t   comp;
	if (c == 'x')
		comp = 0;
	else if (c == 'y')
		comp = 1;
	else if (c == 'z')
		comp = 2;
	else if (c == 'w')
		comp = 3;
	else
		return false;
	uint64_t p = 0;
	if (!Detail::ParseDec(s.substr(0, s.size() - 1), p) || p >= 32) return false;
	out = static_cast<uint8_t>(p * 4u + comp);
	return true;
}

// "nostore,1w=0x,2x=0y" -> ops + aliases. false on an unknown op, a repeated destination, a word
// aliased to itself, more than kMaxAlias aliases or no op at all.
inline bool ParseOps(std::string_view s, uint32_t& ops, Alias& alias) {
	uint32_t o = 0;
	Alias    a;
	for (const auto item: Detail::Split(s, ',')) {
		if (item == "nostore") {
			if ((o & kOpNoStore) != 0) return false;
			o |= kOpNoStore;
			continue;
		}
		const auto eq = item.find('=');
		uint8_t    d = 0, src = 0;
		if (eq == std::string_view::npos || !ParseWord(item.substr(0, eq), d) ||
		    !ParseWord(item.substr(eq + 1), src) || d == src || a.count >= kMaxAlias)
			return false;
		for (uint32_t i = 0; i < a.count; i++)
			if (a.dst[i] == d) return false;
		a.dst[a.count] = d;
		a.src[a.count] = src;
		a.count++;
		o |= kOpAlias;
	}
	if (o == 0) return false;
	ops   = o;
	alias = a;
	return true;
}

inline Table ParseTable(std::string_view text) {
	Table t;
	for (auto line: Detail::Split(text, '\n')) {
		while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
			line.remove_suffix(1);
		if (line.empty() || line.front() == '#') continue;
		const auto f = Detail::Split(line, '\t');
		Row        r;
		bool       ok = false;
		if (f[0] == "still") {
			ok = (f.size() == 5 || f.size() == 6) && ParseOffsets(f[4], r.pins);
		} else if (f[0] == "fast") {
			r.kind = Kind::Fast;
			ok     = f.size() == 5 && ParseOps(f[4], r.ops, r.alias);
		} else if (f[0] == "steps") {
			r.kind = Kind::Steps;
			ok     = (f.size() == 5 || f.size() == 6) && ParseOffsets(f[4], r.pins) &&
			     r.pins.count == 1;
			Pins factor;
			if (ok && f.size() == 6) {
				ok = ParseOffsets(f[5], factor) && factor.count == 1 && factor.offset[0] != 0 &&
				     factor.offset[0] != r.pins.offset[0];
				r.factor = factor.offset[0];
			}
		}
		if (ok && r.kind == Kind::Still && f.size() == 6) {
			uint64_t v   = 0;
			ok           = Detail::ParseHex(f[5], v, 8);
			r.pins.value = static_cast<uint32_t>(v);
		}
		if (ok) {
			ok      = Detail::SceneName(f[1]) && Detail::ParseHex(f[2], r.vs) && r.vs != 0;
			r.scene = std::string(f[1]);
			if (ok && f[3] != "-") {
				r.has_ps = true;
				ok       = Detail::ParseHex(f[3], r.ps) && r.ps != 0;
			}
		}
		if (!ok) {
			t.bad_lines++;
			continue;
		}
		t.rows.push_back(std::move(r));
	}
	return t;
}

// The state the keys change.
struct State {
	bool     still                          = false;
	uint32_t fast                           = 0; // 0..kFastMax
	uint32_t steps                          = 0; // wind detail: 0 (the game's) .. kStepsMax, kNoSway
	bool     operator==(const State&) const = default;
};

// "still=1", "fast=2", "still=1,fast=2" ... (each part once). false on anything else.
inline bool ParseStart(std::string_view spec, State& out) {
	State st     = out;
	bool  seen_s = false;
	bool  seen_f = false;
	bool  any    = false;
	for (const auto part: Detail::Split(spec, ',')) {
		if ((part == "still=1" || part == "still=0") && !seen_s) {
			st.still = part.back() == '1';
			seen_s   = true;
		} else if (part.size() == 6 && part.substr(0, 5) == "fast=" && part[5] >= '0' &&
		           static_cast<uint32_t>(part[5] - '0') <= kFastMax && !seen_f) {
			st.fast = static_cast<uint32_t>(part[5] - '0');
			seen_f  = true;
		} else {
			return false;
		}
		any = true;
	}
	if (!any) return false;
	out = st;
	return true;
}

// KYTY_WIND_STEPS: "0".."2" or "off". false on anything else.
inline bool ParseSteps(std::string_view s, uint32_t& out) {
	if (s == "off") {
		out = kNoSway;
		return true;
	}
	if (s.size() != 1 || s[0] < '0' || static_cast<uint32_t>(s[0] - '0') > kStepsMax) return false;
	out = static_cast<uint32_t>(s[0] - '0');
	return true;
}
// The Shift+4 cycle: the game's count -> 1 -> no sway -> the game's (2 goes to 1).
inline uint32_t NextSteps(uint32_t steps) {
	if (steps == kNoSway) return 0;
	return steps == 1 ? kNoSway : 1u;
}

// A wind detail pin (its code in the low bits of the offset word).
inline bool IsStepsPin(uint32_t offset_word) {
	return (offset_word & kPinCodeMask) != 0;
}
// Adds `b` to `a` when exactly one of them is a wind detail pin set (a still row and a steps row
// of one program). Anything else: the first one stays. The value is the still row's.
inline void MergePins(Pins& a, const Pins& b) {
	if (b.count == 0) return;
	if (a.count == 0) {
		a = b;
		return;
	}
	const auto has_steps = [](const Pins& p) {
		for (uint32_t i = 0; i < p.count; i++)
			if (IsStepsPin(p.offset[i])) return true;
		return false;
	};
	const bool sa = has_steps(a);
	if (sa == has_steps(b)) return;
	Pins       out   = sa ? b : a; // the still pins and their value
	const auto steps = sa ? a : b;
	if (out.count + steps.count > kMaxPins) return;
	for (uint32_t i = 0; i < steps.count; i++)
		out.offset[out.count++] = steps.offset[i];
	for (uint32_t i = 1; i < out.count; i++) // the key is order-free
		for (uint32_t j = i; j > 0 && out.offset[j - 1] > out.offset[j]; j--)
			std::swap(out.offset[j - 1], out.offset[j]);
	a = out;
}

// The ops a fast row contributes at a level: 1 = nostore only, 2 = every op of the row.
inline uint32_t OpsAtLevel(uint32_t ops, uint32_t level) {
	if (level == 0) return 0;
	if (level == 1) return ops & kOpNoStore;
	return ops & (kOpNoStore | kOpAlias);
}

// What the option does to one draw.
struct Effect {
	Pins               pins;
	uint32_t           ops = 0;
	Alias              alias;
	[[nodiscard]] bool Any() const { return pins.count != 0 || ops != 0; }
	bool               operator==(const Effect&) const = default;
};

// The rows that act in `scene` under `st`: still rows while STILL is on, fast rows at the FAST
// level (export aliases only while STILL is on), steps rows while a wind detail is chosen; the rows
// of the same program (same vs / ps) merge into one entry.
inline std::vector<Row> SelectActive(const Table& table, std::string_view scene, const State& st) {
	std::vector<Row> out;
	for (const auto& r: table.rows) {
		if (r.scene != "*" && r.scene != scene) continue;
		Row c = r;
		if (r.kind == Kind::Still) {
			if (!st.still) continue;
			c.ops   = 0;
			c.alias = {};
		} else if (r.kind == Kind::Steps) {
			if (st.steps == 0 || st.steps > kNoSway) continue;
			c.ops   = 0;
			c.alias = {};
			c.pins.offset[0] |= st.steps == kNoSway ? 1u : st.steps;
			if (st.steps == kNoSway && r.factor != 0) {
				c.pins.offset[c.pins.count++] = r.factor | kPinFactor;
				if (c.pins.offset[0] > c.pins.offset[1]) // the key is order-free
					std::swap(c.pins.offset[0], c.pins.offset[1]);
			}
		} else {
			c.ops = OpsAtLevel(r.ops, st.fast);
			if (!st.still) c.ops &= ~kOpAlias; // aliases (level 2) only under STILL
			if (c.ops == 0) continue;
			c.pins = {};
			if ((c.ops & kOpAlias) == 0) c.alias = {};
		}
		Row* same = nullptr;
		for (auto& o: out)
			if (o.vs == c.vs && o.has_ps == c.has_ps && (!c.has_ps || o.ps == c.ps)) same = &o;
		if (same != nullptr) {
			MergePins(same->pins, c.pins);
			if (c.ops != 0 && same->ops == 0) {
				same->ops   = c.ops;
				same->alias = c.alias;
			}
			continue;
		}
		if (out.size() < kMaxRows) out.push_back(c);
	}
	return out;
}

// Programs of `scene` with a still row, whatever the state (panel count of the S+8 line).
inline uint32_t SceneRows(const Table& table, std::string_view scene) {
	return static_cast<uint32_t>(SelectActive(table, scene, State {true, 0}).size());
}

// Programs of `scene` with a fast row (panel count of the S+7 line).
inline uint32_t SceneFastRows(const Table& table, std::string_view scene) {
	// every fast row of the scene counts, whatever the level and STILL (alias-only rows act only
	// under STILL, so SelectActive without STILL would miss them)
	Table fast;
	for (const auto& r: table.rows)
		if (r.kind == Kind::Fast) fast.rows.push_back(r);
	return static_cast<uint32_t>(SelectActive(fast, scene, State {true, kFastMax}).size());
}

// Programs of `scene` with a steps row (panel count of the S+4 line).
inline uint32_t SceneStepsRows(const Table& table, std::string_view scene) {
	Table steps;
	for (const auto& r: table.rows)
		if (r.kind == Kind::Steps) steps.rows.push_back(r);
	return static_cast<uint32_t>(SelectActive(steps, scene, State {false, 0, 1}).size());
}

// The table has steps rows (KYTY_WIND_STEPS and the S+4 key act).
inline bool HasSteps(const Table& table) {
	for (const auto& r: table.rows)
		if (r.kind == Kind::Steps) return true;
	return false;
}

// The table has fast rows (the S+7 key and panel line exist).
inline bool HasFast(const Table& table) {
	for (const auto& r: table.rows)
		if (r.kind == Kind::Fast) return true;
	return false;
}

// The published rows the draw path reads: a fixed lock-free array, written by one thread at a time
// (a flip, a key press). A draw that races a publish sees the old or the new set for one draw.
struct ActiveSet {
	std::array<std::atomic<uint64_t>, kMaxRows>                       vs {};
	std::array<std::atomic<uint64_t>, kMaxRows>                       ps {};
	std::array<std::atomic<uint32_t>, kMaxRows>                       has_ps {};
	std::array<std::atomic<uint32_t>, kMaxRows>                       value {};
	std::array<std::atomic<uint32_t>, kMaxRows>                       count_pins {};
	std::array<std::array<std::atomic<uint32_t>, kMaxPins>, kMaxRows> offset {};
	std::array<std::atomic<uint32_t>, kMaxRows>                       ops {};
	std::array<std::atomic<uint32_t>, kMaxRows>                       alias_count {};
	std::array<std::atomic<uint32_t>, kMaxRows>                       alias_dst {}; // 4 x u8
	std::array<std::atomic<uint32_t>, kMaxRows>                       alias_src {}; // 4 x u8
	std::atomic<uint32_t>                                             count {0};

	void Publish(const std::vector<Row>& rows) {
		count.store(0, std::memory_order_release);
		uint32_t n = 0;
		for (const auto& r: rows) {
			if (n >= kMaxRows) break;
			vs[n].store(r.vs, std::memory_order_relaxed);
			ps[n].store(r.ps, std::memory_order_relaxed);
			has_ps[n].store(r.has_ps ? 1u : 0u, std::memory_order_relaxed);
			value[n].store(r.pins.value, std::memory_order_relaxed);
			count_pins[n].store(r.pins.count, std::memory_order_relaxed);
			for (uint32_t i = 0; i < kMaxPins; i++)
				offset[n][i].store(r.pins.offset[i], std::memory_order_relaxed);
			uint32_t d = 0, sv = 0;
			for (uint32_t i = 0; i < kMaxAlias; i++) {
				d |= static_cast<uint32_t>(r.alias.dst[i]) << (8u * i);
				sv |= static_cast<uint32_t>(r.alias.src[i]) << (8u * i);
			}
			ops[n].store(r.ops, std::memory_order_relaxed);
			alias_count[n].store(r.alias.count, std::memory_order_relaxed);
			alias_dst[n].store(d, std::memory_order_relaxed);
			alias_src[n].store(sv, std::memory_order_relaxed);
			n++;
		}
		count.store(n, std::memory_order_release);
	}
	[[nodiscard]] uint32_t Count() const { return count.load(std::memory_order_relaxed); }
	// ps_known: the draw has a pixel program. A row with a pixel program never matches one without.
	// The first matching row wins.
	[[nodiscard]] Effect Lookup(uint64_t vs_hash, uint64_t ps_hash, bool ps_known) const {
		Effect     e;
		const auto n = count.load(std::memory_order_acquire);
		for (uint32_t i = 0; i < n; i++) {
			if (vs[i].load(std::memory_order_relaxed) != vs_hash) continue;
			if (has_ps[i].load(std::memory_order_relaxed) != 0 &&
			    !(ps_known && ps[i].load(std::memory_order_relaxed) == ps_hash))
				continue;
			e.pins.count = std::min(count_pins[i].load(std::memory_order_relaxed), kMaxPins);
			e.pins.value = value[i].load(std::memory_order_relaxed);
			for (uint32_t k = 0; k < kMaxPins; k++)
				e.pins.offset[k] =
				    k < e.pins.count ? offset[i][k].load(std::memory_order_relaxed) : 0u;
			e.ops = ops[i].load(std::memory_order_relaxed);
			if ((e.ops & kOpAlias) != 0) {
				e.alias.count = std::min(alias_count[i].load(std::memory_order_relaxed), kMaxAlias);
				const auto d  = alias_dst[i].load(std::memory_order_relaxed);
				const auto sv = alias_src[i].load(std::memory_order_relaxed);
				for (uint32_t k = 0; k < e.alias.count; k++) {
					e.alias.dst[k] = static_cast<uint8_t>(d >> (8u * k));
					e.alias.src[k] = static_cast<uint8_t>(sv >> (8u * k));
				}
			}
			return e;
		}
		return e;
	}
};

// The effect of one draw under `rows` (SelectActive's result), as ActiveSet::Lookup reads it
// after Publish(rows): the first row of the program wins, the same clamps.
inline Effect EffectOf(const std::vector<Row>& rows, uint64_t vs_hash, uint64_t ps_hash,
                       bool ps_known) {
	Effect   e;
	uint32_t n = 0;
	for (const auto& r: rows) {
		if (n++ >= kMaxRows) break;
		if (r.vs != vs_hash) continue;
		if (r.has_ps && !(ps_known && r.ps == ps_hash)) continue;
		e.pins.count = std::min(r.pins.count, kMaxPins);
		e.pins.value = r.pins.value;
		for (uint32_t k = 0; k < kMaxPins; k++)
			e.pins.offset[k] = k < e.pins.count ? r.pins.offset[k] : 0u;
		e.ops = r.ops;
		if ((e.ops & kOpAlias) != 0) {
			e.alias.count = std::min(r.alias.count, kMaxAlias);
			for (uint32_t k = 0; k < e.alias.count; k++) {
				e.alias.dst[k] = r.alias.dst[k];
				e.alias.src[k] = r.alias.src[k];
			}
		}
		return e;
	}
	return e;
}

// Every state the keys can switch to (STILL on / off x FAST 0..kFastMax, or 0 only without fast
// rows, x the wind details in `steps_states`), in every scene the table names: the effects one draw
// of (vs, ps) can get, each once, the
// stock one (no effect) left out. The pipeline list prepare builds one variant per entry
// (KYTY_FOLIAGE_PREWARM), so a key press never compiles.
inline constexpr uint32_t  kStepsGame[] = {0};
inline std::vector<Effect> PrewarmEffects(const Table& table, uint64_t vs_hash, uint64_t ps_hash,
                                          bool                      ps_known,
                                          std::span<const uint32_t> steps_states = kStepsGame) {
	std::vector<Effect> out;
	bool                listed = false;
	for (const auto& r: table.rows)
		listed = listed || r.vs == vs_hash;
	if (!listed) return out;
	std::vector<std::string> scenes {"*"};
	for (const auto& r: table.rows)
		if (r.vs == vs_hash && std::find(scenes.begin(), scenes.end(), r.scene) == scenes.end())
			scenes.push_back(r.scene);
	const uint32_t fast_max = HasFast(table) ? kFastMax : 0u;
	for (const auto& scene: scenes) {
		for (const uint32_t steps: steps_states) {
			for (uint32_t still = 0; still < 2; still++) {
				for (uint32_t fast = 0; fast <= fast_max; fast++) {
					const auto rows = SelectActive(table, scene, State {still != 0, fast, steps});
					const auto e    = EffectOf(rows, vs_hash, ps_hash, ps_known);
					if (e.Any() && std::find(out.begin(), out.end(), e) == out.end())
						out.push_back(e);
				}
			}
		}
	}
	return out;
}

// The wind details the prewarm covers: the start state, and with the live key also the ones the
// key can reach. Without steps rows: the game's only.
inline std::vector<uint32_t> PrewarmSteps(const Table& table, uint32_t start, bool live_key) {
	if (!HasSteps(table)) return {0};
	std::vector<uint32_t> out {start};
	if (live_key)
		for (const uint32_t s: {0u, 1u, kNoSway})
			if (std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
	return out;
}

// The effects of one draw in the state `st`, in the scenes that have rows of their own for it and in
// every other scene. Empty when the program has no row, or none acts.
inline std::vector<Effect> StateEffects(const Table& table, const State& st, uint64_t vs_hash,
                                        uint64_t ps_hash, bool ps_known) {
	std::vector<Effect>      out;
	std::vector<std::string> scenes {"*"};
	for (const auto& r: table.rows)
		if (r.vs == vs_hash && std::find(scenes.begin(), scenes.end(), r.scene) == scenes.end())
			scenes.push_back(r.scene);
	for (const auto& scene: scenes) {
		const auto e = EffectOf(SelectActive(table, scene, st), vs_hash, ps_hash, ps_known);
		if (e.Any() && std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
	}
	return out;
}

// Toast / panel text.
inline std::string Headline(const State& s) {
	return std::string("Foliage sway: ") + (s.still ? "STILL" : "on");
}
// The line the 4 panel adds (rows = programs of the current scene).
inline std::string PanelLine(const State& s, uint32_t rows) {
	return std::string("S+8 sway      ") + (s.still ? "STILL " : "on    ") + "(" +
	       std::to_string(rows) + " wind programs, frozen wind)";
}
// FAST level names (toast, panel, log).
inline const char* FastName(uint32_t level) {
	switch (level) {
		case 0: return "off";
		case 1: return "no feedback store";
		default: return "no store + prev pose = current (with STILL)";
	}
}
inline std::string FastHeadline(const State& s) {
	return std::string("Foliage wind cost: ") + FastName(s.fast);
}
// The S+7 panel line (rows = programs of the current scene with a fast row).
inline std::string FastPanelLine(const State& s, uint32_t rows) {
	return std::string("S+7 wind fast ") + std::to_string(s.fast) + " " + FastName(s.fast) + " (" +
	       std::to_string(rows) + " programs)";
}

// Wind detail (toast, panel, log).
inline std::string StepsName(uint32_t steps) {
	if (steps == kNoSway) return "no sway";
	return steps == 0 ? std::string("the game's")
	                  : std::to_string(steps) + (steps == 1 ? " step" : " steps");
}
inline std::string StepsHeadline(const State& s) {
	return "Wind detail: " + StepsName(s.steps);
}
// The S+4 panel line (rows = programs of the current scene with a steps row).
inline std::string StepsPanelLine(const State& s, uint32_t rows) {
	return "S+4 wind detail " + StepsName(s.steps) + " (" + std::to_string(rows) + " programs)";
}

// ---- runtime half (foliageLever.cpp) ----
inline ActiveSet g_active;

// Rows for every table (a renderer's own, for the title it runs), before anything else of this half
// is called: the option is on with them even without KYTY_FOLIAGE_FILE.
void SetDefaultRows(std::string rows);
// KYTY_FOLIAGE_FILE or default rows given (read once).
[[nodiscard]] bool        Enabled() noexcept;
[[nodiscard]] inline bool Active() {
	return g_active.Count() != 0;
}
// The pins of one draw's vertex program (none while STILL is off).
[[nodiscard]] Effect ForDraw(uint64_t vs_hash, uint64_t ps_hash, bool ps_known);
// The table has a fast row with nostore for this vertex program (any scene, any pixel program):
// the feedback-store detector's "listed" (feedbackStore.h).
[[nodiscard]] bool ListedNoStore(uint64_t vs_hash);
// Window thread: Shift+8. -> headline and line 2 for the toast.
void OnKey(std::string& headline, std::string& line2);
// The table has fast rows (Shift+7 is the FAST key then; else Shift+7 stays grass).
[[nodiscard]] bool FastEnabled() noexcept;
// Window thread: Shift+7 (FAST level off -> 1 -> 2 -> off). -> headline and line 2 for the toast.
void OnFastKey(std::string& headline, std::string& line2);
// KYTY_WIND_STEPS_KEY=1 and the table has steps rows: Shift+4 is the wind detail key (else the
// panel as before).
[[nodiscard]] bool StepsEnabled() noexcept;
// Window thread: Shift+4 (the game's -> 1 -> off -> ...). -> headline and line 2 for the toast.
void OnStepsKey(std::string& headline, std::string& line2);
// Command-processor flip (sceneSkip.cpp OnCpFlip): the scene of the next draws.
void OnScene(const std::string& scene);
// KYTY_FOLIAGE_PREWARM (default 1 while KYTY_FOLIAGE_FILE is given; 0 = off): the pipeline list
// prepare / replay also builds every switchable state of each listed wind pipeline
// (PrewarmEffects of the loaded table). Empty when off or the program has no row.
[[nodiscard]] bool                PrewarmEnabled() noexcept;
[[nodiscard]] std::vector<Effect> PrewarmEffectsLoaded(uint64_t vs_hash, uint64_t ps_hash,
                                                       bool ps_known);
// The same, but only the launch state's (KYTY_FOLIAGE_START, KYTY_WIND_STEPS).
[[nodiscard]] std::vector<Effect> LaunchEffectsLoaded(uint64_t vs_hash, uint64_t ps_hash,
                                                      bool ps_known);
// The 4 panel lines (empty when off).
[[nodiscard]] std::vector<std::string> Panel();

} // namespace Libs::Graphics::FoliageLever
