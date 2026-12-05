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
//
// Table (tab separated, # comments). Scene `*` = every scene; ps `-` = any pixel program:
//   still  <scene|*> <vs hex> <ps hex|-> <byte offset>[,<byte offset>...] [<value hex u32>]
// (value default 0).
// At most kMaxPins offsets per row (dword aligned). A pin acts on scalar const-buffer loads of that
// immediate byte offset (no SGPR offset) in the listed program only.
// This header is pure (no emulator, no GPU) so tests/FoliageLeverTests.cpp is a plain executable.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace Libs::Graphics::FoliageLever {

inline constexpr size_t   kMaxRows = 128; // per scene (the draw path scans only the published ones)
inline constexpr uint32_t kMaxPins = 4;   // const-buffer dwords per program

// The pinned dwords of one program (also the static-key words of its variant).
struct Pins {
	uint32_t                       count = 0;
	std::array<uint32_t, kMaxPins> offset {}; // byte offsets, dword aligned, ascending, unique
	uint32_t                       value = 0; // the dword every pinned load reads
	bool                           operator==(const Pins&) const = default;
};

struct Row {
	std::string scene; // "*" = every scene
	uint64_t    vs     = 0;
	uint64_t    ps     = 0;
	bool        has_ps = false;
	Pins        pins;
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

inline Table ParseTable(std::string_view text) {
	Table t;
	for (auto line: Detail::Split(text, '\n')) {
		while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
			line.remove_suffix(1);
		if (line.empty() || line.front() == '#') continue;
		const auto f = Detail::Split(line, '\t');
		Row        r;
		bool ok = f[0] == "still" && (f.size() == 5 || f.size() == 6) && ParseOffsets(f[4], r.pins);
		if (ok && f.size() == 6) {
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

// The state the key changes.
struct State {
	bool still                          = false;
	bool operator==(const State&) const = default;
};

// "still=1" / "still=0". false on anything else.
inline bool ParseStart(std::string_view spec, State& out) {
	if (spec == "still=1" || spec == "still=0") {
		out.still = spec.back() == '1';
		return true;
	}
	return false;
}

// What the option does to one draw.
struct Effect {
	Pins               pins;
	[[nodiscard]] bool Any() const { return pins.count != 0; }
	bool               operator==(const Effect&) const = default;
};

// The rows that act in `scene` (none while STILL is off).
inline std::vector<Row> SelectActive(const Table& table, std::string_view scene, const State& st) {
	std::vector<Row> out;
	if (!st.still) return out;
	for (const auto& r: table.rows) {
		if (r.scene != "*" && r.scene != scene) continue;
		if (out.size() < kMaxRows) out.push_back(r);
	}
	return out;
}

// Rows of `scene` whatever the state (panel count).
inline uint32_t SceneRows(const Table& table, std::string_view scene) {
	return static_cast<uint32_t>(SelectActive(table, scene, State {true}).size());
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
			return e;
		}
		return e;
	}
};

// Toast / panel text.
inline std::string Headline(const State& s) {
	return std::string("Foliage sway: ") + (s.still ? "STILL" : "on");
}
// The line the 4 panel adds (rows = programs of the current scene).
inline std::string PanelLine(const State& s, uint32_t rows) {
	return std::string("S+8 sway      ") + (s.still ? "STILL " : "on    ") + "(" +
	       std::to_string(rows) + " wind programs, frozen wind)";
}

// ---- runtime half (foliageLever.cpp) ----
inline ActiveSet g_active;

// KYTY_FOLIAGE_FILE given (read once).
[[nodiscard]] bool        Enabled() noexcept;
[[nodiscard]] inline bool Active() {
	return g_active.Count() != 0;
}
// The pins of one draw's vertex program (none while STILL is off).
[[nodiscard]] Effect ForDraw(uint64_t vs_hash, uint64_t ps_hash, bool ps_known);
// Window thread: Shift+8. -> headline and line 2 for the toast.
void OnKey(std::string& headline, std::string& line2);
// Command-processor flip (sceneSkip.cpp OnCpFlip): the scene of the next draws.
void OnScene(const std::string& scene);
// The 4 panel lines (empty when off).
[[nodiscard]] std::vector<std::string> Panel();

} // namespace Libs::Graphics::FoliageLever
