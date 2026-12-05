#pragma once

// nps5 foliage levers (opt-in look/cost test keys for instanced foliage; default off, nothing is read
// and nothing runs without the switch):
//   KYTY_FOLIAGE_FILE=<table>   vertex/pixel program pairs the two levers act on (game data stays in
//                               the player's local file; this code names no game).
//   Keys (need KYTY_SCENE_KEYS=1, which hosts the toast and the 4 help panel):
//     Shift+7  THIN cycle: off -> 1/2 -> 1/4 -> off. A listed direct draw of n instances draws
//              ceil(n / s) instances and its vertex program runs guest instance k * s for host
//              instance k (the program variant carries s in its static key), so exactly the guest
//              instances 0, s, 2s, ... remain: density thins evenly, nothing is truncated.
//     Shift+8  STILL toggle: the listed vertex programs read a pinned value for one const-buffer
//              dword (the row's byte offset, e.g. the wind time), so the foliage stops moving.
//   KYTY_FOLIAGE_START=thin=2,still=1   the state the launch starts with (default all off).
//
// Table (tab separated, # comments). Scene `*` = every scene; ps `-` = any pixel program:
//   thin   <scene|*> <vs hex> <ps hex|->
//   still  <scene|*> <vs hex> <ps hex|-> <byte offset> [<value hex u32>, default 0]
// Apply THIN to every pass that draws the same instances (depth prepass, G-buffer, shadow), or a
// depth-equal pass shows holes where the prepass still has the dropped instances.
//
// Indirect draws (GPU instance count) are never thinned (their count is not known on the CPU).
// This header is pure (no emulator, no GPU) so tests/FoliageLeverTests.cpp is a plain executable.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace Libs::Graphics::FoliageLever {

inline constexpr size_t   kMaxRows      = 64; // per scene (the draw path scans only the published ones)
inline constexpr uint32_t kMaxStride    = 16;
inline constexpr std::array<uint32_t, 3> kThinCycle {0, 2, 4}; // Shift+7 steps (0 = off)

enum class Kind : uint8_t { Thin, Still };

struct Row {
	Kind        kind = Kind::Thin;
	std::string scene; // "*" = every scene
	uint64_t    vs     = 0;
	uint64_t    ps     = 0;
	bool        has_ps = false;
	uint32_t    offset = 0; // still: const-buffer byte offset (dword aligned)
	uint32_t    value  = 0; // still: the pinned dword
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

inline Table ParseTable(std::string_view text) {
	Table t;
	for (auto line: Detail::Split(text, '\n')) {
		while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
			line.remove_suffix(1);
		if (line.empty() || line.front() == '#') continue;
		const auto f = Detail::Split(line, '\t');
		Row        r;
		bool       ok = false;
		if (f[0] == "thin" && f.size() == 4) {
			r.kind = Kind::Thin;
			ok     = true;
		} else if (f[0] == "still" && (f.size() == 5 || f.size() == 6)) {
			r.kind     = Kind::Still;
			uint64_t o = 0, v = 0;
			ok         = Detail::ParseDec(f[4], o) && o % 4 == 0 && o < 0x10000;
			if (ok && f.size() == 6) ok = Detail::ParseHex(f[5], v, 8);
			r.offset = static_cast<uint32_t>(o);
			r.value  = static_cast<uint32_t>(v);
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

// The lever state the keys change.
struct State {
	uint32_t stride = 0; // 0 = THIN off, else 2 / 4
	bool     still  = false;
	bool operator==(const State&) const = default;
};

// "thin=2,still=1" (either part optional; thin 0/1 = off). false on anything else.
inline bool ParseStart(std::string_view spec, State& out) {
	State s;
	if (spec.empty()) return false;
	for (const auto item: Detail::Split(spec, ',')) {
		const auto eq = item.find('=');
		if (eq == std::string_view::npos) return false;
		uint64_t v = 0;
		if (!Detail::ParseDec(item.substr(eq + 1), v)) return false;
		const auto name = item.substr(0, eq);
		if (name == "thin" && v <= kMaxStride)
			s.stride = v <= 1 ? 0u : static_cast<uint32_t>(v);
		else if (name == "still" && v <= 1)
			s.still = v == 1;
		else
			return false;
	}
	out = s;
	return true;
}

// Shift+7: the next THIN step (a stride outside the cycle, e.g. from KYTY_FOLIAGE_START, goes off).
inline uint32_t NextStride(uint32_t stride) {
	for (size_t i = 0; i < kThinCycle.size(); i++) {
		if (kThinCycle[i] == stride) return kThinCycle[(i + 1) % kThinCycle.size()];
	}
	return 0;
}

// Instances a thinned draw carries, and the guest instance its host instance k runs (what the
// program variant computes).
[[nodiscard]] inline constexpr uint32_t ThinnedCount(uint32_t instances, uint32_t stride) {
	return stride <= 1 ? instances : instances / stride + (instances % stride != 0 ? 1u : 0u);
}
[[nodiscard]] inline constexpr uint32_t GuestInstance(uint32_t host_instance, uint32_t stride) {
	return stride <= 1 ? host_instance : host_instance * stride;
}

// What the levers do to one draw.
struct Effect {
	uint32_t stride = 0; // > 1: thin
	bool     pin    = false;
	uint32_t offset = 0;
	uint32_t value  = 0;
	[[nodiscard]] bool Any() const { return stride > 1 || pin; }
	bool               operator==(const Effect&) const = default;
};

// The rows that act in `scene` under `state` (THIN rows only when thin is on, STILL rows only when
// still is on).
inline std::vector<Row> SelectActive(const Table& table, std::string_view scene, const State& st) {
	std::vector<Row> out;
	for (const auto& r: table.rows) {
		if (r.scene != "*" && r.scene != scene) continue;
		if (r.kind == Kind::Thin && st.stride <= 1) continue;
		if (r.kind == Kind::Still && !st.still) continue;
		if (out.size() < kMaxRows) out.push_back(r);
	}
	return out;
}

// The published rows the draw path reads: a fixed lock-free array, written by one thread at a time
// (a flip, a key press). A draw that races a publish sees the old or the new set for one draw.
struct ActiveSet {
	std::array<std::atomic<uint64_t>, kMaxRows> vs {};
	std::array<std::atomic<uint64_t>, kMaxRows> ps {};
	std::array<std::atomic<uint32_t>, kMaxRows> word {}; // bit 0 has_ps, bit 1 still, bits 8.. stride
	std::array<std::atomic<uint32_t>, kMaxRows> offset {};
	std::array<std::atomic<uint32_t>, kMaxRows> value {};
	std::atomic<uint32_t>                       count {0};

	void Publish(const std::vector<Row>& rows, uint32_t stride) {
		count.store(0, std::memory_order_release);
		uint32_t n = 0;
		for (const auto& r: rows) {
			if (n >= kMaxRows) break;
			vs[n].store(r.vs, std::memory_order_relaxed);
			ps[n].store(r.ps, std::memory_order_relaxed);
			const uint32_t w = (r.has_ps ? 1u : 0u) | (r.kind == Kind::Still ? 2u : 0u) |
			                   ((r.kind == Kind::Thin ? stride : 0u) << 8u);
			word[n].store(w, std::memory_order_relaxed);
			offset[n].store(r.offset, std::memory_order_relaxed);
			value[n].store(r.value, std::memory_order_relaxed);
			n++;
		}
		count.store(n, std::memory_order_release);
	}
	[[nodiscard]] uint32_t Count() const { return count.load(std::memory_order_relaxed); }
	// ps_known: the draw has a pixel program. A row with a pixel program never matches one without.
	[[nodiscard]] Effect Lookup(uint64_t vs_hash, uint64_t ps_hash, bool ps_known) const {
		Effect     e;
		const auto n = count.load(std::memory_order_acquire);
		for (uint32_t i = 0; i < n; i++) {
			if (vs[i].load(std::memory_order_relaxed) != vs_hash) continue;
			const uint32_t w = word[i].load(std::memory_order_relaxed);
			if ((w & 1u) != 0 && !(ps_known && ps[i].load(std::memory_order_relaxed) == ps_hash))
				continue;
			if ((w & 2u) != 0) {
				if (!e.pin) {
					e.pin    = true;
					e.offset = offset[i].load(std::memory_order_relaxed);
					e.value  = value[i].load(std::memory_order_relaxed);
				}
			} else if ((w >> 8u) > 1u && e.stride == 0) {
				e.stride = w >> 8u;
			}
		}
		return e;
	}
};

// Toast / panel text.
inline std::string ThinText(uint32_t stride) {
	return stride <= 1 ? std::string("OFF") : "1/" + std::to_string(stride);
}
inline std::string Headline(bool thin_key, const State& s) {
	return thin_key ? "Foliage thin: " + ThinText(s.stride)
	                : std::string("Foliage sway: ") + (s.still ? "STILL" : "on");
}
// The two lines the 4 panel adds (counts = rows of the current scene per lever).
inline std::vector<std::string> PanelLines(const State& s, uint32_t thin_rows, uint32_t still_rows) {
	return {"S+7 thin      " + ThinText(s.stride) + "   (" + std::to_string(thin_rows) +
	            " shader pairs, cycles off > 1/2 > 1/4)",
	        std::string("S+8 sway      ") + (s.still ? "STILL " : "on    ") + "(" +
	            std::to_string(still_rows) + " shader pairs, frozen wind)"};
}

// ---- runtime half (foliageLever.cpp) ----
inline ActiveSet g_active;

// KYTY_FOLIAGE_FILE given (read once).
[[nodiscard]] bool Enabled() noexcept;
[[nodiscard]] inline bool Active() {
	return g_active.Count() != 0;
}
// The draw being prepared on this thread is a direct draw (instance count known on the CPU):
// only those may thin. Set by DrawIndex / DrawAuto around their preparation.
struct DirectDrawScope {
	DirectDrawScope(bool direct);
	~DirectDrawScope();
	DirectDrawScope(const DirectDrawScope&)            = delete;
	DirectDrawScope& operator=(const DirectDrawScope&) = delete;
	bool previous;
};
// The levers for one draw's programs (stride only on a direct draw).
[[nodiscard]] Effect ForDraw(uint64_t vs_hash, uint64_t ps_hash, bool ps_known);
// The speculative (draw-prep) preparation does not know the draw kind: a listed pair goes the
// serial way while a lever is on.
[[nodiscard]] bool Listed(uint64_t vs_hash, uint64_t ps_hash, bool ps_known);
// Window thread: Shift+7 (thin_key) / Shift+8. -> headline and line 2 for the toast.
void OnKey(bool thin_key, std::string& headline, std::string& line2);
// Command-processor flip (sceneSkip.cpp OnCpFlip): the scene of the next draws.
void OnScene(const std::string& scene);
// The 4 panel lines (empty when off).
[[nodiscard]] std::vector<std::string> Panel();

} // namespace Libs::Graphics::FoliageLever
