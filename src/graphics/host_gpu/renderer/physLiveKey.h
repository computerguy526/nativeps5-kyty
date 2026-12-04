#pragma once

// nps5 playtest: the live physics mode key (NPS5_PHYS_LIVE_KEY=1, default off: nothing is read,
// nothing is written, key 9 keeps its scenery meaning).
// Key: 9 (was 0; moved 2026-12-04 so the cheat keys keep 0 and -). With the switch on, 9 and
// Shift+9 are the physics key and the scenery "9 other" toggle is shadowed (its panel line says
// so).
//
// Key 9 (number row or numpad) cycles the physics dt handling of the recompiled title's [physsub]
// runtime, so one session can compare flicker:
//   clamp -> split -> clamp-noobj -> off -> clamp
//     clamp        world step clamped to 1/25 s + the object dt clamps
//     split        world step substepped (<= 4 x 1/25 s) + attach once + the object dt clamps
//     clamp-noobj  world step clamped, object dt clamps off
//     off          stock dt (wrapped physics steps run unchanged)
// Shift+9 shows the current mode again. Each press writes the state file atomically (write
// <file>.tmp, rename): "seq=<n>\nmode=<name>\npid=<pid>\n". The runtime (same process) checks it at
// a frame boundary and logs "[physsub] live mode -> <name> (key ...)".
//   NPS5_PHYS_LIVE_FILE=<path>  the state file (default ${TMPDIR:-/tmp}/nps5_physlive_<pid>; the
//                               runtime computes the same default)
// The start mode shown before any press is derived from the launch switches
// (NPS5_PHYS_SUBSTEP_WORLD_CLAMP / NPS5_PHYS_DTCLAMP_OBJ / NPS5_PHYS_SUBSTEP(_WORLD)).
//   NPS5_PHYS_LIVE_OBJONLY=1  a title whose physics has no world step shim, only object dt clamps
//                             (PPSA01325): key 9 toggles clamp <-> off (the object clamps on /
//                             off), start = clamp when NPS5_PHYS_DTCLAMP_OBJ selects slots, else
//                             off.
//
// This header is pure (no emulator, no SDL, no files) so tests/PhysLiveKeyTests.cpp is a plain
// executable. The runtime half (environment, file, toast, help panel line) is in sceneSkip.cpp.

#include <cstdint>
#include <string>
#include <string_view>

namespace Libs::Graphics::PhysLive {

enum class Mode : uint8_t { Clamp = 0, Split = 1, ClampNoObj = 2, Off = 3 };
inline constexpr int kModeCount = 4;

inline constexpr const char* ModeName(Mode m) noexcept {
	switch (m) {
		case Mode::Clamp: return "clamp";
		case Mode::Split: return "split";
		case Mode::ClampNoObj: return "clamp-noobj";
		case Mode::Off: return "off";
	}
	return "clamp";
}

inline constexpr const char* ModeWhat(Mode m) noexcept {
	switch (m) {
		case Mode::Clamp: return "world clamp 1/25 + object clamps";
		case Mode::Split: return "world substeps + attach once + object clamps";
		case Mode::ClampNoObj: return "world clamp 1/25, object clamps off";
		case Mode::Off: return "stock dt";
	}
	return "";
}

inline constexpr Mode Next(Mode m) noexcept {
	return static_cast<Mode>((static_cast<int>(m) + 1) % kModeCount);
}

// "1" exactly = on (the switch convention of the other nps5 keys).
inline bool EnvIsOne(const char* v) noexcept {
	return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// NPS5_PHYS_DTCLAMP_OBJ selects slots: set, not empty, not "0".
inline bool StartModeObjOnly(const char* dtclamp_obj) noexcept {
	return dtclamp_obj != nullptr && dtclamp_obj[0] != '\0' &&
	       !(dtclamp_obj[0] == '0' && dtclamp_obj[1] == '\0');
}

// The mode the launch switches give (shown before the first press; the first press goes to the
// next one). NULL = not set. The runtime defaults: NPS5_PHYS_SUBSTEP=1, _WORLD=1, WORLD_CLAMP=0.
inline Mode StartMode(const char* world_clamp, const char* dtclamp_obj, const char* substep,
                      const char* world) noexcept {
	const bool off_all   = substep != nullptr && substep[0] == '0' && substep[1] == '\0';
	const bool off_world = world != nullptr && world[0] == '0' && world[1] == '\0';
	if (off_all || off_world) return Mode::Off;
	const bool obj = StartModeObjOnly(dtclamp_obj); // "0" selects no slot (the runtime's reading)
	if (EnvIsOne(world_clamp)) return obj ? Mode::Clamp : Mode::ClampNoObj;
	return Mode::Split;
}

// Object-only titles (NPS5_PHYS_LIVE_OBJONLY=1): two modes.
inline constexpr Mode NextObjOnly(Mode m) noexcept {
	return m == Mode::Clamp ? Mode::Off : Mode::Clamp;
}
inline constexpr const char* ModeWhatObjOnly(Mode m) noexcept {
	return m == Mode::Clamp ? "object dt clamps on" : "object dt clamps off (stock dt)";
}

// The state file text the runtime parses.
inline std::string StateText(uint32_t seq, Mode m, long pid) {
	return "seq=" + std::to_string(seq) + "\nmode=" + ModeName(m) + "\npid=" + std::to_string(pid) +
	       "\n";
}

// NPS5_PHYS_LIVE_FILE when set, else <tmpdir or /tmp>/nps5_physlive_<pid>.
inline std::string StatePath(const char* file, const char* tmpdir, long pid) {
	if (file != nullptr && file[0] != '\0') return file;
	std::string d = tmpdir != nullptr && tmpdir[0] != '\0' ? tmpdir : "/tmp";
	if (d.back() != '/') d += '/';
	return d + "nps5_physlive_" + std::to_string(pid);
}

// The key: physical 9 on the number row or the numpad (kKeyDigit; the caller maps the scancode to
// the digit 0..9 or -1, as the scenery keys do).
inline constexpr int  kKeyDigit   = 9;
inline constexpr char kKeyLabel[] = "9";
inline constexpr bool IsKeyDigit(int digit) noexcept {
	return digit == kKeyDigit;
}
// The scenery panel line of the same digit ("9  ...") is shadowed while the physics key is on.
inline bool ShadowsSceneLine(std::string_view line) noexcept {
	return line.size() >= 3 && line[0] == kKeyLabel[0] && line[1] == ' ' && line[2] == ' ';
}
inline std::string ShadowedSceneLine() {
	return std::string(kKeyLabel) + "  (physics key now, see below)";
}
enum class KeyAction : uint8_t { None, Cycle, Show };
inline constexpr KeyAction ActionFor(bool is_key, bool shift) noexcept {
	return !is_key ? KeyAction::None : shift ? KeyAction::Show : KeyAction::Cycle;
}

// The state machine: the current mode and the press counter. Not thread safe (the caller locks).
class Controller {
public:
	void Init(Mode start, bool obj_only = false) {
		m_obj_only = obj_only;
		m_mode     = obj_only ? (start == Mode::Clamp ? Mode::Clamp : Mode::Off) : start;
		m_seq      = 0;
	}
	[[nodiscard]] bool     ObjOnly() const { return m_obj_only; }
	[[nodiscard]] Mode     Current() const { return m_mode; }
	[[nodiscard]] uint32_t Seq() const { return m_seq; }
	// Cycle: next mode, seq + 1. -> the new mode.
	Mode Cycle() {
		m_mode = m_obj_only ? NextObjOnly(m_mode) : Next(m_mode);
		m_seq++;
		return m_mode;
	}
	[[nodiscard]] std::string Headline() const {
		return std::string("Physics: ") + ModeName(m_mode);
	}
	[[nodiscard]] std::string Line2() const { return What(); }
	// The help panel (key 4) line.
	[[nodiscard]] std::string PanelLine() const {
		return std::string(kKeyLabel) + "  physics    " + ModeName(m_mode) + "   (" + What() +
		       ")  " + kKeyLabel + " cycles, Shift+" + kKeyLabel + " shows";
	}
	// "[physkey] key 9: seq 3 -> clamp-noobj (state file ...)"
	[[nodiscard]] std::string LogLine(std::string_view path) const {
		return std::string("[physkey] key ") + kKeyLabel + ": seq " + std::to_string(m_seq) +
		       " -> " + ModeName(m_mode) + " (state file " + std::string(path) + ")";
	}

private:
	[[nodiscard]] std::string What() const {
		return m_obj_only ? ModeWhatObjOnly(m_mode) : ModeWhat(m_mode);
	}
	bool     m_obj_only = false;
	Mode     m_mode     = Mode::Clamp;
	uint32_t m_seq      = 0;
};

} // namespace Libs::Graphics::PhysLive
