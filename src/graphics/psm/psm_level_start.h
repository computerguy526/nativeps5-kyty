#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_LEVEL_START_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_LEVEL_START_H_

// psm: when a game goes in a level (diagnostic, off unless NPS5_PSM_LEVEL_START=1 or NPS5_PSM_DUMP_AFTER_LEVEL is set).
// Test frame dumps timed from the process start land in the warning screens and the loading; a regression set needs
// pictures at fixed times AFTER a level starts. Plain C++ (tests/psm/psm_level_start_test.cpp), no clock, no GPU.
//
// LevelDetector: fed once per present (time, flip, wall ms since the last present, draws encoded in the frame) and
// with Hint() when the runtime names a new scene (nps5_vfs_current_scene: the levels/<name> folder the game opened
// files in; NPS5_SCENE_OPEN_KEY changes the key; or the -map argument of the guest). A level starts when the game
// shows a STABLE picture: `stable_frames` frames in a row, spanning `stable_s`, each with at least `min_draws` draws
// and no longer than `max_dt_ms` (a menu, a loading screen and a load stall are not). Then:
//   - with a name source (a Hint came): only the next Hint arms the next level (a cutscene, a pause or a menu inside
//     a level is not a level);
//   - without: the next level is armed by a load phase, `load_s` of frames that are not stable pictures, or one frame
//     of `hard_dt_ms`; shorter gaps (a cutscene cut, a pause menu) do not count.
// The event's time and flip are those of the FIRST frame of the stable run (the picture the player gets first).
//
// LevelDumps: NPS5_PSM_DUMP_AFTER_LEVEL=+3,+8,+15 (seconds after each level start), +f120 (flips after: for a slow
// run where the game's time is not the wall time), level=<name>[|<name>...] (a name may end in *), max=<n> (pictures
// per level, default 8). One picture a frame; a time reached while the one before waits comes after it.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace Libs::Graphics::Psm {

struct LevelRule {
	uint32_t min_draws     = 300;
	double   max_dt_ms     = 250.0;
	int      stable_frames = 60;
	double   stable_s      = 1.0;
	double   load_s        = 4.0;
	double   hard_dt_ms    = 2000.0;
	bool     named         = false; // names only: no level before the first Hint
};

struct LevelFrame {
	double   t     = 0; // seconds, any clock that does not run back
	uint64_t flip  = 0;
	double   dt_ms = 0; // wall ms since the last frame (0: the first)
	uint32_t draws = 0; // draws encoded in the frame
};

struct LevelEvent {
	std::string name; // "" = not known
	double      t = 0, detected_t = 0;
	uint64_t    flip = 0;
	int         index = 0; // 1.. : levels seen
	const char* source = "";
};

class LevelDetector {
public:
	void Init(const LevelRule& rule) {
		*this  = LevelDetector {};
		m_rule = rule;
		m_hint = rule.named;
	}

	// The runtime names the scene the game is in: a level starts when the picture is stable after this. `source`
	// is a string with static lifetime ("scene", "map").
	void Hint(const std::string& name, const char* source = "scene") {
		m_hint     = true;
		m_seeking  = true;
		m_name     = name;
		m_source   = source;
		m_run      = 0;
		m_bad_open = false;
	}

	// A name for a level the stable-picture rule finds (the -map argument), used when no Hint names it.
	void SetDefaultName(const std::string& name) { m_default_name = name; }

	// True when this frame completes a level start: `out` says which.
	[[nodiscard]] bool Frame(const LevelFrame& f, LevelEvent& out) {
		const bool play = f.draws >= m_rule.min_draws && f.dt_ms <= m_rule.max_dt_ms;
		if (!play) {
			if (!m_bad_open) m_bad_open = true, m_bad_t = f.t;
			m_run = 0;
			if (!m_hint && !m_seeking && (f.t - m_bad_t >= m_rule.load_s || f.dt_ms >= m_rule.hard_dt_ms)) m_seeking = true;
			return false;
		}
		m_bad_open = false;
		if (m_run == 0) m_run_t = f.t, m_run_flip = f.flip;
		m_run++;
		if (!m_seeking || m_run < m_rule.stable_frames || f.t - m_run_t < m_rule.stable_s) return false;
		if (m_hint && m_name.empty()) return false; // named titles: only after a Hint
		m_seeking = false;
		out.name       = !m_name.empty() ? m_name : m_default_name;
		out.t          = m_run_t;
		out.detected_t = f.t;
		out.flip       = m_run_flip;
		out.index      = ++m_count;
		out.source     = m_hint ? m_source : "stable-draws";
		m_name.clear();
		return true;
	}

	[[nodiscard]] bool Seeking() const { return m_seeking; }
	[[nodiscard]] int  Count() const { return m_count; }

private:
	LevelRule   m_rule;
	bool        m_hint = false, m_seeking = true, m_bad_open = false;
	std::string m_name, m_default_name;
	const char* m_source = "scene";
	int         m_run = 0, m_count = 0;
	double      m_run_t = 0, m_bad_t = 0;
	uint64_t    m_run_flip = 0;
};

// "-map NAME" in NPS5_GUEST_ARGS (space separated): NAME, or "".
[[nodiscard]] inline std::string MapArg(const char* args) {
	std::string out;
	if (args == nullptr) return out;
	const std::string s = args;
	size_t            i = 0;
	std::vector<std::string> w;
	while (i < s.size()) {
		while (i < s.size() && s[i] == ' ') i++;
		size_t j = i;
		while (j < s.size() && s[j] != ' ') j++;
		if (j > i) w.push_back(s.substr(i, j - i));
		i = j;
	}
	for (size_t k = 0; k + 1 < w.size(); k++) {
		if (w[k] == "-map") return w[k + 1];
	}
	return out;
}

// A file name part: letters, digits, '_', '-', '.', everything else '_'.
[[nodiscard]] inline std::string LevelFileName(const std::string& name) {
	std::string out;
	for (char c: name) out += (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.') ? c : '_';
	return out.empty() ? "unknown" : out.substr(0, 48);
}

struct LevelDump {
	std::string file;  // frame_L<k>_<name>_+<s>.bmp
	int         level = 0;
};

class LevelDumps {
public:
	// `spec`: NPS5_PSM_DUMP_AFTER_LEVEL's text (null / no time: nothing is dumped).
	void Init(const char* spec) {
		*this = LevelDumps {};
		const std::string s = spec != nullptr ? spec : "";
		size_t            i = 0;
		while (i <= s.size() && !s.empty()) {
			size_t j = s.find(',', i);
			if (j == std::string::npos) j = s.size();
			const std::string tok = s.substr(i, j - i);
			i                     = j + 1;
			if (tok.rfind("level=", 0) == 0) {
				size_t a = 6;
				while (a <= tok.size()) {
					size_t b = tok.find('|', a);
					if (b == std::string::npos) b = tok.size();
					if (b > a) m_filter.push_back(tok.substr(a, b - a));
					a = b + 1;
				}
			} else if (tok.rfind("max=", 0) == 0) {
				m_max = std::max(1, std::atoi(tok.c_str() + 4));
			} else if (tok.size() > 1 && tok[0] == '+') {
				Target t;
				t.text = tok.substr(1);
				if (t.text[0] == 'f') {
					t.flips = std::strtoull(t.text.c_str() + 1, nullptr, 10);
					t.by_flip = true;
					if (t.flips == 0) continue;
				} else {
					char* end = nullptr;
					t.secs    = std::strtod(t.text.c_str(), &end);
					if (end == t.text.c_str() || !(t.secs >= 0)) continue;
				}
				m_targets.push_back(t);
			}
		}
		m_on = !m_targets.empty();
	}

	[[nodiscard]] bool On() const { return m_on; }

	// A level started (counted whether or not it is dumped).
	void Level(const LevelEvent& e) {
		m_index    = e.index;
		m_name     = e.name;
		m_t        = e.t;
		m_flip     = e.flip;
		m_taken    = 0;
		m_next     = 0;
		m_matches  = Matches(e.name);
		for (auto& t: m_targets) t.done = false;
	}

	// Once per frame: is this one saved, and as what?
	[[nodiscard]] bool Due(double t, uint64_t flip, LevelDump& out) {
		if (!m_on || m_index == 0 || !m_matches || m_taken >= m_max) return false;
		for (auto& tg: m_targets) {
			if (tg.done) continue;
			const bool ready = tg.by_flip ? flip >= m_flip + tg.flips : t - m_t >= tg.secs;
			if (!ready) continue;
			tg.done = true;
			m_taken++;
			out.level = m_index;
			out.file  = "frame_L" + std::to_string(m_index) + "_" + LevelFileName(m_name.empty() ? "unknown" : m_name) + "_+" + tg.text + ".bmp";
			return true;
		}
		return false;
	}

	[[nodiscard]] static bool Glob(const std::string& pattern, const std::string& name) {
		if (!pattern.empty() && pattern.back() == '*') return name.compare(0, pattern.size() - 1, pattern, 0, pattern.size() - 1) == 0;
		return pattern == name;
	}

private:
	struct Target {
		std::string text;
		double      secs  = 0;
		uint64_t    flips = 0;
		bool        by_flip = false, done = false;
	};
	[[nodiscard]] bool Matches(const std::string& name) const {
		if (m_filter.empty()) return true;
		for (const auto& p: m_filter) {
			if (Glob(p, name)) return true;
		}
		return false;
	}
	std::vector<Target>      m_targets;
	std::vector<std::string> m_filter;
	std::string              m_name;
	int                      m_max = 8, m_index = 0, m_taken = 0, m_next = 0;
	double                   m_t = 0;
	uint64_t                 m_flip = 0;
	bool                     m_on = false, m_matches = true;
};

// NPS5_PSM_CAPTURE_AFTER_LEVEL=+1[,+2,level=<name>,max=<n>] (off; diagnosis, local runs only): the passes of one whole
// frame at these times after each level start (the lines and pictures of NPS5_PSM_DUMP_FRAME), and that same frame's
// picture as capture_L<k>_<name>_+<s>.bmp. The time falls due at a present; the frame drawn after it is the captured
// one, and its picture is the next present's: passes and picture are of one frame.
class LevelCapture {
public:
	void Init(const char* spec) {
		m_times.Init(spec);
		m_file.clear();
	}
	[[nodiscard]] bool On() const { return m_times.On(); }
	void               Level(const LevelEvent& e) { m_times.Level(e); }
	// Once per present. True: the frame drawn from now on is captured. `picture`: this present's name when it shows a
	// captured frame ("" otherwise).
	[[nodiscard]] bool Tick(double t, uint64_t flip, std::string& picture) {
		picture = m_file;
		m_file.clear();
		LevelDump d;
		if (!m_times.Due(t, flip, d)) return false;
		m_file = "capture" + d.file.substr(5); // frame_L... -> capture_L...
		return true;
	}

private:
	LevelDumps  m_times;
	std::string m_file;
};

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_LEVEL_START_H_
