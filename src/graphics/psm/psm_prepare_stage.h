#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_PREPARE_STAGE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_PREPARE_STAGE_H_

// psmetal: where the first draw's wait is (DRR load stall, PPSA34056, 12-15). Two small pieces apart from Metal and files,
// so that tests can drive them with synthetic times (tests/psm/psm_prepare_stage_test.cpp):
//
//  - Tracker: the stage a thread of the prepare is in (the caller's StartPrepare, the list loader) and since when. Enter()
//    gives the line for the stage that ended; Beat() the line for a stage that has lasted too long, so that a stall
//    names its stage ("still in list-items after 35 s") instead of a card that says "preparing 1".
//  - LoaderWatch: the first draw's wait has one token that is the list loader's (it holds the draw until it knows whether
//    the list is built). When nothing else is outstanding and the prepare shows no progress at all for a while, the token
//    is given up: the list's items are then queued behind the game like those of a prepared list. NPS5_PSM_PREPARE_LOADER_STALL_S
//    (default 30; 0 = never give up). Any progress (a program translated, an item built) restarts the time, so a slow
//    first start that works is never cut.
//
//   NPS5_PSM_PREPARE_BEAT_S=n   a line every n s while a stage lasts (default 5; 0 = off)
//
// Header only.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>

namespace Libs::Graphics::Psm::Cache::Stage {

class Tracker {
public:
	explicit Tracker(std::string who = {}): m_who(std::move(who)) {}

	// Moves to stage `name` at now_ms; the line for the stage that ended ("" when there was none).
	std::string Enter(const std::string& name, uint64_t now_ms) {
		std::scoped_lock lock(m_mutex);
		std::string      line;
		if (!m_name.empty()) {
			line = Format("%s done in %llu ms", m_name, now_ms - std::min(now_ms, m_since));
		}
		m_name     = name;
		m_since    = now_ms;
		m_last_say = now_ms;
		return line;
	}
	// The stage ended with nothing after it.
	std::string Leave(uint64_t now_ms) {
		std::scoped_lock lock(m_mutex);
		std::string      line;
		if (!m_name.empty()) {
			line = Format("%s done in %llu ms", m_name, now_ms - std::min(now_ms, m_since));
		}
		m_name.clear();
		return line;
	}
	// A line when a stage has lasted at least `every_ms` since it began or since its last line; "" otherwise.
	std::string Beat(uint64_t now_ms, uint64_t every_ms) {
		std::scoped_lock lock(m_mutex);
		if (every_ms == 0 || m_name.empty() || now_ms < m_last_say + every_ms) {
			return {};
		}
		m_last_say = now_ms;
		return Format("%s: still in it after %llu ms", m_name, now_ms - m_since);
	}
	[[nodiscard]] std::string Name() {
		std::scoped_lock lock(m_mutex);
		return m_name;
	}

private:
	std::string Format(const char* fmt, const std::string& name, uint64_t ms) const {
		char text[256];
		const std::string label = (m_who.empty() ? std::string() : m_who + " ") + "stage " + name;
		std::snprintf(text, sizeof(text), fmt, label.c_str(), static_cast<unsigned long long>(ms));
		return text;
	}
	std::mutex  m_mutex;
	std::string m_who, m_name;
	uint64_t    m_since = 0, m_last_say = 0;
};

// The limit in ms of NPS5_PSM_PREPARE_LOADER_STALL_S (text; null = default 30 s). 0: never.
[[nodiscard]] inline uint64_t StallLimitMs(const char* text) {
	if (text == nullptr || *text == 0) {
		return 30000;
	}
	char*      end = nullptr;
	const auto v   = std::strtoll(text, &end, 10);
	return end == text || v < 0 ? 30000 : static_cast<uint64_t>(std::min<int64_t>(v, 86400)) * 1000;
}

class LoaderWatch {
public:
	// Called every beat with the progress signature (any number that changes when anything is built, translated or counted)
	// and whether the loader's token is all that the first draw still waits for. True: give the token up now.
	bool Stalled(uint64_t now_ms, uint64_t signature, bool only_token, uint64_t limit_ms) {
		if (limit_ms == 0 || !only_token) {
			m_seen_set = false; // (counted from when the token is all that is left)
			return false;
		}
		if (!m_seen_set || signature != m_signature) {
			m_signature = signature;
			m_seen_set  = true;
			m_since     = now_ms;
			return false;
		}
		return now_ms >= m_since + limit_ms;
	}
	void Reset() { m_seen_set = false; }

private:
	uint64_t m_signature = 0, m_since = 0;
	bool     m_seen_set = false;
};

} // namespace Libs::Graphics::Psm::Cache::Stage

#endif
