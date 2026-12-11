// SPDX-License-Identifier: GPL-2.0-only
// Port of the decision model and monitor loop of src/common/hangWatchdog.cpp (StallDetector::Poll, StartMonitor, the report
// names and the KYTY_HANG_WATCHDOG* words). Thread scopes, packet history and the stack snapshot stay with the renderer: the
// caller adds them through the snapshot hook.
#include "keel/diag.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

namespace Keel::Diag::Watchdog {

bool StallDetector::Poll(uint64_t now, uint64_t f, uint64_t s, uint64_t timeout) {
	// flips_only: host submissions do not count as progress (a CP that keeps submitting while the guest never flips again
	// still fires).
	if (flips_only) s = submissions == 0 ? s : submissions;
	if (fired) {
		// Re-armed only after progress, so one stall gives one report.
		if (rearm && (f != flips || s != submissions)) {
			fired         = false;
			flips         = f;
			submissions   = s;
			idle_since_ms = now;
		}
		return false;
	}
	if (!armed) {
		armed         = f != 0 && s != 0;
		flips         = f;
		submissions   = s;
		idle_since_ms = now;
		return false;
	}
	if (f != flips || s != submissions) {
		flips         = f;
		submissions   = s;
		idle_since_ms = now;
		return false;
	}
	if (now >= idle_since_ms && now - idle_since_ms >= timeout) {
		fired = true;
		return true;
	}
	return false;
}

Mode ParseMode(const char* value) {
	if (value != nullptr && (std::strcmp(value, "auto") == 0 || std::strcmp(value, "AUTO") == 0)) {
		return Mode::Auto;
	}
	return value != nullptr && std::strcmp(value, "0") == 0 ? Mode::Off : Mode::On;
}

Config ConfigFromEnvironment(const std::string& default_directory, const char* (*get)(const char*)) {
	if (get == nullptr) {
		get = +[](const char* n) -> const char* { return std::getenv(n); };
	}
	Config c;
	if (const char* d = get("KYTY_HANG_TRACE_DIR"); d != nullptr && *d != 0) {
		c.directory = d;
	} else {
		c.directory = default_directory;
	}
	if (const char* v = get("KYTY_HANG_WATCHDOG_MS"); v != nullptr && *v != 0) {
		c.timeout_ms = std::clamp<uint64_t>(std::strtoull(v, nullptr, 10), 1000, 600000);
	}
	if (const char* v = get("KYTY_HANG_WATCHDOG_REPORTS"); v != nullptr && *v != 0) {
		c.max_reports = static_cast<uint32_t>(std::clamp<uint64_t>(std::strtoull(v, nullptr, 10), 1, 16));
	}
	if (const char* t = get("KYTY_HANG_WATCHDOG_TRIGGER"); t != nullptr) {
		c.trigger = std::strcmp(t, "flips") == 0 ? Trigger::Flips : std::strcmp(t, "periodic") == 0 ? Trigger::Periodic : Trigger::Stopped;
	}
	return c;
}

std::string ReportPath(const std::string& directory, uint32_t number) {
	if (directory.empty()) {
		return {};
	}
	return directory + "/" + (number <= 1 ? std::string("watchdog.txt") : "watchdog-" + std::to_string(number) + ".txt");
}

std::string ReportText(const Report& r, const std::string& extra) {
	std::string t = "Keel hang watchdog report " + std::to_string(r.number) + "\n";
	t += "trigger=stopped-progress\n";
	t += "timeout_ms=" + std::to_string(r.timeout_ms) + "\n";
	t += "idle_ms=" + std::to_string(r.idle_ms) + "\n";
	t += "flips=" + std::to_string(r.flips) + "\n";
	t += "submissions=" + std::to_string(r.submissions) + "\n";
	if (!extra.empty()) {
		t += extra;
		if (extra.back() != '\n') t += "\n";
	}
	return t;
}

bool WriteReport(const Report& report, const std::string& extra) {
	const auto path = report.path;
	if (path.empty()) {
		return false;
	}
	if (const auto slash = path.rfind('/'); slash != std::string::npos && slash != 0) {
		(void)::mkdir(path.substr(0, slash).c_str(), 0755);
	}
	std::FILE* f = std::fopen(path.c_str(), "wb");
	if (f == nullptr) {
		return false;
	}
	const auto text = ReportText(report, extra);
	const bool ok   = std::fwrite(text.data(), 1, text.size(), f) == text.size();
	return std::fclose(f) == 0 && ok;
}

namespace {
std::atomic<uint64_t> g_flips {0}, g_submissions {0};
}

void NoteFlip() noexcept {
	g_flips.fetch_add(1, std::memory_order_relaxed);
}
void NoteSubmission() noexcept {
	g_submissions.fetch_add(1, std::memory_order_relaxed);
}
Progress CurrentProgress() noexcept {
	return {g_flips.load(std::memory_order_relaxed), g_submissions.load(std::memory_order_relaxed)};
}

Monitor::Monitor(Config config, Progress (*progress)(), std::string (*snapshot)(), void (*on_report)(const Report&))
    : m_config(std::move(config)), m_progress(progress != nullptr ? progress : &CurrentProgress), m_snapshot(snapshot), m_on_report(on_report) {
	m_detector.flips_only = m_config.trigger == Trigger::Flips;
	m_detector.rearm      = m_config.max_reports > 1;
}

Monitor::~Monitor() {
	Stop();
}

bool Monitor::Step(uint64_t now_ms) {
	if (m_reports.load(std::memory_order_relaxed) >= m_config.max_reports) {
		return false;
	}
	const auto p = m_progress();
	bool       fire = false;
	if (m_config.trigger == Trigger::Periodic) {
		// A report every timeout whether or not the guest makes progress (an endless loading screen keeps flipping).
		if (m_last_periodic_ms == 0) {
			m_last_periodic_ms = now_ms;
		} else if (now_ms - m_last_periodic_ms >= m_config.timeout_ms) {
			m_last_periodic_ms = now_ms;
			fire               = true;
		}
	} else {
		fire = m_detector.Poll(now_ms, p.flips, p.submissions, m_config.timeout_ms);
	}
	if (!fire) {
		return false;
	}
	Report r;
	r.number      = m_reports.load(std::memory_order_relaxed) + 1;
	r.flips       = p.flips;
	r.submissions = p.submissions;
	r.timeout_ms  = m_config.timeout_ms;
	r.idle_ms     = m_config.trigger == Trigger::Periodic ? 0 : now_ms - m_detector.idle_since_ms;
	r.path        = ReportPath(m_config.directory, r.number);
	(void)WriteReport(r, m_snapshot != nullptr ? m_snapshot() : std::string());
	m_reports.fetch_add(1, std::memory_order_relaxed);
	if (m_on_report != nullptr) {
		m_on_report(r);
	}
	return true;
}

void Monitor::Start() {
	if (m_thread != nullptr) {
		return;
	}
	m_stop.store(false);
	m_thread = new std::thread([this] {
		(void)Threads::Apply(Threads::Role::Diag, "Keel.Watchdog");
		try {
			while (!m_stop.load(std::memory_order_relaxed)) {
				Step(NowNs() / 1'000'000u);
				for (int i = 0; i < 10 && !m_stop.load(std::memory_order_relaxed); i++) {
					std::this_thread::sleep_for(std::chrono::milliseconds(100));
				}
			}
		} catch (...) {
			// A monitor failure must not change guest execution or terminate the process.
		}
	});
}

void Monitor::Stop() {
	m_stop.store(true);
	if (auto* t = static_cast<std::thread*>(m_thread); t != nullptr) {
		t->join();
		delete t;
		m_thread = nullptr;
	}
}

} // namespace Keel::Diag::Watchdog
