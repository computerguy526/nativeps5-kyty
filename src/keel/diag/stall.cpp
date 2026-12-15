// SPDX-License-Identifier: GPL-2.0-only
// Keel stall supervisor: the monitor thread, the report and the message (keel/stall.h has the registry and the model).
// Value 1 observes only: it reads counters, the wait table and (once frames stopped) the label debt by try-lock, writes stall.txt and
// hands two or three lines to the message sink. It never ends the process and never changes what the guest runs.
#include "keel/stall_monitor.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <string>
#include <sys/stat.h>
#include <thread>

namespace Keel::Stall {

namespace {
uint64_t EnvU(const char* (*get)(const char*), const char* name, uint64_t fallback, uint64_t lo, uint64_t hi) {
	const char* v = get(name);
	if (v == nullptr || *v == 0) return fallback;
	char*    end = nullptr;
	uint64_t n   = std::strtoull(v, &end, 10);
	if (end == v) return fallback;
	return std::clamp(n, lo, hi);
}
const char* Getenv(const char* name) {
	return std::getenv(name);
}
} // namespace

Settings SettingsFromEnvironment(const char* (*get)(const char*), const std::string& default_dir) {
	if (get == nullptr) get = &Getenv;
	Settings s;
	const char* level = get("KEEL_STALL_WATCH");
	s.level           = level != nullptr && *level != 0 ? static_cast<int>(std::clamp<long>(std::strtol(level, nullptr, 10), 0, 2)) : 1; // default 1 (v2.0): watch, report and say; 0 turns it off; 2 adds the give-ups
	s.model.limit_ms  = EnvU(get, "KEEL_STALL_WATCH_S", 8, 1, 3600) * 1000;
	s.model.work_ms   = EnvU(get, "KEEL_STALL_WORK_S", 30, 1, 3600) * 1000;
	s.model.guest_ms  = std::max<uint64_t>(s.model.limit_ms, EnvU(get, "KEEL_STALL_GUEST_S", 30, 1, 3600) * 1000);
	s.model.close_ms  = EnvU(get, "KEEL_STALL_CLOSE_S", 60, 1, 3600) * 1000;
	if (const char* p = get("KEEL_STALL_REPORT"); p != nullptr && *p != 0) {
		s.report = std::strcmp(p, "0") == 0 ? std::string() : std::string(p);
	} else if (!default_dir.empty()) {
		s.report = default_dir + "/stall.txt";
	}
	s.inject = Inject::Parse(get("NPS5_STALL_INJECT"), get("NPS5_STALL_INJECT_OK"), get("NPS5_RELEASE"));
	return s;
}

std::string TableText(const WaitView* waits, size_t n) {
	std::string t;
	char        line[256];
	for (size_t i = 0; i < n; i++) {
		const auto& w = waits[i];
		std::snprintf(line, sizeof(line), "  slot %2u %-10s age %8" PRIu64 " ms  a 0x%" PRIx64 "  b 0x%" PRIx64 "  owed %" PRIu64 "  thread %u\n",
		              w.slot, SiteName(w.site), w.age_ms, w.a, w.b, w.owed, w.thread);
		t += line;
	}
	if (n == 0) t += "  (no registered wait)\n";
	return t;
}

std::string VerdictText(const Decision& d, const Inputs& in, uint64_t since_start_ms) {
	char line[512];
	std::snprintf(line, sizeof(line),
	              "verdict %s at %" PRIu64 " ms: no flip for %" PRIu64 " ms; wait %s age %" PRIu64 " ms a 0x%" PRIx64 " b 0x%" PRIx64
	              " owed %" PRIu64 "; gpu committed %" PRIu64 " completed %" PRIu64 " tick done %" PRIu64 "; flips %" PRIu64
	              "; work %" PRIu64 "; debt id %" PRIu64 " tick %" PRIu64 " addr 0x%" PRIx64 "; fence timeouts %" PRIu64 "\n",
	              VerdictName(d.verdict), since_start_ms, d.stalled_ms, SiteName(d.wait.site), d.wait.age_ms, d.wait.a, d.wait.b, d.wait.owed,
	              in.gpu_committed, in.gpu_completed, in.gpu_tick_done, in.flips, in.work, d.debt.id, d.debt.tick, d.debt.address,
	              in.fence_timeouts);
	return line;
}

void Lines(const Decision& d, bool closing, char (&out)[3][128], bool saved) {
	std::snprintf(out[0], sizeof(out[0]), "The game has stopped responding.");
	std::snprintf(out[1], sizeof(out[1]), "%s", VerdictWords(d.verdict));
	if (closing) std::snprintf(out[2], sizeof(out[2]), "%s", saved ? "A report was saved. You can close the window." : "You can close the window.");
	else out[2][0] = 0;
}

Monitor::~Monitor() {
	Stop();
}

bool Monitor::Configure(const Settings& s, const Providers& p) {
	m_s     = s;
	m_p     = p;
	m_model = Model(s.model);
	return s.level != 0;
}

bool Monitor::Append(const std::string& text) {
	if (m_s.report.empty()) return false;
	if (const auto slash = m_s.report.rfind('/'); slash != std::string::npos && slash != 0) {
		(void)::mkdir(m_s.report.substr(0, slash).c_str(), 0755);
	}
	if (std::FILE* f = std::fopen(m_s.report.c_str(), "ab"); f != nullptr) {
		const bool written = std::fwrite(text.data(), 1, text.size(), f) == text.size();
		return std::fclose(f) == 0 && written;
	}
	return false;
}

Decision Monitor::Step(uint64_t now_ns) {
	if (m_start_ns == 0) m_start_ns = now_ns;
	Inputs in;
	in.now_ms = now_ns / 1'000'000u;
	if (m_p.sample != nullptr) m_p.sample(m_p.ctx, in);
	in.fence_timeouts = g_fence_timeouts.load(std::memory_order_relaxed);
	in.stopping       = g_stopping.load(std::memory_order_relaxed);
	if (m_model.WantsDebt(in.now_ms)) {
		Debt best;
		for (int which = 0; which < 2; which++) {
			Debt d;
			if (AskDebt(which, d) && d.id != 0 && (best.id == 0 || d.tick < best.tick)) best = d;
		}
		in.debt = best;
	}
	const size_t n = Snapshot(m_waits, kSlots, now_ns);
	in.waits       = m_waits;
	in.n           = n;
	const Decision d       = m_model.Step(in);
	const uint64_t since_ms = (now_ns - m_start_ns) / 1'000'000u;
	if (d.changed) {
		m_verdicts.fetch_add(1, std::memory_order_relaxed);
		const std::string v = VerdictText(d, in, since_ms);
		std::fprintf(stderr, "[keel-stall] %s", v.c_str());
		if (Reports(d.verdict) && m_reports < 8) {
			m_reports++;
			std::string text = "Keel stall report " + std::to_string(m_reports) + " (KEEL_STALL_WATCH=" + std::to_string(m_s.level) + ")\n" + v;
			text += "waits (" + std::to_string(n) + " registered, " + std::to_string(g_registry.overflow.load()) + " not recorded, table full):\n";
			text += TableText(m_waits, n);
			m_saved = Append(text) || m_saved; // first: whatever the extra provider does, the verdict is on disk
			if (m_p.extra != nullptr) {
				std::string more = m_p.extra(m_p.ctx);
				if (!more.empty()) {
					if (more.back() != '\n') more += '\n';
					Append(more);
				}
			}
			Append("\n");
			m_report_ms.store(since_ms, std::memory_order_relaxed);
		}
		if (Says(d.verdict)) {
			char lines[3][128];
			Lines(d, false, lines);
			if (m_p.say != nullptr) m_p.say(m_p.ctx, lines[0], lines[1], lines[2]);
			std::fprintf(stderr, "[keel-stall] message: %s / %s (%" PRIu64 " ms after start, verdict %s, site %s, wait age %" PRIu64 " ms, no flip for %" PRIu64 " ms)\n",
			             lines[0], lines[1], since_ms, VerdictName(d.verdict), SiteName(d.wait.site), d.wait.age_ms, d.stalled_ms);
			m_said.store(true, std::memory_order_relaxed);
			m_message_ms.store(since_ms, std::memory_order_relaxed);
		} else if (m_said.exchange(false, std::memory_order_relaxed)) {
			if (m_p.say != nullptr) m_p.say(m_p.ctx, nullptr, nullptr, nullptr); // over: the message goes
			std::fprintf(stderr, "[keel-stall] message cleared (verdict %s)\n", VerdictName(d.verdict));
		}
	}
	if (d.close_now && m_p.say != nullptr) {
		char lines[3][128];
		Lines(d, true, lines, m_saved);
		m_p.say(m_p.ctx, lines[0], lines[1], lines[2]);
		std::fprintf(stderr, "[keel-stall] message: %s / %s / %s\n", lines[0], lines[1], lines[2]);
	}
	return d;
}

void Monitor::Start() {
	if (m_thread != nullptr || m_s.level == 0) return;
	g_stopping.store(false);
	m_stop.store(false);
	auto* t  = new std::thread([this] {
		pthread_setname_np("keel stall");
		// a reader that sleeps: never above the game's threads
		pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
		while (!m_stop.load(std::memory_order_relaxed)) {
			(void)Step(NowNs());
			for (int i = 0; i < 5 && !m_stop.load(std::memory_order_relaxed); i++) usleep(100'000);
		}
	});
	m_thread = t;
}

void Monitor::Stop() {
	g_stopping.store(true);
	m_stop.store(true);
	if (auto* t = static_cast<std::thread*>(m_thread); t != nullptr) {
		t->join();
		delete t;
		m_thread = nullptr;
	}
}

Monitor& TheMonitor() {
	static auto* m = new Monitor; // never destroyed: threads may outlive main()
	return *m;
}

bool StartFromEnvironment(const Providers& p, const std::string& default_dir, const char* (*get)(const char*)) {
	auto       s   = SettingsFromEnvironment(get, default_dir);
	if (s.inject.refused != nullptr) {
		std::fprintf(stderr, "[keel-stall] NPS5_STALL_INJECT refused: %s\n", s.inject.refused);
	} else if (s.inject.where != Inject::Where::None) {
		std::fprintf(stderr, "[keel-stall] INJECTION (test only): %s after %" PRIu64 " flips%s\n", Inject::WhereName(s.inject.where),
		             s.inject.after_flips, s.inject.where == Inject::Where::LabelLate ? (", " + std::to_string(s.inject.ms) + " ms").c_str() : "");
		Inject::Arm(s.inject);
	}
	if (s.level == 0) return false;
	auto& m = TheMonitor();
	if (!m.Configure(s, p)) return false;
	if (!s.report.empty()) (void)::unlink(s.report.c_str()); // an earlier process's
	g_level.store(s.level, std::memory_order_release);
	m.Start();
	std::fprintf(stderr, "[keel-stall] watch %d: verdict after %" PRIu64 " s without a flip, builds stuck after %" PRIu64 " s, report %s\n", s.level,
	             s.model.limit_ms / 1000, s.model.work_ms / 1000, s.report.empty() ? "(none)" : s.report.c_str());
	return true;
}

void StopWatch() {
	g_stopping.store(true);
	g_level.store(0, std::memory_order_release);
	TheMonitor().Stop();
}

} // namespace Keel::Stall
