// SPDX-License-Identifier: GPL-2.0-only
// Keel stall supervisor: the monitor (src/keel/diag/stall.cpp, keel_diag). The registry, the model and the injection plan are in
// keel/stall.h. The renderer fills the counters, says the message and adds its own lines to the report through Providers.
#ifndef KEEL_STALL_MONITOR_H_
#define KEEL_STALL_MONITOR_H_

#include "keel/stall.h"

#include <atomic>
#include <string>

namespace Keel::Stall {

struct Settings {
	int          level = 0;
	Config       model {};
	std::string  report; // empty: none
	Inject::Plan inject {};
};
// KEEL_STALL_WATCH, _S, KEEL_STALL_WORK_S, KEEL_STALL_GUEST_S, KEEL_STALL_CLOSE_S, KEEL_STALL_REPORT, NPS5_STALL_INJECT(_OK).
// default_dir: where stall.txt goes when KEEL_STALL_REPORT is not set (beside the exit-reason file).
Settings SettingsFromEnvironment(const char* (*get)(const char*), const std::string& default_dir);

struct Providers {
	void*  ctx = nullptr;
	void (*sample)(void* ctx, Inputs& in) = nullptr; // flips, GPU counters, tick done, work; any thread, must not block
	// The message (main-thread work is the sink's business). line1 null: take the message away.
	void (*say)(void* ctx, const char* line1, const char* line2, const char* line3) = nullptr;
	std::string (*extra)(void* ctx) = nullptr;       // more report lines (after the verdict is on disk)
};

std::string TableText(const WaitView* waits, size_t n);
std::string VerdictText(const Decision& d, const Inputs& in, uint64_t since_start_ms);
// saved: a report is on disk (else line 3 does not say so: KEEL_STALL_REPORT=0, an unwritable path).
void        Lines(const Decision& d, bool closing, char (&out)[3][128], bool saved = true);

class Monitor {
public:
	Monitor() = default;
	~Monitor();
	bool     Configure(const Settings& s, const Providers& p); // false: level 0
	Decision Step(uint64_t now_ns);                            // one poll (the thread calls it every 500 ms; tests call it)
	void     Start();
	void     Stop();
	[[nodiscard]] uint64_t Verdicts() const noexcept { return m_verdicts.load(std::memory_order_relaxed); }
	[[nodiscard]] bool     Said() const noexcept { return m_said.load(std::memory_order_relaxed); }
	[[nodiscard]] uint64_t MessageMs() const noexcept { return m_message_ms.load(std::memory_order_relaxed); }
	[[nodiscard]] uint64_t ReportMs() const noexcept { return m_report_ms.load(std::memory_order_relaxed); }

private:
	bool Append(const std::string& text); // true: written

	Settings              m_s;
	Providers             m_p;
	Model                 m_model;
	WaitView              m_waits[kSlots] {};
	uint64_t              m_start_ns = 0;
	uint32_t              m_reports  = 0;
	bool                  m_saved    = false; // a report reached the disk
	std::atomic<uint64_t> m_verdicts {0}, m_message_ms {0}, m_report_ms {0};
	std::atomic<bool>     m_said {false}, m_stop {false};
	void*                 m_thread = nullptr;
};

Monitor& TheMonitor();
// Reads the words, arms an injection plan (logged; refused without NPS5_STALL_INJECT_OK=1), starts the monitor when KEEL_STALL_WATCH
// is not 0. True: watching.
bool StartFromEnvironment(const Providers& p, const std::string& default_dir, const char* (*get)(const char*) = nullptr);
// Shutdown: no verdict from now on, injected holds return, the thread is joined.
void StopWatch();

} // namespace Keel::Stall

#endif // KEEL_STALL_MONITOR_H_
