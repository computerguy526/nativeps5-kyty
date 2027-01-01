// SPDX-License-Identifier: GPL-2.0-only
// KEEL_DIAG=0|1|2: the one place the library's start-up decides whether Keel's diagnostics act, only watch (shadow), or sleep.
#include "keel/diag.h"

#include <memory>
#include <mutex>

namespace Keel::Diag::Runtime {

namespace {


struct State {
	std::mutex                            mutex;
	bool                                  inited = false;
	int                                   mode = 0;
	std::unique_ptr<FlightRec::Recorder>  recorder;
	std::unique_ptr<FlightRec::Monitor>   fr_monitor;
	std::unique_ptr<Watchdog::Monitor>    watchdog;
	std::unique_ptr<Shadow::Tally>        tally;
	static State& Get() {
		static auto* s = new State; // never destroyed: threads may still look at it during exit
		return *s;
	}
};

const char* Env(const char* n) {
	return std::getenv(n);
}

std::vector<std::string> Fields(const std::string& line) {
	std::vector<std::string> out;
	size_t at = 0;
	for (int i = 0; i < 5; i++) {
		const auto sp = line.find(' ', at);
		if (sp == std::string::npos) {
			break;
		}
		out.push_back(line.substr(at, sp - at));
		at = sp + 1;
	}
	out.push_back(line.substr(at));
	return out;
}

} // namespace

int Init(const InitOptions& o) {
	auto&           st = State::Get();
	std::lock_guard lock(st.mutex);
	if (st.inited) {
		return st.mode;
	}
	st.inited = true;
	const auto get = o.get != nullptr ? o.get : Env;
	// An explicit mode wins; otherwise KEEL_DIAG.
	st.mode = o.mode != 0 ? Shadow::ParseMode(std::to_string(o.mode).c_str()) : Shadow::ModeOf("KEEL_DIAG", get);
	if (st.mode == 2) {
		st.tally = std::make_unique<Shadow::Tally>("diag");
	}
	if (st.mode == 1) {
		auto opt = FlightRec::OptionsFromEnvironment(get);
		if (opt.level != 0) {
			st.recorder = std::make_unique<FlightRec::Recorder>(opt);
			FlightRec::InstallHandlers(*st.recorder);
			st.fr_monitor = std::make_unique<FlightRec::Monitor>(*st.recorder);
			st.fr_monitor->Start();
		}
		if (Watchdog::ParseMode(get("KYTY_HANG_WATCHDOG")) == Watchdog::Mode::On) {
			st.watchdog = std::make_unique<Watchdog::Monitor>(Watchdog::ConfigFromEnvironment(o.watchdog_dir, get));
			st.watchdog->Start();
		}
		Live::Start();
	}
	return st.mode;
}

int Mode() {
	auto& st = State::Get();
	std::lock_guard lock(st.mutex);
	return st.mode;
}

void Shutdown() {
	auto&           st = State::Get();
	std::lock_guard lock(st.mutex);
	if (!st.inited) {
		return;
	}
	if (st.fr_monitor) st.fr_monitor->Stop();
	if (st.watchdog) st.watchdog->Stop();
	FlightRec::RemoveHandlers();
	if (st.tally) st.tally->Emit();
	st.fr_monitor.reset();
	st.watchdog.reset();
	st.recorder.reset();
	st.tally.reset();
	st.inited = false;
	st.mode   = 0;
}

FlightRec::Recorder* Recorder() {
	auto& st = State::Get();
	std::lock_guard lock(st.mutex);
	return st.recorder.get();
}

Watchdog::Monitor* WatchdogMonitor() {
	auto& st = State::Get();
	std::lock_guard lock(st.mutex);
	return st.watchdog.get();
}

Shadow::Tally* DiagTally() {
	auto& st = State::Get();
	std::lock_guard lock(st.mutex);
	return st.tally.get();
}

bool SameExitLine(const std::string& a, const std::string& b) {
	auto fa = Fields(a), fb = Fields(b);
	if (fa.size() != fb.size() || fa.size() < 6) {
		return false;
	}
	for (size_t i = 0; i < fa.size(); i++) {
		if (i == 3 || i == 4) {
			continue; // pid and seconds differ between two processes or two instants
		}
		if (fa[i] != fb[i]) {
			return false;
		}
	}
	return true;
}

bool SayExit(ExitReason::Reason reason, const std::string& words, const std::string& path, const std::string& kyty_line) {
	int mode = 0;
	Shadow::Tally* tally = nullptr;
	{
		auto& st = State::Get();
		std::lock_guard lock(st.mutex);
		mode  = st.mode;
		tally = st.tally.get();
	}
	if (mode == 1) {
		return ExitReason::Say(reason, words, path);
	}
	if (mode == 2 && tally != nullptr && !kyty_line.empty()) {
		const auto mine = ExitReason::Line(reason, static_cast<long>(::getpid()), static_cast<long long>(::time(nullptr)), words);
		tally->Compare(SameExitLine(mine, kyty_line), [&] { return "exit line differs: keel '" + mine + "' kyty '" + kyty_line + "'"; });
	}
	return false;
}

} // namespace Keel::Diag::Runtime
