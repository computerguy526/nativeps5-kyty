// SPDX-License-Identifier: GPL-2.0-only
#include "keel/diag.h"

#include <chrono>
#include <mutex>
#include <utility>

namespace Keel::Diag {

namespace {
std::atomic<Hooks*> g_hooks {nullptr};
} // namespace

void SetHooks(const Hooks& hooks) {
	auto* next = new Hooks(hooks); // the previous one is leaked on purpose: another thread may still be using it
	g_hooks.store(next, std::memory_order_release);
}

uint64_t NowNs() {
	if (auto* h = g_hooks.load(std::memory_order_acquire); h != nullptr && h->now_ns != nullptr) {
		return h->now_ns();
	}
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

void Log(const std::string& line) {
	if (auto* h = g_hooks.load(std::memory_order_acquire); h != nullptr && h->log != nullptr) {
		h->log(line);
		return;
	}
	std::fwrite(line.data(), 1, line.size(), stderr);
}

namespace ExitReason {

bool Parse(const std::string& text, Parsed& out) {
	// v1 <reason> <code> <pid> <seconds> <words>: split at the first five spaces.
	size_t at = 0;
	std::string part[5];
	for (auto& p: part) {
		const auto sp = text.find(' ', at);
		if (sp == std::string::npos) {
			return false;
		}
		p  = text.substr(at, sp - at);
		at = sp + 1;
	}
	if (part[0] != "v1") {
		return false;
	}
	out.reason  = part[1];
	out.code    = std::atoi(part[2].c_str());
	out.pid     = std::atol(part[3].c_str());
	out.seconds = std::atoll(part[4].c_str());
	out.words   = text.substr(at);
	while (!out.words.empty() && (out.words.back() == '\n' || out.words.back() == '\r')) {
		out.words.pop_back();
	}
	return true;
}

} // namespace ExitReason

namespace Stats {

std::string FormatMem(const MemLine& m) {
	char buf[512];
	std::snprintf(buf, sizeof(buf),
	              "[mem] footprint %.0f MB resident %.0f MB compressed %.0f MB swap_used %.0f MB "
	              "direct_total %.0f MB direct_alloc %.0f MB "
	              "direct_mapped %.0f MB flex_used %.0f MB majflt %ld minflt %ld frame_ms %u\n",
	              m.footprint_mb, m.resident_mb, m.compressed_mb, m.swap_used_mb, m.direct_total_mb, m.direct_alloc_mb, m.direct_mapped_mb,
	              m.flex_used_mb, m.majflt, m.minflt, m.frame_ms);
	return buf;
}

std::string FormatSlowFrame(uint32_t ms, long major_delta, long minor_delta) {
	char buf[128];
	std::snprintf(buf, sizeof(buf), "[slowframe] %u ms majflt +%ld minflt +%ld\n", ms, major_delta, minor_delta);
	return buf;
}

namespace {
struct Providers {
	std::mutex                                  mutex;
	std::vector<std::pair<std::string, Provider>> list;
	static Providers& Get() {
		static auto* p = new Providers;
		return *p;
	}
};
} // namespace

void AddProvider(const char* name, Provider provider) {
	auto&           p = Providers::Get();
	std::lock_guard lock(p.mutex);
	for (auto& e: p.list) {
		if (e.first == name) {
			e.second = provider; // one provider a name
			return;
		}
	}
	p.list.emplace_back(name, provider);
}

size_t Emit(void (*log)(const std::string& line)) {
	std::vector<Provider> list;
	{
		auto&           p = Providers::Get();
		std::lock_guard lock(p.mutex);
		for (const auto& e: p.list) {
			list.push_back(e.second);
		}
	}
	size_t n = 0;
	for (auto fn: list) {
		if (std::string text = fn != nullptr ? fn() : std::string(); !text.empty()) {
			(log != nullptr ? log : Log)(text);
			n++;
		}
	}
	return n;
}

void ClearProviders() {
	auto&           p = Providers::Get();
	std::lock_guard lock(p.mutex);
	p.list.clear();
}

} // namespace Stats

} // namespace Keel::Diag

namespace Keel::Diag::Shadow {

int ParseMode(const char* text) {
	if (text == nullptr || text[0] == 0 || text[1] != 0) {
		return 0;
	}
	return text[0] >= '0' && text[0] <= '2' ? text[0] - '0' : 0;
}

int ModeOf(const char* word, const char* (*get)(const char*)) {
	return ParseMode((get != nullptr ? get : +[](const char* n) -> const char* { return std::getenv(n); })(word));
}

std::string Line(std::string_view subsystem, uint64_t compared, uint64_t mismatches) {
	return "[keel-shadow] " + std::string(subsystem) + ": " + std::to_string(compared) + " compared, " + std::to_string(mismatches) + " mismatches\n";
}

bool Parse(std::string_view line, Parsed& out) {
	constexpr std::string_view head = "[keel-shadow] ";
	if (line.substr(0, head.size()) != head) {
		return false;
	}
	line.remove_prefix(head.size());
	const auto colon = line.find(": ");
	if (colon == std::string_view::npos) {
		return false;
	}
	const std::string sub(line.substr(0, colon));
	const std::string rest(line.substr(colon + 2));
	unsigned long long n = 0, m = 0;
	int                used = 0;
	if (std::sscanf(rest.c_str(), "%llu compared, %llu mismatches%n", &n, &m, &used) != 2 || used == 0) {
		return false;
	}
	out.subsystem  = sub;
	out.compared   = n;
	out.mismatches = m;
	return true;
}

void Tally::Mismatch(const std::string& detail) {
	const auto n = m_mismatches.fetch_add(1, std::memory_order_relaxed);
	if (n < kShown) {
		Log("[keel-shadow-detail] " + m_subsystem + ": mismatch " + std::to_string(n + 1) + ": " + detail + "\n");
	}
}

} // namespace Keel::Diag::Shadow
