// SPDX-License-Identifier: GPL-2.0-only
// Port of src/common/liveSwitch.cpp: the same file format, staging and log lines, without Kyty's logger, profiler and
// hang-trace clock (the module's hooks stand in).
#include "keel/diag.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace Keel::Diag::Live {

namespace {

const char* EnvValue(const char* name) {
	const auto* value = std::getenv(name);
	return value != nullptr && *value != '\0' ? value : nullptr;
}

using Value = std::optional<std::string>; // nullopt: unset

struct Staged {
	std::optional<uint64_t>                    seq;
	std::vector<std::pair<std::string, Value>> values;
	std::vector<std::string>                   errors;
};

std::mutex        g_staged_mutex;
Staged            g_staged;
std::atomic<bool> g_has_staged {false};

std::atomic<uint64_t> g_cp_flips {0};
std::atomic<bool>     g_enabled {false};
std::string           g_path;

uint64_t g_cp_busy_ns     = 0;
uint64_t g_cp_slice_start = 0;

std::atomic<GpuTotals (*)()>           g_gpu_totals {nullptr};
std::atomic<CpIdleTotals (*)()>        g_cp_idle {nullptr};
std::atomic<std::string (*)(uint64_t)> g_extra_lines {nullptr};
std::atomic<std::string (*)()>         g_line_suffix {nullptr};
std::atomic<uint64_t>                  g_test_counts[static_cast<uint32_t>(TestCounter::Count)] {};

std::string_view Trim(std::string_view text) {
	while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0) {
		text.remove_prefix(1);
	}
	while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0) {
		text.remove_suffix(1);
	}
	return text;
}

bool ValidKey(std::string_view key) {
	return !key.empty() && std::all_of(key.begin(), key.end(), [](char c) { return (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; });
}

// UTF-8 (with or without a byte-order mark) or UTF-16LE with one.
std::string Decode(std::string_view bytes) {
	if (bytes.size() >= 2 && static_cast<unsigned char>(bytes[0]) == 0xFFu && static_cast<unsigned char>(bytes[1]) == 0xFEu) {
		std::string text;
		for (size_t i = 2; i + 1 < bytes.size(); i += 2) {
			text.push_back(bytes[i + 1] == 0 ? bytes[i] : '?');
		}
		return text;
	}
	if (bytes.size() >= 3 && static_cast<unsigned char>(bytes[0]) == 0xEFu && static_cast<unsigned char>(bytes[1]) == 0xBBu &&
	    static_cast<unsigned char>(bytes[2]) == 0xBFu) {
		bytes.remove_prefix(3);
	}
	return std::string(bytes);
}

Staged Parse(std::string_view bytes) {
	const auto text = Decode(bytes);
	Staged     staged;
	size_t     begin = 0;
	while (begin < text.size()) {
		auto end = text.find('\n', begin);
		if (end == std::string::npos) {
			end = text.size();
		}
		const auto line = Trim(std::string_view(text).substr(begin, end - begin));
		begin           = end + 1;
		if (line.empty() || line.front() == '#' || line.front() == ';') {
			continue;
		}
		const auto equals = line.find('=');
		if (equals == std::string_view::npos) {
			staged.errors.emplace_back(line);
			continue;
		}
		std::string key(Trim(line.substr(0, equals)));
		std::transform(key.begin(), key.end(), key.begin(), [](char c) { return static_cast<char>(std::toupper(static_cast<unsigned char>(c))); });
		const auto value = Trim(line.substr(equals + 1));
		if (!ValidKey(key)) {
			staged.errors.emplace_back(line);
			continue;
		}
		if (key == "KYTY_LIVE_SEQ") {
			const std::string digits(value);
			char*             parse_end = nullptr;
			const auto        seq       = std::strtoull(digits.c_str(), &parse_end, 10);
			if (digits.empty() || parse_end == nullptr || *parse_end != '\0') {
				staged.errors.emplace_back(line);
			} else {
				staged.seq = seq;
			}
			continue;
		}
		Value parsed = value.empty() ? Value {} : Value {std::string(value)};
		auto  it     = std::find_if(staged.values.begin(), staged.values.end(), [&key](const auto& pair) { return pair.first == key; });
		if (it != staged.values.end()) {
			it->second = std::move(parsed);
		} else {
			staged.values.emplace_back(std::move(key), std::move(parsed));
		}
	}
	return staged;
}

void Stage(Staged staged) {
	std::lock_guard lock(g_staged_mutex);
	g_staged = std::move(staged);
	g_has_staged.store(true, std::memory_order_release);
}

std::string SeqText(const std::optional<uint64_t>& seq) {
	return seq.has_value() ? std::to_string(*seq) : std::string("-");
}

bool ReadWholeFile(const std::string& path, std::string& out) {
	out.clear();
	std::FILE* file = std::fopen(path.c_str(), "rb");
	if (file == nullptr) {
		return false;
	}
	char buffer[4096];
	for (size_t got = 0; (got = std::fread(buffer, 1, sizeof(buffer), file)) > 0;) {
		out.append(buffer, got);
	}
	std::fclose(file);
	return out.size() <= (1u << 20u);
}

void PollLoop() {
	(void)Threads::Apply(Threads::Role::Diag, "Keel.Live");
	bool        have      = false;
	struct stat last {};
	for (;;) {
		struct stat st {};
		if (::stat(g_path.c_str(), &st) == 0) {
			if (!have || st.st_mtimespec.tv_sec != last.st_mtimespec.tv_sec || st.st_mtimespec.tv_nsec != last.st_mtimespec.tv_nsec ||
			    st.st_size != last.st_size) {
				std::string bytes;
				if (ReadWholeFile(g_path, bytes)) {
					have = true;
					last = st;
					Stage(Parse(bytes));
				}
			}
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(250));
	}
}

} // namespace

struct Registry {
	std::mutex                                 mutex;
	Switch*                                    head = nullptr;
	std::vector<std::pair<std::string, Value>> applied;

	static Registry& Get() {
		static auto* registry = new Registry;
		return *registry;
	}
	static void        Apply(uint64_t flip);
	static std::string Names();
};

Switch::Switch(const char* name, Parser parse, OnChange on_change) noexcept: m_name(name), m_parse(parse), m_on_change(on_change) {
	auto&           registry = Registry::Get();
	std::lock_guard lock(registry.mutex);
	const auto      it = std::find_if(registry.applied.begin(), registry.applied.end(), [name](const auto& pair) { return pair.first == name; });
	if (it != registry.applied.end()) {
		m_value.store(parse(it->second.has_value() ? it->second->c_str() : nullptr), std::memory_order_relaxed);
	} else {
		m_value.store(parse(EnvValue(name)), std::memory_order_relaxed);
	}
	m_next        = registry.head;
	registry.head = this;
}

bool ReloadFromEnvironment(const char* name) {
	auto&           registry = Registry::Get();
	std::lock_guard lock(registry.mutex);
	bool            found = false;
	for (Switch* s = registry.head; s != nullptr; s = s->m_next) {
		if (std::strcmp(s->m_name, name) == 0) {
			s->m_value.store(s->m_parse(EnvValue(name)), std::memory_order_relaxed);
			found = true;
		}
	}
	return found;
}

std::string Registry::Names() {
	auto&                    registry = Get();
	std::vector<std::string> names;
	{
		std::lock_guard lock(registry.mutex);
		for (const Switch* s = registry.head; s != nullptr; s = s->m_next) {
			names.emplace_back(s->m_name);
		}
	}
	std::sort(names.begin(), names.end());
	names.erase(std::unique(names.begin(), names.end()), names.end());
	std::string text;
	for (const auto& name: names) {
		text += text.empty() ? "" : ", ";
		text += name;
	}
	return text.empty() ? std::string("none") : text;
}

void Registry::Apply(uint64_t flip) {
	const auto now_ns  = NowNs();
	const auto t_ms    = now_ns / 1'000'000u;
	const auto busy_ns = g_cp_busy_ns + (g_cp_slice_start != 0 ? now_ns - g_cp_slice_start : 0);
	Staged     staged;
	{
		std::lock_guard lock(g_staged_mutex);
		staged   = std::move(g_staged);
		g_staged = {};
		g_has_staged.store(false, std::memory_order_relaxed);
	}
	std::string              changes;
	std::vector<std::string> unknown;
	{
		auto&           registry = Get();
		std::lock_guard lock(registry.mutex);
		for (const auto& [key, value]: staged.values) {
			bool found  = false;
			bool listed = false;
			for (Switch* s = registry.head; s != nullptr; s = s->m_next) {
				if (key != s->m_name) {
					continue;
				}
				found               = true;
				const auto next     = s->m_parse(value.has_value() ? value->c_str() : nullptr);
				const auto previous = s->m_value.exchange(next, std::memory_order_relaxed);
				if (previous == next) {
					continue;
				}
				if (s->m_on_change != nullptr) {
					s->m_on_change(previous, next);
				}
				if (!listed) {
					listed = true;
					changes += changes.empty() ? "" : ", ";
					changes += key + "=" + value.value_or("") + " (" + std::to_string(previous) + " -> " + std::to_string(next) + ")";
				}
			}
			auto it = std::find_if(registry.applied.begin(), registry.applied.end(), [&key](const auto& pair) { return pair.first == key; });
			if (it != registry.applied.end()) {
				it->second = value;
			} else {
				registry.applied.emplace_back(key, value);
			}
			if (!found) {
				unknown.push_back(key);
			}
		}
	}
	const auto  seq = SeqText(staged.seq);
	std::string gpu;
	if (auto* provider = g_gpu_totals.load(std::memory_order_acquire); provider != nullptr) {
		const auto t = provider();
		gpu += " gpu [busy_us " + std::to_string(t.busy_ns / 1000u) + ", idle_us " + std::to_string(t.idle_ns / 1000u) + ", starved_us " +
		       std::to_string(t.starved_ns / 1000u) + ", cmdbufs " + std::to_string(t.cmdbufs) + "]";
	}
	if (auto* provider = g_cp_idle.load(std::memory_order_acquire); provider != nullptr) {
		const auto i = provider();
		gpu += " cpidle [tsc " + std::to_string(i.tsc) + ", nowork " + std::to_string(i.nowork) + ", empty " + std::to_string(i.empty) +
		       ", blocked " + std::to_string(i.blocked) + ", fence " + std::to_string(i.fence) + ", starved " + std::to_string(i.starved) + "]";
	}
	const auto drawidx = g_test_counts[0].load(std::memory_order_relaxed);
	const auto suspend = g_test_counts[1].load(std::memory_order_relaxed);
	const auto submits = g_test_counts[2].load(std::memory_order_relaxed);
	if (drawidx + suspend + submits != 0) {
		gpu += " counts [drawidx " + std::to_string(drawidx) + ", suspend " + std::to_string(suspend) + ", submits " + std::to_string(submits) + "]";
	}
	if (auto* suffix = g_line_suffix.load(std::memory_order_acquire); suffix != nullptr) {
		gpu += suffix();
	}
	Log("Live: seq " + seq + " applied at CP flip " + std::to_string(flip) + " (t_ms " + std::to_string(t_ms) + ", t_us " +
	    std::to_string(now_ns / 1000u) + ", cp_busy_us " + std::to_string(busy_ns / 1000u) + ")" + gpu + ": " +
	    (changes.empty() ? std::string("no change") : changes) + "\n");
	if (auto* extra = g_extra_lines.load(std::memory_order_acquire); extra != nullptr) {
		if (auto lines = extra(staged.seq.value_or(0)); !lines.empty()) {
			Log(lines);
		}
	}
	for (const auto& key: unknown) {
		Log("Live: seq " + seq + ": " + key + " is not a live switch in this build (ignored)\n");
	}
	for (const auto& line: staged.errors) {
		Log("Live: seq " + seq + ": cannot read the line '" + line + "' (ignored)\n");
	}
}

namespace {
Switch g_test_cp_spin_us("KYTY_LIVE_TEST_CP_SPIN_US", [](const char* value) -> int64_t {
	return value != nullptr ? std::clamp<int64_t>(std::strtoll(value, nullptr, 10), 0, 1'000'000) : 0;
});
} // namespace

int64_t ParseDefaultOn(const char* value) {
	return value == nullptr || std::strcmp(value, "0") != 0 ? 1 : 0;
}

int64_t ParseDefaultOff(const char* value) {
	return value != nullptr && std::strcmp(value, "0") != 0 ? 1 : 0;
}

bool Enabled() noexcept {
	return g_enabled.load(std::memory_order_relaxed);
}

void SetExtraLinesProvider(std::string (*provider)(uint64_t seq)) noexcept {
	g_extra_lines.store(provider, std::memory_order_release);
}

void SetLineSuffixProvider(std::string (*provider)()) noexcept {
	g_line_suffix.store(provider, std::memory_order_release);
}

void CountTest(TestCounter counter) noexcept {
	g_test_counts[static_cast<uint32_t>(counter)].fetch_add(1, std::memory_order_relaxed);
}

void CountTestSingleWriter(TestCounter counter) noexcept {
	auto& c = g_test_counts[static_cast<uint32_t>(counter)];
	c.store(c.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
}

void TestSpinNs(int64_t ns) noexcept {
	if (ns <= 0) {
		return;
	}
	const auto end = std::chrono::steady_clock::now() + std::chrono::nanoseconds(ns);
	while (std::chrono::steady_clock::now() < end) {
		std::this_thread::yield();
	}
}

void SetCpIdleProvider(CpIdleTotals (*provider)()) noexcept {
	g_cp_idle.store(provider, std::memory_order_release);
}

void SetGpuTotalsProvider(GpuTotals (*provider)()) noexcept {
	g_gpu_totals.store(provider, std::memory_order_release);
}

void Start() {
	static std::once_flag once;
	std::call_once(once, [] {
		const auto* path = EnvValue("KYTY_LIVE_FILE");
		if (path == nullptr) {
			return;
		}
		g_path = path;
		g_enabled.store(true, std::memory_order_relaxed);
		Log("Live: watching KYTY_LIVE_FILE=" + g_path + " every 250 ms; changes apply at the next guest flip; live switches: " + Registry::Names() + "\n");
		std::thread(PollLoop).detach();
	});
}

void CpSliceBegin() noexcept {
	if (g_enabled.load(std::memory_order_relaxed)) {
		g_cp_slice_start = NowNs();
	}
}

void CpSliceEnd() noexcept {
	if (g_cp_slice_start != 0) {
		g_cp_busy_ns += NowNs() - g_cp_slice_start;
		g_cp_slice_start = 0;
	}
}

void OnCpFlip() {
	const auto flip = g_cp_flips.fetch_add(1, std::memory_order_relaxed) + 1;
	if (g_has_staged.load(std::memory_order_acquire)) {
		Registry::Apply(flip);
	}
	if (const auto spin_us = g_test_cp_spin_us.Get(); spin_us > 0) {
		TestSpinNs(spin_us * 1000);
	}
}

namespace Testing {

void StageText(std::string_view text) {
	Stage(Parse(text));
}

bool HasStaged() noexcept {
	return g_has_staged.load(std::memory_order_acquire);
}

uint64_t CpFlips() noexcept {
	return g_cp_flips.load(std::memory_order_relaxed);
}

void Reset() {
	auto&           registry = Registry::Get();
	std::lock_guard lock(registry.mutex);
	registry.applied.clear();
	for (auto& c: g_test_counts) {
		c.store(0, std::memory_order_relaxed);
	}
	g_gpu_totals.store(nullptr);
	g_cp_idle.store(nullptr);
	g_extra_lines.store(nullptr);
	g_line_suffix.store(nullptr);
	g_cp_slice_start = 0;
	g_cp_busy_ns     = 0;
}

} // namespace Testing

} // namespace Keel::Diag::Live
