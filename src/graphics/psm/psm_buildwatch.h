// psm: which Metal compiles are in flight and for how long (NPS5_PSM_BUILD_WATCH, default 0 = off).
//
// wolvperf21 (Wolverine, 12-21): past a combat prompt the game crawled at one flip a minute: a draw waited the 30-s
// WaitModule cap for a module whose build sat in newLibraryWithSource for minutes, while the same text built in 0.2 s in
// a separate process. Nothing in the log said which compile held Metal's compiler. With the word, every library /
// pipeline compile is registered while it runs; a watch thread prints those older than NPS5_PSM_BUILD_WATCH_MS
// (default 5000) every 10 s, and a compile that took that long prints its time when it ends.
// The registry is pure (no Metal): tests/psm/psm_buildwatch_test.cpp.
#ifndef KYTY_GRAPHICS_PSM_PSM_BUILDWATCH_H_
#define KYTY_GRAPHICS_PSM_PSM_BUILDWATCH_H_

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <pthread.h>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::Psm::BuildWatch {

enum class Kind : uint8_t { Library, RenderPipeline, ComputePipeline };

[[nodiscard]] inline const char* KindName(Kind k) {
	switch (k) {
		case Kind::Library: return "library";
		case Kind::RenderPipeline: return "render pipeline";
		case Kind::ComputePipeline: return "compute pipeline";
	}
	return "?";
}

[[nodiscard]] inline bool ParseOn(const char* text) {
	return text != nullptr && std::strtol(text, nullptr, 10) == 1;
}

// Minimum age in ns that is reported (NPS5_PSM_BUILD_WATCH_MS, default 5000, at least 1 ms).
[[nodiscard]] inline uint64_t ParseMinNs(const char* text) {
	long ms = text != nullptr && *text != 0 ? std::strtol(text, nullptr, 10) : 5000;
	if (ms < 1) ms = 1;
	return static_cast<uint64_t>(ms) * 1000000u;
}

struct Entry {
	uint64_t    id     = 0;
	Kind        kind   = Kind::Library;
	uint64_t    key    = 0;  // module / pipeline key (0: unknown)
	uint64_t    bytes  = 0;  // MSL bytes (libraries)
	uint64_t    thread = 0;  // the compiling thread
	uint64_t    start  = 0;  // ns
	std::string what;        // short label (stage + guest key)
};

class Registry {
public:
	uint64_t Begin(Kind kind, uint64_t key, uint64_t bytes, uint64_t thread, uint64_t now, std::string what = {}) {
		std::scoped_lock lock(m_mutex);
		const uint64_t id = ++m_next;
		m_open[id]        = Entry {id, kind, key, bytes, thread, now, std::move(what)};
		return id;
	}
	// The entry as it was, and its duration; a second End of the same id (or 0) gives {} with ns 0.
	Entry End(uint64_t id, uint64_t now, uint64_t* ns) {
		std::scoped_lock lock(m_mutex);
		*ns           = 0;
		const auto it = m_open.find(id);
		if (it == m_open.end()) return {};
		Entry e = std::move(it->second);
		m_open.erase(it);
		*ns = now >= e.start ? now - e.start : 0;
		return e;
	}
	// The open entries at least min_ns old, oldest first.
	[[nodiscard]] std::vector<Entry> Overdue(uint64_t now, uint64_t min_ns) {
		std::vector<Entry> out;
		{
			std::scoped_lock lock(m_mutex);
			for (const auto& [id, e]: m_open) {
				if (now >= e.start && now - e.start >= min_ns) out.push_back(e);
			}
		}
		std::sort(out.begin(), out.end(), [](const Entry& a, const Entry& b) { return a.start != b.start ? a.start < b.start : a.id < b.id; });
		return out;
	}
	[[nodiscard]] size_t Open() {
		std::scoped_lock lock(m_mutex);
		return m_open.size();
	}

private:
	std::mutex                          m_mutex;
	uint64_t                            m_next = 0;
	std::unordered_map<uint64_t, Entry> m_open;
};

// --- the process-wide watch (Metal-side callers) ------------------------------------------------------------------------

[[nodiscard]] inline uint64_t NowNs() {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
[[nodiscard]] inline bool On() {
	static const bool on = ParseOn(std::getenv("NPS5_PSM_BUILD_WATCH"));
	return on;
}
[[nodiscard]] inline uint64_t MinNs() {
	static const uint64_t ns = ParseMinNs(std::getenv("NPS5_PSM_BUILD_WATCH_MS"));
	return ns;
}
inline Registry& The() {
	static auto* r = new Registry; // never destroyed (the watch thread outlives main())
	return *r;
}
inline void Print(const char* why, const Entry& e, uint64_t ns) {
	std::fprintf(stderr, "[psm] build watch: %s %s %s key %016llx msl %llu bytes thread %llx: %.1f s\n", why, KindName(e.kind),
	             e.what.c_str(), static_cast<unsigned long long>(e.key), static_cast<unsigned long long>(e.bytes),
	             static_cast<unsigned long long>(e.thread), static_cast<double>(ns) / 1e9);
}
inline void StartThread() {
	static std::once_flag once;
	std::call_once(once, [] {
		std::fprintf(stderr, "[psm] build watch: on (compiles in flight over %llu ms are printed every 10 s)\n",
		             static_cast<unsigned long long>(MinNs() / 1000000u));
		std::thread([] {
			pthread_setname_np("psm build watch");
			for (;;) {
				std::this_thread::sleep_for(std::chrono::seconds(10));
				const auto now = NowNs();
				for (const auto& e: The().Overdue(now, MinNs())) Print("still running", e, now - e.start);
			}
		}).detach();
	});
}
// 0 when the word is off.
[[nodiscard]] inline uint64_t Begin(Kind kind, uint64_t key, uint64_t bytes, std::string what = {}) {
	if (!On()) return 0;
	StartThread();
	uint64_t thread = 0;
	pthread_threadid_np(nullptr, &thread);
	return The().Begin(kind, key, bytes, thread, NowNs(), std::move(what));
}
inline void End(uint64_t id) {
	if (id == 0) return;
	uint64_t ns = 0;
	const auto e = The().End(id, NowNs(), &ns);
	if (ns >= MinNs()) Print("took", e, ns);
}

} // namespace Libs::Graphics::Psm::BuildWatch

#endif // KYTY_GRAPHICS_PSM_PSM_BUILDWATCH_H_
