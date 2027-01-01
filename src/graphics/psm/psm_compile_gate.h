// psm: a memory gate in front of Metal's compiler (NPS5_PSM_COMPILE_GATE, default 1 = on; 0 = off).
//
// wolvmtlcrash (12-21): Apple's MTLCompilerService needs ~190 bytes per byte of MSL while it compiles a text (a 13 MB
// software-RT kernel 2.35 GB, a 21.7 MB one 4.48 GB). psm compiles several modules at once (prepare threads, the build
// pool); two or three huge texts in the one service at the same time run it out of memory (bad_alloc in whatever LLVM
// pass is running), the service aborts and every compile in flight fails with XPC_ERROR_CONNECTION_INTERRUPTED, small
// unrelated ones included. Each alone builds. Every retry met the others again.
//
// With the word, every runtime compile (library from source, the offline `metal` child, compute and render pipelines)
// asks the gate first with its estimated service memory (MSL bytes x BytesPerMslByte). A compile is admitted while the
// admitted total stays within the budget (RAM x 3/16: ~3 GB on a 16 GB Mac); one compile is always admitted when none
// runs, however big. Small compiles (estimated <= SmallBytes: ordinary shaders and their pipelines) have a lane of their
// own beside it (budget / 12, ~256 MB at 16 GB), so that one huge kernel that takes minutes alone does not hold up every
// draw's pipeline. A retry of a compile the service dropped takes the gate alone (it waits for the running ones to end
// and nothing else starts beside it). Nothing about what is compiled changes: same texts, same keys, same cache.
// A thread that holds a ticket gets the nested ones free (a pipeline build that makes a linked library).
//
// Pure (no Metal): tests/psm/psm_compile_gate_test.cpp.
#ifndef KYTY_GRAPHICS_PSM_PSM_COMPILE_GATE_H_
#define KYTY_GRAPHICS_PSM_PSM_COMPILE_GATE_H_

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string_view>

namespace Libs::Graphics::Psm::CompileGate {

// Measured: 2.35 GB for 13.06 MB of MSL, 4.48 GB for 21.7 MB (~190 per byte); rounded up.
inline constexpr uint64_t BytesPerMslByte = 200;
// A compile counted as at most this goes through the small lane (MSL up to 320 KB).
inline constexpr uint64_t SmallBytes = uint64_t {64} << 20u;
// What a compile whose text is not known (a pipeline of functions made elsewhere) is counted as.
inline constexpr uint64_t UnknownBytes = uint64_t {64} << 20u;

// Default on (wolvgate 12-21: real RT kernel texts on b1, the pair that kills the service: 0 failures with it, every
// compile in flight failing four times over without it; conformance the same both ways). "0" turns it off.
[[nodiscard]] inline bool ParseOn(const char* text) {
	return text == nullptr || *text == 0 || std::strtol(text, nullptr, 10) != 0;
}

// The budget for this much RAM: 3/16 of it (16 GB: 3 GB; 24 GB: 4.5 GB; 8 GB: 1.5 GB). NPS5_PSM_COMPILE_GATE_MB
// (text) overrides it when it is a positive number.
[[nodiscard]] inline uint64_t BudgetFor(uint64_t ram_bytes, const char* override_mb = nullptr) {
	if (override_mb != nullptr && *override_mb != 0) {
		const long long mb = std::strtoll(override_mb, nullptr, 10);
		if (mb > 0) return static_cast<uint64_t>(mb) << 20u;
	}
	return ram_bytes / 16u * 3u;
}

// The service memory a compile of this much MSL is counted as.
[[nodiscard]] inline uint64_t Estimate(uint64_t msl_bytes) {
	return msl_bytes == 0 ? UnknownBytes : msl_bytes * BytesPerMslByte;
}

// The service dropped the connection (it aborted): the compile says nothing about the text.
[[nodiscard]] inline bool Interrupted(std::string_view error) {
	constexpr std::string_view word = "connection_interrupted";
	if (error.size() < word.size()) return false;
	for (size_t at = 0; at + word.size() <= error.size(); at++) {
		size_t i = 0;
		for (; i < word.size(); i++) {
			const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(error[at + i])));
			if (c != word[i] && !(word[i] == '_' && c == ' ')) break;
		}
		if (i == word.size()) return true;
	}
	return false;
}

struct Stats {
	uint64_t admitted = 0;      // compiles let through
	uint64_t waited   = 0;      // of them, how many waited
	uint64_t wait_ns  = 0;      // added up
	uint64_t max_wait_ns = 0;
	uint64_t peak_bytes  = 0;   // most admitted at one time (estimated)
	uint32_t peak_running = 0;
	uint64_t exclusive    = 0;  // compiles that ran alone (retries)
	uint64_t over_budget  = 0;  // admitted alone although bigger than the budget
};

class Gate {
public:
	explicit Gate(uint64_t budget): m_budget(budget), m_lane(budget / 12u) {}

	struct Ticket {
		uint64_t bytes     = 0;
		bool     exclusive = false;
		bool     held      = false; // false: nothing to give back
		bool     lane      = false; // counted in the small lane
	};

	// Waits until this compile may run. now(): ns clock (tests pass their own).
	template <class Now>
	Ticket Enter(uint64_t bytes, bool exclusive, Now now) {
		std::unique_lock lock(m_mutex);
		const uint64_t   begin  = now();
		bool             waited = false;
		if (exclusive) m_exclusive_waiting++;
		while (!Admits(bytes, exclusive)) {
			waited = true;
			m_changed.wait(lock);
		}
		if (exclusive) {
			m_exclusive_waiting--;
			m_exclusive_running = true;
			m_stats.exclusive++;
		}
		const bool lane = !exclusive && InLane(bytes);
		if (m_running == 0 && bytes > m_budget) m_stats.over_budget++;
		m_running++;
		(lane ? m_lane_admitted : m_admitted) += bytes;
		m_stats.admitted++;
		m_stats.peak_bytes   = std::max(m_stats.peak_bytes, m_admitted + m_lane_admitted);
		m_stats.peak_running = std::max(m_stats.peak_running, m_running);
		if (waited) {
			const uint64_t ns = now() - begin;
			m_stats.waited++;
			m_stats.wait_ns += ns;
			m_stats.max_wait_ns = std::max(m_stats.max_wait_ns, ns);
		}
		return {bytes, exclusive, true, lane};
	}
	Ticket Enter(uint64_t bytes, bool exclusive) {
		return Enter(bytes, exclusive, [] {
			return static_cast<uint64_t>(
			    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
		});
	}
	// Non-blocking (tests): the ticket, or one with held = false when it would wait.
	Ticket TryEnter(uint64_t bytes, bool exclusive) {
		{
			std::scoped_lock lock(m_mutex);
			if (!Admits(bytes, exclusive)) return {};
		}
		return Enter(bytes, exclusive);
	}
	void Leave(Ticket& t) {
		if (!t.held) return;
		{
			std::scoped_lock lock(m_mutex);
			m_running--;
			(t.lane ? m_lane_admitted : m_admitted) -= t.bytes;
			if (t.exclusive) m_exclusive_running = false;
		}
		t.held = false;
		m_changed.notify_all();
	}
	[[nodiscard]] uint64_t Budget() const { return m_budget; }
	[[nodiscard]] Stats    Snapshot() {
		std::scoped_lock lock(m_mutex);
		return m_stats;
	}
	[[nodiscard]] uint32_t Running() {
		std::scoped_lock lock(m_mutex);
		return m_running;
	}

private:
	// (m_mutex held)
	[[nodiscard]] bool Admits(uint64_t bytes, bool exclusive) const {
		if (m_exclusive_running) return false;
		if (exclusive) return m_running == 0;
		if (m_exclusive_waiting != 0) return false; // a retry waits for the running ones: nothing new starts
		if (m_running == 0 || m_admitted + bytes <= m_budget) return true;
		return InLane(bytes);
	}
	// (m_mutex held) A small compile that fits in the small lane.
	[[nodiscard]] bool InLane(uint64_t bytes) const { return bytes <= SmallBytes && m_lane_admitted + bytes <= m_lane; }
	std::mutex              m_mutex;
	std::condition_variable m_changed;
	uint64_t                m_budget;
	uint64_t                m_lane;
	uint64_t                m_admitted          = 0;
	uint64_t                m_lane_admitted     = 0;
	uint32_t                m_running           = 0;
	uint32_t                m_exclusive_waiting = 0;
	bool                    m_exclusive_running = false;
	Stats                   m_stats;
};

// The process's gate: null when the word is off. ram_bytes: the Mac's (hw.memsize).
[[nodiscard]] inline Gate* Global(uint64_t ram_bytes) {
	static Gate* const gate = [ram_bytes]() -> Gate* {
		if (!ParseOn(std::getenv("NPS5_PSM_COMPILE_GATE"))) return nullptr;
		auto* g = new Gate(BudgetFor(ram_bytes, std::getenv("NPS5_PSM_COMPILE_GATE_MB"))); // never destroyed
		std::fprintf(stderr, "[psm] compile gate (NPS5_PSM_COMPILE_GATE, default on): on, budget %llu MB (RAM %llu MB), %llu bytes per MSL byte\n",
		             static_cast<unsigned long long>(g->Budget() >> 20u), static_cast<unsigned long long>(ram_bytes >> 20u),
		             static_cast<unsigned long long>(BytesPerMslByte));
		return g;
	}();
	return gate;
}

// One compile's place in the gate (RAII). Nested on one thread: free. gate null: nothing.
class Scope {
public:
	Scope(Gate* gate, uint64_t msl_bytes, bool exclusive = false) {
		if (gate == nullptr || Depth() != 0) {
			Depth()++;
			return;
		}
		m_gate   = gate;
		m_ticket = gate->Enter(Estimate(msl_bytes), exclusive);
		Depth()++;
	}
	~Scope() {
		Depth()--;
		if (m_gate != nullptr) m_gate->Leave(m_ticket);
	}
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

	static uint32_t& Depth() {
		thread_local uint32_t depth = 0;
		return depth;
	}

private:
	Gate*        m_gate = nullptr;
	Gate::Ticket m_ticket;
};

// "[psm] compile gate: ..." (the exit line).
inline void Report(Gate* gate) {
	if (gate == nullptr) return;
	const auto s = gate->Snapshot();
	std::fprintf(stderr,
	             "[psm] compile gate: %llu compiles, %llu waited (sum %.1f s, max %.1f s), peak admitted %llu MB in %u compiles "
	             "(budget %llu MB), %llu alone over budget, %llu exclusive retries\n",
	             static_cast<unsigned long long>(s.admitted), static_cast<unsigned long long>(s.waited),
	             static_cast<double>(s.wait_ns) / 1e9, static_cast<double>(s.max_wait_ns) / 1e9,
	             static_cast<unsigned long long>(s.peak_bytes >> 20u), s.peak_running,
	             static_cast<unsigned long long>(gate->Budget() >> 20u), static_cast<unsigned long long>(s.over_budget),
	             static_cast<unsigned long long>(s.exclusive));
}

} // namespace Libs::Graphics::Psm::CompileGate

#endif // KYTY_GRAPHICS_PSM_PSM_COMPILE_GATE_H_
