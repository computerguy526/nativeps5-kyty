// SPDX-License-Identifier: GPL-2.0-only
// KYTY_FRAME_TIMES_LOG rows ("t_us,interval_us", one per guest flip) without file I/O on the thread that presents.
//
// The video-out present thread called fprintf + fflush itself (every 64th flip a write() to the log file). A write to a
// slow or busy volume can take seconds (b1's USB data disk, 12-13: 2.8 to 16.6 s), and while it does nothing is presented:
// under the Keel command processor with the frame tick and the frame fence on, the game's next submission then waits for a
// flip that the blocked thread never presents (WAIT_FLIP_DONE), the compute queues wait for its labels, and the game stops
// until the write returns. Here the present thread only stores the row in a ring (wait-free, no lock, no system call); a
// writer thread formats and writes the rows. When the writer cannot keep up (the sink is blocked) rows are dropped and
// counted, and the count is written as a "# dropped <n> rows" line once the sink returns: a diagnostic never holds a flip.
//
// synchronous = true is the old behaviour (the caller writes, a flush every 64 rows): the negative control of the tests and
// KYTY_FRAME_TIMES_LOG_SYNC=1 in a game.
#ifndef EMULATOR_SRC_COMMON_FRAMETIMESLOG_H_
#define EMULATOR_SRC_COMMON_FRAMETIMESLOG_H_

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace Common {

class FrameTimesLog final {
public:
	// Writes and flushes `bytes` of text; may block for as long as it likes. Only one call runs at a time.
	using Sink = void (*)(void* user, const char* text, size_t bytes);

	struct Options {
		uint32_t capacity    = 16384; // rows the ring holds (a power of two is not needed); ~4.5 min of flips at 60 fps
		uint32_t period_ms   = 250;   // the writer wakes this often
		bool     synchronous = false; // the caller writes (old behaviour)
		uint64_t slow_ns     = 100'000'000; // a sink call longer than this is counted (SlowWrites) and reported once per call
	};

	FrameTimesLog(Sink sink, void* user, Options options): m_sink(sink), m_user(user), m_o(options) {
		if (m_o.capacity < 2) m_o.capacity = 2;
		m_rows = std::make_unique<Row[]>(m_o.capacity);
		if (!m_o.synchronous) m_writer = std::thread([this] { WriterMain(); });
	}
	FrameTimesLog(Sink sink, void* user): FrameTimesLog(sink, user, Options {}) {}
	~FrameTimesLog() {
		if (m_writer.joinable()) {
			{
				std::lock_guard lock(m_wake_mutex);
				m_stop = true;
			}
			m_wake.notify_all();
			m_writer.join();
		}
		Flush();
	}
	FrameTimesLog(const FrameTimesLog&)            = delete;
	FrameTimesLog& operator=(const FrameTimesLog&) = delete;

	// One producer (the thread that presents). Asynchronous: never blocks, never makes a system call.
	void Note(uint64_t t_us, uint64_t interval_us) noexcept {
		if (m_o.synchronous) {
			m_sync_text += Format(t_us, interval_us);
			if ((++m_sync_rows & 63u) == 0) {
				m_sink(m_user, m_sync_text.data(), m_sync_text.size());
				m_sync_text.clear();
			}
			return;
		}
		const uint64_t head = m_head.load(std::memory_order_relaxed);
		if (head - m_tail.load(std::memory_order_acquire) >= m_o.capacity) {
			m_dropped.fetch_add(1, std::memory_order_relaxed);
			return;
		}
		Row& row        = m_rows[head % m_o.capacity];
		row.t_us        = t_us;
		row.interval_us = interval_us;
		m_head.store(head + 1, std::memory_order_release);
	}

	// Writes what is stored now on the calling thread (the writer's step; tests; the end of the object).
	void Flush() {
		std::lock_guard lock(m_flush_mutex);
		if (m_o.synchronous) {
			if (!m_sync_text.empty()) {
				m_sink(m_user, m_sync_text.data(), m_sync_text.size());
				m_sync_text.clear();
			}
			return;
		}
		std::string    text;
		const uint64_t dropped = m_dropped.load(std::memory_order_relaxed);
		if (dropped != m_dropped_said) {
			char line[64];
			std::snprintf(line, sizeof(line), "# dropped %" PRIu64 " rows\n", dropped - m_dropped_said);
			text           += line;
			m_dropped_said = dropped;
		}
		uint64_t       tail = m_tail.load(std::memory_order_relaxed);
		const uint64_t head = m_head.load(std::memory_order_acquire);
		for (uint64_t i = tail; i != head; i++) {
			const Row& row = m_rows[i % m_o.capacity];
			text           += Format(row.t_us, row.interval_us);
		}
		m_tail.store(head, std::memory_order_release); // the rows are copied: the producer may reuse the slots
		if (text.empty()) return;
		const auto begin = std::chrono::steady_clock::now();
		m_sink(m_user, text.data(), text.size());
		const auto ns = static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin).count());
		m_written.fetch_add(head - tail, std::memory_order_relaxed);
		if (ns > m_max_write_ns.load(std::memory_order_relaxed)) m_max_write_ns.store(ns, std::memory_order_relaxed);
		if (m_o.slow_ns != 0 && ns >= m_o.slow_ns) {
			if (m_slow_writes.fetch_add(1, std::memory_order_relaxed) < 16 && m_say_slow) {
				std::fprintf(stderr,
				             "[frame-times-log] a write of the log took %" PRIu64 " ms; the present thread did not wait for it "
				             "(%" PRIu64 " rows dropped so far)\n",
				             ns / 1'000'000u, m_dropped.load(std::memory_order_relaxed));
			}
		}
	}

	void SetSaySlow(bool say) noexcept { m_say_slow = say; }
	[[nodiscard]] uint64_t Dropped() const noexcept { return m_dropped.load(std::memory_order_relaxed); }
	[[nodiscard]] uint64_t Written() const noexcept { return m_written.load(std::memory_order_relaxed); }
	[[nodiscard]] uint64_t SlowWrites() const noexcept { return m_slow_writes.load(std::memory_order_relaxed); }
	[[nodiscard]] uint64_t MaxWriteNs() const noexcept { return m_max_write_ns.load(std::memory_order_relaxed); }

private:
	struct Row {
		uint64_t t_us, interval_us;
	};
	static std::string Format(uint64_t t_us, uint64_t interval_us) {
		char line[48];
		std::snprintf(line, sizeof(line), "%" PRIu64 ",%" PRIu64 "\n", t_us, interval_us);
		return line;
	}
	void WriterMain() {
		std::unique_lock lock(m_wake_mutex);
		while (!m_stop) {
			(void)m_wake.wait_for(lock, std::chrono::milliseconds(m_o.period_ms), [this] { return m_stop; });
			lock.unlock();
			Flush();
			lock.lock();
		}
	}

	const Sink              m_sink;
	void* const             m_user;
	Options                 m_o;
	std::unique_ptr<Row[]>  m_rows;
	std::atomic<uint64_t>   m_head {0}, m_tail {0}; // producer writes head, the writer tail
	std::atomic<uint64_t>   m_dropped {0}, m_written {0}, m_slow_writes {0}, m_max_write_ns {0};
	uint64_t                m_dropped_said = 0; // Flush only
	bool                    m_say_slow     = true;
	std::mutex              m_flush_mutex;
	std::mutex              m_wake_mutex;
	std::condition_variable m_wake;
	bool                    m_stop = false;
	std::thread             m_writer;
	std::string             m_sync_text; // synchronous mode: the caller's thread only
	uint32_t                m_sync_rows = 0;
};

} // namespace Common

#endif
