// KYTY_FRAME_TIMES_LOG unit test (common/frameTimesLog.h, header only). Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/FrameTimesLogTests.cpp -o /tmp/frame_times_log_tests && /tmp/frame_times_log_tests
// CMake target: frame_times_log_tests.
//
// The synthetic sequence is the Rayman stall of 12-13 (Keel command processor, frame tick and frame fence on) in small: a
// "present thread" presents flips and writes the frame-times row of each; a "game" submits the next flip only after the
// previous one was presented (WAIT_FLIP_DONE on the buffer); the log's sink is a disk that stops answering for a while. With
// the caller writing (synchronous, the old code: the negative control) the present thread sits in the sink, no flip is
// presented and the game stops for as long as the disk does. With the writer thread the flips go on.
#include "common/frameTimesLog.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

using Clock = std::chrono::steady_clock;
static uint64_t MsSince(Clock::time_point t) {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t).count());
}

// A log file on a disk that can stop answering: Write blocks while `stalled` is set.
struct Disk {
	std::mutex        mutex;
	std::string       text;
	std::atomic<bool> stalled {false};
	std::atomic<int>  calls {0}, inside {0};
	static void Write(void* user, const char* text, size_t bytes) {
		auto* d = static_cast<Disk*>(user);
		d->calls.fetch_add(1);
		d->inside.fetch_add(1);
		while (d->stalled.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
		{
			std::lock_guard lock(d->mutex);
			d->text.append(text, bytes);
		}
		d->inside.fetch_sub(1);
	}
	std::string Text() {
		std::lock_guard lock(mutex);
		return text;
	}
};

static size_t Lines(const std::string& s, bool comments) {
	size_t n = 0, at = 0;
	while (at < s.size()) {
		const auto end = s.find('\n', at);
		if (end == std::string::npos) break;
		if ((s[at] == '#') == comments) n++;
		at = end + 1;
	}
	return n;
}

// The present/flip sequence. Returns how many flips were presented in `run_ms`, the disk stalled from `stall_from_ms` to
// `stall_to_ms`; *longest_gap_ms = the longest time between two presents.
static uint32_t RunSequence(bool synchronous, uint32_t run_ms, uint32_t stall_from_ms, uint32_t stall_to_ms, uint64_t* longest_gap_ms,
                            Disk& disk, uint64_t* dropped) {
	Common::FrameTimesLog::Options o;
	o.synchronous = synchronous;
	o.period_ms   = 5;
	o.capacity    = 4096;
	Common::FrameTimesLog log(&Disk::Write, &disk, o);
	log.SetSaySlow(false);
	std::atomic<uint64_t> requested {0}, presented {0};
	std::atomic<bool>     stop {false};
	const auto            begin = Clock::now();
	// The game: frame n+1 is submitted once flip n is on the screen (its submission waits for the flip of the buffer).
	std::thread game([&] {
		while (!stop.load()) {
			if (requested.load() == presented.load()) requested.fetch_add(1);
			std::this_thread::sleep_for(std::chrono::microseconds(200));
		}
	});
	// The present thread: presents a ready flip and notes its frame time (HangTrace::RecordFlip).
	uint64_t gap = 0;
	std::thread present([&] {
		auto last = Clock::now();
		uint64_t previous_us = 0;
		while (!stop.load()) {
			if (presented.load() < requested.load()) {
				const auto now = Clock::now();
				const auto us  = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now - begin).count());
				gap  = std::max<uint64_t>(gap, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(now - last).count()));
				last = now;
				presented.fetch_add(1);
				log.Note(us, us - previous_us); // the old code blocks here every 64th flip while the disk is stalled
				previous_us = us;
			}
			std::this_thread::sleep_for(std::chrono::microseconds(200));
		}
	});
	while (MsSince(begin) < run_ms) {
		const auto ms = MsSince(begin);
		disk.stalled.store(ms >= stall_from_ms && ms < stall_to_ms);
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	disk.stalled.store(false);
	stop.store(true);
	game.join();
	present.join();
	*longest_gap_ms = gap;
	if (dropped != nullptr) *dropped = log.Dropped();
	return static_cast<uint32_t>(presented.load());
}

int main() {
	// 1. Rows arrive in order and complete; the format is the old one ("t_us,interval_us").
	{
		Disk disk;
		{
			Common::FrameTimesLog::Options o;
			o.period_ms = 2;
			Common::FrameTimesLog log(&Disk::Write, &disk, o);
			for (uint64_t i = 1; i <= 1000; i++) log.Note(i * 16667, 16667);
			log.Flush();
			CHECK(log.Written() == 1000 && log.Dropped() == 0);
		}
		const auto text = disk.Text();
		CHECK(Lines(text, false) == 1000 && Lines(text, true) == 0);
		CHECK(text.rfind("16667,16667\n33334,16667\n", 0) == 0);
		CHECK(text.size() > 20 && text.compare(text.size() - 15, 15, "16667000,16667\n") == 0);
	}
	// 2. Synchronous (old) mode: the same text, written by the caller every 64 rows and at the end.
	{
		Disk disk;
		{
			Common::FrameTimesLog::Options o;
			o.synchronous = true;
			Common::FrameTimesLog log(&Disk::Write, &disk, o);
			for (uint64_t i = 1; i <= 130; i++) log.Note(i, 1);
			CHECK(disk.calls.load() == 2 && Lines(disk.Text(), false) == 128); // 64 and 128
		}
		CHECK(Lines(disk.Text(), false) == 130);
	}
	// 3. Note never waits for the sink: 10000 rows while the disk is stalled take no time, the surplus is dropped and
	// counted, and the count is written once the disk answers.
	{
		Disk disk;
		Common::FrameTimesLog::Options o;
		o.period_ms = 1;
		o.capacity  = 256;
		Common::FrameTimesLog log(&Disk::Write, &disk, o);
		log.SetSaySlow(false);
		log.Note(1, 1);
		disk.stalled.store(true);
		const auto wait = Clock::now();
		while (disk.inside.load() == 0 && MsSince(wait) < 2000) std::this_thread::sleep_for(std::chrono::milliseconds(1));
		CHECK(disk.inside.load() == 1); // the writer sits in the stalled write
		const auto begin = Clock::now();
		for (uint64_t i = 2; i <= 10001; i++) log.Note(i, 1);
		CHECK(MsSince(begin) < 200);
		CHECK(log.Dropped() == 10000 - 256);
		disk.stalled.store(false);
		const auto until = Clock::now();
		while (log.Written() < 257 && MsSince(until) < 2000) std::this_thread::sleep_for(std::chrono::milliseconds(1));
		log.Flush();
		const auto text = disk.Text();
		CHECK(Lines(text, false) == 257 && Lines(text, true) == 1);
		CHECK(text.find("# dropped 9744 rows\n") != std::string::npos);
		log.Note(20000, 1); // and the log goes on after the stall
		log.Flush();
		CHECK(Lines(disk.Text(), false) == 258);
	}
	// 4. A slow write is counted.
	{
		Disk disk;
		Common::FrameTimesLog::Options o;
		o.period_ms = 1;
		o.slow_ns   = 20'000'000;
		Common::FrameTimesLog log(&Disk::Write, &disk, o);
		log.SetSaySlow(false);
		disk.stalled.store(true);
		log.Note(1, 1);
		std::this_thread::sleep_for(std::chrono::milliseconds(60));
		disk.stalled.store(false);
		const auto until = Clock::now();
		while (log.SlowWrites() == 0 && MsSince(until) < 2000) std::this_thread::sleep_for(std::chrono::milliseconds(1));
		CHECK(log.SlowWrites() == 1 && log.MaxWriteNs() >= 20'000'000);
	}
	// 5. The stall sequence. 900 ms run, the disk stalled from 150 ms to 750 ms.
	{
		// Negative control (the old code): the present thread blocks in the write, the flip the game waits for is never
		// presented, nothing moves for the length of the disk stall.
		Disk     disk_old;
		uint64_t gap_old = 0;
		const uint32_t flips_old = RunSequence(true, 900, 150, 750, &gap_old, disk_old, nullptr);
		CHECK(gap_old >= 400);
		// The fix: presents go on through the disk stall.
		Disk     disk_new;
		uint64_t gap_new = 0, dropped = 0;
		const uint32_t flips_new = RunSequence(false, 900, 150, 750, &gap_new, disk_new, &dropped);
		CHECK(gap_new < 100);
		CHECK(flips_new > flips_old * 2);
		CHECK(dropped == 0);
		CHECK(Lines(disk_new.Text(), false) == flips_new); // every row written in the end
		std::printf("stall sequence: old %u flips, longest gap %llu ms; new %u flips, longest gap %llu ms\n", flips_old,
		            static_cast<unsigned long long>(gap_old), flips_new, static_cast<unsigned long long>(gap_new));
	}
	std::printf("frame_times_log_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
