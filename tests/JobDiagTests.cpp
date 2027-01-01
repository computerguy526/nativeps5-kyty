// NPS5_CRASH_JOBDIAG (common/jobDiag.h): the sync-event ring, the fault report built from synthetic
// memory, the PC range word and the thread start delay matcher. No game, no GPU.

#include "common/jobDiag.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace JD = Common::JobDiag;

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "JobDiagTests: failed: %s\n", text);
		std::fflush(stderr);
		std::abort();
	}
}

JD::Event Make(uint64_t obj, JD::Call call, JD::Phase phase, int64_t result, uint32_t tid = 1) {
	JD::Event event;
	event.obj    = obj;
	event.call   = call;
	event.phase  = phase;
	event.result = result;
	event.tid    = tid;
	event.t_ns   = obj * 1000;
	event.arg    = obj + 7;
	event.caller = 0x4164f31;
	return event;
}

void TestRingOrderAndWrap() {
	JD::Ring ring(16);
	Check(ring.Capacity() == 16, "capacity is a power of two");
	for (uint64_t i = 1; i <= 10; i++) {
		ring.Push(Make(i, JD::Call::EvfSet, JD::Phase::Point, 0));
	}
	std::vector<JD::Event> events;
	ring.Snapshot(events);
	Check(events.size() == 10, "ten events kept");
	for (size_t i = 0; i < events.size(); i++) {
		Check(events[i].obj == i + 1 && events[i].seq == i + 1, "oldest first, 1-based sequence");
	}
	for (uint64_t i = 11; i <= 40; i++) {
		ring.Push(Make(i, JD::Call::SemaSignal, JD::Phase::Point, 0));
	}
	events.clear();
	ring.Snapshot(events);
	Check(events.size() == 16, "a full ring keeps its capacity");
	Check(events.front().obj == 25 && events.back().obj == 40, "the newest sixteen survive a wrap");
	Check(events.back().call == JD::Call::SemaSignal && events.back().caller == 0x4164f31 &&
	          events.back().arg == 47 && events.back().tid == 1,
	      "fields round-trip");
	Check(ring.Written() == 40, "written count");
}

void TestRingRoundsUpAndNegativeResult() {
	JD::Ring ring(5);
	Check(ring.Capacity() == 8, "5 rounds up to 8");
	ring.Push(Make(1, JD::Call::EqWait, JD::Phase::End, -2147352567, 77));
	std::vector<JD::Event> events;
	ring.Snapshot(events);
	Check(events.size() == 1 && events[0].result == -2147352567 && events[0].tid == 77 &&
	          events[0].phase == JD::Phase::End,
	      "negative result, tid, phase");
}

void TestRingConcurrentWriters() {
	JD::Ring          ring(1024);
	std::atomic<bool> go {false};
	std::vector<std::thread> threads;
	constexpr int kThreads = 6;
	constexpr int kEach    = 20000;
	for (int t = 0; t < kThreads; t++) {
		threads.emplace_back([&, t] {
			while (!go.load()) {
			}
			for (int i = 0; i < kEach; i++) {
				// obj and arg carry the same number: a torn slot would show a mismatch.
				JD::Event e = Make(static_cast<uint64_t>(i), JD::Call::CondSignal, JD::Phase::Point, i,
				                   static_cast<uint32_t>(t + 1));
				e.arg       = static_cast<uint64_t>(i);
				ring.Push(e);
			}
		});
	}
	std::atomic<bool> stop {false};
	std::atomic<int>  torn {0};
	std::thread       reader([&] {
        std::vector<JD::Event> events;
        while (!stop.load()) {
            events.clear();
            ring.Snapshot(events);
            for (const auto& e: events) {
                if (e.obj != e.arg || static_cast<uint64_t>(e.result) != e.obj || e.tid == 0 || e.tid > kThreads) {
                    torn++;
                }
            }
        }
    });
	go = true;
	for (auto& t: threads) {
		t.join();
	}
	stop = true;
	reader.join();
	Check(torn.load() == 0, "no torn slot is ever returned");
	Check(ring.Written() == static_cast<uint64_t>(kThreads) * kEach, "every push counted");
}

void TestParseRange() {
	uint64_t lo = 0, hi = 0;
	Check(JD::ParseRange("4164b80-4165b80", &lo, &hi) && lo == 0x4164b80 && hi == 0x4165b80, "plain hex");
	Check(JD::ParseRange("0x4164b80-0x4165b80", &lo, &hi) && lo == 0x4164b80 && hi == 0x4165b80, "0x hex");
	Check(!JD::ParseRange("4165b80-4164b80", &lo, &hi), "reversed range refused");
	Check(!JD::ParseRange("4164b80", &lo, &hi), "no dash refused");
	Check(!JD::ParseRange("12-zz", &lo, &hi), "garbage refused");
	Check(!JD::ParseRange("", &lo, &hi) && !JD::ParseRange(nullptr, &lo, &hi), "empty refused");
}

void TestFaultLatchAndRange() {
	JD::SetEnabledForTests(false);
	JD::ResetFaultLatchForTests();
	::setenv("NPS5_CRASH_JOBDIAG_PC", "4164b80-4165b80", 1);
	Check(!JD::ShouldDumpFault(0x4164d9c), "off: nothing is dumped");
	JD::SetEnabledForTests(true);
	Check(!JD::ShouldDumpFault(0x5000000), "outside the range");
	Check(JD::ShouldDumpFault(0x4164d9c), "inside the range");
	Check(!JD::ShouldDumpFault(0x4164d9c), "only the first fault is dumped");
	JD::ResetFaultLatchForTests();
	::setenv("NPS5_CRASH_JOBDIAG_PC", "oops", 1);
	Check(!JD::ShouldDumpFault(0x4164d9c), "a malformed range arms nothing");
	::unsetenv("NPS5_CRASH_JOBDIAG_PC");
	Check(JD::ShouldDumpFault(0x1234), "without the word any pc is dumped");
	JD::ResetFaultLatchForTests();
	JD::SetEnabledForTests(false);
}

// A synthetic guest address space: r14 -> job record -> two pointer arrays -> blocks.
std::map<uint64_t, uint8_t>& Memory() {
	static std::map<uint64_t, uint8_t> memory;
	return memory;
}

void Poke64(uint64_t address, uint64_t value) {
	for (int i = 0; i < 8; i++) {
		Memory()[address + i] = static_cast<uint8_t>(value >> (8 * i));
	}
}

bool ReadSynthetic(uint64_t address, void* destination, size_t size) {
	for (size_t i = 0; i < size; i++) {
		if (Memory().find(address + i) == Memory().end()) {
			return false;
		}
	}
	for (size_t i = 0; i < size; i++) {
		static_cast<uint8_t*>(destination)[i] = Memory()[address + i];
	}
	return true;
}

void Fill(uint64_t lo, uint64_t hi) {
	for (uint64_t a = lo; a < hi; a++) {
		Memory().emplace(a, 0);
	}
}

bool Contains(const std::string& text, const char* needle) {
	return text.find(needle) != std::string::npos;
}

void TestFaultReport() {
	Memory().clear();
	// job record at 0x1019224640 (256 bytes) with an array pointer at +0x48 and +0x50.
	const uint64_t job = 0x1019224640ull, arr_a = 0x10a03e8510ull, arr_b = 0x10a03e8490ull;
	Fill(job - 64, job + 256);
	Fill(arr_a - 16, arr_a + 128);
	Fill(arr_b - 16, arr_b + 128);
	Poke64(job + 0x00, arr_a);       // first word of the record points at an array
	Poke64(job + 0x08, arr_b);
	Poke64(arr_a, 0x80000000000000c8ull); // a stale allocator header, as seen in a real crash
	Poke64(arr_a + 8, 0xffffffff00001234ull);
	// rbp chain: two frames
	const uint64_t stack = 0x7ef0000000ull;
	Fill(stack, stack + 64);
	Poke64(stack, stack + 32);
	Poke64(stack + 8, 0x4164f31);
	Poke64(stack + 32, 0);
	Poke64(stack + 40, 0x4171234);

	std::vector<JD::Event> events;
	events.push_back(Make(0x10, JD::Call::EvfWait, JD::Phase::Begin, 0, 3));
	events.push_back(Make(0x10, JD::Call::EvfWait, JD::Phase::End, 0, 4));
	events.push_back(Make(0x20, JD::Call::SemaWait, JD::Phase::Begin, 0, 5));

	const JD::NamedValue registers[] = {{"rax", 0},    {"r14", job},  {"r13", job},
	                                    {"r9", 0x47c00000005aull}, {"rbp", stack}};
	const auto report =
	    JD::BuildFaultReport(0x4164d9c, 0x47c00000005aull + 0x58, stack, registers, 5, ReadSynthetic, events);
	Check(Contains(report, "--- NPS5_CRASH_JOBDIAG ---") && Contains(report, "--- end NPS5_CRASH_JOBDIAG ---"), "frame");
	Check(Contains(report, "fault pc=0x0000000004164d9c"), "pc printed");
	Check(Contains(report, "evf_wait") && Contains(report, "sema_wait") && Contains(report, "begin") && Contains(report, "end"),
	      "events printed with phase");
	Check(Contains(report, "return 0x0000000004164f31") && Contains(report, "return 0x0000000004171234"), "rbp chain");
	Check(Contains(report, "r14 = 0x0000001019224640"), "job record register window");
	Check(Contains(report, "r13 = 0x0000001019224640 (same as r14)"), "duplicate register not dumped twice");
	Check(Contains(report, "r9 = 0x000047c00000005a (not readable)"), "unreadable register named");
	Check(!Contains(report, "rax ="), "null register skipped");
	Check(Contains(report, "[r14+0x0] -> 0x00000010a03e8510"), "first pointer followed");
	Check(Contains(report, "[r14+0x8] -> 0x00000010a03e8490"), "second pointer followed");
	Check(Contains(report, "80000000000000c8 ffffffff00001234"), "array contents dumped");
}

void TestFaultReportCaps() {
	Memory().clear();
	const uint64_t base = 0x2000000ull;
	Fill(base - 64, base + 4096 + 256);
	for (int i = 0; i < 16; i++) {
		Poke64(base + 8 * i, base + 512 + 128 * i);
	}
	JD::FaultDumpOptions options;
	options.deref_max = 3;
	const JD::NamedValue registers[] = {{"r12", base}};
	const auto           report = JD::BuildFaultReport(1, 2, 0, registers, 1, ReadSynthetic, {}, options);
	size_t               arrows = 0;
	for (size_t at = report.find("] -> "); at != std::string::npos; at = report.find("] -> ", at + 1)) {
		arrows++;
	}
	Check(arrows == 3, "deref_max bounds the pointers followed");
}

void TestEventFormat() {
	JD::NoteThreadName(9, "Job Hi 3");
	const auto line = JD::FormatEvent(Make(0xabc, JD::Call::EqWait, JD::Phase::End, -5, 9));
	// The name table only fills while the switch is on.
	JD::SetEnabledForTests(true);
	JD::NoteThreadName(9, "Job Hi 3");
	const auto named = JD::FormatEvent(Make(0xabc, JD::Call::EqWait, JD::Phase::End, -5, 9));
	JD::SetEnabledForTests(false);
	Check(Contains(line, "eq_wait") && Contains(line, "res=-5") && Contains(line, "obj=0x0000000000000abc"), "line fields");
	Check(Contains(named, "Job Hi 3"), "thread name shown");
	Check(std::strcmp(JD::CallName(JD::Call::ThreadStart), "thread_start") == 0, "call name");
	std::vector<JD::Event> events;
	for (uint64_t i = 0; i < 10; i++) {
		events.push_back(Make(i, JD::Call::EvfSet, JD::Phase::Point, 0));
	}
	const auto text = JD::FormatEvents(events, 4);
	size_t     lines = 0;
	for (char c: text) {
		lines += c == '\n';
	}
	Check(lines == 4 && Contains(text, "obj=0x0000000000000009"), "only the newest are printed");
}

void TestNameMatches() {
	Check(JD::NameMatches("Job Hi", "Job Hi 3"), "substring");
	Check(JD::NameMatches("Audio,Job", "Job Lo 1"), "second item of a list");
	Check(!JD::NameMatches("Job Hi", "Job Lo 1"), "no match");
	Check(!JD::NameMatches("", "Job Hi 3") && !JD::NameMatches(nullptr, "x") && !JD::NameMatches("a", nullptr), "empty and null");
	Check(JD::NameMatches(",,Job", "Job"), "empty items ignored");
}

void TestDisabledNoteRecordsNothing() {
	JD::SetEnabledForTests(false);
	JD::Note(JD::Call::EvfSet, JD::Phase::Point, 1);
	JD::SetEnabledForTests(true);
	JD::Note(JD::Call::EvfSet, JD::Phase::Point, 2, 3, 4, 5);
	const auto report = JD::BuildLiveFaultReport(1, 1, 0, nullptr, 0, ReadSynthetic);
	JD::SetEnabledForTests(false);
	Check(Contains(report, "evf_set") && Contains(report, "obj=0x0000000000000002") &&
	          !Contains(report, "obj=0x0000000000000001"),
	      "only the enabled call is in the live ring");
}

} // namespace

int main() {
	TestRingOrderAndWrap();
	TestRingRoundsUpAndNegativeResult();
	TestRingConcurrentWriters();
	TestParseRange();
	TestFaultLatchAndRange();
	TestFaultReport();
	TestFaultReportCaps();
	TestEventFormat();
	TestNameMatches();
	TestDisabledNoteRecordsNothing();
	std::printf("JobDiagTests: all passed\n");
	return 0;
}
