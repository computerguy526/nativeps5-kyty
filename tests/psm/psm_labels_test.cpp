// Label write placement (psm_labels.h), CPU only: synthetic streams over a small model of the
// three clocks (record time, GPU timeline, tick completion) and of the game's CPU. One test per
// row of the happens-before table in work/research/psmlabels-2026-12-10.md.

#include "graphics/psm/psm_labels.h"
#include "psm_test.h"

#include <algorithm>
#include <map>
#include <vector>

using namespace Libs::Graphics::Psm::Labels;

namespace {

// The model. Stream packets are recorded into the open tick; Commit() closes it; Complete() runs
// the oldest committed tick: its timeline writes land in order, then its completion writes
// (end-of-pipe labels and writes queued behind them). The command processor sees pending values
// at record time (the front end's CP-visible labels); the game's CPU sees memory only.
struct Model {
	explicit Model(Mode mode, bool reset_now = false): policy(mode, reset_now) {}

	struct Write {
		uint64_t tick;
		uint64_t address;
		uint64_t value;
		bool     completion; // by the CPU after the tick, else on the GPU timeline
	};
	Policy                       policy;
	std::map<uint64_t, uint64_t> memory;
	std::vector<Write>           pending;
	uint64_t                     open = 1; // the tick being recorded
	uint64_t                     done = 0;
	std::vector<uint64_t>        gpu_written; // addresses a kernel writes

	bool Pending(uint64_t address, bool completion) const {
		return std::any_of(pending.begin(), pending.end(), [&](const Write& w) {
			return w.address == address && w.completion == completion;
		});
	}
	// EVENT_WRITE_EOP / RELEASE_MEM.
	void EndOfPipe(uint64_t address, uint64_t value) {
		policy.OnEndOfPipe(address, 8, value);
		pending.push_back({open, address, value, true});
	}
	// WRITE_DATA / DMA fill.
	Action StreamWrite(uint64_t address, uint64_t value) {
		const bool gpu = std::find(gpu_written.begin(), gpu_written.end(), address) !=
		                 gpu_written.end();
		const auto action = policy.OnStreamWrite(address, 8, value, memory[address],
		                                         Pending(address, true), gpu,
		                                         Pending(address, false));
		switch (action) {
			case Action::CpuNow: memory[address] = value; break;
			case Action::Timeline: pending.push_back({open, address, value, false}); break;
			case Action::BehindLabel: pending.push_back({open, address, value, true}); break;
		}
		return action;
	}
	// WAIT_REG_MEM (equal): the newest pending value goes before memory.
	bool Wait(uint64_t address, uint64_t ref) {
		uint64_t value = memory[address];
		for (const auto& w: pending) {
			if (w.address == address) {
				value = w.value;
			}
		}
		return value == ref;
	}
	void CpuWrite(uint64_t address, uint64_t value) { memory[address] = value; }
	uint64_t CpuRead(uint64_t address) { return memory[address]; }
	void Commit() { open++; }
	void Complete() { // the oldest committed tick
		const auto tick = done + 1;
		if (tick >= open) {
			return;
		}
		for (const bool completion: {false, true}) {
			for (const auto& w: pending) {
				if (w.tick == tick && w.completion == completion) {
					memory[w.address] = w.value;
				}
			}
		}
		pending.erase(std::remove_if(pending.begin(), pending.end(),
		                             [&](const Write& w) { return w.tick == tick; }),
		              pending.end());
		done = tick;
	}
	void CompleteAll() {
		while (done + 1 < open) {
			Complete();
		}
	}
};

constexpr uint64_t L = 0x5039ff3c0; // synthetic addresses
constexpr uint64_t G = 0x5015fb470;

// One frame of a gate word: the game's CPU writes "ready", the stream waits for it, draws, and
// resets it. The GPU is a frame behind: the tick completes after the CPU's next "ready".
// Returns whether the wait of the frame after passes once everything has completed.
bool GateRound(Model& m) {
	m.CpuWrite(G, 1);          // frame 1: ready
	PSM_CHECK(m.Wait(G, 1));   // the stream's gate passes
	(void)m.StreamWrite(G, 0); // and resets the word
	m.Commit();
	m.CpuWrite(G, 1); // frame 2: ready again, before the GPU ran frame 1
	m.CompleteAll();  // frame 1 runs
	return m.Wait(G, 1);
}

} // namespace

PSM_TEST(mode_words) {
	PSM_CHECK(ParseMode("auto") == Mode::Auto);
	PSM_CHECK(ParseMode("split") == Mode::Split);
	PSM_CHECK(ParseMode("completion") == Mode::Completion);
	PSM_CHECK(ParseMode(nullptr) == Mode::Completion);
	PSM_CHECK(ParseMode("x") == Mode::Completion);
	PSM_CHECK(std::strcmp(FrontEndWord(Mode::Auto), "split") == 0);
	PSM_CHECK(std::strcmp(FrontEndWord(Mode::Split), "split") == 0);
	PSM_CHECK(std::strcmp(FrontEndWord(Mode::Completion), "completion") == 0);
}

// The failing case: split puts the reset on the GPU timeline, it lands over the CPU's later
// "ready", and the queue behind the gate never runs again.
PSM_TEST(split_loses_the_cpu_value_behind_a_late_reset) {
	Model m(Mode::Split);
	PSM_CHECK(!GateRound(m));
	PSM_CHECK(m.CpuRead(G) == 0);
}

// auto: the reset is written at record time, the CPU's value stays.
PSM_TEST(auto_keeps_the_cpu_value) {
	Model m(Mode::Auto);
	PSM_CHECK(GateRound(m));
	PSM_CHECK(m.CpuRead(G) == 1);
	PSM_CHECK(m.policy.GetStats().cpu_now_reset == 1);
	PSM_CHECK(m.policy.GetStats().timeline == 0);
}

// The diagnosis switch of the split mode does the same for resets.
PSM_TEST(split_with_reset_now_keeps_the_cpu_value) {
	Model m(Mode::Split, true);
	PSM_CHECK(GateRound(m));
}

// A handshake that is not a zero: the first one is taken for a stream word (timeline), the next
// stream write finds the CPU's value in memory and the word changes class.
PSM_TEST(word_changes_class_on_a_cpu_value) {
	Model m(Mode::Auto);
	m.CpuWrite(G, 1);
	PSM_CHECK(m.StreamWrite(G, 2) == Action::Timeline); // first sight: nothing known
	PSM_CHECK(m.policy.Class(G) == Writer::Stream);
	m.Commit();
	m.CompleteAll();
	PSM_CHECK(m.CpuRead(G) == 2);
	m.CpuWrite(G, 1); // the game answers
	PSM_CHECK(m.StreamWrite(G, 2) == Action::CpuNow);
	PSM_CHECK(m.policy.Class(G) == Writer::Cpu);
	PSM_CHECK(m.CpuRead(G) == 2);
	PSM_CHECK(m.policy.GetStats().cpu_words == 1);
	PSM_CHECK(m.policy.GetStats().cpu_now_class == 1);
	// and stays there
	m.CpuWrite(G, 1);
	PSM_CHECK(m.StreamWrite(G, 2) == Action::CpuNow);
	PSM_CHECK(m.policy.GetStats().cpu_words == 1);
}

// split counts the same finding as a risk and keeps its behaviour.
PSM_TEST(split_counts_timeline_writes_over_cpu_words) {
	Model m(Mode::Split);
	m.CpuWrite(G, 1);
	(void)m.StreamWrite(G, 2);
	m.Commit();
	m.CompleteAll();
	m.CpuWrite(G, 1);
	PSM_CHECK(m.StreamWrite(G, 2) == Action::Timeline);
	PSM_CHECK(m.policy.GetStats().late_risk == 1);
}

// A "done" value of a word only the stream writes reaches the game's CPU at GPU time, never
// at record time (zero-copy memory: the game would reuse what the GPU still reads).
PSM_TEST(done_value_waits_for_the_gpu) {
	Model m(Mode::Auto);
	PSM_CHECK(m.StreamWrite(L, 0) == Action::CpuNow);
	PSM_CHECK(m.StreamWrite(L, 1) == Action::Timeline);
	PSM_CHECK(m.CpuRead(L) == 0); // the game: not done
	PSM_CHECK(m.Wait(L, 1));      // the command processor: passes at record time, no commit
	m.Commit();
	PSM_CHECK(m.CpuRead(L) == 0);
	m.Complete();
	PSM_CHECK(m.CpuRead(L) == 1);
	PSM_CHECK(m.policy.Class(L) == Writer::Stream);
}

// An end-of-pipe label reaches the game's CPU at its tick's completion; the command processor
// sees it at record time.
PSM_TEST(end_of_pipe_label_at_completion) {
	Model m(Mode::Auto);
	m.EndOfPipe(L, 1);
	PSM_CHECK(m.Wait(L, 1));
	PSM_CHECK(m.CpuRead(L) == 0);
	m.Commit();
	m.Complete();
	PSM_CHECK(m.CpuRead(L) == 1);
}

// A reset behind a pending end-of-pipe label of the same word keeps the packets' order: the game
// sees the label, then the reset; the next wait does not pass on the old "done".
PSM_TEST(reset_behind_pending_end_of_pipe_stays_ordered) {
	for (const Mode mode: {Mode::Auto, Mode::Split}) {
		Model m(mode);
		m.EndOfPipe(L, 1);
		m.Commit();
		PSM_CHECK(m.StreamWrite(L, 0) == Action::BehindLabel); // the next frame's reset
		PSM_CHECK(!m.Wait(L, 1));                              // the next frame's wait: not yet
		m.EndOfPipe(L, 1);
		PSM_CHECK(m.Wait(L, 1));
		m.Commit();
		m.Complete();
		PSM_CHECK(m.CpuRead(L) == 1); // frame 1 done
		m.Complete();
		PSM_CHECK(m.CpuRead(L) == 1); // reset, then frame 2 done, in one completion
		PSM_CHECK(m.pending.empty());
	}
}

// A reset behind a pending timeline write of the same word goes to the timeline too.
PSM_TEST(reset_behind_pending_timeline_write_stays_ordered) {
	Model m(Mode::Auto);
	PSM_CHECK(m.StreamWrite(L, 0) == Action::CpuNow);
	PSM_CHECK(m.StreamWrite(L, 1) == Action::Timeline);
	PSM_CHECK(m.StreamWrite(L, 0) == Action::Timeline);
	PSM_CHECK(!m.Wait(L, 1));
	m.Commit();
	m.Complete();
	PSM_CHECK(m.CpuRead(L) == 0);
}

// A compare value reused between frames: the frame before left "done" in memory. The record-time
// reset takes it away, so this frame's wait cannot pass on it.
PSM_TEST(wait_does_not_pass_on_the_frame_before) {
	Model m(Mode::Auto);
	m.EndOfPipe(L, 1);
	m.Commit();
	m.CompleteAll();
	PSM_CHECK(m.CpuRead(L) == 1);
	PSM_CHECK(m.StreamWrite(L, 0) == Action::CpuNow);
	PSM_CHECK(!m.Wait(L, 1));
	m.EndOfPipe(L, 1);
	PSM_CHECK(m.Wait(L, 1));
}

// A word of end-of-pipe labels is never taken for a CPU-written one: memory holds the label's
// value (a clock, or a value of a frame whose label landed long ago).
PSM_TEST(end_of_pipe_word_is_not_a_cpu_word) {
	Model m(Mode::Auto);
	for (uint64_t frame = 0; frame < 8; frame++) {
		PSM_CHECK(m.StreamWrite(L, 0) == Action::CpuNow);
		m.EndOfPipe(L, 0x1000 + frame * 77); // a clock value
		PSM_CHECK(m.StreamWrite(L + 8, 5) == Action::Timeline);
		m.Commit();
		m.CompleteAll();
		PSM_CHECK(m.CpuRead(L) == 0x1000 + frame * 77);
	}
	PSM_CHECK(m.policy.Class(L) == Writer::Stream);
	PSM_CHECK(m.policy.GetStats().cpu_words == 0);
}

// A stream word with many values (a counter) is not told apart from CPU values any more: it
// stays a stream word, its non-zero writes stay on the timeline.
PSM_TEST(counter_word_stays_on_the_timeline) {
	Model m(Mode::Auto);
	for (uint64_t value = 1; value <= 9; value++) {
		PSM_CHECK(m.StreamWrite(L, value) == Action::Timeline);
		m.Commit();
		m.CompleteAll();
	}
	m.CpuWrite(L, 0x77);
	PSM_CHECK(m.StreamWrite(L, 10) == Action::Timeline);
	PSM_CHECK(m.policy.Class(L) == Writer::Stream);
}

// Memory a kernel writes: always the timeline, also a reset, and no class from its bytes.
PSM_TEST(gpu_written_memory_stays_on_the_timeline) {
	Model m(Mode::Auto);
	m.gpu_written.push_back(L);
	PSM_CHECK(m.StreamWrite(L, 0) == Action::Timeline);
	m.Commit();
	m.CompleteAll();
	m.CpuWrite(L, 9); // stands for the kernel's write
	PSM_CHECK(m.StreamWrite(L, 0) == Action::Timeline);
	PSM_CHECK(m.policy.Class(L) == Writer::Stream);
}

// 4-byte words compare 4 bytes.
PSM_TEST(four_byte_words) {
	Policy p(Mode::Auto);
	PSM_CHECK(p.OnStreamWrite(L, 4, 0xffffffff00000000ull, 0, false, false, false) ==
	          Action::CpuNow); // the low half is 0
	PSM_CHECK(p.OnStreamWrite(L, 4, 0, 0xaaaaaaaa00000000ull, false, false, false) ==
	          Action::CpuNow);
	PSM_CHECK(p.Class(L) == Writer::Stream); // the high half is not the word
	bool found = false;
	PSM_CHECK(p.OnStreamWrite(L, 4, 3, 7, false, false, false, &found) == Action::CpuNow);
	PSM_CHECK(found && p.Class(L) == Writer::Cpu);
}

PSM_TEST_MAIN()
