// Label write placement (psm_labels.h), CPU only: synthetic streams over a small model of the
// three clocks (record time, GPU timeline, tick completion) and of the game's CPU. One test per
// row of the happens-before table in work/research/psmlabels-2026-12-10.md.

#include "graphics/psm/psm_labels.h"
#include "psm_test.h"

#include <algorithm>
#include <map>
#include <vector>

using namespace Libs::Graphics::Psm::Labels;

namespace Libs::Graphics::Psm::Labels {
void NoteWait(uint64_t) noexcept {} // the seam's (psm_seam_sync.mm); the tests call Policy::OnWait
} // namespace Libs::Graphics::Psm::Labels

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

// --- NPS5_PSM_LABEL_WAITED: a label-sized 0 that resets GPU-written data ---------------------------------------
// The word C is the count at the head of a list. Each frame the stream resets it (a 4-byte fill of 0), a kernel
// appends to the list through a pointer (count++: the renderer does not know the word as GPU-written, and the
// policy sees a value the stream never wrote), and a draw reads `count` entries. The GPU runs a frame behind the
// command processor. Returns the largest count a frame's draw found over what that frame appended (0: right).
constexpr uint64_t C = 0x1187225a00;
struct ListModel {
	Model                 m;
	std::vector<uint64_t> appended; // per recorded frame: entries its kernel appends
	explicit ListModel(Mode mode, bool waited_only): m(mode) { m.policy.SetWaitedOnly(waited_only); }
	// Records frame n: reset, kernel, draw. The kernel and the draw run when the tick completes (RunFrame).
	Action Record(uint64_t entries) {
		const auto action = m.StreamWrite(C, 0);
		appended.push_back(entries);
		m.Commit();
		return action;
	}
	// The GPU runs the oldest recorded frame: its timeline reset (if any), then its kernel, then its draw.
	uint64_t RunFrame() {
		const auto frame = m.done; // index into appended
		m.Complete();              // the frame's timeline writes land (a reset on the timeline)
		m.memory[C] += appended[frame]; // the kernel: count += entries
		const auto count = m.memory[C]; // the draw reads it
		return count > appended[frame] ? count - appended[frame] : 0;
	}
};

// The fault, deterministically: with the reset at record time the GPU, one frame behind, counts on from what the
// frame before left (its reset landed before that frame's kernel ran): the draw reads entries nothing wrote.
PSM_TEST(auto_resets_a_gpu_counter_out_of_order) {
	ListModel l(Mode::Auto, false);
	PSM_CHECK(l.Record(3) == Action::CpuNow); // frame 1 recorded, reset already in memory
	PSM_CHECK(l.Record(5) == Action::CpuNow); // frame 2 recorded before the GPU ran frame 1 (labels do not block)
	PSM_EQ(l.RunFrame(), 0u);                 // frame 1: 0 + 3
	PSM_EQ(l.RunFrame(), 3u);                 // frame 2: nothing reset the 3 -> 8 entries read, 5 written
	PSM_CHECK(l.Record(4) == Action::CpuNow); // (the bytes are taken for the game's CPU: rule 4, still record time)
	PSM_CHECK(l.m.policy.Class(C) == Writer::Cpu);
}

// With the rule: nobody waits on the word, the reset stays in the stream's order, every frame counts from 0,
// however far the command processor is ahead.
PSM_TEST(waited_only_keeps_a_gpu_counter_reset_in_order) {
	ListModel l(Mode::Auto, true);
	for (const uint64_t entries: {3u, 5u, 4u, 7u}) {
		PSM_CHECK(l.Record(entries) == Action::Timeline);
	}
	for (int frame = 0; frame < 4; frame++) {
		PSM_EQ(l.RunFrame(), 0u);
	}
	// Interleaved (one frame of lead), over many frames, with the word's class changing on the kernel's values.
	for (uint64_t n = 0; n < 64; n++) {
		PSM_CHECK(l.Record(1 + n % 9) == Action::Timeline);
		if (n % 2 == 1) {
			PSM_EQ(l.RunFrame(), 0u);
			PSM_EQ(l.RunFrame(), 0u);
		}
	}
	PSM_EQ(l.m.policy.GetStats().cpu_now_reset + l.m.policy.GetStats().cpu_now_class, 0u);
	PSM_EQ(l.m.policy.GetStats().unwaited, 33u); // the others were behind a pending timeline write (rule 3)
}

// A gate word (the CPU writes "ready", the stream waits for it and resets it) is waited on before its reset: the
// rule changes nothing for it, the CPU's value survives a GPU that is a frame behind.
PSM_TEST(waited_only_keeps_the_gate) {
	Model m(Mode::Auto);
	m.policy.SetWaitedOnly(true);
	for (int round = 0; round < 3; round++) {
		m.CpuWrite(G, 1);
		m.policy.OnWait(G); // WAIT_REG_MEM
		PSM_CHECK(m.Wait(G, 1));
		PSM_CHECK(m.StreamWrite(G, 0) == Action::CpuNow);
		m.Commit();
		m.CpuWrite(G, 1);
		m.CompleteAll();
		PSM_CHECK(m.Wait(G, 1));
	}
	PSM_EQ(m.policy.GetStats().unwaited, 0u);
	// A label reset before the stream first waits on it goes with the timeline once, then at record time.
	PSM_CHECK(m.StreamWrite(L, 0) == Action::Timeline);
	m.Commit();
	m.CompleteAll();
	m.policy.OnWait(L);
	PSM_CHECK(m.StreamWrite(L, 0) == Action::CpuNow);
	PSM_EQ(m.policy.GetStats().unwaited, 1u);
	// A word of the CPU class (rule 4) that nobody waits on: its "done" stays behind the GPU work too.
	Model d(Mode::Auto);
	d.policy.SetWaitedOnly(true);
	(void)d.StreamWrite(L, 1);
	d.Commit();
	d.CompleteAll();
	d.CpuWrite(L, 0x77);
	PSM_CHECK(d.StreamWrite(L, 1) == Action::Timeline);
	PSM_CHECK(d.policy.Class(L) == Writer::Cpu);
	// Off (the default): as before.
	Model o(Mode::Auto);
	PSM_CHECK(!o.policy.WaitedOnly());
	PSM_CHECK(o.StreamWrite(L, 0) == Action::CpuNow);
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
