// Label placement (psm_labels.h) on the stream shape of a title that takes a fresh label word for
// every sync point: reset (WRITE_DATA 0), end-of-pipe "done" (1), WAIT_REG_MEM on the same word,
// 160 times a frame, the words coming from command-buffer memory that is reused some frames later.
// CPU only, made-up addresses. Shape measured in work/research/astrowait-2026-12-10.md.

#include "graphics/psm/psm_labels.h"
#include "psm_test.h"

#include <algorithm>
#include <map>
#include <vector>

using namespace Libs::Graphics::Psm::Labels;

namespace {

// Record time, GPU timeline, tick completion; the command processor sees pending values first.
struct Model {
	explicit Model(Mode mode): policy(mode) {}
	struct Write {
		uint64_t tick;
		uint64_t address;
		uint64_t value;
		bool     completion;
	};
	Policy                       policy;
	std::map<uint64_t, uint64_t> memory;
	std::vector<Write>           pending;
	uint64_t                     open    = 1;
	uint64_t                     done    = 0;
	uint64_t                     commits = 0;

	bool Pending(uint64_t address, bool completion) const {
		return std::any_of(pending.begin(), pending.end(), [&](const Write& w) {
			return w.address == address && w.completion == completion;
		});
	}
	void EndOfPipe(uint64_t address, uint64_t value) {
		policy.OnEndOfPipe(address, 4, value);
		pending.push_back({open, address, value, true});
	}
	Action Reset(uint64_t address) {
		const auto action = policy.OnStreamWrite(address, 4, 0, memory[address],
		                                         Pending(address, true), false,
		                                         Pending(address, false));
		switch (action) {
			case Action::CpuNow: memory[address] = 0; break;
			case Action::Timeline: pending.push_back({open, address, 0, false}); break;
			case Action::BehindLabel: pending.push_back({open, address, 0, true}); break;
		}
		return action;
	}
	bool Wait(uint64_t address, uint64_t ref) const {
		const auto it    = memory.find(address);
		uint64_t   value = it == memory.end() ? 0 : it->second;
		for (const auto& w: pending) {
			if (w.address == address) {
				value = w.value;
			}
		}
		return value == ref;
	}
	void Commit() {
		open++;
		commits++;
	}
	void Complete() {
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
};

constexpr uint64_t Area   = 0x502000000; // made-up command-buffer area
constexpr uint32_t Points = 160;         // sync points a frame

uint64_t Word(uint64_t frame, uint32_t point, uint64_t ring) {
	return Area + (frame % ring) * 0x700000u + point * 0x240u;
}

// One frame: 160 x (reset, end-of-pipe 1, wait == 1). Returns how many waits did not pass at
// record time (each would stop the queue and cost a commit).
uint32_t Frame(Model& m, uint64_t frame, uint64_t ring, Stats* before = nullptr) {
	if (before != nullptr) {
		*before = m.policy.GetStats();
	}
	uint32_t stopped = 0;
	for (uint32_t i = 0; i < Points; i++) {
		const auto word = Word(frame, i, ring);
		(void)m.Reset(word);
		if (m.Wait(word, 1)) {
			stopped |= 0x80000000u; // a wait passed on a value left by an earlier use of the word
		}
		m.EndOfPipe(word, 1);
		if (!m.Wait(word, 1)) {
			stopped++;
		}
	}
	m.Commit(); // the flip
	return stopped;
}

} // namespace

// Fresh words every frame, the GPU two frames behind: every reset is a record-time write, every
// wait passes at record time, one commit a frame, no word is taken for a CPU-written one.
PSM_TEST(fresh_label_words_never_stop_the_queue) {
	Model m(Mode::Auto);
	for (uint64_t frame = 0; frame < 64; frame++) {
		PSM_CHECK(Frame(m, frame, 1u << 20u) == 0);
		if (frame >= 2) {
			m.Complete();
		}
	}
	const auto stats = m.policy.GetStats();
	PSM_CHECK(stats.cpu_now_reset == 64u * Points);
	PSM_CHECK(stats.timeline == 0 && stats.behind == 0 && stats.cpu_words == 0);
	PSM_CHECK(m.commits == 64);
}

// The words come back after 2 frames while the GPU is 3 frames behind: the old "done" value is
// still to be written. The reset goes behind it (never before it, never lost), the wait cannot
// pass on the old value, and memory ends with the last "done".
PSM_TEST(a_reused_word_with_its_old_label_pending_keeps_the_order) {
	Model m(Mode::Auto);
	for (uint64_t frame = 0; frame < 32; frame++) {
		Stats before;
		PSM_CHECK(Frame(m, frame, 2, &before) == 0);
		const auto after = m.policy.GetStats();
		if (frame >= 2) {
			PSM_CHECK(after.behind - before.behind == Points);
		}
		if (frame >= 3) {
			m.Complete();
		}
	}
	while (m.done + 1 < m.open) {
		m.Complete();
	}
	PSM_CHECK(m.pending.empty());
	PSM_CHECK(m.memory[Word(0, 0, 2)] == 1 && m.memory[Word(1, Points - 1, 2)] == 1);
	PSM_CHECK(m.policy.GetStats().timeline == 0 && m.policy.GetStats().cpu_words == 0);
}

// The game's CPU reuses the command-buffer memory between two uses of a word as a label (it
// holds command bytes the stream never wrote): an end-of-pipe word is not taken for a CPU word.
PSM_TEST(command_bytes_over_an_old_label_word_do_not_change_its_class) {
	Model m(Mode::Auto);
	PSM_CHECK(Frame(m, 0, 1) == 0);
	m.Complete();
	for (uint32_t i = 0; i < Points; i++) {
		m.memory[Word(0, i, 1)] = 0xc0de0000u + i; // the game builds the next buffer there
	}
	PSM_CHECK(Frame(m, 1, 1) == 0);
	PSM_CHECK(m.policy.GetStats().cpu_words == 0);
	PSM_CHECK(m.policy.Class(Word(0, 7, 1)) == Writer::Stream);
}

// The table is bounded: a session's worth of fresh words stays under the limit, and the stream
// keeps its behaviour.
PSM_TEST(the_word_table_is_bounded) {
	Model m(Mode::Auto);
	m.policy.SetLimit(4096);
	for (uint64_t frame = 0; frame < 400; frame++) {
		PSM_CHECK(Frame(m, frame, 1u << 20u) == 0);
		m.Complete();
		PSM_CHECK(m.policy.Words() <= 4096);
	}
	const auto stats = m.policy.GetStats();
	PSM_CHECK(stats.forgotten >= 400u * Points - 4096u);
	PSM_CHECK(stats.cpu_now_reset == 400u * Points && stats.cpu_words == 0);
}

// A forgotten word comes back as first sight: no known values, so memory that holds something
// else does not make it a CPU word, and its reset still goes at record time.
PSM_TEST(a_forgotten_word_is_first_sight_again) {
	Policy p(Mode::Auto);
	p.SetLimit(8);
	const uint64_t old = Area;
	PSM_CHECK(p.OnStreamWrite(old, 4, 0, 0, false, false, false) == Action::CpuNow);
	p.OnEndOfPipe(old, 4, 1);
	for (uint64_t i = 1; i <= 64; i++) {
		(void)p.OnStreamWrite(Area + i * 8u, 4, 0, 0, false, false, false);
	}
	PSM_CHECK(p.Class(old) == Writer::Unknown); // forgotten
	bool found = true;
	PSM_CHECK(p.OnStreamWrite(old, 4, 0, 0x1234, false, false, false, &found) == Action::CpuNow);
	PSM_CHECK(!found && p.Class(old) == Writer::Stream);
	// Behind a pending end-of-pipe label it still goes behind it.
	PSM_CHECK(p.OnStreamWrite(old, 4, 0, 0x1234, true, false, false) == Action::BehindLabel);
}

// A word of the CPU class is never forgotten (one more of its writes would go to the timeline).
PSM_TEST(a_cpu_word_survives_the_bound) {
	Policy p(Mode::Auto);
	p.SetLimit(8);
	const uint64_t gate = Area + 0x100000u;
	(void)p.OnStreamWrite(gate, 4, 0, 0, false, false, false);
	bool found = false;
	(void)p.OnStreamWrite(gate, 4, 0, 5, false, false, false, &found); // the game wrote 5
	PSM_CHECK(found && p.Class(gate) == Writer::Cpu);
	for (uint64_t i = 1; i <= 256; i++) {
		(void)p.OnStreamWrite(Area + i * 8u, 4, 0, 0, false, false, false);
	}
	PSM_CHECK(p.Class(gate) == Writer::Cpu);
	PSM_CHECK(p.OnStreamWrite(gate, 4, 9, 5, false, false, false) == Action::CpuNow);
	PSM_CHECK(p.Words() <= 9);
}

// What the completion mode pays on the same stream: every wait stops (the model's wait reads
// memory only), one commit each. The number the split modes remove.
PSM_TEST(completion_mode_stops_at_every_wait) {
	std::map<uint64_t, uint64_t> memory;
	uint32_t                     commits = 0;
	for (uint32_t i = 0; i < Points; i++) {
		const auto word = Word(0, i, 1);
		memory[word]    = 0;      // reset, by the CPU
		if (memory[word] != 1) {  // the label is written only when its tick completed
			commits++;
			memory[word] = 1;
		}
	}
	PSM_CHECK(commits == Points);
}

PSM_TEST_MAIN()
