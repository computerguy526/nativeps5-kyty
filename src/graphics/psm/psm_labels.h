// psmetal: where a label write of the command stream goes (NPS5_PSM_LABELS=auto). CPU only, no Metal:
// the rule and its bookkeeping, so that synthetic streams can test every case
// (tests/psm/psm_labels_test.cpp).
//
// A "label" is a 4- or 8-byte word of guest memory that the stream writes and somebody waits for.
// Writers:  end-of-pipe packets (EVENT_WRITE_EOP / EVENT_WRITE_EOS / RELEASE_MEM)   -> OnEndOfPipe
//           WRITE_DATA and label-sized DMA_DATA fills                               -> OnStreamWrite
//           the game's CPU (found out: memory holds a value the stream never wrote)
// Waiters:  the command processor (WAIT_REG_MEM, sees pending values at record time),
//           the game's CPU (polls memory, sleeps on the word, or takes the end-of-pipe interrupt).
//
// Zero-copy guest memory sets two limits:
//   - a "done" value must not reach the game's CPU before the GPU finished the work it closes
//     (the game then reuses memory the GPU still reads): such writes stay on the GPU timeline or
//     behind their tick's completion;
//   - a write must not land AFTER a later write of the game's CPU to the same word (a reset on
//     the GPU timeline is up to two frames late): the game's value is lost and the queue that
//     waits for it never runs.
// The rule (Mode::Auto), in this order:
//   1. an end-of-pipe label of the word is still to be written at its tick's completion
//                                                  -> BehindLabel (written by the CPU after it)
//   2. the memory is written by GPU work           -> Timeline
//   3. a timeline write of the word is still pending -> Timeline (order kept)
//   4. the game's CPU also writes the word         -> CpuNow (the stream's write is its handshake)
//   5. the value is 0 (a reset)                    -> CpuNow (early is "not done yet": harmless)
//   6. otherwise                                   -> Timeline
// Mode::Split is the rule before this file: 1, 2, 3, then (reset_now only) 5, then 6.
//
// NPS5_PSM_LABEL_WAITED=1 (SetWaitedOnly, default off): rules 4 and 5 hold only for a word that a wait of the stream has
// named (OnWait: WAIT_REG_MEM). A label-sized write of 0 is not always a label's reset: a title resets a counter of
// GPU-written data that way (a 4-byte fill at the head of a list that its kernels fill through pointers, which rule 2
// does not see as GPU-written, and whose bytes rule 4 takes for the game's CPU). Written at record time, that 0 lands
// in the middle of the frame the GPU is still running: its kernels count on from 0 into a list the draws of that frame
// read, or the next frame's count starts from what the frame before left: draws read offsets that nothing wrote, a GPU
// address fault. Nobody waits on such a word; a gate or a label is waited on before the stream resets it.
//
// The table of words is bounded (SetLimit, default 262,144 words): a title that takes a fresh
// label word for every sync point (160 resets and about 1,000 end-of-pipe packets a frame, from
// command-buffer memory) would otherwise add words for the whole session. Over the limit, the
// words not seen for limit/2 packets are forgotten; a word of the Cpu class never is (forgetting
// it would put one more of its writes on the timeline).
#ifndef KYTY_GRAPHICS_PSM_PSM_LABELS_H_
#define KYTY_GRAPHICS_PSM_PSM_LABELS_H_

#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace Libs::Graphics::Psm::Labels {

enum class Mode : uint8_t { Completion, Split, Auto };

// NPS5_PSM_LABELS / NPS5_PSM_LABEL_MODE words; anything else is Completion.
inline Mode ParseMode(const char* text) {
	if (text != nullptr && std::strcmp(text, "auto") == 0) {
		return Mode::Auto;
	}
	if (text != nullptr && std::strcmp(text, "split") == 0) {
		return Mode::Split;
	}
	return Mode::Completion;
}

// The front end's KYTY_LABEL_MODE for a mode: auto runs on the split machinery.
inline const char* FrontEndWord(Mode mode) {
	return mode == Mode::Completion ? "completion" : "split";
}

// The front end's WAIT_REG_MEM names a word (the policy of the running renderer: psm_seam_sync.mm). Any thread.
void NoteWait(uint64_t address) noexcept;

enum class Action : uint8_t { CpuNow, Timeline, BehindLabel };
enum class Writer : uint8_t { Unknown, Stream, Cpu };

struct Stats {
	uint64_t cpu_now_reset = 0; // resets written at record time
	uint64_t cpu_now_class = 0; // non-zero writes at record time (word of the Cpu class)
	uint64_t timeline      = 0;
	uint64_t behind        = 0;
	uint64_t cpu_words     = 0; // words found to be written by the game's CPU too
	uint64_t late_risk     = 0; // split only: a timeline write over a word the CPU also writes
	uint64_t forgotten     = 0; // words dropped by the bound
	uint64_t unwaited      = 0; // waited-only: writes kept on the timeline because no wait had named the word
};

class Policy {
public:
	explicit Policy(Mode mode = Mode::Completion, bool reset_now = false)
	    : m_mode(mode), m_reset_now(reset_now) {}

	void Configure(Mode mode, bool reset_now) {
		std::lock_guard lock(m_mutex);
		m_mode      = mode;
		m_reset_now = reset_now;
	}
	[[nodiscard]] Mode GetMode() const { return m_mode; }
	// NPS5_PSM_LABEL_WAITED: record-time writes only for words a wait has named (see the top of the file).
	void SetWaitedOnly(bool on) {
		std::lock_guard lock(m_mutex);
		m_waited_only = on;
	}
	[[nodiscard]] bool WaitedOnly() const { return m_waited_only; }
	// A wait of the stream (WAIT_REG_MEM) reads the word: somebody waits for its values.
	void OnWait(uint64_t address) {
		std::lock_guard lock(m_mutex);
		Touch(address).waited = true;
	}
	// At most this many words are remembered (at least 2).
	void SetLimit(size_t words) {
		std::lock_guard lock(m_mutex);
		m_limit = words < 2 ? 2 : words;
	}

	// An end-of-pipe packet targets the word (its value is written at the tick's completion).
	// Such a word is never taken for a CPU-written one: its values may be clocks.
	void OnEndOfPipe(uint64_t address, uint32_t size, uint64_t value) {
		std::lock_guard lock(m_mutex);
		auto&           word = Touch(address);
		word.end_of_pipe     = true;
		Remember(word, Masked(value, size));
		if (word.writer == Writer::Unknown) {
			word.writer = Writer::Stream;
		}
	}

	// A WRITE_DATA / DMA fill of `size` (4 or 8) bytes with `value`. `memory`: the word's bytes
	// now (only looked at when nothing is pending and the memory is not GPU-written).
	// eop_pending: rule 1; gpu_written: rule 2; timeline_pending: rule 3.
	// *new_cpu_word (optional): this call found the word to be CPU-written.
	Action OnStreamWrite(uint64_t address, uint32_t size, uint64_t value, uint64_t memory,
	                     bool eop_pending, bool gpu_written, bool timeline_pending,
	                     bool* new_cpu_word = nullptr) {
		std::lock_guard lock(m_mutex);
		auto&           word = Touch(address);
		value                = Masked(value, size);
		memory               = Masked(memory, size);
		if (new_cpu_word != nullptr) {
			*new_cpu_word = false;
		}
		// The game's CPU wrote the word: nothing of ours is on its way, every value the stream
		// ever wrote is known, and memory holds another one.
		if (!eop_pending && !gpu_written && !timeline_pending && !word.end_of_pipe &&
		    !word.varying && word.count != 0 && word.writer != Writer::Cpu &&
		    !Known(word, memory)) {
			word.writer = Writer::Cpu;
			m_stats.cpu_words++;
			if (new_cpu_word != nullptr) {
				*new_cpu_word = true;
			}
		}
		if (word.writer == Writer::Unknown) {
			word.writer = Writer::Stream;
		}
		Remember(word, value);
		Action action = Action::Timeline;
		if (eop_pending) {
			action = Action::BehindLabel;
		} else if (gpu_written || timeline_pending) {
			action = Action::Timeline;
		} else if (m_mode == Mode::Auto && word.writer == Writer::Cpu) {
			action = Action::CpuNow;
		} else if (value == 0 && (m_mode == Mode::Auto || m_reset_now)) {
			action = Action::CpuNow;
		}
		if (action == Action::CpuNow && m_waited_only && !word.waited) {
			action = Action::Timeline; // not a label anybody waits on: in the stream's order, behind the GPU work before it
			m_stats.unwaited++;
		}
		switch (action) {
			case Action::CpuNow: (value == 0 ? m_stats.cpu_now_reset : m_stats.cpu_now_class)++; break;
			case Action::BehindLabel: m_stats.behind++; break;
			case Action::Timeline:
				m_stats.timeline++;
				if (word.writer == Writer::Cpu) {
					m_stats.late_risk++;
				}
				break;
		}
		return action;
	}

	[[nodiscard]] Writer Class(uint64_t address) {
		std::lock_guard lock(m_mutex);
		const auto      it = m_words.find(address);
		return it == m_words.end() ? Writer::Unknown : it->second.writer;
	}
	[[nodiscard]] Stats GetStats() {
		std::lock_guard lock(m_mutex);
		return m_stats;
	}
	[[nodiscard]] size_t Words() {
		std::lock_guard lock(m_mutex);
		return m_words.size();
	}

private:
	struct Word {
		std::array<uint64_t, 4> values {}; // what the stream wrote to it
		uint8_t                 count       = 0;
		bool                    varying     = false; // more than 4 values: not told apart any more
		bool                    end_of_pipe = false;
		bool                    waited      = false; // OnWait
		Writer                  writer      = Writer::Unknown;
		uint64_t                seen        = 0; // m_clock of the last packet on it
	};
	// The word of a packet (m_mutex held). Makes room first, so the reference stays valid.
	Word& Touch(uint64_t address) {
		m_clock++;
		if (m_words.size() >= m_limit && m_words.find(address) == m_words.end()) {
			const auto keep = m_limit / 2u;
			for (auto it = m_words.begin(); it != m_words.end();) {
				if (it->second.writer != Writer::Cpu && m_clock - it->second.seen > keep) {
					it = m_words.erase(it);
					m_stats.forgotten++;
				} else {
					++it;
				}
			}
		}
		auto& word = m_words[address];
		word.seen  = m_clock;
		return word;
	}
	static uint64_t Masked(uint64_t value, uint32_t size) {
		return size >= 8u ? value : (value & ((uint64_t {1} << (size * 8u)) - 1u));
	}
	static bool Known(const Word& word, uint64_t value) {
		for (uint8_t i = 0; i < word.count; i++) {
			if (word.values[i] == value) {
				return true;
			}
		}
		return false;
	}
	static void Remember(Word& word, uint64_t value) {
		if (word.varying || Known(word, value)) {
			return;
		}
		if (word.count == word.values.size()) {
			word.varying = true;
			return;
		}
		word.values[word.count++] = value;
	}

	std::mutex                         m_mutex;
	Mode                               m_mode;
	bool                               m_reset_now;
	bool                               m_waited_only = false;
	std::unordered_map<uint64_t, Word> m_words;
	Stats                              m_stats;
	size_t                             m_limit = size_t {1} << 18u;
	uint64_t                           m_clock = 0;
};

} // namespace Libs::Graphics::Psm::Labels

#endif
