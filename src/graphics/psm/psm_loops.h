#ifndef KYTY_GRAPHICS_PSM_LOOPS_H_
#define KYTY_GRAPHICS_PSM_LOOPS_H_

// psm: whether the bounds on kernels' loops ever touch real work (NPS5_PSM_LOOP_COUNT=1, a diagnostic, off).
//
// The bounds (psm_spirv.h: NPS5_PSM_BOUNDS) end a loop that would keep the GPU busy for seconds. A thread that never ran out of
// its loop budget computed what it would have without any bound, so a run in which no thread ran out is the proof that the
// bounds changed nothing in it. "loop_budget_cut" in the totals line is no such number: it counts dispatches that were GIVEN less.
//
// Threads are the GPU's: one of them runs two lanes of a 64-lane program (but see NPS5_PSM_CS_ONE_LANE), and runs out when either
// lane does. So the number is not how many results changed; none is still none.
//
// With the word every kernel with loops says at each thread's end whether the budget was used up, and the most iterations any
// thread used (one load a thread, and a store only where there is something new: a kernel's text is another one with it, so the
// first start builds all of them). psm_device.mm's totals then come with
//
//   [psm] loops: ran out: threads 0, swaps 0, in 0 of 57 kernels | most work of a dispatch 2^37.2 (bound 2^43)
//   [psm] loops:   cs 0123456789abcdef ran out: threads 4096, swaps 0; most 2626 iterations (the least bound 2626) of 8041 words in 262144 threads
//
// "Most work" is (largest dispatch's threads) x (most iterations of any thread) x (words of the largest loop): the bound on a
// dispatch (NPS5_PSM_DISPATCH_WORK) has to stay above it. Not known for a kernel without a bound (NPS5_PSM_BOUNDS=0), and less
// than it is for one whose group counts only the GPU knows ("sizes unknown").
//
// Pure: tests/psm/psm_loops_test.cpp. The counting is psm_spirv.cpp's (MslLoopCount) and psm_compute.mm's.

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics::Psm::Loops {

// What the GPU keeps for a kernel: psm_loop_hits in its text.
struct Slot {
	uint32_t threads = 0; // that ran out of their loop budget
	uint32_t swaps   = 0; // compare-and-swaps that ran out of retries
	uint32_t most    = 0; // iterations of one thread
	uint32_t pages   = 0; // NPS5_PSM_PAGE_GROUPS=verify: bit 31 = a grouped page look-up differed; below: threads that compared
};
inline constexpr uint32_t PagesMismatch = 0x80000000u;
static_assert(sizeof(Slot) == 16);
inline constexpr uint32_t MaxKernels = 4096; // further ones share the first slot

// What the recording thread knows of it.
struct Kernel {
	uint64_t hash    = 0;
	uint32_t words   = 0;          // of its largest loop; 0: not known
	uint32_t least   = UINT32_MAX; // the smallest bound a dispatch of it was given
	uint64_t threads = 0;          // of its largest dispatch
	bool     unknown = false;      // it had dispatches that only the GPU knows the size of

	void Note(uint64_t dispatch_threads, uint32_t bound) {
		threads = std::max(threads, dispatch_threads);
		least   = std::min(least, bound);
	}
};

// log2 of the work of a dispatch at most; < 0: not known or none.
[[nodiscard]] inline double Work(const Kernel& kernel, const Slot& slot) {
	if (kernel.words == 0 || kernel.threads == 0 || slot.most == 0) {
		return -1.0;
	}
	return std::log2(static_cast<double>(kernel.words)) + std::log2(static_cast<double>(kernel.threads)) +
	       std::log2(static_cast<double>(slot.most));
}

[[nodiscard]] inline std::string Line(const Kernel& kernel, const Slot& slot) {
	char        text[160];
	std::string out;
	std::snprintf(text, sizeof(text), "  cs %016" PRIx64, kernel.hash);
	out = kernel.hash != 0 ? text : "  (kernels without a place of their own)";
	if (slot.threads != 0 || slot.swaps != 0) {
		std::snprintf(text, sizeof(text), " RAN OUT: threads %u, swaps %u;", slot.threads, slot.swaps);
		out += text;
	}
	std::snprintf(text, sizeof(text), " most %u iterations", slot.most);
	out += text;
	if (kernel.least != UINT32_MAX) {
		std::snprintf(text, sizeof(text), " (the least bound %u)", kernel.least);
		out += text;
	}
	if (kernel.words != 0) {
		std::snprintf(text, sizeof(text), " of %u words", kernel.words);
		out += text;
	}
	if (kernel.threads != 0) {
		std::snprintf(text, sizeof(text), " in %" PRIu64 " threads", kernel.threads);
		out += text;
	}
	if (const double work = Work(kernel, slot); work >= 0.0) {
		std::snprintf(text, sizeof(text), " = 2^%.1f", work);
		out += text;
	}
	if (slot.pages != 0) {
		std::snprintf(text, sizeof(text), "; pages compared by %u threads%s", slot.pages & ~PagesMismatch,
		              (slot.pages & PagesMismatch) != 0 ? ", PAGE MISMATCH" : "");
		out += text;
	}
	return out + (kernel.unknown ? " (some sizes unknown)" : "");
}

// The lines of a report: the sum, then at most `most_lines` kernels: those that ran out, and those with the most work.
// kernels[i] has slots[i].
// page_verify (NPS5_PSM_PAGE_GROUPS=verify): the first line also says what the grouped page look-ups compared: PASS (some
// threads compared, no difference), FAIL (a difference), VACUOUS (nothing compared). Kernels with a difference come first.
[[nodiscard]] inline std::vector<std::string> Report(std::span<const Kernel> kernels, std::span<const Slot> slots, double bound,
                                                     size_t most_lines, bool page_verify = false) {
	struct Entry {
		size_t index;
		bool   out;
		double work;
	};
	std::vector<Entry> entries;
	uint64_t           threads = 0, swaps = 0;
	size_t             out = 0, unknown = 0;
	double             work = -1.0;
	for (size_t i = 0; i < std::min(kernels.size(), slots.size()); i++) {
		const auto& slot = slots[i];
		if (kernels[i].threads == 0 && !kernels[i].unknown) {
			continue; // (never ran)
		}
		if (kernels[i].words == 0 && slot.most == 0) {
			continue; // (no loop, as far as is known)
		}
		const bool ran_out = slot.threads != 0 || slot.swaps != 0 || (slot.pages & PagesMismatch) != 0;
		entries.push_back({i, ran_out, Work(kernels[i], slot)});
		threads += slot.threads;
		swaps += slot.swaps;
		out += ran_out ? 1 : 0;
		unknown += kernels[i].unknown ? 1 : 0;
		work = std::max(work, entries.back().work);
	}
	std::vector<std::string> lines;
	char                     text[200];
	std::snprintf(text, sizeof(text), "ran out: threads %" PRIu64 ", swaps %" PRIu64 ", in %zu of %zu kernels", threads, swaps, out, entries.size());
	lines.emplace_back(text);
	if (work >= 0.0) {
		std::snprintf(text, sizeof(text), " | most work of a dispatch 2^%.1f (bound 2^%.1f)", work, bound);
		lines.back() += text;
	}
	if (unknown != 0) {
		std::snprintf(text, sizeof(text), ", %zu kernels with sizes unknown", unknown);
		lines.back() += text;
	}
	if (page_verify) {
		uint64_t compared = 0;
		size_t   kernels_compared = 0, mismatched = 0;
		for (size_t i = 0; i < slots.size(); i++) { // (all slots: a kernel without a loop bound has none)
			compared += slots[i].pages & ~PagesMismatch;
			kernels_compared += (slots[i].pages & ~PagesMismatch) != 0 ? 1 : 0;
			mismatched += (slots[i].pages & PagesMismatch) != 0 ? 1 : 0;
		}
		std::snprintf(text, sizeof(text), " | page groups verify: %" PRIu64 " threads in %zu kernels compared, %zu mismatched -> %s", compared,
		              kernels_compared, mismatched, mismatched != 0 ? "FAIL" : compared != 0 ? "PASS" : "VACUOUS");
		lines.back() += text;
	}
	std::ranges::sort(entries, [](const Entry& a, const Entry& b) { return a.out != b.out ? a.out : a.work > b.work; });
	for (size_t i = 0; i < std::min(entries.size(), most_lines); i++) {
		lines.push_back(Line(kernels[entries[i].index], slots[entries[i].index]));
	}
	return lines;
}

} // namespace Libs::Graphics::Psm::Loops

#endif // KYTY_GRAPHICS_PSM_LOOPS_H_
