#ifndef KYTY_GRAPHICS_PSM_COUNTS_H_
#define KYTY_GRAPHICS_PSM_COUNTS_H_

// psm: the numbers that end a kernel's loops, read on the CPU before each of its dispatches (a diagnostic, off). A number that
// is garbage keeps the GPU busy for seconds, and the system then says no more than that a compute job took too long.
//
//   NPS5_PSM_COUNT_LOG=<cs hash>:<count>[:<count>...][,<cs hash>:...]      a count is
//       w<i>                            word i of the program's flattened table
//       r<i>+<offset>/<stride>x<n>      n 32-bit words in guest memory: the first <offset> bytes behind the address in the table's
//                                       words i and i + 1, one every <stride> bytes
//       r<i>+<offset>/<stride>x<n>@<j>  ... of which only as many are looked at as word j says
//   NPS5_PSM_COUNT_LOG=title   the kernels of this title that have a row in TitleCounts (NPS5_TITLE_ID; none: nothing)
//   NPS5_PSM_COUNT_LIMIT=<n>   (10000) a count over it gets a line (the first 16), and the first of a kernel what is around it
//   NPS5_PSM_COUNT_CLAMP=<n>   (0: off) a dispatch with such a count may run n loop iterations a thread. It needs the kernel to have a
//                              budget for each dispatch (NPS5_PSM_SHADER_OPT bit 262144); a kernel without one is left out.
//
// Every 300 frames a line for each kernel that ran: the largest of each count, and how often it was over the limit, could not
// be read, was in memory that GPU work before it still writes (the GPU sees another number then), or was over the limit only
// when the GPU was done (written late, or the game's next use of that memory: only a 0 says something).
//
// Pure: tests/psm/psm_counts_test.cpp. psm_counts.mm is the rest.

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics::Psm::Counts {

inline constexpr uint32_t DefaultLimit = 10000;
inline constexpr uint32_t MostBytes    = 16384; // of one count's memory

struct Count {
	static constexpr uint32_t None = UINT32_MAX;

	uint32_t word   = 0; // of the table: the number, or the address's first
	bool     memory = false;
	uint32_t offset = 0, stride = 4, most = 1;
	uint32_t said = None; // the word that says how many of them there are

	bool operator==(const Count&) const = default;
	[[nodiscard]] std::string Name() const {
		char text[64];
		if (memory) {
			std::snprintf(text, sizeof(text), "r%u+%u", word, offset);
		} else {
			std::snprintf(text, sizeof(text), "w%u", word);
		}
		return text;
	}
};

struct Kernel {
	uint64_t           hash = 0;
	std::vector<Count> counts;
};

namespace Detail {
// The number at `at`, which then is behind it. False: none, or too large.
[[nodiscard]] inline bool Number(const char*& at, uint32_t& out) {
	if (*at < '0' || *at > '9') {
		return false;
	}
	char*               end   = nullptr;
	const unsigned long value = std::strtoul(at, &end, 10);
	at                        = end;
	out                       = static_cast<uint32_t>(value);
	return value < UINT32_MAX;
}
[[nodiscard]] inline bool Take(const char*& at, char c) {
	at += *at == c ? 1 : 0;
	return at[-1] == c;
}
} // namespace Detail

// One count, up to the next ':' or ',' or the end.
[[nodiscard]] inline bool ParseCount(const char*& at, Count& out) {
	const char kind = *at;
	if (kind != 'w' && kind != 'r') {
		return false;
	}
	at++;
	out        = {};
	out.memory = kind == 'r';
	if (!Detail::Number(at, out.word)) {
		return false;
	}
	if (out.memory) {
		if (!Detail::Take(at, '+') || !Detail::Number(at, out.offset) || !Detail::Take(at, '/') || !Detail::Number(at, out.stride) ||
		    !Detail::Take(at, 'x') || !Detail::Number(at, out.most) || (*at == '@' && !Detail::Number(++at, out.said))) {
			return false;
		}
		if (out.offset % 4 != 0 || out.stride % 4 != 0 || out.stride == 0 || out.most == 0 ||
		    (uint64_t {out.most} - 1) * out.stride + 4 > MostBytes) {
			return false;
		}
	}
	return *at == 0 || *at == ':' || *at == ',';
}

// rejected: kernels of the word that it does not say right (all of such a kernel is left out).
[[nodiscard]] inline std::vector<Kernel> Parse(const char* text, uint32_t& rejected) {
	std::vector<Kernel> kernels;
	rejected = 0;
	for (const char* at = text; at != nullptr && *at != 0;) {
		Kernel kernel;
		char*  end  = nullptr;
		kernel.hash = std::strtoull(at, &end, 16);
		bool good   = end == at + 16 && *end == ':';
		at          = end;
		while (good && *at == ':') {
			at++;
			Count count;
			good = ParseCount(at, count);
			kernel.counts.push_back(count);
		}
		if (good) {
			kernels.push_back(std::move(kernel));
		} else {
			rejected++;
		}
		while (*at != 0 && *at != ',') {
			at++;
		}
		at += *at == ',' ? 1 : 0;
	}
	return kernels;
}

// What ends the loops of the kernels that somebody has read, by title. All of it is off unless the word asks for it.
struct TitleCount {
	const char* id;
	const char* word;
};
inline constexpr TitleCount TitleCounts[] = {
    // One kernel with six loops, of which two have no bound of their own: one runs to word 98, one to a number in each of up to
    // 100 records. Two more kernels with a loop to either of two words. What they read is the game's: a number that is garbage
    // there is a suspect, no more, for a compute job that the system ended on an M4 (2026-12-11). NPS5_PSM_COUNT_CLAMP=1024 with
    // NPS5_PSM_BOUNDS=1 keeps a dispatch with one over NPS5_PSM_COUNT_LIMIT short, and leaves all others alone. What the right
    // numbers are is not known yet: the log alone says. (The words of the table are as the recompiler lays it out today.)
    {"PPSA34056", "41643ecf9b8c4b1a:w90:w98:r0+812/16x100@90,61477bd83d759bfb:w262:w285,6500a3cc3dd85788:w257:w290"},
};

// The word as Parse takes it. id: the title's, or null.
[[nodiscard]] inline const char* WordOf(const char* word, const char* id) {
	if (word == nullptr || std::strcmp(word, "title") != 0) {
		return word;
	}
	for (const auto& title: TitleCounts) {
		if (id != nullptr && std::strcmp(id, title.id) == 0) {
			return title.word;
		}
	}
	return nullptr;
}

struct Found {
	bool     read    = false; // it could be
	uint32_t looked  = 0;     // at how many numbers
	uint32_t largest = 0;
	uint32_t which   = 0; // of them
	uint64_t address = 0; // where that one is; 0: in the table
	uint64_t begin = 0, bytes = 0; // the memory that was read
};

// read(address, out, bytes): whether all of it is the game's memory.
template <typename Read>
[[nodiscard]] Found Look(const Count& count, std::span<const uint32_t> table, Read&& read) {
	Found      found;
	const auto word = [&](uint32_t i) { return i < table.size() ? table[i] : 0u; };
	if (!count.memory) {
		found.read    = count.word < table.size();
		found.looked  = found.read ? 1 : 0;
		found.largest = word(count.word);
		return found;
	}
	if (uint64_t {count.word} + 1 >= table.size() || (count.said != Count::None && count.said >= table.size())) {
		return found;
	}
	const uint32_t many = count.said == Count::None ? count.most : std::min(count.most, word(count.said));
	if (many == 0) {
		found.read = true;
		return found;
	}
	const uint64_t base = (word(count.word) | (uint64_t {word(count.word + 1)} << 32u)) & 0xffffffffffffull;
	found.begin         = base + count.offset;
	found.bytes         = (uint64_t {many} - 1) * count.stride + 4;
	uint32_t words[MostBytes / 4];
	if (!read(found.begin, words, found.bytes)) {
		return found;
	}
	found.read   = true;
	found.looked = many;
	for (uint32_t i = 0; i < many; i++) {
		if (const uint32_t value = words[i * (count.stride / 4)]; i == 0 || value > found.largest) {
			found.largest = value;
			found.which   = i;
		}
	}
	found.address = found.begin + uint64_t {found.which} * count.stride;
	return found;
}

struct Tally {
	uint64_t over = 0, unread = 0, pending = 0, late = 0;
	uint32_t largest = 0;

	// One look at it. Returns whether the count is over the limit.
	bool Note(const Found& found, uint32_t limit, bool gpu_writes) {
		unread += found.read ? 0 : 1;
		pending += gpu_writes ? 1 : 0;
		largest        = std::max(largest, found.largest);
		const bool bad = found.read && found.largest > limit;
		over += bad ? 1 : 0;
		return bad;
	}
};

// " | w90 at most 4 | r0+812 at most 37, over the limit 2, ..."
[[nodiscard]] inline std::string Line(const Count& count, const Tally& tally) {
	char        text[96];
	std::string out = " | " + count.Name();
	std::snprintf(text, sizeof(text), " at most %u", tally.largest);
	out += text;
	const auto add = [&](const char* what, uint64_t n) {
		if (n != 0) {
			std::snprintf(text, sizeof(text), ", %s %" PRIu64, what, n);
			out += text;
		}
	};
	add("over the limit", tally.over);
	add("not readable", tally.unread);
	add("still being written", tally.pending);
	add("over it when the GPU was done", tally.late);
	return out;
}

// The loop iterations that a thread of a dispatch may run (UINT32_MAX: no bound of ours).
[[nodiscard]] constexpr uint32_t Iterations(bool over, uint32_t clamp) {
	return over && clamp != 0 ? clamp : UINT32_MAX;
}

// The recording thread. Active: the word is set (cheap; ask it before BeforeDispatch).
[[nodiscard]] bool Active() noexcept;
// A dispatch that is about to be recorded; table: the program's flattened table. Returns Iterations.
[[nodiscard]] uint32_t BeforeDispatch(uint64_t hash, std::span<const uint32_t> table, const uint32_t groups[3]);

} // namespace Libs::Graphics::Psm::Counts

#endif // KYTY_GRAPHICS_PSM_COUNTS_H_
