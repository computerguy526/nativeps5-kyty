#ifndef EMULATOR_SRC_COMMON_GUESTWORDS_H_
#define EMULATOR_SRC_COMMON_GUESTWORDS_H_

// nps5: KYTY_GUEST_WORDS=<guest address>=<old>:<new>[,...] (off; a title-profile word). 32-bit words of the title's
// own data that are replaced once, before the title's renderer starts (the first VideoOutOpen), for example a row of a
// dynamic-resolution level table (PPSA03671: its lowest level 1664x936 -> 1280x720, so the game's own controller,
// which sits on that level on this GPU, draws at 720p). Numbers in C notation (0x.. or decimal).
// All or nothing: every word must hold <old> (or already <new>) before any is written; one that holds something
// else (another build of the game, a wrong address) stops the whole list, and the game runs untouched.
// No guest memory in here: the caller gives the word lookup (common/guestAddress.h Guest::Ptr in the renderer).

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace GuestWords {

struct Word {
	uint64_t address   = 0;
	uint32_t old_value = 0;
	uint32_t new_value = 0;
};

namespace Detail {
inline bool Number(const char*& p, uint64_t max, uint64_t& out) {
	if (*p < '0' || *p > '9') {
		return false;
	}
	char* end = nullptr;
	errno     = 0;
	out       = std::strtoull(p, &end, 0);
	if (end == p || errno != 0 || out > max) {
		return false;
	}
	p = end;
	return true;
}
} // namespace Detail

// False (and `out` empty): unset, empty or not this form; one bad item rejects the whole list.
[[nodiscard]] inline bool Parse(const char* text, std::vector<Word>& out) {
	out.clear();
	if (text == nullptr || *text == '\0') {
		return false;
	}
	for (const char* p = text;;) {
		Word     w;
		uint64_t a = 0, o = 0, n = 0;
		if (!Detail::Number(p, UINT64_MAX, a) || a == 0 || *p++ != '=' || !Detail::Number(p, UINT32_MAX, o) ||
		    *p++ != ':' || !Detail::Number(p, UINT32_MAX, n) || (a & 3u) != 0) {
			out.clear();
			return false;
		}
		w.address   = a;
		w.old_value = static_cast<uint32_t>(o);
		w.new_value = static_cast<uint32_t>(n);
		out.push_back(w);
		if (*p == '\0') {
			return true;
		}
		if (*p++ != ',') {
			out.clear();
			return false;
		}
	}
}

struct Outcome {
	int         written = 0, already = 0;
	bool        refused = false;
	Word        bad;           // the word that stopped the list
	uint32_t    bad_found = 0; // what it held
};

// lookup(address) -> uint32_t* (nullptr: not mapped, refuses the list).
template <typename Lookup>
[[nodiscard]] Outcome Apply(const std::vector<Word>& words, Lookup lookup) {
	Outcome r;
	for (const auto& w: words) {
		const uint32_t* p = lookup(w.address);
		if (p == nullptr || (*p != w.old_value && *p != w.new_value)) {
			r.refused   = true;
			r.bad       = w;
			r.bad_found = p != nullptr ? *p : 0;
			return r;
		}
	}
	for (const auto& w: words) {
		uint32_t* p = lookup(w.address);
		if (*p == w.new_value) {
			r.already++;
		} else {
			*p = w.new_value;
			r.written++;
		}
	}
	return r;
}

} // namespace GuestWords

#endif // EMULATOR_SRC_COMMON_GUESTWORDS_H_
