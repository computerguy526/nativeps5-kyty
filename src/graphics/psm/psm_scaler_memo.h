#ifndef KYTY_GRAPHICS_PSM_SCALER_MEMO_H_
#define KYTY_GRAPHICS_PSM_SCALER_MEMO_H_

// NPS5_PSM_SCALER_PREWARM=1 (default off): the MetalFX temporal scaler is made ahead of its first frame. Making one takes
// 150-300 ms on the thread that asks (MetalFX compiles its network and allocates ~140 MiB of history), and the game's
// first upscaled picture comes in the middle of play (the level's first 3D frame): one long frame. The scaler's
// descriptor (formats, sizes, two flags) is the same from session to session, so the last one made is remembered in a
// small file (the memo) and made again by a helper thread while the game starts; the frame that needs it takes it
// from the pool. A first session, or a session whose descriptor changed (another window or render size), makes its
// scaler in the frame as before and rewrites the memo.
// This header is the memo's text and the pool's bookkeeping. Pure: tests/psm/psm_scaler_memo_test.cpp.

#include <array>
#include "keel/stall.h"
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm::ScalerMemo {

// psm_scaler.mm's key of a scaler: kind (1 temporal), colour, depth, motion, output format, input width, height, output
// width, height, auto exposure, dynamic content.
using Key = std::array<uint64_t, 11>;

constexpr const char* Magic = "psm-scaler-memo 1";

[[nodiscard]] inline bool Sane(const Key& k) {
	const auto size = [](uint64_t v) { return v >= 16 && v <= 16384; };
	const auto fmt  = [](uint64_t v) { return v >= 1 && v < 1024; };
	return k[0] == 1 && fmt(k[1]) && fmt(k[2]) && fmt(k[3]) && fmt(k[4]) && size(k[5]) && size(k[6]) && size(k[7]) &&
	       size(k[8]) && k[7] >= k[5] && k[8] >= k[6] && k[9] <= 1 && k[10] <= 1;
}

[[nodiscard]] inline std::string Format(const Key& k) {
	std::string out = std::string(Magic) + "\n";
	for (size_t i = 0; i < k.size(); i++) out += (i != 0 ? " " : "") + std::to_string(k[i]);
	return out + "\n";
}

// False for anything that is not exactly one sane temporal key (an old or cut file: no prewarm, never a wrong scaler).
[[nodiscard]] inline bool Parse(const std::string& text, Key& out) {
	std::istringstream in(text);
	std::string        magic;
	if (!std::getline(in, magic) || magic != Magic) return false;
	Key k {};
	for (auto& v: k) {
		std::string word;
		if (!(in >> word) || word.empty() || word.size() > 6) return false;
		for (const char c: word) {
			if (c < '0' || c > '9') return false;
		}
		v = std::stoull(word);
	}
	std::string rest;
	if (in >> rest) return false;
	if (!Sane(k)) return false;
	out = k;
	return true;
}

// The scaler(s) a helper thread makes ahead. One key at a time. H: what is made (a test uses an int).
template <class H>
class Pool {
public:
	// The helper is about to make `key`. False: one is already being made or waiting (not started twice).
	bool Begin(const Key& key) {
		const std::lock_guard lock(m_);
		if (state_ != State::Empty) return false;
		key_   = key;
		state_ = State::Making;
		return true;
	}
	// The helper is done; `made` empty: it failed. Returns false when nobody will take it any more (dropped: the caller
	// frees it).
	bool Finish(std::optional<H> made) {
		const std::lock_guard lock(m_);
		const bool            wanted = state_ == State::Making && made.has_value();
		if (wanted) {
			held_  = std::move(made);
			state_ = State::Ready;
		} else {
			state_ = State::Empty;
			held_.reset();
		}
		cv_.notify_all();
		return wanted;
	}
	// The frame needs `key` now. The same key: the made one (waits for the helper when it is still at it: never two of
	// the same). Another key, nothing begun, or the helper failed: empty, and what was made for the other key is let go
	// (the session's descriptor changed; its memory is not kept).
	std::optional<H> Take(const Key& key) {
		std::unique_lock lock(m_);
		if (state_ == State::Empty) return std::nullopt;
		if (key_ != key) {
			if (state_ == State::Ready) {
				held_.reset();
				state_ = State::Empty;
			} else {
				state_ = State::Unwanted; // Finish() drops it
			}
			misses_++;
			return std::nullopt;
		}
		if (state_ == State::Making) waits_++;
		Keel::Stall::Scope stall(Keel::Stall::Site::Build, 0, 6);
		cv_.wait(lock, [&] { return state_ != State::Making; });
		if (state_ != State::Ready) return std::nullopt;
		std::optional<H> out = std::move(held_);
		held_.reset();
		state_ = State::Empty;
		hits_++;
		return out;
	}
	[[nodiscard]] bool Busy() {
		const std::lock_guard lock(m_);
		return state_ != State::Empty;
	}
	[[nodiscard]] uint64_t Hits() {
		const std::lock_guard lock(m_);
		return hits_;
	}
	[[nodiscard]] uint64_t Misses() {
		const std::lock_guard lock(m_);
		return misses_;
	}
	[[nodiscard]] uint64_t Waits() {
		const std::lock_guard lock(m_);
		return waits_;
	}

private:
	enum class State { Empty, Making, Ready, Unwanted };
	std::mutex              m_;
	std::condition_variable cv_;
	State                   state_ = State::Empty;
	Key                     key_ {};
	std::optional<H>        held_;
	uint64_t                hits_ = 0, misses_ = 0, waits_ = 0;
};

// NPS5_PSM_SCALER_ALSO=<w>x<h>[,<w>x<h>...] (default off): the input sizes a game switches between while it runs
// (ASTRO's automatic 720p/540p render scale: 1280x720,960x540). A temporal scaler's key holds its input size, so the
// first frame at the other size made a scaler in the frame (50-450 ms), and the one of the size left behind was
// freed after 600 idle calls, to be made again at the next switch. With the word, once a scaler of a listed size is
// made, one of every other listed size (all else the same) is made ahead by the helper thread, and scalers of listed
// sizes are kept (one more scaler's memory, ~115-140 MiB at 2432x1368 output).
using Size = std::pair<uint32_t, uint32_t>;

// The sizes of the word, in order, without repeats; empty for no word or a word with anything wrong in it (the word
// is all or nothing: a typo never keeps scalers by half).
[[nodiscard]] inline std::vector<Size> ParseAlso(const char* text) {
	std::vector<Size> out;
	if (text == nullptr || *text == 0) return out;
	std::string word(text);
	size_t      at = 0;
	while (at <= word.size()) {
		const size_t      comma = word.find(',', at);
		const std::string item  = word.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
		const size_t      x     = item.find('x');
		if (x == std::string::npos || x == 0 || x + 1 >= item.size() || item.size() > 11) return {};
		uint32_t wh[2] = {0, 0};
		for (int part = 0; part < 2; part++) {
			const std::string digits = part == 0 ? item.substr(0, x) : item.substr(x + 1);
			for (const char c: digits) {
				if (c < '0' || c > '9') return {};
			}
			wh[part] = static_cast<uint32_t>(std::stoul(digits));
			if (wh[part] < 16 || wh[part] > 16384) return {};
		}
		const Size size {wh[0], wh[1]};
		bool       seen = false;
		for (const auto& s: out) seen = seen || s == size;
		if (!seen) out.push_back(size);
		if (comma == std::string::npos) break;
		at = comma + 1;
	}
	return out;
}

// A key's input size is one of the word's: its scaler is kept.
[[nodiscard]] inline bool Kept(const Key& key, const std::vector<Size>& also) {
	for (const auto& s: also) {
		if (key[5] == s.first && key[6] == s.second) return true;
	}
	return false;
}

// The keys to make ahead once `made` is made: the other listed sizes with everything else of `made` (none when `made`
// is not of a listed size, and none that would not be a sane key, e.g. an input wider than the output).
[[nodiscard]] inline std::vector<Key> AlsoKeys(const Key& made, const std::vector<Size>& also) {
	std::vector<Key> out;
	if (!Kept(made, also)) return out;
	for (const auto& s: also) {
		if (made[5] == s.first && made[6] == s.second) continue;
		Key k = made;
		k[5]  = s.first;
		k[6]  = s.second;
		if (Sane(k)) out.push_back(k);
	}
	return out;
}

// Writes the memo through a temporary file (a reader never sees a half-written one). False: could not.
inline bool Save(const std::string& path, const Key& key) {
	if (path.empty() || !Sane(key)) return false;
	const std::string tmp = path + ".tmp";
	FILE*             f   = std::fopen(tmp.c_str(), "w");
	if (f == nullptr) return false;
	const std::string text = Format(key);
	const bool        ok   = std::fwrite(text.data(), 1, text.size(), f) == text.size();
	if (std::fclose(f) != 0 || !ok) {
		(void)std::remove(tmp.c_str());
		return false;
	}
	return std::rename(tmp.c_str(), path.c_str()) == 0;
}

inline bool Load(const std::string& path, Key& out) {
	if (path.empty()) return false;
	FILE* f = std::fopen(path.c_str(), "r");
	if (f == nullptr) return false;
	char         buf[512];
	const size_t n = std::fread(buf, 1, sizeof(buf), f);
	std::fclose(f);
	return n < sizeof(buf) && Parse(std::string(buf, n), out);
}

} // namespace Libs::Graphics::Psm::ScalerMemo

#endif // KYTY_GRAPHICS_PSM_SCALER_MEMO_H_
