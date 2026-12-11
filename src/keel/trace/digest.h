// SPDX-License-Identifier: GPL-2.0-only
// Render-trace digest (workstream keelcap): one 64-bit hash per frame over the call stream at
// keel/render.h, and on request the first differing call between two runs.
//
// Two kinds of input, because threads differ between runs:
//  * Ordered: calls made by ONE recording thread in program order (draws, dispatches, GPU-timeline
//    memory ops, end-of-pipe, flips). Their order is part of the hash.
//  * Unordered: calls that arrive from guest threads in any order (map / unmap / protection
//    notifications). Their per-frame multiset is hashed (commutative sum), order is not.
// The hash does not depend on the thread count, the host, or pointer values the caller leaves out.
#pragma once

#include "keel/cap/capFormat.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <mutex>
#include <string>
#include <vector>

namespace Keel::Trace {

struct Difference {
	bool     equal = true;
	uint64_t frame = 0;       // first differing frame (0-based), or the shorter run's length
	int64_t  call  = -1;      // first differing ordered call in that frame, -1 when not known
	std::string why;
};

class Digest {
public:
	explicit Digest(bool keep_calls = false) : keep_calls_(keep_calls) {}

	void Ordered(uint32_t tag, std::initializer_list<uint64_t> values) {
		const uint64_t h = CallHash(tag, values.begin(), values.size());
		std::lock_guard lock(mu_);
		chain_ = Cap::Hash64(&h, sizeof(h), chain_ + 1);
		++ordered_;
		if (keep_calls_) {
			calls_cur_.push_back(h);
		}
	}
	void OrderedBytes(uint32_t tag, const void* p, size_t n) {
		const uint64_t h = Cap::Hash64(p, n, tag);
		Ordered(tag, {h, static_cast<uint64_t>(n)});
	}
	void Unordered(uint32_t tag, std::initializer_list<uint64_t> values) {
		const uint64_t h = CallHash(tag, values.begin(), values.size());
		std::lock_guard lock(mu_);
		sum_ += h;
		++unordered_;
	}

	// Closes the frame; returns its hash.
	uint64_t EndFrame() {
		std::lock_guard lock(mu_);
		const uint64_t parts[4] = {chain_, sum_, ordered_, unordered_};
		const uint64_t h = Cap::Hash64(parts, sizeof(parts), frames_.size());
		frames_.push_back(h);
		if (keep_calls_) {
			calls_.push_back(std::move(calls_cur_));
			calls_cur_.clear();
		}
		chain_ = sum_ = ordered_ = unordered_ = 0;
		return h;
	}

	const std::vector<uint64_t>& Frames() const { return frames_; }
	// ordered call hashes of a closed frame (empty unless keep_calls)
	const std::vector<uint64_t>& Calls(size_t frame) const {
		static const std::vector<uint64_t> none;
		return frame < calls_.size() ? calls_[frame] : none;
	}

	static Difference Compare(const Digest& a, const Digest& b) {
		Difference d;
		const size_t n = std::min(a.frames_.size(), b.frames_.size());
		for (size_t i = 0; i < n; ++i) {
			if (a.frames_[i] != b.frames_[i]) {
				d.equal = false;
				d.frame = i;
				d.why   = "frame hash differs";
				const auto& x = a.Calls(i);
				const auto& y = b.Calls(i);
				if (!x.empty() || !y.empty()) {
					size_t k = 0;
					while (k < x.size() && k < y.size() && x[k] == y[k]) {
						++k;
					}
					if (k < x.size() || k < y.size()) {
						d.call = static_cast<int64_t>(k);
						d.why  = "ordered call " + std::to_string(k) + " differs";
					} else {
						d.why = "same ordered calls: the unordered (memory) calls differ";
					}
				}
				return d;
			}
		}
		if (a.frames_.size() != b.frames_.size()) {
			d.equal = false;
			d.frame = n;
			d.why   = "different frame counts";
		}
		return d;
	}

	// "keel-digest v1\n<frame> <16 hex digits>\n..."
	std::string ToText() const {
		std::string s = "keel-digest v1\n";
		char        t[48];
		for (size_t i = 0; i < frames_.size(); ++i) {
			std::snprintf(t, sizeof(t), "%zu %016llx\n", i,
			              static_cast<unsigned long long>(frames_[i]));
			s += t;
		}
		return s;
	}
	static bool FromText(const std::string& s, std::vector<uint64_t>* out) {
		out->clear();
		size_t pos = s.find('\n');
		if (s.compare(0, 15, "keel-digest v1\n") != 0 || pos == std::string::npos) {
			return false;
		}
		++pos;
		while (pos < s.size()) {
			const size_t nl = s.find('\n', pos);
			if (nl == std::string::npos) {
				return false;
			}
			unsigned long long idx = 0, h = 0;
			if (std::sscanf(s.c_str() + pos, "%llu %llx", &idx, &h) != 2 || idx != out->size()) {
				return false;
			}
			out->push_back(h);
			pos = nl + 1;
		}
		return true;
	}

private:
	static uint64_t CallHash(uint32_t tag, const uint64_t* v, size_t n) {
		return Cap::Hash64(v, n * sizeof(uint64_t), tag);
	}
	bool                           keep_calls_;
	std::mutex                     mu_;
	uint64_t                       chain_ = 0, sum_ = 0, ordered_ = 0, unordered_ = 0;
	std::vector<uint64_t>          frames_;
	std::vector<uint64_t>          calls_cur_;
	std::vector<std::vector<uint64_t>> calls_;
};

} // namespace Keel::Trace
