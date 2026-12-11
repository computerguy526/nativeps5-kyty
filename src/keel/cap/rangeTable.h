// SPDX-License-Identifier: GPL-2.0-only
// The registered guest ranges as the KytyGpuApi describes them (hybrid/kytyGpuApi.h): register_memory
// replaces overlapping ranges, unregister_memory cuts any part out, and a cut range's remainders
// lose their alias (the host may free it). Used by the recorder and the replayer.
#pragma once

#include <cstdint>
#include <map>
#include <vector>

namespace Keel::Cap {

class RangeTable {
public:
	struct R {
		uint64_t       size  = 0;
		uint32_t       flags = 0;
		const uint8_t* alias = nullptr;
	};

	void Register(uint64_t base, uint64_t size, uint32_t flags, const void* alias) {
		Cut(base, size);
		if (size != 0) {
			m_[base] = {size, flags, static_cast<const uint8_t*>(alias)};
		}
	}
	void Cut(uint64_t base, uint64_t size) {
		const uint64_t end = base + size;
		std::vector<std::pair<uint64_t, R>> add;
		for (auto it = m_.begin(); it != m_.end();) {
			const uint64_t b = it->first, e = it->first + it->second.size;
			if (e <= base || b >= end) {
				++it;
				continue;
			}
			if (b < base) {
				add.push_back({b, {base - b, it->second.flags, nullptr}});
			}
			if (e > end) {
				add.push_back({end, {e - end, it->second.flags, nullptr}});
			}
			it = m_.erase(it);
		}
		for (auto& a : add) {
			m_[a.first] = a.second;
		}
	}
	void SetFlags(uint64_t base, uint64_t size, uint32_t flags) {
		const uint64_t end = base + size;
		for (auto& [b, r] : m_) {
			if (b < end && b + r.size > base) {
				r.flags = flags; // whole range: the protection API names registered pieces
			}
		}
	}
	// The range holding `addr`: its base, or false.
	bool Find(uint64_t addr, uint64_t* base, const R** r) const {
		auto it = m_.upper_bound(addr);
		if (it == m_.begin()) {
			return false;
		}
		--it;
		if (addr - it->first >= it->second.size) {
			return false;
		}
		*base = it->first;
		*r    = &it->second;
		return true;
	}
	const std::map<uint64_t, R>& All() const { return m_; }
	size_t                       Count() const { return m_.size(); }

private:
	std::map<uint64_t, R> m_;
};

} // namespace Keel::Cap
