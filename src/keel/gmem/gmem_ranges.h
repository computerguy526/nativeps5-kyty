// SPDX-License-Identifier: GPL-2.0-only
// keel/gmem range table logic (pure: no locks, no globals), the same semantics as Kyty's Common::HostedRanges
// (kernel/hostedRanges.h): register replaces what overlaps, a cut keeps the outer parts of a range WITHOUT their alias,
// and a protection change only changes the flags of a piece it names exactly (the runtime's table does the same,
// nps5_kyty.c hook_protect). Tests: tests/keel/KeelGmemRangesTests.cpp.
#pragma once

#include "keel/gmem.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace Keel::Gmem {

struct Piece {
	uint64_t       size      = 0;
	uint32_t       flags     = 0;
	uint32_t       gen       = 0;
	const uint8_t* alias     = nullptr; // view of the range's first byte
	uint64_t       arena_off = KEEL_GMEM_NO_ARENA;
};

using Pieces = std::vector<std::pair<uint64_t, uint64_t>>; // (guest address, bytes)

class Table {
public:
	using Map = std::map<uint64_t, Piece>;

	// Takes [base, base+size) out; `removed` gets the parts that were registered inside it.
	void Cut(uint64_t base, uint64_t size, Pieces* removed, uint32_t gen) {
		const uint64_t end = base + size;
		auto           it  = m_.upper_bound(base);
		if (it != m_.begin()) {
			--it;
		}
		while (it != m_.end() && it->first < end) {
			const uint64_t start = it->first;
			const Piece    p     = it->second;
			const uint64_t stop  = start + p.size;
			if (stop <= base) {
				++it;
				continue;
			}
			it = m_.erase(it);
			if (start < base) {
				m_[start] = {base - start, p.flags, gen, nullptr, KEEL_GMEM_NO_ARENA};
			}
			if (stop > end) {
				m_[end] = {stop - end, p.flags, gen, nullptr, KEEL_GMEM_NO_ARENA};
			}
			if (removed != nullptr) {
				removed->emplace_back(std::max(start, base), std::min(stop, end) - std::max(start, base));
			}
			it = m_.lower_bound(std::min(stop, end));
		}
	}

	// False when size is 0 or the range wraps.
	bool Register(uint64_t base, uint64_t size, uint32_t flags, const uint8_t* alias, uint64_t arena_off, uint32_t gen,
	              Pieces* removed) {
		if (size == 0 || UINT64_MAX - base < size) {
			return false;
		}
		Cut(base, size, removed, gen);
		m_[base] = {size, flags, gen, alias, arena_off};
		return true;
	}

	// The parts of registered ranges inside [base, base+size), address order, nothing changed.
	void Inside(uint64_t base, uint64_t size, Pieces* out) const {
		const uint64_t end = base + size;
		auto           it  = m_.upper_bound(base);
		if (it != m_.begin()) {
			--it;
		}
		for (; it != m_.end() && it->first < end; ++it) {
			const uint64_t stop = it->first + it->second.size;
			if (stop <= base) {
				continue;
			}
			out->emplace_back(std::max(it->first, base), std::min(stop, end) - std::max(it->first, base));
		}
	}

	// All of [base, base+size) registered, with no hole.
	bool Covered(uint64_t base, uint64_t size) const {
		if (size == 0) {
			return false;
		}
		uint64_t at = base;
		const uint64_t end = base + size;
		auto           it  = m_.upper_bound(base);
		if (it == m_.begin()) {
			return false;
		}
		--it;
		while (at < end) {
			if (it == m_.end() || it->first > at || it->first + it->second.size <= at) {
				return false;
			}
			at = it->first + it->second.size;
			++it;
		}
		return true;
	}

	// Flags of the piece named exactly (base and size equal): true when it was one. Other protection changes keep the
	// flags as registered.
	bool SetFlagsExact(uint64_t base, uint64_t size, uint32_t flags, uint32_t gen) {
		auto it = m_.find(base);
		if (it == m_.end() || it->second.size != size) {
			return false;
		}
		it->second.flags = flags;
		it->second.gen   = gen;
		return true;
	}

	// A piece registered exactly so, same flags, no alias, now registered again with its new alias (the outer part of a
	// cut): only the alias changes, nobody is told (Kyty KYTY_UNMAP_JOIN, HostedRanges::SwapAlias).
	bool SwapAlias(uint64_t base, uint64_t size, uint32_t flags, const uint8_t* alias, uint64_t arena_off, uint32_t gen) {
		if (alias == nullptr) {
			return false;
		}
		auto it = m_.find(base);
		if (it == m_.end() || it->second.size != size || it->second.flags != flags || it->second.alias != nullptr) {
			return false;
		}
		it->second.alias     = alias;
		it->second.arena_off = arena_off;
		it->second.gen       = gen;
		return true;
	}

	bool Find(uint64_t addr, uint64_t* base, const Piece** p) const {
		auto it = m_.upper_bound(addr);
		if (it == m_.begin()) {
			return false;
		}
		--it;
		if (addr - it->first >= it->second.size) {
			return false;
		}
		*base = it->first;
		*p    = &it->second;
		return true;
	}

	std::vector<KeelRange> Flatten() const {
		std::vector<KeelRange> v;
		v.reserve(m_.size());
		for (const auto& [b, p]: m_) {
			v.push_back({b, p.size, p.flags, p.gen, p.alias, p.arena_off});
		}
		return v;
	}

	const Map& All() const { return m_; }
	size_t     Count() const { return m_.size(); }

private:
	Map m_;
};

// Binary search in a flattened (sorted, disjoint) snapshot.
inline const KeelRange* FindIn(const std::vector<KeelRange>& v, uint64_t addr) {
	size_t lo = 0, hi = v.size();
	while (lo < hi) {
		const size_t mid = lo + (hi - lo) / 2;
		if (v[mid].base <= addr) {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	if (lo == 0) {
		return nullptr;
	}
	const KeelRange& r = v[lo - 1];
	return addr - r.base < r.size ? &r : nullptr;
}

} // namespace Keel::Gmem
