// psm: a list of items sorted by their guest address, for "every item whose address lies in [lo, hi)" without a
// walk over all of them (NPS5_PSM_TARGET_INDEX, psm_texture.mm NoteMemoryWritten). Pure: tests/psm/psm_addrindex_test.cpp.
//
// NoteMemoryWritten asks, for every buffer range a dispatch or draw writes, which render targets the write covers
// (Cover::Covers). It walked every target; on Wolverine that is ~1 ms a frame of the CP thread (wolvperf14 sample).
// Covers(address, size, base, bytes) needs address <= base and base + bytes - bytes / 16 <= address + size with
// bytes != 0, so base < address + size: only targets whose base lies in [address, address + size) can be covered.
// The index gives exactly those; Covers then decides as before.
#ifndef KYTY_GRAPHICS_PSM_PSM_ADDRINDEX_H_
#define KYTY_GRAPHICS_PSM_PSM_ADDRINDEX_H_

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm::AddrIndex {

// NPS5_PSM_TARGET_INDEX: 0 (default) the walk over all targets, 1 the index, 2 both, the index's answer checked
// against the walk's (the walk's is used).
[[nodiscard]] inline int ParseMode(const char* text) {
	if (text == nullptr) {
		return 0;
	}
	const long v = std::strtol(text, nullptr, 10);
	return v == 1 || v == 2 ? static_cast<int>(v) : 0;
}

template <typename T>
class Index {
public:
	// From items in any order; address(item) gives the key.
	template <typename Items, typename Address>
	void Build(const Items& items, Address&& address) {
		entries_.clear();
		entries_.reserve(items.size());
		for (const auto& item: items) {
			entries_.emplace_back(address(item), item);
		}
		std::stable_sort(entries_.begin(), entries_.end(),
		                 [](const auto& a, const auto& b) { return a.first < b.first; });
	}

	// f(item) for every item with lo <= address < hi, by rising address.
	template <typename F>
	void EachIn(uint64_t lo, uint64_t hi, F&& f) const {
		if (hi <= lo) {
			return;
		}
		auto it = std::lower_bound(entries_.begin(), entries_.end(), lo,
		                           [](const auto& e, uint64_t key) { return e.first < key; });
		for (; it != entries_.end() && it->first < hi; ++it) {
			f(it->second);
		}
	}

	[[nodiscard]] size_t size() const { return entries_.size(); }
	void                 clear() { entries_.clear(); }

private:
	std::vector<std::pair<uint64_t, T>> entries_;
};

// The upper end of [address, address + size) without wrapping past the address space.
[[nodiscard]] constexpr uint64_t End(uint64_t address, uint64_t size) {
	return size > UINT64_MAX - address ? UINT64_MAX : address + size;
}

} // namespace Libs::Graphics::Psm::AddrIndex

#endif // KYTY_GRAPHICS_PSM_PSM_ADDRINDEX_H_
