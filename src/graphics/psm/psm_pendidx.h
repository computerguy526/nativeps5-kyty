// psm: a bucket index over the pending GPU writes of psm_memory.mm (g_pending), for GpuWriteTick's "newest uncompleted
// tick that writes into [lo, hi)" without a walk over all of them (NPS5_PSM_PENDING_INDEX). Pure: tests/psm/psm_pendidx_test.cpp.
//
// GpuWriteTick runs for every guest word the CP reads (Sync::OnCpuRead: the SRT walks of GetProgram, indirect records,
// labels). In Wolverine's jungle combat area that is ~154,000 queries a frame over ~850 pending writes: 31 % of the CP
// thread in Memory::GpuWriteTick itself (wolvperf18 sample, w18j1). The page marks in front of it do not filter there:
// one write wider than 64 MiB a frame makes every query "may be pending".
//
// Buckets of 64 KiB (address >> 16, modulo kBuckets, so aliases are possible and every entry is checked exactly). A write
// goes into every bucket it touches, or into the wide list when it spans more than kWideBuckets buckets. A query looks at
// the buckets it touches plus the wide list; a query spanning more than kWideBuckets buckets is refused (the caller walks).
// Entries are indices into the caller's vector: a tick updated in place (same range written again) needs no change; the
// caller rebuilds after it erases entries (prune).
#ifndef KYTY_GRAPHICS_PSM_PSM_PENDIDX_H_
#define KYTY_GRAPHICS_PSM_PSM_PENDIDX_H_

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace Libs::Graphics::Psm::PendIdx {

// NPS5_PSM_PENDING_INDEX: 0 (default) the walk, 1 the index, 2 both, the index's answer checked against the walk's
// (the walk's is used).
[[nodiscard]] inline int ParseMode(const char* text) {
	if (text == nullptr) {
		return 0;
	}
	const long v = std::strtol(text, nullptr, 10);
	return v == 1 || v == 2 ? static_cast<int>(v) : 0;
}

struct Write {
	uint64_t lo, hi, tick;
};

// The walk (psm_memory.mm GpuWriteTick before the index): newest tick > done of a write overlapping [lo, hi), else 0.
template <typename Writes>
[[nodiscard]] inline uint64_t Walk(const Writes& writes, uint64_t lo, uint64_t hi, uint64_t done) {
	uint64_t tick = 0;
	for (const auto& w: writes) {
		if (w.tick > done && w.tick > tick && w.lo < hi && lo < w.hi) tick = w.tick;
	}
	return tick;
}

class Index {
public:
	static constexpr uint32_t kShift       = 16;          // 64 KiB buckets
	static constexpr uint32_t kBuckets     = 1u << 14u;   // 1 GiB of address space before buckets alias
	static constexpr uint64_t kWideBuckets = 64;          // a write or query over more than 4 MiB is "wide"

	Index() : buckets_(kBuckets) {}

	void Clear() {
		for (const uint32_t b: used_) buckets_[b].clear();
		used_.clear();
		wide_.clear();
	}

	// Entry `index` of the caller's vector, range [lo, hi).
	void Add(uint32_t index, uint64_t lo, uint64_t hi) {
		if (hi <= lo) return;
		const uint64_t first = lo >> kShift, last = (hi - 1) >> kShift;
		if (last - first >= kWideBuckets) {
			wide_.push_back(index);
			return;
		}
		for (uint64_t b = first; b <= last; b++) {
			auto& bucket = buckets_[b % kBuckets];
			if (bucket.empty()) used_.push_back(static_cast<uint32_t>(b % kBuckets));
			bucket.push_back(index);
		}
	}

	template <typename Writes>
	void Rebuild(const Writes& writes) {
		Clear();
		for (size_t i = 0; i < writes.size(); i++) Add(static_cast<uint32_t>(i), writes[i].lo, writes[i].hi);
	}

	// False: the query is too wide for the index (the caller walks). Else `tick` = Walk's answer, `checked` += the
	// entries looked at.
	template <typename Writes>
	[[nodiscard]] bool Query(const Writes& writes, uint64_t lo, uint64_t hi, uint64_t done, uint64_t& tick,
	                         uint64_t& checked) const {
		tick = 0;
		if (hi <= lo) return true;
		const uint64_t first = lo >> kShift, last = (hi - 1) >> kShift;
		if (last - first >= kWideBuckets) return false;
		const auto look = [&](uint32_t i) {
			const auto& w = writes[i];
			if (w.tick > done && w.tick > tick && w.lo < hi && lo < w.hi) tick = w.tick;
		};
		for (uint64_t b = first; b <= last; b++) {
			const auto& bucket = buckets_[b % kBuckets];
			checked += bucket.size();
			for (const uint32_t i: bucket) look(i);
		}
		checked += wide_.size();
		for (const uint32_t i: wide_) look(i);
		return true;
	}

	[[nodiscard]] size_t wide() const { return wide_.size(); }

private:
	std::vector<std::vector<uint32_t>> buckets_;
	std::vector<uint32_t>              used_;
	std::vector<uint32_t>              wide_;
};

} // namespace Libs::Graphics::Psm::PendIdx

#endif // KYTY_GRAPHICS_PSM_PSM_PENDIDX_H_
