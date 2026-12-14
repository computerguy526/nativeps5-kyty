// psmetal: what a prepare (psm_cache_prepare.mm) counts, and what it says of the items it did not build. No Metal.
//
// A journal record whose shaders have no stored text for this text ABI is kept by the list as its own too (ListItems): it is
// queued twice, fails from the journal ("no stored text") and is built from the list. Tally counts such an item once, and
// gathers why items were not built into one line (a count per reason). With NPS5_PSM_PREPARE_DEDUP=1 the journal's copy is
// not queued at all when the list has it (HoldUnstored / NotCovered).
#pragma once

#include "graphics/psm/psm_cache.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm::Cache::PrepareCount {

enum Kind : uint8_t { Shader = 0, Pipeline = 1, Kernel = 2 }; // (psm_cache_prepare's KindOf)

inline const char* KindText(Kind kind) {
	return kind == Pipeline ? "pipeline" : kind == Kernel ? "kernel" : "shader";
}

// Why an item was not built, without the names in front: "vs 0123456789abcdef: no stored text", "pipeline of ps ...: x",
// "pipeline vs ... ps ...: refused by Metal", "pipeline: an unknown stage or state" -> the reason alone (first line, <= 96).
inline std::string Reason(std::string_view why) {
	const auto strip = [&](std::string_view head) {
		if (why.substr(0, head.size()) != head) return false;
		why.remove_prefix(head.size());
		return true;
	};
	const auto name = [&] { // "<stage> <16 hex digits>"
		size_t i = 0;
		while (i < why.size() && i < 6 && std::isalpha(static_cast<unsigned char>(why[i])) != 0) i++;
		if (i == 0 || i >= why.size() || why[i] != ' ' || why.size() < i + 17) return false;
		for (size_t j = i + 1; j < i + 17; j++) {
			if (std::isxdigit(static_cast<unsigned char>(why[j])) == 0) return false;
		}
		why.remove_prefix(i + 17);
		return true;
	};
	while (strip("pipeline of ") || strip("pipeline: ") || strip("pipeline ") || strip(": ") || strip(" ") || name()) {
	}
	std::string out(why.substr(0, std::min(why.find('\n'), size_t {96})));
	return out.empty() ? "unknown" : out;
}

class Tally {
public:
	// An item was not built. listed: the list's; key: its record's Key(); first: counted among what the first draw waits for.
	void Failed(bool listed, Kind kind, uint64_t key, bool first, std::string_view why) {
		const auto       label = std::string(listed ? "list " : "journal ") + KindText(kind) + " '" + Reason(why) + "'";
		std::scoped_lock lock(m_mutex);
		if (!listed) {
			const Id id {kind == Pipeline, key};
			if (const auto twin = m_twins.find(id); twin != m_twins.end()) { // the list builds it: counted there
				Match(kind, first && twin->second);
				m_twins.erase(twin);
				return;
			}
			m_journal[id] = {kind, first, label};
		}
		m_reasons[label]++;
	}
	// The list queued an item that the journal has too (it is in the total twice).
	void Twin(Kind kind, uint64_t key, bool first) {
		const Id         id {kind == Pipeline, key};
		std::scoped_lock lock(m_mutex);
		if (const auto failed = m_journal.find(id); failed != m_journal.end()) { // the journal's failed: the list's counts
			if (auto it = m_reasons.find(failed->second.label); it != m_reasons.end() && --it->second == 0) m_reasons.erase(it);
			Match(kind, first && failed->second.first);
			m_journal.erase(failed);
			return;
		}
		m_twins[id] = first;
	}
	// A line of what the list left out (not an item: not in the total).
	void LeftOut() { m_left_out.fetch_add(1, std::memory_order_relaxed); }

	// Items in the total twice whose journal copy failed: the total is that much less.
	[[nodiscard]] size_t Twice() const { return m_twice[0].load() + m_twice[1].load() + m_twice[2].load(); }
	[[nodiscard]] size_t Twice(Kind kind) const { return m_twice[kind].load(); }
	[[nodiscard]] size_t TwiceFirst() const { return m_twice_first.load(); }
	[[nodiscard]] size_t NotBuilt() const {
		std::scoped_lock lock(m_mutex);
		size_t           n = 0;
		for (const auto& [label, count]: m_reasons) n += count;
		return n;
	}
	[[nodiscard]] std::map<std::string, size_t> Reasons() const {
		std::scoped_lock lock(m_mutex);
		return m_reasons;
	}
	// "not built: 32 (list pipeline 'refused by Metal' 30, ...); counted once: 288 ...". Empty: nothing to say.
	[[nodiscard]] std::string Summary() const {
		auto reasons = Reasons();
		std::vector<std::pair<std::string, size_t>> sorted(reasons.begin(), reasons.end());
		std::stable_sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
		size_t      n = 0;
		std::string list;
		for (const auto& [label, count]: sorted) {
			n += count;
			list += (list.empty() ? "" : ", ") + label + " " + std::to_string(count);
		}
		const auto twice = Twice(), left = m_left_out.load();
		if (n == 0 && twice == 0 && left == 0) return {};
		char tail[200];
		std::snprintf(tail, sizeof(tail), "; counted once: %zu of the journal's that the list has too; %zu of the list's left out",
		              twice, static_cast<size_t>(left));
		return "not built: " + std::to_string(n) + (list.empty() ? "" : " (" + list + ")") + tail;
	}
	void Clear() {
		std::scoped_lock lock(m_mutex);
		m_journal.clear();
		m_twins.clear();
		m_reasons.clear();
		for (auto& n: m_twice) n = 0;
		m_twice_first = 0;
		m_left_out    = 0;
	}

private:
	using Id = std::pair<bool, uint64_t>; // (pipeline, key)
	struct Fail {
		Kind        kind  = Shader;
		bool        first = false;
		std::string label;
	};
	void Match(Kind kind, bool first) {
		m_twice[kind].fetch_add(1);
		if (first) m_twice_first.fetch_add(1);
	}

	mutable std::mutex           m_mutex;
	std::map<Id, Fail>           m_journal; // the journal's failures no twin has matched yet
	std::map<Id, bool>           m_twins;   // the list's twins (first) no failure has matched yet
	std::map<std::string, size_t> m_reasons; // "journal shader 'no stored text'" -> how many
	std::atomic<size_t>          m_twice[3] {}, m_twice_first {0}, m_left_out {0};
};

// --- NPS5_PSM_PREPARE_DEDUP=1 ------------------------------------------------------------------------------------------------

inline uint64_t KeyOf(const Records& records, const Records::Item& item) {
	return item.pipeline ? records.pipelines[item.index].Key() : records.shaders[item.index].Key();
}

// Whether an item's text is stored (stored(record): for a pipeline, that of each of its shaders the records have).
inline bool Stored(const Records& records, const Records::Item& item, const std::function<bool(const ShaderRecord&)>& stored) {
	if (!item.pipeline) return stored(records.shaders[item.index]);
	const auto& p    = records.pipelines[item.index];
	const auto  text = [&](uint64_t key) {
		const auto it = records.shader_index.find(key);
		return key == 0 || (it != records.shader_index.end() && stored(records.shaders[it->second]));
	};
	return text(p.vertex) && text(p.fragment);
}

// The journal's items that are built now, and those whose text is not stored: they wait for the list.
struct Split {
	std::vector<Records::Item> now, held;
};
inline Split HoldUnstored(const Records& journal, std::span<const Records::Item> items, const std::function<bool(const ShaderRecord&)>& stored) {
	Split out;
	for (const auto& item: items) (Stored(journal, item, stored) ? out.now : out.held).push_back(item);
	return out;
}

// Of the held journal items, those the list's queued items do not have (by kind and key), in their order.
inline std::vector<Records::Item> NotCovered(const Records& journal, std::span<const Records::Item> held, const Records& list,
                                             std::span<const Records::Item> listed) {
	std::set<std::pair<bool, uint64_t>> has;
	for (const auto& item: listed) has.emplace(item.pipeline, KeyOf(list, item));
	std::vector<Records::Item> out;
	for (const auto& item: held) {
		if (!has.contains({item.pipeline, KeyOf(journal, item)})) out.push_back(item);
	}
	return out;
}

// Whether a list's item is the journal's too (by key).
inline bool InJournal(const Records& journal, const Records& list, const Records::Item& item) {
	const auto key = KeyOf(list, item);
	return item.pipeline ? journal.pipeline_index.contains(key) : journal.shader_index.contains(key);
}

} // namespace Libs::Graphics::Psm::Cache::PrepareCount
