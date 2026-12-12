// SPDX-License-Identifier: GPL-2.0-only
#include "keel/cp/waits.h"

#include <algorithm>
#include <cstring>

namespace Keel::Cp::waits {

bool Compare(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func, uint32_t size, bool* valid) {
	if (valid != nullptr) {
		*valid = func <= 6;
	}
	if (size < 8) {
		const uint64_t m = (uint64_t {1} << (size * 8)) - 1;
		value &= m; ref &= m; mask &= m;
	}
	switch (func) {
		case 0: return true;
		case 1: return (value & mask) < ref;
		case 2: return (value & mask) <= ref;
		case 3: return (value & mask) == ref;
		case 4: return (value & mask) != ref;
		case 5: return (value & mask) >= ref;
		case 6: return (value & mask) > ref;
		default: return false;
	}
}

bool BranchTaken(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func, bool* valid) {
	return Compare(value, ref, mask, func, 8, valid);
}

static uint64_t Load(const void* p, uint32_t size) {
	uint64_t v = 0;
	std::memcpy(&v, p, size);
	return v;
}

WaitEval EvalWaitRegMem(labels::Table& labels, const WaitInput& in) {
	WaitEval r;
	const uint32_t size = in.size == 8 ? 8 : 4;
	uint64_t       value = size == 8 ? in.memory : (in.memory & 0xffffffffu);
	bool           passed = Compare(value, in.ref, in.mask, in.func, size, &r.valid);
	if (!r.valid) {
		r.value = value;
		return r;
	}
	// 699493c6b: a pending label value is newer than guest memory (a reset still on the timeline leaves the old done value).
	if (passed && in.psm_prepass) {
		uint64_t pending = value;
		if (labels.CpVisibleValue(in.addr, size, &pending)) {
			passed = Compare(pending, in.ref, in.mask, in.func, size);
			if (passed) {
				labels.NoteWaited(in.addr, size);
			}
			value = pending;
			r.overlay = true;
		}
	}
	// split: the CP's own waits see end-of-pipe labels at record time.
	if (!passed) {
		uint64_t v = value;
		if (labels.CpVisibleValue(in.addr, size, &v)) {
			value = v;
			passed = Compare(value, in.ref, in.mask, in.func, size);
			if (passed) {
				labels.NoteWaited(in.addr, size);
			}
			r.overlay = true;
		}
	}
	r.passed = passed;
	r.value  = value;
	if (!passed) {
		r.label_tick = labels.NewestTick(in.addr, size);
		r.flush      = r.label_tick != 0 && r.label_tick >= in.current_tick;
	}
	return r;
}

void SelfLabel::NoteLabel(uint64_t begin, uint64_t size, uint64_t value, bool data_label) {
	m_known = false;
	m_begin = begin;
	if (data_label && (size == 4 || size == 8)) {
		m_value = size == 4 ? (value & 0xffffffffu) : value;
		m_size  = static_cast<uint32_t>(size);
		m_known = true;
	}
}

bool SelfLabel::IsSelfWait(uint64_t addr, uint32_t size, uint64_t ref, uint64_t mask, uint32_t func) const {
	if (!m_known || addr != m_begin || size > m_size) {
		return false;
	}
	const auto v = size == 4 ? (m_value & 0xffffffffu) : m_value;
	return Compare(v, ref, mask, func, size);
}

void FrontValues::NoteWrite(uint64_t begin, uint64_t end, const void* bytes, uint32_t size, bool label) {
	V v;
	v.begin = begin; v.end = end; v.label = label;
	if (bytes != nullptr && size <= sizeof(v.value) && end - begin == size) {
		std::memcpy(v.value, bytes, size);
		v.known = true;
	}
	if (m_v.size() >= 64) {
		// The oldest real value folds into one "unknown older write over every byte" entry at the front (kept once: erasing
		// the front each time removed that entry, not a value, and the list grew by one per write).
		const bool has_lost = m_v.front().begin == 0 && m_v.front().end == UINT64_MAX && !m_v.front().known;
		m_v.erase(m_v.begin() + (has_lost ? 1 : 0));
		if (!has_lost) {
			V lost;
			lost.begin = 0; lost.end = UINT64_MAX;
			m_v.insert(m_v.begin(), lost);
		}
	}
	m_v.push_back(v);
}

bool FrontValues::Known(uint64_t address, uint64_t size, void* dst, bool allow_labels, bool* pending) const {
	*pending = false;
	if (size == 0 || size > 64 || m_v.empty()) {
		for (const auto& v: m_v) {
			if (v.begin < address + size && address < v.end) {
				*pending = true;
				break;
			}
		}
		return false;
	}
	const uint64_t all = size == 64 ? UINT64_MAX : (uint64_t {1} << size) - 1;
	uint64_t       decided = 0;
	for (auto it = m_v.rbegin(); it != m_v.rend() && decided != all; ++it) {
		if (it->begin >= address + size || address >= it->end) {
			continue;
		}
		*pending = true;
		const uint64_t lo = std::max(it->begin, address), hi = std::min(it->end, address + size), n = hi - lo;
		const uint64_t mask = (n >= 64 ? UINT64_MAX : ((uint64_t {1} << n) - 1)) << (lo - address);
		if ((mask & ~decided) == 0) {
			continue;
		}
		if (!it->known || (it->label && !allow_labels)) {
			return false;
		}
		for (uint64_t at = lo; at < hi; at++) {
			if ((decided & (uint64_t {1} << (at - address))) == 0) {
				static_cast<uint8_t*>(dst)[at - address] = it->value[at - it->begin];
			}
		}
		decided |= mask;
	}
	return decided == all;
}

void Journal::Forget(uint64_t address, uint64_t size) {
	for (auto& e: m_e) {
		if (e.valid && e.address < address + size && address < e.address + e.size) {
			e.valid = false;
		}
	}
}
void Journal::Record(uint64_t address, const void* data, uint64_t size) {
	if (size == 0) {
		return;
	}
	Forget(address, size);
	if (size > sizeof(E::value)) {
		m_large++;
		return;
	}
	auto& e = m_e[m_next];
	m_next  = (m_next + 1) % N;
	e.address = address; e.size = static_cast<uint32_t>(size); e.valid = true;
	std::memcpy(e.value, data, size);
}
size_t Journal::Valid() const {
	size_t n = 0;
	for (const auto& e: m_e) {
		n += e.valid ? 1 : 0;
	}
	return n;
}
bool Journal::Lookup(uint64_t address, uint64_t size, void* dst, UnwrittenFn unwritten, void* ctx) {
	if (size == 0 || size > 64 || Valid() == 0) {
		return false;
	}
	const uint64_t all = size == 64 ? UINT64_MAX : (uint64_t {1} << size) - 1;
	uint64_t       covered = 0;
	for (auto& e: m_e) {
		if (!(e.valid && e.address < address + size && address < e.address + e.size)) {
			continue;
		}
		if (unwritten != nullptr && !unwritten(ctx, e.address, e.size)) {
			e.valid = false;
			return false;
		}
		const uint64_t lo = std::max(e.address, address), hi = std::min(e.address + e.size, address + size), n = hi - lo;
		std::memcpy(static_cast<uint8_t*>(dst) + (lo - address), e.value + (lo - e.address), n);
		covered |= (n == 64 ? UINT64_MAX : ((uint64_t {1} << n) - 1)) << (lo - address);
	}
	return covered == all;
}

int ParseNoDrain(const char* text) noexcept {
	if (text == nullptr) {
		return 0;
	}
	return std::strcmp(text, "1") == 0 ? 1 : std::strcmp(text, "2") == 0 ? 2 : 0;
}
bool ShouldDrain(int mode, bool wait_op_set, bool deferred_label, bool clean_read) noexcept {
	if (!wait_op_set) {
		return false;
	}
	switch (mode) {
		case 1: return false;
		case 2: return deferred_label || !clean_read;
		default: return true;
	}
}

BoolPredicate PlanBoolPredicate(int mode, bool wait_op, bool label_pending, bool clean_read, bool journal_known,
                                bool journal_enabled) {
	BoolPredicate p;
	if (wait_op && mode == 2 && !ShouldDrain(2, true, label_pending, clean_read)) {
		return p;
	}
	if (wait_op && mode != 1) {
		if (journal_enabled && !label_pending && journal_known) {
			return p; // a journal value is final: no GPU write, label or CPU write over it since
		}
		p.drain       = true;
		p.wait_labels = label_pending;
	}
	return p;
}

OcclusionResult OcclusionPredicate(const uint64_t results[32], uint32_t wait_op) {
	constexpr uint64_t ready = uint64_t {1} << 63;
	OcclusionResult    r;
	for (uint32_t db = 0; db < 16; db++) {
		const auto b = results[db * 2], e = results[db * 2 + 1];
		if ((b & e & ready) == 0) {
			r.retry = wait_op == 0;
			r.value = 0;
			return r;
		}
		r.value += e - b;
	}
	r.ready = true;
	return r;
}

bool PredicateSkip(uint32_t condition, uint64_t value, bool* valid) {
	if (valid != nullptr) {
		*valid = condition <= 1;
	}
	return condition == 0 ? value != 0 : condition == 1 ? value == 0 : false;
}

} // namespace Keel::Cp::waits
