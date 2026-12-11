// SPDX-License-Identifier: GPL-2.0-only
// Port of the split-label rules of Kyty (graphicsRun.cpp, psm_seam_sync.mm, psm_labels.h); see labels.h.
#include "keel/cp/labels.h"

#include <algorithm>
#include <cstring>

namespace Keel::Cp::labels {

static bool Overlap(const Entry& e, uint64_t address, uint64_t size) {
	return e.address < address + size && address < e.address + e.size;
}

LabelId Table::Add(const Entry& in) {
	Entry e = in;
	e.id    = m_next++;
	m_entries.push_back(e);
	return e.id;
}
LabelId Table::AddCpWrite(uint64_t address, uint32_t size, uint64_t tick, uint64_t value, bool cp_visible) {
	Entry e;
	e.address = address; e.size = size; e.tick = tick; e.value = value; e.kind = Kind::CpWrite;
	e.cp_visible = cp_visible && size <= sizeof(uint64_t);
	return Add(e);
}
LabelId Table::AddTimeline(uint64_t address, uint32_t size, uint64_t tick, uint64_t value) {
	Entry e;
	e.address = address; e.size = size; e.tick = tick; e.value = value; e.kind = Kind::Timeline;
	e.cp_visible = size <= sizeof(uint64_t); // RegisterLabel: AddDeferredLabel(..., true)
	return Add(e);
}
LabelId Table::AddGds(uint64_t address, uint32_t size, uint64_t tick) {
	Entry e;
	e.address = address; e.size = size; e.tick = tick; e.kind = Kind::Gds;
	return Add(e);
}

Completion Table::Complete(LabelId id) {
	Completion c;
	const auto it = std::find_if(m_entries.begin(), m_entries.end(), [id](const Entry& e) { return e.id == id; });
	if (it == m_entries.end()) {
		return c;
	}
	for (auto o = m_entries.begin(); o != it; ++o) {
		if (Overlap(*o, it->address, it->size)) {
			m_inversions++;
			break;
		}
	}
	c.found = true; c.kind = it->kind; c.address = it->address; c.size = it->size; c.value = it->value;
	switch (it->kind) {
		case Kind::CpWrite: c.write_guest = c.wake = !it->superseded; break; // wake only inside the !superseded branch
		case Kind::Timeline: c.wake = true; break;                         // the GPU wrote it; sleepers wake
		case Kind::Gds: c.write_guest = true; break;                       // snapshot written, no wake
	}
	m_entries.erase(it);
	return c;
}

uint64_t Table::NewestTick(uint64_t address, uint64_t size) const {
	uint64_t tick = 0;
	for (const auto& e: m_entries) {
		if (Overlap(e, address, size)) {
			tick = std::max(tick, e.tick);
		}
	}
	return tick;
}

bool Table::CpVisibleValue(uint64_t address, uint32_t size, void* bytes) const {
	bool found = false;
	for (const auto& e: m_entries) {
		if (!e.cp_visible || !Overlap(e, address, size)) {
			continue;
		}
		const auto b = std::max(address, e.address);
		const auto n = std::min(address + size, e.address + e.size);
		std::memcpy(static_cast<uint8_t*>(bytes) + (b - address), reinterpret_cast<const uint8_t*>(&e.value) + (b - e.address), n - b);
		found = true;
	}
	return found;
}

bool Table::CpVisibleOverlaps(uint64_t address, uint64_t size) const {
	for (const auto& e: m_entries) {
		if (e.cp_visible && Overlap(e, address, size)) {
			return true;
		}
	}
	return false;
}

bool Table::CpuLabelPending(uint64_t address, uint64_t size) const {
	for (const auto& e: m_entries) {
		if (e.kind != Kind::Timeline && Overlap(e, address, size)) {
			return true;
		}
	}
	return false;
}

void Table::NoteWaited(uint64_t address, uint64_t size) {
	for (auto& e: m_entries) {
		if (e.cp_visible && Overlap(e, address, size)) {
			e.cp_waited = true;
		}
	}
}

uint32_t Table::DropCpVisible(uint64_t address, uint64_t size) {
	uint32_t n = 0;
	for (auto& e: m_entries) {
		if (e.cp_visible && Overlap(e, address, size)) {
			e.cp_visible = false;
			e.superseded = e.cp_waited; // hardware wrote the label before the CP passed the wait that preceded this write
			n++;
		}
	}
	m_dropped += n;
	return n;
}

bool Table::Superseded(LabelId id) const {
	const auto* e = Find(id);
	return e != nullptr && e->superseded;
}
const Entry* Table::Find(LabelId id) const {
	for (const auto& e: m_entries) {
		if (e.id == id) {
			return &e;
		}
	}
	return nullptr;
}

// ---- Policy ----
static uint64_t Masked(uint64_t v, uint32_t size) { return size >= 8 ? v : (v & ((uint64_t {1} << (size * 8)) - 1)); }

Policy::Word& Policy::Touch(uint64_t address) {
	m_clock++;
	if (m_words.size() >= m_limit && m_words.find(address) == m_words.end()) {
		const auto keep = m_limit / 2;
		for (auto it = m_words.begin(); it != m_words.end();) {
			if (it->second.writer != Writer::Cpu && m_clock - it->second.seen > keep) {
				it = m_words.erase(it);
				m_stats.forgotten++;
			} else {
				++it;
			}
		}
	}
	auto& w = m_words[address];
	w.seen  = m_clock;
	return w;
}
static bool Known(const std::array<uint64_t, 4>& v, uint8_t n, uint64_t x) {
	for (uint8_t i = 0; i < n; i++) {
		if (v[i] == x) {
			return true;
		}
	}
	return false;
}
static void Remember(std::array<uint64_t, 4>& v, uint8_t& n, bool& varying, uint64_t x) {
	if (varying || Known(v, n, x)) {
		return;
	}
	if (n == v.size()) {
		varying = true;
		return;
	}
	v[n++] = x;
}

void Policy::OnEndOfPipe(uint64_t address, uint32_t size, uint64_t value) {
	auto& w = Touch(address);
	w.end_of_pipe = true;
	Remember(w.values, w.count, w.varying, Masked(value, size));
	if (w.writer == Writer::Unknown) {
		w.writer = Writer::Stream;
	}
}

Action Policy::OnStreamWrite(uint64_t address, uint32_t size, uint64_t value, uint64_t memory, bool eop_pending,
                             bool gpu_written, bool timeline_pending, bool* new_cpu_word) {
	auto& w = Touch(address);
	value   = Masked(value, size);
	memory  = Masked(memory, size);
	if (new_cpu_word != nullptr) {
		*new_cpu_word = false;
	}
	if (!eop_pending && !gpu_written && !timeline_pending && !w.end_of_pipe && !w.varying && w.count != 0 &&
	    w.writer != Writer::Cpu && !Known(w.values, w.count, memory)) {
		w.writer = Writer::Cpu;
		m_stats.cpu_words++;
		if (new_cpu_word != nullptr) {
			*new_cpu_word = true;
		}
	}
	if (w.writer == Writer::Unknown) {
		w.writer = Writer::Stream;
	}
	Remember(w.values, w.count, w.varying, value);
	Action a = Action::Timeline;
	if (eop_pending) {
		a = Action::BehindLabel;
	} else if (gpu_written || timeline_pending) {
		a = Action::Timeline;
	} else if (m_mode == Mode::Auto && w.writer == Writer::Cpu) {
		a = Action::CpNow;
	} else if (value == 0 && (m_mode == Mode::Auto || m_reset_now)) {
		a = Action::CpNow;
	}
	switch (a) {
		case Action::CpNow: (value == 0 ? m_stats.cpu_now_reset : m_stats.cpu_now_class)++; break;
		case Action::BehindLabel: m_stats.behind++; break;
		case Action::Timeline:
			m_stats.timeline++;
			if (w.writer == Writer::Cpu) {
				m_stats.late_risk++;
			}
			break;
	}
	return a;
}

Writer Policy::Class(uint64_t address) const {
	const auto it = m_words.find(address);
	return it == m_words.end() ? Writer::Unknown : it->second.writer;
}

// ---- Engine ----
bool Engine::WantsMemory(uint64_t address, uint32_t size, bool gpu_written) const {
	return !gpu_written && !m_table.CpuLabelPending(address, size) && m_table.NewestTick(address, size) == 0;
}

Action Engine::Decide(const StreamWrite& w, bool* new_cpu_word) {
	const bool eop      = m_table.CpuLabelPending(w.address, w.size);
	const bool timeline = !eop && m_table.NewestTick(w.address, w.size) != 0;
	const uint64_t mem  = (!eop && !w.gpu_written && !timeline) ? w.memory : 0;
	return m_policy.OnStreamWrite(w.address, w.size, w.value, mem, eop, w.gpu_written, timeline, new_cpu_word);
}

LabelId Engine::OnEndOfPipe(uint64_t address, uint32_t size, uint64_t tick, uint64_t value) {
	const auto id = m_table.AddCpWrite(address, size, tick, value, true);
	if (m_policy.GetMode() == Mode::Auto && (size == 4 || size == 8)) {
		m_policy.OnEndOfPipe(address, size, value);
	}
	return id;
}

LabelId Engine::OnBehind(uint64_t address, uint32_t size, uint64_t tick, uint64_t value) {
	// psm NoteEndOfPipeLabel also feeds DeferLabelWrite entries to the policy (they are not in g_gpu_labels).
	return OnEndOfPipe(address, size, tick, value);
}

void Engine::QueueTimelineWrite(uint64_t address, uint32_t size, uint64_t value) {
	m_table.DropCpVisible(address, size);
	m_queued.push_back({address, value, size});
}

size_t Engine::RegisterQueued(uint64_t tick, LabelId* ids, size_t max_ids) {
	size_t n = 0;
	while (!m_queued.empty()) {
		const auto q = m_queued.front();
		m_queued.pop_front();
		const auto id = m_table.AddTimeline(q.address, q.size, tick, q.value);
		if (ids != nullptr && n < max_ids) {
			ids[n] = id;
		}
		n++;
	}
	return n;
}

FlipLabel DeferFlipLabel(Engine& e, uint64_t dst, uint32_t value, bool, uint64_t tick, bool split_flips) {
	FlipLabel r;
	if (!split_flips || dst == 0) {
		return r;
	}
	r.id       = e.OnEndOfPipe(dst, sizeof(uint32_t), tick, value);
	r.deferred = true;
	return r;
}

} // namespace Keel::Cp::labels
