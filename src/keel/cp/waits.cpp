// SPDX-License-Identifier: GPL-2.0-only
#include "keel/cp/waits.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <mutex>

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

// ---- KEEL_CP_WAIT_TRACE ----
namespace detail {
std::atomic<WaitTraceRing*> g_wait_trace {nullptr};
} // namespace detail

namespace {
bool ParseWaitTraceFlag(const char* v) noexcept {
	if (v == nullptr || *v == '\0') return false;
	if (v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F') return false;
	if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
	return true;
}
size_t RoundPow2(size_t n) noexcept {
	if (n < 4) return 4;
	size_t p = 4;
	while (p < n && p < (size_t {1} << 20)) p <<= 1;
	return p;
}
} // namespace

const char* WaitTraceOpName(WaitTraceOp op) noexcept {
	switch (op) {
		case WaitTraceOp::None: return "none";
		case WaitTraceOp::Step: return "step";
		case WaitTraceOp::LabelReg: return "label_reg";
		case WaitTraceOp::LabelComplete: return "label_done";
		case WaitTraceOp::WaitPass: return "wait_pass";
		case WaitTraceOp::WaitFail: return "wait_fail";
		case WaitTraceOp::SliceEnd: return "slice_end";
		case WaitTraceOp::FenceHold: return "fence_hold";
		case WaitTraceOp::FenceTimeout: return "fence_to";
		case WaitTraceOp::SchedReleaseHeld: return "rel_held";
		case WaitTraceOp::SchedFlushCarry: return "flush_carry";
	}
	return "?";
}

WaitTraceContext& CurrentWaitTraceContext() noexcept {
	thread_local WaitTraceContext ctx {};
	return ctx;
}

WaitTraceRing::WaitTraceRing(size_t capacity) {
	const size_t cap = RoundPow2(capacity);
	m_slots          = std::make_unique<Slot[]>(cap);
	m_mask           = cap - 1;
}

void WaitTraceRing::Record(const WaitTraceEntry& e) noexcept {
	WaitTraceEntry copy = e;
	const uint64_t idx  = m_write.fetch_add(1, std::memory_order_relaxed);
	copy.seq            = idx + 1;
	uint64_t buf[kEntryWords] {};
	std::memcpy(buf, &copy, sizeof(copy));
	Slot& s = m_slots[idx & m_mask];
	s.seq.store(idx * 2u + 1u, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	for (size_t i = 0; i < kEntryWords; ++i) {
		s.words[i].store(buf[i], std::memory_order_relaxed);
	}
	s.seq.store((idx + 1u) * 2u, std::memory_order_release);
}

size_t WaitTraceRing::Snapshot(WaitTraceEntry* out, size_t max_out) const noexcept {
	if (out == nullptr || max_out == 0) return 0;
	const uint64_t total = m_write.load(std::memory_order_acquire);
	if (total == 0) return 0;
	const uint64_t cap   = static_cast<uint64_t>(m_mask) + 1u;
	const uint64_t want  = std::min<uint64_t>(total, std::min<uint64_t>(cap, max_out));
	const uint64_t start = total - want;
	size_t         n     = 0;
	for (uint64_t k = start; k < total && n < max_out; ++k) {
		const Slot&    s  = m_slots[k & m_mask];
		const uint64_t s1 = s.seq.load(std::memory_order_acquire);
		if (s1 != (k + 1u) * 2u) continue;
		uint64_t buf[kEntryWords] {};
		for (size_t i = 0; i < kEntryWords; ++i) {
			buf[i] = s.words[i].load(std::memory_order_relaxed);
		}
		std::atomic_thread_fence(std::memory_order_acquire);
		const uint64_t s2 = s.seq.load(std::memory_order_relaxed);
		if (s2 != s1) continue;
		std::memcpy(&out[n], buf, sizeof(WaitTraceEntry));
		++n;
	}
	return n;
}

void WaitTraceRing::Reset() noexcept {
	const size_t cap = m_mask + 1;
	for (size_t i = 0; i < cap; ++i) {
		m_slots[i].seq.store(0, std::memory_order_relaxed);
	}
	m_write.store(0, std::memory_order_release);
}

int FormatWaitTraceEntry(const WaitTraceEntry& e, char* out, size_t cap) noexcept {
	if (out == nullptr || cap == 0) return 0;
	return std::snprintf(
	    out, cap,
	    "#%" PRIu64 " q=0x%x sub=%" PRIu64 " pkt=%" PRIu64 " op=%s addr=0x%" PRIx64 " val=0x%" PRIx64
	    " ref=0x%" PRIx64 " lid=%" PRIu64 " tick=%" PRIu64 " wg=%u owed=%u ask=%u ans=%u held=%u carry=%u"
	    " fence=%" PRIu64 " oldest=%" PRIu64 " inv=%" PRIu64,
	    e.seq, e.q, e.sub, e.packet, WaitTraceOpName(e.op), e.addr, e.value, e.ref, e.label_id, e.tick,
	    static_cast<unsigned>(e.write_guest), static_cast<unsigned>(e.owed), static_cast<unsigned>(e.ask),
	    static_cast<unsigned>(e.answer), static_cast<unsigned>(e.held), static_cast<unsigned>(e.carry),
	    e.frame_fence, e.oldest_inflight, e.inversions);
}

bool WaitTraceFromGetter(const char* (*get)(const char*)) noexcept {
	return ParseWaitTraceFlag(get != nullptr ? get("KEEL_CP_WAIT_TRACE") : nullptr);
}

void EnableWaitTrace(bool on) noexcept {
	if (!on) {
		detail::g_wait_trace.store(nullptr, std::memory_order_release);
		return;
	}
	// Allocated once on first enable and kept alive for the process lifetime so concurrent lock-free Record() never UAFs.
	static std::mutex    mu;
	static WaitTraceRing* ring = nullptr;
	std::lock_guard<std::mutex> g(mu);
	if (ring == nullptr) ring = new WaitTraceRing(WaitTraceRing::kDefaultCapacity);
	detail::g_wait_trace.store(ring, std::memory_order_release);
}

void SetActiveWaitTrace(WaitTraceRing* ring) noexcept {
	detail::g_wait_trace.store(ring, std::memory_order_release);
}

const char* PendingPacketKindName(PendingPacketKind k) noexcept {
	switch (k) {
		case PendingPacketKind::WaitRegMem32: return "WAIT_REG_MEM32";
		case PendingPacketKind::WaitRegMem64: return "WAIT_REG_MEM64";
		case PendingPacketKind::EventWriteEop: return "EVENT_WRITE_EOP";
		case PendingPacketKind::EventWriteEos: return "EVENT_WRITE_EOS";
		case PendingPacketKind::ReleaseMem: return "RELEASE_MEM";
		case PendingPacketKind::WriteData: return "WRITE_DATA";
		case PendingPacketKind::DmaData: return "DMA_DATA";
		case PendingPacketKind::MemSemaphore: return "MEM_SEMAPHORE";
		case PendingPacketKind::Flip: return "R_FLIP";
	}
	return "?";
}

size_t ScanPendingProducers(const uint32_t* words, size_t dwords, PendingPacket* out, size_t max_out,
                            size_t max_packets) noexcept {
	if (words == nullptr || dwords == 0 || out == nullptr || max_out == 0) return 0;
	size_t off = 0, packets = 0, found = 0;
	while (off < dwords && packets < max_packets && found < max_out) {
		const uint32_t h = words[off];
		if (h == 0x80000000u) {
			++off;
			++packets;
			continue;
		}
		if ((h >> 30u) != 3u) break; // non-Type-3 header: stop safely
		const uint32_t opcode = (h >> 8u) & 0xffu;
		const uint32_t count  = (h >> 16u) & 0x3fffu;
		const uint32_t r      = h & 0xffu;
		if (opcode == 0x10u && count == 0x3fffu) {
			++off;
			++packets;
			continue;
		}
		const uint32_t body_dw  = count + 1u;
		const uint32_t total_dw = body_dw + 1u;
		if (off + total_dw > dwords) break;
		const uint32_t* b = words + off + 1u;
		PendingPacket   p {};
		p.offset_dw = static_cast<uint32_t>(off);
		bool emit   = false;
		if (opcode == 0x3cu && body_dw == 6u) { // IT_WAIT_REG_MEM (32)
			p.kind  = PendingPacketKind::WaitRegMem32;
			p.func  = b[0] & 7u;
			p.addr  = b[1] | (static_cast<uint64_t>(b[2]) << 32u);
			p.value = b[3];
			p.size  = 4u;
			emit    = true;
		} else if (opcode == 0x5cu && body_dw == 8u) { // IT_WAIT_REG_MEM_64
			p.kind  = PendingPacketKind::WaitRegMem64;
			p.func  = b[0] & 7u;
			p.addr  = b[1] | (static_cast<uint64_t>(b[2]) << 32u);
			p.value = b[3] | (static_cast<uint64_t>(b[4]) << 32u);
			p.size  = 8u;
			emit    = true;
		} else if (opcode == 0x47u && body_dw == 5u) { // IT_EVENT_WRITE_EOP
			p.kind  = PendingPacketKind::EventWriteEop;
			p.addr  = b[1] | (static_cast<uint64_t>(b[2] & 0xffffu) << 32u);
			p.value = b[3] | (static_cast<uint64_t>(b[4]) << 32u);
			p.size  = 8u;
			emit    = true;
		} else if (opcode == 0x48u && body_dw == 4u) { // IT_EVENT_WRITE_EOS
			p.kind  = PendingPacketKind::EventWriteEos;
			p.addr  = b[1] | (static_cast<uint64_t>(b[2] & 0xffffu) << 32u);
			p.value = b[3];
			p.size  = 4u;
			emit    = true;
		} else if ((opcode == 0x49u || (opcode == 0x10u && r == 0x60u)) && body_dw == 7u) { // IT_RELEASE_MEM / R_RELEASE_MEM
			p.kind                   = PendingPacketKind::ReleaseMem;
			const uint32_t data_sel  = (b[1] >> 29u) & 7u;
			const uint32_t lo        = opcode == 0x49u ? (b[2] & ~3u) : b[2];
			p.addr                   = lo | (static_cast<uint64_t>(b[3]) << 32u);
			p.value                  = b[4] | (static_cast<uint64_t>(b[5]) << 32u);
			p.size                   = data_sel == 1u ? 4u : 8u;
			emit                     = true;
		} else if (opcode == 0x37u && body_dw >= 4u) { // IT_WRITE_DATA
			p.kind  = PendingPacketKind::WriteData;
			p.addr  = b[1] | (static_cast<uint64_t>(b[2]) << 32u);
			p.value = body_dw >= 5u ? (b[3] | (static_cast<uint64_t>(b[4]) << 32u)) : b[3];
			p.size  = (body_dw - 3u) * 4u;
			emit    = true;
		} else if (opcode == 0x50u && body_dw == 6u) { // IT_DMA_DATA
			p.kind  = PendingPacketKind::DmaData;
			p.addr  = b[3] | (static_cast<uint64_t>(b[4]) << 32u);
			p.value = b[1] | (static_cast<uint64_t>(b[2]) << 32u);
			p.size  = b[5] & 0x3ffffffu;
			emit    = true;
		} else if (opcode == 0x39u && body_dw == 3u) { // IT_MEM_SEMAPHORE
			p.kind  = PendingPacketKind::MemSemaphore;
			p.addr  = (b[0] & ~7u) | (static_cast<uint64_t>(b[1] & 0x3ffffu) << 32u);
			p.func  = b[2] >> 29u;
			p.value = (b[2] >> 20u) & 1u;
			p.size  = 8u;
			emit    = true;
		} else if (opcode == 0x10u && r == 0x5cu && body_dw == 5u) { // R_FLIP
			p.kind  = PendingPacketKind::Flip;
			p.addr  = 0;
			p.value = b[1]; // display buffer index
			p.size  = 4u;
			emit    = true;
		}
		if (emit) out[found++] = p;
		off += total_dw;
		++packets;
	}
	return found;
}

} // namespace Keel::Cp::waits
