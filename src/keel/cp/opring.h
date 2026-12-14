// SPDX-License-Identifier: GPL-2.0-only
// Owner: part sched. The parser -> recorder transport (design 3.1, 3.2): a single-producer single-consumer ring of variable-size op
// records (OpHeader + payload + inline data, 8-byte aligned, never straddling the end: a wrap marker pads), the snapshot ring, and
// the park/wake protocol around both with Kyty's wake thresholds (cpSequencer.h): the consumer is woken after `consumer_wake_ops`
// ops or at an explicit Flush, a parked producer a few ops before the lockstep answer it waits for.
//
// Threads: ONE producer (the parser, `keel:cp-parse`) calls the Producer group, ONE consumer (the recorder, `keel:cp-rec`) the
// Consumer group. Anyone may call Stop(). The ring implements OpSink, so the front emits straight into it.
//
// Ordering contract: the consumer releases snapshots BEFORE Pop() of the op that held them (Pop publishes and wakes).
#ifndef KEEL_CP_OPRING_H_
#define KEEL_CP_OPRING_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <deque>
#include <vector>

#include "keel/cp/ops.h"
#include "keel/cp/park.h"

namespace Keel::Cp {

// Register snapshots (KYTY_CP_SEQ_SNAPSHOTS entries) taken by the producer, released by the consumer in order.
template <typename Snapshot>
class SnapshotRing {
public:
	explicit SnapshotRing(uint32_t capacity): m_entries(capacity) {}
	[[nodiscard]] uint32_t Capacity() const noexcept { return static_cast<uint32_t>(m_entries.size()); }
	// Producer
	[[nodiscard]] bool     HasFree() const noexcept { return m_acquired - m_released.load(std::memory_order_seq_cst) < m_entries.size(); }
	[[nodiscard]] uint32_t Free() const noexcept {
		return static_cast<uint32_t>(m_entries.size() - (m_acquired - m_released.load(std::memory_order_seq_cst)));
	}
	[[nodiscard]] uint32_t Acquire() noexcept { return static_cast<uint32_t>(m_acquired++ % m_entries.size()); } // requires HasFree()
	[[nodiscard]] Snapshot& Entry(uint32_t index) noexcept { return m_entries[index]; }
	// Consumer: the oldest acquired entry is no longer used.
	void Release() noexcept { m_released.fetch_add(1, std::memory_order_seq_cst); }
private:
	std::vector<Snapshot> m_entries;
	uint64_t              m_acquired = 0; // producer only
	alignas(128) std::atomic<uint64_t> m_released {0};
};

struct RingConfig {
	uint32_t capacity_bytes    = 1u << 20; // power of two, >= 4 KiB; the largest record is capacity / 4
	uint64_t producer_spin_ns  = 200'000;  // KYTY_CP_SEQ_SPIN_US (200 in Kyty; the profiles set their own)
	uint64_t consumer_spin_ns  = 50'000;   // KYTY_CP_SEQ_RESOLVER_SPIN_US
	uint32_t consumer_wake_ops = 1;        // a parked consumer wakes when this many ops are waiting (Flush wakes it at once)
	uint32_t pre_wake_ops      = 8;        // a parked producer wakes this many ops before the lockstep op it waits for
	uint32_t snapshot_wake     = 0;        // KYTY_CP_SEQ_WAKE: with none left, sleep until this many are free (0: spin per entry)
};

struct RingStats { // relaxed, readable from any thread
	std::atomic<uint64_t> emitted {0}, executed {0}, full_waits {0}, lockstep_waits {0}, snapshot_waits {0}, empty_waits {0},
	    wraps {0}, oversize {0};
};

class OpRing final : public OpSink {
public:
	explicit OpRing(const RingConfig& cfg): m_cfg(Sanitize(cfg)), m_mask(m_cfg.capacity_bytes - 1u), m_buf(m_cfg.capacity_bytes / 8u) {}
	OpRing(const OpRing&) = delete;
	OpRing& operator=(const OpRing&) = delete;

	[[nodiscard]] uint32_t MaxRecord() const noexcept { return m_cfg.capacity_bytes / 4u; }
	[[nodiscard]] const RingConfig& Config() const noexcept { return m_cfg; }
	[[nodiscard]] RingStats& Stats() noexcept { return m_stats; }

	// ---- Producer (parser thread) ----
	// OpSink: encodes header + payload + inline data; the header's sequence is assigned here. Waits for ring space. Returns the op
	// sequence, or UINT64_MAX when the record is oversize or the link is stopping (nothing was written).
	uint64_t Emit(const OpHeader& h, const void* payload, const void* data) override {
		const uint32_t psize = PayloadSize(h.kind);
		const uint32_t size  = RecordSize(psize, h.data_size);
		if (size > MaxRecord()) {
			m_stats.oversize.fetch_add(1, std::memory_order_relaxed);
			return UINT64_MAX;
		}
		uint32_t pos    = static_cast<uint32_t>(m_head & m_mask);
		uint32_t pad    = size > m_cfg.capacity_bytes - pos ? m_cfg.capacity_bytes - pos : 0;
		const uint32_t total = size + pad;
		if (!HasSpace(total)) {
			Flush(); // the consumer must see everything emitted before the parser sleeps
			m_stats.full_waits.fetch_add(1, std::memory_order_relaxed);
			const uint64_t pending = m_emitted - m_tail_ops_cache;
			WaitPolicy     p;
			p.spin_ns   = m_cfg.producer_spin_ns;
			p.wake_at   = m_tail_ops_cache + std::max<uint64_t>(1, pending / 2);
			p.rewake_at = p.wake_at;
			if (m_progress.Wait([&] { return HasSpace(total); }, [&] { return Stopping(); }, p) != WaitResult::Ready) {
				return UINT64_MAX;
			}
		}
		if (pad != 0) {
			const MarkerHead mk {static_cast<uint16_t>(OpKind::Count), 0, pad};
			std::memcpy(Bytes() + pos, &mk, sizeof(mk));
			m_head += pad;
			pos = 0;
			m_stats.wraps.fetch_add(1, std::memory_order_relaxed);
		}
		uint8_t*   dst = Bytes() + pos;
		OpHeader   hdr = h;
		hdr.sequence   = m_emitted;
		std::memcpy(dst, &hdr, sizeof(hdr));
		if (psize != 0 && payload != nullptr) {
			std::memcpy(dst + sizeof(hdr), payload, psize);
		}
		if (h.data_size != 0 && data != nullptr) {
			std::memcpy(dst + sizeof(hdr) + psize, data, h.data_size);
		}
		if (const uint32_t padding = Align8(h.data_size) - h.data_size; padding != 0) {
			std::memset(dst + sizeof(hdr) + psize + h.data_size, 0, padding);
		}
		m_head += size;
		m_head_pub.store(m_head, std::memory_order_seq_cst);
		const uint64_t seq = m_emitted++;
		m_stats.emitted.store(m_emitted, std::memory_order_relaxed);
		m_work.NotifyAt(m_emitted);
		return seq;
	}
	[[nodiscard]] uint64_t Emitted() const noexcept { return m_emitted; } // producer
	// Wakes a parked consumer now (end of a submission, before the producer parks, before a lockstep wait).
	void Flush() noexcept { m_work.NotifyIfParked(); }

	// Waits until the consumer answered lockstep op `op` and returns its value (0 and false when stopping).
	bool AwaitAnswer(uint64_t op, uint64_t* value) {
		Flush();
		m_stats.lockstep_waits.fetch_add(1, std::memory_order_relaxed);
		WaitPolicy p;
		p.spin_ns   = m_cfg.producer_spin_ns;
		p.wake_at   = op > m_cfg.pre_wake_ops ? op - m_cfg.pre_wake_ops : 0u;
		p.rewake_at = UINT64_MAX;
		const auto r = m_progress.Wait([&] { return m_answered.load(std::memory_order_seq_cst) == op + 1u; },
		                               [&] { return Stopping(); }, p);
		if (r != WaitResult::Ready) {
			return false;
		}
		*value = m_answer_value;
		return true;
	}
	[[nodiscard]] bool Answered(uint64_t op) const noexcept { return m_answered.load(std::memory_order_acquire) == op + 1u; }
	// A generic wait on the consumer's progress (frame fence start, handoff done...). wake_at/rewake_at in executed ops.
	template <typename Ready>
	bool Wait(Ready&& ready, uint64_t wake_at = 0, uint64_t rewake_at = 0, bool spins = true) {
		Flush();
		WaitPolicy p;
		p.spin_ns = m_cfg.producer_spin_ns; p.may_spin = spins; p.wake_at = wake_at; p.rewake_at = rewake_at;
		return m_progress.Wait(ready, [&] { return Stopping(); }, p) == WaitResult::Ready;
	}
	// The op + 1 that frees the `count`th of `ops` (those that executed are dropped); the oldest if fewer; 0: none does.
	[[nodiscard]] uint64_t FreedBy(std::deque<uint64_t>& ops, uint32_t count = 1) const {
		const auto executed = Executed();
		while (!ops.empty() && ops.front() < executed) {
			ops.pop_front();
		}
		return ops.empty() ? 0u : ops[ops.size() >= count ? count - 1u : 0u] + 1u;
	}
	// A snapshot entry is free (waits for it). ops: the op sequences that hold one, in order. False: stopping.
	template <typename Snapshot>
	bool AwaitSnapshot(SnapshotRing<Snapshot>& ring, std::deque<uint64_t>& ops) {
		if (ring.HasFree()) {
			return true;
		}
		m_stats.snapshot_waits.fetch_add(1, std::memory_order_relaxed);
		const uint32_t wake = std::min(m_cfg.snapshot_wake, ring.Capacity());
		if (wake == 0) {
			const auto at = FreedBy(ops);
			return Wait([&] { return ring.HasFree(); }, at, at);
		}
		const auto at = FreedBy(ops, wake);
		return Wait([&] { return ring.Free() >= wake; }, at, at, false);
	}

	// ---- Consumer (recorder thread) ----
	// The next published op; false when none is. Wrap records are skipped.
	[[nodiscard]] bool Peek(OpView& v) noexcept {
		for (;;) {
			if (m_tail == m_head_cache) {
				m_head_cache = m_head_pub.load(std::memory_order_acquire);
				if (m_tail == m_head_cache) {
					return false;
				}
			}
			const uint32_t pos = static_cast<uint32_t>(m_tail & m_mask);
			MarkerHead     mk;
			std::memcpy(&mk, Bytes() + pos, sizeof(mk));
			if (mk.kind == static_cast<uint16_t>(OpKind::Count)) {
				m_tail += mk.size;
				continue;
			}
			const auto* hdr = reinterpret_cast<const OpHeader*>(Bytes() + pos);
			v.header        = hdr;
			v.payload       = Bytes() + pos + sizeof(OpHeader);
			v.data          = v.payload + PayloadSize(hdr->kind);
			m_peeked        = RecordSize(PayloadSize(hdr->kind), hdr->data_size);
			return true;
		}
	}
	// Releases the op returned by the last Peek; publishes progress (executed count) and wakes a parked producer that can use it.
	void Pop() noexcept {
		m_tail += m_peeked;
		m_peeked = 0;
		m_tail_pub.store(m_tail, std::memory_order_seq_cst);
		const uint64_t executed = m_tail_ops_cache_c + 1u;
		m_tail_ops_cache_c      = executed;
		m_executed.store(executed, std::memory_order_seq_cst);
		m_stats.executed.store(executed, std::memory_order_relaxed);
		m_progress.NotifyAt(executed);
	}
	[[nodiscard]] uint64_t Executed() const noexcept { return m_executed.load(std::memory_order_seq_cst); }
	// Waits for an op (spin consumer_spin_ns, then park). False: stopping and the ring is empty.
	[[nodiscard]] bool Await(OpView& v) {
		if (Peek(v)) {
			return true;
		}
		m_stats.empty_waits.fetch_add(1, std::memory_order_relaxed);
		const uint64_t at = m_tail_ops_cache_c + m_cfg.consumer_wake_ops;
		WaitPolicy     p;
		p.spin_ns = m_cfg.consumer_spin_ns; p.wake_at = at; p.rewake_at = at;
		(void)m_work.Wait([&] { return m_head_pub.load(std::memory_order_seq_cst) != m_tail; }, [&] { return Stopping(); }, p);
		return Peek(v);
	}
	// Lockstep answer for op `op` (the producer's AwaitAnswer returns `value`).
	void Answer(uint64_t op, uint64_t value) noexcept {
		m_answer_value = value;
		m_answered.store(op + 1u, std::memory_order_seq_cst);
		m_progress.Notify();
	}
	// A submission started / a handoff finished: wakes the producer (it waits on these through Wait()).
	void NoteStarted(uint64_t submission) noexcept { m_started.store(submission, std::memory_order_seq_cst); m_progress.Notify(); }
	void NoteHandoffDone(uint64_t submission) noexcept { m_handoff_done.store(submission, std::memory_order_seq_cst); m_progress.Notify(); }
	[[nodiscard]] uint64_t Started() const noexcept { return m_started.load(std::memory_order_seq_cst); }
	[[nodiscard]] uint64_t HandoffsDone() const noexcept { return m_handoff_done.load(std::memory_order_seq_cst); }
	// The consumer wakes the producer for any reason that is not an op (an explicit event).
	void NotifyProducer() noexcept { m_progress.Notify(); }

	// ---- Any thread ----
	void Stop() noexcept {
		m_stopping.store(true, std::memory_order_seq_cst);
		m_progress.Notify();
		m_work.Notify();
	}
	[[nodiscard]] bool Stopping() const noexcept { return m_stopping.load(std::memory_order_acquire); }
	[[nodiscard]] Signal& ProducerSignal() noexcept { return m_progress; } // tests
	[[nodiscard]] Signal& ConsumerSignal() noexcept { return m_work; }

private:
	struct MarkerHead { uint16_t kind; uint16_t flags; uint32_t size; };
	static RingConfig Sanitize(RingConfig c) {
		uint32_t cap = 4096;
		while (cap < c.capacity_bytes && cap < (1u << 30)) {
			cap <<= 1;
		}
		c.capacity_bytes = cap;
		return c;
	}
	uint8_t* Bytes() noexcept { return reinterpret_cast<uint8_t*>(m_buf.data()); }
	bool HasSpace(uint32_t total) noexcept {
		uint64_t tail = m_tail_pub.load(std::memory_order_seq_cst);
		m_tail_ops_cache = m_executed.load(std::memory_order_seq_cst);
		return m_cfg.capacity_bytes - (m_head - tail) >= total;
	}

	RingConfig            m_cfg;
	uint32_t              m_mask;
	std::vector<uint64_t> m_buf;
	RingStats             m_stats;
	// producer
	alignas(128) uint64_t m_head = 0;
	uint64_t              m_emitted = 0;
	uint64_t              m_tail_ops_cache = 0;
	// published by the producer
	alignas(128) std::atomic<uint64_t> m_head_pub {0};
	// consumer
	alignas(128) uint64_t m_tail = 0;
	uint64_t              m_head_cache = 0;
	uint32_t              m_peeked = 0;
	uint64_t              m_tail_ops_cache_c = 0;
	// published by the consumer
	alignas(128) std::atomic<uint64_t> m_tail_pub {0};
	std::atomic<uint64_t>              m_executed {0};
	std::atomic<uint64_t>              m_answered {0};
	uint64_t                           m_answer_value = 0; // written before m_answered (seq_cst)
	std::atomic<uint64_t>              m_started {0}, m_handoff_done {0};
	std::atomic<bool>                  m_stopping {false};
	Signal                             m_progress; // the producer waits on it (consumer progress)
	Signal                             m_work;     // the consumer waits on it (ops published)
};

// The intake of the parser thread: admission-ordered items handed over under one short lock. Push is what the game's Submit
// calls (never parses); the parser thread Pops, parking while there is none.
template <typename Item>
class Intake {
public:
	void Push(const Item& item) {
		{
			LockGuard g(m_lock);
			m_items.push_back(item);
		}
		m_signal.Notify();
	}
	// False: stopped and empty.
	bool Pop(Item& out, uint64_t spin_ns = 0) {
		for (;;) {
			{
				LockGuard g(m_lock);
				if (!m_items.empty()) {
					out = m_items.front();
					m_items.pop_front();
					return true;
				}
			}
			if (m_stop.load(std::memory_order_acquire)) {
				return false;
			}
			WaitPolicy p;
			p.spin_ns = spin_ns;
			(void)m_signal.Wait([&] { return m_stop.load(std::memory_order_seq_cst) || Size() != 0; },
			                    [&] { return false; }, p);
		}
	}
	void Stop() noexcept { m_stop.store(true, std::memory_order_seq_cst); m_signal.Notify(); }
	[[nodiscard]] size_t Size() { LockGuard g(m_lock); return m_items.size(); }
private:
	UnfairLock         m_lock;
	std::deque<Item>   m_items;
	std::atomic<bool>  m_stop {false};
	Signal             m_signal;
};

} // namespace Keel::Cp

#endif // KEEL_CP_OPRING_H_
