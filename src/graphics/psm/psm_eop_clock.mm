// psmetal: KYTY_EOP_TIMESTAMPS=cbtime on psm (psm_eop_clock.h). Defines EopTimestamps::GetMode and the members of
// EopCompletionClock the front end calls (graphicsRun.cpp RecordEopTimestamp / QueueEopTimestamp / TryDeferLabel);
// the Vulkan definitions (host_gpu/renderer/eopTimestamps.cpp) are not linked into kyty_gpu_psm. The class keeps
// its header layout; its timeline watcher is not used: completion times come from psm's command buffers.

#include "graphics/psm/psm_eop_clock.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#import <QuartzCore/QuartzCore.h>

#include "common/guestAddress.h"
#include "common/limiter.h"
#include "graphics/host_gpu/renderer/eopTimestamps.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_sync.h"

namespace Libs::Graphics {

namespace Psm::EopClock {
namespace {
TickTimes&            Times() {
	static TickTimes times;
	return times;
}
std::atomic<bool>     g_on {false};
std::atomic<uint64_t> g_noted {0};
} // namespace

bool On() noexcept {
	return g_on.load(std::memory_order_relaxed);
}

void NoteCompleted(uint64_t tick, double gpu_start, double gpu_end) noexcept {
	if (!On()) {
		return;
	}
	const double   now_s   = CACurrentMediaTime();
	const uint64_t now_ref = ::Libs::Graphics::Sync::ReadReferenceClock();
	const uint64_t end     = ToReference(now_ref, now_s, gpu_end);
	const uint64_t begin   = gpu_start > 0.0 && gpu_start <= gpu_end ? ToReference(now_ref, now_s, gpu_start) : 0;
	Times().Note(tick, begin, end);
	g_noted.fetch_add(1, std::memory_order_relaxed);
}

namespace {
// The GPU times of `tick`; unknown: begin 0 and end = now.
TickTimes::Entry TimesOf(uint64_t tick) {
	TickTimes::Entry e;
	if (!Times().Find(tick, e)) {
		e = {tick, 0, ::Libs::Graphics::Sync::ReadReferenceClock()};
	}
	return e;
}
std::atomic<uint64_t> g_unknown {0};
} // namespace
} // namespace Psm::EopClock

namespace EopTimestamps {

Mode GetMode() {
	static const Mode mode = [] {
		const char* nps5   = std::getenv("NPS5_PSM_EOP_CBTIME");
		const char* kyty   = std::getenv("KYTY_EOP_TIMESTAMPS");
		const auto  choice = Psm::EopClock::Choose(nps5, kyty);
		switch (choice) {
			case Psm::EopClock::Choice::CbTime:
				Psm::EopClock::g_on.store(true);
				Psm::Sync::SetCompletionTimes(&Psm::EopClock::NoteCompleted);
				PSM_LOG("end-of-pipe clock: GPU times of the command buffers (NPS5_PSM_EOP_CBTIME=1, as KYTY_EOP_TIMESTAMPS=cbtime; "
				        "GPUStartTime/GPUEndTime, no timestamp queries)");
				return Mode::CbTime;
			case Psm::EopClock::Choice::CbTimeLeftOut:
				PSM_LOG("end-of-pipe clock: KYTY_EOP_TIMESTAMPS=cbtime is left out on psm (NPS5_PSM_EOP_CBTIME=1 turns it on): record time");
				break;
			case Psm::EopClock::Choice::QueriesRefused:
				PSM_LOG("end-of-pipe clock: KYTY_EOP_TIMESTAMPS=%s needs timestamp queries, never on psm: record time", kyty);
				break;
			case Psm::EopClock::Choice::Unknown:
				PSM_LOG("end-of-pipe clock: KYTY_EOP_TIMESTAMPS=%s is not a mode: record time", kyty);
				break;
			case Psm::EopClock::Choice::Record: break;
		}
		return Mode::Record;
	}();
	return mode;
}

} // namespace EopTimestamps

namespace {
std::atomic<EopCompletionClock*> g_psm_clock {nullptr};
uint64_t                         NowNs() {
	return static_cast<uint64_t>(CACurrentMediaTime() * 1e9);
}
} // namespace

void EopCompletionClock::CreateGuest(GraphicContext& graphics, vk::Semaphore timeline) {
	if (g_psm_clock.load(std::memory_order_acquire) != nullptr || !EopTimestamps::CbTimeEnabled()) {
		return; // one guest scheduler has it
	}
	g_psm_clock.store(new EopCompletionClock(graphics, timeline), std::memory_order_release);
}

void EopCompletionClock::DestroyGuest(vk::Semaphore) {
	// The deferred writes of the completion runner may still use it at process exit: left alive.
}

EopCompletionClock* EopCompletionClock::Guest(vk::Semaphore) noexcept {
	return g_psm_clock.load(std::memory_order_acquire);
}

EopCompletionClock::EopCompletionClock(GraphicContext& graphics, vk::Semaphore timeline)
    : m_graphics(graphics), m_timeline(timeline) {
	m_taken.reserve(16);
}

EopCompletionClock::~EopCompletionClock() = default;

void EopCompletionClock::Queue(uint64_t tick, uint64_t address, uint64_t record_value) {
	m_queue.push_back({tick, address, record_value});
}

void EopCompletionClock::NoteDeferred(uint64_t tick, uint64_t record_value) {
	std::lock_guard lock(m_deferred_mutex);
	if (m_deferred_spans.empty() || m_deferred_spans.back().tick != tick) {
		m_deferred_spans.push_back({tick, record_value, record_value});
	} else {
		m_deferred_spans.back().last_record = record_value;
	}
}

uint64_t EopCompletionClock::DeferredValue(uint64_t tick, uint64_t record_value) {
	std::lock_guard lock(m_deferred_mutex);
	if (m_deferred_group_tick != tick || m_deferred_groups == 0) {
		// The tick's first deferred write: its command buffer has completed (and noted its GPU times).
		const auto now   = ::Libs::Graphics::Sync::ReadReferenceClock();
		uint64_t   first = record_value, last = record_value, first_tick = tick;
		bool       found = false;
		while (!m_deferred_spans.empty() && m_deferred_spans.front().tick <= tick) {
			const auto& span = m_deferred_spans.front();
			if (!found) {
				first      = span.first_record;
				first_tick = span.tick;
			}
			last  = span.last_record;
			found = true;
			m_deferred_spans.pop_front();
		}
		const auto begin = Psm::EopClock::TimesOf(first_tick);
		const auto end   = Psm::EopClock::TimesOf(tick);
		if (end.begin == 0) {
			Psm::EopClock::g_unknown.fetch_add(1, std::memory_order_relaxed);
		}
		m_deferred_group = EopTimestamps::CompletionGroup::Make(
		    Psm::EopClock::GroupStart(m_deferred_previous_end, begin.begin), first, last, std::min(end.end, now));
		m_deferred_previous_end = m_deferred_group.gpu_end;
		// KYTY_LIMITER: the GPU was busy over this group (reference-clock ticks).
		Common::Limiter::NoteGpuBusyRef(m_deferred_group.gpu_begin, m_deferred_group.gpu_end, now);
		m_deferred_group_tick = tick;
		m_deferred_groups++;
		m_deferred_span_sum += m_deferred_group.gpu_end - m_deferred_group.gpu_begin;
		constexpr uint64_t kPeriod = 1'000'000'000ull; // 10 s of reference clock
		if (m_deferred_report_at == 0) {
			m_deferred_report_at = now;
		} else if (now - m_deferred_report_at >= kPeriod) {
			const double seconds = static_cast<double>(now - m_deferred_report_at) / 1e8;
			std::fprintf(stderr,
			             "[cbtime] psm %.1f s: %" PRIu64 " groups, %" PRIu64
			             " deferred clock writes, shift mean %.2f ms max %.2f ms, group spans %.0f%% of the time, "
			             "%" PRIu64 " ticks without GPU times\n",
			             seconds, m_deferred_groups, m_deferred_writes,
			             m_deferred_writes != 0 ? static_cast<double>(m_deferred_shift_sum) /
			                                          static_cast<double>(m_deferred_writes) / 1e5
			                                    : 0.0,
			             static_cast<double>(m_deferred_shift_max) / 1e5,
			             static_cast<double>(m_deferred_span_sum) / 1e8 / seconds * 100.0,
			             Psm::EopClock::g_unknown.exchange(0, std::memory_order_relaxed));
			m_deferred_report_at = now;
			m_deferred_groups    = 1; // 0 means no group yet
			m_deferred_writes    = 0;
			m_deferred_shift_sum = 0;
			m_deferred_shift_max = 0;
			m_deferred_span_sum  = 0;
		}
	}
	const uint64_t value = m_deferred_group.Value(record_value);
	const uint64_t shift = value - record_value;
	m_deferred_writes++;
	m_deferred_shift_sum += shift;
	m_deferred_shift_max = std::max(m_deferred_shift_max, shift);
	return value;
}

void EopCompletionClock::Publish() {
	const uint64_t known = Psm::Sync::KnownGpuTick();
	if (m_queue.empty() || m_queue.front().tick > known) {
		return;
	}
	const auto start = NowNs();
	while (!m_queue.empty() && m_queue.front().tick <= known) {
		// One group per completed tick: its clock writes.
		const uint64_t tick  = m_queue.front().tick;
		size_t         count = 0;
		while (count < m_queue.size() && m_queue[count].tick == tick) {
			count++;
		}
		const auto times = Psm::EopClock::TimesOf(tick);
		if (times.begin == 0) {
			Psm::EopClock::g_unknown.fetch_add(1, std::memory_order_relaxed);
		}
		const auto group = EopTimestamps::CompletionGroup::Make(Psm::EopClock::GroupStart(m_previous_end, times.begin),
		                                                        m_queue.front().record_value,
		                                                        m_queue[count - 1u].record_value, times.end);
		for (size_t i = 0; i < count; i++) {
			const auto& entry     = m_queue[i];
			const auto  published = group.Value(entry.record_value);
			auto*       slot      = Guest::Ptr<uint64_t>(entry.address);
			// The guest may have reused the slot since (a ring of timer slots): keep its value.
			uint64_t current = 0;
			std::memcpy(&current, slot, sizeof(current));
			if (current != entry.record_value) {
				m_skipped++;
				continue;
			}
			std::memcpy(slot, &published, sizeof(published));
			m_rewritten++;
			const auto shift = published - entry.record_value;
			m_shift_sum += shift;
			m_shift_max = std::max(m_shift_max, shift);
		}
		m_groups++;
		m_gpu_span_sum += group.gpu_end - group.gpu_begin;
		m_previous_end = group.gpu_end;
		m_queue.erase(m_queue.begin(), m_queue.begin() + static_cast<std::ptrdiff_t>(count));
	}
	Report(start);
}

// One line per 10 s: how far the published values are from record time, and the GPU busy share they imply.
void EopCompletionClock::Report(uint64_t now) {
	constexpr uint64_t kPeriodNs = 10'000'000'000ull;
	if (m_report_at == 0) {
		m_report_at = now;
		return;
	}
	if (now - m_report_at < kPeriodNs) {
		return;
	}
	const double seconds = static_cast<double>(now - m_report_at) / 1e9;
	std::fprintf(stderr,
	             "[cbtime] psm %.1f s: %" PRIu64 " groups, %" PRIu64 " clock writes rewritten, %" PRIu64
	             " kept (guest rewrote), shift mean %.2f ms max %.2f ms, group spans %.0f%% of the time, %" PRIu64
	             " command buffers timed\n",
	             seconds, m_groups, m_rewritten, m_skipped,
	             m_rewritten != 0 ? static_cast<double>(m_shift_sum) / static_cast<double>(m_rewritten) / 1e5 : 0.0,
	             static_cast<double>(m_shift_max) / 1e5, static_cast<double>(m_gpu_span_sum) / 1e8 / seconds * 100.0,
	             Psm::EopClock::g_noted.exchange(0, std::memory_order_relaxed));
	m_report_at    = now;
	m_groups       = 0;
	m_rewritten    = 0;
	m_skipped      = 0;
	m_shift_sum    = 0;
	m_shift_max    = 0;
	m_gpu_span_sum = 0;
}

} // namespace Libs::Graphics
