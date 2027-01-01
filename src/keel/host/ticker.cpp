#include "keel/host/ticker.h"

#include <atomic>
#include <chrono>
#include <thread>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <pthread.h>
#endif

namespace Keel::Host {

struct Ticker::Impl {
	TickerConfig          cfg;
	std::function<void()> tick;
	std::atomic<uint64_t> ticks {0};
	std::atomic<bool>     running {false};
#if defined(__APPLE__)
	dispatch_queue_t  queue  = nullptr;
	dispatch_source_t source = nullptr;
	dispatch_semaphore_t cancelled = nullptr;
	static void OnTick(void* ctx) {
		auto* self = static_cast<Impl*>(ctx);
		self->tick();
		self->ticks.fetch_add(1, std::memory_order_relaxed);
	}
	static void OnCancel(void* ctx) { dispatch_semaphore_signal(static_cast<Impl*>(ctx)->cancelled); }
	static qos_class_t QosOf(Qos q) {
		switch (q) {
			case Qos::UserInteractive: return QOS_CLASS_USER_INTERACTIVE;
			case Qos::UserInitiated: return QOS_CLASS_USER_INITIATED;
			case Qos::Utility: return QOS_CLASS_UTILITY;
			case Qos::Background: return QOS_CLASS_BACKGROUND;
			default: return QOS_CLASS_DEFAULT;
		}
	}
#else
	std::thread th;
	std::atomic<bool> stop {false};
#endif
};

Ticker::Ticker(TickerConfig cfg, std::function<void()> tick): m(std::make_unique<Impl>()) {
	m->cfg  = cfg;
	m->tick = std::move(tick);
}
Ticker::~Ticker() { Stop(); }

bool     Ticker::Running() const { return m->running.load(std::memory_order_acquire); }
uint64_t Ticker::Ticks() const { return m->ticks.load(std::memory_order_relaxed); }

#if defined(__APPLE__)
void Ticker::Start() {
	if (m->running.exchange(true)) return;
	dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, Impl::QosOf(m->cfg.qos), 0);
	m->queue     = dispatch_queue_create(m->cfg.label, attr);
	m->cancelled = dispatch_semaphore_create(0);
	m->source    = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, m->queue);
	dispatch_set_context(m->source, m.get());
	dispatch_source_set_event_handler_f(m->source, &Impl::OnTick);
	dispatch_source_set_cancel_handler_f(m->source, &Impl::OnCancel);
	dispatch_source_set_timer(m->source, dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(m->cfg.period_ns)), m->cfg.period_ns,
	                          m->cfg.leeway_ns);
	dispatch_resume(m->source);
}
void Ticker::Stop() {
	if (!m->running.exchange(false)) return;
	dispatch_source_cancel(m->source);
	dispatch_semaphore_wait(m->cancelled, DISPATCH_TIME_FOREVER); // the cancel handler runs after the last tick
	dispatch_sync_f(m->queue, nullptr, [](void*) {});            // and the queue is drained
	dispatch_release(m->source);
	dispatch_release(m->queue);
	dispatch_release(m->cancelled);
	m->source = nullptr; m->queue = nullptr; m->cancelled = nullptr;
}
#else
void Ticker::Start() {
	if (m->running.exchange(true)) return;
	m->stop = false;
	m->th   = std::thread([this] {
		auto next = std::chrono::steady_clock::now();
		while (!m->stop.load(std::memory_order_acquire)) {
			next += std::chrono::nanoseconds(m->cfg.period_ns);
			std::this_thread::sleep_until(next);
			if (m->stop.load(std::memory_order_acquire)) break;
			m->tick();
			m->ticks.fetch_add(1, std::memory_order_relaxed);
		}
	});
}
void Ticker::Stop() {
	if (!m->running.exchange(false)) return;
	m->stop = true;
	if (m->th.joinable()) m->th.join();
}
#endif

} // namespace Keel::Host
