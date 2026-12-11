// SPDX-License-Identifier: GPL-2.0-only
// Owner: part sched. Parking primitive, dedicated threads, signposts (Objective-C++ file: system headers only; no GCD).
#include "keel/cp/cp_threads.h"
#include "keel/cp/park.h"

#include <condition_variable>
#include <errno.h>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <time.h>

#include <os/log.h>
#include <os/signpost.h>
#include <os/os_sync_wait_on_address.h>

namespace Keel::Cp {

// ---- parking -----------------------------------------------------------------------------------------------------------
namespace {

// The fallback: a small parking lot of mutex + condition variable buckets keyed by the word's address. The waiter re-checks the
// value under the bucket lock; a waker changes the value first and then takes the bucket lock to notify, so no wake is lost.
struct Bucket { std::mutex m; std::condition_variable cv; };
Bucket g_buckets[64];
Bucket& BucketOf(const void* p) { return g_buckets[(reinterpret_cast<uintptr_t>(p) >> 6) % 64]; }

bool OsSyncAvailable() {
	if (@available(macOS 14.4, *)) {
		return true;
	}
	return false;
}

ParkImpl Choose() {
	const char* v = std::getenv("KEEL_CP_PARK");
	if (v != nullptr && std::strcmp(v, "cv") == 0) {
		return ParkImpl::CondVar;
	}
	return OsSyncAvailable() ? ParkImpl::OsSync : ParkImpl::CondVar;
}

std::atomic<uint8_t>& ImplCell() {
	static std::atomic<uint8_t> cell {static_cast<uint8_t>(Choose())};
	return cell;
}

} // namespace

ParkImpl ParkImplementation() noexcept { return static_cast<ParkImpl>(ImplCell().load(std::memory_order_relaxed)); }

bool ParkSelect(ParkImpl impl) noexcept {
	if (impl == ParkImpl::OsSync && !OsSyncAvailable()) {
		return false;
	}
	ImplCell().store(static_cast<uint8_t>(impl), std::memory_order_relaxed);
	return true;
}

ParkCounters& ParkStats() noexcept {
	static ParkCounters c;
	return c;
}

bool ParkWait(const std::atomic<uint32_t>& w, uint32_t expected, uint64_t timeout_ns) noexcept {
	ParkStats().waits.fetch_add(1, std::memory_order_relaxed);
	if (w.load(std::memory_order_seq_cst) != expected) {
		return true;
	}
	if (ParkImplementation() == ParkImpl::OsSync) {
		if (@available(macOS 14.4, *)) {
			void* addr = const_cast<std::atomic<uint32_t>*>(&w);
			int   rc;
			if (timeout_ns == 0) {
				rc = os_sync_wait_on_address(addr, expected, sizeof(uint32_t), OS_SYNC_WAIT_ON_ADDRESS_NONE);
			} else {
				rc = os_sync_wait_on_address_with_timeout(addr, expected, sizeof(uint32_t), OS_SYNC_WAIT_ON_ADDRESS_NONE,
				                                          OS_CLOCK_MACH_ABSOLUTE_TIME, timeout_ns);
				if (rc < 0 && errno == ETIMEDOUT) {
					ParkStats().timeouts.fetch_add(1, std::memory_order_relaxed);
					return false;
				}
			}
			return true; // woken, value changed (EINTR / EFAULT-like: the caller re-checks)
		}
	}
	Bucket& b = BucketOf(&w);
	std::unique_lock lock(b.m);
	if (w.load(std::memory_order_seq_cst) != expected) {
		return true;
	}
	if (timeout_ns == 0) {
		b.cv.wait(lock);
		return true;
	}
	if (b.cv.wait_for(lock, std::chrono::nanoseconds(timeout_ns)) == std::cv_status::timeout &&
	    w.load(std::memory_order_seq_cst) == expected) {
		ParkStats().timeouts.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	return true;
}

void ParkWake(const std::atomic<uint32_t>& w, bool all) noexcept {
	ParkStats().wakes.fetch_add(1, std::memory_order_relaxed);
	if (ParkImplementation() == ParkImpl::OsSync) {
		if (@available(macOS 14.4, *)) {
			void* addr = const_cast<std::atomic<uint32_t>*>(&w);
			if (all) {
				(void)os_sync_wake_by_address_all(addr, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_NONE);
			} else {
				(void)os_sync_wake_by_address_any(addr, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_NONE);
			}
			return;
		}
	}
	Bucket& b = BucketOf(&w);
	{ std::lock_guard lock(b.m); } // orders against a waiter between its re-check and its wait
	b.cv.notify_all();
}

// ---- threads -----------------------------------------------------------------------------------------------------------
} // namespace Keel::Cp

namespace Keel::Threads {
Applied ApplyRole(Role role, const char* thread_name, Getter get) __attribute__((weak_import));
}

namespace Keel::Cp {
namespace {
std::atomic<RoleApplier> g_applier {nullptr};
std::atomic<bool>        g_applier_set {false};

struct Boot { Keel::Threads::Role role; const char* name; void (*fn)(void*); void* arg; };

void* ThreadMain(void* p) {
	Boot b = *static_cast<Boot*>(p);
	delete static_cast<Boot*>(p);
	pthread_setname_np(b.name);
	if (g_applier_set.load(std::memory_order_acquire)) {
		if (RoleApplier a = g_applier.load(std::memory_order_acquire)) {
			a(b.role, b.name);
		}
	} else if (&Keel::Threads::ApplyRole != nullptr) {
		(void)Keel::Threads::ApplyRole(b.role, b.name, nullptr); // KEEL_QOS_ROLES=1 only; 0 touches nothing
	}
	b.fn(b.arg);
	if (&Keel::Threads::LeaveWorkgroup != nullptr) {
		(void)Keel::Threads::LeaveWorkgroup();
	}
	return nullptr;
}
} // namespace

void SetRoleApplier(RoleApplier fn) noexcept {
	g_applier.store(fn, std::memory_order_release);
	g_applier_set.store(true, std::memory_order_release);
}

CpThread::~CpThread() { Join(); }

bool CpThread::Start(Keel::Threads::Role role, const char* name, void (*fn)(void*), void* arg, uint32_t stack_kb) {
	if (m_started) {
		return false;
	}
	pthread_attr_t attr;
	pthread_attr_init(&attr);
	pthread_attr_setstacksize(&attr, static_cast<size_t>(stack_kb) * 1024u);
	auto*     boot = new Boot {role, name, fn, arg};
	pthread_t t;
	const int rc = pthread_create(&t, &attr, ThreadMain, boot);
	pthread_attr_destroy(&attr);
	if (rc != 0) {
		delete boot;
		return false;
	}
	m_thread  = reinterpret_cast<void*>(t);
	m_started = true;
	return true;
}

void CpThread::Join() {
	if (m_started) {
		pthread_join(reinterpret_cast<pthread_t>(m_thread), nullptr);
		m_started = false;
	}
}

// ---- signposts ---------------------------------------------------------------------------------------------------------
std::atomic<bool> g_signposts {false};
void SignpostsEnable(bool on) noexcept { g_signposts.store(on, std::memory_order_relaxed); }

namespace {
os_log_t Log() {
	static os_log_t log = os_log_create("org.nps5.keel", "cp");
	return log;
}
} // namespace

uint64_t SignpostBegin(Sp kind, uint64_t a, uint64_t b) noexcept {
	if (!SignpostsOn()) {
		return 0;
	}
	const os_signpost_id_t id = os_signpost_id_generate(Log());
	switch (kind) {
		case Sp::Submission: os_signpost_interval_begin(Log(), id, "submission", "queue %llu seq %llu", a, b); break;
		case Sp::Slice: os_signpost_interval_begin(Log(), id, "slice", "queue %llu seq %llu", a, b); break;
		case Sp::Wait: os_signpost_interval_begin(Log(), id, "wait", "reason %llu addr %llx", a, b); break;
		case Sp::Flush: os_signpost_interval_begin(Log(), id, "flush", "cause %llu n %llu", a, b); break;
		case Sp::Frame: os_signpost_interval_begin(Log(), id, "frame", "n %llu", a); break;
		default: return 0;
	}
	return id;
}

void SignpostEnd(Sp kind, uint64_t id) noexcept {
	if (id == 0) {
		return;
	}
	switch (kind) {
		case Sp::Submission: os_signpost_interval_end(Log(), id, "submission"); break;
		case Sp::Slice: os_signpost_interval_end(Log(), id, "slice"); break;
		case Sp::Wait: os_signpost_interval_end(Log(), id, "wait"); break;
		case Sp::Flush: os_signpost_interval_end(Log(), id, "flush"); break;
		case Sp::Frame: os_signpost_interval_end(Log(), id, "frame"); break;
		default: break;
	}
}

void SignpostEvent(Sp kind, uint64_t a, uint64_t b) noexcept {
	if (!SignpostsOn()) {
		return;
	}
	switch (kind) {
		case Sp::Label: os_signpost_event_emit(Log(), OS_SIGNPOST_ID_EXCLUSIVE, "label", "addr %llx value %llu", a, b); break;
		case Sp::EopInterrupt: os_signpost_event_emit(Log(), OS_SIGNPOST_ID_EXCLUSIVE, "eop-int", "event %llu ctx %llu", a, b); break;
		case Sp::Flip: os_signpost_event_emit(Log(), OS_SIGNPOST_ID_EXCLUSIVE, "flip", "request %llu %llu", a, b); break;
		case Sp::BadPacket: os_signpost_event_emit(Log(), OS_SIGNPOST_ID_EXCLUSIVE, "bad-packet", "queue %llu word %llx", a, b); break;
		default: break;
	}
}

} // namespace Keel::Cp
