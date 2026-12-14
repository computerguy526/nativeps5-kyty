// SPDX-License-Identifier: GPL-2.0-only
// Owner: part sched. The two dedicated pthreads of keel_cp (keel:cp-parse = Role::Parser, keel:cp-rec = Role::Recorder1; never
// GCD queues: the recorder is the renderer's recording thread, the real-time governor is a per-thread policy), role application
// through keel-diag's KEEL_QOS_ROLES table (keel/threads.h), and os_signpost intervals behind KEEL_SIGNPOSTS. Implementation: threads.mm.
#ifndef KEEL_CP_THREADS_H_
#define KEEL_CP_THREADS_H_

#include <atomic>
#include <cstdint>

#include "keel/threads.h"

namespace Keel::Cp {

// Applies `role` to the calling thread. Default: Keel::Threads::ApplyRole when keel_diag is linked (weak reference), else
// nothing. Tests replace it to see which role a thread asked for.
using RoleApplier = void (*)(Keel::Threads::Role role, const char* thread_name);
void SetRoleApplier(RoleApplier fn) noexcept;

class CpThread {
public:
	CpThread() = default;
	CpThread(const CpThread&) = delete;
	CpThread& operator=(const CpThread&) = delete;
	~CpThread();
	// Starts a pthread named `name` that applies `role` and runs fn(arg). False: the thread could not be created.
	bool Start(Keel::Threads::Role role, const char* name, void (*fn)(void*), void* arg, uint32_t stack_kb = 4096);
	void Join();
	[[nodiscard]] bool Joinable() const noexcept { return m_started; }
private:
	void*    m_thread = nullptr; // pthread_t
	bool     m_started = false;
};

enum class Sp : uint8_t { Submission, Slice, Wait, Flush, Frame, Label, EopInterrupt, Flip, BadPacket, Count };
extern std::atomic<bool> g_signposts;           // KEEL_SIGNPOSTS, set by SignpostsEnable
void SignpostsEnable(bool on) noexcept;
[[nodiscard]] inline bool SignpostsOn() noexcept { return g_signposts.load(std::memory_order_relaxed); }
// Intervals (Submission, Slice, Wait, Flush, Frame) and events (the rest); a, b: two numbers shown in the signpost
// (queue + sequence, reason + address ...). Begin returns an id for End (0: signposts are off, End does nothing).
uint64_t SignpostBegin(Sp kind, uint64_t a, uint64_t b) noexcept;
void     SignpostEnd(Sp kind, uint64_t id) noexcept;
void     SignpostEvent(Sp kind, uint64_t a, uint64_t b) noexcept;

class SignpostScope {
public:
	SignpostScope(Sp kind, uint64_t a = 0, uint64_t b = 0) noexcept: m_kind(kind), m_id(SignpostsOn() ? SignpostBegin(kind, a, b) : 0) {}
	~SignpostScope() { if (m_id != 0) SignpostEnd(m_kind, m_id); }
	SignpostScope(const SignpostScope&) = delete;
	SignpostScope& operator=(const SignpostScope&) = delete;
private:
	Sp       m_kind;
	uint64_t m_id;
};

} // namespace Keel::Cp

#endif // KEEL_CP_THREADS_H_
