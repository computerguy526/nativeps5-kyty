// SPDX-License-Identifier: GPL-2.0-only
// KEEL_CP_HOST_THREADS: keel_cp's parser and recorder threads take the host's start-up steps in Kyty's order (priority, role,
// placement: GuestGpu::ThreadRun / Sequencer::Run), on the new thread, before the thread's body runs. Synthetic only.
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../check.h"
#include "keel/cp/cp_threads.h"
#include "keel/cp/host_threads.h"

using namespace Keel::Cp;
using Keel::Threads::Role;

namespace {
std::mutex               g_m;
std::vector<std::string> g_log;
std::vector<std::thread::id> g_ids;
void Log(const std::string& s) { std::lock_guard l(g_m); g_log.push_back(s); g_ids.push_back(std::this_thread::get_id()); }
void Clear() { std::lock_guard l(g_m); g_log.clear(); g_ids.clear(); }
std::string Joined() { std::lock_guard l(g_m); std::string s; for (auto& x : g_log) s += x + ";"; return s; }

const HostThreadOps kOps {
    [] { Log("raise"); },
    [](Role r, const char* n) { Log(std::string("role ") + std::to_string(static_cast<int>(r)) + " " + (n ? n : "-")); },
    [] { Log("place-cp"); },
    [] { Log("place-parser"); },
};

void TestOrder() {
	Clear(); ApplyHostThread(kOps, Role::Recorder1, "keel:cp-rec");
	CHECK_EQ(Joined(), "raise;role " + std::to_string(static_cast<int>(Role::Recorder1)) + " keel:cp-rec;place-cp;");
	Clear(); ApplyHostThread(kOps, Role::Parser, "keel:cp-parse");
	CHECK_EQ(Joined(), "raise;role " + std::to_string(static_cast<int>(Role::Parser)) + " keel:cp-parse;place-parser;");
	// not a CP thread: the role table alone, no CP priority or placement
	Clear(); ApplyHostThread(kOps, Role::Completion, "x");
	CHECK_EQ(Joined(), "role " + std::to_string(static_cast<int>(Role::Completion)) + " x;");
}

void TestNullOps() {
	Clear(); ApplyHostThread(HostThreadOps {}, Role::Recorder1, "keel:cp-rec");
	CHECK(Joined().empty());
	HostThreadOps only; only.place_cp = [] { Log("place-cp"); };
	Clear(); ApplyHostThread(only, Role::Recorder1, nullptr);
	CHECK_EQ(Joined(), "place-cp;");
}

// Through CpThread: on the new thread, before its body.
void TestOnThread() {
	SetRoleApplier([](Role r, const char* n) { ApplyHostThread(kOps, r, n); });
	for (Role role : {Role::Recorder1, Role::Parser}) {
		Clear();
		CpThread t;
		CHECK(t.Start(role, role == Role::Parser ? "keel:cp-parse" : "keel:cp-rec", [](void*) { Log("body"); }, nullptr));
		t.Join();
		std::lock_guard l(g_m);
		CHECK_EQ(g_log.size(), size_t {4});
		if (g_log.size() == 4) {
			CHECK_EQ(g_log[0], std::string("raise"));
			CHECK_EQ(g_log[3], std::string("body"));
			CHECK_EQ(g_log[2], std::string(role == Role::Parser ? "place-parser" : "place-cp"));
			for (auto& id : g_ids) CHECK(id == g_ids[3] && id != std::this_thread::get_id());
		}
	}
	// KEEL_CP_HOST_THREADS=0: no applier installed by the host (null = nothing applied)
	SetRoleApplier(nullptr);
	Clear();
	CpThread t;
	CHECK(t.Start(Role::Recorder1, "keel:cp-rec", [](void*) { Log("body"); }, nullptr));
	t.Join();
	CHECK_EQ(Joined(), "body;");
}
} // namespace

int main() {
	TestOrder();
	TestNullOps();
	TestOnThread();
	return Finish("cp_host_threads_test");
}
