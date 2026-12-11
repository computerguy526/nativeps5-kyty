// SPDX-License-Identifier: GPL-2.0-only
// Keel thread-role table (src/keel/diag/threads.cpp).
#include "check.h"
#include "keel/cfg.h"
#include "keel/threads.h"

#include <pthread.h>
#include <pthread/qos.h>
#include <atomic>
#include <mutex>
#include <cstring>
#include <thread>
#include <vector>

#include <map>
#include <set>

using namespace Keel::Threads;

static std::map<std::string, std::string> g_env;
static const char* Get(const char* n) {
	auto it = g_env.find(n);
	return it == g_env.end() ? nullptr : it->second.c_str();
}

// A synthetic thread runs `fn` and its result comes back; the thread leaves its workgroup before it ends.
template <typename F>
static auto OnThread(F&& fn) {
	decltype(fn()) result {};
	std::thread t([&] { result = fn(); Keel::Threads::LeaveWorkgroup(); });
	t.join();
	return result;
}

struct Seen {
	Applied a;
	Qos     before = Qos::Unspecified, after = Qos::Unspecified;
};

static Seen Run(Role role, Getter get) {
	return OnThread([&] {
		Seen s;
		s.before = CurrentQos();
		s.a      = ApplyRole(role, "keel-synth", get);
		s.after  = CurrentQos();
		return s;
	});
}

// Fake workgroup calls: count joins and leaves per workgroup pointer, hand out tokens, and refuse a second join of a thread.
static std::atomic<int> g_joins {0}, g_leaves {0};
static int FakeJoin(void* wg, void* token) {
	if (wg == nullptr || token == nullptr) return 22;
	std::memcpy(token, "fake-token", 11);
	g_joins++;
	return 0;
}
static void FakeLeave(void* wg, void* token) {
	if (wg != nullptr && token != nullptr && std::memcmp(token, "fake-token", 11) == 0) g_leaves++;
}
static int g_fake_group; // a pointer to hand over; never dereferenced

static void RolesTests() {
	g_env.clear();
	const WorkgroupOps fake = {FakeJoin, FakeLeave};
	SetWorkgroupOps(&fake);
	SetFrameWorkgroup(&g_fake_group);
	// Switch off (the default): nothing is touched on any role - no class, no join, no name.
	CHECK(!RolesEnabled(Get));
	for (unsigned i = 0; i < static_cast<unsigned>(Role::Count); i++) {
		const auto s = Run(static_cast<Role>(i), Get);
		CHECK(!s.a.enabled && !s.a.qos && !s.a.joined);
		CHECK(s.before == s.after);
	}
	CHECK(!Apply(Role::Recorder1));
	CHECK(Qos::Unspecified == OnThread([] { Apply(Role::Recorder1); return CurrentQos(); }));
	CHECK_EQ(g_joins.load(), 0); // not a single join with a workgroup at hand
	g_env["KEEL_QOS_ROLES"] = "0";
	CHECK(!RolesEnabled(Get));

	// Switch on: the class of the role lands on the thread; the frame roles join the host's workgroup.
	g_env["KEEL_QOS_ROLES"] = "1";
	CHECK(RolesEnabled(Get));
	struct Want { Role role; Qos qos; bool joins; };
	const Want want[] = {
	    {Role::Recorder1, Qos::UserInteractive, true}, {Role::Recorder2, Qos::UserInteractive, true},
	    {Role::Completion, Qos::UserInteractive, true}, {Role::Parser, Qos::UserInitiated, true},
	    {Role::Compile, Qos::Utility, false},           {Role::Io, Qos::Utility, false},
	    {Role::Diag, Qos::Background, false},
	};
	int expect_joins = 0;
	for (const auto& w: want) {
		const auto s = Run(w.role, Get);
		CHECK(s.a.enabled);
		CHECK(s.a.qos);
		CHECK(s.a.wanted == w.qos);
		CHECK(s.after == w.qos);          // the thread really runs at that class
		CHECK_EQ(s.a.joined, w.joins);
		CHECK_EQ(JoinsFrameWorkgroup(w.role), w.joins);
		expect_joins += w.joins ? 1 : 0;
	}
	CHECK_EQ(g_joins.load(), expect_joins);
	CHECK_EQ(g_leaves.load(), expect_joins); // each synthetic thread left before it ended
	// Roles made elsewhere are never applied from here, even with the switch on.
	for (Role r: {Role::GuestMain, Role::GuestWorker, Role::AgcCaller, Role::HostMain}) {
		const auto s = Run(r, Get);
		CHECK(s.a.enabled && !s.a.qos && !s.a.joined);
		CHECK(s.before == s.after);
	}
	// Overrides and the kill switch still rule; QoS only without the workgroup word.
	g_env["KEEL_QOS_RECORDER1"] = "initiated";
	CHECK(Run(Role::Recorder1, Get).after == Qos::UserInitiated);
	g_env.erase("KEEL_QOS_RECORDER1");
	const int j0 = g_joins.load();
	g_env["KEEL_QOS_WORKGROUP"] = "0";
	{
		const auto s = Run(Role::Recorder1, Get);
		CHECK(s.a.qos && !s.a.joined);
		CHECK_EQ(g_joins.load(), j0);
	}
	g_env.erase("KEEL_QOS_WORKGROUP");
	g_env["NPS5_THREAD_QOS"] = "0";
	{
		const auto s = Run(Role::Recorder1, Get);
		CHECK(s.a.enabled && !s.a.qos && !s.a.joined);
		CHECK(s.before == s.after);
		CHECK_EQ(g_joins.load(), j0);
	}
	g_env.erase("NPS5_THREAD_QOS");
	// No workgroup handed over: QoS is applied, nothing is joined (macOS makes none of its own).
	SetFrameWorkgroup(nullptr);
	CHECK(!HasFrameWorkgroup());
	{
		const auto s = Run(Role::Recorder1, Get);
		CHECK(s.a.qos && !s.a.joined);
		CHECK_EQ(g_joins.load(), j0);
	}
	SetFrameWorkgroup(&g_fake_group);
	CHECK(HasFrameWorkgroup());

	// A second ApplyRole on one thread does not join twice; leaving works once; a refusing join is reported as not joined.
	const bool ok = OnThread([&] {
		const auto a = ApplyRole(Role::Recorder1, nullptr, Get);
		const auto b = ApplyRole(Role::Recorder1, nullptr, Get);
		const bool left  = LeaveWorkgroup();
		const bool again = LeaveWorkgroup();
		return a.joined && !b.joined && left && !again;
	});
	CHECK(ok);
	const WorkgroupOps refuse = {[](void*, void*) -> int { return 17; }, [](void*, void*) {}};
	SetWorkgroupOps(&refuse);
	{
		const auto s = Run(Role::Recorder1, Get);
		CHECK(s.a.qos && !s.a.joined); // a failed join leaves the QoS in place
	}
	SetWorkgroupOps(&fake);
	// Many threads at once.
	const int j1 = g_joins.load(), l1 = g_leaves.load();
	std::atomic<int> good {0};
	std::vector<std::thread> ts;
	for (int i = 0; i < 8; i++) {
		ts.emplace_back([&, i] {
			const auto a = ApplyRole(i % 2 ? Role::Recorder1 : Role::Completion, nullptr, Get);
			if (a.qos && a.joined && CurrentQos() == Qos::UserInteractive) good++;
			LeaveWorkgroup();
		});
	}
	for (auto& t: ts) t.join();
	CHECK_EQ(good.load(), 8);
	CHECK_EQ(g_joins.load() - j1, 8);
	CHECK_EQ(g_leaves.load() - l1, 8);

	// One line per role, once, says what was applied (so a run log proves the switch took effect).
	static std::vector<std::string> lines;
	static std::mutex lm;
	lines.clear();
	SetRoleLog([](const std::string& l) { std::lock_guard<std::mutex> g(lm); lines.push_back(l); });
	SetFrameWorkgroup(&g_fake_group);
	SetWorkgroupOps(&fake);
	g_env["KEEL_QOS_ROLES"] = "1";
	Run(Role::Recorder1, Get);
	Run(Role::Recorder1, Get); // the second is silent
	Run(Role::Compile, Get);
	CHECK_EQ(lines.size(), 2u);
	CHECK_EQ(lines[0], "[keel-qos] recorder1: user-interactive (was default), workgroup joined\n");
	CHECK_EQ(lines[1], "[keel-qos] compile: utility (was default), workgroup not for this role\n");
	g_env["KEEL_QOS_ROLES"] = "0";
	lines.clear();
	SetRoleLog([](const std::string& l) { std::lock_guard<std::mutex> g(lm); lines.push_back(l); });
	Run(Role::Parser, Get); // switch off: silent
	CHECK(lines.empty());
	// "was" is the class the thread had; a role that leaves the class alone says so.
	lines.clear();
	SetRoleLog([](const std::string& l) { std::lock_guard<std::mutex> g(lm); lines.push_back(l); });
	g_env["KEEL_QOS_ROLES"] = "1";
	OnThread([&] { pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0); ApplyRole(Role::Recorder2, nullptr, Get); return 0; });
	OnThread([&] { ApplyRole(Role::GuestMain, nullptr, Get); return 0; });
	CHECK_EQ(lines.size(), 2u);
	CHECK_EQ(lines[0], "[keel-qos] recorder2: user-interactive (was user-initiated), workgroup joined\n");
	CHECK_EQ(lines[1], "[keel-qos] guest-main: unchanged (default), workgroup not for this role\n");
	SetRoleLog([](const std::string&) {});
	g_env["KEEL_QOS_ROLES"] = "1";
	// KEEL_QOS_WORKGROUP modes.
	g_env.clear();
	CHECK(WorkgroupModeOf(Get) == WorkgroupMode::Host);
	g_env["KEEL_QOS_WORKGROUP"] = "0";
	CHECK(WorkgroupModeOf(Get) == WorkgroupMode::Off);
	g_env["KEEL_QOS_WORKGROUP"] = "1";
	CHECK(WorkgroupModeOf(Get) == WorkgroupMode::Host);
	g_env["KEEL_QOS_WORKGROUP"] = "audio";
	CHECK(WorkgroupModeOf(Get) == WorkgroupMode::Audio);
	g_env["KEEL_QOS_WORKGROUP"] = "";
	CHECK(WorkgroupModeOf(Get) == WorkgroupMode::Host);
	g_env["KEEL_QOS_ROLES"] = "1";
	{
		// Audio mode: with no host workgroup, a frame role joins the audio device's (when this machine has one), with the fake ops.
		SetFrameWorkgroup(nullptr);
		SetWorkgroupOps(&fake);
		g_env["KEEL_QOS_WORKGROUP"] = "audio";
		const bool have = AudioDeviceWorkgroup() != nullptr;
		const int  j2 = g_joins.load();
		const auto s = Run(Role::Recorder1, Get);
		CHECK(s.a.qos);
		CHECK_EQ(s.a.joined, have);
		CHECK_EQ(g_joins.load() - j2, have ? 1 : 0);
		// Compile and the other roles still never join.
		CHECK(!Run(Role::Compile, Get).a.joined);
		g_env.erase("KEEL_QOS_WORKGROUP");
		CHECK(!Run(Role::Recorder1, Get).a.joined); // Host mode, none handed over
	}
	// The real system calls with the real audio device workgroup, when this machine has one: join, leave, no crash.
	SetWorkgroupOps(nullptr);
	SetFrameWorkgroup(nullptr);
	if (void* wg = AudioDeviceWorkgroup(); wg != nullptr) {
		SetFrameWorkgroup(wg);
		const bool real = OnThread([&] {
			const auto a = ApplyRole(Role::Recorder1, nullptr, Get);
			const bool qos_ok = CurrentQos() == Qos::UserInteractive;
			return a.qos && qos_ok; // joined is whatever the system says for a foreign thread; the leave must not fail
		});
		CHECK(real);
		SetFrameWorkgroup(nullptr);
	} else {
		std::printf("note: no audio device workgroup here; the real join was not exercised\n");
	}

	// The switch is registered as a word with its default and a doc.
	const auto* e = Keel::Cfg::Find("KEEL_QOS_ROLES");
	CHECK(e != nullptr && std::string(e->def) == "0");
	CHECK(Keel::Cfg::Find("KEEL_QOS_WORKGROUP") != nullptr);
}

int main() {
	SetRoleLog([](const std::string&) {}); // the lines are for logs; the tests that check them set their own sink
	g_env.clear();
	// One row per role, in order, with unique stable names.
	std::set<std::string> names;
	for (unsigned i = 0; i < static_cast<unsigned>(Role::Count); i++) {
		const auto& r = Info(static_cast<Role>(i));
		CHECK(r.role == static_cast<Role>(i));
		CHECK(names.insert(r.name).second);
		CHECK(r.core != nullptr && r.source != nullptr);
	}
	// Today's classes (design 2.7).
	CHECK(Policy(Role::GuestMain, Get) == Qos::UserInteractive);
	CHECK(Policy(Role::GuestWorker, Get) == Qos::UserInitiated);
	CHECK(Policy(Role::Recorder1, Get) == Qos::UserInteractive);
	CHECK(Policy(Role::Recorder2, Get) == Qos::UserInteractive);
	CHECK(Policy(Role::Completion, Get) == Qos::UserInteractive);
	CHECK(Policy(Role::Parser, Get) == Qos::UserInitiated);
	CHECK(Policy(Role::Compile, Get) == Qos::Utility);
	CHECK(Policy(Role::Diag, Get) == Qos::Background);
	CHECK(Policy(Role::HostMain, Get) == Qos::Unspecified);
	// Roles made elsewhere are documented, not applied from here.
	CHECK(!Info(Role::GuestMain).applied && !Info(Role::GuestWorker).applied && !Info(Role::AgcCaller).applied && !Info(Role::HostMain).applied);
	CHECK(Info(Role::Recorder1).applied && Info(Role::Compile).applied);
	// A change is a switch.
	g_env["KEEL_QOS_COMPILE"] = "background";
	CHECK(Policy(Role::Compile, Get) == Qos::Background);
	g_env["KEEL_QOS_RECORDER1"] = "initiated";
	CHECK(Policy(Role::Recorder1, Get) == Qos::UserInitiated);
	g_env["KEEL_QOS_RECORDER2"] = "garbage"; // unreadable: the default
	CHECK(Policy(Role::Recorder2, Get) == Qos::UserInteractive);
	g_env["KEEL_QOS_GUEST_WORKER"] = "utility"; // names with a dash map to an underscore
	CHECK(Policy(Role::GuestWorker, Get) == Qos::Utility);
	// The kill switch wins over everything.
	g_env["NPS5_THREAD_QOS"] = "0";
	CHECK(Policy(Role::Recorder1, Get) == Qos::Unspecified);
	CHECK(Policy(Role::Compile, Get) == Qos::Unspecified);
	g_env["NPS5_THREAD_QOS"] = "1";
	CHECK(Policy(Role::Compile, Get) == Qos::Background);
	// Parsing and names round trip.
	for (auto q: {Qos::Background, Qos::Utility, Qos::UserInitiated, Qos::UserInteractive, Qos::Unspecified}) CHECK(ParseQos(QosName(q), Qos::Background) == q);
	CHECK(ParseQos("nonsense", Qos::Utility) == Qos::Utility);
	g_env.clear();
	const auto d = Describe(Get);
	CHECK(d.find("recorder1=interactive") != std::string::npos);
	CHECK(d.find("compile=utility") != std::string::npos);
	CHECK(d.find("diag=background") != std::string::npos);
	RolesTests();
	return Finish("keel_threads_tests");
}
