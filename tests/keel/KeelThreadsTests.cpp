// SPDX-License-Identifier: GPL-2.0-only
// Keel thread-role table (src/keel/diag/threads.cpp).
#include "check.h"
#include "keel/threads.h"

#include <map>
#include <set>

using namespace Keel::Threads;

static std::map<std::string, std::string> g_env;
static const char* Get(const char* n) {
	auto it = g_env.find(n);
	return it == g_env.end() ? nullptr : it->second.c_str();
}

int main() {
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
	// Apply on a role that is not ours to apply does nothing; on one that is, it may set a class (macOS) without failing.
	CHECK(!Apply(Role::GuestMain));
	(void)Apply(Role::Diag, "keel-test");
	return Finish("keel_threads_tests");
}
