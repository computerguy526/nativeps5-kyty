// nps5 kytyone: one Kyty for ASTRO (PPSA21564), SAROS (PPSA07631) and Sons of Sparta (PPSA28997).
// Header-only checks run on every merge step (tests/one/run_one_tests.sh):
//  (a) the seam export table (hybrid/kytyGpuNids.inc) has every graphics NID each title imports;
//  (b) title switches are off when their variable is unset, empty or "0";
//  (e) title-specific pure functions (SAROS hand-picked shader list) without a GPU.
// A title's list is enforced once its line is merged: KYTY_ONE_REQUIRE_<TITLE>=1 below.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

#ifndef KYTY_ONE_REQUIRE_SAROS
#define KYTY_ONE_REQUIRE_SAROS 1
#endif
#ifndef KYTY_ONE_REQUIRE_SPARTA
#define KYTY_ONE_REQUIRE_SPARTA 1
#endif
#ifndef KYTY_ONE_REQUIRE_PPSA34056
#define KYTY_ONE_REQUIRE_PPSA34056 1
#endif

#include "graphics/host_gpu/renderer/cache/unmapDrainDecision.h"
#include "hybrid/kytyLogConsole.h"

#if __has_include("graphics/shader/recompiler/sarosHandShaders.h")
#include "graphics/shader/recompiler/sarosHandShaders.h"
#define KYTY_ONE_HAVE_SAROS_HANDSHADERS 1
#endif

namespace {

int g_failures = 0;

void Expect(bool condition, const std::string& what) {
	if (!condition) {
		std::printf("KytyOneTests: failed: %s\n", what.c_str());
		g_failures++;
	}
}

struct Row {
	const char* nid;
	const char* library;
	const char* function;
};

#define KYTY_GPU_NID(index, nid, library, function, binding) {nid, library, function},
constexpr Row kExports[] = {
#include "hybrid/kytyGpuNids.inc"
};
#undef KYTY_GPU_NID

struct Need {
	const char* nid;
	const char* name;
};

constexpr Need kAstro[] = {
#include "one/astro_nids.inc"
};
constexpr Need kSaros[] = {
#include "one/saros_nids.inc"
};
constexpr Need kSparta[] = {
#include "one/sparta_nids.inc"
};
// Bring-up title (2026-12): its four extra exports (rows 142-145) are reached only with NPS5_KYTY_OPTIN_ROUTES=1.
constexpr Need kPpsa34056[] = {
#include "one/ppsa34056_nids.inc"
};

template <size_t N>
int CheckTitle(const char* title, const Need (&needs)[N], bool required) {
	std::set<std::string> exported;
	for (const auto& row: kExports) {
		exported.insert(row.nid);
	}
	int missing = 0;
	for (const auto& need: needs) {
		if (exported.count(need.nid) == 0) {
			missing++;
			if (required) {
				Expect(false, std::string(title) + " needs " + need.nid + " (" + need.name + "), not in kytyGpuNids.inc");
			}
		}
	}
	std::printf("KytyOneTests: %s: %zu of %zu graphics NIDs exported%s\n", title, N - missing, N, required ? "" : " (not required yet)");
	return missing;
}

void TestExportTable() {
	std::set<std::string> seen;
	for (const auto& row: kExports) {
		Expect(seen.insert(row.nid).second, std::string("duplicate export ") + row.nid);
		Expect(std::strlen(row.nid) == 11, std::string("NID length ") + row.nid);
	}
	CheckTitle("ASTRO PPSA21564", kAstro, true);
	CheckTitle("SAROS PPSA07631", kSaros, KYTY_ONE_REQUIRE_SAROS != 0);
	CheckTitle("Sparta PPSA28997", kSparta, KYTY_ONE_REQUIRE_SPARTA != 0);
	CheckTitle("PPSA34056", kPpsa34056, KYTY_ONE_REQUIRE_PPSA34056 != 0);
}

// Runs fn in a child with only `name=value` set (nullptr = unset), so function-local statics that
// cache getenv start fresh. Returns the child's bool result.
template <typename Fn>
bool InChild(const char* name, const char* value, Fn fn) {
	std::fflush(stdout);
	const pid_t pid = fork();
	if (pid == 0) {
		if (value == nullptr) {
			unsetenv(name);
		} else {
			setenv(name, value, 1);
		}
		_exit(fn() ? 1 : 0);
	}
	int status = 0;
	waitpid(pid, &status, 0);
	return WIFEXITED(status) && WEXITSTATUS(status) == 1;
}

void TestSarosHandShaders() {
#ifdef KYTY_ONE_HAVE_SAROS_HANDSHADERS
	using Libs::Graphics::ShaderRecompiler::SarosHandShader;
	constexpr uint64_t listed   = 0x9fba2edffc549531ull;
	constexpr uint64_t unlisted = 0x0123456789abcdefull;
	auto               on       = [](uint64_t h) { return [h] { return SarosHandShader(h); }; };
	Expect(!InChild("KYTY_SAROS_HANDSHADERS", nullptr, on(listed)), "SAROS hand shaders off when unset");
	Expect(!InChild("KYTY_SAROS_HANDSHADERS", "", on(listed)), "SAROS hand shaders off when empty");
	Expect(!InChild("KYTY_SAROS_HANDSHADERS", "0", on(listed)), "SAROS hand shaders off when 0");
	Expect(InChild("KYTY_SAROS_HANDSHADERS", "1", on(listed)), "SAROS hand shaders on for a listed hash");
	Expect(!InChild("KYTY_SAROS_HANDSHADERS", "1", on(unlisted)), "SAROS hand shaders never reach another title's hash");
	Expect(InChild("KYTY_SAROS_HANDSHADERS", "9fba2edffc549531", on(listed)), "subset list selects the hash");
	Expect(!InChild("KYTY_SAROS_HANDSHADERS", "a10a7fd8c1f0999c", on(listed)), "subset list excludes other hashes");
	std::printf("KytyOneTests: SAROS hand shader switch checked\n");
#else
	Expect(KYTY_ONE_REQUIRE_SAROS == 0, "sarosHandShaders.h missing after the SAROS merge");
#endif
}

// KYTY_LOG_CONSOLE: only the exact value "1" routes LOGF to stdout; every other value keeps the
// bridge's silent default.
void TestLogConsoleSwitch() {
	using Hybrid::LogConsoleRequested;
	static_assert(!LogConsoleRequested(nullptr) && LogConsoleRequested("1"));
	Expect(!LogConsoleRequested(nullptr), "log console off when unset");
	Expect(!LogConsoleRequested(""), "log console off when empty");
	Expect(!LogConsoleRequested("0"), "log console off when 0");
	Expect(!LogConsoleRequested("10"), "log console off for 10");
	Expect(!LogConsoleRequested("true"), "log console off for other words");
	Expect(LogConsoleRequested("1"), "log console on for 1");
	std::printf("KytyOneTests: log console switch checked\n");
}

// KYTY_UNMAP_DRAIN_SKIP / KYTY_UNMAP_GPU_FIRST (unmapDrainDecision.h): unset, empty and "0" keep
// every title on the full unmap drain and the old unregister order.
void TestUnmapDrainSwitch() {
	using namespace Libs::Graphics::UnmapDrain;
	for (const char* value: {static_cast<const char*>(nullptr), "", "0"}) {
		const std::string name = value == nullptr ? "unset" : (value[0] == 0 ? "empty" : value);
		Expect(ParseMode(value) == Mode::Drain, "unmap drain is the full drain when " + name);
		Expect(!GpuFirst(value, ParseMode(value)), "unmap gpu-first is off when " + name);
		Expect(!SafeReads(value, ParseMode(value)), "unmap safe reads are off when " + name);
		Expect(!Join(value, ParseMode(value)), "unmap join is off when " + name);
	}
	Expect(!InChild("KYTY_UNMAP_DRAIN_SKIP", nullptr, [] { return GpuFirstEnabled(); }),
	       "unmap gpu-first off with the environment unset");
	Expect(InChild("KYTY_UNMAP_DRAIN_SKIP", "2", [] { return GpuFirstEnabled(); }),
	       "unmap gpu-first on with KYTY_UNMAP_DRAIN_SKIP=2");
	std::printf("KytyOneTests: unmap drain switch checked\n");
}

} // namespace

int main() {
	TestExportTable();
	TestSarosHandShaders();
	TestLogConsoleSwitch();
	TestUnmapDrainSwitch();
	if (g_failures != 0) {
		std::printf("KytyOneTests: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("KytyOneTests: all passed\n");
	return 0;
}
