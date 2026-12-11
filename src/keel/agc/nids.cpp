// SPDX-License-Identifier: GPL-2.0-only
#include "keel/agc/nids.h"
#include "keel/agc/env.h"

#include "keel/agc/agc.h"
#include "keel/agc/shadow.h"
#include "keel/agc/shader_family.h"

#include "graphics/shader/shader.h" // complete ShaderRegister for the argument conversion
#include "kernel/memory.h"
#include "loader/systemContent.h"
#include "graphics/presentation/window/lowLatency.h"
#include "libs/agc.h" // Kyty's functions: the reference the shadow mode compares with

#include <cstdlib>
#include <mutex>
#include <cstring>

namespace Keel::Agc {

namespace K = ::Keel::Agc;
namespace Y = ::Libs::Graphics::Gen5;

namespace {

struct Entry {
	const char* function;
	const void* keel;
	const void* shadow;
};

#define KEEL_AGC_FN(n) \
	{#n, reinterpret_cast<const void*>(&K::n), reinterpret_cast<const void*>(Shadow::MakeShadow<&K::n, &Y::n>())},
const Entry g_entries[] = {
#include "keel/agc/functions.inc"
#include "keel/agc/functions_gcn.inc"
};
#undef KEEL_AGC_FN

const NotPorted g_not_ported[] = {
    {"AgcCreateShader", "registers the shader's user data with the shader recompiler (ShaderMapUserData) and the UE5 warm list"},
    {"AgcSuspendPoint", "frame boundary: tells the GPU thread the frame is done (GetGpu().Done()) and runs the measurement doses"},
    {"AgcDriverSubmitDcb", "queues the command buffer on the command processor"},
    {"AgcDriverSubmitAcb", "queues the compute command buffer on the command processor"},
    {"AgcDriverSetTFRing", "writes the tessellation driver state that the command processor reads"},
    {"AgcDriverSetHsOffchipParam", "writes the tessellation driver state that the command processor reads"},
    {"AgcDriverGetEqContextId", "reads a kernel event (LibKernel::EventQueue::KernelEvent) owned by the runtime"},
    {"BridgeAgcDriverAddEqEvent", "bridge function: event queue handles belong to the host runtime"},
    {"BridgeAgcDriverDeleteEqEvent", "bridge function: event queue handles belong to the host runtime"},
};

const Entry* Find(const char* function) {
	for (const auto& e: g_entries) {
		if (std::strcmp(e.function, function) == 0) {
			return &e;
		}
	}
	return nullptr;
}

} // namespace

Mode ModeFromEnvironment() {
	const char* v = std::getenv("KEEL_AGC");
	if (v == nullptr) return Mode::Kyty;
	if (std::strcmp(v, "1") == 0) return Mode::Keel;
	if (std::strcmp(v, "2") == 0) return Mode::Shadow;
	return Mode::Kyty;
}

// What the functions need from this process (the bridge's side): trinity mode, the flip counter of the
// low-latency pacer, whether the runtime owns guest memory, and the version for Kyty's command processor.
static void InstallHostEnv() {
	static std::once_flag once;
	std::call_once(once, [] {
		Env env;
		env.trinity_mode     = [] { return ::Loader::SystemContentIsTrinityMode(); };
		env.note_flip_packet = [] { ::Libs::Graphics::LowLatency::NoteFlipPacket(); };
		env.hosted_active    = [] { return ::Libs::LibKernel::Memory::HostedActive(); };
		env.on_agc_init      = [](uint32_t version) { Y::AgcInit(nullptr, version); };
		Env::Set(env);
	});
}

const void* Resolve(const char* function, Mode mode) {
	if (mode == Mode::Kyty || function == nullptr) return nullptr;
	InstallHostEnv();
	const auto* e = Find(function);
	if (e == nullptr) return nullptr;
	return mode == Mode::Keel ? e->keel : e->shadow;
}

const NotPorted* NotPortedList(size_t* count) {
	*count = sizeof(g_not_ported) / sizeof(g_not_ported[0]);
	return g_not_ported;
}

bool IsPorted(const char* function) {
	return Find(function) != nullptr;
}

} // namespace Keel::Agc
