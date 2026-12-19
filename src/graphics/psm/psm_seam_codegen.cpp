// psmetal: the recompiler's host state, which the Vulkan device set-up (presentation/window/
// vulkanWindow.cpp) sets in the Vulkan build: what an Apple GPU can do through SPIRV-Cross's MSL.
// Called once, before any shader is translated or the code generation is fingerprinted.

#include "common/emulatorConfig.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_draw_util.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/ir/BindlessBindings.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::Psm {

void SetupCodegen();

void SetupCodegen() {
	// Once: InitDevice calls it before Cache::StartPrepare (prepare threads translate programs and
	// key the program cache on the codegen identity, which includes this host state), the window
	// set-up again.
	static std::atomic<bool> done {false};
	if (!FirstCall(done)) {
		return;
	}
	namespace Recompiler = ShaderRecompiler;
	namespace Spirv      = ShaderRecompiler::Spirv;
	// The KYTY_* switches (GetCodegenOptions reads the environment itself). "nvidia" values: off.
	Recompiler::ApplyHostVendor(0x106bu); // Apple
	{
		auto options = Recompiler::GetCodegenOptions();
		options.rt_hw = options.rt_hw_verify = false; // no host ray queries
		options.bda_access_tags    = false;           // psm_memory's page table carries no tag bits
		options.bda_tags_gpu_count = false;
		options.relaxed_float      = options.relaxed_float || Config::RelaxedShaderFloatEnabled();
		Recompiler::SetCodegenOptions(options);
	}
	// 32-wide SIMD groups; no subgroup operations or per-vertex inputs in the stages the recompiler
	// asks about (as KosmicKrisp reports them).
	Recompiler::SetHostComputeSubgroups32(true);
	Recompiler::SetHostVertexSubgroups(false);
	Recompiler::SetHostPsPerVertex(false);
	// Apple9 and later have 64-bit min/max atomics, which psm_spirv converts; it refuses a module
	// with another 64-bit atomic (its draws and dispatches are left out). Part of the codegen
	// fingerprint. NPS5_PSM_ATOMIC64=0: as on an older GPU.
	const auto* atomic64 = std::getenv("NPS5_PSM_ATOMIC64");
	Recompiler::SetHostBufferInt64Atomics((atomic64 == nullptr || std::strcmp(atomic64, "0") != 0) &&
	                                      HasAtomic64());
	// Without them the SPIR-V emitter ends the process at a 64-bit buffer atomic that is a real
	// read-modify-write. This existing switch makes the translation refuse such a program instead:
	// its draws and dispatches are left out (logged; ProgramCounters::refused). Programs with 64-bit
	// image atomics are not affected ("skip" would refuse those too).
	::setenv("KYTY_ATOMIC64_IMAGE", "skipbuf", 0);
	Recompiler::SetHostNativeHalf(false);
	// Bindless images (descriptor set 1, psm_bindless.h): NPS5_PSM_BINDLESS=1. Off: a program that
	// needs them is refused.
	Recompiler::IR::SetBindlessImagesEnabled(BindlessEnabled());
	// Every buffer access is bounds-checked by the shader itself (psm_spirv's sizes table).
	Spirv::SetHostBufferRobustness({});
	Spirv::SetHostBufferPairAtomics(false);
	Spirv::SetHostFloatControls({});
	Spirv::SetHostWaveClusters({});
	Spirv::SetHostGeometryGuard({});
	Spirv::SetHostImageFeatures(
	    {.min_lod = false, .compute_derivatives = Spirv::HostComputeDerivatives::None});
	Spirv::SetHostComputeDerivativesLinear(false);
	Spirv::SetHostFragmentInterlock(false);
	Spirv::SetHostMeshLayerDrop(false);
	Spirv::SetHostShaderClock({});
	Prospero::SetSrgb8ViewSupported(true);
	// KYTY_SPEC_UNMAPPED_NULL (default on): a V# outside every guest mapping specializes as null.
	if (const auto* env = std::getenv("KYTY_SPEC_UNMAPPED_NULL");
	    env == nullptr || std::strcmp(env, "0") != 0) {
		Recompiler::IR::SetUnmappedBufferProbe([](uint64_t base, uint64_t size) {
			return Memory::MappedSpan(base, size) != 0;
		});
	}
	std::fprintf(stderr, "[psm] recompiler host state set (Apple GPU, SPIRV-Cross)\n");
}

} // namespace Libs::Graphics::Psm
