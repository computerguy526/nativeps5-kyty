// psmetal: the recompiler's host state, which the Vulkan device set-up (presentation/window/
// vulkanWindow.cpp) sets in the Vulkan build: what an Apple GPU can do through SPIRV-Cross's MSL.
// Called once, before any shader is translated or the code generation is fingerprinted.

#include "common/emulatorConfig.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/ir/BindlessBindings.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::Psm {

void SetupCodegen();

void SetupCodegen() {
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
	// 32-wide SIMD groups; no subgroup operations, per-vertex inputs or 64-bit buffer atomics in
	// the stages the recompiler asks about (as KosmicKrisp reports them).
	Recompiler::SetHostComputeSubgroups32(true);
	Recompiler::SetHostVertexSubgroups(false);
	Recompiler::SetHostPsPerVertex(false);
	Recompiler::SetHostBufferInt64Atomics(false);
	Recompiler::SetHostNativeHalf(false);
	Recompiler::IR::SetBindlessImagesEnabled(false); // psm_bind has no descriptor set 1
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
