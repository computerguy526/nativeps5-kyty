// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_AGC_SHADER_FAMILY_H_
#define KEEL_AGC_SHADER_FAMILY_H_

// keel_agc functions that work on Kyty's Shader / ShaderRegister structures and the register-defaults
// tables. Declared separately from agc.h because they take Libs::Graphics types (agc.h has its own
// ShaderRegister for the command-buffer writers; the layouts are identical).

#include <cstddef>
#include <cstdint>

namespace Libs::Graphics {
struct Shader;
struct ShaderRegister;
} // namespace Libs::Graphics

namespace Keel::Agc {

struct SizeAlign {
	uint64_t m_size;
	size_t   m_align;
};

int   AgcInit(uint32_t* state, uint32_t ver);
void* AgcGetRegisterDefaults2(uint32_t ver);
void* AgcGetRegisterDefaults2Internal(uint32_t ver);

int AgcGetFusedShaderSize(SizeAlign* dst, const Libs::Graphics::Shader* front, const Libs::Graphics::Shader* back);
int AgcFuseShaderHalves_0200(Libs::Graphics::Shader* fused_result, const Libs::Graphics::Shader* front,
                             const Libs::Graphics::Shader* back, void* scratch_mem);
int AgcFuseShaderHalves(Libs::Graphics::Shader* fused_result, const Libs::Graphics::Shader* front,
                        const Libs::Graphics::Shader* back, void* scratch_mem);
int AgcCreatePrimState(Libs::Graphics::ShaderRegister* cx_regs, Libs::Graphics::ShaderRegister* uc_regs,
                       const Libs::Graphics::Shader* hs, const Libs::Graphics::Shader* gs, uint32_t prim_type);
int AgcUpdatePrimState(Libs::Graphics::ShaderRegister* cx_regs, Libs::Graphics::ShaderRegister* uc_regs,
                       uint32_t prim_type);
int AgcGetGsOversubscription(Libs::Graphics::ShaderRegister* regs, const Libs::Graphics::Shader* gs,
                             uint32_t budget, float factor);
int AgcCreateInterpolantMapping(Libs::Graphics::ShaderRegister* regs, const Libs::Graphics::Shader* gs,
                                const Libs::Graphics::Shader* ps);
int AgcCreateInterpolantMapping2(Libs::Graphics::ShaderRegister* regs, const Libs::Graphics::Shader* gs,
                                 const Libs::Graphics::Shader* ps);

} // namespace Keel::Agc

#endif /* KEEL_AGC_SHADER_FAMILY_H_ */
