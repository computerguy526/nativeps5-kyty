// SPDX-License-Identifier: GPL-2.0-only
// Port of Kyty (GPL-2.0) src/graphics/guest_gpu/command_processor/pm4Dispatch.h: the front side only (register state machine, packet handlers). The back (Exec*) is
// not part of keel front. Mechanical rename CommandProcessor -> Keel::Cp::Front; Kyty runtime services removed.
#ifndef KEEL_CP_FRONT_DISPATCH_H
#define KEEL_CP_FRONT_DISPATCH_H

#include "graphics/guest_gpu/pm4.h"

#include <array>
#include <cstdint>

namespace Keel::Cp {
using namespace Libs::Graphics;

class Front;

using hw_ctx_parser_func_t   = uint32_t (*)(Front&, uint32_t, uint32_t, const uint32_t*,
                                            uint32_t);
using hw_uc_parser_func_t    = uint32_t (*)(Front&, uint32_t, uint32_t, const uint32_t*,
                                            uint32_t);
using hw_sh_parser_func_t    = uint32_t (*)(Front&, uint32_t, uint32_t, const uint32_t*,
                                            uint32_t);
using cp_op_parser_func_t    = uint32_t (*)(Front&, uint32_t, const uint32_t*, uint32_t,
                                            uint32_t);
using hw_ctx_indirect_func_t = void (*)(Front&, uint32_t, uint32_t);
using hw_uc_indirect_func_t  = void (*)(Front&, uint32_t, uint32_t);
using hw_sh_indirect_func_t  = void (*)(Front&, uint32_t, uint32_t);

extern const std::array<hw_ctx_parser_func_t, Pm4::CX_NUM> g_hw_ctx_func;
extern hw_ctx_indirect_func_t                              g_hw_ctx_indirect_func[Pm4::CX_NUM];
extern const std::array<hw_sh_parser_func_t, Pm4::SH_NUM>  g_hw_sh_func;
extern hw_sh_indirect_func_t                               g_hw_sh_indirect_func[Pm4::SH_NUM];
extern const std::array<hw_uc_parser_func_t, Pm4::UC_NUM>  g_hw_uc_func;
extern hw_uc_indirect_func_t                               g_hw_uc_indirect_func[Pm4::UC_NUM];
extern const std::array<cp_op_parser_func_t, 256>          g_cp_op_func;
extern const std::array<cp_op_parser_func_t, Pm4::R_NUM>   g_cp_op_custom_func;

void GraphicsInitJmpTables();
void GraphicsInitJmpTablesCxIndirect();
void GraphicsInitJmpTablesShIndirect();
void GraphicsInitJmpTablesUcIndirect();

uint32_t HwCtxSetRenderControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetDepthMetadataRegisters(Front&, uint32_t, uint32_t, const uint32_t*,
                                        uint32_t);
uint32_t HwCtxSetBorderColorTableAddr(Front&, uint32_t, uint32_t, const uint32_t*,
                                      uint32_t);
uint32_t HwCtxSetStencilClear(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetDepthClear(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetScreenScissor(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetStencilInfo(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetHardwareScreenOffset(Front&, uint32_t, uint32_t, const uint32_t*,
                                      uint32_t);
uint32_t HwCtxSetWindowOffset(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetWindowScissor(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetClipRect(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetRenderTargetMask(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetGenericScissor(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetCbDccControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetStencilControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetStencilMask(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetPsInput(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetSpiTmpringSize(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetDepthControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetEqaaControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetColorControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetDepthBounds(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetPointState(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetClipControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetModeControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetPolyOffsetRegisters(Front&, uint32_t, uint32_t, const uint32_t*,
                                     uint32_t);
uint32_t HwCtxSetViewportTransformControl(Front&, uint32_t, uint32_t, const uint32_t*,
                                          uint32_t);
uint32_t HwCtxSetLineControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetFovWindow(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetScanModeControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetScanModeControl1(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetAaConfig(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetAaSampleControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetCentroidPriority(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetAaMask(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetVtxControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetPaScExtendedControl(Front&, uint32_t, uint32_t, const uint32_t*,
                                     uint32_t);
uint32_t HwCtxSetDrawPayloadControl(Front&, uint32_t, uint32_t, const uint32_t*,
                                    uint32_t);
uint32_t HwCtxSetPrimitiveIdReset(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetObjprimIdControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetShaderStages(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetColorInfo(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetBlendControl(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetViewportScissor(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetViewportZ(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwCtxSetViewportScaleOffset(Front&, uint32_t, uint32_t, const uint32_t*,
                                     uint32_t);
uint32_t HwShSetPsUserSgpr(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwShSetGsUserSgpr(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwShSetHsUserSgpr(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwShSetCsUserSgpr(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwShIgnoreUserAccumulator(Front&, uint32_t, uint32_t, const uint32_t*,
                                   uint32_t);
uint32_t HwShSetCsRegisters(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwShSetRegisters(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwUcSetPrimitiveType(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwUcSetIndexType(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwUcSetObjectId(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwUcSetTextureGradientFactors(Front&, uint32_t, uint32_t, const uint32_t*,
                                       uint32_t);
uint32_t HwUcSetIaMultiVgtParam(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwUcSetMultiPrimIbReset(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwUcSetBorderColorTableAddr(Front&, uint32_t, uint32_t, const uint32_t*,
                                     uint32_t);
uint32_t HwUcSetGeIndexOffset(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);
uint32_t HwUcSetGdsOaRegisters(Front&, uint32_t, uint32_t, const uint32_t*, uint32_t);

uint32_t CpOpNop(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpContextState(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpSetBase(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpClearState(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpIndexBase(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpIndexBufferSize(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpDispatchDirect(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpDispatchIndirect(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpDrawIndirect(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpDrawIndirectMulti(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpDrawIndex(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpDrawIndexMultiInst(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpDrawIndexOffset(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpPfpSyncMe(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpRewind(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpIndexType(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpNumInstances(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpDrawIndexAuto(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpCondExec(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpSetPredication(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpWriteData(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpIndirectBuffer(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpCopyData(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpEventWrite(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpEventWriteEop(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpEventWriteEos(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpDmaData(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpAcquireMem(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpSetContextReg(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpSetShaderReg(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpSetUconfigReg(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpIndirectCxRegs(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpIndirectShRegs(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpIndirectUcRegs(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpWriteConstRam(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpDumpConstRam(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpIncrementCeCounter(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpIncrementDeCounter(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpWaitOnCeCounter(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpWaitOnDeCounterDiff(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpGetLodStats(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpDispatchReset(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpWaitRegMem32(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpWaitFlipDone(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpPushMarker(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpPopMarker(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpWaitRegMem64(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpFlip(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpReleaseMem(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpMemSemaphore(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);
uint32_t CpOpPssr(Front&, uint32_t, const uint32_t*, uint32_t, uint32_t);

} // namespace Keel::Cp

#endif // KEEL_CP_FRONT_DISPATCH_H
