# keel_agc (workstream D)

Branch `keel/ws-agc`. Code: `src/keel/agc/`. Switch: `KEEL_AGC=0|1|2` (bridge, `keel_gpu` only): 0 Kyty, 1 Keel's functions,
2 shadow (Kyty runs and is used, Keel runs on a copy and the words, cursors and returns are compared; first 8 differences printed).

## Tests
`tests/keel/build_agc_tests.sh <tree> <include tree>` builds and runs, without cmake, `keel_agc_unit_tests` (no Kyty object;
exact words, cursor rules, patch codes, size/writer agreement, stream integrity, workloads, fatal hook) and
`keel_agc_diff_tests`: Kyty's `libs/agc.cpp` linked in, 20k random cases per function (seed printed, `KEEL_AGC_SEED`/`KEEL_AGC_ITERS`),
bias 0 and nonzero, grow callbacks, fatal outcomes; the shader family on random shader worlds (Kyty on a snapshot, Keel from the
same start, memory compared); register defaults non-hosted (counts, types words) and hosted (bytes and guest address, allocators in
lockstep); shadow wrappers; NID table coverage; harness self-tests.

## Stays with Kyty (and why)
AgcCreateShader (ShaderMapUserData, UE5 warm list), AgcSuspendPoint (frame boundary), AgcDriverSubmitDcb/Acb (command processor),
AgcDriverSetTFRing / SetHsOffchipParam (tessellation state read by the command processor), AgcDriverGetEqContextId and the Bridge
event functions (runtime events). `AgcContextClearDefaults` (used by the command processor) is Kyty's; Keel's AgcInit tells it the
version through `Env::on_agc_init`.

## AnyPS5 divergences and doubtful Kyty behaviour (reference only; Keel follows Kyty unless noted)
Sources: AnyPS5 fork `core/libs/prx/libSceAgc/` (Predication, Misc/PacketInfo, Patch/Nop).
- `AgcSetRangePredication`: Kyty steps through a guest address as a host pointer (crashes with a bias); Keel fixed. AnyPS5 skips type-2
  and 1-dword padding packets, requires type-3, aborts when a packet crosses `end`, aborts for predication > 1. Kyty masks the value.
- `AgcSetPacketPredication`: AnyPS5 requires a type-3 packet and predication <= 1; Kyty reads the packet unchecked and masks the low byte.
- `AgcGetPacketSize`: AnyPS5 requires a type-3 packet; Kyty does not check.
- `sceAgcSetNop`: AnyPS5 implements `(CommandBuffer*, sizeDw)` (a writer); Kyty `(uint32_t* packet)` (a patcher). SDK meaning unverified.
- `CommandBuffer::GetAvailableSizeDW`: cursor_down below cursor_up is read as a huge unsigned distance (kept).
- `AgcCreateInterpolantMapping`: writes `regs[ps_index]` for every pixel input semantic, past the 32 registers if there are more than 32.
- `AgcCreatePrimState` / `AgcGetGsOversubscription` dereference `find_shader_register` results without a null check.
