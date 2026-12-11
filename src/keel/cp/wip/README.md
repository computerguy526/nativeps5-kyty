WIP of agent keel-cp-front (not built: the test script globs only src/keel/cp/*.cpp, so this directory is inert).
Mechanical port of Kyty's front: pm4Handlers.cpp (handlers, tables) and pm4Dispatch.* with CommandProcessor -> Keel::Cp::Front;
front.h / front_state.h here are the intended interface (replace the stubs one level up when front.cpp lands).
Still to do: front.cpp (Step = Kyty ProcessPacket reference mode; Submit/DrawIndex/... = graphicsRun.cpp front methods; Answer() protocol for
lockstep ops), compile fixes (GraphicsDbg*, Gen5::AgcIsInternalDataPacket from keel/agc, GuestSyncBarriersEnabled env word, DrawIndexArgs from
render.h), regs_groups.inc (generate from pm4.h names per the group list in front_state.h) + MarkDirty calls in the six SET_*_REG(_INDIRECT)
handlers + CS wave-size write in DispatchDirect, tests (cp_front_test, dirty-mask soundness, RegIndirectGarbageList, SET_BASE across Reset,
null-page indirect), differential (cp_front_diff_test with shadow's gen::Generate vs Kyty reference front via shadow_kyty.cpp).
