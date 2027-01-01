#!/bin/bash
# Builds and runs the Kyty front differential (M2). Usage: build_kyty_front_diff.sh <kyty tree> <include tree with 3rdparty + build config> [out dir] [streams] [first seed]
# On b1: tree = ~/nps5/rb/keel-cp-<part>, include tree = ~/nps5/rb/psm. Links no Kyty object but command_processor/pm4Handlers.cpp and
# pm4Dispatch.cpp (unmodified); the rest of what they call is stubbed in the test or bound lazily (-undefined dynamic_lookup).
set -e
TREE=${1:?tree}; INC=${2:?include tree}; OUT=${3:-$TREE/build-kyty-front-diff}; N=${4:-2000}; FIRST=${5:-1}
mkdir -p "$OUT"
I=$INC/3rdparty
FLAGS="-std=c++20 -O1 -g -arch arm64 -fno-rtti -fno-exceptions -w -DTRACY_ENABLE -DTRACY_MANUAL_LIFETIME -DTRACY_NO_CRASH_HANDLER -DTRACY_ON_DEMAND -DXBYAK_NO_EXCEPTION -I$INC/build-psm -I$TREE/src -I$TREE/src/keel/include -I$TREE/src/compat/arm64 -I$I/fmt/include -I$I/magic_enum/include/magic_enum -I$I/xxHash -I$I/Vulkan-Headers/include -I$I/VulkanMemoryAllocator/include -I$I/spdlog/include -I$I/SPIRV-Headers/include -I$I/stb -I$I/nlohmann_json/include -I$I/SDL3/include -I$I/imgui -isystem $I/tracy/public -I$TREE/tests/keel/cp -I$TREE/tests/keel/cp/gen"
CP=$TREE/src/graphics/guest_gpu/command_processor
srcs=("$CP/pm4Handlers.cpp" "$CP/pm4Dispatch.cpp" "$TREE/src/keel/cp/shadow.cpp" "$TREE/src/keel/cp/decode.cpp" "$TREE/src/keel/cp/front.cpp"
      "$TREE/src/keel/cp/front_handlers.cpp" "$TREE/src/keel/cp/front_dispatch.cpp" "$TREE/tests/keel/cp/gen/gen.cpp")
objs=()
for f in "${srcs[@]}"; do o="$OUT/$(basename "$f").o"; clang++ $FLAGS -c "$f" -o "$o" & objs+=("$o"); done
clang++ $FLAGS -DKEEL_GPU -c "$TREE/src/keel/cp/shadow_kyty.cpp" -o "$OUT/shadow_kyty.o" & objs+=("$OUT/shadow_kyty.o")
clang++ $FLAGS -c "$TREE/tests/keel/cp/kyty_front_diff_test.cpp" -o "$OUT/test.o" & objs+=("$OUT/test.o")
wait
clang++ -arch arm64 -o "$OUT/kyty_front_diff_test" "${objs[@]}" -Wl,-undefined,dynamic_lookup
"$OUT/kyty_front_diff_test" "$N" "$FIRST"
