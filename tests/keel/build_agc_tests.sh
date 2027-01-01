#!/bin/bash
# Builds and runs the keel_agc tests. Usage: build_agc_tests.sh <kyty tree> <include tree with 3rdparty + build config> [out dir]
# On b1: tree = ~/nps5/rb/keel-agc, include tree = ~/nps5/rb/psm (3rdparty, build-psm/cmake_config.h).
set -e
TREE=${1:?tree}; INC=${2:?include tree}; OUT=${3:-$TREE/build-keel-agc}
mkdir -p "$OUT"
FLAGS="-std=c++20 -O1 -g -fno-rtti -fno-exceptions -arch arm64 -DXBYAK_NO_EXCEPTION -DTRACY_ENABLE -DTRACY_MANUAL_LIFETIME -DTRACY_NO_CRASH_HANDLER -DTRACY_ON_DEMAND -w -I$TREE/src -I$TREE/src/compat/arm64 -I$INC/build-psm -I$INC/3rdparty/fmt/include -I$INC/3rdparty/magic_enum/include/magic_enum -I$INC/3rdparty/xxHash -I$INC/3rdparty/VulkanMemoryAllocator/include -I$INC/3rdparty/Vulkan-Headers/include -I$INC/3rdparty/SPIRV-Headers/include -I$INC/3rdparty/stb -I$INC/3rdparty/nlohmann_json/include -I$INC/3rdparty/SDL3/include -I$INC/3rdparty/renderdoc -I$INC/3rdparty/cpuinfo/include -I$INC/3rdparty/tracy/public"
objs=()
for f in "$TREE"/src/keel/agc/*.cpp "$TREE/src/libs/agc.cpp" "$TREE/src/common/guestAddress.cpp" "$TREE/tests/keel/KeelAgcDiffTests.cpp" "$TREE/tests/keel/KeelAgcStubs.cpp" "$INC/3rdparty/fmt/src/format.cc"; do
  [ -f "$f" ] || continue
  o="$OUT/$(basename "$f").o"
  clang++ $FLAGS -c "$f" -o "$o" &
  objs+=("$o")
done
wait
clang++ -arch arm64 -o "$OUT/keel_agc_diff_tests" "${objs[@]}" -Wl,-undefined,dynamic_lookup

# Unit tests that need no Kyty object: only the keel_agc sources (without the Kyty-facing nids.cpp).
uobjs=()
for f in "$TREE"/src/keel/agc/*.cpp "$TREE/src/common/guestAddress.cpp" "$TREE/tests/keel/KeelAgcUnitTests.cpp"; do
  case "$f" in */nids.cpp|*/shadow.cpp) continue;; esac
  o="$OUT/u_$(basename "$f").o"
  clang++ $FLAGS -I"$TREE/tests/keel" -c "$f" -o "$o" &
  uobjs+=("$o")
done
wait
clang++ -arch arm64 -o "$OUT/keel_agc_unit_tests" "${uobjs[@]}" -Wl,-undefined,dynamic_lookup
"$OUT/keel_agc_unit_tests"
"$OUT/keel_agc_diff_tests"
