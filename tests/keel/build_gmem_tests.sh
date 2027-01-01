#!/bin/bash
# Builds and runs the keel_gmem tests (no 3rdparty, no cmake). Usage: build_gmem_tests.sh <kyty tree> [out dir] [tsan]
set -e
TREE=${1:?tree}; OUT=${2:-$TREE/build-keel-gmem}; TSAN=${3:-}
mkdir -p "$OUT"
FLAGS="-std=c++17 -O1 -g -Wall -I$TREE/src/keel/include -I$TREE/src/keel/gmem -I$TREE/tests/keel"
[ "$TSAN" = tsan ] && FLAGS="$FLAGS -fsanitize=thread"
for t in Ranges Watch Shadow Defer; do
  clang++ $FLAGS "$TREE/tests/keel/KeelGmem${t}Tests.cpp" "$TREE/src/keel/gmem/gmem.cpp" -o "$OUT/gmem_${t}_tests" &
done
clang++ $FLAGS -fobjc-arc "$TREE/tests/keel/KeelGmemArenaTests.mm" "$TREE/src/keel/gmem/gmem.cpp" -framework Metal -framework Foundation -o "$OUT/gmem_arena_tests" &
clang++ $FLAGS -std=c++20 -fobjc-arc -I"$TREE/src" "$TREE/tests/keel/KeelSegPtrTests.mm" "$TREE/src/graphics/psm/psm_segptr.cpp" -framework Metal -framework Foundation -o "$OUT/segptr_tests" &
clang++ $FLAGS -std=c++20 -I"$TREE/src" "$TREE/tests/keel/KeelPtrCapFormatTests.cpp" "$TREE/src/graphics/psm/psm_ptrcap_format.cpp" -lcompression -o "$OUT/ptrcap_format_tests" &
clang++ $FLAGS -std=c++20 -fobjc-arc -I"$TREE/src" "$TREE/tests/psm/val/ptr_ab.mm" "$TREE/src/graphics/psm/psm_ptrcap_format.cpp" "$TREE/src/graphics/psm/psm_segptr.cpp" -lcompression -framework Metal -framework Foundation -o "$OUT/ptr_ab" &
wait
"$OUT/ptrcap_format_tests"
"$OUT/ptr_ab" --selftest
"$OUT/segptr_tests"
for t in Ranges Watch Shadow Defer arena; do "$OUT/gmem_${t}_tests"; done
