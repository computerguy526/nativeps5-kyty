#!/bin/bash
# Builds and runs the keel_cp tests without cmake. Usage: build_cp_tests.sh <kyty tree> <include tree with 3rdparty + build config> [out dir] [test names...]
# On b1: tree = ~/nps5/rb/keel-cp-<part>, include tree = ~/nps5/rb/psm. Pure cores only: no Kyty object is linked.
# Every src/keel/cp/*.cpp except *_kyty.cpp goes into the test binaries; threads.mm is compiled as Objective-C++.
# Extra flags: CPFLAGS="-fsanitize=thread" etc. Tests: tests/keel/cp/cp_*_test.cpp (all, or the names given).
set -e
set +m 2>/dev/null || true
TREE=${1:?tree}; INC=${2:?include tree}; OUT=${3:-$TREE/build-keel-cp}; shift 3 2>/dev/null || shift $#
mkdir -p "$OUT"
FLAGS="-std=c++20 -O1 -g -fno-rtti -fno-exceptions -arch arm64 -DXBYAK_NO_EXCEPTION -w $CPFLAGS -I$TREE/src -I$TREE/src/keel/include -I$TREE/src/compat/arm64 -I$INC/build-psm -I$INC/3rdparty/fmt/include -I$INC/3rdparty/magic_enum/include/magic_enum -I$INC/3rdparty/xxHash -I$TREE/tests/keel/cp/gen"
objs=()
for f in "$TREE/src/keel/trace/traceRenderer.cpp" "$TREE/src/keel/diag/cfg.cpp" "$TREE/src/keel/diag/threads.cpp" "$TREE"/src/keel/cp/*.cpp "$TREE"/src/keel/cp/*.mm "$TREE"/tests/keel/cp/gen/*.cpp; do
  [ -f "$f" ] || continue
  case "$f" in *_kyty.cpp) continue;; esac
  o="$OUT/$(basename "$f").o"; x=""; case "$f" in *.mm) x="-x objective-c++";; esac
  clang++ $FLAGS $x -c "$f" -o "$o" & objs+=("$o")
done
wait
tests=("$@"); [ ${#tests[@]} -gt 0 ] || tests=($(cd "$TREE/tests/keel/cp" && ls cp_*_test.cpp | sed 's/\.cpp$//'))
rc=0
# link and run every test in parallel (KEEL_CP_JOBS, default 4), one log per test, then print the log tails in order
JOBS=${KEEL_CP_JOBS:-4}
run_one() { t=$1; clang++ $FLAGS -I"$TREE/tests/keel" "$TREE/tests/keel/cp/$t.cpp" "${objs[@]}" -framework Foundation -framework CoreFoundation -framework CoreAudio -o "$OUT/$t" && "$OUT/$t"; }
for t in "${tests[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 0.2; done
  ( run_one "$t" >"$OUT/$t.log" 2>&1; echo $? >"$OUT/$t.rc" ) &
done
wait
for t in "${tests[@]}"; do tail -2 "$OUT/$t.log"; [ "$(cat "$OUT/$t.rc")" = 0 ] || { echo "FAILED: $t"; rc=1; }; done
exit $rc
