#!/bin/bash
# tests/psm/run.sh [name-filter]: builds and runs every tests/psm/*_test.{cpp,mm} and tests/psm/*/*_test.{cpp,mm} (psm_test.h). One clang call per test, the
# extra sources / flags come from the test's own `// psm-src:` and `// psm-flags:` lines. Objects and binaries go to $PSM_TEST_OUT.
# Include path: the worktree's src, the psm shadow headers first, PSM_TEST_INC for 3rd-party headers.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
OUT=${PSM_TEST_OUT:-${TMPDIR:-/tmp}/psm-tests}; mkdir -p "$OUT"
INC=(-I"$ROOT/src/keel/include" -I"$ROOT/src/graphics/psm/shadow" -I"$ROOT/src/compat/arm64" -I"$ROOT/src" -I"$HERE")
for d in ${PSM_TEST_INC:-}; do INC+=(-I"$d"); done
FW=(-framework Foundation -framework Metal -framework QuartzCore -framework Cocoa)
# GPU tests wait while a timed run owns the machine (exit 4 + reason; FORCE=1 overrides)
[ ! -x "$HERE/conf/gpu_gate.sh" ] || "$HERE/conf/gpu_gate.sh" || exit 4
pass=0; fail=0; bad=()
for t in "$HERE"/*_test.cpp "$HERE"/*_test.mm "$HERE"/*/*_test.cpp "$HERE"/*/*_test.mm; do
  [ -f "$t" ] || continue
  case "$t" in "$HERE"/corpus/*) continue;; esac   # corpus tests link the whole recompiler: corpus/corpus.sh cfgtest builds them
  case "$t" in "$HERE"/conf/*) [ -n "${PSM_CONF_LIB:-}" ] || continue;; esac   # the conformance suite has its own driver
  n=$(basename "$t"); n=${n%.*}
  [ -n "${1:-}" ] && case "$n" in *"$1"*) ;; *) continue;; esac
  SRC=(); while read -r s; do [ -n "$s" ] && SRC+=("$ROOT/$s"); done < <(sed -n 's#^// psm-src: *##p' "$t")
  FL=(); for f in $(sed -n 's#^// psm-flags: *##p' "$t"); do FL+=("$f"); done
  if ! nice -n 10 xcrun clang++ -std=c++20 -arch arm64 -O1 -g -fobjc-arc -DKYTY_PSM=1 -DKYTY_GPU_BUILDING_DLL=1 -DKYTY_GPU_DYLIB=1 \
      -Wall -Wno-unused-function -Wno-deprecated-declarations -Wno-nullability-completeness "${INC[@]}" ${FL[@]+"${FL[@]}"} \
      "$t" ${SRC[@]+"${SRC[@]}"} "${FW[@]}" -o "$OUT/$n" > "$OUT/$n.log" 2>&1; then
    echo "BUILD FAIL $n"; grep -m5 "error" "$OUT/$n.log"; fail=$((fail+1)); bad+=("$n"); continue; fi
  # A game may have started since the first check (the suite takes minutes): every test waits for the GPU again.
  [ ! -x "$HERE/conf/gpu_gate.sh" ] || "$HERE/conf/gpu_gate.sh" --wait || { echo "psm tests: stopped before $n, the GPU stayed taken ($pass passed, $fail failed so far)"; exit 4; }
  if "$OUT/$n" > "$OUT/$n.out" 2>&1; then pass=$((pass+1)); echo "PASS $n: $(tail -1 "$OUT/$n.out")"
  else fail=$((fail+1)); bad+=("$n"); echo "FAIL $n"; grep -E "^FAIL|FAIL " "$OUT/$n.out" | head -8; fi
done
echo "psm tests: $pass passed, $fail failed ${bad[*]:-}"; [ $fail -eq 0 ]
