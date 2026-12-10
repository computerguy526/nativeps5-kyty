#!/bin/bash
# guard_inject.sh (psmsafe): the fault-injection ladder of tests/psm/guard_inject on a BOX (never the laptop).
# usage (on the box, in the dir with ./guard_inject): bash guard_inject.sh [cases...]   -> one line per case
export PATH=/opt/homebrew/bin:$PATH
cd "$(dirname "$0")" || exit 1
L=~/nps5val/GPU_LOCK; mkdir -p ~/nps5val
if ! (set -o noclobber; echo "agent=psmsafe pid=$$ since=$(date +%s) $(date +%H:%M) short GPU hang injection tests (<2 min)" > "$L") 2>/dev/null; then
  echo "GPU_LOCK held: $(cat $L)"; exit 75
fi
trap 'grep -q "pid=$$ " "$L" 2>/dev/null && rm -f "$L"' EXIT
export NPS5_PSM_GUARD_DIR=$PWD/gdir; mkdir -p gdir
ev() { ls ~/Library/Logs/DiagnosticReports/ /Library/Logs/DiagnosticReports/ 2>/dev/null | grep -ci gpuEvent; }
ws() { pgrep -x WindowServer | tr '\n' ' '; }
one() { # case [iters]
  local e0 w0 t0 rc t1
  e0=$(ev); w0=$(ws); t0=$(perl -MTime::HiRes=time -e 'printf "%.3f", time')
  ./guard_inject "$@" > out.txt 2> err.txt; rc=$?
  t1=$(perl -MTime::HiRes=time -e 'printf "%.3f", time')
  sleep 1
  local p; p=$(./guard_inject probe 2>/dev/null | sed 's/RESULT probe done //')
  sleep 2
  echo "CASE $* rc=$rc wall=$(echo "$t1 - $t0" | bc) ws=$w0->$(ws) gpuEvents=$e0->$(ev) | $(grep RESULT out.txt | cut -c1-150) | $(grep -c 'guard:' err.txt) guard lines: $(grep 'guard:' err.txt | grep -v 'guard: on' | head -2 | tr '\n' ';' | cut -c1-200) | probe after: $p"
}
if [ $# -gt 0 ]; then for c in "$@"; do one $c; done; exit 0; fi
one probe
./guard_inject calib 20000 > calib.txt 2>/dev/null; cat calib.txt
g=$(sed -n 's/.* gpu \([0-9.]*\) s.*/\1/p' calib.txt)
i2=$(echo "20000 * 2.0 / $g" | bc); i6=$(echo "20000 * 6.0 / $g" | bc); i03=$(echo "20000 * 0.3 / $g" | bc)
echo "calib gpu=$g s for 20000 iters -> 0.3 s: $i03, 2 s: $i2, 6 s: $i6"
[ "$i6" -gt 0 ] 2>/dev/null || { echo "calibration failed"; exit 1; }
one long_cs $i03
one long_cs $i2
one long_cs $i6
one loop_cs_budget
one loop_ps_budget
one instances
one loop_cs
one loop_ps
one loop_vs
one wild
cat gdir/psm_deny.learned 2>/dev/null | sort | uniq -c
