#!/bin/bash
# conf_cp.sh: the psm conformance suite under each command processor, one result line per case that says which CP produced it.
#   conf_cp.sh <keel_gpu.dylib> [filter]        CONF_CPS="0 1" (default; 2 = shadow) CONF_OUT=<dir> CONF_SH=<conf.sh>
# Runs work/psmetal/conf.sh once per KEEL_CP value (0 = KEEL_CP unset, the default; n = KEEL_CP=n) into <dir>/cp<N>, headless
# (PSM_CONF_HEADLESS=1, no game window), then joins each PASS/FAIL/SKIP line with the host's "CPRAN <case> cp=<keel|kyty|...>
# sub=<n>" line (conf_host.mm: keel_cp_report door of the library; `keel?`/`kyty?` = an older library, judged by its init line).
# Output: <dir>/cp<N>.result  ("<PASS|FAIL|SKIP> <case> cp=<..> sub=<n> KEEL_CP=<n>"), <dir>/summary.txt (counts, cases that
# differ between the values). Refuses while a game or LAPTOP_LOCK holds the GPU (conf.sh's gate); FORCE=1 overrides.
set -u
LIB=${1:?keel_gpu.dylib}; FILTER=${2:-}
W=${CONF_W:-$(cd "$(dirname "$0")/../../.." && pwd)}; D=${NPS5_HOME:?set NPS5_HOME to the nativeps5 workspace (or CONF_SH)}
SH=${CONF_SH:-$D/work/psmetal/conf.sh}; OUT=${CONF_OUT:-${TMPDIR:-/tmp}/conf_cp}; CPS=${CONF_CPS:-"0 1"}
mkdir -p "$OUT"; : > "$OUT/summary.txt"
for cp in $CPS; do
  O=$OUT/cp$cp; mkdir -p "$O"
  if [ "$cp" = 0 ]; then unset KEEL_CP; else export KEEL_CP=$cp; fi
  FORCE=${FORCE:-} CONF_W=$W CONF_O=$O PSM_LIB=$LIB PSM_CONF_HEADLESS=1 CONF_PRESET=${CONF_PRESET:-1} nice -n 10 bash "$SH" psm $FILTER > "$O/conf.out" 2>&1
  rc=$?
  # psm.log holds every case process's stdout, so every CPRAN line; a case run again alone appends a second one (the last wins)
  awk -v cp="$cp" 'FNR==NR { if ($1=="CPRAN") { m[$2]=$3" "$4 } ; next }
       /^(PASS|FAIL|SKIP) psm / { c=$3; printf "%s %s %s KEEL_CP=%s\n", $1, c, (c in m ? m[c] : "cp=? sub=?"), cp; next }
       /^FAIL psm .*library did not start/ { print; next }' "$O/psm.log" "$O/conf.out" > "$O/result.tmp"
  mv "$O/result.tmp" $OUT/cp$cp.result
  { echo "KEEL_CP=$cp rc=$rc $(grep -a '^== psm' "$O/conf.out" | tail -1)"; awk '/^(PASS|FAIL|SKIP)/ { split($0,a," "); n[a[1]" "a[3]]++ } END { for (k in n) print "  " k ": " n[k] }' $OUT/cp$cp.result | sort; } >> "$OUT/summary.txt"
done
set -- $CPS
if [ $# -ge 2 ]; then
  a=$1; shift
  for b in "$@"; do
    echo "differences KEEL_CP=$a vs KEEL_CP=$b (verdict only):" >> "$OUT/summary.txt"
    join -j 1 <(awk '{print $2, $1, $3}' $OUT/cp$a.result | sort) <(awk '{print $2, $1, $3}' $OUT/cp$b.result | sort) | awk '$2!=$4 { print "  " $1 ": " $2 " (" $3 ") -> " $4 " (" $5 ")" }' >> "$OUT/summary.txt"
  done
fi
cat "$OUT/summary.txt"
