#!/bin/sh
# Parallel replay parity over many captures (keel_cp, design 6 offline half). One cp_parity.sh per capture, all at once, nice 10.
#   tools/keel/cp_parity_all.sh <keelreplay> <library.dylib> <outroot> <capture>...
# Env: CP_PAR=<n> captures at a time (default 2), CP_NICE (default 10). Each capture's six replays also run together (CP_PARITY_PAR=1).
# Captures are game data: pass only captures that live on this host. Prints one summary line per capture; exit 0 only if all are 0.
set -u
REPLAY=${1:?keelreplay}; LIB=${2:?library}; OUT=${3:?outroot}; shift 3
HERE=$(cd "$(dirname "$0")" && pwd); PAR=${CP_PAR:-2}; NICE=${CP_NICE:-10}
mkdir -p "$OUT"
for cap in "$@"; do
	while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 1; done
	n=$(basename "$cap" .cap)_$(basename "$(dirname "$cap")")
	( CP_PARITY_PAR=1 nice -n "$NICE" "$HERE/cp_parity.sh" "$REPLAY" "$cap" "$LIB" "$OUT/$n" > "$OUT/$n.out" 2>&1; echo $? > "$OUT/$n.rc" ) &
done
wait
rc=0
for cap in "$@"; do
	n=$(basename "$cap" .cap)_$(basename "$(dirname "$cap")"); r=$(cat "$OUT/$n.rc" 2>/dev/null || echo 9)
	echo "$n: rc=$r $(grep -c 'digests equal' "$OUT/$n.out") schedules equal"; [ "$r" = 0 ] || { rc=1; head -8 "$OUT/$n.out"; }
done
exit $rc
