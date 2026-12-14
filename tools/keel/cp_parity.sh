#!/bin/sh
# keel_cp replay parity (design 6 offline half; part back). Replays one capture into a GPU library (keel_gpu built with the rig hook:
# the library calls Keel::Cp::rig::Install when KEEL_RIG=1) with KEEL_CP=0 (Kyty's command processor) and KEEL_CP=1 (ours), under the
# three tick-completion schedules, and compares the per-frame digests of everything the recording thread asked of the renderer.
#   tools/keel/cp_parity.sh <keelreplay> <capture> <library.dylib> [outdir]
# Captures are game data: run where they live (box 3 / the laptop, through main), never on b1/b2.
# Exit 0 = digests equal for every schedule; 1 = a difference (first differing frame printed); 2 = a replay failed.
# What it can NOT see: KEEL_CP=0's guest-visible label/interrupt writes (they bypass the cp ports); those .fx files are compared
# only between KEEL_CP=1 runs (schedule independence), and between modes only when both modes report them.
set -u
REPLAY=${1:?keelreplay}; CAP=${2:?capture}; LIB=${3:?library}; OUT=${4:-$(mktemp -d)}
mkdir -p "$OUT"
rc=0
# CP_PARITY_PAR=1: the six replays of one capture run at once (the compare below is unchanged); default is one after the other.
for sched in immediate late1 late3; do
	for mode in 0 1; do
		f="$OUT/cp${mode}_${sched}.digest"
		rm -f "$f" "$f.fx"
		(
		KEEL_RIG=1 KEEL_RIG_SCHEDULE=$sched KEEL_RIG_DIGEST="$f" KEEL_RIG_CALLS=1 KEEL_CP=$mode \
		     NPS5_HAPTICS=0 NPS5_RUMBLE_SCALE=0 "$REPLAY" replay "$CAP" "$LIB" > "$OUT/cp${mode}_${sched}.log" 2>&1
		echo $? > "$OUT/cp${mode}_${sched}.rc"
		) &
		[ "${CP_PARITY_PAR:-0}" = 1 ] || wait
	done
done
wait
for sched in immediate late1 late3; do
	for mode in 0 1; do
		[ "$(cat "$OUT/cp${mode}_${sched}.rc" 2>/dev/null)" = 0 ] || { echo "replay failed: mode $mode schedule $sched (see $OUT/cp${mode}_${sched}.log)"; rc=2; }
	done
	a="$OUT/cp0_${sched}.digest"; b="$OUT/cp1_${sched}.digest"
	if [ -f "$a" ] && [ -f "$b" ]; then
		if cmp -s "$a" "$b"; then echo "schedule $sched: digests equal ($(($(wc -l < "$a") - 1)) frames)"
		else
			echo "schedule $sched: DIGESTS DIFFER"
			diff "$a" "$b" | head -6
			[ $rc = 0 ] && rc=1
		fi
	fi
done
# schedule independence of our own effects
if [ -f "$OUT/cp1_immediate.digest.fx" ]; then
	for sched in late1 late3; do
		cmp -s "$OUT/cp1_immediate.digest.fx" "$OUT/cp1_${sched}.digest.fx" || { echo "KEEL_CP=1 effects differ between immediate and $sched"; [ $rc = 0 ] && rc=1; }
	done
fi
exit $rc
