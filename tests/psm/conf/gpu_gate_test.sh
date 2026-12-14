#!/bin/bash
# gpu_gate_test.sh: the GPU gate's rules on synthetic lock files and a stand-in process (no GPU, no game). Exit 0 = all pass.
HERE=$(cd "$(dirname "$0")" && pwd); G="$HERE/gpu_gate.sh"; T=$(mktemp -d); trap 'kill $SP 2>/dev/null; rm -rf "$T"' EXIT
n=0; bad=0; ok(){ n=$((n+1)); if [ "$1" != "$2" ]; then bad=$((bad+1)); echo "FAIL $3: got $1, want $2"; fi; }
export NPS5_HOME="$T/home" GPU_GATE_PROCS="gpu_gate_no_such_proc" GPU_GATE_POLL_S=1; unset FORCE GPU_GATE_LOCKS
mkdir -p "$NPS5_HOME/work/rayspeed/offq"
HOME="$T/h" "$G" >/dev/null; ok $? 0 "free machine"
# each default lock refuses, with its reason; the box lock is among the defaults
for f in "$NPS5_HOME/work/rayspeed/offq/OWNER" "$NPS5_HOME/work/LAPTOP_LOCK" "$T/h/nps5val/LOCK"; do
  mkdir -p "$(dirname "$f")"; echo "agent=x tag=t_gate" > "$f"
  out=$(HOME="$T/h" "$G"); ok $? 4 "lock $f"; case "$out" in *"REFUSED"*"t_gate"*) ok 0 0 x;; *) ok 1 0 "reason names the owner ($out)";; esac
  FORCE=1 HOME="$T/h" "$G" >/dev/null; ok $? 0 "FORCE with $f"
  rm -f "$f"
done
# a custom lock list replaces the defaults; an empty one means no lock files
echo x > "$T/L"; GPU_GATE_LOCKS="$T/none $T/L" "$G" >/dev/null; ok $? 4 "custom lock"
GPU_GATE_LOCKS="" HOME="$T/h" "$G" >/dev/null; ok $? 0 "empty lock list"
# a running game process refuses
ln -s /bin/sleep "$T/gpu_gate_fake_game"; "$T/gpu_gate_fake_game" 30 & SP=$!; sleep 0.3
GPU_GATE_LOCKS="" GPU_GATE_PROCS="gpu_gate_fake_game" "$G" >/dev/null; ok $? 4 "game process"
kill $SP 2>/dev/null; wait $SP 2>/dev/null
GPU_GATE_LOCKS="" GPU_GATE_PROCS="gpu_gate_fake_game" "$G" >/dev/null; ok $? 0 "game process gone"
# --wait: goes on when the lock leaves within the limit, refuses when it stays
( sleep 2; rm -f "$T/L" ) & t0=$(date +%s)
GPU_GATE_LOCKS="$T/L" GPU_GATE_WAIT_S=20 "$G" --wait >/dev/null 2>&1; ok $? 0 "--wait until free"; el=$(( $(date +%s) - t0 ))
[ $el -ge 1 ] && [ $el -le 10 ]; ok $? 0 "--wait took $el s"
echo x > "$T/L"; GPU_GATE_LOCKS="$T/L" GPU_GATE_WAIT_S=2 "$G" --wait >/dev/null 2>&1; ok $? 4 "--wait gives up"
GPU_GATE_LOCKS="" GPU_GATE_WAIT_S=2 "$G" --wait >/dev/null 2>&1; ok $? 0 "--wait on a free machine returns at once"
echo "gpu_gate_test: $n checks, $bad failed"; [ $bad = 0 ]
