#!/bin/bash
# gpu_gate.sh: may a GPU test run on this machine now? Exit 0 = yes; 4 = no, with the reason. Timed game runs own the GPU through
# work/rayspeed/offq/OWNER (queues) and work/LAPTOP_LOCK (single runs) on the laptop, and through the game-window lock on a box
# (~/nps5val/LOCK on b1/b2: start_pt.sh and the queues take it BEFORE the game process exists). A test next to a game spoils its
# numbers and can stall its command buffers into the psm guard (b1 2026-12-12: the suite started 8 s before the game process
# appeared, ran beside it, and the run ended FAIL_RC88 with two shaders on the learned deny list). FORCE=1 overrides.
#   gpu_gate.sh            one check
#   gpu_gate.sh --wait     waits until the GPU is free, at most GPU_GATE_WAIT_S seconds (default 900), then answers as above
# For tests: GPU_GATE_LOCKS (space-separated lock files, default the three above), GPU_GATE_PROCS (process names, default
# "nps5-title ps4_app"), GPU_GATE_POLL_S (default 5).
D=${NPS5_HOME:-}  # workspace root (lock files); unset = only the box lock is checked
[ "${FORCE:-}" = 1 ] && exit 0
LOCKS=${GPU_GATE_LOCKS-"$D/work/rayspeed/offq/OWNER $D/work/LAPTOP_LOCK $HOME/nps5val/LOCK"}
PROCS=${GPU_GATE_PROCS-"nps5-title ps4_app"}
check() {
  local f g
  for f in $LOCKS; do
    [ -e "$f" ] && { echo "REFUSED: the GPU is taken ($f: $(head -c 160 "$f" | tr '\n' ' ')). Wait, use another machine, or FORCE=1 if you own it."; return 4; }
  done
  for g in $PROCS; do pgrep -x "$g" >/dev/null && { echo "REFUSED: $g is running. Wait, or FORCE=1."; return 4; }; done
  return 0
}
if [ "${1:-}" = --wait ]; then
  end=$(( $(date +%s) + ${GPU_GATE_WAIT_S:-900} )); said=0
  until why=$(check); do
    [ "$(date +%s)" -ge "$end" ] && { echo "$why"; exit 4; }
    [ $said = 0 ] && { echo "gpu_gate: waiting, ${why#REFUSED: }" >&2; said=1; }
    sleep "${GPU_GATE_POLL_S:-5}"
  done
  exit 0
fi
check; exit $?
