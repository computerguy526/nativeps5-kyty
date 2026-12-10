#!/bin/bash
# gpu_gate.sh: may a GPU test run on this laptop now? Exit 0 = yes; 4 = no, with the reason. Timed game runs own the GPU through
# work/rayspeed/offq/OWNER (queues) and work/LAPTOP_LOCK (single runs); a test next to them spoils their numbers. FORCE=1 overrides.
# On another machine (a box) neither file exists, so it always says yes.
D=${NPS5_HOME:-/path/to/nativeps5}
[ "${FORCE:-}" = 1 ] && exit 0
for f in "$D/work/rayspeed/offq/OWNER" "$D/work/LAPTOP_LOCK"; do
  [ -e "$f" ] && { echo "REFUSED: the laptop's GPU is taken ($f: $(head -c 160 "$f" | tr '\n' ' ')). Wait, use b1, or FORCE=1 if you own it."; exit 4; }
done
for g in nps5-title ps4_app; do pgrep -x $g >/dev/null && { echo "REFUSED: $g is running. Wait, or FORCE=1."; exit 4; }; done
exit 0
