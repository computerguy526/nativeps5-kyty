#!/bin/bash
# gpu_ladder.sh [--user-present]: how long may one compute job run on this Mac before macOS ends it? (tests/psm/gpu_ladder.mm)
#
# For the guard's limits (psm_guard.h StallTable): its 0.75 / 1.5 s are NOT proven on the M4. Only with the USER in front of the
# Mac, and only when they said yes: without --user-present it prints what it would do and leaves. No agent starts it by itself.
#
# One job at a time, each in a process of its own: first a million short threads ("many"), 0.1 s up to 2 s, then a few threads
# that run all the time ("long"), the same. It ends for good at the first job that does not come back as it should, at a new
# gpuEvent or WindowServer report, when a game or another owner of the GPU turns up, or after two minutes. It never tries
# again and never goes on to the second kind after that; no word changes this. One line a step: work/psmetal/lap/ladder-<time>.txt.
#
# gpu_ladder_test.sh tries all of it with made-up folders and a script in the place of the program (GPU_LADDER_TEST).
set -u
STEPS="100 200 300 400 500 750 1000 1500 2000"
HOME_DIR=${NPS5_HOME:?set NPS5_HOME to the nativeps5 workspace}
REPORTS_1=/Library/Logs/DiagnosticReports
REPORTS_2=$HOME/Library/Logs/DiagnosticReports
LIMIT=120   # seconds in all
HANG=7      # seconds more than a job should take: its process is ended
PROGRAM=
if [ "${GPU_LADDER_TEST+set}" = set ]; then
  HOME_DIR=$GPU_LADDER_TEST; REPORTS_1=$HOME_DIR/reports1; REPORTS_2=$HOME_DIR/reports2; PATH=$HOME_DIR/bin:$PATH
  LIMIT=${GPU_LADDER_LIMIT:-$LIMIT}; HANG=${GPU_LADDER_HANG:-$HANG}
  PROGRAM=$HOME_DIR/gpu_ladder
  # Made-up reports with real jobs would be blind: a test's program has to be a script.
  [ "$(head -c 2 "$PROGRAM" 2>/dev/null)" = '#!' ] || { echo "REFUSED: a test needs a script in the program's place"; exit 4; }
fi
WORK=$HOME_DIR/work
OUT=$WORK/psmetal/lap
[ -n "$PROGRAM" ] || PROGRAM=$OUT/gpu_ladder

case "$#:${1:-}" in
0:) GO=0 ;;
1:--user-present) GO=1 ;;
*) echo "REFUSED: gpu_ladder.sh [--user-present], and nothing else"; exit 4 ;;
esac

# Why no job may start now (empty: one may).
why_not() {
  local f g
  for f in "$WORK/rayspeed/offq/OWNER" "$WORK/LAPTOP_LOCK"; do
    [ -e "$f" ] && { echo "the laptop's GPU is taken: $f ($(head -c 120 "$f" | tr '\n' ' '))"; return; }
  done
  for g in nps5-title ps4_app; do pgrep -x "$g" >/dev/null && { echo "a game runs ($g)"; return; }; done
  pgrep -f 'conf_[a-z0-9_]*_test' >/dev/null && { echo "a test suite runs on the GPU"; return; }
  pgrep -x gpu_ladder >/dev/null && { echo "another ladder runs"; return; }
  pmset -g batt | grep -q 'AC Power' || { echo "on battery"; return; }
  ls "$REPORTS_1" >/dev/null 2>&1 || { echo "cannot read $REPORTS_1 (it would not see macOS's reports)"; return; }
  [ ! -e "$REPORTS_2" ] || ls "$REPORTS_2" >/dev/null 2>&1 || echo "cannot read $REPORTS_2"
}

# How many reports of a kind there are, and the newest one's name.
reports() {
  local list
  list=$(ls -t "$REPORTS_1/$1"* "$REPORTS_2/$1"* 2>/dev/null)
  if [ -z "$list" ]; then echo "0"; else echo "$(echo "$list" | wc -l | tr -d ' ') $(basename "$(echo "$list" | head -1)")"; fi
}
state() { echo "gpuEvent $(reports gpuEvent); WindowServer $(reports WindowServer), pid $(pgrep -x WindowServer | head -1)"; }

# An earlier one that macOS ended a job of: that is the answer, and nobody needs a second.
answered() { grep -l '^LAST: .*macOS ended: [ml]' "$OUT"/ladder-*.txt 2>/dev/null | head -1; }

echo "Steps: many, then long: $STEPS ms. Program: $PROGRAM"
[ -e "$WORK/psmetal/LAPTOP_STOP" ] && echo "LAPTOP_STOP is set ($(tail -1 "$WORK/psmetal/LAPTOP_STOP")). It is for games: this goes on, and leaves it as it is."
why=$(why_not)
[ -n "$why" ] || { f=$(answered); [ -z "$f" ] || why="macOS has ended a job of this test already: $f"; }
[ -n "$why" ] || [ -x "$PROGRAM" ] || why="there is no program ($PROGRAM)"
if [ $GO = 0 ]; then
  echo "Now: $(state)"
  if [ -n "$why" ]; then echo "It would REFUSE: $why."; else echo "It would start."; fi
  echo "Nothing was started: that takes --user-present, with the USER in front of the Mac."
  exit 0
fi
[ -z "$why" ] || { echo "REFUSED: $why"; exit 4; }

LOG=$OUT/ladder-$(date +%Y%m%d-%H%M%S).txt
say() { echo "$*" | tee -a "$LOG"; }
FIRST=$(state)
BEST_many=none BEST_long=none ENDED=none ENDED_MS=0 DONE=0
PREV=none PREV_MS=0 # the job before
SECONDS=0

# The last line, and out.
end() {
  local guard="not shown"
  if [ "$ENDED" != none ]; then
    if [ "$ENDED_MS" -le 1600 ]; then guard="TOO LATE (macOS was there by $ENDED_MS ms)"; else guard="in time for these jobs"; fi
  elif [ $DONE = 1 ]; then
    guard="in time for these jobs (none was ended)"
  fi
  [ -z "$1" ] || say "STOPPED: $1"
  say "LAST: longest that came back: many $BEST_many, long $BEST_long; shortest that macOS ended: $ENDED. The guard's 0.75/1.5 s: $guard. ($SECONDS s)"
  say "The log: $LOG"
  [ $DONE = 1 ] && [ "$ENDED" = none ] && exit 0
  exit 1
}
trap 'end "interrupted"' INT TERM HUP

say "$(date '+%F %T') $(sysctl -n machdep.cpu.brand_string), macOS $(sw_vers -productVersion) ($(sw_vers -buildVersion)); $FIRST"
for shape in many long; do
  for ms in $STEPS; do
    rest=3; [ "$ms" -ge 500 ] && rest=5 # (a report of macOS takes a moment)
    [ $((SECONDS + ms / 1000 + rest)) -le "$LIMIT" ] || end "the time limit of $LIMIT s"
    why=$(why_not); [ -z "$why" ] || end "$why"
    now=$(state); [ "$now" = "$FIRST" ] || { ENDED="$PREV (its report came late)"; ENDED_MS=$PREV_MS; end "a new report: $FIRST -> $now"; }
    text=$(perl -e 'alarm shift; exec @ARGV or exit 126' $((ms / 1000 + HANG)) "$PROGRAM" "$shape" "$ms" 2>&1); rc=$?
    [ $rc = 0 ] || rest=5
    sleep $rest
    now=$(state)
    gpu=$(echo "$text" | sed -n 's/^RESULT .*(GPU \([0-9]*\) ms).*/\1/p' | tail -1)
    wall=$(echo "$text" | sed -n 's/^RESULT .* after \([0-9]*\) ms.*/\1/p' | tail -1)
    new=no; [ "$now" = "$FIRST" ] || new="YES: $now"
    say "$(date +%T) $shape asked $ms ms, GPU ${gpu:--} ms, wall ${wall:--} ms, exit $rc, new reports: $new"
    if [ $rc = 20 ] || [ "$new" != no ]; then
      ENDED="$shape $ms ms (after ${wall:-?} ms)"; ENDED_MS=$ms
      [ -n "$wall" ] && [ "$wall" -lt "$ms" ] && ENDED_MS=$wall # (it did not wait for the end of the job)
      say "  $(echo "$text" | tail -1 | cut -c1-300)"
      end "macOS ended a job or wrote a report at $shape $ms ms"
    fi
    if [ $rc != 0 ]; then
      say "  $(echo "$text" | tail -1 | cut -c1-300)"
      end "$shape $ms ms did not end well (exit $rc)"
    fi
    eval "BEST_$shape='$ms ms (GPU ${gpu:-?})'" # (the GPU's own time is what counts)
    PREV="$shape $ms ms" PREV_MS=$ms
  done
done
DONE=1
end ""
