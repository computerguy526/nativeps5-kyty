#!/bin/bash
# gpu_ladder_test.sh: gpu_ladder.sh with made-up folders, made-up commands and a script in the place of its program. Nothing of it
# touches a GPU (and gpu_ladder.sh refuses a real program in a test).
set -u
HERE=$(cd "$(dirname "$0")" && pwd); S=$HERE/gpu_ladder.sh
fails=0; checks=0; name=
check() { checks=$((checks + 1)); if ! eval "$1"; then fails=$((fails + 1)); echo "FAIL $name: $1"; echo "$out" | tail -4 | sed 's/^/       /'; fi; }

# A new made-up Mac. plan: lines "shape ms what", what = an exit code, report, swap, ws, pid, game, owner, hang.
new() {
  name=$1; T=$(mktemp -d "${TMPDIR:-/tmp}/gpu_ladder_test.XXXXXX"); [ -n "$T" ] && [ -d "$T" ] || { echo "no folder for the test"; exit 9; }
  mkdir -p $T/bin $T/reports1 $T/reports2 $T/work/rayspeed/offq $T/work/psmetal/lap
  : > $T/plan; : > $T/calls; : > $T/naps; echo 416 > $T/pid; echo "Now drawing from 'AC Power'" > $T/power; echo x > $T/reports1/gpuEvent-old-1.ips
  printf '#!/bin/bash\ncat %s/power\n' $T > $T/bin/pmset
  printf '#!/bin/bash\necho $1 >> %s/naps\n' $T > $T/bin/sleep
  printf '#!/bin/bash\ncase "$*" in "-x WindowServer") cat %s/pid;; "-x nps5-title") [ -e %s/late ] && mv %s/late %s/reports1/gpuEvent-late.ips; [ -e %s/game ];; *conf_*) [ -e %s/suite ];; *) exit 1;; esac\n' $T $T $T $T $T $T > $T/bin/pgrep
  cat > $T/gpu_ladder <<'P'
#!/bin/bash
T=$(dirname "$0"); echo "$1 $2" >> $T/calls
what=$(awk -v s="$1" -v m="$2" '$1==s && $2==m {print $3}' $T/plan)
case "$what" in
20) echo "RESULT $1 $2 ms asked: ENDED BY THE SYSTEM after $2 ms (GPU 0 ms): Caused GPU Timeout Error"; exit 20;;
early) echo "RESULT $1 $2 ms asked: ENDED BY THE SYSTEM after 1200 ms (GPU 0 ms): Caused GPU Timeout Error"; exit 20;;
21) echo "RESULT TOO LONG: not back after 999 ms; leaving"; exit 21;;
2) echo "RESULT FAILED: cannot measure"; exit 2;;
report) touch $T/reports1/gpuEvent-new.ips;;
user) touch $T/reports2/gpuEvent-new.ips;;
swap) rm $T/reports1/gpuEvent-old-1.ips; touch $T/reports1/gpuEvent-new.ips;;
ws) touch $T/reports1/WindowServer-new.ips;;
pid) echo 999 > $T/pid;;
game) touch $T/game;;
owner) echo someone > $T/work/rayspeed/offq/OWNER;;
late) touch $T/late;;
hang) exec /bin/sleep 20;;
esac
echo "RESULT $1 $2 ms asked: came back after $2 ms (GPU $(($2 - 1)) ms)"
P
  chmod +x $T/bin/* $T/gpu_ladder; }
go() { [ -n "$T" ] && [ -d "$T" ] || { echo "no made-up Mac"; exit 9; }
  out=$(GPU_LADDER_TEST=$T GPU_LADDER_LIMIT=${LIM:-} GPU_LADDER_HANG=${HANG:-} bash $S "$@" 2>&1); rc=$?; calls=$(wc -l < $T/calls | tr -d ' '); lines=$(cat $T/work/psmetal/lap/ladder-*.txt 2>/dev/null); last=$(echo "$lines" | grep '^LAST'); }
over() { rm -rf "$T"; }

new "without the word"; go; check '[ $rc = 0 ] && [ $calls = 0 ]'; check '[[ "$out" == *"Nothing was started"* && "$out" == *"It would start."* ]]'; check '[ -z "$lines" ]'; over
for w in --force -y --user "--user-present x" ""; do new "word '$w'"; if [ -n "$w" ]; then go $w; else go ""; fi; check '[ $rc = 4 ] && [ $calls = 0 ]'; over; done

refused() { check '[ $rc = 4 ] && [ $calls = 0 ] && [ -z "$lines" ]'; check '[[ "$out" == *REFUSED* ]]'; : > $T/calls; go; check '[ $rc = 0 ] && [ $calls = 0 ]'; check '[[ "$out" == *"It would REFUSE"* ]]'; over; }
new "OWNER"; touch $T/work/rayspeed/offq/OWNER; go --user-present; refused
new "LAPTOP_LOCK"; touch $T/work/LAPTOP_LOCK; go --user-present; refused
new "a game"; touch $T/game; go --user-present; refused
new "a suite"; touch $T/suite; go --user-present; refused
new "battery"; echo "Now drawing from 'Battery Power'" > $T/power; go --user-present; refused
new "no reports to read"; rm -r $T/reports1; go --user-present; refused
new "no program"; chmod -x $T/gpu_ladder; go --user-present; refused
new "answered before"; echo "LAST: longest that came back: many 100 ms, long none; shortest that macOS ended: many 200 ms (after 180 ms). x" > $T/work/psmetal/lap/ladder-1.txt; go --user-present; check '[ $rc = 4 ] && [ $calls = 0 ]'; check '[[ "$out" == *"already"* ]]'; over
new "a test without a folder"; out=$(GPU_LADDER_TEST= bash $S --user-present 2>&1); rc=$?; check '[ $rc = 4 ]'; check '[[ "$out" == *"needs a script"* ]]'; over
new "a real program"; cp /bin/ls $T/gpu_ladder; go --user-present; check '[ $rc = 4 ]'; check '[[ "$out" == *"needs a script"* ]]'; over

new "all come back"; echo stop > $T/work/psmetal/LAPTOP_STOP; go --user-present
check '[ $rc = 0 ] && [ $calls = 18 ]'; check '[[ "$out" == *"LAPTOP_STOP is set"* ]] && [ -e $T/work/psmetal/LAPTOP_STOP ]'
check '[ "$(tr "\n" "," < $T/calls)" = "many 100,many 200,many 300,many 400,many 500,many 750,many 1000,many 1500,many 2000,long 100,long 200,long 300,long 400,long 500,long 750,long 1000,long 1500,long 2000," ]'
check '[ "$(tr "\n" " " < $T/naps)" = "3 3 3 3 5 5 5 5 5 3 3 3 3 5 5 5 5 5 " ]'
check '[ $(echo "$lines" | grep -c " asked ") = 18 ]'; check '[[ "$lines" == *"many asked 750 ms, GPU 749 ms, wall 750 ms, exit 0, new reports: no"* ]]'
check '[[ "$last" == *"many 2000 ms (GPU 1999), long 2000 ms (GPU 1999); shortest that macOS ended: none."*"in time for these jobs (none was ended)"* ]]'
go --user-present; check '[ $rc = 0 ]'; over # (nothing was ended: it may be asked again)

stops() { check '[ $rc = 1 ] && [ $calls = '$1' ]'; check '[[ "$last" == *"'"$2"'"* ]]'; check '[[ "$out" == *STOPPED* ]]'; }
new "ended at 750"; echo "many 750 20" > $T/plan; go --user-present; stops 6 "many 500 ms (GPU 499), long none; shortest that macOS ended: many 750 ms (after 750 ms). The guard's 0.75/1.5 s: TOO LATE"
: > $T/calls; go --user-present; check '[ $rc = 4 ] && [ $calls = 0 ]'; over # never again
new "ended at 2000"; echo "long 2000 20" > $T/plan; go --user-present; stops 18 "many 2000 ms (GPU 1999), long 1500 ms (GPU 1499); shortest that macOS ended: long 2000 ms (after 2000 ms). The guard's 0.75/1.5 s: in time"; over
new "ended in the middle"; echo "many 2000 early" > $T/plan; go --user-present; stops 9 "shortest that macOS ended: many 2000 ms (after 1200 ms). The guard's 0.75/1.5 s: TOO LATE (macOS was there by 1200 ms)"; over
new "too long"; echo "many 300 21" > $T/plan; go --user-present; stops 3 "many 200 ms (GPU 199), long none; shortest that macOS ended: none. The guard's 0.75/1.5 s: not shown"; over
new "no measure"; echo "long 100 2" > $T/plan; go --user-present; stops 10 "many 2000 ms (GPU 1999), long none; shortest that macOS ended: none. The guard's 0.75/1.5 s: not shown"; over
new "a report"; echo "many 400 report" > $T/plan; go --user-present; stops 4 "many 300 ms (GPU 299), long none; shortest that macOS ended: many 400 ms"; check '[[ "$lines" == *"exit 0, new reports: YES"* ]]'; over
new "a user's report"; echo "many 400 user" > $T/plan; go --user-present; stops 4 "shortest that macOS ended: many 400 ms"; over
new "another newest report"; echo "many 100 swap" > $T/plan; go --user-present; stops 1 "shortest that macOS ended: many 100 ms"; over
new "a late report"; echo "many 200 late" > $T/plan; go --user-present; stops 2 "shortest that macOS ended: many 200 ms (its report came late). The guard's 0.75/1.5 s: TOO LATE"; over
new "WindowServer report"; echo "many 500 ws" > $T/plan; go --user-present; stops 5 "shortest that macOS ended: many 500 ms"; over
new "another WindowServer"; echo "many 500 pid" > $T/plan; go --user-present; stops 5 "shortest that macOS ended: many 500 ms"; over
new "a game starts"; echo "many 200 game" > $T/plan; go --user-present; stops 2 "shortest that macOS ended: none. The guard's 0.75/1.5 s: not shown"; over
new "an owner comes"; echo "long 200 owner" > $T/plan; go --user-present; stops 11 "shortest that macOS ended: none"; over
new "time"; LIM=6 go --user-present; check '[ $rc = 1 ] && [ $calls -ge 1 ] && [ $calls -le 8 ]'; check '[[ "$last" == *"long none; shortest that macOS ended: none"* ]]'; check '[[ "$out" == *"time limit"* ]]'; over
new "it hangs"; echo "many 100 hang" > $T/plan; HANG=1 go --user-present; stops 1 "many none, long none; shortest that macOS ended: none"; over

echo "gpu_ladder_test: $checks checks, $fails failures"; [ $fails = 0 ]
