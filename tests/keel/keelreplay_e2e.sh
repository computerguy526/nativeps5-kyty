#!/bin/sh
# End-to-end test of the capture file path and tools/keel/keelreplay against a fake GPU dylib.
#   sh tests/keel/keelreplay_e2e.sh      (arm64 macOS; needs clang++ and libzstd)
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$here/../..
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
Z="-I/opt/homebrew/include -L/opt/homebrew/lib -lzstd"
SRC="$root/src/keel/cap/capRecorder.cpp $root/src/keel/cap/capApi.cpp $root/src/keel/cap/capReplay.cpp"
clang++ -std=c++20 -O1 -dynamiclib -I"$root/src" -I"$here" "$here/FakeLibMain.cpp" -o "$tmp/fake.dylib"
clang++ -std=c++20 -O1 -I"$root/src" $Z $SRC "$here/CapE2eDriver.cpp" -o "$tmp/driver"
clang++ -std=c++20 -O1 -I"$root/src" $Z $SRC "$root/tools/keel/keelreplay.cpp" -o "$tmp/keelreplay"
"$tmp/driver" "$tmp/fake.dylib" "$tmp/s.cap"
CAP_SYNC=1 "$tmp/driver" "$tmp/fake.dylib" "$tmp/sync.cap"
# (stack words of a Call hold run-specific addresses, so compare the record list, not the bytes)
"$tmp/keelreplay" list "$tmp/s.cap" > "$tmp/l1.txt"; "$tmp/keelreplay" list "$tmp/sync.cap" > "$tmp/l2.txt"
cmp -s "$tmp/l1.txt" "$tmp/l2.txt" || { echo "FAILED: dispatch_io capture lists different records than the synchronous one"; exit 1; }
fail=0
ck() { if ! eval "$1"; then echo "FAILED: $1"; fail=1; fi; }
"$tmp/keelreplay" info "$tmp/s.cap" > "$tmp/info.txt"
ck "grep -q 'Init' $tmp/info.txt"
ck "grep -q 'Call  *2' $tmp/info.txt"
ck "grep -q 'SubmitDcb  *1' $tmp/info.txt"
ck "grep -q 'End  *1' $tmp/info.txt"
"$tmp/keelreplay" list "$tmp/s.cap" 3 | head -3 | grep -q Init || { echo "FAILED list"; fail=1; }
"$tmp/keelreplay" replay "$tmp/s.cap" "$tmp/fake.dylib" > "$tmp/replay.txt" || { echo "FAILED replay exit"; cat "$tmp/replay.txt"; fail=1; }
ck "grep -q 'mismatches 0' $tmp/replay.txt"
ck "grep -q 'calls 2' $tmp/replay.txt"
# a truncated file replays its prefix and exits nonzero
size=$(wc -c < "$tmp/s.cap")
head -c $((size - 9)) "$tmp/s.cap" > "$tmp/cut.cap"
if "$tmp/keelreplay" info "$tmp/cut.cap" > "$tmp/cut.txt"; then echo "FAILED: truncated info exits 0"; fail=1; fi
ck "grep -q TRUNCATED $tmp/cut.txt"
# not a capture
echo junk > "$tmp/junk.cap"
if "$tmp/keelreplay" info "$tmp/junk.cap" 2>/dev/null; then echo "FAILED: junk accepted"; fail=1; fi
[ $fail = 0 ] && echo "keelreplay e2e: ok" || exit 1
