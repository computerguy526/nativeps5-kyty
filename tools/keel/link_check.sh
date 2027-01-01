#!/bin/bash
# keel link census: tools/keel/link_check.sh <keel_gpu.dylib> [legacy_stats.tsv]
# Fails when the library (a) lacks the host entry KytyGpuGetApi, (b) has an undefined symbol outside the system libraries
# (the linker's -undefined error already says so; this proves it on the finished file), (c) defines any of the retired-renderer
# stats symbols weakly, (d) is missing the installed Keel::PsmRenderer.
set -u
LIB=${1:?dylib}; HERE=$(cd "$(dirname "$0")" && pwd); LIST=${2:-$HERE/../../src/keel/front/legacy_stats.tsv}
fail=0
/usr/bin/nm -gU "$LIB" | grep -q " _KytyGpuGetApi$" || { echo "FAIL: no KytyGpuGetApi"; fail=1; }
/usr/bin/nm -gU "$LIB" | grep -q "PsmRenderer" || { echo "FAIL: no Keel::PsmRenderer"; fail=1; }
bad=$(/usr/bin/nm -u "$LIB" | grep -E "Libs.*Graphics|__ZN2vk|__ZN4Libs|Kyty" | head -5)
[ -z "$bad" ] || { echo "FAIL: undefined front-end symbols:"; echo "$bad"; fail=1; }
weak=$(/usr/bin/nm -m "$LIB" | grep "weak external" | grep -F -f <(cut -f1 "$LIST" | grep -v '^$') | head -5)
[ -z "$weak" ] || { echo "FAIL: weak legacy symbols:"; echo "$weak"; fail=1; }
echo "legacy stats symbols: $(cut -f1 "$LIST" | grep -c .), undefined (all system): $(/usr/bin/nm -u "$LIB" | wc -l | tr -d ' ')"
[ $fail -eq 0 ] && echo "link census OK"; exit $fail
