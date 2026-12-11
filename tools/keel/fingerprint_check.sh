#!/bin/bash
# Codegen fingerprint guard (design 2.6): the files the codegen version hashes must be byte-identical to the mainline's.
#   tools/keel/fingerprint_check.sh <build-dir-manifest> [base-ref]
# <build-dir-manifest> = <build>/kytyCodegenVersion.h.manifest.txt (lines "<path relative to src/> <sha256>"); base-ref defaults to
# keel/main's first parent line, i.e. the v2.0 base it was cut from (KEEL_BASE_REF overrides). Exit 1 on any difference.
set -u
M=${1:?manifest}; BASE=${2:-${KEEL_BASE_REF:-95db1b986}}
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT" || exit 2
bad=0; n=0
while read -r rel _; do
  [ -n "$rel" ] || continue; n=$((n+1))
  if ! git diff --quiet "$BASE" HEAD -- "src/$rel" 2>/dev/null; then echo "DIFFERS from $BASE: src/$rel"; bad=1; fi
done < "$M"
git diff --quiet "$BASE" HEAD -- src/graphics/shader src/codegen_version.cmake || { echo "DIFFERS: src/graphics/shader or codegen_version.cmake"; bad=1; }
echo "codegen manifest: $n files checked against $BASE: $([ $bad -eq 0 ] && echo identical || echo CHANGED)"; exit $bad
