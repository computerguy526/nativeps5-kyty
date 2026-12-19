#!/bin/bash
# corpus.sh - a title's shaders through psm's converter without the game, on the build machine (all paths are there).
#   corpus.sh build                      psm_corpus_dump (from the objects of a finished kyty_gpu_psm build) + psm_spirv_tool
#   corpus.sh dump <name> <programs.bin> <env file>   SPIR-V of every permutation of a program cache -> $C/spv/<name>
#   corpus.sh convert <name>...          SPIR-V -> MSL -> library -> pipeline; failures by cause (compile only, no GPU work)
#   corpus.sh cfgtest                    builds and runs cfg_routes_test (recompiler CFG options) from the same objects (no game data)
#   corpus.sh coherenttest               builds and runs coherent_bda_test (KYTY_COHERENT_BDA_ATOMIC) from the same objects
#   corpus.sh quadtest                   builds and runs dpp_quad_test (KYTY_DPP_QUAD_PERM) from the same objects
# The env file holds the title's KYTY_* words (KEY=value lines: the runner's dry run prints them): they change the code.
#   PSM_TREE   the checkout that built kyty_gpu_psm (its build directory: build-psm, or PSM_BUILD), read only
#   PSM_SRC    the checkout whose converter is tested (default: this one)
#   PSM_CORPUS work directory (about 0.1 MB of SPIR-V a module); JOBS (default 4)
# Everything it writes is made from the game's shaders: local, never in git.
set -uo pipefail
export PATH=/opt/homebrew/bin:$PATH
HERE=$(cd "$(dirname "$0")" && pwd); SRC=${PSM_SRC:-$(cd "$HERE/../../.." && pwd)}
R=${PSM_TREE:-$HOME/nps5/rb/psm}; BD=${PSM_BUILD:-$R/build-psm}; C=${PSM_CORPUS:-$HOME/nps5/rb/psmcorpus}; J=${JOBS:-4}
mkdir -p "$C/bin" "$C/spv" || exit 1
case "${1:-}" in
build)
  cd "$BD" || exit 1
  ninja -t commands kyty_gpu_psm > "$C/cmds.txt" || exit 1
  # The compile flags of one psm source, and the library's link line as a program's.
  cc=$(grep "psm_seam_codegen.cpp.o -c" "$C/cmds.txt" | sed -E 's/^ccache //; s/ -MD -MT .*$//; s/ -Dkyty_gpu_psm_EXPORTS//')
  ln=$(tail -1 "$C/cmds.txt" | sed -E 's/^: && //; s/ -dynamiclib / /; s/ -install_name [^ ]+//; s/ -o kyty_gpu_psm.dylib / /; s/ && :$//; s/ -Wl,-undefined,error / /')
  # shellcheck disable=SC2086 # (a command line)
  nice -n 5 $cc -I"$R/tools/pipeline-list" -I"$R/src" -fexceptions -fno-color-diagnostics -o "$C/bin/psm_corpus_dump.o" -c "$SRC/tests/psm/corpus/psm_corpus_dump.cpp" || exit 2
  nice -n 5 bash -c "$ln $C/bin/psm_corpus_dump.o -Wl,-rpath,/opt/homebrew/lib -o $C/bin/psm_corpus_dump.new" || exit 2
  mv "$C/bin/psm_corpus_dump.new" "$C/bin/psm_corpus_dump"
  cd "$SRC" || exit 1
  T=$R/3rdparty; SC=/opt/homebrew/opt/spirv-cross
  inc=(-Isrc -I"$R/src/compat/arm64" -I"$R/src" -I"$R/build-psm" -I$SC/include -I/opt/homebrew/include)
  for d in fmt/include magic_enum/include/magic_enum SPIRV-Headers/include SPIRV-Tools/include xxHash VulkanMemoryAllocator/include tracy/public cpuinfo/include stb; do inc+=(-isystem "$T/$d"); done
  nice -n 5 xcrun clang++ -std=c++20 -arch arm64 -O2 -g -fobjc-arc -fexceptions -DKYTY_PSM=1 -DKYTY_GPU_BUILDING_DLL=1 -DKYTY_GPU_DYLIB=1 -Wno-deprecated-declarations -Wno-nullability-completeness "${inc[@]}" \
    -x objective-c++ tests/psm/psm_spirv_tool.mm -x c++ src/graphics/psm/psm_spirv.cpp -x none $SC/lib/libspirv-cross-msl.a $SC/lib/libspirv-cross-glsl.a $SC/lib/libspirv-cross-core.a \
    -framework Foundation -framework Metal -o "$C/bin/psm_spirv_tool.new" || exit 2
  mv "$C/bin/psm_spirv_tool.new" "$C/bin/psm_spirv_tool"; echo BUILD_OK ;;
dump)
  n=${2:?name}; p=${3:?programs.bin}; e=${4:?env file}
  set -a; . "$e" || exit 1; set +a
  nice -n 10 "$C/bin/psm_corpus_dump" --programs "$p" --out "$C/spv/$n" --jobs "$J" 2> "$C/spv/$n.err"; du -sh "$C/spv/$n" ;;
convert)
  shift
  for n in "$@"; do # 0x700: the variant flags the renderer uses by default
    nice -n 8 "$C/bin/psm_spirv_tool" "$C/spv/$n" --flags 0x700 --pipelines --jobs "$J" > "$C/conv.$n.log" 2>&1
    echo "== $n: $(tail -1 "$C/conv.$n.log")"; head -24 "$C/conv.$n.log" | grep -v " pass (" | cut -c1-230
  done ;;
cfgtest)
  cd "$BD" || exit 1
  ninja -t commands kyty_gpu_psm > "$C/cmds.txt" || exit 1
  cc=$(grep "psm_seam_codegen.cpp.o -c" "$C/cmds.txt" | sed -E 's/^ccache //; s/ -MD -MT .*$//; s/ -Dkyty_gpu_psm_EXPORTS//')
  ln=$(tail -1 "$C/cmds.txt" | sed -E 's/^: && //; s/ -dynamiclib / /; s/ -install_name [^ ]+//; s/ -o kyty_gpu_psm.dylib / /; s/ && :$//; s/ -Wl,-undefined,error / /')
  # shellcheck disable=SC2086 # (a command line)
  $cc -I"$SRC/src" -fexceptions -fno-color-diagnostics -o "$C/bin/cfg_routes_test.o" -c "$SRC/tests/psm/corpus/cfg_routes_test.cpp" || exit 2
  bash -c "$ln $C/bin/cfg_routes_test.o -Wl,-rpath,/opt/homebrew/lib -o $C/bin/cfg_routes_test" || exit 2
  "$C/bin/cfg_routes_test" ;;
coherenttest)
  cd "$BD" || exit 1
  ninja -t commands kyty_gpu_psm > "$C/cmds.txt" || exit 1
  cc=$(grep "psm_seam_codegen.cpp.o -c" "$C/cmds.txt" | sed -E 's/^ccache //; s/ -MD -MT .*$//; s/ -Dkyty_gpu_psm_EXPORTS//')
  ln=$(tail -1 "$C/cmds.txt" | sed -E 's/^: && //; s/ -dynamiclib / /; s/ -install_name [^ ]+//; s/ -o kyty_gpu_psm.dylib / /; s/ && :$//; s/ -Wl,-undefined,error / /')
  # shellcheck disable=SC2086 # (a command line)
  $cc -I"$SRC/src" -fexceptions -fno-color-diagnostics -o "$C/bin/coherent_bda_test.o" -c "$SRC/tests/psm/corpus/coherent_bda_test.cpp" || exit 2
  bash -c "$ln $C/bin/coherent_bda_test.o -Wl,-rpath,/opt/homebrew/lib -o $C/bin/coherent_bda_test" || exit 2
  "$C/bin/coherent_bda_test" ;;
quadtest)
  cd "$BD" || exit 1
  ninja -t commands kyty_gpu_psm > "$C/cmds.txt" || exit 1
  cc=$(grep "psm_seam_codegen.cpp.o -c" "$C/cmds.txt" | sed -E 's/^ccache //; s/ -MD -MT .*$//; s/ -Dkyty_gpu_psm_EXPORTS//')
  ln=$(tail -1 "$C/cmds.txt" | sed -E 's/^: && //; s/ -dynamiclib / /; s/ -install_name [^ ]+//; s/ -o kyty_gpu_psm.dylib / /; s/ && :$//; s/ -Wl,-undefined,error / /')
  # shellcheck disable=SC2086 # (a command line)
  $cc -I"$SRC/src" -fexceptions -fno-color-diagnostics -o "$C/bin/dpp_quad_test.o" -c "$SRC/tests/psm/corpus/dpp_quad_test.cpp" || exit 2
  bash -c "$ln $C/bin/dpp_quad_test.o -Wl,-rpath,/opt/homebrew/lib -o $C/bin/dpp_quad_test" || exit 2
  "$C/bin/dpp_quad_test" ;;
*) sed -n '2,14p' "$0"; exit 2 ;;
esac

