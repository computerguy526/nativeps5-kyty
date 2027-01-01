#!/bin/bash
# corpus.sh - a title's shaders through psm's converter without the game, on the build machine (all paths are there).
#   corpus.sh build                      psm_corpus_dump (from the objects of a finished kyty_gpu_psm build) + psm_spirv_tool
#   corpus.sh dump <name> <programs.bin> <env file>   SPIR-V of every permutation of a program cache -> $C/spv/<name>
#   corpus.sh convert <name>...          SPIR-V -> MSL -> library -> pipeline; failures by cause (compile only, no GPU work)
#   corpus.sh guest import <programs.bin> <FILE.guest>   a program cache's compute programs as a guest-code journal (psm_guest_code.h)
#   corpus.sh guest translate <FILE.guest> [env file]   every permutation translated again with the env file's KYTY_* words: modules built / refused, time
#   corpus.sh cfgtest                    builds and runs cfg_routes_test (recompiler CFG options) from the same objects (no game data)
#   corpus.sh flattest                   builds and runs flat_writes_test (KYTY_REFUSE_FLAT_WRITES) from the same objects
#   corpus.sh slotstest                  builds and runs call_slots_test (KYTY_CALL_TARGET_SLOTS) from the same objects
#   corpus.sh coherenttest               builds and runs coherent_bda_test (KYTY_COHERENT_BDA_ATOMIC) from the same objects
#   corpus.sh readcalltest               builds and runs bda_read_call_test (KYTY_BDA_READ_CALL) from the same objects
#   corpus.sh postest                    builds and runs position_cull_test (KYTY_POSITION_NONFINITE_CULL) from the same objects
#   corpus.sh replay <cap.dispcap> [cs_replay options]   builds tests/psm/val/cs_replay.mm (headless, needs only PSM_TREE's headers) and
#                                        replays an NPS5_PSM_DISPCAP capture (--a DIR --b DIR --oracle split ...); `replay --selftest`
#   corpus.sh guest disasm <FILE.guest> <hash>   the guest (GCN) text of that shader hash (psm_guest_tool disasm)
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
  inc=(-Isrc -I"$R/src/compat/arm64" -I"$R/src" -I"$BD" -I$SC/include -I/opt/homebrew/include)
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
guest)
  cd "$BD" || exit 1
  ninja -t commands kyty_gpu_psm > "$C/cmds.txt" || exit 1
  cc=$(grep "psm_seam_codegen.cpp.o -c" "$C/cmds.txt" | sed -E 's/^ccache //; s/ -MD -MT .*$//; s/ -Dkyty_gpu_psm_EXPORTS//')
  ln=$(tail -1 "$C/cmds.txt" | sed -E 's/^: && //; s/ -dynamiclib / /; s/ -install_name [^ ]+//; s/ -o kyty_gpu_psm.dylib / /; s/ && :$//; s/ -Wl,-undefined,error / /')
  # shellcheck disable=SC2086 # (a command line)
  if [ "$SRC/tests/psm/corpus/psm_guest_tool.cpp" -nt "$C/bin/psm_guest_tool" ] || [ ! -x "$C/bin/psm_guest_tool" ]; then
    $cc -I"$R/tools/pipeline-list" -I"$SRC/src" -fexceptions -fno-color-diagnostics -o "$C/bin/psm_guest_tool.o" -c "$SRC/tests/psm/corpus/psm_guest_tool.cpp" || exit 2
    bash -c "$ln $C/bin/psm_guest_tool.o -Wl,-rpath,/opt/homebrew/lib -o $C/bin/psm_guest_tool" || exit 2
  fi
  case "${2:-}" in
  disasm) "$C/bin/psm_guest_tool" disasm "${3:?FILE.guest}" --hash "${4:?hash}" ;;
  import) "$C/bin/psm_guest_tool" import --programs "${3:?programs.bin}" --out "${4:?FILE.guest}" ;;
  translate) if [ -n "${4:-}" ]; then set -a; . "$4" || exit 1; set +a; fi; nice -n 10 "$C/bin/psm_guest_tool" translate "${3:?FILE.guest}" --jobs "$J" ;;
  *) echo "guest import|translate|disasm"; exit 2 ;;
  esac ;;
cfgtest)
  cd "$BD" || exit 1
  ninja -t commands kyty_gpu_psm > "$C/cmds.txt" || exit 1
  cc=$(grep "psm_seam_codegen.cpp.o -c" "$C/cmds.txt" | sed -E 's/^ccache //; s/ -MD -MT .*$//; s/ -Dkyty_gpu_psm_EXPORTS//')
  ln=$(tail -1 "$C/cmds.txt" | sed -E 's/^: && //; s/ -dynamiclib / /; s/ -install_name [^ ]+//; s/ -o kyty_gpu_psm.dylib / /; s/ && :$//; s/ -Wl,-undefined,error / /')
  # shellcheck disable=SC2086 # (a command line)
  $cc -I"$SRC/src" -fexceptions -fno-color-diagnostics -o "$C/bin/cfg_routes_test.o" -c "$SRC/tests/psm/corpus/cfg_routes_test.cpp" || exit 2
  bash -c "$ln $C/bin/cfg_routes_test.o -Wl,-rpath,/opt/homebrew/lib -o $C/bin/cfg_routes_test" || exit 2
  "$C/bin/cfg_routes_test" ;;
flattest)
  cd "$BD" || exit 1
  ninja -t commands kyty_gpu_psm > "$C/cmds.txt" || exit 1
  cc=$(grep "psm_seam_codegen.cpp.o -c" "$C/cmds.txt" | sed -E 's/^ccache //; s/ -MD -MT .*$//; s/ -Dkyty_gpu_psm_EXPORTS//')
  ln=$(tail -1 "$C/cmds.txt" | sed -E 's/^: && //; s/ -dynamiclib / /; s/ -install_name [^ ]+//; s/ -o kyty_gpu_psm.dylib / /; s/ && :$//; s/ -Wl,-undefined,error / /')
  # shellcheck disable=SC2086 # (a command line)
  $cc -I"$SRC/src" -fexceptions -fno-color-diagnostics -o "$C/bin/flat_writes_test.o" -c "$SRC/tests/psm/corpus/flat_writes_test.cpp" || exit 2
  bash -c "$ln $C/bin/flat_writes_test.o -Wl,-rpath,/opt/homebrew/lib -o $C/bin/flat_writes_test" || exit 2
  "$C/bin/flat_writes_test" ;;
coherenttest)
  cd "$BD" || exit 1
  ninja -t commands kyty_gpu_psm > "$C/cmds.txt" || exit 1
  cc=$(grep "psm_seam_codegen.cpp.o -c" "$C/cmds.txt" | sed -E 's/^ccache //; s/ -MD -MT .*$//; s/ -Dkyty_gpu_psm_EXPORTS//')
  ln=$(tail -1 "$C/cmds.txt" | sed -E 's/^: && //; s/ -dynamiclib / /; s/ -install_name [^ ]+//; s/ -o kyty_gpu_psm.dylib / /; s/ && :$//; s/ -Wl,-undefined,error / /')
  # shellcheck disable=SC2086 # (a command line)
  $cc -I"$SRC/src" -fexceptions -fno-color-diagnostics -o "$C/bin/coherent_bda_test.o" -c "$SRC/tests/psm/corpus/coherent_bda_test.cpp" || exit 2
  bash -c "$ln $C/bin/coherent_bda_test.o -Wl,-rpath,/opt/homebrew/lib -o $C/bin/coherent_bda_test" || exit 2
  "$C/bin/coherent_bda_test" ;;
readcalltest)
  cd "$BD" || exit 1
  ninja -t commands kyty_gpu_psm > "$C/cmds.txt" || exit 1
  cc=$(grep "psm_seam_codegen.cpp.o -c" "$C/cmds.txt" | sed -E 's/^ccache //; s/ -MD -MT .*$//; s/ -Dkyty_gpu_psm_EXPORTS//')
  ln=$(tail -1 "$C/cmds.txt" | sed -E 's/^: && //; s/ -dynamiclib / /; s/ -install_name [^ ]+//; s/ -o kyty_gpu_psm.dylib / /; s/ && :$//; s/ -Wl,-undefined,error / /')
  # shellcheck disable=SC2086 # (a command line)
  $cc -I"$SRC/src" -fexceptions -fno-color-diagnostics -o "$C/bin/bda_read_call_test.o" -c "$SRC/tests/psm/corpus/bda_read_call_test.cpp" || exit 2
  bash -c "$ln $C/bin/bda_read_call_test.o -Wl,-rpath,/opt/homebrew/lib -o $C/bin/bda_read_call_test" || exit 2
  "$C/bin/bda_read_call_test" ;;
slotstest)
  cd "$BD" || exit 1
  ninja -t commands kyty_gpu_psm > "$C/cmds.txt" || exit 1
  cc=$(grep "psm_seam_codegen.cpp.o -c" "$C/cmds.txt" | sed -E 's/^ccache //; s/ -MD -MT .*$//; s/ -Dkyty_gpu_psm_EXPORTS//')
  ln=$(tail -1 "$C/cmds.txt" | sed -E 's/^: && //; s/ -dynamiclib / /; s/ -install_name [^ ]+//; s/ -o kyty_gpu_psm.dylib / /; s/ && :$//; s/ -Wl,-undefined,error / /')
  # shellcheck disable=SC2086 # (a command line)
  $cc -I"$SRC/src" -fexceptions -fno-color-diagnostics -o "$C/bin/call_slots_test.o" -c "$SRC/tests/psm/corpus/call_slots_test.cpp" || exit 2
  bash -c "$ln $C/bin/call_slots_test.o -Wl,-rpath,/opt/homebrew/lib -o $C/bin/call_slots_test" || exit 2
  "$C/bin/call_slots_test" ;;
postest)
  cd "$BD" || exit 1
  ninja -t commands kyty_gpu_psm > "$C/cmds.txt" || exit 1
  cc=$(grep "psm_seam_codegen.cpp.o -c" "$C/cmds.txt" | sed -E 's/^ccache //; s/ -MD -MT .*$//; s/ -Dkyty_gpu_psm_EXPORTS//')
  ln=$(tail -1 "$C/cmds.txt" | sed -E 's/^: && //; s/ -dynamiclib / /; s/ -install_name [^ ]+//; s/ -o kyty_gpu_psm.dylib / /; s/ && :$//; s/ -Wl,-undefined,error / /')
  # shellcheck disable=SC2086 # (a command line)
  $cc -I"$SRC/src" -fexceptions -fno-color-diagnostics -o "$C/bin/position_cull_test.o" -c "$SRC/tests/psm/corpus/position_cull_test.cpp" || exit 2
  bash -c "$ln $C/bin/position_cull_test.o -Wl,-rpath,/opt/homebrew/lib -o $C/bin/position_cull_test" || exit 2
  "$C/bin/position_cull_test" ;;
replay)
  shift
  cd "$SRC" || exit 1
  T=$R/3rdparty; SC=/opt/homebrew/opt/spirv-cross
  inc=(-Isrc -I"$R/src/compat/arm64" -I"$R/src" -I"$BD" -I$SC/include -I/opt/homebrew/include)
  for d in fmt/include magic_enum/include/magic_enum SPIRV-Headers/include SPIRV-Tools/include xxHash VulkanMemoryAllocator/include tracy/public cpuinfo/include stb; do inc+=(-isystem "$T/$d"); done
  if [ ! -x "$C/bin/cs_replay" ] || [ -n "$(find tests/psm/val/cs_replay.mm src/graphics/psm/psm_dispcap_format.cpp src/graphics/psm/psm_dispcap_format.h src/graphics/psm/psm_spirv.cpp -newer "$C/bin/cs_replay" 2>/dev/null)" ]; then
    xcrun clang++ -std=c++20 -arch arm64 -O2 -g -fobjc-arc -fexceptions -DXXH_INLINE_ALL -DKYTY_PSM=1 -DKYTY_GPU_BUILDING_DLL=1 -DKYTY_GPU_DYLIB=1 -Wno-deprecated-declarations -Wno-nullability-completeness "${inc[@]}" \
      -x objective-c++ tests/psm/val/cs_replay.mm -x c++ src/graphics/psm/psm_spirv.cpp src/graphics/psm/psm_segptr.cpp src/graphics/psm/psm_dispcap_format.cpp -x none \
      $SC/lib/libspirv-cross-msl.a $SC/lib/libspirv-cross-glsl.a $SC/lib/libspirv-cross-core.a -lcompression -framework Foundation -framework Metal -o "$C/bin/cs_replay.new" || exit 2
    mv "$C/bin/cs_replay.new" "$C/bin/cs_replay"
  fi
  if [ "${1:-}" = "--selftest" ]; then "$C/bin/cs_replay" --selftest; else "$C/bin/cs_replay" --cap "${1:?cap.dispcap}" "${@:2}"; fi ;;
*) sed -n '2,17p' "$0"; exit 2 ;;
esac
