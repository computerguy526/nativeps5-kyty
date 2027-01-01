# SPDX-License-Identifier: GPL-2.0-only
# Tests of tools/keel/census.py: canned link map and coverage text, then (macOS) a real tiny dylib.
#   python3 -I tests/keel/census_test.py
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("census", os.path.join(here, "..", "..", "tools", "keel", "census.py"))
census = importlib.util.module_from_spec(spec)
spec.loader.exec_module(census)

failed = 0
checks = 0


def check(c, what):
    global failed, checks
    checks += 1
    if not c:
        failed += 1
        print("FAILED", what)


# ---- grouping ----
for path, want in [
    ("/b/src/graphics/psm/psm_draw.mm.o", "psm (renderer)"),
    ("/b/src/graphics/shader/ir/x.cpp.o", "gcn (shader recompiler)"),
    ("/b/src/graphics/guest_gpu/graphicsRun.cpp.o", "guest_gpu (command processor)"),
    ("/b/src/graphics/presentation/videoOut.cpp.o", "presentation (window, videoOut)"),
    ("/b/src/graphics/host_gpu/renderer/a.o", "host_gpu (carried helpers)"),
    ("/b/src/libs/agc.cpp.o", "libs/agc"),
    ("/b/src/libs/network.cpp.o", "libs (other)"),
    ("/b/src/kernel/memory.cpp.o", "kernel"),
    ("/b/src/hybrid/kytyGpuBridge.cpp.o", "hybrid (bridge)"),
    ("/b/src/keel/cap/capApi.cpp.o", "keel"),
    ("/b/_deps/sdl-build/libSDL3.a(SDL.c.o)", "third party"),
    ("/Applications/Xcode/usr/lib/libSystem.tbd", "system"),
    ("linker synthesized", "system"),
    ("/somewhere/else.o", "other"),
]:
    check(census.group_of(path) == want, "group_of " + path)

# ---- a canned link map ----
MAP = """# Path: x.dylib
# Arch: arm64
# Object files:
[  0] linker synthesized
[  1] /b/src/libs/agc.cpp.o
[  2] /b/src/libs/network.cpp.o
[  3] /b/src/graphics/psm/psm_draw.mm.o
[  4] /b/_deps/lib.a(foo.o)
# Sections:
# Address\tSize    \tSegment\tSection
0x000002C8\t0x00000044\t__TEXT\t__text
# Symbols:
# Address\tSize    \tFile  Name
0x000002C8\t0x00000100\t[  1] _AgcDcbDraw
0x000003C8\t0x00000040\t[  1] _AgcCbNop
0x00000408\t0x00000200\t[  3] _PsmDraw
0x00000608\t0x00000010\t[  0] compact unwind info

# Dead Stripped Symbols:
#        \tSize    \tFile  Name
<<dead>>\t0x00001000\t[  2] _NetworkInit
<<dead>>\t0x00000800\t[  2] _NetworkSend
<<dead>>\t0x00000020\t[  1] _AgcUnused
<<dead>>\t0x00000100\t[  4] _foo
"""
objs, live, dead = census.parse_map(MAP)
check(len(objs) == 5, "5 objects")
check(live[1] == 0x140 and live[3] == 0x200 and live[0] == 0x10, "live bytes per object")
check(dead[2] == 0x1800 and dead[1] == 0x20, "dead bytes per object")
per_obj, groups = census.census_map(MAP)
byg = {g["group"]: g for g in groups}
check(byg["libs/agc"]["live"] == 0x140 and byg["libs/agc"]["dead"] == 0x20, "agc group")
check(byg["libs (other)"]["live"] == 0 and byg["libs (other)"]["live_objects"] == 0
      and byg["libs (other)"]["dead"] == 0x1800, "network group is entirely dead")
check(byg["psm (renderer)"]["live_objects"] == 1, "psm reached")
check(byg["third party"]["live_objects"] == 0, "archive member dead")
check(groups[0]["live"] >= groups[-1]["live"], "sorted by live bytes")
text = census.format_groups(groups)
check("TOTAL" in text and "libs (other)" in text, "table text")
# empty / odd input must not crash
check(census.census_map("")[1] == [], "empty map")
check(census.census_map("# Symbols:\ngarbage\n")[1] == [], "garbage lines ignored")

# ---- coverage json ----
COV = {"data": [{"files": [
    {"filename": "/b/src/libs/agc.cpp", "summary": {"functions": {"count": 161, "covered": 120}}},
    {"filename": "/b/src/libs/network.cpp", "summary": {"functions": {"count": 300, "covered": 0}}},
    {"filename": "/b/src/graphics/guest_gpu/graphicsRun.cpp", "summary": {"functions": {"count": 90, "covered": 70}}},
]}]}
per_file, g = census.census_cov(COV)
byg = {x["group"]: x for x in g}
check(byg["libs (other)"]["files_run"] == 0 and byg["libs (other)"]["functions"] == 300, "cov: network never run")
check(byg["libs/agc"]["functions_run"] == 120, "cov: agc")
check("functions run" in census.format_cov(g), "cov table")
check(census.census_cov({})[1] == [], "cov empty")

# ---- command line: tsv output ----
tmp = tempfile.mkdtemp()
try:
    mp = os.path.join(tmp, "x.map")
    open(mp, "w").write(MAP)
    out = os.path.join(tmp, "o.tsv")
    rc = census.main(["census.py", "map", mp, "--tsv", out])
    rows = open(out).read().splitlines()
    check(rc == 0 and rows[0] == "name\tgroup\tlive\tdead" and len(rows) == 6, "tsv written")
    check(census.main(["census.py"]) == 2 and census.main(["census.py", "bogus", "x"]) == 2, "usage")

    # ---- a real tiny dylib (clang on macOS) ----
    if shutil.which("clang") and sys.platform == "darwin":
        d = os.path.join(tmp, "lib")
        os.makedirs(d)
        srcs = {
            "a.c": "int helper_b(int);\n__attribute__((visibility(\"default\"))) int api_entry(int x){return helper_b(x)+1;}\n",
            "b.c": "int helper_b(int x){return x*3;}\nint unused_in_b(int x){return x*5;}\n",
            "c.c": "int only_c(int x){return x*7+1;}\n",
        }
        for n, s in srcs.items():
            open(os.path.join(d, n), "w").write(s)
        open(os.path.join(d, "exp.txt"), "w").write("_api_entry\n")
        subprocess.run(["clang", "-c", "-ffunction-sections", "a.c", "b.c", "c.c"], cwd=d, check=True)
        subprocess.run(["clang", "-dynamiclib", "a.o", "b.o", "c.o", "-o", "t.dylib", "-Wl,-dead_strip",
                        "-Wl,-map,t.map", "-Wl,-exported_symbols_list,exp.txt"], cwd=d, check=True)
        per_obj, groups = census.census_map(open(os.path.join(d, "t.map")).read())
        by = {os.path.basename(r["name"]): r for r in per_obj}
        check(by["a.o"]["live"] > 0, "real: a.o reached (exported)")
        check(by["b.o"]["live"] > 0 and by["b.o"]["dead"] > 0, "real: b.o partly reached")
        check(by["c.o"]["live"] == 0 and by["c.o"]["dead"] > 0, "real: c.o not reached")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("keel census: %d checks, %d failed" % (checks, failed))
sys.exit(1 if failed else 0)
