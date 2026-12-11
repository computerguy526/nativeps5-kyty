#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Keel census: which parts of the GPU dylib are reached (design row G11).

  census.sh map <link.map> [--tsv OUT]        per-group table from an ld64 link map (-Wl,-map,FILE).
                                              With -Wl,-dead_strip and an export list, "live" = statically
                                              reachable from the roots; "dead" = stripped.
  census.sh relink <build-dir> <target> <roots.txt> <out-dir>
                                              re-runs the target's link step (ninja -t commands) into
                                              <out-dir>/census.dylib with -dead_strip, an exported-symbols
                                              list = roots.txt (one Mach-O symbol per line, with the
                                              leading underscore) and a link map, then runs `map`.
  census.sh cov <export.json> [--tsv OUT]     per-group table from `llvm-cov export -summary-only`
                                              of a coverage run: functions executed / total per file.
                                              (Build with -fprofile-instr-generate -fcoverage-mapping, run
                                              a session, llvm-profdata merge, llvm-cov export.)
Static reachability over-approximates (a vtable keeps its methods); coverage under-approximates (only
what the recorded route ran). The census table needs both; neither is a proof alone.
"""
import json
import os
import re
import subprocess
import sys

# first match wins; paths are matched against the object / source path with '/' separators
GROUPS = [
    (r"src/graphics/psm/", "psm (renderer)"),
    (r"src/graphics/shader/", "gcn (shader recompiler)"),
    (r"src/graphics/guest_gpu/", "guest_gpu (command processor)"),
    (r"src/graphics/presentation/", "presentation (window, videoOut)"),
    (r"src/graphics/host_gpu/", "host_gpu (carried helpers)"),
    (r"src/graphics/", "graphics (other)"),
    (r"src/hybrid/", "hybrid (bridge)"),
    (r"src/keel/", "keel"),
    (r"src/libs/agc", "libs/agc"),
    (r"src/libs/", "libs (other)"),
    (r"src/kernel/", "kernel"),
    (r"src/loader/", "loader"),
    (r"src/common/", "common"),
    (r"src/", "src (other)"),
    (r"(_deps|third_party|external)/|\.a\(", "third party"),
    (r"\.tbd$|/usr/lib/|linker synthesized", "system"),
]


def group_of(path):
    p = path.replace("\\", "/")
    for rx, name in GROUPS:
        if re.search(rx, p):
            return name
    return "other"


def parse_map(text):
    objs = {}
    live = {}
    dead = {}
    section = None
    for line in text.splitlines():
        if line.startswith("# Object files:"):
            section = "obj"
            continue
        if line.startswith("# Sections:"):
            section = "sec"
            continue
        if line.startswith("# Symbols:"):
            section = "sym"
            continue
        if line.startswith("# Dead Stripped Symbols:"):
            section = "dead"
            continue
        if line.startswith("#") or not line.strip():
            continue
        if section == "obj":
            m = re.match(r"\[\s*(\d+)\]\s+(.*)$", line)
            if m:
                objs[int(m.group(1))] = m.group(2).strip()
        elif section == "sym":
            m = re.match(r"0x[0-9A-Fa-f]+\s+0x([0-9A-Fa-f]+)\s+\[\s*(\d+)\]\s+(.*)$", line)
            if m:
                i = int(m.group(2))
                live[i] = live.get(i, 0) + int(m.group(1), 16)
        elif section == "dead":
            m = re.match(r"<<dead>>\s+0x([0-9A-Fa-f]+)\s+\[\s*(\d+)\]\s+(.*)$", line)
            if m:
                i = int(m.group(2))
                dead[i] = dead.get(i, 0) + int(m.group(1), 16)
    return objs, live, dead


def census_map(text):
    """-> (rows per object, rows per group); a row = dict(name, group, live, dead)."""
    objs, live, dead = parse_map(text)
    per_obj = []
    for i, path in sorted(objs.items()):
        per_obj.append({"name": path, "group": group_of(path), "live": live.get(i, 0),
                        "dead": dead.get(i, 0)})
    groups = {}
    for r in per_obj:
        g = groups.setdefault(r["group"], {"group": r["group"], "objects": 0, "live_objects": 0,
                                           "live": 0, "dead": 0})
        g["objects"] += 1
        g["live_objects"] += 1 if r["live"] > 0 else 0
        g["live"] += r["live"]
        g["dead"] += r["dead"]
    return per_obj, sorted(groups.values(), key=lambda g: -g["live"])


def format_groups(groups):
    out = ["%-34s %8s %8s %12s %12s" % ("group", "objects", "reached", "live bytes", "dead bytes")]
    for g in groups:
        out.append("%-34s %8d %8d %12d %12d" % (g["group"], g["objects"], g["live_objects"],
                                                g["live"], g["dead"]))
    t = {k: sum(g[k] for g in groups) for k in ("objects", "live_objects", "live", "dead")}
    out.append("%-34s %8d %8d %12d %12d" % ("TOTAL", t["objects"], t["live_objects"], t["live"], t["dead"]))
    return "\n".join(out)


def census_cov(doc):
    """llvm-cov export (summary only) -> per group {files, files_run, functions, functions_run}."""
    groups = {}
    per_file = []
    for d in doc.get("data", []):
        for f in d.get("files", []):
            name = f["filename"]
            fn = f["summary"]["functions"]
            per_file.append({"name": name, "group": group_of(name), "total": fn["count"],
                             "run": fn["covered"]})
    for r in per_file:
        g = groups.setdefault(r["group"], {"group": r["group"], "files": 0, "files_run": 0,
                                           "functions": 0, "functions_run": 0})
        g["files"] += 1
        g["files_run"] += 1 if r["run"] > 0 else 0
        g["functions"] += r["total"]
        g["functions_run"] += r["run"]
    return per_file, sorted(groups.values(), key=lambda g: -g["functions"])


def format_cov(groups):
    out = ["%-34s %7s %9s %10s %12s" % ("group", "files", "files run", "functions", "functions run")]
    for g in groups:
        out.append("%-34s %7d %9d %10d %12d" % (g["group"], g["files"], g["files_run"], g["functions"],
                                              g["functions_run"]))
    return "\n".join(out)


def write_tsv(path, rows, keys):
    with open(path, "w") as f:
        f.write("\t".join(keys) + "\n")
        for r in rows:
            f.write("\t".join(str(r[k]) for k in keys) + "\n")


def relink(build, target, roots, out):
    os.makedirs(out, exist_ok=True)
    cmds = subprocess.run(["ninja", "-C", build, "-t", "commands", target], check=True,
                          capture_output=True, text=True).stdout.strip().splitlines()
    link = cmds[-1]  # the last command of a target is its link step
    m = re.search(r"\s-o\s+(\S+)", link)
    if not m:
        sys.exit("census: no -o in the link command")
    dest = os.path.join(out, "census.dylib")
    mp = os.path.join(out, "census.map")
    link = link.replace(m.group(0), " -o " + dest, 1)
    extra = " -Wl,-dead_strip -Wl,-map,%s -Wl,-exported_symbols_list,%s" % (mp, roots)
    # ninja's last command ends in " && :" (CMake's link wrapper): the flags go before it, not after it as arguments of ":".
    tail = " && :"
    if link.rstrip().endswith(tail):
        link = link.rstrip()[: -len(tail)] + extra + tail
    else:
        link += extra
    print("census: relinking into", dest, flush=True)
    subprocess.run(link, shell=True, check=True, cwd=build)
    return mp


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    cmd = argv[1]
    tsv = None
    if "--tsv" in argv:
        i = argv.index("--tsv")
        tsv = argv[i + 1]
        del argv[i:i + 2]
    if cmd == "map":
        per_obj, groups = census_map(open(argv[2], errors="replace").read())
    elif cmd == "relink":
        if len(argv) < 6:
            print(__doc__)
            return 2
        mp = relink(argv[2], argv[3], argv[4], argv[5])
        per_obj, groups = census_map(open(mp, errors="replace").read())
    elif cmd == "cov":
        per_file, groups = census_cov(json.load(open(argv[2])))
        print(format_cov(groups))
        if tsv:
            write_tsv(tsv, per_file, ["name", "group", "total", "run"])
        return 0
    else:
        print(__doc__)
        return 2
    print(format_groups(groups))
    if tsv:
        write_tsv(tsv, per_obj, ["name", "group", "live", "dead"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
