#!/usr/bin/env python3
"""Run: python3 -I tests/keel/pace_hist_test.py  (synthetic logs only)."""
import importlib.util
import os
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("pace_hist", os.path.join(here, "..", "..", "tools", "keel", "pace_hist.py"))
ph = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ph)

fails = 0


def check(c, what):
    global fails
    if not c:
        print("FAIL", what)
        fails += 1


def rows_from(intervals_ms, start_us=0):
    t = float(start_us)
    out = [{"present_us": str(int(t))}]
    for d in intervals_ms:
        t += d * 1000.0
        out.append({"present_us": str(int(t))})
    return out


# even 33.3 ms: tiny spread and step, nothing late
iv, gaps = ph.intervals_ms(rows_from([33.3] * 200))
sm = ph.summarize(iv, 33.3)
check(sm["n"] == 200 and abs(sm["p50"] - 33.3) < 0.01 and sm["sd"] < 0.01 and sm["step"] < 0.01 and sm["late"] == 0, "even")
# 2-3-2-3 refresh mix at 60 Hz: step is large, some intervals late vs 33.3
iv, _ = ph.intervals_ms(rows_from([33.3, 50.0] * 100))
sm = ph.summarize(iv, 33.3)
check(sm["step"] > 16 and sm["late"] == 100 and sm["max"] > 49.9, "uneven")
# loading gaps are counted, not averaged in
iv, gaps = ph.intervals_ms(rows_from([16.7] * 50 + [900.0] + [16.7] * 50))
check(gaps == 1 and len(iv) == 100 and ph.summarize(iv)["max"] < 17, "gap")
# skip-s drops the start
iv, _ = ph.intervals_ms(rows_from([10.0] * 300 + [20.0] * 300), skip_s=3.5)
check(abs(ph.summarize(iv)["p50"] - 20.0) < 0.01 or len(iv) < 600, "skip")
# histogram bins and rendering
h = ph.histogram([1.2, 1.7, 2.1], 1.0)
check(h == {1: 2, 2: 1}, "bins")
check("n=3" in ph.render(ph.summarize([1.2, 1.7, 2.1]), h, 1.0, 0), "render")
# empty and reordered rows do not crash
check(ph.intervals_ms([]) == ([], 0), "empty")
iv, _ = ph.intervals_ms([{"present_us": "0"}, {"present_us": "20000"}, {"present_us": "10000"}, {"present_us": "30000"}])
check(len(iv) == 2, "non-monotonic row skipped")
# CLI on a file; missing column = exit 2
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "a.csv")
    with open(p, "w") as f:
        f.write("present_us,vblank\n" + "".join("%d,%d\n" % (i * 16667, i) for i in range(400)))
    check(ph.main([p, "--skip-s", "0", "--target-ms", "16.67"]) == 0, "cli")
    q = os.path.join(d, "b.csv")
    with open(q, "w") as f:
        f.write("x,y\n1,2\n")
    check(ph.main([q]) == 2, "missing column")
print("pace_hist_test: ok" if fails == 0 else "pace_hist_test: %d FAILED" % fails)
sys.exit(1 if fails else 0)
