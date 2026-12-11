#!/usr/bin/env python3
"""Present-interval histogram from a KYTY_PACE_LOG csv (column present_us: when the present thread entered each flip).

usage: pace_hist.py LOG.csv [--target-ms 33.33] [--bin-ms 1.0] [--skip-s 5] [--max-ms 200]

Prints n, mean/p50/p90/p99/max, the spread (sd), the step (mean |iv[i]-iv[i-1]|, the "unevenness" the viewer feels),
how many intervals are longer than target*1.25 (late) and a text histogram. Gaps above --max-ms (loading, pauses) are counted
separately and left out. Exit 2 on a file without the column. Pure stdlib; no game data in the output.
"""
import argparse
import csv
import math
import sys


def intervals_ms(rows, skip_s=0.0, max_ms=200.0):
    """present_us column -> (intervals in ms, number of gaps above max_ms)."""
    times = [float(r["present_us"]) for r in rows if r.get("present_us", "") != ""]
    out, gaps = [], 0
    if not times:
        return out, gaps
    start = times[0] + skip_s * 1e6
    for a, b in zip(times, times[1:]):
        if a < start or b <= a:
            continue
        d = (b - a) / 1000.0
        if d > max_ms:
            gaps += 1
        else:
            out.append(d)
    return out, gaps


def quantile(sorted_v, q):
    return sorted_v[int(q * (len(sorted_v) - 1))] if sorted_v else 0.0


def summarize(iv, target_ms=0.0):
    s = sorted(iv)
    n = len(s)
    mean = sum(s) / n if n else 0.0
    sd = math.sqrt(sum((x - mean) ** 2 for x in s) / n) if n else 0.0
    step = sum(abs(iv[i] - iv[i - 1]) for i in range(1, n)) / (n - 1) if n > 1 else 0.0
    late = sum(1 for x in s if target_ms > 0 and x > target_ms * 1.25)
    return {"n": n, "mean": mean, "p50": quantile(s, 0.5), "p90": quantile(s, 0.9), "p99": quantile(s, 0.99),
            "max": s[-1] if s else 0.0, "sd": sd, "step": step, "late": late}


def histogram(iv, bin_ms=1.0):
    h = {}
    for x in iv:
        b = int(x / bin_ms)
        h[b] = h.get(b, 0) + 1
    return h


def render(sm, hist, bin_ms, gaps, width=50):
    lines = ["n=%d mean=%.2f p50=%.2f p90=%.2f p99=%.2f max=%.2f ms sd=%.2f step=%.2f late=%d gaps=%d"
             % (sm["n"], sm["mean"], sm["p50"], sm["p90"], sm["p99"], sm["max"], sm["sd"], sm["step"], sm["late"], gaps)]
    peak = max(hist.values()) if hist else 1
    for b in sorted(hist):
        lines.append("%7.1f-%-7.1f %6d %s" % (b * bin_ms, (b + 1) * bin_ms, hist[b], "#" * max(1, hist[b] * width // peak)))
    return "\n".join(lines)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--target-ms", type=float, default=0.0)
    ap.add_argument("--bin-ms", type=float, default=1.0)
    ap.add_argument("--skip-s", type=float, default=5.0)
    ap.add_argument("--max-ms", type=float, default=200.0)
    a = ap.parse_args(argv)
    with open(a.log, newline="") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames is None or "present_us" not in rd.fieldnames:
            print("pace_hist: no present_us column in %s" % a.log, file=sys.stderr)
            return 2
        rows = list(rd)
    iv, gaps = intervals_ms(rows, a.skip_s, a.max_ms)
    print(render(summarize(iv, a.target_ms), histogram(iv, a.bin_ms), a.bin_ms, gaps))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
