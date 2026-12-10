"""confdiff.py <name> <kk.bin> <psm.bin>: float32 arrays (rgba pixels); prints how far apart they are. Exit 1 when they differ."""
import struct, sys
n, a, b = sys.argv[1], open(sys.argv[2], "rb").read(), open(sys.argv[3], "rb").read()
if len(a) != len(b):
    print(f"DIFF {n}: {len(a)} against {len(b)} bytes"); sys.exit(1)
k = len(a) // 4
x, y = struct.unpack(f"<{k}f", a[:k * 4]), struct.unpack(f"<{k}f", b[:k * 4])
d = [(abs(p - q) if p == p and q == q else (0 if (p != p) == (q != q) else 9e9)) for p, q in zip(x, y)]
worst = max(range(k), key=lambda i: d[i]) if k else 0
bad = sum(v > 1.0 / 510 for v in d)
print(f"{'DIFF' if bad else 'NEAR'} {n}: {bad} of {k} values differ by more than 1/510, largest {d[worst]:.5f} at value {worst} (kk {x[worst]:.5f} psm {y[worst]:.5f})")
sys.exit(1 if bad else 0)
