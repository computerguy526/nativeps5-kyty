"""Exactness check of NPS5_PSM_PAGE_GROUPS output against the same kernel translated without it (pg-drr 12-15).

    python3 check_page_groups.py <dir without groups> <dir with groups>   (.metal files of the same names)

MslGroupPages replaces each guest-pointer look-up `ulong _X = get_bda_pointer(<base> + K ul, ...)` of a run with
`ulong _X = psm_in_page(psm_firstN, psm_lastN, uint(psm_loN) & 16383u, D u)` after one look-up of
`psm_loN = (<base>) + LO ul` (and one of psm_loN + SPAN when the run crosses a 16 KiB page). That is the same address
exactly when, for every replaced read: the base text is the same, K == LO + D, SPAN covers the largest D and stays inside
one page step, nothing between the group's look-up and its last read assigns a base identifier, the base has no `?:`,
and no store or atomic goes through a grouped address. The check reads the texts only (no shader compiler, no GPU), so
any title's corpus can be checked offline: exit 0 = every group exact, 1 = a violation (printed), 2 = usage.
"""

import os
import re
import sys

PAGE = 16384
_LOOKUP = re.compile(r"(?:ulong )?(_\d+) = get_bda_pointer\((.*), \(\*spvDescriptorSet0\.bda_pagetable\)")
_LO = re.compile(r"const ulong psm_lo(\d+) = (.*) \+ (\d+)ul;")
_READ = re.compile(r"ulong (_\d+) = psm_in_page\(psm_first(\d+), psm_last\2, uint\(psm_lo\2\) & 16383u, (\d+)u\);")
_SPAN = re.compile(r"if \(\(uint\(psm_lo(\d+)\) & 16383u\) \+ (\d+)u > 16383u\)")
_END = re.compile(r"get_bda_pointer\(psm_lo(\d+) \+ (\d+)ul,")
_SUB = re.compile(r"psm_last(\d+) = psm_end\1 != 0ul \? psm_end\1 - (\d+)ul : 0ul;")
_NOT_IDENT = {"as_type", "ulong", "uint", "uint2", "int", "long", "ushort", "uchar"}


def unwrap(expr):
    """The expression without outer parentheses that enclose all of it."""
    expr = expr.strip()
    while expr.startswith("("):
        depth = 0
        for i, c in enumerate(expr):
            depth += c == "("
            depth -= c == ")"
            if depth == 0:
                break
        if i != len(expr) - 1:
            break
        expr = expr[1:-1].strip()
    return expr


def split_offset(arg):
    """(base, K) of a look-up argument `<base> + K ul`; K = 0 without a constant tail."""
    m = re.fullmatch(r"(.*) \+ (\d+)ul", arg.strip())
    if m and m.group(1).count("(") == m.group(1).count(")"):
        return unwrap(m.group(1)), int(m.group(2))
    return unwrap(arg), 0


def check_pair(plain, grouped):
    """(reads, groups, problems) of one kernel: `plain` = text without groups, `grouped` = with them."""
    problems = []
    lookups = {m.group(1): m.group(2) for m in _LOOKUP.finditer(plain)}
    lines = grouped.split("\n")
    los, lo_line = {}, {}
    for i, line in enumerate(lines):
        m = _LO.search(line)
        if m:
            los[m.group(1)] = (unwrap(m.group(2)), int(m.group(3)))
            lo_line[m.group(1)] = i
    spans = {m.group(1): int(m.group(2)) for m in _SPAN.finditer(grouped)}
    ends = {m.group(1): int(m.group(2)) for m in _END.finditer(grouped)}
    subs = {m.group(1): int(m.group(2)) for m in _SUB.finditer(grouped)}
    reads, max_d, last_line = 0, {}, {}
    for i, line in enumerate(lines):
        for m in _READ.finditer(line):
            var, n, d = m.group(1), m.group(2), int(m.group(3))
            reads += 1
            max_d[n] = max(max_d.get(n, 0), d)
            last_line[n] = i
            if n not in los:
                problems.append(f"{var}: group {n} has no psm_lo{n}")
                continue
            if var not in lookups:
                problems.append(f"{var}: no look-up of it in the text without groups")
                continue
            base, k = split_offset(lookups[var])
            gbase, lo = los[n]
            if base != gbase:
                problems.append(f"{var}: base '{base}' is not the group's '{gbase}'")
            elif k != lo + d:
                problems.append(f"{var}: offset {k} != {lo} + {d}")
            if re.search(r"\*\(?reinterpret_cast<device [^>]*>\(%s\)\)?(\[[^]]*\])?\s*=[^=]" % var, grouped) or \
               re.search(r"atomic_\w+\([^;]*\b%s\b" % var, grouped):
                problems.append(f"{var}: a store or atomic goes through the grouped address")
    for n, md in max_d.items():
        span, end, sub = spans.get(n), ends.get(n), subs.get(n)
        if md > 0 and not (span == end == sub and span is not None and md <= span < PAGE):
            problems.append(f"group {n}: span {span} / end {end} / sub {sub} do not cover offset {md}")
        base = los.get(n, ("", 0))[0]
        if "?" in base:
            problems.append(f"group {n}: the base has a ?: ({base})")
        idents = set(re.findall(r"\b([A-Za-z_]\w*)\b", base)) - _NOT_IDENT
        for j in range(lo_line.get(n, 0) + 1, last_line[n] + 1):
            for ident in idents:
                if re.match(r"\s*%s\b(\.\w+|\[[^]]*\])*\s*([-+*/|&^]?=(?!=)|\+\+|--)" % re.escape(ident), lines[j]) or \
                   re.search(r"(\+\+|--)%s\b" % re.escape(ident), lines[j]):
                    problems.append(f"group {n}: '{ident}' of the base changes at line {j + 1}")
    return reads, len(max_d), problems


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip().split("\n\n")[1])
        return 2
    plain_dir, grouped_dir = argv[1], argv[2]
    reads = groups = kernels = bad = 0
    for name in sorted(os.listdir(grouped_dir)):
        if not name.endswith(".metal"):
            continue
        with open(os.path.join(grouped_dir, name)) as f:
            grouped = f.read()
        if "psm_in_page(" not in grouped:
            continue
        plain_path = os.path.join(plain_dir, name)
        if not os.path.exists(plain_path):
            print(f"{name}: no text without groups")
            bad += 1
            continue
        with open(plain_path) as f:
            r, g, problems = check_pair(f.read(), grouped)
        kernels += 1
        reads += r
        groups += g
        for p in problems:
            print(f"{name}: {p}")
        bad += len(problems)
    print(f"page groups: {kernels} kernels, {groups} groups, {reads} grouped reads, {bad} problems -> "
          f"{'EXACT' if bad == 0 else 'NOT EXACT'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
