#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""keel_legacy_stats.S from psm_seam_stubs.S (the generated weak stubs of kyty_gpu_psm).

keel_gpu links with -undefined error and has no weak symbols: every symbol the front end still names of the retired Vulkan
renderer becomes a strong definition here (returns 0 and counts a "[psm] unsupported: stub" hit, exactly like the stub it
replaces), except the ones another object of the library defines (--defined: nm -gUj output of the other objects).
Writes the .S to --out and the list (link name <TAB> demangled signature <TAB> counts as: allowed|missing) to --list.
usage: gen_legacy_stats.py --stubs psm_seam_stubs.S --defined defined.txt --out keel_legacy_stats.S --list legacy_stats.tsv
"""
import argparse, re

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stubs', required=True)
    ap.add_argument('--defined', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--list', required=True)
    a = ap.parse_args()
    defined = set()
    if a.defined:
        defined = {l.strip() for l in open(a.defined) if l.strip()}
    text = open(a.stubs).read().split('\n')
    # header: up to the first .globl; blocks: from a .globl to the next .globl or the string section
    first = next(i for i, l in enumerate(text) if l.startswith('\t.globl'))
    cstr = next(i for i, l in enumerate(text) if '__TEXT,__cstring' in l)
    head, body, tail = text[:first], text[first:cstr], text[cstr:]
    blocks, cur = [], []
    for l in body:
        if l.startswith('\t.globl') and cur and not cur[0].endswith('zerofill'):
            blocks.append(cur); cur = []
        cur.append(l)
    blocks.append(cur)
    strings = {}
    for l in tail:
        m = re.match(r'(Lpsm_s\d+):\s+\.asciz "(.*)"', l)
        if m: strings[m.group(1)] = m.group(2)
    out, rows = list(head), []
    for b in blocks:
        sym = b[0].split()[1]
        if sym in defined:
            continue
        b = [l for l in b if '.weak_definition' not in l]
        out += b
        lab = next((re.search(r'(Lpsm_s\d+)@PAGE', l).group(1) for l in b if '@PAGE' in l and 'Lpsm_s' in l), None)
        rows.append((sym, strings.get(lab, ''), ''))
    out += tail
    open(a.out, 'w').write('\n'.join(out).replace('psm_seam_stubs', 'keel_legacy_stats'))
    open(a.list, 'w').write('\n'.join('\t'.join(r[:2]) for r in rows) + '\n')
    print('legacy stubs kept: %d (dropped as defined elsewhere: %d)' % (len(rows), len(blocks) - len(rows)))

main()
