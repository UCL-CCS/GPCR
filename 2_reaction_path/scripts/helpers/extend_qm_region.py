#!/usr/bin/env python3
"""
extend_qm_region.py

Add atoms to the QMatoms group of an index file and to the matching QM_KIND
blocks of a CP2K input, keeping the two consistent.

No &LINK sections are added as we use this for adding a water, which has no 
covalent bond to the MM region, so the QM/MM boundary is unchanged.

The QM charge is unchanged. Adding a neutral water adds no net charge, and
moving a proton from one QM oxygen to another redistributes charge inside the QM
region without altering its total.

Usage
-----
    python extend_qm_region.py \\
        --ndx  combined_index.ndx  --cp2k cp2k_dzvp_v10.inp \\
        --add  407526 407527 407528 \\
        --out-ndx v11_index.ndx --out-cp2k cp2k_v11.inp
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def element_of(name: str) -> str:
    s = name.strip().lstrip("0123456789").upper()
    if s.startswith(("CL", "CAL", "NA", "SOD", "MG", "FE", "ZN")):
        return s[:2]
    return s[0]


def read_gro_names(gro: Path) -> dict[int, str]:
    names = {}
    with open(gro) as f:
        f.readline()
        n = int(f.readline().split()[0])
        for i in range(n):
            names[i + 1] = f.readline()[10:15].strip()
    return names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ndx", type=Path, required=True)
    ap.add_argument("--cp2k", type=Path, required=True)
    ap.add_argument("--gro", type=Path, required=True,
                    help="used only to look up atom names, for element assignment")
    ap.add_argument("--add", type=int, nargs="+", required=True,
                    help="1-based atom indices to promote to QM")
    ap.add_argument("--qm-group", default="QMatoms")
    ap.add_argument("--out-ndx", type=Path, required=True)
    ap.add_argument("--out-cp2k", type=Path, required=True)
    a = ap.parse_args()

    names = read_gro_names(a.gro)
    add = sorted(set(a.add))
    by_el: dict[str, list[int]] = {}
    for i in add:
        by_el.setdefault(element_of(names[i]), []).append(i)
    print("  promoting to QM:")
    for i in add:
        print(f"    {i:>8d}  {names[i]:<5s}  -> {element_of(names[i])}")

    # ── index file ──
    text = a.ndx.read_text()
    m = re.search(rf"\[\s*{re.escape(a.qm_group)}\s*\]\n(.*?)(?=\n\[|\Z)", text, re.S)
    if not m:
        print(f"ERROR: group '{a.qm_group}' not found in {a.ndx}", file=sys.stderr)
        return 1
    cur = [int(t) for t in m.group(1).split() if t.isdigit()]
    already = set(cur) & set(add)
    if already:
        print(f"ERROR: {sorted(already)} already in {a.qm_group}", file=sys.stderr)
        return 1
    new = sorted(cur + add)
    block = "\n".join(" ".join(f"{v:d}" for v in new[i:i + 15])
                      for i in range(0, len(new), 15))
    a.out_ndx.write_text(text[:m.start(1)] + block + "\n" + text[m.end(1):])
    print(f"  {a.qm_group}: {len(cur)} -> {len(new)} atoms   wrote {a.out_ndx.name}")

    # ── CP2K QM_KIND blocks ──
    cp = a.cp2k.read_text()
    for el, idxs in by_el.items():
        pat = re.compile(rf"(&QM_KIND\s+{el}\s*\n\s*MM_INDEX\s+)([^\n]*)", re.M)
        mm = pat.search(cp)
        if not mm:
            print(f"ERROR: no &QM_KIND {el} block in {a.cp2k}", file=sys.stderr)
            return 1
        old = [int(t) for t in mm.group(2).split()]
        merged = sorted(set(old) | set(idxs))
        cp = cp[:mm.start(2)] + " ".join(str(v) for v in merged) + cp[mm.end(2):]
        # keep the "# X atoms: N" comment above the block honest
        cp = re.sub(rf"# {el} atoms: \d+", f"# {el} atoms: {len(merged)}", cp, count=1)
        print(f"  QM_KIND {el}: {len(old)} -> {len(merged)} atoms")
    a.out_cp2k.write_text(cp)

    # ── verify: index group and CP2K blocks must describe the same set ──
    t2 = a.out_ndx.read_text()
    g2 = re.search(rf"\[\s*{re.escape(a.qm_group)}\s*\]\n(.*?)(?=\n\[|\Z)", t2, re.S)
    ndx_set = {int(t) for t in g2.group(1).split() if t.isdigit()}
    kind_set: set[int] = set()
    for mm in re.finditer(r"&QM_KIND\s+\w+\s*\n\s*MM_INDEX\s+([^\n]*)", a.out_cp2k.read_text()):
        kind_set |= {int(t) for t in mm.group(1).split()}
    ok = ndx_set == kind_set
    print(f"  wrote {a.out_cp2k.name}")
    print(f"  consistency: ndx {len(ndx_set)} atoms, QM_KIND {len(kind_set)} atoms, "
          f"identical: {ok}")
    if not ok:
        print(f"    only in ndx : {sorted(ndx_set - kind_set)[:10]}", file=sys.stderr)
        print(f"    only in kind: {sorted(kind_set - ndx_set)[:10]}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
