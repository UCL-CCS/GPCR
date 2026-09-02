#!/usr/bin/env python3
"""
make_mm_shell.py

Build an index group holding every WHOLE RESIDUE with at least one atom within
<cutoff> of any QM atom, for use as the MM point-charge environment.

Selecting whole residues by distance to the NEAREST QM atom fixes both. On the
same system the net charge becomes +0.770, -0.230, +1.770, +1.770 e - always the
classical system's own +0.77 (what GROMACS reports as "classical charge removed
from embedded atoms") plus a whole number of unit charges. The residual error is
then entire ions entering or leaving the shell, never a sliced residue.

Residues are identified as maximal runs of identical (resnum, resname) in the
.gro, so the residue-number wraparound at 99999 is harmless.

Usage
-----
    python make_mm_shell.py \\
        --gro reopt.gro --ndx combined_index.ndx \\
        --cutoff 15.0 --output mm_shell.ndx
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np


def read_gro(path: Path):
    """Return (coords_angstrom, residue_id_per_atom)."""
    with open(path) as f:
        f.readline()
        n = int(f.readline().split()[0])
        xyz = np.empty((n, 3))
        rid = np.empty(n, dtype=np.int64)
        prev, r = None, -1
        for i in range(n):
            line = f.readline()
            xyz[i] = (float(line[20:28]), float(line[28:36]), float(line[36:44]))
            key = line[0:10]                     # resnum+resname, contiguous blocks
            if key != prev:
                r += 1
                prev = key
            rid[i] = r
    return xyz * 10.0, rid


def read_ndx_group(path: Path, group: str) -> np.ndarray:
    idx, inside = [], False
    for line in open(path):
        line = line.split(';')[0].strip()
        if not line:
            continue
        m = re.match(r'^\[\s*(.+?)\s*\]$', line)
        if m:
            inside = (m.group(1) == group)
            continue
        if inside:
            idx.extend(int(t) for t in line.split() if t.lstrip('-').isdigit())
    return np.array(sorted(set(idx)), dtype=np.int64)


def min_dist_to_set(X: np.ndarray, ref: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """Distance from every row of X to the nearest row of ref, without scipy."""
    lo, hi = ref.min(0) - 1e-6, ref.max(0) + 1e-6
    out = np.full(len(X), np.inf)
    # only atoms near the reference bounding box can ever be close
    span = np.maximum(hi - lo, 0).max()
    near = np.all((X > lo - span) & (X < hi + span), axis=1)
    cand = np.where(near)[0]
    for s in range(0, len(cand), chunk):
        sl = cand[s:s + chunk]
        d = np.linalg.norm(X[sl][:, None, :] - ref[None, :, :], axis=2)
        out[sl] = d.min(axis=1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gro', type=Path, required=True)
    ap.add_argument('--ndx', type=Path, required=True)
    ap.add_argument('--qm-group', default='QMatoms')
    ap.add_argument('--force-qm-gro', type=int, nargs='+', default=None,
                    help='extra 1-based indices treated as QM when measuring distance')
    ap.add_argument('--cutoff', type=float, default=15.0,
                    help='Angstrom, to the NEAREST QM atom (default 15.0)')
    ap.add_argument('--group-name', default='MMshell')
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()

    xyz, rid = read_gro(a.gro)
    qm = read_ndx_group(a.ndx, a.qm_group)
    if qm.size == 0:
        print(f"ERROR: group '{a.qm_group}' not found or empty in {a.ndx}", file=sys.stderr)
        return 1
    if a.force_qm_gro:
        qm = np.array(sorted(set(qm.tolist()) | set(a.force_qm_gro)), dtype=np.int64)
    if qm.max() > len(xyz):
        print(f"ERROR: index {qm.max()} exceeds {len(xyz)} atoms in {a.gro}", file=sys.stderr)
        return 1

    ref = xyz[qm - 1]
    dnear = min_dist_to_set(xyz, ref)

    hot = np.unique(rid[dnear <= a.cutoff])          # residues touching the shell
    sel = np.where(np.isin(rid, hot))[0] + 1         # 1-based, whole residues

    n_res = len(hot)
    n_qm_in = np.isin(sel, qm).sum()
    print(f"  QM atoms (incl. forced): {len(qm)}")
    print(f"  QM extent: nearest-atom cutoff {a.cutoff:.1f} A")
    print(f"  residues selected: {n_res}   atoms: {len(sel)} "
          f"({n_qm_in} of them QM, harmless - the extractor keeps only MM)")

    a.output.parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, 'w') as f:
        f.write(f"[ {a.group_name} ]\n")
        for i in range(0, len(sel), 15):
            f.write(" ".join(f"{v:d}" for v in sel[i:i + 15]) + "\n")

    check = read_ndx_group(a.output, a.group_name)
    ok = np.array_equal(check, np.array(sorted(sel)))
    print(f"  wrote {a.output.name}: {len(check)} indices, read-back {'OK' if ok else 'MISMATCH'}")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
