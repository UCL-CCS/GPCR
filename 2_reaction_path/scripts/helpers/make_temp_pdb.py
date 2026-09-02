#!/usr/bin/env python3
"""
make_temp_pdb.py

Write a temporary CP2K-format PDB for an arbitrary .gro, using an existing GROMACS-written
<run>_cp2k.pdb as a column template.

Frame
-----
The template PDB is its own .gro translated by a constant vector (GROMACS shifts
the system when writing for CP2K). That offset is measured here from
template_pdb - template_gro and re-applied, so the output sits in the same frame
as the template. Nothing downstream depends on this - the extractor only ever
computes distances - but keeping the frame makes the files directly comparable.

Usage
-----
    python make_temp_pdb.py \\
        --template-pdb .../reopt_cp2k.pdb \\
        --template-gro .../conf.gro \\
        --target-gro   .../reopt.gro \\
        --output       .../<label>_temp.pdb
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def read_gro(path: Path) -> np.ndarray:
    """Coordinates in Angstrom, ordered by line position (= 1-based atom index)."""
    with open(path) as f:
        f.readline()
        n = int(f.readline().split()[0])
        xyz = np.empty((n, 3))
        for i in range(n):
            line = f.readline()
            xyz[i] = (float(line[20:28]), float(line[28:36]), float(line[36:44]))
    return xyz * 10.0


def read_pdb_lines(path: Path):
    """Return (all_lines, indices_of_atom_lines, coords_angstrom)."""
    lines = open(path).readlines()
    idx, xyz = [], []
    for i, l in enumerate(lines):
        if l.startswith(("ATOM", "HETATM")):
            p = l.split()
            idx.append(i)
            xyz.append((float(p[5]), float(p[6]), float(p[7])))
    return lines, idx, np.array(xyz)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template-pdb", type=Path, required=True)
    ap.add_argument("--template-gro", type=Path, required=True,
                    help="the .gro the template PDB was written from (its conf.gro)")
    ap.add_argument("--target-gro", type=Path, required=True,
                    help="the geometry you actually want")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-offset-scatter", type=float, default=0.05,
                    help="abort if the template offset is not constant to this "
                         "many Angstrom (default 0.05)")
    a = ap.parse_args()

    lines, atom_idx, pdb_xyz = read_pdb_lines(a.template_pdb)
    tgro = read_gro(a.template_gro)
    ygro = read_gro(a.target_gro)

    if not (len(atom_idx) == len(tgro) == len(ygro)):
        print(f"ERROR: atom count mismatch  pdb={len(atom_idx)} "
              f"template_gro={len(tgro)} target_gro={len(ygro)}", file=sys.stderr)
        return 1

    # --- measure the template's frame offset, robustly ---
    d = pdb_xyz - tgro
    off = np.median(d, axis=0)
    dev = np.linalg.norm(d - off, axis=1)
    # atoms wrapped across a periodic boundary differ by whole box lengths; drop them
    wrapped = dev > 1.0
    scatter = dev[~wrapped].max() if (~wrapped).any() else np.inf
    print(f"  template offset      : {off.round(3)} A")
    print(f"  wrapped atoms ignored: {int(wrapped.sum())}")
    print(f"  residual scatter     : {scatter:.4f} A")
    if scatter > a.max_offset_scatter:
        print(f"ERROR: template PDB is not a rigid translation of its .gro "
              f"(scatter {scatter:.4f} > {a.max_offset_scatter}). "
              f"Is --template-gro really the file this PDB was written from?",
              file=sys.stderr)
        return 1

    new_xyz = ygro + off

    out = list(lines)
    for k, i in enumerate(atom_idx):
        l = lines[i]
        p = l.split()
        # Locate the three coordinate fields, then rewrite each in place keeping
        # the template's field widths and, crucially, its separators - so wide
        # negative values can never run together.
        s5 = l.index(p[5])
        s6 = l.index(p[6], s5 + len(p[5]))
        s7 = l.index(p[7], s6 + len(p[6]))
        spans = [(s5, len(p[5])), (s6, len(p[6])), (s7, len(p[7]))]
        new = l
        for j in (2, 1, 0):                      # right to left, indices stay valid
            start, width = spans[j]
            new = new[:start] + f"{new_xyz[k][j]:.3f}".rjust(width) + new[start + width:]
        out[i] = new

    a.output.parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "w") as f:
        f.writelines(out)

    # --- verify by reading back ---
    _, ridx, rxyz = read_pdb_lines(a.output)
    err = np.abs(rxyz - new_xyz).max()
    moved = np.linalg.norm(ygro - tgro, axis=1)
    print(f"  wrote {a.output.name}: {len(ridx)} atoms, "
          f"round-trip error {err:.4f} A")
    print(f"  target vs template   : {int((moved > 0.01).sum())} atoms moved, "
          f"max {moved.max():.3f} A")
    return 0 if err < 0.002 else 1


if __name__ == "__main__":
    sys.exit(main())
