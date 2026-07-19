#!/usr/bin/env python3
"""
extract_qmmm_for_pyscf.py

v10_5 = v10 + --force-qm-gro to add extra atoms to the QM region.

This solves the consistent partitioning problem: Water 11640 is in the
QM region for TH (proton transfer product) but not for R/T1.
With --force-qm-gro, the water atoms are forced into the QM region
for all geometries, ensuring consistent act/env partitioning.

Usage:
    python extract_qmmm_for_pyscf.py \\
        --point-dir $POINT_DIR \\
        --pdb $PDB \\
        --top $TOP_FILE \\
        --force-qm-gro 1068156 1068157 1068158 \\
        --charge -1 --spin 0 \\
        --mm-cutoff 15.0 \\
        --output $OUT_BASE

Forced atoms are merged with the existing QM region (PDB- or NDX-based).
For standalone molecules like water (no cross-residue bonds), this is safe
as it creates no new boundary bonds.

Everything else identical to v10.
"""
from __future__ import annotations

import argparse
import json as _json
import re
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np


# ═══════════════════════════════════════════════════════════════════
# NDX file parser
# ═══════════════════════════════════════════════════════════════════

def parse_ndx_group(ndx_path: Path, group_name: str) -> set[int]:
    """Read a GROMACS .ndx file, return 1-based atom indices for group_name."""
    indices = []
    in_group = False

    for line in ndx_path.read_text().splitlines():
        line = line.strip()
        if line.startswith('['):
            name = line.strip('[] \t')
            in_group = (name == group_name)
            continue
        if in_group and line:
            indices.extend(int(x) for x in line.split())

    if not indices:
        raise ValueError(
            f"Group '{group_name}' not found or empty in {ndx_path}")

    return set(indices)


# ═══════════════════════════════════════════════════════════════════
# Parse PDB — all atoms, then partition by QM set
# ═══════════════════════════════════════════════════════════════════

def parse_cp2k_pdb(pdb_path: Path,
                   qm_override_indices: Optional[set[int]] = None) -> dict:
    """Parse GROMACS-generated CP2K PDB file.

    If qm_override_indices is provided (1-based GROMACS indices),
    atoms in that set are QM regardless of resname in the PDB.
    This allows using a PDB generated with a larger QM region
    while extracting for a smaller one.

    Coordinates are in Angstrom.
    """
    qm_line_indices = []
    qm_names   = []
    qm_elements = []
    qm_coords  = []
    qm_resseqs = []

    mm_line_indices = []
    mm_names   = []
    mm_elements = []
    mm_coords  = []
    mm_charges = []

    line_idx = 0
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith('ATOM'):
                continue

            parts = line.split()
            if len(parts) < 11:
                line_idx += 1
                continue

            name    = parts[2]
            resname = parts[3]
            resseq  = int(parts[4]) if parts[4].lstrip('-').isdigit() else 0
            x       = float(parts[5])
            y       = float(parts[6])
            z       = float(parts[7])
            element = parts[10]
            charge  = 0.0
            if len(parts) >= 12:
                try:
                    charge = float(parts[11])
                except ValueError:
                    pass

            gro_idx = line_idx + 1  # 1-based

            # Determine QM/MM membership
            if qm_override_indices is not None:
                is_qm = (gro_idx in qm_override_indices)
            else:
                is_qm = (resname == 'QM')

            if is_qm:
                qm_line_indices.append(line_idx)
                qm_names.append(name)
                qm_elements.append(element)
                qm_coords.append([x, y, z])
                qm_resseqs.append(resseq)
            else:
                mm_line_indices.append(line_idx)
                mm_names.append(name)
                mm_elements.append(element)
                mm_coords.append([x, y, z])
                mm_charges.append(charge)

                # If this atom was QM in the PDB but not in our override set,
                # its charge in the PDB is 0.0 (GROMACS zeroes QM charges).
                # We need to keep charge=0 for these "demoted" atoms —
                # they were QM in the original run, so their MM charge
                # contribution was already in the SCF via embedding.
                # For the mini region, these demoted atoms act as
                # uncharged MM atoms near the QM region.

            line_idx += 1

    return {
        'n_total':        line_idx,
        'qm_gro_indices': np.array(qm_line_indices, dtype=int) + 1,
        'qm_names':       qm_names,
        'qm_elements':    qm_elements,
        'qm_coords':      np.array(qm_coords, dtype=np.float64),
        'qm_resseqs':     qm_resseqs,
        'mm_gro_indices':  np.array(mm_line_indices, dtype=int) + 1,
        'mm_names':        mm_names,
        'mm_elements':     mm_elements,
        'mm_coords':       np.array(mm_coords, dtype=np.float64),
        'mm_charges':      np.array(mm_charges, dtype=np.float64),
    }


# ═══════════════════════════════════════════════════════════════════
# Topology bond parser
# ═══════════════════════════════════════════════════════════════════

def parse_topology_bonds_and_charges(top_path: Path,
                                     include_dirs: Optional[list[Path]] = None
                                     ) -> tuple[list[tuple[int, int]], dict[int, float]]:
    """Parse GROMACS topology for bonds AND partial charges.

    Returns:
        all_bonds: list of (atom_i, atom_j) with global 1-based indices
        all_charges: dict mapping global 1-based index → partial charge (e)

    The charge map is used to restore charges for atoms that were QM in the
    original PDB (charge=0) but become MM in a reduced QM region.
    """
    if include_dirs is None:
        include_dirs = [top_path.parent]

    mol_types: dict[str, dict] = {}
    mol_counts: list[tuple[str, int]] = []

    def _resolve(fname: str) -> Optional[Path]:
        fp = Path(fname)
        if fp.exists():
            return fp
        for d in include_dirs:
            for p in [d / fname, d / fp.name]:
                if p.exists():
                    return p
        return None

    def _parse(fpath: Path) -> None:
        current_moltype = None
        current_section = None

        for raw_line in fpath.read_text().splitlines():
            line = raw_line.split(';')[0].strip()
            if not line:
                continue
            if line.startswith('#include'):
                inc_name = line.split('"')[1] if '"' in line else line.split()[1]
                inc_path = _resolve(inc_name)
                if inc_path:
                    _parse(inc_path)
                continue
            if line.startswith('#'):
                continue
            if line.startswith('['):
                current_section = line.strip('[] \t').lower()
                continue

            if current_section == 'moleculetype':
                cols = line.split()
                if cols and not cols[0].startswith('#'):
                    current_moltype = cols[0]
                    mol_types.setdefault(current_moltype,
                                         {'bonds': [], 'n_atoms': 0, 'charges': []})
                continue

            if current_section == 'atoms' and current_moltype:
                cols = line.split()
                if len(cols) >= 7:
                    try:
                        int(cols[0])
                        charge = float(cols[6])
                        mol_types[current_moltype]['n_atoms'] += 1
                        mol_types[current_moltype]['charges'].append(charge)
                    except (ValueError, IndexError):
                        pass
                elif len(cols) >= 2:
                    try:
                        int(cols[0])
                        mol_types[current_moltype]['n_atoms'] += 1
                        mol_types[current_moltype]['charges'].append(0.0)
                    except ValueError:
                        pass
                continue

            if current_section == 'bonds' and current_moltype:
                cols = line.split()
                if len(cols) >= 2:
                    try:
                        mol_types[current_moltype]['bonds'].append(
                            (int(cols[0]), int(cols[1])))
                    except ValueError:
                        pass
                continue

            if current_section == 'molecules':
                cols = line.split()
                if len(cols) >= 2:
                    try:
                        mol_counts.append((cols[0], int(cols[1])))
                    except ValueError:
                        pass
                continue

    _parse(top_path)

    all_bonds = []
    all_charges = {}
    offset = 0
    for mol_name, count in mol_counts:
        if mol_name not in mol_types:
            continue
        mt = mol_types[mol_name]
        for _ in range(count):
            for (ai, aj) in mt['bonds']:
                all_bonds.append((ai + offset, aj + offset))
            for local_idx, charge in enumerate(mt['charges']):
                global_idx = local_idx + 1 + offset  # 1-based
                all_charges[global_idx] = charge
            offset += mt['n_atoms']

    return all_bonds, all_charges


def parse_topology_bonds(top_path: Path,
                         include_dirs: Optional[list[Path]] = None
                         ) -> list[tuple[int, int]]:
    """Backward-compatible wrapper — returns only bonds."""
    bonds, _ = parse_topology_bonds_and_charges(top_path, include_dirs)
    return bonds


def find_boundary_bonds(all_bonds: list[tuple[int, int]],
                        qm_indices_1based: set[int]) -> list[dict]:
    boundary = []
    seen = set()
    for (ai, aj) in all_bonds:
        ai_qm = ai in qm_indices_1based
        aj_qm = aj in qm_indices_1based
        if ai_qm == aj_qm:
            continue
        qm_idx = ai if ai_qm else aj
        mm_idx = aj if ai_qm else ai
        pair = (min(qm_idx, mm_idx), max(qm_idx, mm_idx))
        if pair not in seen:
            seen.add(pair)
            boundary.append({'qm_gro': qm_idx, 'mm_gro': mm_idx})
    return boundary


# ═══════════════════════════════════════════════════════════════════
# CP2K LINK info parser
# ═══════════════════════════════════════════════════════════════════

def parse_cp2k_link_info(cp2k_inp: Path) -> dict[tuple[int, int], float]:
    if not cp2k_inp.exists():
        raise FileNotFoundError(f"CP2K input not found: {cp2k_inp}")

    links = {}
    in_link = False
    qm_idx = mm_idx = None
    alpha = 1.38

    for raw_line in cp2k_inp.read_text().splitlines():
        line = raw_line.split('#')[0].strip().upper()
        if not line:
            continue

        if '&LINK' in line and '&END' not in line:
            in_link = True
            qm_idx = mm_idx = None
            alpha = 1.38
            continue

        if in_link and '&END' in line:
            if qm_idx is not None and mm_idx is not None:
                links[(qm_idx, mm_idx)] = alpha
            in_link = False
            continue

        if in_link:
            tokens = line.split()
            if len(tokens) >= 2:
                if tokens[0] == 'QM_INDEX':
                    qm_idx = int(tokens[1])
                elif tokens[0] == 'MM_INDEX':
                    mm_idx = int(tokens[1])
                elif tokens[0] == 'ALPHA':
                    alpha = float(tokens[1])

    if not links:
        raise ValueError(f"No &LINK sections in {cp2k_inp}")

    return links


# ═══════════════════════════════════════════════════════════════════
# Link atom placement
# ═══════════════════════════════════════════════════════════════════

# IMOMM link-H scaling. Hardcoded; matches the CP2K &LINK ALPHA.
ALPHA_LINK_H = 1.38


def read_gro_coords(path: Path) -> np.ndarray:
    """Fixed-width .gro reader -> (n,3) coordinates in ANGSTROM."""
    lines = Path(path).read_text().splitlines()
    n = int(lines[1].split()[0])
    X = np.empty((n, 3), dtype=np.float64)
    for i, ln in enumerate(lines[2:2 + n]):
        X[i] = (float(ln[20:28]), float(ln[28:36]), float(ln[36:44]))
    return X * 10.0                      # nm -> Angstrom


def place_link_h_imomm(qm_pos, mm_pos, alpha=ALPHA_LINK_H):
    vec = mm_pos - qm_pos
    dist = np.linalg.norm(vec)
    if dist < 1e-8:
        return qm_pos.copy()
    return qm_pos + (1.0 / alpha) * vec


def place_link_h_gromacs(qm_pos, mm_pos, link_distance_nm=0.1):
    link_distance_ang = link_distance_nm * 10.0
    vec = mm_pos - qm_pos
    dist = np.linalg.norm(vec)
    if dist < 1e-8:
        return qm_pos.copy()
    return qm_pos + link_distance_ang * (vec / dist)


# ═══════════════════════════════════════════════════════════════════
# Energy extraction
# ═══════════════════════════════════════════════════════════════════

def extract_cp2k_energy(cp2k_out: Path) -> Optional[float]:
    energy = None
    for line in cp2k_out.read_text().splitlines():
        if 'Total FORCE_EVAL ( QMMM )' in line:
            m = re.search(r'([-\d.]+)\s*$', line)
            if m:
                try:
                    energy = float(m.group(1))
                except ValueError:
                    pass
    return energy


# ═══════════════════════════════════════════════════════════════════
# Main extraction
# ═══════════════════════════════════════════════════════════════════

def extract_qmmm_data(
    point_dir: Path,
    cp2k_pdb: Path,
    top_file: Path,
    qm_charge: int,
    spin_2s: int,
    mm_cutoff_angstrom: float,
    mm_mode: str,
    output_base: Path,
    gro_file: Optional[Path] = None,
    top_include_dirs: Optional[list[Path]] = None,
    qm_override_indices: Optional[set[int]] = None,
) -> Path:
    """Extract QM/MM data.

    v10: if qm_override_indices is provided, overrides PDB-based QM selection.
    """

    # ── Parse PDB ──
    print(f"  Parsing: {cp2k_pdb.name}")
    if qm_override_indices:
        print(f"  QM override: {len(qm_override_indices)} atoms from NDX "
              f"(ignoring PDB resname)")
    pdb = parse_cp2k_pdb(cp2k_pdb, qm_override_indices=qm_override_indices)
    n_qm = len(pdb['qm_gro_indices'])
    n_mm_total = len(pdb['mm_gro_indices'])
    print(f"  QM atoms: {n_qm}")
    print(f"  MM atoms: {n_mm_total} (full system, {pdb['n_total']} total)")

    # ── Parse CP2K LINK info ──
    cp2k_inp = point_dir / "pes_cp2k.inp"
    if not cp2k_inp.exists():
        cp2k_inp = point_dir / "cp2k_opt.inp"
    print(f"  Parsing CP2K link definitions: {cp2k_inp.name}")
    cp2k_links = parse_cp2k_link_info(cp2k_inp)
    print(f"  CP2K IMOMM links: {len(cp2k_links)}")
    for (qi, mi), alpha in sorted(cp2k_links.items()):
        print(f"    QM {qi:>6d} — MM {mi:>6d}  ALPHA={alpha:.6f}")

    # ── Detect boundary from topology + get charges for demoted atoms ──
    print(f"  Parsing topology bonds + charges: {top_file.name}")
    all_bonds, topo_charges = parse_topology_bonds_and_charges(
        top_file, include_dirs=top_include_dirs)
    print(f"  Total bonds in topology: {len(all_bonds)}")
    print(f"  Topology charges loaded: {len(topo_charges)} atoms")

    # ── Restore charges for demoted atoms (QM in PDB → MM in mini region) ──
    if qm_override_indices:
        n_restored = 0
        total_restored_charge = 0.0
        for i in range(n_mm_total):
            gro_idx = int(pdb['mm_gro_indices'][i])
            pdb_charge = pdb['mm_charges'][i]
            # Demoted atom: charge is 0 in PDB (GROMACS zeroed it) but
            # has a real charge in the topology
            if abs(pdb_charge) < 1e-10 and gro_idx in topo_charges:
                topo_q = topo_charges[gro_idx]
                if abs(topo_q) > 1e-10:
                    pdb['mm_charges'][i] = topo_q
                    n_restored += 1
                    total_restored_charge += topo_q
        if n_restored > 0:
            print(f"  Charges restored from topology: {n_restored} demoted atoms "
                  f"(total charge restored: {total_restored_charge:+.4f} e)")
        else:
            print(f"  No demoted atoms needed charge restoration")

    qm_set = set(int(x) for x in pdb['qm_gro_indices'])
    boundary = find_boundary_bonds(all_bonds, qm_set)
    print(f"  QM/MM boundary bonds: {len(boundary)}")

    # ── Cross-validate ──
    topo_pairs = {(b['qm_gro'], b['mm_gro']) for b in boundary}
    cp2k_pairs = set(cp2k_links.keys())

    if topo_pairs != cp2k_pairs:
        cp2k_pairs_swapped = {(mm, qm) for (qm, mm) in cp2k_pairs}
        if topo_pairs == cp2k_pairs_swapped:
            cp2k_links = {(mm, qm): alpha for (qm, mm), alpha in cp2k_links.items()}
            print("  NOTE: Swapped QM/MM order corrected")
        else:
            raise ValueError(
                f"Topology boundary bonds {topo_pairs} do not match "
                f"CP2K LINK definitions {cp2k_pairs}. "
                f"Check QM region consistency between steps 01 and 02.")

    # Build lookup
    qm_gro_to_local = {int(g): i for i, g in enumerate(pdb['qm_gro_indices'])}
    mm_gro_to_local = {int(g): i for i, g in enumerate(pdb['mm_gro_indices'])}

    link_h_coords = []
    link_h_coords_gromacs = []
    link_details  = []
    excluded_mm_gro = set()

    for bb in boundary:
        qi_local = qm_gro_to_local.get(bb['qm_gro'])
        mi_local = mm_gro_to_local.get(bb['mm_gro'])
        if qi_local is None or mi_local is None:
            warnings.warn(f"Boundary bond QM={bb['qm_gro']} MM={bb['mm_gro']} "
                          f"not found in PDB arrays")
            continue

        qm_pos = pdb['qm_coords'][qi_local]
        mm_pos = pdb['mm_coords'][mi_local]

        alpha = cp2k_links.get((bb['qm_gro'], bb['mm_gro']),
                cp2k_links.get((bb['mm_gro'], bb['qm_gro']), 1.38))

        h_pos = place_link_h_imomm(qm_pos, mm_pos, alpha=alpha)
        h_pos_gromacs = place_link_h_gromacs(qm_pos, mm_pos)

        d_qm_mm   = float(np.linalg.norm(mm_pos - qm_pos))
        d_qm_link = float(np.linalg.norm(h_pos - qm_pos))
        d_diff     = float(np.linalg.norm(h_pos - h_pos_gromacs))

        link_h_coords.append(h_pos)
        link_h_coords_gromacs.append(h_pos_gromacs)
        excluded_mm_gro.add(bb['mm_gro'])

        detail = {
            'qm_gro': bb['qm_gro'], 'mm_gro': bb['mm_gro'],
            'qm_element': pdb['qm_elements'][qi_local],
            'qm_name': pdb['qm_names'][qi_local],
            'mm_element': pdb['mm_elements'][mi_local],
            'mm_name': pdb['mm_names'][mi_local],
            'alpha': alpha,
            'd_qm_mm_angstrom': round(d_qm_mm, 4),
            'd_qm_link_angstrom': round(d_qm_link, 4),
            'd_imomm_vs_gromacs_angstrom': round(d_diff, 4),
        }
        link_details.append(detail)

        print(f"    QM {bb['qm_gro']:>6d} "
              f"{pdb['qm_elements'][qi_local]:>2s}({pdb['qm_names'][qi_local]:>4s}) — "
              f"MM {bb['mm_gro']:>6d} "
              f"{pdb['mm_elements'][mi_local]:>2s}({pdb['mm_names'][mi_local]:>4s})  "
              f"d(QM-MM)={d_qm_mm:.3f} Å  "
              f"d(QM-linkH)={d_qm_link:.3f} Å  "
              f"ALPHA={alpha:.3f}  "
              f"Δ(IMOMM-GROMACS)={d_diff:.3f} Å")

    print(f"  Link H atoms placed: {len(link_h_coords)}")

    # ── Frame alignment (CP2K PDB -> .gro) ──
    # The CP2K PDB is written in a translated frame. If the QM geometry is taken
    # from the .gro (or compared against it), the MM charges must be moved onto
    # the same frame or the environment sits in the wrong place.
    if gro_file is not None:
        gro = read_gro_coords(Path(gro_file))
        if len(gro) < int(pdb['qm_gro_indices'].max()):
            raise ValueError(f"{Path(gro_file).name} has {len(gro)} atoms but the "
                             f"PDB references index {int(pdb['qm_gro_indices'].max())}")
        ref_gro  = gro[pdb['qm_gro_indices'] - 1]        # same atoms, gro frame
        per_atom = ref_gro - pdb['qm_coords']
        shift    = per_atom.mean(axis=0)
        spread   = float(np.abs(per_atom - shift).max())
        print(f"  frame shift (PDB -> gro): {shift.round(3)}  "
              f"|{np.linalg.norm(shift):.2f} A|   max per-atom dev {spread:.4f} A")
        if spread > 0.25:
            raise ValueError(
                f"PDB and gro do not describe the same geometry: after removing the "
                f"mean shift, atoms still differ by up to {spread:.3f} A. The .gro "
                f"and the CP2K PDB are probably different frames/structures.")
        pdb['qm_coords']   = pdb['qm_coords'] + shift
        pdb['mm_coords']   = pdb['mm_coords'] + shift
        link_h_coords      = [np.asarray(h) + shift for h in link_h_coords]
    else:
        print("  NOTE: no --gro given; QM and MM stay in the CP2K PDB frame "
              "(consistent, since both come from that PDB).")

    # ── Filter MM ──
    #   mm_mode="centroid": within cutoff of the QM CENTROID (fine for a small,
    #      roughly spherical cluster).
    #   mm_mode="surface":  within cutoff of ANY QM atom (required for a large or
    #      non-spherical region -- otherwise the far side of the QM region sticks
    #      out of the charge sphere and those QM atoms feel no environment).
    from scipy.spatial import cKDTree as _KD
    qm_tree = _KD(pdb['qm_coords'])
    if mm_mode == "surface":
        d_to_qm = qm_tree.query(pdb['mm_coords'])[0]
        keep_mask = np.asarray(d_to_qm <= mm_cutoff_angstrom, dtype=bool)
        how = f"within {mm_cutoff_angstrom:.0f} A of ANY QM atom (surface)"
    else:
        qm_center = np.mean(pdb['qm_coords'], axis=0)
        mm_dists = np.linalg.norm(pdb['mm_coords'] - qm_center, axis=1)
        keep_mask = np.asarray(mm_dists <= mm_cutoff_angstrom, dtype=bool)
        how = f"within {mm_cutoff_angstrom:.0f} A of the QM centroid"
    for i in range(n_mm_total):
        if int(pdb['mm_gro_indices'][i]) in excluded_mm_gro:
            keep_mask[i] = False

    mm_coords_cut  = pdb['mm_coords'][keep_mask]
    mm_charges_cut = pdb['mm_charges'][keep_mask]
    n_mm = int(keep_mask.sum())
    print(f"  MM atoms in embedding: {n_mm} "
          f"({how}, {len(excluded_mm_gro)} boundary excluded)")
    print(f"  MM net charge (embedding): {np.sum(mm_charges_cut):+.3f} e")

    # ── Safety check: the point charges must SURROUND the QM region ──
    # Every QM atom needs charges nearby, not just the centroid. Catches a wrong
    # frame (CP2K PDB vs gro) AND a too-small sphere leaving the region exposed.
    mm_tree = _KD(mm_coords_cut)
    dmin_per_qm = mm_tree.query(pdb['qm_coords'])[0]
    print(f"  QM coverage: closest MM charge per QM atom -- "
          f"min {dmin_per_qm.min():.2f} A, max {dmin_per_qm.max():.2f} A")
    if dmin_per_qm.min() < 0.5:
        raise ValueError(
            f"an MM point charge sits {dmin_per_qm.min():.3f} A from a QM atom -- "
            f"the same atom is counted as both QM and MM (double counting).")
    if dmin_per_qm.max() > 5.0:
        worst = int(np.argmax(dmin_per_qm))
        raise ValueError(
            f"QM COVERAGE GAP: QM atom {worst} (gro "
            f"{int(pdb['qm_gro_indices'][worst])}) has NO MM charge within "
            f"{dmin_per_qm.max():.1f} A. The point-charge sphere does not cover the "
            f"whole QM region -- either the frame is wrong (CP2K PDB vs gro) or the "
            f"cutoff is too small. Use --mm-mode surface and/or a larger --mm-cutoff.")
    n_edge = int((dmin_per_qm > 3.5).sum())
    if n_edge:
        print(f"  note: {n_edge} QM atom(s) have their nearest MM charge > 3.5 A "
              f"(region edge; acceptable but check if unexpected)")

    # ── PySCF atom lines ──
    pyscf_atoms = []
    for elem, coord in zip(pdb['qm_elements'], pdb['qm_coords']):
        pyscf_atoms.append(f"{elem}  {coord[0]:.6f}  {coord[1]:.6f}  {coord[2]:.6f}")
    for h_coord in link_h_coords:
        pyscf_atoms.append(f"H  {h_coord[0]:.6f}  {h_coord[1]:.6f}  {h_coord[2]:.6f}")

    # ── CP2K energy ──
    energy_ha = None
    cp2k_out = point_dir / "pes_cp2k.out"
    if cp2k_out.exists():
        energy_ha = extract_cp2k_energy(cp2k_out)
        if energy_ha is not None:
            print(f"  CP2K QMMM energy: {energy_ha:.10f} Ha")

    # ── Write .npz ──
    npz_path  = output_base.with_suffix('.npz')
    json_path = output_base.with_suffix('.json')

    print(f"  Writing: {npz_path.name}")
    npz_data = {
        'qm_coords_angstrom': pdb['qm_coords'],
        'qm_gro_indices': pdb['qm_gro_indices'],
        'mm_coords_angstrom': mm_coords_cut,
        'mm_charges_e': mm_charges_cut,
    }
    if link_h_coords:
        npz_data['link_h_coords_angstrom'] = np.array(link_h_coords)
        npz_data['link_h_coords_gromacs_angstrom'] = np.array(link_h_coords_gromacs)
    np.savez_compressed(str(npz_path), **npz_data)

    # ── Write .json ──
    print(f"  Writing: {json_path.name}")
    meta = {
        'geometry': {
            'qm_elements': pdb['qm_elements'],
            'qm_atom_names': pdb['qm_names'],
            'qm_resids': pdb['qm_resseqs'],
            'n_qm_atoms': n_qm,
        },
        'mm_environment': {
            'n_mm_atoms': n_mm,
            'n_mm_total_system': n_mm_total,
            'mm_cutoff_angstrom': mm_cutoff_angstrom,
            'mm_net_charge': float(np.sum(mm_charges_cut)),
        },
        'link_atoms': {
            'n_links': len(link_h_coords),
            'method': 'IMOMM',
            'details': link_details,
            'boundary_bonds': [{'qm_gro': b['qm_gro'], 'mm_gro': b['mm_gro']}
                               for b in boundary],
            'excluded_mm_gro_indices': sorted(excluded_mm_gro),
            'note': ('v10_5: link H placed via CP2K IMOMM formula. '
                     'QM atoms from --ndx override and/or --force-qm-gro. '
                     'Demoted atom charges restored from topology.'),
        },
        'system': {
            'charge': qm_charge,
            'spin_2s': spin_2s,
            'n_atoms_pyscf': n_qm + len(link_h_coords),
            'source_pdb': str(cp2k_pdb),
            'source_top': str(top_file),
            'qm_override': qm_override_indices is not None,
            'forced_qm_gro': sorted(qm_override_indices) if qm_override_indices else [],
        },
        'point': {
            'point_dir': str(point_dir),
        },
        'pyscf_input': {
            'atom_string': pyscf_atoms,
            'charge': qm_charge,
            'spin': spin_2s,
            'n_atoms': n_qm + len(link_h_coords),
        },
    }
    if energy_ha is not None:
        meta['point']['energy_hartree'] = energy_ha
        meta['point']['energy_kcalmol'] = energy_ha * 627.509

    with open(json_path, 'w') as f:
        _json.dump(meta, f, indent=2)

    total_kb = (npz_path.stat().st_size + json_path.stat().st_size) / 1024
    print(f"  Done: {npz_path.name} + {json_path.name}  ({total_kb:.1f} kB)")
    return npz_path


# ═══════════════════════════════════════════════════════════════════
# Quick PDB scan for QM atom indices (by resname)
# ═══════════════════════════════════════════════════════════════════

def scan_pdb_qm_indices(pdb_path: Path) -> set[int]:
    """Quick scan: return 1-based GROMACS indices of resname='QM' atoms."""
    indices = set()
    line_idx = 0
    with open(pdb_path) as f:
        for line in f:
            if line.startswith('ATOM'):
                parts = line.split()
                if len(parts) >= 4 and parts[3] == 'QM':
                    indices.add(line_idx + 1)  # 1-based
                line_idx += 1
    return indices


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Extract QM/MM data (v10_5: with --force-qm-gro for consistent partitioning).")
    ap.add_argument('--point-dir', type=Path, required=True)
    ap.add_argument('--pdb', type=Path, default=None,
                    help='CP2K PDB (default: <point-dir>/pes_cp2k.pdb)')
    ap.add_argument('--top', type=Path, required=True)
    ap.add_argument('--charge', type=int, default=0)
    ap.add_argument('--spin', type=int, default=0)
    ap.add_argument('--gro', type=Path, default=None,
                    help='the .gro the structure was carved from. The CP2K PDB is a '
                         'translated frame; giving this shifts QM+MM+link-H onto the '
                         'gro frame and validates that both describe the same geometry.')
    ap.add_argument('--mm-cutoff', type=float, default=15.0)
    ap.add_argument('--mm-mode', choices=['centroid', 'surface'], default='surface',
                    help='surface = MM within cutoff of ANY QM atom (use for a large '
                         'or non-spherical region); centroid = within cutoff of the '
                         'QM centroid')
    ap.add_argument('--output', type=Path, default=None)
    ap.add_argument('--top-include-dir', type=Path, action='append', default=None)

    # v10 additions
    ap.add_argument('--ndx', type=Path, default=None,
                    help='GROMACS .ndx file to override QM atom selection')
    ap.add_argument('--qm-group', type=str, default='QMatoms',
                    help='Group name in --ndx file (default: QMatoms)')

    # v10_5 additions
    ap.add_argument('--force-qm-gro', type=int, nargs='+', default=None,
                    help='1-based GROMACS atom indices to force into QM region. '
                         'Use for atoms that are QM in some geometries but not others '
                         '(e.g., water molecules near the reaction center).')

    args = ap.parse_args()
    point_dir = args.point_dir.resolve()
    cp2k_pdb = args.pdb or (point_dir / 'pes_cp2k.pdb')
    output_base = args.output or (point_dir / 'qmmm_pyscf')

    if not cp2k_pdb.exists():
        print(f"ERROR: {cp2k_pdb} not found", file=sys.stderr)
        sys.exit(1)
    if not args.top.exists():
        print(f"ERROR: {args.top} not found", file=sys.stderr)
        sys.exit(1)

    include_dirs = [args.top.parent]
    if args.top_include_dir:
        include_dirs.extend([p.resolve() for p in args.top_include_dir])

    # ── Build QM atom set ──
    # Start from NDX or PDB-based QM selection
    qm_override = None
    if args.ndx:
        if not args.ndx.exists():
            print(f"ERROR: NDX file not found: {args.ndx}", file=sys.stderr)
            sys.exit(1)
        print(f"  Loading QM override from NDX: {args.ndx.name} [{args.qm_group}]")
        qm_override = parse_ndx_group(args.ndx, args.qm_group)
        print(f"  QM override: {len(qm_override)} atoms")

    # v10_5: merge forced atoms into QM set
    if args.force_qm_gro:
        if qm_override is None:
            # No NDX — scan PDB for existing QM atoms, then add forced
            qm_override = scan_pdb_qm_indices(cp2k_pdb)
            print(f"  QM from PDB resname: {len(qm_override)} atoms")

        n_before = len(qm_override)
        forced = set(args.force_qm_gro)
        n_new = len(forced - qm_override)
        qm_override |= forced
        print(f"  Forced QM atoms: {sorted(forced)}")
        print(f"  QM set: {n_before} → {len(qm_override)} ({n_new} new atoms added)")

    extract_qmmm_data(
        point_dir=point_dir,
        cp2k_pdb=cp2k_pdb.resolve(),
        top_file=args.top.resolve(),
        qm_charge=args.charge,
        spin_2s=args.spin,
        mm_cutoff_angstrom=args.mm_cutoff,
        mm_mode=args.mm_mode,
        gro_file=args.gro,
        output_base=output_base,
        top_include_dirs=include_dirs,
        qm_override_indices=qm_override,
    )


if __name__ == '__main__':
    main()
