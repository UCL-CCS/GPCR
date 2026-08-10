#!/usr/bin/env python3
"""
_02_generate_cp2k_links_v7.py

Detect QM/MM boundary bonds from GROMACS topology and generate CP2K &LINK sections.

This replicates the logic of GROMACS's buildQMMMLink() in
qmmmtopologypreprocessor.cpp — iterate over all bonded interactions,
find pairs where one atom is QM and the other MM.

Required because qmmm-cp2k-qmmethod=INPUT bypasses GROMACS's automatic
link atom detection. Without &LINK sections, CP2K runs with dangling bonds.

Usage:
    python _02_generate_cp2k_links_v7.py \\
        --gro reactant.gro \\
        --top topol.top \\
        --ndx qm_index.ndx \\
        --qm-group QMatoms \\
        --template cp2k_template.inp \\
        --output cp2k_with_links.inp

    # Or just print the &LINK snippet:
    python _02_generate_cp2k_links_v7.py \\
        --gro reactant.gro \\
        --top topol.top \\
        --ndx qm_index.ndx \\
        --snippet-only
"""

import argparse
import re
import sys
import warnings
from pathlib import Path


def read_ndx_group(ndx_path, group_name="QMatoms"):
    """Read a specific group from GROMACS NDX file. Returns 1-based indices."""
    indices = []
    in_group = False
    with open(ndx_path) as f:
        for line in f:
            line = line.split(";")[0].strip()
            if not line:
                continue
            m = re.match(r"^\[\s*(.+?)\s*\]$", line)
            if m:
                in_group = m.group(1) == group_name
                continue
            if in_group:
                for tok in line.split():
                    try:
                        indices.append(int(tok))
                    except ValueError:
                        pass
    return indices


def read_gro_atoms(gro_path):
    """Read atom info from GRO. Returns dict {1-based index: {resnum, resname, atomname}}."""
    atoms = {}
    with open(gro_path) as f:
        f.readline()  # title
        n = int(f.readline().strip())
        for i in range(n):
            line = f.readline()
            resnum = int(line[0:5])
            resname = line[5:10].strip()
            atomname = line[10:15].strip()
            atoms[i + 1] = {"resnum": resnum, "resname": resname, "atomname": atomname}
    return atoms


def parse_topology_bonds(top_path, include_dirs=None):
    """Parse GROMACS topology for global bond list.

    Walks #include'd files, collects [ bonds ] per molecule type,
    replicates according to [ molecules ] counts.
    Returns list of (atom_i, atom_j) with global 1-based indices.
    """
    if include_dirs is None:
        include_dirs = [Path(top_path).parent]

    mol_types = {}  # name -> {bonds: [(i,j)], n_atoms: int}
    mol_counts = []  # [(name, count)]

    def resolve(fname):
        fp = Path(fname)
        if fp.exists():
            return fp
        for d in include_dirs:
            for p in [d / fname, d / fp.name]:
                if p.exists():
                    return p
        return None

    def parse_file(fpath):
        current_moltype = None
        current_section = None

        for raw_line in Path(fpath).read_text().splitlines():
            line = raw_line.split(";")[0].strip()
            if not line:
                continue
            if line.startswith("#include"):
                inc_name = line.split('"')[1] if '"' in line else line.split()[1]
                inc_path = resolve(inc_name)
                if inc_path:
                    parse_file(inc_path)
                continue
            if line.startswith("#"):
                continue
            if line.startswith("["):
                current_section = line.strip("[] \t").lower()
                continue

            if current_section == "moleculetype":
                cols = line.split()
                if cols and not cols[0].startswith("#"):
                    current_moltype = cols[0]
                    mol_types.setdefault(current_moltype, {"bonds": [], "n_atoms": 0})
                continue

            if current_section == "atoms" and current_moltype:
                cols = line.split()
                if len(cols) >= 2:
                    try:
                        int(cols[0])
                        mol_types[current_moltype]["n_atoms"] += 1
                    except ValueError:
                        pass
                continue

            if current_section == "bonds" and current_moltype:
                cols = line.split()
                if len(cols) >= 2:
                    try:
                        mol_types[current_moltype]["bonds"].append(
                            (int(cols[0]), int(cols[1]))
                        )
                    except ValueError:
                        pass
                continue

            if current_section == "molecules":
                cols = line.split()
                if len(cols) >= 2:
                    try:
                        mol_counts.append((cols[0], int(cols[1])))
                    except ValueError:
                        pass
                continue

    parse_file(top_path)

    # Replicate with global offsets
    all_bonds = []
    offset = 0
    for mol_name, count in mol_counts:
        if mol_name not in mol_types:
            warnings.warn(f"Molecule type '{mol_name}' not found in topology")
            continue
        mt = mol_types[mol_name]
        for _ in range(count):
            for ai, aj in mt["bonds"]:
                all_bonds.append((ai + offset, aj + offset))
            offset += mt["n_atoms"]

    return all_bonds


def find_boundary_bonds(all_bonds, qm_set):
    """Find bonds where one atom is QM and the other is MM.

    Returns list of (qm_idx, mm_idx) with 1-based indices.
    Matches GROMACS buildQMMMLink() logic exactly.
    """
    boundary = []
    seen = set()
    for ai, aj in all_bonds:
        ai_qm = ai in qm_set
        aj_qm = aj in qm_set
        if ai_qm == aj_qm:
            continue
        qm_idx = ai if ai_qm else aj
        mm_idx = aj if ai_qm else ai
        pair = (min(qm_idx, mm_idx), max(qm_idx, mm_idx))
        if pair not in seen:
            seen.add(pair)
            boundary.append((qm_idx, mm_idx))
    return boundary


def generate_link_sections(boundary_bonds):
    """Generate CP2K &LINK sections from boundary bond pairs."""
    if not boundary_bonds:
        return "    # No QM/MM boundary bonds detected - no link atoms needed\n"

    lines = []
    lines.append(
        "    # ========================================================================"
    )
    lines.append(f"    # LINK sections - {len(boundary_bonds)} QM/MM boundary bonds")
    lines.append("    # Generated by _02_generate_cp2k_links_v7.py")
    lines.append("    # Replicates GROMACS buildQMMMLink() logic for INPUT mode")
    lines.append(
        "    # ========================================================================"
    )
    for qm_idx, mm_idx in boundary_bonds:
        lines.append("    &LINK")
        lines.append(f"      QM_INDEX {qm_idx}")
        lines.append(f"      MM_INDEX {mm_idx}")
        lines.append("      LINK_TYPE IMOMM")
        lines.append("    &END LINK")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Detect QM/MM boundary bonds and generate CP2K &LINK sections"
    )
    parser.add_argument("--gro", required=True, help="GRO file")
    parser.add_argument("--top", required=True, help="GROMACS topology (.top)")
    parser.add_argument("--ndx", required=True, help="Index file with QM group")
    parser.add_argument("--qm-group", default="QMatoms", help="QM group name")
    parser.add_argument(
        "--template", help="CP2K template with __LINK_SECTIONS__ placeholder"
    )
    parser.add_argument("--output", help="Output CP2K file")
    parser.add_argument(
        "--snippet-only", action="store_true", help="Just print snippet"
    )
    parser.add_argument(
        "--top-include-dir",
        action="append",
        default=None,
        help="Additional topology include directory (repeatable)",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("QM/MM Boundary Bond Detection for CP2K &LINK Sections")
    print("=" * 60)

    # Read QM indices
    qm_indices = read_ndx_group(args.ndx, args.qm_group)
    print(f"\nQM atoms ({args.qm_group}): {len(qm_indices)}")
    qm_set = set(qm_indices)

    # Read atom info for labeling
    atoms = read_gro_atoms(args.gro)
    print(f"Total atoms in GRO: {len(atoms)}")

    # Parse topology bonds
    include_dirs = [Path(args.top).parent]
    if args.top_include_dir:
        include_dirs.extend([Path(d) for d in args.top_include_dir])

    print(f"\nParsing topology bonds: {args.top}")
    all_bonds = parse_topology_bonds(args.top, include_dirs)
    print(f"Total bonds: {len(all_bonds)}")

    # Find boundary bonds
    boundary = find_boundary_bonds(all_bonds, qm_set)
    print(f"\nQM/MM boundary bonds: {len(boundary)}")

    if boundary:
        print("\nBoundary bond details:")
        for qm_idx, mm_idx in boundary:
            qm_info = atoms.get(qm_idx, {})
            mm_info = atoms.get(mm_idx, {})
            print(
                f"  QM {qm_idx:>7d} ({qm_info.get('resname', '?'):>4s} {qm_info.get('resnum', '?'):>4} "
                f"{qm_info.get('atomname', '?'):<5s}) — "
                f"MM {mm_idx:>7d} ({mm_info.get('resname', '?'):>4s} {mm_info.get('resnum', '?'):>4} "
                f"{mm_info.get('atomname', '?'):<5s})"
            )
    else:
        print("\nWARNING: No boundary bonds found!")
        print("  Either the QM region is self-contained (no covalent cuts)")
        print("  or the topology bonds could not be parsed correctly.")

    # Generate CP2K snippet
    link_sections = generate_link_sections(boundary)

    if args.snippet_only:
        print("\n" + "=" * 60)
        print("CP2K &LINK SECTIONS")
        print("=" * 60)
        print(link_sections)
        return 0

    if args.template and args.output:
        print(f"\nUpdating CP2K template: {args.template}")
        with open(args.template) as f:
            template = f.read()

        if "__LINK_SECTIONS__" in template:
            output = template.replace("__LINK_SECTIONS__", link_sections)
            with open(args.output, "w") as f:
                f.write(output)
            print(f"  Written: {args.output}")
            print(f"  {len(boundary)} &LINK sections inserted")
            return 0
        else:
            print("ERROR: No __LINK_SECTIONS__ placeholder in template!")
            return 1

    # Default: print snippet
    print("\n" + link_sections)

    # Save snippet file
    snippet_file = "cp2k_link_snippet.txt"
    with open(snippet_file, "w") as f:
        f.write(link_sections + "\n")
    print(f"\nSaved to: {snippet_file}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
