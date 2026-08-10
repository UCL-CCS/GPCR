#!/usr/bin/env python3
"""
Generate GROMACS index file for QM region selection. (v7)

v7 fix: BB_AFTER now includes only N, HN, CA, HA (not C, O).
This ensures all QM/MM boundary cuts fall on C-C bonds only,
matching the paper's approach: "additional atoms of adjacent residues
to allow only carbon-carbon bonds to form the QM system boundary."

Merges with standard GROMACS groups (System, Protein, Water, etc.)

Usage:
    python qm_index_generator.py --gro-file input.gro --output-dir ./output [selections...]

Selection syntax:
    RESNAME:RESNR:ATOMNAME     - single atom (e.g., HSE:381:ND1)
    RESNAME:RESNR:ALL          - all atoms in residue (e.g., THR:383:ALL)
    BB_BEFORE:RESNAME:RESNR    - backbone boundary before QM region (C, O)
    BB_AFTER:RESNAME:RESNR     - backbone boundary after QM region (N, CA, C, O, HA, HN)

Example:
    python qm_index_generator.py \\
        --gro-file system.gro \\
        --output-dir ./setup \\
        --output-ndx qm_index.ndx \\
        --gmx gmx_mpi_d \\
        "HSE:381:ALL" "LEU:382:ALL" "THR:383:ALL" \\
        "BB_BEFORE:ASN:380" "BB_AFTER:TYR:384" \\
        --pull-atoms "His381_ND1:HSE:381:ND1" "Thr383_HG1:THR:383:HG1"
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Dict, Set


def parse_gro_atoms(gro_path: Path) -> List[Dict]:
    """
    Parse atoms from a .gro file.
    Returns a list of dicts with 0-based index.
    """
    lines = gro_path.read_text().splitlines()
    if len(lines) < 3:
        raise ValueError(f"{gro_path} does not look like a valid .gro file.")

    natoms = int(lines[1].strip())
    atom_lines = lines[2 : 2 + natoms]

    atoms: List[Dict] = []
    for i0, ln in enumerate(atom_lines):
        # GRO format: %5d%-5s%5s%5d%8.3f%8.3f%8.3f
        resnr = int(ln[0:5])
        resname = ln[5:10].strip()
        atomname = ln[10:15].strip()
        atomnr = int(ln[15:20])
        atoms.append(
            {
                "i0": i0,  # 0-based index
                "i1": i0 + 1,  # 1-based index (for GROMACS)
                "resnr": resnr,
                "resname": resname,
                "atomname": atomname,
                "atomnr": atomnr,
            }
        )
    return atoms


def select_atoms(
    atoms: List[Dict], resname: str, resnr: int, atomname: str = "ALL"
) -> List[int]:
    """
    Select atoms matching criteria. Returns 1-based indices for GROMACS.
    """
    selected = []
    for a in atoms:
        if a["resnr"] != resnr:
            continue
        if resname != "*" and a["resname"] != resname:
            continue
        if atomname.upper() != "ALL" and a["atomname"] != atomname:
            continue
        selected.append(a["i1"])  # 1-based for GROMACS

    if not selected:
        raise RuntimeError(f"No atoms found for {resname}:{resnr}:{atomname}")

    return selected


def backbone_boundary_before(atoms: List[Dict], resname: str, resnr: int) -> List[int]:
    """
    Boundary atoms for residue BEFORE QM block: C, O
    """
    indices = []
    for atomname in ["C", "O"]:
        try:
            indices.extend(select_atoms(atoms, resname, resnr, atomname))
        except RuntimeError:
            print(
                f"Warning: Could not find {resname}:{resnr}:{atomname}", file=sys.stderr
            )
    return indices


def backbone_boundary_after(atoms: List[Dict], resname: str, resnr: int) -> List[int]:
    """
    Boundary atoms for residue AFTER QM block: N, HN, CA, HA, CB, HB1, HB2.

    v7: Includes CB + hydrogens so each cut atom has exactly one bond to MM:
      - CA─C(=O): C-C cut (backbone, on CA)
      - CB─CG:    C-C cut (sidechain, on CB)

    Without CB, CA would have two cuts (to both C and CB) on the same atom.
    Without C,O, we avoid C-N peptide bond cuts.
    """
    indices = []
    for atomname in [
        "N",
        "CA",
        "HA",
        "HN",
        "H",
        "HA1",
        "HA2",  # GLY
        "CB",
        "HB",
        "HB1",
        "HB2",
        "HB3",
    ]:  # CB + H's
        try:
            indices.extend(select_atoms(atoms, resname, resnr, atomname))
        except RuntimeError:
            pass  # Not all atoms exist in all residues

    if not indices:
        raise RuntimeError(f"No backbone atoms found for {resname}:{resnr}")

    return indices


def parse_selection(selection: str, atoms: List[Dict]) -> List[int]:
    """
    Parse a selection string and return 1-based atom indices.

    Formats:
        RESNAME:RESNR:ATOMNAME
        RESNAME:RESNR:ALL
        BB_BEFORE:RESNAME:RESNR
        BB_AFTER:RESNAME:RESNR
    """
    parts = selection.split(":")

    if len(parts) == 3 and parts[0].upper() == "BB_BEFORE":
        resname, resnr = parts[1], int(parts[2])
        return backbone_boundary_before(atoms, resname, resnr)

    elif len(parts) == 3 and parts[0].upper() == "BB_AFTER":
        resname, resnr = parts[1], int(parts[2])
        return backbone_boundary_after(atoms, resname, resnr)

    elif len(parts) == 3:
        resname, resnr, atomname = parts[0], int(parts[1]), parts[2]
        return select_atoms(atoms, resname, resnr, atomname)

    else:
        raise ValueError(
            f"Invalid selection format: {selection}\n"
            f"Expected: RESNAME:RESNR:ATOMNAME or BB_BEFORE:RESNAME:RESNR"
        )


def generate_standard_index(
    gro_path: Path, output_path: Path, gmx_cmd: str = "gmx"
) -> bool:
    """
    Generate standard GROMACS index file using gmx make_ndx.
    Returns True on success.
    """
    try:
        # Run gmx make_ndx with 'q' to quit immediately (generates default groups)
        result = subprocess.run(
            [gmx_cmd, "make_ndx", "-f", str(gro_path), "-o", str(output_path)],
            input="q\n",
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            print(
                f"Warning: gmx make_ndx returned non-zero: {result.stderr}",
                file=sys.stderr,
            )
            return False
        return True
    except FileNotFoundError:
        print(
            f"Error: '{gmx_cmd}' not found. Make sure GROMACS is loaded.",
            file=sys.stderr,
        )
        return False
    except subprocess.TimeoutExpired:
        print("Error: gmx make_ndx timed out", file=sys.stderr)
        return False


def write_index_group(f, group_name: str, indices: List[int]):
    """
    Write a single group to an open index file handle.
    """
    f.write(f"[ {group_name} ]\n")
    # Write 15 indices per line (GROMACS convention)
    for i in range(0, len(indices), 15):
        line_indices = indices[i : i + 15]
        f.write(" ".join(f"{idx:6d}" for idx in line_indices) + "\n")
    f.write("\n")


def append_groups_to_index(index_path: Path, groups: Dict[str, List[int]]):
    """
    Append groups to an existing index file.
    """
    with open(index_path, "a") as f:
        for group_name, indices in groups.items():
            write_index_group(f, group_name, indices)


def print_atom_info(atoms: List[Dict], indices_1based: List[int]):
    """
    Print info about selected atoms for verification.
    """
    print("\nSelected QM atoms:")
    print("-" * 60)
    for idx in sorted(indices_1based):
        a = atoms[idx - 1]  # Convert to 0-based for lookup
        print(f"  {idx:6d}  {a['resname']:>5s} {a['resnr']:5d} {a['atomname']:<5s}")
    print("-" * 60)
    print(f"Total: {len(indices_1based)} atoms\n")


def main():
    parser = argparse.ArgumentParser(
        description="Generate GROMACS index file for QM region (merged with standard groups)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--gro-file", "-f", type=Path, required=True, help="Input .gro file"
    )
    parser.add_argument(
        "--output-ndx",
        "-n",
        type=str,
        default="qm_index.ndx",
        help="Output index file name (default: qm_index.ndx)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=Path("."),
        help="Output directory (default: current directory)",
    )
    parser.add_argument(
        "--gmx", type=str, default="gmx", help="GROMACS executable (default: gmx)"
    )
    parser.add_argument(
        "--qm-group-name",
        "-g",
        default="QMatoms",
        help="Name for the QM index group (default: QMatoms)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Print selected atoms"
    )
    parser.add_argument(
        "--no-standard-groups",
        action="store_true",
        help="Skip generating standard GROMACS groups",
    )
    parser.add_argument(
        "selections", nargs="+", help="QM atom selections (see --help for syntax)"
    )
    parser.add_argument(
        "--pull-atoms",
        "-p",
        nargs="+",
        default=[],
        help="Additional single-atom groups for pull code: "
        "GROUP_NAME:RESNAME:RESNR:ATOMNAME",
    )

    args = parser.parse_args()

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / args.output_ndx

    # Parse GRO file
    atoms = parse_gro_atoms(args.gro_file)
    print(f"Loaded {len(atoms)} atoms from {args.gro_file}")

    # Generate standard GROMACS index first
    if not args.no_standard_groups:
        print(f"\nGenerating standard GROMACS groups using '{args.gmx}'...")
        if not generate_standard_index(args.gro_file, output_path, args.gmx):
            print(
                "Failed to generate standard groups. Continuing with QM groups only.",
                file=sys.stderr,
            )
            # Create empty file
            output_path.write_text("")
    else:
        # Create empty file
        output_path.write_text("")

    # Collect QM atom indices
    qm_indices: Set[int] = set()

    print("\nProcessing QM selections:")
    for sel in args.selections:
        try:
            indices = parse_selection(sel, atoms)
            print(f"  {sel} -> {len(indices)} atoms")
            qm_indices.update(indices)
        except Exception as e:
            print(f"Error processing '{sel}': {e}", file=sys.stderr)
            sys.exit(1)

    # Sort and deduplicate
    sorted_qm_indices = sorted(qm_indices)

    if args.verbose:
        print_atom_info(atoms, sorted_qm_indices)

    # Prepare groups to append
    groups_to_add = {args.qm_group_name: sorted_qm_indices}

    # Handle pull atom groups
    if args.pull_atoms:
        print("\nProcessing pull atom groups:")
        for pull_spec in args.pull_atoms:
            parts = pull_spec.split(":")
            if len(parts) != 4:
                print(f"Invalid pull atom spec: {pull_spec}", file=sys.stderr)
                print("Expected: GROUP_NAME:RESNAME:RESNR:ATOMNAME", file=sys.stderr)
                sys.exit(1)

            group_name, resname, resnr, atomname = (
                parts[0],
                parts[1],
                int(parts[2]),
                parts[3],
            )
            indices = select_atoms(atoms, resname, resnr, atomname)

            if len(indices) != 1:
                print(
                    f"Warning: {pull_spec} matched {len(indices)} atoms, expected 1",
                    file=sys.stderr,
                )

            groups_to_add[group_name] = indices
            print(f"  {group_name} -> atom {indices[0]}")

    # Append all QM-related groups
    append_groups_to_index(output_path, groups_to_add)

    print(f"\n{'=' * 60}")
    print(f"Index file written to: {output_path}")
    print(f"  - QM group '{args.qm_group_name}': {len(sorted_qm_indices)} atoms")
    if args.pull_atoms:
        print(f"  - Pull groups: {len(args.pull_atoms)}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
