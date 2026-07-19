#!/usr/bin/env python3
"""
_01_update_cp2k_with_waters.py

Helper script to update CP2K template with water molecule indices.

This script reads water indices from the QM region selection step and
updates the CP2K template file with proper QM_KIND entries.

Typically called after 01_qm_region_selection_v3.sh which creates:
  - water_oxygen_indices.txt
  - water_hydrogen_indices.txt

Usage:
  # Option 1: Use pre-extracted index files
  python _01_update_cp2k_with_waters.py \\
      --water-o water_oxygen_indices.txt \\
      --water-h water_hydrogen_indices.txt \\
      --template _02_cp2k_opt_fast_v3.inp \\
      --output cp2k_with_waters.inp

  # Option 2: Extract from GROMACS index file
  python _01_update_cp2k_with_waters.py \\
      --ndx waters_gps_core.ndx \\
      --gro min_NH_distance.gro \\
      --template _02_cp2k_opt_fast_v3.inp

Author: Created for ADGRL1 GAIN domain QM/MM study
"""

import argparse
import re
from pathlib import Path


def parse_ndx_file(ndx_file):
    """Parse GROMACS index file and extract atom indices."""
    with open(ndx_file, 'r') as f:
        content = f.read()
    
    # Skip header line and get all numbers
    lines = content.strip().split('\n')
    indices = []
    
    for line in lines:
        if line.startswith('['):
            continue  # Skip group name
        # Extract all numbers from line
        numbers = re.findall(r'\d+', line)
        indices.extend([int(n) for n in numbers])
    
    return indices


def get_atom_info_from_gro(gro_file, atom_indices):
    """Get atom names and residue info for given indices from GRO file."""
    atom_info = {}
    
    with open(gro_file, 'r') as f:
        lines = f.readlines()
    
    # GRO format: skip first 2 lines (title, natoms), then read atoms
    for i, line in enumerate(lines[2:], start=1):
        if len(line.strip()) < 10:
            continue  # Skip box vectors
        
        # Parse GRO format (fixed width columns)
        try:
            resnum = int(line[0:5])
            resname = line[5:10].strip()
            atomname = line[10:15].strip()
            atomnum = int(line[15:20])
        except (ValueError, IndexError):
            continue
        
        if atomnum in atom_indices:
            atom_info[atomnum] = {
                'resnum': resnum,
                'resname': resname,
                'atomname': atomname,
                'element': atomname[0]  # First character is usually element
            }
    
    return atom_info


def classify_water_atoms(atom_info):
    """Classify water atoms into O and H lists."""
    oxygen_indices = []
    hydrogen_indices = []
    
    for idx, info in atom_info.items():
        if info['resname'] in ['TIP3', 'HOH', 'WAT', 'SOL']:
            if info['atomname'].startswith('O'):
                oxygen_indices.append(idx)
            elif info['atomname'].startswith('H'):
                hydrogen_indices.append(idx)
            else:
                print(f"  Warning: Unknown water atom type: {info['atomname']} (index {idx})")
    
    return sorted(oxygen_indices), sorted(hydrogen_indices)


def update_cp2k_template(template_file, output_file, water_o_indices, water_h_indices):
    """Update CP2K template with water atom indices."""
    with open(template_file, 'r') as f:
        content = f.read()
    
    # Replace placeholders
    water_o_str = ' '.join(map(str, water_o_indices)) if water_o_indices else ''
    water_h_str = ' '.join(map(str, water_h_indices)) if water_h_indices else ''
    
    content = content.replace('__WATER_O_INDICES__', water_o_str)
    content = content.replace('__WATER_H_INDICES__', water_h_str)
    
    with open(output_file, 'w') as f:
        f.write(content)
    
    return content


def read_indices_from_file(filepath):
    """Read space-separated indices from a text file."""
    with open(filepath, 'r') as f:
        content = f.read().strip()
    if not content:
        return []
    return [int(x) for x in content.split()]


def main():
    parser = argparse.ArgumentParser(
        description="Update CP2K template with water molecule indices",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using pre-extracted index files (from 01_qm_region_selection_v3.sh):
  python _01_update_cp2k_with_waters.py \\
      --water-o water_oxygen_indices.txt \\
      --water-h water_hydrogen_indices.txt \\
      --template _02_cp2k_opt_fast_v3.inp

  # Extracting from GROMACS files:
  python _01_update_cp2k_with_waters.py \\
      --ndx waters_gps_core.ndx \\
      --gro min_NH_distance.gro \\
      --template _02_cp2k_opt_fast_v3.inp
        """
    )
    
    # Option 1: Pre-extracted index files
    parser.add_argument("--water-o", help="File with water oxygen indices")
    parser.add_argument("--water-h", help="File with water hydrogen indices")
    
    # Option 2: Extract from GROMACS files
    parser.add_argument("--ndx", help="GROMACS index file with water selection")
    parser.add_argument("--gro", help="GRO file for atom info")
    
    # Required
    parser.add_argument("--template", required=True, help="CP2K template file")
    parser.add_argument("--output", default=None, help="Output CP2K file (default: template_with_waters.inp)")
    
    args = parser.parse_args()
    
    if args.output is None:
        args.output = str(Path(args.template).stem) + "_with_waters.inp"
    
    print("=" * 70)
    print("CP2K Template Update with Water Molecules")
    print("=" * 70)
    
    water_o = []
    water_h = []
    
    # Option 1: Read from pre-extracted files
    if args.water_o and args.water_h:
        print(f"\nReading water indices from text files:")
        print(f"  Oxygen file: {args.water_o}")
        print(f"  Hydrogen file: {args.water_h}")
        
        water_o = read_indices_from_file(args.water_o)
        water_h = read_indices_from_file(args.water_h)
        
        print(f"  Oxygen atoms ({len(water_o)}): {water_o}")
        print(f"  Hydrogen atoms ({len(water_h)}): {water_h}")
    
    # Option 2: Extract from GROMACS files
    elif args.ndx and args.gro:
        print(f"\nExtracting water indices from GROMACS files:")
        print(f"  Index file: {args.ndx}")
        print(f"  GRO file: {args.gro}")
        
        # Parse index file
        indices = parse_ndx_file(args.ndx)
        print(f"  Found {len(indices)} atom indices in ndx file")
        
        # Get atom info
        atom_info = get_atom_info_from_gro(args.gro, indices)
        print(f"  Matched {len(atom_info)} atoms in gro file")
        
        # Classify by element
        water_o, water_h = classify_water_atoms(atom_info)
        
        print(f"\nWater classification:")
        print(f"  Oxygen atoms ({len(water_o)}): {water_o}")
        print(f"  Hydrogen atoms ({len(water_h)}): {water_h}")
        
        # Print water details
        print("\nWater molecule details:")
        for o_idx in water_o:
            info = atom_info[o_idx]
            print(f"  Residue {info['resnum']}: O={o_idx}", end='')
            for h_idx in water_h:
                h_info = atom_info.get(h_idx, {})
                if h_info.get('resnum') == info['resnum']:
                    print(f", H={h_idx}", end='')
            print()
    
    else:
        print("ERROR: Must provide either --water-o and --water-h, OR --ndx and --gro")
        parser.print_help()
        return 1
    
    n_waters = len(water_o)
    
    # Verify stoichiometry
    if water_h and water_o and len(water_h) != 2 * len(water_o):
        print(f"\n  WARNING: H/O ratio is {len(water_h)}/{len(water_o)} = {len(water_h)/len(water_o):.2f}")
        print(f"           Expected 2.0 for complete water molecules")
    
    # Update template
    print(f"\nUpdating CP2K template: {args.template}")
    update_cp2k_template(args.template, args.output, water_o, water_h)
    print(f"  Saved to: {args.output}")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Water molecules added to QM region: {n_waters}")
    print(f"Additional QM atoms: {len(water_o) + len(water_h)}")
    print(f"Total QM atoms: 58 (protein) + {len(water_o) + len(water_h)} (water) = {58 + len(water_o) + len(water_h)}")
    print()
    print("Next steps:")
    print(f"  1. Review the updated CP2K file: {args.output}")
    print(f"  2. Update _02_pes_wavefront_v3.py CONFIG with this CP2K file")
    print(f"  3. Run: python _02_pes_wavefront_v3.py --setup")
    print(f"  4. Run: python _02_pes_wavefront_v3.py --submit")
    print("=" * 70)
    
    return 0


if __name__ == "__main__":
    main()
