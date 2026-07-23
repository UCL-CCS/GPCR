#!/usr/bin/env python3
"""
_02_generate_cp2k_qmkinds.py

Automatically generate CP2K QM_KIND sections from GROMACS index file.
Reads atom indices and classifies by element based on atom names in GRO file.

Usage:
    python _02_generate_cp2k_qmkinds.py \
        --gro reactant.gro \
        --ndx qm_index.ndx \
        --qm-group QMatoms \
        --water-o water_oxygen_indices.txt \
        --water-h water_hydrogen_indices.txt \
        --template cp2k_template.inp \
        --output cp2k_opt.inp

Or just generate a snippet:
    python _02_generate_cp2k_qmkinds.py \
        --gro reactant.gro \
        --ndx qm_index.ndx \
        --qm-group QMatoms \
        --snippet-only
"""

import argparse
import re
import sys
from collections import defaultdict


def read_gro_atoms(filename):
    """Read GROMACS .gro file and return atom info indexed by atom number.
    
    NOTE: Uses line position as index (1-based), not the atom number column,
    because GRO format atom numbers wrap at 99999.
    """
    atoms = {}
    with open(filename) as f:
        title = f.readline()
        n_atoms = int(f.readline().strip())
        
        for i in range(n_atoms):
            line = f.readline()
            # GRO format: residue number (5), residue name (5), atom name (5), atom number (5)
            resnum = int(line[0:5])
            resname = line[5:10].strip()
            atomname = line[10:15].strip()
            # Use 1-based line position as atom index (matches GROMACS index files)
            atomnum = i + 1
            
            atoms[atomnum] = {
                'resnum': resnum,
                'resname': resname,
                'atomname': atomname,
            }
    
    return atoms


def read_ndx_group(filename, group_name):
    """Read specific group from GROMACS index file."""
    indices = []
    in_group = False
    
    with open(filename) as f:
        for line in f:
            # Remove comments (everything after ;)
            if ';' in line:
                line = line.split(';')[0]
            
            line = line.strip()
            if not line:
                continue
            
            # Check for group header
            match = re.match(r'\[\s*(.+?)\s*\]', line)
            if match:
                in_group = (match.group(1) == group_name)
                continue
            
            if in_group:
                # Parse integers, skip any non-numeric tokens
                for x in line.split():
                    try:
                        indices.append(int(x))
                    except ValueError:
                        pass  # Skip non-integer tokens
    
    return indices


def read_indices_file(filename):
    """Read indices from a simple text file (space or newline separated)."""
    indices = []
    with open(filename) as f:
        for line in f:
            indices.extend(int(x) for x in line.split())
    return indices


def classify_atom_element(atomname):
    """
    Classify atom element from CHARMM/GROMACS atom name.
    
    Rules:
    - First character is usually the element
    - But watch out for: CA (alpha carbon), CL (chlorine), etc.
    """
    name = atomname.upper().strip()
    
    # Handle special cases first
    if name in ['CL', 'CLA']:
        return 'CL'
    if name in ['CA', 'CAL']:  # Could be calcium or C-alpha
        # If it's a single 'CA' in a protein residue, it's carbon (C-alpha)
        # But standalone CAL is calcium
        if name == 'CAL':
            return 'CA'  # Calcium ion
        # CA in protein context = carbon
        return 'C'
    if name in ['NA', 'SOD']:
        return 'NA'
    if name in ['MG']:
        return 'MG'
    if name in ['FE']:
        return 'FE'
    if name in ['ZN']:
        return 'ZN'
    
    # Standard cases - first letter is element
    first_char = name[0]
    
    if first_char == 'H':
        return 'H'
    elif first_char == 'C':
        return 'C'
    elif first_char == 'N':
        return 'N'
    elif first_char == 'O':
        return 'O'
    elif first_char == 'S':
        return 'S'
    elif first_char == 'P':
        return 'P'
    else:
        # Unknown - return as-is
        return first_char


def generate_qmkind_sections(atoms_by_element, water_o_indices=None, water_h_indices=None):
    """Generate CP2K QM_KIND sections."""
    
    lines = []
    lines.append("    # ========================================================================")
    lines.append("    # QM_KIND sections - automatically generated")
    lines.append("    # ========================================================================")
    lines.append("")
    
    # Add water indices to H and O
    if water_h_indices:
        atoms_by_element['H'].extend(water_h_indices)
    if water_o_indices:
        atoms_by_element['O'].extend(water_o_indices)
    
    # Generate sections for each element
    for element in ['H', 'C', 'N', 'O', 'S', 'P']:
        if element not in atoms_by_element or not atoms_by_element[element]:
            continue
        
        indices = sorted(set(atoms_by_element[element]))
        n_atoms = len(indices)
        
        # All indices on ONE line (CP2K requirement)
        indices_str = ' '.join(str(x) for x in indices)
        
        lines.append(f"    # {element} atoms: {n_atoms}")
        lines.append(f"    &QM_KIND {element}")
        lines.append(f"      MM_INDEX {indices_str}")
        lines.append(f"    &END QM_KIND")
        lines.append("")
    
    return '\n'.join(lines)


def generate_full_cp2k(template_file, qmkind_sections, output_file):
    """Generate full CP2K input by replacing placeholder in template."""
    
    with open(template_file) as f:
        template = f.read()
    
    # Replace the QM_KIND placeholder section
    # Look for pattern between "# QM_KIND sections" and "&END QMMM" or next major section
    
    # Simple approach: replace __QM_KIND_SECTIONS__ placeholder
    if '__QM_KIND_SECTIONS__' in template:
        output = template.replace('__QM_KIND_SECTIONS__', qmkind_sections)
    else:
        print("WARNING: No __QM_KIND_SECTIONS__ placeholder found in template")
        print("         QM_KIND sections printed to stdout instead")
        print(qmkind_sections)
        return False
    
    with open(output_file, 'w') as f:
        f.write(output)
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Generate CP2K QM_KIND sections from GROMACS index file"
    )
    parser.add_argument('--gro', '-g', required=True,
                        help="Input GRO file")
    parser.add_argument('--ndx', '-n', required=True,
                        help="Index file with QM atoms")
    parser.add_argument('--qm-group', '-q', default='QMatoms',
                        help="Name of QM atoms group (default: QMatoms)")
    parser.add_argument('--water-o', 
                        help="File with water oxygen indices")
    parser.add_argument('--water-h',
                        help="File with water hydrogen indices")
    parser.add_argument('--template', '-t',
                        help="CP2K template file with __QM_KIND_SECTIONS__ placeholder")
    parser.add_argument('--output', '-o',
                        help="Output CP2K file")
    parser.add_argument('--snippet-only', action='store_true',
                        help="Just print QM_KIND snippet to stdout")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Generating CP2K QM_KIND sections")
    print("=" * 60)
    
    # Read GRO file
    print(f"\nReading GRO file: {args.gro}")
    atoms = read_gro_atoms(args.gro)
    print(f"  Total atoms: {len(atoms)}")
    
    # Read QM indices from NDX file
    print(f"\nReading index file: {args.ndx}")
    qm_indices = read_ndx_group(args.ndx, args.qm_group)
    print(f"  QM atoms ({args.qm_group}): {len(qm_indices)}")
    
    if not qm_indices:
        print(f"ERROR: No atoms found in group '{args.qm_group}'")
        return 1
    
    # Classify atoms by element
    print("\nClassifying atoms by element...")
    atoms_by_element = defaultdict(list)
    
    for idx in qm_indices:
        if idx not in atoms:
            print(f"  WARNING: Atom {idx} not found in GRO file")
            continue
        
        atom_info = atoms[idx]
        element = classify_atom_element(atom_info['atomname'])
        atoms_by_element[element].append(idx)
        
    # Print summary
    print("\nProtein QM atoms by element:")
    for element in sorted(atoms_by_element.keys()):
        print(f"  {element}: {len(atoms_by_element[element])} atoms")
    
    # Read water indices if provided
    water_o_indices = []
    water_h_indices = []
    
    if args.water_o:
        print(f"\nReading water O indices: {args.water_o}")
        water_o_indices = read_indices_file(args.water_o)
        print(f"  Water O atoms: {len(water_o_indices)}")
    
    if args.water_h:
        print(f"Reading water H indices: {args.water_h}")
        water_h_indices = read_indices_file(args.water_h)
        print(f"  Water H atoms: {len(water_h_indices)}")
    
    # Generate QM_KIND sections
    print("\nGenerating QM_KIND sections...")
    qmkind_sections = generate_qmkind_sections(
        atoms_by_element, 
        water_o_indices, 
        water_h_indices
    )
    
    # Output
    if args.snippet_only:
        print("\n" + "=" * 60)
        print("QM_KIND SECTIONS (copy to CP2K input)")
        print("=" * 60)
        print(qmkind_sections)
        return 0
    
    if args.template and args.output:
        print(f"\nGenerating full CP2K input: {args.output}")
        success = generate_full_cp2k(args.template, qmkind_sections, args.output)
        if success:
            print("  Done!")
        return 0 if success else 1
    
    # Default: print snippet
    print("\n" + "=" * 60)
    print("QM_KIND SECTIONS")
    print("=" * 60)
    print(qmkind_sections)
    
    # Also save to file
    snippet_file = "cp2k_qmkind_snippet.txt"
    with open(snippet_file, 'w') as f:
        f.write(qmkind_sections)
    print(f"\nSaved to: {snippet_file}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
