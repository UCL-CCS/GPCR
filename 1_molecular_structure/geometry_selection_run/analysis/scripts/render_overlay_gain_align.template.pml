# ------------------------------------------------------------------
# PyMOL overlay render template: GAIN-aligned, 3 outputs
#
# Placeholders filled by sbatch via sed:
#   __REF_PDB__
#   __SNAP_PDB__
#   __GAIN_RESI__
#   __HLT_RESI__
#   __OUT_GAIN_PNG__
#   __OUT_FULL_PNG__
#   __OUT_HLT_PNG__
#   __RAY_W__
#   __RAY_H__
#   __DPI__
#   __OUT_HLT_TILT_PNG__
#   __TILT_X__
#   __TILT_Y__
#   __TILT_Z__
# ------------------------------------------------------------------

load __REF_PDB__, ref
load __SNAP_PDB__, md

hide everything

# Reference (transparent gray)
show cartoon, ref and polymer.protein
color gray70, ref and polymer.protein
set cartoon_transparency, 0.6, ref

# MD (cyan)
show cartoon, md and polymer.protein
color cyan, md and polymer.protein

# -------------------------
# GAIN alignment
# -------------------------
select ref_gain, ref and polymer.protein and (resi __GAIN_RESI__)
select md_gain,  md  and polymer.protein and (resi __GAIN_RESI__)

# Robust alignment: align md onto ref using CA atoms in GAIN region
cealign ref_gain and name CA, md_gain and name CA

# Hide non-protein
hide everything, not polymer.protein

# Global render settings
bg_color black
set orthoscopic, on
set ray_opaque_background, off

# =========================================================
# VIEW 1: GAIN-fixed (tight framing on aligned domain)
# =========================================================
center ref_gain
orient ref_gain
zoom ref_gain, 2

ray __RAY_W__, __RAY_H__
png __OUT_GAIN_PNG__, dpi=__DPI__

# =========================================================
# VIEW 2: FULL protein (global geometry after GAIN alignment)
# =========================================================
center polymer.protein
orient polymer.protein
zoom polymer.protein, 6

ray __RAY_W__, __RAY_H__
png __OUT_FULL_PNG__, dpi=__DPI__

# =========================================================
# VIEW 3: GAIN-fixed + highlight HLT (381-383) in both
# =========================================================

# Return to GAIN-focused camera for consistency
center ref_gain
orient ref_gain
zoom ref_gain, 2

# Highlight HLT/GPS motif
select ref_hlt, ref and polymer.protein and (resi __HLT_RESI__)
select md_hlt,  md  and polymer.protein and (resi __HLT_RESI__)

show sticks, ref_hlt
show sticks, md_hlt

# Color: reference motif muted, MD motif vivid
color yellow, ref_hlt
color red, md_hlt

# Slightly thicker sticks for visibility
set stick_radius, 0.18, ref_hlt
set stick_radius, 0.22, md_hlt

ray __RAY_W__, __RAY_H__
png __OUT_HLT_PNG__, dpi=__DPI__

# =========================================================
# VIEW 4: HLT-only close-up (sticks + spheres, WHITE bg)
# =========================================================

# Switch background ONLY for this view
bg_color white
set ray_opaque_background, on

# Hide everything for a true close-up
hide everything

# Select HLT in both structures
select ref_hlt, ref and polymer.protein and (resi __HLT_RESI__)
select md_hlt,  md  and polymer.protein and (resi __HLT_RESI__)

# Show as sticks + spheres
show sticks, ref_hlt
show sticks, md_hlt
show spheres, ref_hlt
show spheres, md_hlt

# Coloring (consistent with previous views)
color yellow, ref_hlt
color red, md_hlt

# Visual tuning
set sphere_scale, 0.25, ref_hlt
set sphere_scale, 0.25, md_hlt
set stick_radius, 0.18, ref_hlt
set stick_radius, 0.22, md_hlt
set sphere_quality, 2

# Camera: tight focus on motif
center md_hlt
orient md_hlt
zoom md_hlt, 3

ray __RAY_W__, __RAY_H__
png __OUT_HLT_ONLY_PNG__, dpi=__DPI__

# =========================================================
# VIEW 5: HLT-only close-up, WHITE bg, tilted
# Reference = black, semi-transparent scaffold
# MD = element-colored, semi-transparent chemistry (with H)
# =========================================================

bg_color white
set ray_opaque_background, on

hide everything

# Select HLT motif
select ref_hlt, ref and polymer.protein and (resi __HLT_RESI__)
select md_hlt,  md  and polymer.protein and (resi __HLT_RESI__)

# ---------------------------------------------------------
# Reference: BLACK, sticks only
# ---------------------------------------------------------
show sticks, ref_hlt
color black, ref_hlt
set stick_radius, 0.15, ref_hlt
set stick_transparency, 0.0, ref_hlt

# Hide reference hydrogens completely
hide sticks, ref_hlt and elem H
hide spheres, ref_hlt and elem H

# ---------------------------------------------------------
# MD: sticks + spheres, element-colored
# ---------------------------------------------------------
show sticks, md_hlt
show spheres, md_hlt
util.cbag md_hlt

# Sizes for heavy atoms
set stick_radius, 0.22, md_hlt
set sphere_scale, 0.25, md_hlt

# MD hydrogens: present but unobtrusive
show spheres, md_hlt and elem H
set sphere_scale, 0.12, md_hlt and elem H

# Transparency (MD)
set stick_transparency, 0.4, md_hlt
set sphere_transparency, 0.4, md_hlt
set sphere_transparency, 0.6, md_hlt and elem H

# Improve appearance
set sphere_quality, 2

# ---------------------------------------------------------
# Camera: focus + tilt
# ---------------------------------------------------------
center md_hlt
orient md_hlt
zoom md_hlt, 3

turn x, __TILT_X__
turn y, __TILT_Y__
turn z, __TILT_Z__

ray __RAY_W__, __RAY_H__
png __OUT_HLT_TILT_PNG__, dpi=__DPI__

# =========================================================
# VIEW 6: HLT-only with atom labels + residue labels
# - Atom labels: atom name (e.g., ND1, NE2, O, N, CA)
# - Residue labels: RESN+RESI (e.g., HIS381) placed on CA
# =========================================================

# White background, like the chemical views
bg_color white
set ray_opaque_background, on

hide everything
disable all
enable ref
enable md

# Select HLT motif
select ref_hlt, ref and polymer.protein and (resi __HLT_RESI__)
select md_hlt,  md  and polymer.protein and (resi __HLT_RESI__)

# Reference: scaffold (sticks only)
show sticks, ref_hlt
color black, ref_hlt
set stick_radius, 0.18, ref_hlt
set stick_transparency, 0.0, ref_hlt
hide sticks, ref_hlt and elem H
hide spheres, ref_hlt and elem H

# MD: element-colored, sticks+spheres (with H, but unobtrusive)
show sticks, md_hlt
show spheres, md_hlt
util.cbag md_hlt

set stick_radius, 0.22, md_hlt
set sphere_scale, 0.25, md_hlt

# Hydrogens on MD: smaller and a bit more transparent
show spheres, md_hlt and elem H
set sphere_scale, 0.12, md_hlt and elem H

set stick_transparency, 0.25, md_hlt
set sphere_transparency, 0.25, md_hlt
set sphere_transparency, 0.55, md_hlt and elem H

# -----------------------------
# Labels: ALL atom names (MD, including H)
# -----------------------------
select md_label_atoms, md_hlt

set label_color, black
set label_size, 12
set label_outline_color, white
set label_outline_width, 2
set label_background, off

# label every atom with its atom name
label md_label_atoms, name

# -----------------------------
# Labels: residue names+numbers (MD)
# -----------------------------
# One label per residue: label CA atoms only to avoid duplicates.
select md_res_ca, md_hlt and name CA

set label_size, 22, md_res_ca
label md_res_ca, "%s%s" % (resn, resi)

# Slightly offset residue labels so they don't sit exactly on the atom
set label_position, (1.5, 1.5, 1.5), md_res_ca

# Camera (match the HLT-only framing)
center md_hlt
orient md_hlt
zoom md_hlt, 3

# Render
ray __RAY_W__, __RAY_H__
png __OUT_LABEL_PNG__, dpi=__DPI__

quit
