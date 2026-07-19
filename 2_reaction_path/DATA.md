# Large data — archived on Zenodo (not in Git)

The QM/MM reaction-path geometries are too large for Git (the solvated system is
~1 million atoms, so every `.gro`, `.pdb` and `.ndx` is tens of MB). Only the code
and small text files are committed here; the geometries and the CP2K QM/MM
partition files are archived on Zenodo.

- **DOI:** 10.5281/zenodo.21417282
- **Zenodo path:** `2_reaction_path/qmmm_reaction_path_construction/`

The archive holds the QM-region definition and the **stationary-point geometries**
(raw and reoptimized), not the full per-point scan output. To reproduce a step,
either re-run its driver to regenerate the outputs from the committed inputs, or
download the files from Zenodo and place them as mapped below.

`reactant.gro` lives only on Zenodo and is the reference structure that the atom
indices hardcoded in the drivers correspond to.

All paths in the "Place at" columns are relative to `2_reaction_path/`.

---

## qm_region_selection

| Zenodo file | Place at |
|---|---|
| qm_region_selection/reactant.gro | 1_qmmm_reaction_path_construction/0_qm_selection/reactant.gro |
| qm_region_selection/qm_index.ndx | 1_qmmm_reaction_path_construction/0_qm_selection/qm_index.ndx |
| qm_region_selection/cp2k_qmmm_dzvp.inp | 1_qmmm_reaction_path_construction/0_qm_selection/cp2k_qmmm_dzvp.inp |
| qm_region_selection/water_oxygen_indices.txt | 1_qmmm_reaction_path_construction/0_qm_selection/water_oxygen_indices.txt |
| qm_region_selection/water_hydrogen_indices.txt | 1_qmmm_reaction_path_construction/0_qm_selection/water_hydrogen_indices.txt |

---

## raw_pathway_points

Geometries taken directly from the relaxed scans, before reoptimization.

| Zenodo file | Place at |
|---|---|
| raw_pathway_points/R_raw.gro | 1_qmmm_reaction_path_construction/1_step_1_scan/rc1_0.240_rc2_0.380/pes.gro |
| raw_pathway_points/T1_raw.gro | 1_qmmm_reaction_path_construction/1_step_1_scan/rc1_0.100_rc2_0.140/pes.gro |
| raw_pathway_points/TH_raw.gro | 1_qmmm_reaction_path_construction/3_step_2_scan/rc1_1.0/pes.gro |
| raw_pathway_points/E_raw.gro | 1_qmmm_reaction_path_construction/4_step_3_scan/nc_2.8/pes.gro |
| raw_pathway_points/E_raw_cp2k.pdb | 1_qmmm_reaction_path_construction/4_step_3_scan/nc_2.8/pes_cp2k.pdb |

---

## reoptimized_pathway_points

The same points after reoptimization. Each `*_cp2k.pdb` carries the QM/MM
partition for the `.gro` of the same name and must be placed **in the same
directory** as it.

| Zenodo file | Place at |
|---|---|
| reoptimized_pathway_points/PBE_restrained/R_reopt_pbe.gro | 1_qmmm_reaction_path_construction/2_step_1_reopt/R_restr/reopt.gro |
| reoptimized_pathway_points/PBE_restrained/T1_reopt_pbe.gro | 1_qmmm_reaction_path_construction/2_step_1_reopt/T1_restr/reopt.gro |
| reoptimized_pathway_points/B3LYP_restrained/R_reopt_b3lyp.gro | 2_qmmm_reoptimization/b3lyp_restrained/R_restr/reopt.gro |
| reoptimized_pathway_points/B3LYP_restrained/R_reopt_b3lyp_cp2k.pdb | 2_qmmm_reoptimization/b3lyp_restrained/R_restr/reopt_cp2k.pdb |
| reoptimized_pathway_points/B3LYP_restrained/T1_reopt_b3lyp.gro | 2_qmmm_reoptimization/b3lyp_restrained/T1_restr/reopt.gro |
| reoptimized_pathway_points/B3LYP_restrained/T1_reopt_b3lyp_cp2k.pdb | 2_qmmm_reoptimization/b3lyp_restrained/T1_restr/reopt_cp2k.pdb |
| reoptimized_pathway_points/B3LYP_restrained/TH_reopt_b3lyp.gro | 2_qmmm_reoptimization/b3lyp_restrained/TH_restr/reopt.gro |
| reoptimized_pathway_points/B3LYP_restrained/TH_reopt_b3lyp_cp2k.pdb | 2_qmmm_reoptimization/b3lyp_restrained/TH_restr/reopt_cp2k.pdb |
| reoptimized_pathway_points/PBE_free/R_free_pbe.gro | 2_qmmm_reoptimization/free_R/R_pbe/reopt.gro |
| reoptimized_pathway_points/PBE_free/E_free_pbe.gro | 2_qmmm_reoptimization/free_E/E_nc28_pbe/reopt.gro |
| reoptimized_pathway_points/B3LYP_free/R_free_b3lyp.gro | 2_qmmm_reoptimization/free_R/R_b3lyp/reopt.gro |
| reoptimized_pathway_points/B3LYP_free/R_free_b3lyp_cp2k.pdb | 2_qmmm_reoptimization/free_R/R_b3lyp/reopt_cp2k.pdb |
| reoptimized_pathway_points/B3LYP_free/E_free_b3lyp.gro | 2_qmmm_reoptimization/free_E/E_nc28_b3lyp/reopt.gro |
| reoptimized_pathway_points/B3LYP_free/E_free_b3lyp_cp2k.pdb | 2_qmmm_reoptimization/free_E/E_nc28_b3lyp/reopt_cp2k.pdb |

---

## CP2K inputs

One input serves both the restrained and the free B3LYP reoptimizations — the
restraints live in the GROMACS pull code and MDP, not in the CP2K input, so CP2K
only ever sees the QM region, the functional and the link atoms. (Verified: the
archived `cp2k_b3lyp.inp` is byte-identical to the input the free-E reoptimization
used.)

The extraction looks for the CP2K input **inside the point directory**, named
`pes_cp2k.inp` or `cp2k_opt.inp` (checked in that order) — not at folder level. So
copy it next to each `.gro` you want to rebuild from:

| Zenodo file | Place at | Save as |
|---|---|---|
| cp2k_b3lyp.inp | any B3LYP point directory, e.g. 2_qmmm_reoptimization/b3lyp_restrained/R_restr/ | cp2k_opt.inp |
| cp2k_b3lyp.inp | 2_qmmm_reoptimization/free_R/R_b3lyp/ and free_E/E_nc28_b3lyp/ | cp2k_opt.inp |
| cp2k_pbe.inp | any PBE point directory, e.g. 1_qmmm_reaction_path_construction/2_step_1_reopt/R_restr/ | cp2k_opt.inp |

The scan points already produce their own `pes_cp2k.inp`, so `E_raw` needs no copy
if that file is present.

## Rebuilding a QM/MM interface

The downstream QSCI stage builds its interface from a geometry, its matching
`*_cp2k.pdb`, and the CHARMM topology (`topol.top` + `toppar/`, archived with the
`1_molecular_structure` record and placed in
`1_molecular_structure/geometry_selection_run/build/`).

The CP2K PDB is written in a **translated frame** relative to the `.gro`; the
extraction shifts the MM charges onto the `.gro` frame, so both files must be
present together.

---

## Not archived (regenerable)

The interior scan points, per-point trajectories and checkpoints, and CP2K
wavefunctions (`*.trr`, `*.edr`, `*.cpt`, `*.log`, `*.wfn`, `*-RESTART.*`,
`*_cp2k-*.out`) are not archived — they can be regenerated by re-running the
drivers from the geometries above. Per-point energies are preserved in the
committed results `*.csv`.

Two things to be aware of: there is **no TS geometry** (the transition state was
identified on the step-1 surface but discarded as a byproduct), and the variant set
is **not symmetric** — TH has no PBE-restrained reopt and E has no restrained
reopt, reflecting what was actually computed.
