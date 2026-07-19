# Large data — archived on Zenodo (not in Git)

The molecular-dynamics trajectories, energy files, and built systems for this
part of the workflow are too large for Git and are archived on Zenodo. This file
maps every archived file to where it belongs inside `1_molecular_structure/`.

- **DOI:** 10.5281/zenodo.21417282
- **Zenodo path:** `1_molecular_structure/`
- Repo run-folder names match the Zenodo run-folder names.

To reproduce a run, either re-run its `run` job to regenerate the outputs
from the committed inputs (`build/`, `mdp/`), or download the files from Zenodo and
place them as mapped below. 

All paths in the "Place at" columns are relative to `1_molecular_structure/`.

---

## geometry_selection_run

| Zenodo file                                              | Place at                                                              |
|----------------------------------------------------------|----------------------------------------------------------------------|
| geometry_selection_run/simulation_files/step7_1.xtc      | geometry_selection_run/production/step7_1.xtc                        |
| geometry_selection_run/simulation_files/step7_1.tpr      | geometry_selection_run/production/step7_1.tpr                        |
| geometry_selection_run/simulation_files/step7_1.edr      | geometry_selection_run/production/step7_1.edr                        |
| geometry_selection_run/snapshots/step6.6_equilibration.gro | geometry_selection_run/equilibration/step6.6_equilibration.gro     |
| geometry_selection_run/snapshots/step7_1.gro             | geometry_selection_run/production/step7_1.gro                        |
| geometry_selection_run/snapshots/min_NH_distance.gro     | geometry_selection_run/analysis/data/nh_distance/min_NH_distance.gro |
| geometry_selection_run/snapshots/min_NH_distance.pdb     | geometry_selection_run/analysis/data/nh_distance/min_NH_distance.pdb |

Built system: `step5_input.{gro,pdb,psf}` live in `geometry_selection_run/build/`
locally but are gitignored. The full CHARMM-GUI input is archived under the same
Zenodo run folder (`charmm-gui-input/`).

---

## stability_validation_run

Three independent replicas from the same starting structure with different initial
velocities.

| Zenodo file                                                     | Place at                                                            |
|-----------------------------------------------------------------|--------------------------------------------------------------------|
| stability_validation_run/simulation_files/step7_1_run_1.xtc     | stability_validation_run/run_1/production/step7_1.xtc               |
| stability_validation_run/simulation_files/step7_1_run_1.tpr     | stability_validation_run/run_1/production/step7_1.tpr               |
| stability_validation_run/simulation_files/step7_1_run_1.edr     | stability_validation_run/run_1/production/step7_1.edr               |
| stability_validation_run/snapshots/step6.6_equilibration_run_1.gro | stability_validation_run/run_1/equilibration/step6.6_equilibration.gro |
| stability_validation_run/simulation_files/step7_1_run_2.xtc     | stability_validation_run/run_2/production/step7_1.xtc               |
| stability_validation_run/simulation_files/step7_1_run_2.tpr     | stability_validation_run/run_2/production/step7_1.tpr               |
| stability_validation_run/simulation_files/step7_1_run_2.edr     | stability_validation_run/run_2/production/step7_1.edr               |
| stability_validation_run/snapshots/step6.6_equilibration_run_2.gro | stability_validation_run/run_2/equilibration/step6.6_equilibration.gro |
| stability_validation_run/simulation_files/step7_1_run_3.xtc     | stability_validation_run/run_3/production/step7_1.xtc               |
| stability_validation_run/simulation_files/step7_1_run_3.tpr     | stability_validation_run/run_3/production/step7_1.tpr               |
| stability_validation_run/simulation_files/step7_1_run_3.edr     | stability_validation_run/run_3/production/step7_1.edr               |
| stability_validation_run/snapshots/step6.6_equilibration_run_3.gro | stability_validation_run/run_3/equilibration/step6.6_equilibration.gro |

CHARMM-GUI input: this run reuses the geometry-selection system. On Zenodo,
`stability_validation_run/charmm-gui-input/` is a placeholder; the real inputs are
under `geometry_selection_run/charmm-gui-input/` (and in this repo, in
`geometry_selection_run/build/`).

---

## glup_protonation_variant_run

Three independent replicas of the GLUP protonation-state variant.

| Zenodo file                                                        | Place at                                                              |
|--------------------------------------------------------------------|----------------------------------------------------------------------|
| glup_protonation_variant_run/simulation_files/step7_1_run_1.xtc    | glup_protonation_variant_run/run_1/production/step7_1.xtc             |
| glup_protonation_variant_run/simulation_files/step7_1_run_1.tpr    | glup_protonation_variant_run/run_1/production/step7_1.tpr             |
| glup_protonation_variant_run/simulation_files/step7_1_run_1.edr    | glup_protonation_variant_run/run_1/production/step7_1.edr             |
| glup_protonation_variant_run/snapshots/step6.6_equilibration_run_1.gro | glup_protonation_variant_run/run_1/equilibration/step6.6_equilibration.gro |
| glup_protonation_variant_run/simulation_files/step7_1_run_2.xtc    | glup_protonation_variant_run/run_2/production/step7_1.xtc             |
| glup_protonation_variant_run/simulation_files/step7_1_run_2.tpr    | glup_protonation_variant_run/run_2/production/step7_1.tpr             |
| glup_protonation_variant_run/simulation_files/step7_1_run_2.edr    | glup_protonation_variant_run/run_2/production/step7_1.edr             |
| glup_protonation_variant_run/snapshots/step6.6_equilibration_run_2.gro | glup_protonation_variant_run/run_2/equilibration/step6.6_equilibration.gro |
| glup_protonation_variant_run/simulation_files/step7_1_run_3.xtc    | glup_protonation_variant_run/run_3/production/step7_1.xtc             |
| glup_protonation_variant_run/simulation_files/step7_1_run_3.tpr    | glup_protonation_variant_run/run_3/production/step7_1.tpr             |
| glup_protonation_variant_run/simulation_files/step7_1_run_3.edr    | glup_protonation_variant_run/run_3/production/step7_1.edr             |
| glup_protonation_variant_run/snapshots/step6.6_equilibration_run_3.gro | glup_protonation_variant_run/run_3/equilibration/step6.6_equilibration.gro |

Built system: `step5_input.{gro,pdb,psf}` live in
`glup_protonation_variant_run/build/` locally but are gitignored. The full
CHARMM-GUI input for this variant is archived under the same Zenodo run folder
(`charmm-gui-input/`).

---

## initial_fused_model

`af_gpcr_fused_minimised.pdb` (hybrid 7SF8 + AlphaFold2 model, GPCRdb
`adgrg1_human_inactive`) is the starting point for all runs above. It is archived on Zenodo at
`initial_fused_model/af_gpcr_fused_minimised.pdb`.
