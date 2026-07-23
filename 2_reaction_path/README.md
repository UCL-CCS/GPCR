# 2 — Reaction Path

QM/MM (GROMACS + CP2K) reconstruction of the GPS autoproteolysis reaction path
for the aGPCR receptor: reactant (R) → tetrahedral intermediate (T1) →
amide-protonated intermediate (TH) → ring-opened ester product (E). The path is
built with relaxed potential-energy-surface (PES) scans interleaved with
restrained reoptimizations; the stationary points are then reoptimized (restrained
at B3LYP, and unrestrained at the endpoints).

Starting structure: `min_NH_distance.gro` from
`1_molecular_structure/geometry_selection_run/`.

## How to run

Each driver sits in the folder it populates; shared code is in `scripts/helpers/`.
Folder 1 (`1_qmmm_reaction_path_construction/`) is numbered in execution order, so
the scan↔reopt interleaving is explicit. Load GROMACS+CP2K for your site first
(edit the env note at the top of each script).

**QM region selection** — Run `0_qm_selection/qm_region_selection.sh`. Builds the
QM-region index, selects the corridor waters between Glu213 and the GPS, and writes
the CP2K input into `0_qm_selection/`.

**Step 1 scan (R → T1)** — Run `1_step_1_scan/setup_step1_scan.sh`, then
`1_step_1_scan/submit_wavefront.sh`. Sets up and launches the 2D relaxed scan over
rc1 (His381:ND1–Thr383:HG1, proton transfer) and rc2 (Leu382:C–Thr383:OG1,
nucleophilic attack). R, TS and T1 are then identified by hand on the resulting
surface (see Reproducibility notes); TS is a byproduct and is not carried forward.

**Step 1 reoptimization (R, T1)** — Run `2_step_1_reopt/setup_reoptimization_pbe.sh`,
then `2_step_1_reopt/submit_all.sh`. Restrained PBE/DZVP reoptimization of the R and
T1 scan points, producing the clean geometries plus `combined_index.ndx` and
`cp2k_dzvp.inp` that the later steps read.

**Step 2 scan (T1 → TH)** — Run `3_step_2_scan/setup_step2_scan.sh`, then its submit
script. Scans the water→amide-N proton transfer, starting from the reoptimized T1
(`2_step_1_reopt/T1_restr/reopt.gro`).

**Step 3 scan (TH → E)** — Run `4_step_3_scan/setup_step3_scan.sh`, then its submit
script. Scans the N–C distance to open the oxazolidine ring, starting from the
step-2 endpoint.

**Reoptimization** — In `2_qmmm_reoptimization/`: run
`b3lyp_restrained/setup_reoptimization_b3lyp.sh` (restrained B3LYP/DZVP+ADMM of R,
T1, TH), then `free_R/setup_free_reoptimization_R.sh` and
`free_E/setup_free_reoptimization_E.sh` (unrestrained reoptimization of the R and E
endpoints, at both PBE and B3LYP). These carry the reported energies and the final
minima.

## A note on the step-2 vs step-3 starting geometries (reproducibility)

The two scan legs do not start from the same quality of geometry, and this is
reported here deliberately for reproducibility:

- **Step 2 (T1 → TH)** starts from the *reoptimized* T1
  (`2_step_1_reopt/T1_restr/reopt.gro`).
- **Step 3 (TH → E)** starts from the *raw* step-2 scan endpoint
  (`3_step_2_scan/rc1_1.0/pes.gro`), not a reoptimized TH.

This asymmetry stems from the history of the workflow: the first step was
originally set up as a reaction between fixed, reoptimized endpoints, before it
became clear that treating it that way was not stable — so the later step was run
directly from the scan endpoint. The results are reported as actually computed.

## Geometry flow (what is reused)

- `2_step_1_reopt/{R,T1}_restr/reopt.gro` → starting geometries for the B3LYP
  restrained reopt; `T1_restr/reopt.gro` → the step-2 scan.
- `2_step_1_reopt/combined_index.ndx` and `cp2k_dzvp.inp` → reused by the step-2
  and step-3 scans.
- scan endpoints `3_step_2_scan/rc1_1.0/pes.gro` (TH) and
  `4_step_3_scan/nc_2.*/pes.gro` (E) → starting geometries for the B3LYP reopt (TH)
  and the free reopt (E).

## Sub-stages

| Folder | Purpose |
|---|---|
| `1_qmmm_reaction_path_construction/` | PES scans + the restrained step-1 reoptimization, in execution order (`0_`→`4_`). |
| `2_qmmm_reoptimization/` | Restrained (B3LYP) and unrestrained (R, E) reoptimization of the stationary points. |
| `3_endpoint_geometry_optimization/` | Final geometry optimization of the stationary points. |
| `4_neb/` | Nudged-elastic-band refinement / transition-state location. |

## Layout

```text
2_reaction_path/
├── README.md
├── scripts/helpers/                   # shared: generators, cp2k + PES + reopt templates, plot_convergence
├── 1_qmmm_reaction_path_construction/
│   ├── 0_qm_selection/                qm_region_selection.sh
│   ├── 1_step_1_scan/                 setup_step1_scan.sh              (R → T1)
│   ├── 2_step_1_reopt/                setup_reoptimization_pbe.sh, analyze_reoptimization.sh  (restrained R, T1)
│   ├── 3_step_2_scan/                 setup_step2_scan.sh              (T1 → TH, from reopt T1)
│   └── 4_step_3_scan/                 setup_step3_scan.sh              (TH → E, from raw step-2 endpoint)
├── 2_qmmm_reoptimization/
│   ├── b3lyp_restrained/              setup_reoptimization_b3lyp.sh    (restrained R, T1, TH)
│   ├── free_R/                        setup_free_reoptimization_R.sh   (unrestrained R, PBE + B3LYP)
│   └── free_E/                        setup_free_reoptimization_E.sh   (unrestrained E, PBE + B3LYP)
├── 3_endpoint_geometry_optimization/
└── 4_neb/
```

Each driver writes its run output into its own folder; that output is generated at
runtime and is archived on Zenodo (see Data), not committed.

## Method

QM/MM with GROMACS (pull-code umbrella restraints on the reaction coordinates,
outer shell frozen) coupled to CP2K for the QM region. The QM region comprises the
GPS triad (His381, Leu382, Thr383), Phe348 (π-stacking with His381), Glu213
(proton shuttle), the Asn380/Tyr384 boundary residues, and corridor waters between
Glu213 and the GPS. QM/MM boundaries are cut on single bonds — for this region 8 C–C plus one
C–O (verified against the CP2K `&LINK` sections). QM charge is −1
(deprotonated Glu213). The path is constructed at PBE/DZVP and the reported
energies come from the B3LYP/DZVP+ADMM reoptimizations; PBE/DZVP is the
pre-optimization that seeds B3LYP and is retained as a required intermediate, not a
reported result.

## Data (Git vs Zenodo)

The solvated system is ~1 million atoms, so every structure file is the whole
system and large — a single `.gro`/`.pdb` is tens of MB. Git holds only the code
plus a few tiny text files; all data is archived on Zenodo.

**Committed to Git:** the drivers and `scripts/helpers/`, the CP2K input files
(`*.inp` — settings, not coordinates), `water_*_indices.txt`, and collected results
(`*.csv`, `summary.txt`, plots).

**Archived on Zenodo:** every `.gro`/`.pdb` structure, `*.ndx` (an index over ~1M
atoms is itself large), and all trajectory/checkpoint/wavefunction output
(`*.trr`, `*.edr`, `*.cpt`, `*.log`, CP2K `*.wfn`, `*-RESTART.*`, `*_cp2k-*.out`).
Given the per-point size, only the geometries something reuses (the reopt
`reopt.gro`, the reused scan endpoints, the QM-region reference) plus the energies
in the CSVs need archiving — the interior scan points are not reused. See the
top-level `DATA.md` for the mapping and DOI; because `reactant.gro` lives only on
Zenodo, `DATA.md` names it as the reference structure the hardcoded atom indices
correspond to.

## Reproducibility notes

- **Stationary-point assignment is manual.** The R/TS/T1 grid points are selected by
  hand from the step-1 surface and hardcoded into the reopt driver (R at
  `rc1=0.240, rc2=0.380`; T1 at `rc1=0.100, rc2=0.140`). TS is identified but
  discarded. These coordinates are only valid for this surface; a re-runner locates
  the stationary points on their own scan.
- **Atom indices are hardcoded** in the drivers (e.g. `168157`, `6028`, `5999`) and
  are valid only for this exact reactant structure (`0_qm_selection/reactant.gro`).
- **Step-2 and step-3 start from different-quality geometries** — see the note above.
- **PBE is a required intermediate** for the B3LYP results and the step-2/step-3
  scans; it is not dropped despite only B3LYP energies being reported.
- **Software provenance**: GROMACS (with CP2K QM/MM) and CP2K versions must be
  recorded in the data-availability statement; the SLURM logs capture them.

## Inputs

The stage depends on `1_molecular_structure/geometry_selection_run/` being present:
`qm_region_selection.sh` reads `…/analysis/data/nh_distance/min_NH_distance.gro`
(reactant), `…/production/step7_1.tpr`, and `…/build/topol.top`. These are the
large, gitignored MD outputs — pull them from Zenodo or regenerate them before
running this stage.
