# 3 — Multiscale QSCI

Quantum-selected configuration interaction (QSCI) on the reaction-path stationary
points. Each geometry is carved out of the QM/MM system, embedded with
projection-based WF-in-DFT, mapped to a qubit Hamiltonian, sampled with qDRIFT on
a QPU, and finally diagonalized in the sampled subspace.

Structures come from `2_reaction_path` (B3LYP/DZVP reoptimized geometries).

## How to run

Each driver sits in the folder it populates, numbered in execution order. Shared
library code is in `scripts/helpers/`. Load the PySCF environment (steps 1–3) and
the cudaq environment (step 4) for your site — each script has an env note at the
top.

**PySCF interface** — Run `1_pyscf_interface/build_pyscf_interface.sh`. Partitions
each structure into QM and MM, restores force-field charges for demoted atoms,
places IMOMM link hydrogens, and writes the MM point-charge field to
`interface/<GEOM>.npz`. Fast; runs on a login node.

**Embedding** — Run `2_embedding/setup_embedding.sh`, then
`2_embedding/submit_all.sh`. Sets up one global ROKS checkpoint per geometry
(shared across active regions) and one embedding job per region, producing
`spin_integrals.h5`, `H_std.json` and `H_emb.json`. `check_status.sh` shows
convergence, qubit count, and energies.

**qDRIFT input** — Run `3_qdrift_input/setup_qdrift_input.sh`. Combines the
embedding outputs into `naive_input.json` per geometry.

**qDRIFT** — Run `4_qdrift/setup_qdrift_runs.sh`, then `4_qdrift/submit_all.sh`.
Runs the JW-encoded qDRIFT circuits on the QPU and saves raw bitstring counts.

`multiscale_embedding_qdrift_input.ipynb` walks one geometry through all four
steps interactively, with the active-space definition in the notebook. It runs everything
in-process — the helper functions are imported and called directly rather than
shelled out to — and has two modes: **Mode 1 reload** (load a QM-region geometry, MM charge field and link
hydrogens you already have) and **Mode 2 build** (construct them from the full
QM/MM system + topology). Both produce the same interface `.npz`, so the later
steps are identical; the notebook lists the files each mode requires. Notebook
input/output lives in `multiscale_embedding_qdrift_notebook_data/`.

## Layout

```text
3_multiscale_qsci/
├── README.md
├── multiscale_embedding_qdrift_input.ipynb
├── scripts/helpers/
│   ├── common.sh                    # shared config: geometries, active spaces, parameters
│   ├── extract_qmmm_for_pyscf.py    # QM/MM -> PySCF interface
│   ├── embedding.py                 # WF-in-DFT embedding -> qubit Hamiltonian
│   ├── qdrift.py, qdrift_utils.py   # qDRIFT sampling library
├── 1_pyscf_interface/               build_pyscf_interface.sh   -> interface/<GEOM>.npz
├── 2_embedding/                     setup_embedding.sh         -> <GEOM>/<REGION>/
├── 3_qdrift_input/                  setup_qdrift_input.sh, prepare_qdrift_input.py
└── 4_qdrift/                        setup_qdrift_runs.sh, run_qdrift_naive.py
```

## Method

**Geometries** (6): `R_restr`, `R_free`, `T1_restr`, `TH_restr`, `E_restr`,
`E_free` — the B3LYP/DZVP set from `2_reaction_path`.

**QM/MM interface.** MM point charges are kept in `surface` mode — within the
cutoff of *any* QM atom rather than of the QM centroid. For a large or
non-spherical region a centroid sphere leaves the far side uncovered, so those QM
atoms would feel no environment. The extraction then hard-checks that every QM
atom has an MM charge within 5 Å and aborts on a coverage gap (this also catches a
wrong reference frame, i.e. CP2K PDB vs `.gro`). IMOMM link-H scaling is hardcoded
at ALPHA = 1.38, matching the CP2K `&LINK` value.

**Active spaces** (inside the QM region): 4-, 5-, 8-, 9-atom sets built from the
proton-transfer and nucleophilic-attack atoms (His381:ND1, Thr383:HG1, Leu382:C,
Thr383:OG1), the oxyanion (Leu382:O), the amide N (Thr383:N) and the shuttling
water. `9atom_2p` uses the 9-atom set with 2p-only orbitals and is the region used
for the QPU runs. Target 52 qubits, basis def2-svp, B3LYP global and active
functionals, MOs from the global ROKS.

**Consistent partitioning.** The three water atoms (gro 168156–168158) are forced
into the QM region for *every* geometry. That water is QM for TH (proton transfer
product) but not for R/T1; without forcing it the active/environment partition
would differ between geometries and the energies would not be comparable.

**Sampling.** qDRIFT circuits are sampled with the embedded Hamiltonian `H_emb`;
the embedding potential biases sampling toward better bitstrings.

**Frame alignment.** The CP2K PDB is written in a translated frame. The extraction
takes `--gro` and shifts QM, MM and link-H coordinates onto the `.gro` frame,
aborting if the two files are not the same geometry (after removing the mean shift,
per-atom deviation must stay under 0.25 A). The coverage check then catches any
residual mismatch as QM atoms with no nearby MM charge.

## Data (Git vs Zenodo)

Committed: all drivers, helpers, and the notebook, plus small results
(`embedding_info.json`, energy tables, `qdrift_info.json`).

Archived on Zenodo: the interface files (`<GEOM>.npz`, which carry the MM
point-charge field for a ~1M-atom system), `spin_integrals.h5`, the Hamiltonian
JSONs, the global ROKS checkpoints (`global_roks.h5`), and the raw bitstring
counts. See the top-level `DATA.md`.

## Reproducibility notes

- **Atom specs are resolved per geometry.** Active-space atoms are given as
  `RESNUM:ATOMNAME` or `gro:INDEX` and mapped to PySCF indices through
  `qm_gro_indices` in the `.npz`; the indices are not portable between geometries.
  A region whose atoms cannot all be mapped is skipped (`SKIPPED.txt`).
- **QM charge is −1** (deprotonated Glu213), spin 0, throughout.
- **The global ROKS checkpoint is reused** across active regions for a geometry;
  delete it to force a fresh SCF.
- **The QPU endpoint is not stored in the repo.** It is site-specific internal
  infrastructure, so it is read from the environment and has no default:
  `export QPU_URL=http://<host>:<port>` before running step 4. The setup script
  aborts if it is unset. `QPU_TARGET` (the backend name) is a plain parameter.
- **QPU results are hardware- and time-dependent.** Raw counts are saved after
  every sample so a partial run is recoverable.

## Step 5 — QSCI diagonalization

`5_qsci_solver/` diagonalizes the qDRIFT bitstrings. It pools the raw counts from
one or more qDRIFT runs, groups them by Krylov step and solves once per step
rather than per instance, producing an energy trajectory in `results_plain.csv`
and, with occupancy-biased expansion, `results_expansion.csv`.

```bash
bash 5_qsci_solver/setup_qsci_solver.sh
bash 5_qsci_solver/submit_all.sh
```

To pool repeat QPU runs, point at the extra directories (each needs the same
`<GEOM>/raw_counts/` layout):

```bash
EXTRA_QDRIFT_DIRS="/path/to/qdrift_run_2 /path/to/qdrift_run_3" \
  bash 5_qsci_solver/setup_qsci_solver.sh
```

The solver runs on a GPU; override `GPU_PARTITION`, `GPU_GRES`, `GPU_CPUS`,
`GPU_MEM` and `SLURM_EXCLUDE` for your site.

## Dependencies

| Step | Needs |
|---|---|
| 1 PySCF interface | `numpy`, `scipy` |
| 2 embedding | `pyscf`, `h5py`, and **`nbed` with the `qsci` subpackage** (`nbed.qsci.wf_embedding`, `nbed.qsci.ham_builder`) |
| 3 qDRIFT input | `numpy`; the number-preserving path additionally needs `ferrmion` and `symmer` |
| 4 qDRIFT | `cudaq` and access to a QPU |
| 5 QSCI solver | `numpy`, `scipy`, `numba`, `pandas`, and `cupy` with a CUDA GPU |

The `qsci` subpackage is **not** in the public `nbed` release on PyPI. It lives on
the `n-qsci` branch:

```bash
pip install pyscf h5py
pip install "git+https://github.com/UCL-CCS/nbed@n-qsci"
```

Record the commit used in the data-availability statement — the branch may move.

## Downloading the inputs

The structures and the QM/MM partition are archived on Zenodo (see
`2_reaction_path/DATA.md`). To run the notebook you need:

| Mode | Files |
|---|---|
| **Mode 1 — reload** | a QM-region `.xyz`, a link-hydrogen `.xyz`, and an MM point-charge field, placed in `multiscale_embedding_qdrift_notebook_data/provided/` |
| **Mode 2 — build** | each stationary point's `.gro` **plus** its `reopt_cp2k.pdb` / `pes_cp2k.pdb` and the CP2K input in the same directory, and `topol.top` + `toppar/*.itp` under `1_molecular_structure/geometry_selection_run/build/` |

Two filename requirements, both checked by the extraction:

- the CP2K **PDB** must sit next to its `.gro`, named `reopt_cp2k.pdb` or `pes_cp2k.pdb`
- the CP2K **input** must sit in the same directory, named `pes_cp2k.inp` or
  `cp2k_opt.inp` (checked in that order) — a folder-level `cp2k_b3lyp.inp` is not found

The PDB is written in a frame translated from the `.gro` (~239 Å for the archived
geometries), so the extraction shifts QM, MM and link-H coordinates onto the `.gro`
frame and aborts if the two files are not the same structure.

### Verified against real data

The build path has been run end-to-end on a full 1.17 M-atom system
(`E_free_b3lyp`): 163 QM atoms and 9 QM/MM boundary bonds detected, matching the
CP2K `&LINK` sections exactly; link hydrogens placed at ALPHA = 1.38; frame shift
recovered as a pure translation (max per-atom deviation 0.02 Å); 5 168 MM charges
retained in surface mode with full QM coverage (1.68–3.97 Å). The resulting
interface builds a PySCF QM/MM object (172 atoms, 1 598 AOs at def2-svp) with the
MM charges correctly coupled into `Hcore`.

## Inputs

`2_reaction_path` provides the reoptimized geometries and their CP2K PDBs;
`1_molecular_structure/geometry_selection_run/build/` provides the topology
(`topol.top` and `toppar/`). Both are large, gitignored files — pull them from
Zenodo or regenerate the earlier stages first.
