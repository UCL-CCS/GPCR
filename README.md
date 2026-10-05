# qscilib

`pip install git+https://github.com/UCL-CCS/GPCR.git`

- `src/qscilib/circuit.py` — backend-agnostic stochastic circuit compilation (SparSto/qDRIFT
  sampling, frontier-flux biasing, CUDA-Q kernels). See `src/README.md`.
- `src/qscilib/solver.py` — the `SCISolver` interface, a `TemplateSCISolver` skeleton, and the
  `guided_qsci` driver.
- `src/qscilib/dice_backend.py` — optional `DiceSolver` backend (SHCI via Dice) that diagonalises a
  fixed determinant subspace with a single Davidson routine.
- `src/qscilib/expansion.py` — population-biased subspace expansion ([Eq. 8 screening](https://pubs.acs.org/doi/pdf/10.1021/acs.jctc.5c01994?ref=article_openPDF)) built by reweighting matrix elements with the measured qubit populations.
- `notebooks/` — worked examples (Dice subspace solver, guided QSCI, population expansion,
  frontier + expansion vs HCI).
- `scripts/install_dice.sh` — builds the optional Dice dependency.

## Install

```bash
pip install -e .                          # core package (numpy, scipy, symmer, openfermion, pyscf)
pip install -e '.[dice,sampling,notebook]'  # + Dice backend, CUDA-Q sampling, notebook deps
```

Import as a single package:

```python
import qscilib
from qscilib.circuit import FrontierFlux
from qscilib.solver import guided_qsci
from qscilib.dice_backend import DiceSolver
from qscilib.expansion import propose_configurations
```

### Optional dependencies

Both are external (not on PyPI) and only needed for specific features:

- **CUDA-Q (`cudaq`)** — required by the quantum sampling in `qscilib.circuit` (GPU). Installed by
  the `sampling` extra (`pip install -e '.[sampling]'`), or per NVIDIA's instructions.
- **Dice (SHCI)** — required by the `DiceSolver` backend. Build it with:

  ```bash
  ./scripts/install_dice.sh
  ```

  This clones Sandeep Sharma's [Dice](https://github.com/sanshar/Dice) (GPLv3, **not**
  vendored here), builds the `Dice` binary against a conda toolchain (OpenMPI + Boost +
  Eigen), and records its location in `~/.pyscf_conf.py`. Override defaults via env vars,
  e.g. `ENV_NAME=gpcr DICE_DIR=$HOME/opt/Dice ./scripts/install_dice.sh`. The backend then
  finds Dice automatically (via `$DICE_EXE`, `shci_SHCIEXE`, or `Dice` on `$PATH`).

The package imports and runs without either; the relevant backend raises an informative
error only when invoked without its dependency present.

## Quickstart (Dice subspace solver)

```python
from pyscf import gto, scf
from qscilib.dice_backend import DiceSolver

mf = scf.RHF(gto.M(atom="N 0 0 0; N 0 0 1.1", basis="6-31g", verbose=0)).run()
solver = DiceSolver.from_pyscf(mf, ncas=4, nelecas=4)

solver.reset(solver.hartree_fock_configuration()[None, :])   # single Davidson on {HF}
print(solver.energy)                                          # variational energy
# ... feed more determinants (e.g. from quantum sampling) ...
# solver.expand(new_configs); solver.wavefunction()
```

See `notebooks/1-dice-subspace-solver.ipynb` for a full walkthrough (fixed-space energy vs.
exact FCI, subspace convergence, and how it plugs into `guided_qsci`).
