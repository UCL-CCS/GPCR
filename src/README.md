# qscilib (`src/qscilib`)

Frontier-guided quantum-selected configuration interaction (QSCI).

## Modules

### `circuit.py` — stochastic circuit compilation (backend-agnostic)
The optimal Hamiltonian-sparsification method: short SparSto / qDRIFT
product-formula circuits whose per-term inclusion probabilities are biased toward
the *frontier* of the current selected-CI wavefunction, so each shallow (noisy)
circuit is likely to discover new, strongly coupled determinants.

The Hamiltonian is a `symmer` `PauliwordOp` (duck-typed on `X_block`, `Z_block`,
`coeff_vec`, `n_qubits`).

Key API:
- `pauli_strings`, `pauli_arrays` — turn a `PauliwordOp` into dense Pauli words +
  real coefficients + bit-flip support (`X_block`), dropping identity terms and
  optionally L1-normalising.
- `FrontierFlux` — per-term frontier score `g_l` (cost independent of the number
  of Pauli terms; up to 64 qubits).
- `frontier_bias_pvec`, `allocate_instances` — build the biased proposal and split
  the circuit-instance budget across references.
- `sparsified_sampling`, `get_qdrift_kernel_instance_generator`,
  `build_qdrift_kernel_instance`, `qdrift_n_samples` — SparSto sampling and CUDA-Q
  circuit construction.
- `sample_configurations` — compile + execute + pool one QSCI iteration's circuits.

`cudaq` is imported lazily (only the circuit builders need it); the sampling and
frontier-scoring machinery is pure NumPy.

### `solver.py` — SCI backend interface + driver
- `SCISolver` — abstract backend contract (subspace `reset`/`expand`,
  `wavefunction`, `energy`, `n_configs`, `hartree_fock_configuration`,
  optional `filter_configurations`).
- `TemplateSCISolver` — skeleton showing exactly what a diagonalisation backend
  must implement (the drop-in point).
- `guided_qsci(solver, hamiltonian, ...)` — iterative driver combining sampling
  and solving, pre-configured (`GuidedQSCIConfig`) with the benchmarked-optimal
  calibration (frontier bias `alpha=1`, 3 references, flat `alloc_power=0.5`,
  short-time iterative schedule).

### `dice_backend.py` — Dice (SHCI) solver backend (optional)
- `DiceSolver` — concrete `SCISolver` backed by Dice. Uses Dice as an exact
  diagonaliser over a **fixed** determinant subspace: heat-bath selection is
  disabled (one sweep with a huge `epsilon1`) and PT is off (`nPTiter 0`), so
  each `reset`/`expand` is a single Davidson returning the subspace energy + CI
  vector. Build via `from_pyscf(mf, ncas, nelecas)` or `from_integrals(...)`.
- `find_dice_executable`, `dice_available` — locate the (optional, external) Dice
  binary. Dice is built separately with `scripts/install_dice.sh`; nothing here
  imports Dice at load time.

### `expansion.py` — population-biased subspace expansion
- `propose_configurations` — [Eq. 8 screening](https://pubs.acs.org/doi/pdf/10.1021/acs.jctc.5c01994?ref=article_openPDF) via a singles/doubles expansion on
  qubit population reweighted elements.
- `recover_particle_number` — Hamming-bounded particle-sector recovery guided by
  measured qubit populations.

### `iterative.py` — combined frontier + population-biased loop
Minimal driver extracted from `notebooks/5-frontier-pop-expansion-vs-hci.ipynb`.
Each iteration: frontier-biased SparSto → sector recovery → population-biased
Dice expansion → expand/truncate CI.

## Usage sketch

```python
from symmer.operators import PauliwordOp
from qscilib.solver import SCISolver, guided_qsci, make_progress_printer

ham = PauliwordOp.from_openfermion(qubit_op, n_qubits=2 * nao)  # active-space H

class MySolver(SCISolver):
    ...  # wire in a diagonalisation backend over the selected subspace

# guided_qsci L1-normalises the Hamiltonian internally (normalise=True).
result = guided_qsci(MySolver(ham), ham, callback=make_progress_printer())
print(result.energy, result.n_configs)
```
