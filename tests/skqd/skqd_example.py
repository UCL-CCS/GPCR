"""
Sample-Based Krylov Quantum Diagonalization (SKQD) - single GPU example.

Direct .py port of the CUDA-Q SKQD tutorial notebook:
https://nvidia.github.io/cuda-quantum/latest/applications/python/skqd.html

Demonstrates SKQD on a 1D Heisenberg spin chain:
  1. Quantum phase: generate Krylov states U^k|psi_0> via Trotterized time
     evolution and sample each state in the computational basis.
  2. Classical phase: project the Hamiltonian onto the sampled subspace and
     diagonalize it two ways -- an explicit GPU CSR sparse matrix
     (cupyx.scipy.sparse.linalg.eigsh) and a matrix-free Lanczos iteration
     (distributed_eigsh, running with size=1 on a single GPU here).

With --save_only, only the quantum sampling phase runs and the resulting
basis states / Hamiltonian data are pickled to --data_pickle. That file is
the input for distributed_postprocessing.py, which runs the matrix-free
Lanczos solver across multiple GPUs/nodes (see run_2nodes.sh, run_4nodes.sh,
run_8nodes.sh).

Usage:
    # Full local demo (quantum sampling + both classical solvers):
    python skqd_example.py

    # Only run the quantum phase and save data for a multi-node run:
    python skqd_example.py --num_spins 22 --max_k 12 --save_only \\
        --data_pickle skqd_data.pkl
"""

import argparse
import pickle
import time

import matplotlib
matplotlib.use("Agg")

import cudaq
import numpy as np
import cupy as cp

from skqd_src.pre_and_postprocessing import (
    create_heisenberg_hamiltonian,
    extract_coeffs_and_paulis,
    calculate_cumulative_results,
    get_basis_states_as_array,
    vectorized_projected_hamiltonian,
    prepare_hamiltonian_data,
    distributed_eigsh,
    plot_skqd_convergence,
)

from cupyx.scipy.sparse import csr_matrix as cp_csr_matrix
from cupyx.scipy.sparse.linalg import eigsh as cp_eigsh

parser = argparse.ArgumentParser(description="SKQD single-GPU example")
parser.add_argument("--num_spins", type=int, default=22,
                     help="Number of spins in the Heisenberg chain (max 62)")
parser.add_argument("--shots", type=int, default=100_000,
                     help="Number of measurement shots per Krylov state")
parser.add_argument("--max_k", type=int, default=12,
                     help="Number of Krylov powers U^0 .. U^(max_k-1)")
parser.add_argument("--num_trotter_steps", type=int, default=8,
                     help="Trotter steps per application of U")
parser.add_argument("--total_time_evolution", type=float, default=np.pi,
                     help="Total evolution time T for U = exp(-iHT)")
parser.add_argument("--Jx", type=float, default=1.0)
parser.add_argument("--Jy", type=float, default=1.0)
parser.add_argument("--Jz", type=float, default=1.0)
parser.add_argument("--exact_ground_state_energy", type=float, default=None,
                     help="Reference energy for the convergence plot, if "
                          "known (e.g. -38.272304 for the 22-spin default)")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--tile_size", type=int, default=32)
parser.add_argument("--data_pickle", default="skqd_data.pkl",
                     help="Path to save the final Krylov subspace data, for "
                          "use by distributed_postprocessing.py")
parser.add_argument("--save_only", action="store_true",
                     help="Only run quantum sampling and save --data_pickle; "
                          "skip the single-GPU classical solver comparison")
parser.add_argument("--plot_output", default="skqd_convergence.png",
                     help="Path to save the convergence plot (skipped with "
                          "--save_only)")
args = parser.parse_args()

if args.num_spins >= 63:
    raise ValueError(
        f"Vectorized postprocessing supports max 62 qubits due to int64 "
        f"packing. Requested: {args.num_spins}")

if cudaq.num_available_gpus() > 0 and cudaq.has_target("nvidia"):
    cudaq.set_target("nvidia")
else:
    cudaq.set_target("qpp-cpu")

cudaq.set_random_seed(args.seed)
np.random.seed(args.seed + 1)
cp.random.seed(args.seed + 2)

print("=" * 60)
print("  SKQD Example (single GPU)")
print("=" * 60)
print(f"  cudaq target:      {cudaq.get_target().name}")
print(f"  cudaq version:     {cudaq.__version__}")
print(f"  num_spins:         {args.num_spins}")
print(f"  shots:             {args.shots}")
print(f"  max_k:             {args.max_k}")
print(f"  trotter_steps:     {args.num_trotter_steps}")
print(f"  total_time:        {args.total_time_evolution}")
print(f"  save_only:         {args.save_only}")
print("=" * 60)

dt = args.total_time_evolution / args.num_trotter_steps

# ---- Problem setup: Heisenberg spin chain ----
H = create_heisenberg_hamiltonian(args.num_spins, args.Jx, args.Jy, args.Jz)
hamiltonian_coefficients, pauli_words = extract_coeffs_and_paulis(H)
hamiltonian_coefficients_numpy = np.array(hamiltonian_coefficients)


@cudaq.kernel
def quantum_krylov_evolution_circuit(num_qubits: int, krylov_power: int,
                                      trotter_steps: int, dt: float,
                                      H_pauli_words: list[cudaq.pauli_word],
                                      H_coeffs: list[float]):
    qubits = cudaq.qvector(num_qubits)

    # Prepare Neel state as reference |010101...>
    for qubit_index in range(num_qubits):
        if qubit_index % 2 == 0:
            x(qubits[qubit_index])

    for _ in range(krylov_power):  # applies U^k where U = exp(-iHT)
        for _ in range(trotter_steps):  # applies exp(-iHT)
            for i in range(len(H_coeffs)):  # applies exp(-iH_i*dt)
                exp_pauli(-1 * H_coeffs[i] * dt, qubits, H_pauli_words[i])

    mz(qubits)


# ---- Quantum phase: sample each Krylov state ----
t_sample_start = time.perf_counter()
all_measurement_results = []
for krylov_power in range(args.max_k):
    print(f"  Generating Krylov state U^{krylov_power} ...")
    sampling_result = cudaq.sample(quantum_krylov_evolution_circuit,
                                    args.num_spins, krylov_power,
                                    args.num_trotter_steps, dt, pauli_words,
                                    hamiltonian_coefficients,
                                    shots_count=args.shots)
    all_measurement_results.append(dict(sampling_result.items()))
t_sample = time.perf_counter() - t_sample_start

cumulative_results = calculate_cumulative_results(all_measurement_results)
print(f"  Sampling time: {t_sample:.3f} s")

# ---- Save final Krylov subspace for the multi-node solver ----
final_subspace_results = cumulative_results[args.max_k - 1]
final_basis_states = get_basis_states_as_array(final_subspace_results,
                                                args.num_spins)

with open(args.data_pickle, "wb") as f:
    pickle.dump(
        {
            "basis_states": final_basis_states,
            "pauli_words": pauli_words,
            "hamiltonian_coefficients": hamiltonian_coefficients_numpy,
        }, f)
print(f"  Saved Krylov subspace data (k={args.max_k - 1}, "
      f"dim={final_basis_states.shape[0]}) to: {args.data_pickle}")

if args.save_only:
    print("=" * 60)
    print("  --save_only set: skipping classical solver comparison.")
    print("=" * 60)
    raise SystemExit(0)

# ---- Classical post-processing: two solver approaches ----

# Approach 1: GPU-vectorized CSR sparse matrix + cupyx eigsh
csr_energies = []
for k in range(1, args.max_k):
    cumulative_subspace_results = cumulative_results[k]
    basis_states = get_basis_states_as_array(cumulative_subspace_results,
                                              args.num_spins)
    subspace_dimension = len(cumulative_subspace_results)

    v0_np = np.random.random((subspace_dimension,)).astype(np.float64)
    v0_np = v0_np / np.linalg.norm(v0_np)
    v0 = cp.asarray(v0_np, dtype=cp.complex128)

    matrix_rows, matrix_cols, matrix_elements = vectorized_projected_hamiltonian(
        basis_states, pauli_words, hamiltonian_coefficients_numpy, True)

    projected_hamiltonian = cp_csr_matrix(
        (matrix_elements, (matrix_rows, matrix_cols)),
        shape=(subspace_dimension, subspace_dimension))

    eigenvalue = cp_eigsh(projected_hamiltonian, return_eigenvectors=False,
                          k=1, which="SA", v0=v0)
    csr_energies.append(np.min(eigenvalue).item())
    print(f"  [CSR eigsh]        k={k:2d}  dim={subspace_dimension:8d}  "
          f"E={csr_energies[-1]:.8f}")

# Approach 2: matrix-free Lanczos via distributed_eigsh (size=1)
lo_energies = []
for k in range(1, args.max_k):
    cumulative_subspace_results = cumulative_results[k]
    basis_states = get_basis_states_as_array(cumulative_subspace_results,
                                              args.num_spins)
    subspace_dimension = len(cumulative_subspace_results)

    v0_np = np.random.random((subspace_dimension,)).astype(np.float64)
    v0_np = v0_np / np.linalg.norm(v0_np)
    v0 = cp.asarray(v0_np, dtype=cp.complex128)

    ham_data = prepare_hamiltonian_data(basis_states, pauli_words,
                                        hamiltonian_coefficients_numpy)
    cp.get_default_memory_pool().free_all_blocks()
    ncv = min(20, subspace_dimension - 1)

    eigenvalues, = distributed_eigsh(ham_data, rank=0, size=1,
                                     nccl_comm_obj=None, k=1, which="SA",
                                     ncv=ncv, v0_full=v0,
                                     tile_size=args.tile_size,
                                     return_eigenvectors=False)
    eigenvalue_real = float(cp.asnumpy(eigenvalues[0]).real)
    lo_energies.append(eigenvalue_real)
    print(f"  [Matrix-free Lanczos] k={k:2d}  dim={subspace_dimension:8d}  "
          f"E={eigenvalue_real:.8f}")

# ---- Results ----
print("=" * 60)
print("  RESULTS")
print("=" * 60)
max_diff = max(abs(a - b) for a, b in zip(csr_energies, lo_energies))
print(f"  Max CSR vs Lanczos difference: {max_diff:.2e}")
if args.exact_ground_state_energy is not None:
    final_error = abs(lo_energies[-1] - args.exact_ground_state_energy)
    print(f"  Exact ground state energy:     "
          f"{args.exact_ground_state_energy:.6f}")
    print(f"  Final SKQD energy (k={args.max_k - 1}):        "
          f"{lo_energies[-1]:.6f}")
    print(f"  Final error:                    {final_error:.2e}")

plot_skqd_convergence(csr_energies, lo_energies, range(1, args.max_k),
                      args.exact_ground_state_energy
                      if args.exact_ground_state_energy is not None else
                      lo_energies[-1])
import matplotlib.pyplot as plt
plt.savefig(args.plot_output, dpi=150)
print(f"  Saved convergence plot to:      {args.plot_output}")
print("=" * 60)
