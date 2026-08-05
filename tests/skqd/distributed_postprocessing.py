"""
SKQD - Multi-GPU / multi-node classical post-processing.

Direct .py port of the "Running the Distributed Solver" cell from the
CUDA-Q SKQD tutorial:
https://nvidia.github.io/cuda-quantum/latest/applications/python/skqd.html

Loads the Krylov subspace data produced by skqd_example.py (or
skqd_example.py --save_only) and diagonalizes the projected Hamiltonian
with the matrix-free Lanczos solver (distributed_eigsh), spread across
all MPI ranks. Each rank owns one GPU and a row-partition of the
Hamiltonian/Lanczos vectors; NCCL AllGather/AllReduce keep every rank in
lockstep.

Usage:
    mpirun -np 8 --bind-to none --allow-run-as-root \\
        python distributed_postprocessing.py --data skqd_data.pkl

    # or, under SLURM (see run_2nodes.sh / run_4nodes.sh / run_8nodes.sh):
    srun --ntasks=8 --mpi=pmi2 python distributed_postprocessing.py \\
        --data skqd_data.pkl --tile_size 32 --output_csv results.csv
"""

import argparse
import os
import pickle
import time
from datetime import datetime

import numpy as np
import cupy as cp

from skqd_src.pre_and_postprocessing import (
    prepare_hamiltonian_data,
    distributed_eigsh,
)

try:
    from mpi4py import MPI
    _MPI_AVAILABLE = True
except ImportError:
    _MPI_AVAILABLE = False

if _MPI_AVAILABLE:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
else:
    comm = None
    rank = 0
    size = 1

n_devices = cp.cuda.runtime.getDeviceCount()
my_gpu = rank % n_devices
cp.cuda.Device(my_gpu).use()

parser = argparse.ArgumentParser(
    description="SKQD multi-GPU/multi-node matrix-free Lanczos solver")
parser.add_argument("--data", default="skqd_data.pkl",
                     help="Pickle file produced by skqd_example.py, "
                          "containing basis_states, pauli_words, "
                          "hamiltonian_coefficients")
parser.add_argument("--tile_size", type=int, default=32,
                     help="Number of Pauli terms per kernel tile")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output_csv", default="skqd_scaling_results.csv",
                     help="Path to append per-run scaling results (rank 0)")
args = parser.parse_args()

t_wall_start = time.perf_counter()

with open(args.data, "rb") as f:
    data = pickle.load(f)
basis_states = data["basis_states"]
pauli_words = data["pauli_words"]
hamiltonian_coefficients_numpy = data["hamiltonian_coefficients"]

subspace_dimension = basis_states.shape[0]
n_terms = len(pauli_words)

if rank == 0:
    print("=" * 60)
    print("  SKQD Distributed Post-Processing (matrix-free Lanczos)")
    print("=" * 60)
    print(f"  Data file:          {args.data}")
    print(f"  Subspace dimension: {subspace_dimension}")
    print(f"  n_pauli_terms:      {n_terms}")
    print(f"  GPUs (MPI ranks):   {size}")
    print(f"  Tile size:          {args.tile_size}")
    print("=" * 60)

if comm is not None:
    comm.Barrier()

t_setup_start = time.perf_counter()
ham_data = prepare_hamiltonian_data(basis_states, pauli_words,
                                    hamiltonian_coefficients_numpy)
cp.cuda.Device(my_gpu).synchronize()
t_setup = time.perf_counter() - t_setup_start

nccl_comm_obj = None
if size > 1:
    from cupy.cuda import nccl
    if rank == 0:
        nccl_id = nccl.get_unique_id()
    else:
        nccl_id = None
    nccl_id = comm.bcast(nccl_id, root=0)
    nccl_comm_obj = nccl.NcclCommunicator(size, nccl_id, rank)

if comm is not None:
    comm.Barrier()

np.random.seed(args.seed)
v0_np = np.random.random((subspace_dimension,)).astype(np.float64)
v0_np = v0_np / np.linalg.norm(v0_np)
v0 = cp.asarray(v0_np, dtype=cp.complex128)

cp.get_default_memory_pool().free_all_blocks()
ncv = min(20, subspace_dimension - 1)

t_solve_start = time.perf_counter()
eigenvalues, = distributed_eigsh(ham_data, rank, size, nccl_comm_obj, k=1,
                                 which="SA", ncv=ncv, v0_full=v0,
                                 tile_size=args.tile_size,
                                 return_eigenvectors=False)
eigenvalue = eigenvalues[0]
cp.cuda.Device(my_gpu).synchronize()
t_solve = time.perf_counter() - t_solve_start

eigenvalue_real = float(cp.asnumpy(eigenvalue).real)
t_wall = time.perf_counter() - t_wall_start

if rank == 0:
    print("-" * 60)
    print(f"  Setup time:         {t_setup:.4f} s")
    print(f"  Solve time:         {t_solve:.4f} s")
    print(f"  Total wall time:    {t_wall:.4f} s")
    print(f"  Ground state energy: {eigenvalue_real:.10f}")
    print("=" * 60)

    csv_path = args.output_csv
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a") as csv_f:
        if write_header:
            csv_f.write("timestamp,n_gpus,subspace_dimension,n_terms,"
                        "setup_time_s,solve_time_s,total_wall_time_s,"
                        "eigenvalue\n")
        csv_f.write(
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')},{size},"
            f"{subspace_dimension},{n_terms},{t_setup:.4f},{t_solve:.4f},"
            f"{t_wall:.4f},{eigenvalue_real:.10f}\n")
    print(f"  Results appended to: {csv_path}")

if _MPI_AVAILABLE:
    MPI.Finalize()
