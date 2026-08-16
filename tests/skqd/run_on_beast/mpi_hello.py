"""
Minimal mpi4py sanity check -- no cudaq/cupy/NCCL involved.

Confirms that MPI processes can actually start across nodes, exchange a
barrier, and broadcast a Python object (the same primitive
distributed_postprocessing.py uses to hand out the NCCL unique id).

Usage (matching the mpirun invocation already being used for the SKQD
scripts):
    mpirun -np 2 --hostfile hostfile python mpi_hello.py
"""

import socket
import sys
import time

from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
hostname = socket.gethostname()

print(f"[rank {rank}/{size}] alive on {hostname}", flush=True)
sys.stdout.flush()

t0 = time.perf_counter()
comm.Barrier()
barrier_time = time.perf_counter() - t0
print(f"[rank {rank}/{size}] passed Barrier() in {barrier_time:.3f}s", flush=True)

payload = {"from_rank": rank, "hostname": hostname} if rank == 0 else None
payload = comm.bcast(payload, root=0)
print(f"[rank {rank}/{size}] received bcast: {payload}", flush=True)

comm.Barrier()
if rank == 0:
    print(f"\nAll {size} ranks completed Barrier + bcast successfully -- MPI is working.")
