# SKQD on beast (conda, no containers)

BEAST doesn't allow Docker/enroot, so unlike
[../README.md](../README.md) (BayernKI, container-based), this sets up
a plain conda environment instead. Assumptions based on what's known
about beast so far -- adjust module names to match what's actually
available:

- SLURM scheduler, but only needed for the actual multi-node jobs --
  interactive work (env setup, single-GPU checks) happens by SSHing
  directly to a compute node, no `salloc`/`srun --pty` required. Once
  something is confirmed working, package it into a batch script and
  `sbatch` it for the longer-running multi-node checks.
- NVIDIA GPUs, CUDA 12.x driver.
- Compute nodes have outbound internet access, so the env can be built
  directly there (no login-node/compute-node split needed here, unlike
  the enroot image builds on BayernKI).
- CUDA compilers come from the `nvhpc` module
  (`/opt/nvidia/hpc_sdk/modulefiles`); OpenMPI is **not** a module --
  it's a self-built, CUDA-aware install under `~/openmpi/`, with two
  versions available (`ompi-4.1.4-cuda`, `ompi-5.0.7-cuda`).
- **1 GPU per node** -- so "N GPUs" and "N nodes" are the same number
  here, unlike BayernKI's 4-GPUs/node layout.

If any of these turn out wrong for the actual beast setup, the fix is
localized: swap the `module load`/`OMPI_HOME` lines and/or the `--mpi=`
flag below.

## 1. Environment setup

CUDA compilers via `nvhpc`, and OpenMPI via its install directory rather
than a module -- pick one of the two builds under `~/openmpi/` (defaulting
to the newer `ompi-5.0.7-cuda` here; fall back to `ompi-4.1.4-cuda` if
5.0.7 gives you trouble with SLURM's PMI wireup):

```bash
module use /opt/nvidia/hpc_sdk/modulefiles
module load nvhpc

export OMPI_HOME="$HOME/openmpi/ompi-5.0.7-cuda"
export PATH="${OMPI_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${OMPI_HOME}/lib:${LD_LIBRARY_PATH}"

which mpicc   # sanity check -- should resolve to $OMPI_HOME/bin/mpicc
```

Do this by SSHing directly to a GPU compute node (`ssh <gpu-node>`) --
no `salloc`/`srun --pty` needed for interactive work on beast -- then
create the conda env:

```bash
conda create -n skqd python=3.11 -y
conda activate skqd
```

Install cudaq + cupy first (plain pip, no CUDA-version-suffixed cudaq
package needed -- recent cudaq releases are a unified wheel that works
against both CUDA 12.x and 13.x):

```bash
pip install --upgrade "cudaq==0.15.1" cupy-cuda12x nvtx pynvml matplotlib
```

`mpi4py` needs special care: build it against the `mpicc` from
`$OMPI_HOME` set above, rather than pulling in a prebuilt wheel bundling
its own (different, non-CUDA-aware) MPI. A wheel with the wrong/bundled
MPI will import fine but silently fail or hang across nodes at run time:

```bash
MPICC="${OMPI_HOME}/bin/mpicc" pip install --no-cache-dir --no-binary mpi4py mpi4py
```

Verify the whole stack:

```bash
python3 -c "
import cudaq, cupy, mpi4py
print('cudaq   :', cudaq.__version__)
print('cupy    :', cupy.__version__)
print('mpi4py  :', mpi4py.__version__)
print('GPUs    :', cudaq.num_available_gpus())
"
```

## 2. Single-GPU sanity check (1 node, 1 GPU)

Get the quantum sampling + both classical solvers running on one GPU
before trying anything distributed. From
[../skqd_example.py](../skqd_example.py):

SSH to a GPU compute node directly (same as the env setup above -- no
`salloc`/`srun --pty` needed):

```bash
ssh <gpu-node>

module use /opt/nvidia/hpc_sdk/modulefiles
module load nvhpc
export OMPI_HOME="$HOME/openmpi/ompi-5.0.7-cuda"
export PATH="${OMPI_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${OMPI_HOME}/lib:${LD_LIBRARY_PATH}"

conda activate skqd
cd /path/to/GPCR/tests/skqd

python skqd_example.py --exact_ground_state_energy -38.272304
```

This should print per-k energies converging toward `-38.272304` and
leave `skqd_data.pkl` + `skqd_convergence.png` behind. If you just want
the data file (skip the CSR/Lanczos comparison) for the multi-node
checks below:

```bash
python skqd_example.py --save_only --data_pickle skqd_data.pkl
```

## 3. Multi-node checks: 1, 2, 4 nodes (1 GPU each)

[../distributed_postprocessing.py](../distributed_postprocessing.py)
loads that same `skqd_data.pkl` and runs the matrix-free Lanczos solver
across all MPI ranks -- one rank per node here, since each node has a
single GPU. Submit these as batch jobs rather than interactively, since
they need `srun` to launch across allocated nodes.

`run_1node.sbatch`:

```bash
#!/bin/bash
#SBATCH --partition=<gpu_partition>
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --job-name=skqd-1n1g
#SBATCH --output=logs/skqd-1n1g-%j.out
#SBATCH --error=logs/skqd-1n1g-%j.err

module use /opt/nvidia/hpc_sdk/modulefiles
module load nvhpc
export OMPI_HOME="$HOME/openmpi/ompi-5.0.7-cuda"
export PATH="${OMPI_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${OMPI_HOME}/lib:${LD_LIBRARY_PATH}"

conda activate skqd

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${SCRIPT_DIR}/logs"

srun --ntasks=1 --mpi=pmix python "${SCRIPT_DIR}/../distributed_postprocessing.py" \
    --data "${SCRIPT_DIR}/../skqd_data.pkl" --tile_size 32 \
    --output_csv "${SCRIPT_DIR}/../skqd_scaling_results.csv"
```

For 2 and 4 nodes, copy this to `run_2nodes.sbatch` / `run_4nodes.sbatch`
and change only `--nodes=`, `--ntasks=` (must match `--nodes`, since it's
1 GPU/task/node here) and the job name/log paths:

```bash
#SBATCH --nodes=2   # and 4 for the 4-node version
...
srun --ntasks=2 --mpi=pmix python ...   # --ntasks=4 for the 4-node version
```

Submit and watch:

```bash
sbatch run_1node.sbatch
sbatch run_2nodes.sbatch
sbatch run_4nodes.sbatch
squeue -u $USER
```

Each run appends a row to `skqd_scaling_results.csv` (n_gpus, subspace
dimension, setup/solve/wall time, eigenvalue) -- compare the 1/2/4-node
rows to sanity-check that the distributed solver gives the same
eigenvalue at every node count (it should, up to solver tolerance) and
that solve time is trending the way you'd expect.

## Troubleshooting

- **`srun: unrecognized --mpi option` or job hangs at MPI init**: run
  `srun --mpi=list` to see what PMI plugins are actually available on
  beast and swap `pmix` for whatever's listed (commonly `pmi2` for
  older OpenMPI/SLURM combinations). If `srun --mpi=...` doesn't work
  cleanly at all, fall back to launching with `mpirun` directly inside
  the sbatch script instead of `srun`:
  ```bash
  mpirun -np "${SLURM_NTASKS}" python "${SCRIPT_DIR}/../distributed_postprocessing.py" \
      --data "${SCRIPT_DIR}/../skqd_data.pkl" --tile_size 32
  ```
- **Multi-node NCCL hangs or picks the wrong network interface**: set
  `NCCL_SOCKET_IFNAME` (and `NCCL_IB_HCA` if beast has InfiniBand) to
  the correct interface name for beast's interconnect, e.g.:
  ```bash
  export NCCL_DEBUG=INFO   # first, to see what NCCL is actually doing
  export NCCL_SOCKET_IFNAME=<ib0-or-whatever-beast-uses>
  ```
- **`mpi4py` imports but hangs/fails across nodes**: almost always means
  it built against a different MPI than the one active at run time --
  e.g. built against `ompi-5.0.7-cuda` but `$OMPI_HOME`/`$PATH` pointed
  at `ompi-4.1.4-cuda` (or nothing) when the job actually ran. Re-check
  `which mpicc` and reinstall mpi4py as in step 1, with the exact same
  `OMPI_HOME` exported in both the build shell and the job script.
- **Picking between `ompi-4.1.4-cuda` and `ompi-5.0.7-cuda`**: if one
  doesn't cooperate with SLURM's `srun --mpi=` wireup (see above), try
  the other -- OpenMPI 4 vs 5 differ in their default runtime (ORTE vs
  PRRTE) and PMIx version, which occasionally matters for how cleanly
  they hand off to SLURM. Whichever you settle on, use the *same* one
  consistently for building mpi4py and for every job's `OMPI_HOME`.
