# SKQD on beast (conda, no containers)

BEAST doesn't allow Docker/enroot, so unlike
[../README.md](../README.md) (BayernKI, container-based), this sets up
a plain conda environment instead. Assumptions based on what's known
about beast so far -- adjust to match what's actually available:

- SLURM scheduler, but only needed for the actual multi-node jobs --
  interactive work (env setup, single-GPU checks) happens by SSHing
  directly to a compute node, no `salloc`/`srun --pty` required. Once
  something is confirmed working, package it into a batch script and
  `sbatch` it for the longer-running multi-node checks.
- NVIDIA GPUs, CUDA 12.x driver.
- Compute nodes have outbound internet access, so the env can be built
  directly there (no login-node/compute-node split needed here, unlike
  the enroot image builds on BayernKI).
- **MPI: the conda env's own Intel MPI (`impi_rt`)**, launched via its
  bundled `mpirun` directly -- not the self-built, CUDA-aware OpenMPI
  under `~/openmpi/`. We tried the OpenMPI route first; it hit a
  link-time wall (missing UCX/PMIx/hwloc dependency libraries when
  building `mpi4py` from source against it -- see the Appendix at the
  bottom if that's worth revisiting later). Since this workload doesn't
  actually need CUDA-aware MPI (see note below), the conda-provided
  Intel MPI + its matching `mpi4py` build just works, with no extra
  setup.
- **1 GPU per node** -- so "N GPUs" and "N nodes" are the same number
  here, unlike BayernKI's 4-GPUs/node layout.

**Why CUDA-awareness of MPI doesn't matter here**: in
[../distributed_postprocessing.py](../distributed_postprocessing.py),
`mpi4py` only does light control-plane work -- `Get_rank()`, `Get_size()`,
and one `bcast()` of a small Python object (the NCCL unique id). The
actual GPU-to-GPU data movement goes through NCCL directly
(`cupy.cuda.nccl`), not through MPI. So any working MPI + matching
`mpi4py` build is fine.

## 1. Environment setup

```bash
conda create -n skqd python=3.11 -y
conda activate skqd
```

Install cudaq + cupy (plain pip, no CUDA-version-suffixed cudaq package
needed -- recent cudaq releases are a unified wheel that works against
both CUDA 12.x and 13.x):

```bash
pip install --upgrade "cudaq==0.15.1" cupy-cuda12x nvtx pynvml matplotlib
```

`mpi4py` comes from conda, built against Intel MPI (`impi_rt`) -- this is
intentional here (see above), not a mistake to fix:

```bash
conda install -n skqd mpi4py
```

Verify the whole stack, and confirm `mpi4py` really is on Intel MPI (if
this instead says "Open MPI", something pulled in a different MPI --
double check with `conda list -n skqd | grep -i mpi`):

```bash
python3 -c "
import cudaq, cupy, mpi4py
from mpi4py import MPI
print('cudaq   :', cudaq.__version__)
print('cupy    :', cupy.__version__)
print('mpi4py  :', mpi4py.__version__)
print('MPI     :', MPI.Get_library_version())
print('GPUs    :', cudaq.num_available_gpus())
"
```

Find Intel MPI's own launcher (needed for the multi-node commands
below -- once `skqd` is activated it should just be `mpirun` on `$PATH`,
but confirm it's the conda one, not a stray system one):

```bash
which mpirun   # should resolve into $CONDA_PREFIX/envs/skqd/bin/mpirun
```

## 2. Single-GPU sanity check (1 node, 1 GPU)

Get the quantum sampling + both classical solvers running on one GPU
before trying anything distributed. From
[../skqd_example.py](../skqd_example.py):

```bash
ssh <gpu-node>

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
single GPU.

### Interactively, on a SLURM allocation

This is the proven-working path: request the nodes, then launch with
Intel MPI's `mpirun` directly using SLURM's own node list as the
hostfile -- no container, no OpenMPI, no `srun --mpi=` plugin guessing:

```bash
salloc --nodes=2 --gres=gpu:1 --time=00:30:00   # --nodes=1 or 4 for the other checks
```

From that allocation's shell:

```bash
conda activate skqd
cd /path/to/GPCR/tests/skqd

# Force plain TCP for Intel MPI's control-plane traffic rather than
# letting it auto-pick a NIC per node -- at 4 nodes on beast, nodes
# disagreed on which InfiniBand/verbs interface to use and none of them
# actually worked (see Troubleshooting). Zero real cost here since the
# actual GPU traffic goes through NCCL, not MPI.
export I_MPI_OFI_PROVIDER=tcp
export FI_PROVIDER=tcp

mpirun -np 2 --hostfile <(scontrol show hostnames "$SLURM_JOB_NODELIST") \
    python distributed_postprocessing.py \
    --data skqd_data.pkl --tile_size 32 --output_csv skqd_scaling_results.csv
```

For 1 or 4 nodes, request the matching `--nodes=` in `salloc` and change
`-np` to match (`-np 1`, `-np 4`) -- `scontrol show hostnames` already
expands to the right number of lines for whatever `$SLURM_JOB_NODELIST`
the allocation gave you, so nothing else changes.

### As a batch job

Once the interactive version above is confirmed working at each node
count, wrap it in an `sbatch` script for longer/unattended runs.
`run_2nodes.sbatch` (copy to `run_1node.sbatch`/`run_4nodes.sbatch` and
change `--nodes=`/`-np` for the other node counts):

```bash
#!/bin/bash
#SBATCH --partition=<gpu_partition>
#SBATCH --time=00:30:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --job-name=skqd-2n2g
#SBATCH --output=logs/skqd-2n2g-%j.out
#SBATCH --error=logs/skqd-2n2g-%j.err

conda activate skqd

export I_MPI_OFI_PROVIDER=tcp
export FI_PROVIDER=tcp

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${SCRIPT_DIR}/logs"

mpirun -np 2 --hostfile <(scontrol show hostnames "$SLURM_JOB_NODELIST") \
    python "${SCRIPT_DIR}/../distributed_postprocessing.py" \
    --data "${SCRIPT_DIR}/../skqd_data.pkl" --tile_size 32 \
    --output_csv "${SCRIPT_DIR}/../skqd_scaling_results.csv"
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

- **`RuntimeWarning: suspicious MPI execution environment ... mpi4py was
  built with <the other MPI>` at import, plus every rank independently
  prints `size=1`/rank 0** (each rank silently redoes the *same* full
  computation solo instead of actually splitting the work across ranks --
  easy to miss since the results still look consistent): `mpi4py`'s
  compiled backend doesn't match the `mpirun` launching the job. Since
  we're standardizing on conda's Intel MPI here, this would mean
  something replaced `mpi4py` with a differently-linked build -- check
  `conda list -n skqd | grep -i mpi` and `python3 -c "from mpi4py import
  MPI; print(MPI.Get_library_version())"`, and `conda install -n skqd
  --force-reinstall mpi4py` if it's drifted.
- **Multi-node NCCL hangs or picks the wrong network interface**: set
  `NCCL_SOCKET_IFNAME` (and `NCCL_IB_HCA` if beast has InfiniBand) to
  the correct interface name for beast's interconnect, e.g.:
  ```bash
  export NCCL_DEBUG=INFO   # first, to see what NCCL is actually doing
  export NCCL_SOCKET_IFNAME=<ib0-or-whatever-beast-uses>
  ```
- **`mpirun`/`prterun was unable to launch ... lacked permissions to
  execute`**: you passed the `.py` file path directly to `mpirun` instead
  of `python <script>` -- fix by prefixing the script with `python`
  (`mpirun -np N --hostfile hostfile python script.py ...`).
- **`mpirun` hangs with no output, even for a plain `hostname` test**:
  not an MPI problem -- `mpirun`'s default launcher uses SSH to start
  remote processes. Test `ssh <other-node> hostname` directly from the
  first compute node (not through the login node) to confirm
  passwordless SSH actually works node-to-node.
- **`Abort(...) in internal_Init_thread ... OFI call tsendv failed
  (default nic=eno0: No such file or directory)` on some ranks, `OFI poll
  failed (default nic=ibs785f0: Input/output error)` on others** -- Intel
  MPI's OFI/libfabric layer auto-picked a *different* network interface
  per node, and they don't agree/work. Happened going from 2 to 4 nodes
  on beast (`wolpy02`/`wolpy03` auto-selected consistently; adding two
  more nodes exposed nodes with different NIC availability). Force the
  plain TCP provider instead of per-node auto-selected
  InfiniBand/verbs -- zero real performance cost here since actual GPU
  traffic goes through NCCL, not MPI:
  ```bash
  export I_MPI_OFI_PROVIDER=tcp
  export FI_PROVIDER=tcp
  ```
  If TCP still misbehaves, find a network interface common to all nodes
  (`ip -o link show` on each) and pin it explicitly with
  `export FI_TCP_IFACE=<common-iface-name>`.

## Appendix: self-built CUDA-aware OpenMPI (not currently used)

beast also has a self-built, CUDA-aware OpenMPI under `~/openmpi/`
(`ompi-4.1.4-cuda`, `ompi-5.0.7-cuda`), with CUDA compilers available via
`module use /opt/nvidia/hpc_sdk/modulefiles && module load nvhpc`. This
would matter if a future workload needs genuinely CUDA-aware MPI
(GPU-buffer point-to-point/collectives through MPI itself, rather than
through NCCL as this workload does). Building `mpi4py` from source
against it hit a wall:

```bash
export OMPI_HOME="$HOME/openmpi/ompi-5.0.7-cuda"
export PATH="${OMPI_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${OMPI_HOME}/lib:${LD_LIBRARY_PATH}"
MPICC="${OMPI_HOME}/bin/mpicc" pip install --no-cache-dir --no-binary=mpi4py --force-reinstall mpi4py
```

fails at the link step with dozens of `undefined reference` errors for
UCX (`libucp`/`libucs`/`libucm`/`libuct`), PMIx (`libpmix`), `libhwloc`,
`libevent_core`/`libevent_pthreads`, `libmunge`, and Mellanox's
`libhcoll`/`libocoms` -- all transitive dependencies of this OpenMPI
build's `libmpi.so`. The prebuilt `mpirun`/`prted` binaries run fine
(their own baked-in RPATH, or PRTE's own generated remote-launch command,
finds these), but a *new* build via `mpicc` doesn't have those paths
available to the linker.

PRTE's own generated remote-launch command includes
`LD_LIBRARY_PATH=.../ompi-5.0.7-cuda/lib:/usr/local/lib:...`, which
strongly suggests `/usr/local/lib` is where the missing dependencies
live. Untested next step, if this gets revisited:

```bash
export LD_LIBRARY_PATH="/usr/local/lib:${OMPI_HOME}/lib:${LD_LIBRARY_PATH}"
export LIBRARY_PATH="/usr/local/lib:${OMPI_HOME}/lib:${LIBRARY_PATH}"
ldd "$OMPI_HOME/lib/libmpi.so" | grep "not found"   # should become empty
# then retry the MPICC=... pip install line above
```

If `/usr/local/lib` doesn't fully resolve it, locate the rest with:

```bash
find /usr/local/lib /usr/local/lib64 /opt -maxdepth 4 \
    \( -iname "libucp*" -o -iname "libpmix*" -o -iname "libhwloc*" \
       -o -iname "libevent_core*" -o -iname "libmunge*" -o -iname "libhcoll*" \) \
    2>/dev/null
```

and add whichever directories those resolve to, the same way.
