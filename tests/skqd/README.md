# SKQD example (BayernKI, multi-node)

Sample-Based Krylov Quantum Diagonalization (SKQD), following the CUDA-Q
tutorial:
https://nvidia.github.io/cuda-quantum/latest/applications/python/skqd.html

The problem (22-qubit 1D Heisenberg spin chain) is small on purpose --
this is the reference example from the docs, not a scale-up benchmark.
For the actual scaling study (GPCR active-site Hamiltonian, up to 100M+
basis states), see [../scale_skqd_bayernki](../scale_skqd_bayernki).

## Files

- `skqd_src/pre_and_postprocessing.py` -- official CUDA-Q helper module
  (Hamiltonian construction, GPU hash table, row-partitioned matvec kernel,
  `distributed_eigsh`), copied verbatim from the `cuda-quantum` repo.
- `skqd_example.py` -- single-GPU script version of the tutorial notebook:
  runs the quantum sampling phase, then both classical solvers (CSR eigsh
  and matrix-free Lanczos), and saves a convergence plot. Also always
  pickles the final Krylov subspace (`--data_pickle`, default
  `skqd_data.pkl`) so it can be reused by the distributed solver.
  Pass `--save_only` to skip the classical solvers and just produce the
  pickle (useful before a multi-node run).
- `distributed_postprocessing.py` -- the MPI/multi-GPU matrix-free Lanczos
  solver from the tutorial's "Running the Distributed Solver" section.
  Loads the pickle from `skqd_example.py` and runs `distributed_eigsh`
  across all MPI ranks (one GPU per rank), using NCCL for communication.
- `run_2nodes.sh`, `run_4nodes.sh`, `run_8nodes.sh` -- SLURM batch scripts
  for BayernKI (`lrz-hgx-h100-94x4`, 4 GPUs/node), following the pattern
  from `../scale_skqd_bayernki/test_job120gpus.sh`.

## Workflow

1. **Generate the Krylov subspace data** (single GPU, cheap). Either
   interactively/in a small job:

   ```bash
   python skqd_example.py --save_only --data_pickle skqd_data.pkl
   ```

   or run the full local demo (also produces `skqd_data.pkl` plus a
   convergence plot comparing CSR eigsh vs. matrix-free Lanczos on one
   GPU):

   ```bash
   python skqd_example.py --exact_ground_state_energy -38.272304
   ```

2. **Submit the distributed run** on 2, 4, or 8 nodes (8/16/32 GPUs):

   ```bash
   sbatch run_2nodes.sh
   sbatch run_4nodes.sh
   sbatch run_8nodes.sh
   ```

   Each script checks that `skqd_data.pkl` exists, then runs
   `distributed_postprocessing.py` under `srun --mpi=pmi2` inside the
   container, appending timing/energy results to
   `skqd_scaling_results.csv`.

   The default 22-spin problem yields a modest subspace dimension, so it
   mainly validates correctness/communication at each node count rather
   than showing dramatic scaling. To stress-test more GPUs, increase
   `--max_k` and/or `--num_spins` in step 1 to grow the subspace before
   submitting.

## Container / cudaq version

The last working setup used `$HOME/nvidia+pytorch+24.12-py3-skqd.sqsh`,
which bundles **cudaq 0.13**. The current docs (and this example) target
**cudaq 0.14**; cudaq 0.15 should also work with the same code.

BayernKI runs containers via `enroot`/`pyxis` (`--container-image=<sqsh>`
in `srun`), so upgrading means building a new `.sqsh` with the newer
`cudaq` release -- the old image is not modified in place.

### Launching an interactive job to build the image

`enroot create`/`start`/`export` need to run on a compute node (they need
a GPU + the container runtime), so grab an interactive allocation
([LRZ docs](https://doku.lrz.de/5-1-slurm-interactive-jobs-1898974515.html)).
**`enroot import` is the exception** -- it fetches the image from
`nvcr.io` over the internet, and BayernKI compute nodes are typically
firewalled from outbound internet access. Run `import` on the *login*
node, and only `create`/`start`/`export` on the compute node.

Do this inside `tmux` -- the H100 partition can queue, and if the SSH
session drops while `salloc` is waiting (or while the build is running),
the session and the allocation survive and you just reattach:

```bash
tmux new -s skqd-build     # on the login node
# reattach later from a fresh login with: tmux attach -t skqd-build
```

Split the session into two panes/windows: one stays on the login node,
the other goes into the compute-node allocation.

```bash
# -- login-node pane --

# 1. Allocate resources (1 GPU is enough just to build/test the image;
#    match the partition used by the run_*.sh scripts). This blocks until
#    granted -- that's fine, it's running inside tmux:
salloc -p lrz-hgx-h100-94x4 --gres=gpu:1 --time=02:00:00
```

While that's pending, check its expected start time from a *different*
login-node pane (`salloc` occupies the one it's running in):

```bash
squeue -u $USER --start      # "START_TIME" column, once SLURM can predict it
scontrol show job <jobid>    # look for the StartTime= field
```

Once granted, `salloc`'s pane is now a shell on the compute node itself
(no separate `srun --pty bash` needed) -- that's your **compute-node
pane** for `create`/`start`/`export` below. Keep a *third*, plain
login-node pane open alongside it for `enroot import`.

When done, release the allocation from the compute-node pane:

```bash
exit    # ends the salloc allocation (or `scancel <jobid>` from elsewhere)
```

Keep this interactive job's walltime short and cancel it as soon as the
image is built/tested -- it's occupying a full GPU allocation while idle.

### Picking an image tag

NVIDIA publishes official CUDA-Q images directly on NGC, prebuilt per
cudaq version *and* per host CUDA/driver stack --
`nvcr.io/nvidia/quantum/cuda-quantum:<cuXX>-<cudaq-version>`. Since the
node's driver supports CUDA 13, use a `cu13-*` tag. Confirmed tags as of
this writing (check the
[NGC tag list](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/quantum/containers/cuda-quantum/tags)
for anything newer):

| cudaq version | cu13 tag        | cu12 tag (older driver) |
|----------------|-----------------|--------------------------|
| 0.13.0         | `cu13-0.13.0`   | `cu12-0.13.0`            |
| 0.14.0 / 0.14.2| `cu13-0.14.0` / `cu13-0.14.2` | `cu12-0.14.0` / `cu12-0.14.2` |
| 0.15.0 / 0.15.1| `cu13-0.15.0` / `cu13-0.15.1` | `cu12-0.15.0` / `cu12-0.15.1` |

These images already ship cudaq itself (no `pip install cudaq` needed) --
you're only adding the extra Python packages the SKQD scripts use on top
(`cupy`, `mpi4py`, `nvtx`, `pynvml`).

### Building the new image

Pick the tag from the table above and set it as `TAG` **in every pane
separately** -- the import (login-node pane) and the create/start/export
(compute-node pane) are two different shells, and shell variables don't
carry over between them. Setting `TAG=` and running the command that uses
it back-to-back in the *same* shell avoids the earlier mistake of an
unset `$TAG` silently expanding to nothing (e.g. `nvidia+cuda-quantum-.sqsh`).
Always use an **absolute path** (`$HOME/...`) too, not a bare relative
filename, since it needs to resolve to the same file from both panes --
`$HOME` is on the shared DSS filesystem so it's visible from both.

```bash
# -- login-node pane --
TAG=cu13-0.15.1   # <-- set this once per pane, then don't switch panes
                  #     without re-setting it there too

# 1. Pull the official CUDA-Q image straight from NGC (needs internet --
#    this is why it runs on the login node, not the compute allocation).
#    Public NGC pulls may still be rate-limited anonymously -- if
#    `enroot import` fails with an auth error, put your NGC API key in
#    ~/.config/enroot/.credentials as:
#      machine nvcr.io login $oauthtoken password <NGC_API_KEY>
enroot import -o "$HOME/nvidia+cuda-quantum-${TAG}.sqsh" \
    "docker://nvcr.io#nvidia/quantum/cuda-quantum:${TAG}"

# sanity check it actually landed, with the tag in the name, before
# switching panes:
ls -la "$HOME/nvidia+cuda-quantum-${TAG}.sqsh"
```

```bash
# -- compute-node pane (the shell salloc gave you) --
TAG=cu13-0.15.1   # <-- must match the tag used for import above

# 2. Create + start a writable container from the imported image, then
#    add the SKQD script dependencies:
enroot create --name "skqd-build-${TAG}" "$HOME/nvidia+cuda-quantum-${TAG}.sqsh"
enroot start --root --rw "skqd-build-${TAG}" \
    pip install --upgrade cupy-cuda13x mpi4py nvtx pynvml
# (use cupy-cuda12x instead if you picked a cu12-* tag)
#
# Note: pass the command directly (as above), not wrapped in `bash -c "..."`
# -- on this image, invoking bash explicitly as the container command fails
# with "cannot execute binary file"; running the target command directly
# goes through the image's own entrypoint instead and works fine.

# 3. Export the customized container back to a .sqsh image:
enroot export --output "$HOME/nvidia+cuda-quantum-skqd-${TAG}.sqsh" "skqd-build-${TAG}"
enroot remove "skqd-build-${TAG}"
```

Before running either block, echo `$TAG` to confirm it's actually set in
*that* shell (`echo "$TAG"`) -- cheap insurance against the same mistake.

Then point `CONT=` in `run_2nodes.sh` / `run_4nodes.sh` / `run_8nodes.sh`
at the new `.sqsh` file. Verify the version and NCCL/MPI wiring still work
with a 1-node smoke test (e.g. `python skqd_example.py --save_only`
inside the new container, then a 1-node `distributed_postprocessing.py`
run) before scaling out to multiple nodes.

Exact base image tags and any BayernKI-specific enroot flags should be
confirmed against current BayernKI documentation/support, since they
aren't recorded elsewhere in this repo.

### If you also need PyTorch

The official `cuda-quantum` image above does **not** ship PyTorch --
confirmed by `pip list` inside it, no `torch` entry. If your workflow
needs torch+CUDA alongside cudaq (e.g. for other GPCR/ML pieces sharing
this environment), build the other direction instead: start from an
NVIDIA PyTorch NGC base (which already has a CUDA-13 torch build NVIDIA
tuned for that exact container), and add cudaq via `pip` on top. This
mirrors the original working setup
(`nvidia+pytorch+24.12-py3-skqd.sqsh`), just updated to a CUDA-13 base.

Recent `cudaq` releases (0.13+) are a **unified PyPI wheel** supporting
both CUDA 12.x and 13.x automatically -- there's no separate `cudaq-cu13`
package to match against the base image, unlike `cupy`, which still needs
the right `-cuXX` suffix.

`nvcr.io/nvidia/pytorch:25.12-py3` is confirmed on CUDA 13.1.0 / PyTorch
2.10.0 / Python 3.12 (check the
[PyTorch container release notes](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/index.html)
for anything newer -- later monthly tags such as `26.01-py3` onward
should also be CUDA 13).

```bash
# -- login-node pane --
enroot import -o "$HOME/nvidia+pytorch+25.12-py3.sqsh" \
    docker://nvcr.io#nvidia/pytorch:25.12-py3
ls -la "$HOME/nvidia+pytorch+25.12-py3.sqsh"
```

Set `CUDAQ_VERSION` to whichever release you need (0.13.0, 0.14.0,
0.14.2, 0.15.0, 0.15.1, ...) and build one image per version -- the
container name and output `.sqsh` are both suffixed with it, so multiple
versions can coexist side by side without colliding:

```bash
# -- compute-node pane (the shell salloc gave you) --
CUDAQ_VERSION=0.14.2   # <-- pick the cudaq version for this build

enroot create --name "skqd-build-torch-${CUDAQ_VERSION}" \
    "$HOME/nvidia+pytorch+25.12-py3.sqsh"
enroot start --root --rw "skqd-build-torch-${CUDAQ_VERSION}" \
    pip install --upgrade "cudaq==${CUDAQ_VERSION}" cupy-cuda13x mpi4py nvtx pynvml
# (torch itself is already in this base image -- don't reinstall it)

enroot export \
    --output "$HOME/nvidia+pytorch+skqd-cudaq${CUDAQ_VERSION}.sqsh" \
    "skqd-build-torch-${CUDAQ_VERSION}"
enroot remove "skqd-build-torch-${CUDAQ_VERSION}"
```

The `import` step above (pulling the plain PyTorch base) only needs to
happen once -- reuse the same `nvidia+pytorch+25.12-py3.sqsh` for every
`CUDAQ_VERSION` you build from it.

Verify both stacks work before exporting (still using the same
`CUDAQ_VERSION` set above):

```bash
enroot start --root --rw "skqd-build-torch-${CUDAQ_VERSION}" \
    python3 -c "import torch, cudaq; print(torch.__version__, torch.cuda.is_available(), cudaq.__version__)"
```