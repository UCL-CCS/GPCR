# Dice + CUDA-Q in the same conda env

Notes on installing [Dice](https://github.com/sanshar/Dice) (semistochastic
heat-bath configuration interaction) alongside CUDA-Q in the `cudaq-gpu-env`
conda environment on beast (see [../skqd/run_on_beast](../skqd/run_on_beast)
for how that environment's Intel MPI + `mpi4py` setup was built).

## Should this work?

Yes. Dice's own docs say "we have tested with Intel MPI", and since Dice is
a standalone compiled C++ binary (not a Python extension), it has **no
direct interaction with `mpi4py`** -- none of the backend-mismatch problems
mpi4py hit earlier in this environment apply here. Dice and `mpi4py`/cudaq
just need to consistently use the *same* Intel MPI runtime, which is
straightforward since that's already the working setup in this env.

Two gaps need filling first, though -- `cudaq-gpu-env` currently has enough
to *run* MPI programs, but not enough to *compile* Dice against Intel MPI.

## Gap 1: `impi_rt` is runtime-only -- no compiler wrappers

`conda list -n cudaq-gpu-env | grep -i mpi` shows `impi_rt` / `mpi=impi` /
`mpi4py`, but nothing providing `mpicc`/`mpicxx`. That's expected --
`impi_rt` is deliberately the slim runtime redistribution (`mpirun`,
`libmpi.so`). The compiler wrappers live in a separate conda-forge package:

```bash
conda install -n cudaq-gpu-env impi-devel
conda activate cudaq-gpu-env
which mpicxx mpicc   # should now resolve into $CONDA_PREFIX/bin
```

## Gap 2: conda-forge's `boost` package doesn't build Boost.MPI

Dice's Makefile explicitly links `-lboost_mpi -lboost_serialization`.
Checked the `boost-feedstock` recipe directly -- its built-library list is
extensive but `mpi` isn't in it, so `conda install boost` alone won't give
a working `libboost_mpi.so`.

Build Boost from source with MPI enabled instead, pointed at the exact
`mpicxx` from Gap 1. Build *all* of Boost together rather than bolting on
just the MPI piece separately -- mixing a conda-prebuilt Boost core with a
separately-built Boost.MPI risks ABI mismatches.

**Prerequisite: a real compiler.** The system `cc`/`cpp` on beast isn't
usable for this (see Troubleshooting below if `bootstrap.sh` fails with
`cpp: fatal error: too many input files`) -- install conda-forge's GCC
toolchain first. This is plain GNU, not the real Intel compiler, but
that's fine: `USE_INTEL=no` further down only ever needs a GNU backend
for `mpicxx`, never `icpc` itself.

```bash
conda install -n cudaq-gpu-env -c conda-forge gxx_linux-64 gcc_linux-64
conda deactivate && conda activate cudaq-gpu-env   # re-activate to pick up CC/CXX
echo "$CC" "$CXX"   # should now point into $CONDA_PREFIX, not /usr/bin
```

```bash
wget https://archives.boost.io/release/1.84.0/source/boost_1_84_0.tar.gz
tar xzf boost_1_84_0.tar.gz && cd boost_1_84_0

./bootstrap.sh --prefix="$HOME/HPCQC/GPCR/deps/install" \
    --with-libraries=mpi,serialization,program_options,system,filesystem \
    --with-toolset=gcc

# Point Boost.Build at the conda Intel MPI compiler wrapper:
echo "using mpi : $CONDA_PREFIX/bin/mpicxx ;" >> project-config.jam

./b2 -j"$(nproc)" install
```

## Building Dice

```bash
conda install -n cudaq-gpu-env hdf5   # standard conda-forge HDF5 is fine

git clone https://github.com/sanshar/Dice.git
cd Dice
make BOOST="$HOME/HPCQC/GPCR/deps/install" EIGEN=./eigen HDF5="$CONDA_PREFIX" USE_INTEL=no -j"$(nproc)"
```

`USE_INTEL=no` is correct here -- that Makefile flag picks between
`mpiicpc` (the real Intel compiler, which isn't installed, just the MPI
*runtime*) and plain `mpicxx` (GNU compiler backend). Since `mpicxx`
resolves into `$CONDA_PREFIX/bin` from Gap 1, Dice ends up linked against
the exact same Intel MPI that `mpi4py`/the SKQD scripts already use.

## Running Dice

Same launch pattern as the working SKQD multi-node runs (see
[../skqd/run_on_beast/README.md](../skqd/run_on_beast/README.md)):

```bash
$CONDA_PREFIX/bin/mpirun -n 2 --hostfile hostfile ./Dice input.dat
```

If scaling Dice across the same heterogeneous nodes that needed the OFI
TCP-provider fix for SKQD, export the same two variables first:

```bash
export I_MPI_OFI_PROVIDER=tcp
export FI_PROVIDER=tcp
```

## Verifying before a real run

```bash
# 1. Confirm compiler wrappers exist and point at the right env:
which mpicxx mpicc

# 2. Confirm Boost.MPI actually built:
ls "$HOME/HPCQC/GPCR/deps/install/lib" | grep boost_mpi

# 3. Confirm Dice links against conda's Intel MPI, not something else:
ldd ./Dice | grep -i mpi
```

## Troubleshooting

- **`./bootstrap.sh` fails with `cpp: fatal error: too many input files`
  while building `b2`**: `cpp` is GCC's raw preprocessor binary, not a
  compiler+linker -- it only ever accepts one input file, so seeing it
  invoked with dozens of `.cpp` files means toolset autodetection resolved
  `CC`/`CXX` to something broken under `/usr/bin` on beast rather than a
  real compiler. Fix by installing conda-forge's GCC toolchain and forcing
  the toolset explicitly (see the "Prerequisite: a real compiler" step
  above) rather than relying on `bootstrap.sh`'s autodetection again.