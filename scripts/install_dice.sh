#!/usr/bin/env bash
#
# install_dice.sh
# ---------------
# Builds Sandeep Sharma's Dice (semistochastic heat-bath CI / SHCI) and makes it
# usable from Python, so the optional `DiceSolver` backend
# (`qscilib.dice_backend`) has an engine to diagonalise selected-CI subspaces.
#
# Dice (https://github.com/sanshar/Dice) is GPLv3 and is NOT vendored into this
# repository -- this script clones it and builds it separately. Dice is an
# OPTIONAL dependency: the `qscilib` package imports and runs fine without it;
# only the Dice solver backend needs it.
#
# What it does (idempotent -- safe to re-run):
#   1. Installs build/runtime dependencies into a conda env (default: gpcr) from
#      conda-forge: OpenMPI, Boost (with MPI + serialization), a matching
#      GCC/G++ toolchain, Eigen, make, and PySCF (used to write FCIDUMP files).
#   2. Clones (or updates) upstream Dice at a known-good commit.
#   3. Patches the Makefile for the host CPU architecture (disables the x86-only
#      AVX2 flag on non-x86 hosts) and bakes an rpath to the conda libs so the
#      binary finds Boost/MPI at runtime.
#   4. Builds the `Dice` (SHCI) binary.
#   5. Records the binary location in ~/.pyscf_conf.py (`shci_SHCIEXE`), which the
#      DiceSolver backend reads to locate Dice.
#   6. Runs a quick end-to-end check (N2 CASCI: fixed-space Dice vs exact FCI).
#
# Override defaults via environment variables, e.g.:
#   ENV_NAME=gpcr DICE_DIR=$HOME/opt/Dice ./scripts/install_dice.sh
#
set -euo pipefail

# ----------------------------------------------------------------------------
# Configuration (override via environment)
# ----------------------------------------------------------------------------
ENV_NAME="${ENV_NAME:-gpcr}"
DICE_DIR="${DICE_DIR:-$HOME/opt/Dice}"
DICE_REPO="${DICE_REPO:-https://github.com/sanshar/Dice.git}"
# A commit known to build cleanly with this script (aarch64 + conda toolchain).
DICE_COMMIT="${DICE_COMMIT:-f0f0850de73f2f02953ff6552315889d47255b6f}"
PYSCF_CONF="${PYSCF_CONF:-$HOME/.pyscf_conf.py}"

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

# ----------------------------------------------------------------------------
# 0. Locate conda and activate the target environment
# ----------------------------------------------------------------------------
if ! command -v conda >/dev/null 2>&1; then
    if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
    else
        die "conda not found on PATH and $HOME/miniconda3 is missing."
    fi
fi
CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    log "Creating conda env '$ENV_NAME' (python=3.13)"
    conda create -y -n "$ENV_NAME" -c conda-forge python=3.13
fi
conda activate "$ENV_NAME"
PREFIX="$CONDA_PREFIX"
log "Environment prefix: $PREFIX"

# ----------------------------------------------------------------------------
# 1. Install build/runtime dependencies (conda-forge)
# ----------------------------------------------------------------------------
# conda-forge compilers use platform tags (linux-64, linux-aarch64), not uname -m
# (x86_64 → gcc_linux-64, aarch64 → gcc_linux-aarch64).
CONDA_PLATFORM="$(conda info --json | python -c 'import json,sys; print(json.load(sys.stdin)["platform"])')"
log "Installing build dependencies from conda-forge (OpenMPI, Boost, toolchain, Eigen)"
conda install -y -c conda-forge \
    openmpi \
    libboost-devel \
    "libboost-mpi=*=mpi_openmpi*" \
    "gcc_${CONDA_PLATFORM}" \
    "gxx_${CONDA_PLATFORM}" \
    make \
    eigen
log "Installing PySCF (FCIDUMP writer used by the DiceSolver backend)"
pip install --quiet pyscf

# ----------------------------------------------------------------------------
# 2. Clone or update Dice and check out the pinned commit
# ----------------------------------------------------------------------------
if [ -d "$DICE_DIR/.git" ]; then
    log "Dice already present at $DICE_DIR"
else
    log "Cloning Dice into $DICE_DIR"
    mkdir -p "$(dirname "$DICE_DIR")"
    git clone "$DICE_REPO" "$DICE_DIR"
fi
cd "$DICE_DIR"
if ! git cat-file -e "$DICE_COMMIT^{commit}" 2>/dev/null; then
    log "Fetching pinned commit $DICE_COMMIT"
    git fetch --quiet origin "$DICE_COMMIT" || git fetch --quiet origin
fi
if [ "$(git rev-parse HEAD)" != "$DICE_COMMIT" ]; then
    git diff --quiet && git diff --cached --quiet \
        || die "Working tree at $DICE_DIR has local changes; use a fresh DICE_DIR."
    log "Checking out pinned commit $DICE_COMMIT"
    git checkout --quiet --detach "$DICE_COMMIT"
fi

# ----------------------------------------------------------------------------
# 3. Patch the Makefile (idempotent, host-specific)
# ----------------------------------------------------------------------------
# 3a. The stock Makefile hardcodes `-march=core-avx2` (x86-only); disable it
#     on non-x86_64 hosts (e.g. aarch64).
if [ "$(uname -m)" != "x86_64" ] && grep -q '^HAS_AVX2 = yes' Makefile; then
    log "Disabling x86-only AVX2 flag for $(uname -m)"
    sed -i 's/^HAS_AVX2 = yes/HAS_AVX2 = no/' Makefile
fi
# 3b. Bake an rpath to the conda lib dir so the binary finds Boost/MPI at runtime.
if ! grep -q -- '-Wl,-rpath,$(BOOST)/lib' Makefile; then
    log "Adding rpath to conda libs in Makefile"
    sed -i 's|^LFLAGS_BASE = $(LIB_BOOST)$|LFLAGS_BASE = $(LIB_BOOST) -Wl,-rpath,$(BOOST)/lib|' Makefile
fi

# ----------------------------------------------------------------------------
# 4. Build the Dice (SHCI) binary
# ----------------------------------------------------------------------------
export BOOST_ROOT="$PREFIX"
CONDA_GXX="$(ls "$PREFIX"/bin/*-g++ 2>/dev/null | head -1)"
[ -n "$CONDA_GXX" ] || die "conda g++ not found in $PREFIX/bin"
export OMPI_CXX="$CONDA_GXX"      # OpenMPI's mpicxx uses OMPI_CXX as the real compiler
log "Using OMPI_CXX=$OMPI_CXX"

mkdir -p obj/SHCI obj_z/SHCI obj_z/ZSHCI
log "Building the Dice (SHCI) binary"
make Dice -j"$(nproc)"

[ -x "$DICE_DIR/bin/Dice" ] || die "Build failed: $DICE_DIR/bin/Dice not found"
log "Built $DICE_DIR/bin/Dice"
if ldd "$DICE_DIR/bin/Dice" | grep -q "not found"; then
    warn "Some shared libraries are unresolved:"
    ldd "$DICE_DIR/bin/Dice" | grep "not found" || true
fi

# ----------------------------------------------------------------------------
# 5. Record the binary location for the DiceSolver backend
# ----------------------------------------------------------------------------
# The backend resolves Dice via (in order) $DICE_EXE, ~/.pyscf_conf.py's
# `shci_SHCIEXE`, then `Dice` on $PATH. Write the config entry (marker-delimited
# so re-runs replace it cleanly).
log "Recording Dice location in $PYSCF_CONF"
if [ -f "$PYSCF_CONF" ]; then
    cp "$PYSCF_CONF" "$PYSCF_CONF.bak.$(date +%Y%m%d%H%M%S)"
    sed -i '/^# >>> gpcr-dice >>>$/,/^# <<< gpcr-dice <<<$/d' "$PYSCF_CONF"
fi
cat >> "$PYSCF_CONF" <<EOF
# >>> gpcr-dice >>>
shci_SHCIEXE = "$DICE_DIR/bin/Dice"
# <<< gpcr-dice <<<
EOF

# ----------------------------------------------------------------------------
# 6. End-to-end verification: N2 CASCI, fixed-space Dice vs exact FCI
# ----------------------------------------------------------------------------
log "Verifying: N2 CAS(4,4) fixed-space Dice (single Davidson) vs FCI"
DICE_EXE="$DICE_DIR/bin/Dice" python - <<'PY'
import os, struct, subprocess, itertools, tempfile
import numpy as np
from pyscf import gto, scf, mcscf, tools, ao2mo

exe = os.environ["DICE_EXE"]
work = tempfile.mkdtemp(prefix="dice_verify_")
mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="6-31g", spin=0, verbose=0)
mf = scf.RHF(mol).run()
ncas, nelecas = 4, 4
mc = mcscf.CASCI(mf, ncas, nelecas); e_fci = mc.kernel()[0]
h1, ecore = mc.get_h1eff(); eri = ao2mo.restore(1, mc.get_h2eff(), ncas)
na = nb = nelecas // 2
fd = os.path.join(work, "FCIDUMP")
tools.fcidump.from_integrals(fd, h1, ao2mo.restore(8, eri, ncas), ncas, (na, nb), nuc=ecore, ms=0)
dets = [[2*p for p in a] + [2*q+1 for q in b]
        for a in itertools.combinations(range(ncas), na)
        for b in itertools.combinations(range(ncas), nb)]
with open(os.path.join(work, "input.dat"), "w") as f:
    f.write("#system\nnocc %d\n" % (na+nb))
    for d in dets: f.write(" ".join(map(str, sorted(d))) + "\n")
    f.write("end\norbitals %s\nnroots 1\n" % fd)
    f.write("\n#variational\nschedule\n0 1e9\nend\ndavidsonTol 1e-8\ndE 1e-10\nmaxiter 20\n")
    f.write("\n#pt\nnPTiter 0\ndeterministic\nepsilon2 1e9\n")
    f.write("\n#misc\nio\nprefix %s\n\n" % work)
subprocess.run([exe, os.path.join(work, "input.dat")], cwd=work, check=True,
               stdout=open(os.path.join(work, "output.dat"), "w"), stderr=subprocess.STDOUT)
e = struct.unpack("d", open(os.path.join(work, "shci.e"), "rb").read(8))[0]
print("  CASCI-FCI       = %.10f" % e_fci)
print("  fixed-space Dice = %.10f" % e)
print("  |diff|          = %.2e" % abs(e - e_fci))
assert abs(e - e_fci) < 1e-6, "Dice fixed-space energy does not match FCI!"
print("  PASS")
PY

log "Done. Dice is installed and usable from the '$ENV_NAME' environment."
echo
echo "  Binary : $DICE_DIR/bin/Dice"
echo "  Config : $PYSCF_CONF (shci_SHCIEXE)"
echo "  Use    : conda activate $ENV_NAME  (the DiceSolver backend finds Dice automatically)"
