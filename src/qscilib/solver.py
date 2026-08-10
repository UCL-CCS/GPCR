"""Selected-CI solver interface and the guided-QSCI driver.

The frontier-guided circuit compilation in :mod:`circuit` produces batches of
candidate determinants; a *selected configuration interaction* (SCI) solver then
builds and diagonalises the Hamiltonian restricted to the accumulated subspace,
returning the ground-state energy and CI amplitudes that guide the next round of
sampling. This module defines:

* :class:`Wavefunction` -- the minimal state description the driver consumes.
* :class:`SCISolver` -- the abstract backend contract (the "drop-in" point).
* :class:`TemplateSCISolver` -- a skeleton showing exactly what a backend must
  implement.
* :func:`guided_qsci` -- the iterative driver combining sampling and solving,
  pre-configured with the calibration found optimal in benchmarking.

No concrete diagonalisation backend is bundled: subclass :class:`SCISolver`
(e.g. wrapping an exact/Davidson diagonaliser over the selected subspace) and
pass an instance to :func:`guided_qsci`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from qscilib.circuit import (
    FrontierFlux,
    allocate_instances,
    frontier_bias_pvec,
    pauli_arrays,
    qdrift_n_samples,
    sample_configurations,
)

__all__ = [
    "Wavefunction",
    "SCISolver",
    "TemplateSCISolver",
    "GuidedQSCIConfig",
    "GuidedQSCIStep",
    "GuidedQSCIResult",
    "make_progress_printer",
]


# ══════════════════════════════════════════════════════════════════════════
# State description
# ══════════════════════════════════════════════════════════════════════════


@dataclass
class Wavefunction:
    """Current selected-CI ground state.

    Attributes
    ----------
    state_matrix:
        ``(M, Q)`` boolean occupations of the ``M`` determinants in the subspace
        (column ``i`` = spin-orbital ``i`` occupied).
    coeff_vec:
        ``(M,)`` CI amplitudes for those determinants. Only ``|amp|^2`` is used
        by the frontier scoring, so any global phase / sign convention is fine.
    """

    state_matrix: NDArray[np.bool_]
    coeff_vec: NDArray


# ══════════════════════════════════════════════════════════════════════════
# Solver interface (the drop-in backend contract)
# ══════════════════════════════════════════════════════════════════════════


class SCISolver(ABC):
    """Abstract selected-CI backend.

    A backend maintains a set of *selected configurations* (determinants) and,
    on demand, diagonalises the Hamiltonian projected onto their span. The
    guided-QSCI driver only ever interacts with a solver through this interface,
    so any diagonalisation engine (dense, sparse/Davidson, GPU, ...) can be
    dropped in by implementing the methods below.

    Determinants are represented as boolean occupation vectors of length
    ``n_qubits`` (spin-orbitals), matching the qubit ordering of the ``symmer``
    ``PauliwordOp`` Hamiltonian consumed by :func:`guided_qsci`.
    """

    @abstractmethod
    def reset(self, configurations: NDArray[np.bool_]) -> None:
        """Initialise the selected subspace to ``configurations`` and diagonalise.

        ``configurations`` is an ``(m, Q)`` boolean array; the previous subspace
        (if any) is discarded.
        """

    @abstractmethod
    def expand(self, configurations: NDArray[np.bool_]) -> None:
        """Add ``configurations`` (``(m, Q)`` bool) to the subspace and re-diagonalise.

        Determinants already present should be ignored (no duplicates).
        """

    @abstractmethod
    def truncate(self, threshold: float) -> None:
        """Truncate the subspace to the largest ``m`` determinants with coefficients greater than ``threshold``."""

    @abstractmethod
    def wavefunction(self) -> Wavefunction:
        """Return the current ground-state :class:`Wavefunction` over the subspace."""

    @property
    @abstractmethod
    def n_configs(self) -> int:
        """Number of determinants currently in the selected subspace."""

    @property
    @abstractmethod
    def energy(self) -> float:
        """Ground-state energy of the Hamiltonian projected onto the subspace."""

    @abstractmethod
    def hartree_fock_configuration(self) -> NDArray[np.bool_]:
        """Return the Hartree-Fock determinant as a ``(Q,)`` boolean vector.

        Used as the default starting single-determinant subspace.
        """

    def filter_configurations(
        self, configurations: NDArray[np.bool_]
    ) -> NDArray[np.bool_]:
        """Project raw measured bitstrings onto the physical sector.

        Override to enforce e.g. particle-number / spin symmetry, discarding
        measurements that leave the target sector. The default is a no-op.
        """
        return configurations


class TemplateSCISolver(SCISolver):
    """Skeleton backend -- fill in the diagonalisation logic.

    This is intentionally non-functional: every method raises
    :class:`NotImplementedError` with a note on what to compute. Copy this class,
    wire in a concrete Hamiltonian-in-subspace builder + eigensolver, and pass an
    instance to :func:`guided_qsci`.

    A typical implementation would store:
      * ``self._configs`` : ``(M, Q)`` bool array of selected determinants,
      * ``self._coeffs``  : ``(M,)`` ground-state CI vector from the last solve,
      * ``self._energy``  : ground-state eigenvalue from the last solve,
    and, on :meth:`reset` / :meth:`expand`, (re)build the projected Hamiltonian
    matrix ``H_ij = <D_i| H |D_j>`` over the selected determinants and diagonalise
    it (dense ``eigh`` for small subspaces, Davidson/Lanczos for large ones).
    """

    def __init__(self, hamiltonian):
        # Retain the Hamiltonian (e.g. a symmer PauliwordOp, or the underlying
        # second-quantised integrals) so <D_i|H|D_j> can be built.
        self.hamiltonian = hamiltonian
        self._configs: NDArray[np.bool_] | None = None
        self._coeffs: NDArray | None = None
        self._energy: float = float("nan")

    def reset(self, configurations: NDArray[np.bool_]) -> None:
        raise NotImplementedError(
            "set the subspace to `configurations`, build H over it and diagonalise"
        )

    def expand(self, configurations: NDArray[np.bool_]) -> None:
        raise NotImplementedError(
            "append new (deduplicated) determinants, rebuild H and re-diagonalise"
        )

    def truncate(self, threshold: float) -> None:
        raise NotImplementedError(
            "truncate the subspace to determinants with coefficient magnitudes greater than `threshold`"
        )

    def wavefunction(self) -> Wavefunction:
        raise NotImplementedError(
            "return Wavefunction(self._configs, self._coeffs) from the last solve"
        )

    @property
    def n_configs(self) -> int:
        raise NotImplementedError("return the number of selected determinants")

    @property
    def energy(self) -> float:
        raise NotImplementedError("return the last ground-state eigenvalue")

    def hartree_fock_configuration(self) -> NDArray[np.bool_]:
        raise NotImplementedError(
            "return the HF occupation vector (n_qubits,) for the target sector"
        )


# ══════════════════════════════════════════════════════════════════════════
# Guided-QSCI driver
# ══════════════════════════════════════════════════════════════════════════


@dataclass
class GuidedQSCIConfig:
    """Calibration for :func:`guided_qsci`.

    Defaults are the benchmarked optimum for hard, multireference systems.
    """

    alpha: float = 1.0  # frontier-bias exponent (0 => standard qDRIFT)
    n_refs: int = 3  # cheap single-determinant references per step
    alloc_power: float = (
        0.5  # instance split ~ |c_D|^alloc_power (flatter => more exploration)
    )
    n_qdrift_instances: int = 50  # circuits pooled per step
    shots: int = 4096  # measurement shots per circuit
    eps: float = 0.1  # qDRIFT target error (sets samples per unit time^2)
    g_eps: float = 1e-3  # frontier-bias floor
    adaptive: bool = False  # ramp alpha when discovery stalls
    seed: int | None = 0  # numpy RNG seed (cudaq sampling RNG is separate)
    mem_elems: int = 4_000_000  # frontier-flux memory-chunking budget


@dataclass
class GuidedQSCIStep:
    """Per-iteration summary passed to the optional ``callback``."""

    iteration: int
    t: float
    n_samples: int
    alpha: float
    n_refs: int
    n_configs: int
    added: int
    energy: float
    reference_energy: float | None = None


@dataclass
class GuidedQSCIResult:
    """Outcome of a guided-QSCI run."""

    n_configs: list[int] = field(default_factory=list)
    energies: list[float] = field(default_factory=list)
    energy: float = float("nan")  # final SCI energy
    configs: NDArray[np.bool_] | None = None  # final subspace determinants (M, Q)
    wavefunction: Wavefunction | None = None  # final ground state


def make_progress_printer(
    reference_energy: float | None = None,
) -> Callable[[GuidedQSCIStep], None]:
    """Return a simple ``callback`` that prints per-iteration convergence."""

    def _printer(step: GuidedQSCIStep) -> None:
        msg = (
            f"  it={step.iteration:3d}  t={step.t:.4f}  N={step.n_samples:3d}  "
            f"a={step.alpha:.2f}  refs={step.n_refs}  "
            f"n_configs={step.n_configs:4d}  (+{step.added:2d})  e_sci={step.energy:.6f}"
        )
        ref = (
            reference_energy if reference_energy is not None else step.reference_energy
        )
        if ref is not None:
            msg += f"  err={step.energy - ref:+.6f}"
        print(msg)

    return _printer
