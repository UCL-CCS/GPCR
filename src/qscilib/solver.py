"""Selected-CI solver interface.

The frontier-guided circuit compilation in :mod:`circuit` produces batches of
candidate determinants; a *selected configuration interaction* (SCI) solver then
builds and diagonalises the Hamiltonian restricted to the accumulated subspace,
returning the ground-state energy and CI amplitudes that guide the next round of
sampling. This module defines:

* :class:`Wavefunction` -- the minimal state description the driver consumes.
* :class:`SCISolver` -- the abstract backend contract (the "drop-in" point).

No concrete diagonalisation backend is bundled: subclass :class:`SCISolver`
(e.g. wrapping an exact/Davidson diagonaliser over the selected subspace).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray
from .types import Wavefunction

__all__ = [
    "SCISolver",
]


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