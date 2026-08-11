from dataclasses import dataclass
from numpy.typing import NDArray
import numpy as np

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