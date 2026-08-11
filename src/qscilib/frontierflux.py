"""
Frontier (wavefunction-guided) biasing
"""

import numpy as np
from symmer import PauliwordOp
import ferrmion as fr

from numpy.typing import NDArray

from .circuit import row_keys


class FrontierFlux:
    """Precomputed evaluator of the per-term frontier flux ``g_l``.

    The frontier flux quantifies how much of the current wavefunction's weight a
    Pauli term carries OUT of the already-diagonalised subspace ``S = supp(psi)``:

        g_l = || (1 - Pi_S) P_l |psi> ||,   g_l^2 = 1 - sum_{k : D_k XOR x_l in S} w_k

    with Born weights ``w_k = |amp_k|^2``. Diagonal terms (``x_l = 0``) score
    ``g_l = 0`` (evolving inside ``S`` discovers nothing new). The Hamiltonian's
    bit-flip patterns are fixed, so the ``U << L`` unique patterns are computed
    once and the result is scattered back to every term. The in-subspace weight
    is read off the O(M^2) pairwise determinant XORs (``M = |S|``), so the cost is
    INDEPENDENT of the number of Pauli terms ``L`` -- essential for large systems
    where ``L ~ 1e5-1e6`` -- and memory-bounded via row-chunking (up to 64 qubits).

    Parameters
    ----------
    x_block:
        ``(L, Q)`` boolean bit-flip support of every term
        (``PauliwordOp.X_block``).
    num_qubits:
        Number of qubits ``Q``.
    mem_elems:
        Row-chunking budget (peak temporary elements) bounding memory use.
    """

    def __init__(self, hamiltonian: fr.core.MajoranaSparse, mem_elems: int = 4_000_000):
        jw = fr.JordanWigner(hamiltonian.n_modes)
        qham = jw.encode_naive(hamiltonian)
        x_block = PauliwordOp.from_dictionary(qham.to_dict()).X_block

        keys = row_keys(x_block, hamiltonian.n_modes)
        self._uniq_keys, self._inv = np.unique(keys, return_inverse=True)
        self._n_uniq = len(self._uniq_keys)
        self.num_qubits = hamiltonian.n_modes
        self.mem_elems = int(mem_elems)

    @property
    def n_unique_patterns(self) -> int:
        return self._n_uniq

    def __call__(
        self, state_matrix: NDArray[np.bool_], coeff_vec: NDArray
    ) -> NDArray[np.floating]:
        """Return ``g`` of shape ``(L,)`` for the current SCI wavefunction.

        ``state_matrix`` is ``(M, Q)`` boolean determinant occupations and
        ``coeff_vec`` the CI amplitudes (Jordan-Wigner signs are irrelevant --
        only ``|amp|^2`` enters).
        """
        S = np.asarray(state_matrix, dtype=bool)
        M = S.shape[0]
        w = np.abs(np.asarray(coeff_vec)) ** 2
        w = w / w.sum()

        Sk = row_keys(S, M)  # (M,) uint64 determinant keys
        f = np.zeros(self._n_uniq)  # in-subspace weight per unique pattern
        block = max(1, self.mem_elems // max(1, M))
        for a in range(0, M, block):
            kk = Sk[a : a + block]
            wk = w[a : a + block]
            b = kk.shape[0]
            diff_keys = (kk[:, None] ^ Sk[None, :]).reshape(b * M)
            pos = np.minimum(
                np.searchsorted(self._uniq_keys, diff_keys), self._n_uniq - 1
            )
            match = self._uniq_keys[pos] == diff_keys
            np.add.at(f, pos[match], np.repeat(wk, M)[match])

        g_uniq = np.sqrt(np.clip(1.0 - f, 0.0, 1.0))
        return g_uniq[self._inv]
