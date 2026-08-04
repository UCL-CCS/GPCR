"""Frontier-guided stochastic Hamiltonian-simulation circuit compilation.

This module implements the "optimal Hamiltonian sparsification" stochastic
circuit-compilation method used to drive quantum-selected configuration
interaction (QSCI): short SparSto / qDRIFT product-formula circuits whose
per-term inclusion probabilities are biased toward the *frontier* of the current
selected-CI wavefunction, so each (noisy, shallow) circuit is likely to discover
genuinely new, strongly coupled determinants.

The Hamiltonian enters as a ``symmer`` :class:`~symmer.operators.PauliwordOp`
(duck-typed: only ``X_block``, ``Z_block``, ``coeff_vec`` and ``n_qubits`` are
used), and the selected-CI solver is decoupled behind the interface in
``solver.py``. Only the concrete circuit builders touch ``cudaq``, and that
import is lazy so the pure NumPy machinery (sparsification, frontier scoring) is
usable without a quantum backend installed.

Method background: SparSto product-formula sampling follows Campbell,
*Quantum* 4, 235 (2020) (https://quantum-journal.org/papers/q-2020-02-27-235/).
The importance reweighting ``angle = c_l * s / p_l`` keeps the sampled sparse
Hamiltonian an unbiased estimator of ``H`` for *any* inclusion vector ``pvec``,
so the frontier bias reshapes *which determinants are reached* without biasing
the underlying time evolution.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
from numpy.typing import NDArray
import ferrmion as fr

__all__ = [
    "pauli_strings",
    "pauli_arrays",
    "row_keys",
    "unique_boolean_rows",
    "FrontierFlux",
    "frontier_bias_pvec",
    "allocate_instances",
    "qdrift_n_samples",
    "sparsified_sampling",
    "build_qdrift_kernel_instance",
    "get_qdrift_kernel_instance_generator",
    "sample_configurations",
]


# ══════════════════════════════════════════════════════════════════════════
# Boolean-row keys
# ══════════════════════════════════════════════════════════════════════════
#
# Determinants and Pauli X-supports are boolean rows of length Q (the qubit
# count). Encoding each row as a single uint64 bitmask key (bit q = column q)
# gives a compact, hashable/sortable key whose XOR equals the key of the XOR of
# the underlying bitstrings. A uint64 covers up to 64 qubits, which is all we
# need here.

def row_keys(bool_rows: NDArray[np.bool_], num_qubits: int) -> NDArray[np.uint64]:
    """Encode each ``(Q,)`` boolean row as a ``uint64`` bitmask key.

    Bit ``q`` of the key is column ``q`` of the row, so a bitwise XOR of two keys
    equals the key of the XOR of the underlying bitstrings. Valid for ``Q <= 64``.
    """
    if num_qubits > 64:
        raise ValueError(f"row_keys supports up to 64 qubits, got {num_qubits}")
    br = np.ascontiguousarray(bool_rows, dtype=bool)
    powers = np.uint64(1) << np.arange(num_qubits, dtype=np.uint64)
    return (br.astype(np.uint64) * powers).sum(axis=1)


def unique_boolean_rows(bool_array: NDArray[np.bool_]) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
    """Deduplicate boolean rows.

    Returns ``(first_indices, inverse)`` where ``bool_array[first_indices]`` is
    the deduplicated set (one representative per unique determinant) and
    ``inverse`` maps every input row to its unique index.
    """
    arr = np.ascontiguousarray(np.asarray(bool_array, dtype=bool))
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D boolean array, got shape {arr.shape}")
    keys = row_keys(arr, arr.shape[1])
    _, first_indices, inverse = np.unique(keys, return_index=True, return_inverse=True)
    return first_indices, inverse


# ══════════════════════════════════════════════════════════════════════════
# Pauli Hamiltonian preprocessing (symmer PauliwordOp)
# ══════════════════════════════════════════════════════════════════════════
#
# The Hamiltonian is a symmer PauliwordOp. It is duck-typed here: only the
# symplectic X/Z blocks, the coefficient vector and the qubit count are read.
# The symplectic convention is (x, z) = (0,0) -> I, (1,0) -> X, (0,1) -> Z,
# (1,1) -> Y; `X_block` is therefore exactly the bit-flip (excitation) support
# that FrontierFlux and the qDRIFT circuits need.

_PAULI_LUT = np.array(["I", "X", "Z", "Y"])  # index = x + 2*z


def pauli_strings(hamiltonian) -> list[str]:
    """Dense Pauli words (``"IXYZ..."``) for a symmer ``PauliwordOp``.

    One string per term, character ``q`` corresponding to qubit ``q``, built from
    the symplectic ``X_block``/``Z_block`` (see the convention above).
    """
    X = np.asarray(hamiltonian.X_block, dtype=bool)
    Z = np.asarray(hamiltonian.Z_block, dtype=bool)
    codes = X.astype(np.uint8) + 2 * Z.astype(np.uint8)
    return ["".join(row) for row in _PAULI_LUT[codes]]


def pauli_arrays(
    hamiltonian,
    *,
    drop_identity: bool = True,
    normalise: bool = False,
) -> tuple[list[str], NDArray[np.floating], NDArray[np.bool_], int]:
    """Extract circuit-ready arrays from a symmer ``PauliwordOp``.

    Returns ``(paulistrings, coeffs, x_block, num_qubits)`` where ``coeffs`` are
    the real parts of ``coeff_vec`` and ``x_block`` is the ``(L, Q)`` bit-flip
    support (``PauliwordOp.X_block``).

    Parameters
    ----------
    drop_identity:
        Drop the all-identity term(s) -- they contribute only a global phase and
        carry no frontier flux.
    normalise:
        Divide the coefficients by their L1 norm (recommended: makes the
        evolution-time / sample-count schedule system-size independent; the SCI
        eigenvectors, and hence which determinants get discovered, are unchanged
        by an overall scaling of ``H``).
    """
    X = np.asarray(hamiltonian.X_block, dtype=bool)
    Z = np.asarray(hamiltonian.Z_block, dtype=bool)
    coeffs = np.asarray(hamiltonian.coeff_vec)
    coeffs = coeffs.real.astype(float) if np.iscomplexobj(coeffs) else coeffs.astype(float)
    num_qubits = int(hamiltonian.n_qubits)
    strings = pauli_strings(hamiltonian)

    if drop_identity:
        keep = X.any(axis=1) | Z.any(axis=1)
        strings = [s for s, k in zip(strings, keep) if k]
        coeffs = coeffs[keep]
        X = X[keep]
    if normalise:
        coeffs = coeffs / np.linalg.norm(coeffs, ord=1)
    return strings, coeffs, X, num_qubits


# ══════════════════════════════════════════════════════════════════════════
# Frontier (wavefunction-guided) biasing
# ══════════════════════════════════════════════════════════════════════════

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

    def __init__(self, x_block: NDArray[np.bool_], num_qubits: int, mem_elems: int = 4_000_000):
        keys = row_keys(x_block, num_qubits)
        self._uniq_keys, self._inv = np.unique(keys, return_inverse=True)
        self._n_uniq = len(self._uniq_keys)
        self.num_qubits = int(num_qubits)
        self.mem_elems = int(mem_elems)

    @property
    def n_unique_patterns(self) -> int:
        return self._n_uniq

    def __call__(self, state_matrix: NDArray[np.bool_], coeff_vec: NDArray) -> NDArray[np.floating]:
        """Return ``g`` of shape ``(L,)`` for the current SCI wavefunction.

        ``state_matrix`` is ``(M, Q)`` boolean determinant occupations and
        ``coeff_vec`` the CI amplitudes (Jordan-Wigner signs are irrelevant --
        only ``|amp|^2`` enters).
        """
        S = np.asarray(state_matrix, dtype=bool)
        M = S.shape[0]
        w = np.abs(np.asarray(coeff_vec)) ** 2
        w = w / w.sum()

        Sk = row_keys(S, self.num_qubits)  # (M,) uint64 determinant keys
        f = np.zeros(self._n_uniq)  # in-subspace weight per unique pattern
        block = max(1, self.mem_elems // max(1, M))
        for a in range(0, M, block):
            kk = Sk[a:a + block]
            wk = w[a:a + block]
            b = kk.shape[0]
            diff_keys = (kk[:, None] ^ Sk[None, :]).reshape(b * M)
            pos = np.minimum(np.searchsorted(self._uniq_keys, diff_keys), self._n_uniq - 1)
            match = self._uniq_keys[pos] == diff_keys
            np.add.at(f, pos[match], np.repeat(wk, M)[match])

        g_uniq = np.sqrt(np.clip(1.0 - f, 0.0, 1.0))
        return g_uniq[self._inv]


def frontier_bias_pvec(
    coefficients: NDArray,
    g: NDArray,
    alpha: float = 1.0,
    g_eps: float = 1e-3,
) -> NDArray[np.floating]:
    """Frontier-biased SparSto inclusion probabilities.

        pvec_l ~ |c_l| * (g_l + g_eps)^alpha

    renormalised so ``sum(pvec)`` equals the standard-qDRIFT value
    (``sum |c_l| / ||c||_1``), holding the expected circuit depth fixed. ``alpha
    = 0`` recovers standard qDRIFT; larger ``alpha`` concentrates the depth budget
    on frontier terms. ``g_eps`` floors the bias so non-frontier terms are
    suppressed but never fully removed.
    """
    coefficients = np.asarray(coefficients)
    base = np.abs(coefficients) / np.linalg.norm(coefficients, ord=1)
    if alpha == 0:
        return base
    weight = np.abs(coefficients) * (np.asarray(g) + g_eps) ** alpha
    pvec = weight / weight.sum() * base.sum()
    return np.clip(pvec, 0.0, 1.0)


def allocate_instances(total: int, weights: NDArray) -> NDArray[np.int_]:
    """Split ``total`` circuit instances across references proportional to ``weights``.

    Uses largest-remainder rounding so the allocation sums exactly to ``total``.
    Typically called with ``weights = |c_D|^alloc_power`` over the top reference
    determinants (``alloc_power = 2`` Born, ``1`` amplitude, ``0.5`` flatter, i.e.
    more exploration budget for the sub-references -- best when multireference).
    """
    weights = np.asarray(weights, dtype=float)
    raw = weights / weights.sum() * total
    base = np.floor(raw).astype(int)
    remainder = total - int(base.sum())
    if remainder > 0:
        for i in np.argsort(raw - base)[::-1][:remainder]:
            base[i] += 1
    return base


# ══════════════════════════════════════════════════════════════════════════
# SparSto / qDRIFT sampling and CUDA-Q circuit construction
# ══════════════════════════════════════════════════════════════════════════

def qdrift_n_samples(coefficients: Sequence[float], t: float, eps: float) -> int:
    """Number of qDRIFT samples for target diamond-norm error ``eps``.

    ``N = ceil(2 * lambda^2 * t^2 / eps)`` with ``lambda = ||coefficients||_1``.
    """
    l1 = float(np.linalg.norm(np.asarray(coefficients), ord=1))
    return max(1, int(np.ceil(2 * l1 ** 2 * t ** 2 / eps)))


def sparsified_sampling(
    coefficients: NDArray[np.floating],
    pvec: NDArray[np.floating],
    t: float,
    N: int,
) -> tuple[NDArray[np.int_], NDArray[np.floating]]:
    """Draw a sparsified-stochastic product-formula instance.

    Parameters
    ----------
    coefficients:
        Hamiltonian term coefficients ``c_l``.
    pvec:
        Per-term inclusion probabilities in ``[0, 1]`` (NOT a normalised
        distribution). ``mu = sum(pvec)`` is the mean number of terms per
        repetition, i.e. the expected circuit depth per repetition.
    t:
        Total evolution time.
    N:
        Target number of sampled terms (achieved only approximately).

    Returns
    -------
    (indices, angles):
        Flat arrays of sampled term indices and their rotation angles
        ``c_l * s / p_l``. The ``1/p_l`` reweighting keeps the sampled sparse
        Hamiltonian unbiased regardless of ``pvec``.
    """
    coefficients = np.asarray(coefficients)
    pvec = np.asarray(pvec)
    L = len(coefficients)
    if len(pvec) != L:
        raise ValueError(
            f"probability vector must match coefficients: {len(pvec)} != {L}"
        )
    if not (np.all(pvec >= 0) and np.all(pvec <= 1)):
        raise ValueError("probabilities must lie in [0, 1]")

    indices = np.arange(L)
    mu = pvec.sum()
    if mu <= 0:
        raise ValueError("pvec sums to zero; no terms can be sampled")
    # number of repetitions so that on average ~N terms are sampled
    r = int(np.ceil(N / mu))

    indices_out: list[int] = []
    angles_out: list[float] = []
    n_full = int(np.floor(N / mu))
    for rep in range(r):
        # rotation-time slice: uniform for the first n_full reps, remainder after
        s = mu * t / N
        if rep >= n_full:
            s = t - s * n_full
        sampled = indices[np.random.random(L) < pvec]
        # random reversal -> second-order (symmetric) product formula on average
        if np.random.randint(0, 2):
            sampled = sampled[::-1]
        indices_out += sampled.tolist()
        angles_out += (coefficients[sampled] * s / pvec[sampled]).tolist()

    return np.array(indices_out, dtype=int), np.array(angles_out)


def build_qdrift_kernel_instance(
    *,
    num_qubits: int,
    ref_qubits: Sequence[bool],
    paulistrings: Sequence[str],
    sampled_indices: Sequence[int],
    circuit_angles: Sequence[float],
):
    """Build one concrete CUDA-Q kernel: reference state + sampled ``exp_pauli`` rotations.

    ``paulistrings`` are dense Pauli words like ``"IXYZ..."`` (length ``num_qubits``).
    """
    import cudaq

    k = cudaq.make_kernel()
    q = k.qalloc(num_qubits)

    for qi, occ in enumerate(ref_qubits):
        if occ:
            k.x(q[qi])

    for idx, angle in zip(sampled_indices, circuit_angles):
        k.exp_pauli(float(angle), q, paulistrings[idx])

    k.mz(q)
    return k


def get_qdrift_kernel_instance_generator(
    num_qubits: int,
    ref_qubits: Sequence[bool],
    paulistrings: Sequence[str],
    coefficients: Sequence[float],
    pvec: Sequence[float],
    t: float,
    eps: Optional[float] = None,
    n_samples: Optional[int] = None,
) -> Callable[[], object]:
    """Return a 0-arg callable that builds a fresh SparSto/qDRIFT kernel per call.

    Each call re-samples the sparse product formula, so calling it repeatedly
    yields independent circuit instances that can be pooled. Provide either the
    target error ``eps`` or an explicit ``n_samples``.
    """
    if n_samples is None:
        if eps is None:
            raise ValueError("provide either eps or n_samples")
        n_samples = qdrift_n_samples(coefficients, t, eps)

    coefficients = np.asarray(coefficients)
    pvec = np.asarray(pvec)

    def _make_kernel():
        inds, angles = sparsified_sampling(coefficients, pvec, t=t, N=n_samples)
        return build_qdrift_kernel_instance(
            num_qubits=num_qubits,
            ref_qubits=ref_qubits,
            paulistrings=paulistrings,
            sampled_indices=inds,
            circuit_angles=np.asarray(angles).real,
        )

    return _make_kernel


def sample_configurations(
    paulistrings: Sequence[str],
    coefficients: NDArray[np.floating],
    num_qubits: int,
    reference_dets: NDArray[np.bool_],
    allocation: Sequence[int],
    pvec: NDArray[np.floating],
    t: float,
    encoding: fr.MajoranaEncoding,
    *,
    n_samples: int,
    shots: int,
    filter_fn: Optional[Callable[[NDArray[np.bool_]], NDArray[np.bool_]]] = None,
) -> NDArray[np.bool_]:
    """Compile, execute and pool guided circuits for one QSCI iteration.

    For each reference determinant, ``allocation[j]`` independent frontier-biased
    SparSto/qDRIFT circuits are built and sampled (via ``cudaq``), and all
    measured bitstrings are pooled. Using a few single-determinant references
    (each cheap to prepare on hardware) approximates evolving from a superposition
    while staying within realistic state-preparation budgets.

    ``paulistrings``/``coefficients``/``num_qubits`` describe the Hamiltonian
    (e.g. from :func:`pauli_arrays`).

    Parameters
    ----------
    filter_fn:
        Optional map applied to raw measured bitstrings (e.g. project onto the
        correct particle-number / spin sector). Supplied by the solver backend;
        defaults to identity.

    Returns
    -------
    configs:
        ``(K, Q)`` unique boolean determinants discovered this iteration.
    """
    import cudaq

    configs = []
    for ref_det, n_inst in zip(reference_dets, allocation):
        if int(n_inst) == 0:
            continue
        gen = get_qdrift_kernel_instance_generator(
            num_qubits=num_qubits,
            ref_qubits=np.asarray(ref_det, dtype=bool).tolist(),
            paulistrings=paulistrings,
            coefficients=coefficients,
            pvec=pvec,
            t=float(t),
            n_samples=n_samples,
        )
        for _ in range(int(n_inst)):
            sample = cudaq.sample(gen(), shots_count=shots)
            measurements, _ = zip(*sample.items())
            bits = np.array([[int(b) for b in m] for m in measurements], dtype=bool)
            fock_state = encoding.decode(bits)
            configs.append(filter_fn(fock_state) if filter_fn is not None else fock_state)

    configs = np.vstack(configs)
    keep, _ = unique_boolean_rows(configs)
    return configs[keep]
