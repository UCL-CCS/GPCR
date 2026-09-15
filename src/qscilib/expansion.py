"""Population-biased subspace expansion via a modified-integral Dice proposal.

This realises the Eq. 8 screening metric of Weaving et al.,
*Selected Configuration Interaction Using Time-Evolved Population Statistics*
(J. Chem. Theory Comput. 2026, DOI 10.1021/acs.jctc.5c01994),

    d(Phi_k -> Phi_l) = |H_kl| * P(Phi_l),

"""

from __future__ import annotations


import numpy as np
from numpy.typing import NDArray

from qscilib.circuit import unique_boolean_rows
from qscilib.backends.dice_backend import DiceSolver

__all__ = [
    "spin_to_spatial_populations",
    "population_biased_integrals",
    "propose_configurations",
    "recover_particle_number",
]


def recover_particle_number(
    configurations: NDArray[np.bool_],
    nelec: tuple[int, int],
    populations: NDArray,
    *,
    max_hamming: int = 2,
    greedy: bool = True,
    rng: np.random.Generator | None = None,
    frequencies: NDArray | None = None,
) -> NDArray[np.bool_] | tuple[NDArray[np.bool_], NDArray[np.floating]]:
    """Recover determinants that miss the target particle sector by a few flips.

    Measurements on noisy hardware (or deep circuits) often leave the correct
    ``(n_alpha, n_beta)`` sector. When a bitstring differs from the target sector
    by at most ``max_hamming`` spin-orbital flips -- i.e.
    ``|N_α - n_α| + |N_β - n_β| ≤ max_hamming`` -- we flip the minimal number of
    bits needed to restore the sector, choosing which bits with a prior built from
    the measured qubit populations ``P`` (Eq. 7):

    * too many electrons on spin ``σ`` → flip occupied bits ``i`` with probability
      proportional to ``1 - P_i`` (prefer emptying orbitals that look empty);
    * too few electrons → flip vacant bits with probability proportional to ``P_i``.

    Bitstrings already in sector are kept unchanged; those farther than
    ``max_hamming`` are discarded. With ``greedy=True`` (default) the highest-
    probability bits are flipped deterministically; otherwise flips are drawn
    from the population prior (useful for modelling stochastic hardware recovery).

    Parameters
    ----------
    configurations:
        ``(K, 2 * norb)`` boolean bitstrings (interleaved spin-orbitals).
    nelec:
        Target ``(n_alpha, n_beta)``.
    populations:
        Length-``2 * norb`` measured occupancy vector in ``[0, 1]``.
    max_hamming:
        Maximum number of bit flips allowed for recovery (default 2).
    greedy:
        Deterministic (highest-prior) flips if ``True``; otherwise sample.
    rng:
        NumPy generator used when ``greedy=False``.
    frequencies:
        Optional length-``K`` shot counts aligned with ``configurations``.
        When given, counts of source rows that map to the same recovered
        determinant are summed and returned alongside the unique rows.

    Returns
    -------
    recovered:
        ``(k, 2 * norb)`` unique boolean determinants in the target sector.
        If ``frequencies`` is supplied, a ``(recovered, weights)`` pair.
    """
    bits = np.atleast_2d(np.asarray(configurations, dtype=bool))
    freq = None if frequencies is None else np.asarray(frequencies, dtype=float).ravel()
    if bits.size == 0:
        empty = bits.reshape(0, bits.shape[-1] if bits.ndim == 2 else 0)
        if freq is None:
            return empty
        return empty, np.empty(0, dtype=float)

    n_spinorb = bits.shape[1]
    if n_spinorb % 2:
        raise ValueError(f"expected even number of spin-orbitals, got {n_spinorb}")
    if freq is not None and freq.size != bits.shape[0]:
        raise ValueError(
            f"frequencies length {freq.size} != number of configurations {bits.shape[0]}"
        )
    na_t, nb_t = int(nelec[0]), int(nelec[1])
    p = np.asarray(populations, dtype=float).ravel()
    if p.size != n_spinorb:
        raise ValueError(f"populations length {p.size} != n_spinorb {n_spinorb}")
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    if rng is None:
        rng = np.random.default_rng()

    alpha = np.arange(0, n_spinorb, 2)
    beta = np.arange(1, n_spinorb, 2)
    out = []
    kept_freq = []
    for i, row in enumerate(bits):
        da = int(row[alpha].sum()) - na_t
        db = int(row[beta].sum()) - nb_t
        dist = abs(da) + abs(db)
        if dist == 0:
            out.append(row.copy())
            if freq is not None:
                kept_freq.append(freq[i])
            continue
        if dist > max_hamming:
            continue
        fixed = row.copy()
        for idxs, d in ((alpha, da), (beta, db)):
            if d == 0:
                continue
            if d > 0:
                # Remove d electrons: flip 1 -> 0, prefer low occupancy.
                cand = idxs[fixed[idxs]]
                weight = 1.0 - p[cand]
            else:
                # Add |d| electrons: flip 0 -> 1, prefer high occupancy.
                cand = idxs[~fixed[idxs]]
                weight = p[cand]
            n_flip = abs(d)
            if cand.size < n_flip:
                break
            weight = np.asarray(weight, dtype=float)
            weight = weight / weight.sum()
            if greedy:
                choose = cand[np.argsort(weight)[::-1][:n_flip]]
            else:
                choose = rng.choice(cand, size=n_flip, replace=False, p=weight)
            fixed[choose] = ~fixed[choose]
        else:
            if int(fixed[alpha].sum()) == na_t and int(fixed[beta].sum()) == nb_t:
                out.append(fixed)
                if freq is not None:
                    kept_freq.append(freq[i])

    if not out:
        empty = np.empty((0, n_spinorb), dtype=bool)
        if freq is None:
            return empty
        return empty, np.empty(0, dtype=float)
    arr = np.asarray(out, dtype=bool)
    keep, inverse = unique_boolean_rows(arr)
    unique_arr = arr[keep]
    if freq is None:
        return unique_arr
    weights = np.bincount(
        inverse, weights=np.asarray(kept_freq, dtype=float), minlength=len(keep)
    )
    return unique_arr, weights


def spin_to_spatial_populations(
    populations: NDArray, norb: int
) -> NDArray[np.floating]:
    """Reduce a per-spin-orbital population vector to per-spatial-orbital.

    Accepts either a length-``norb`` (already spatial) or length-``2 * norb``
    (interleaved spin-orbital, ``[a0, b0, a1, b1, ...]``) vector. In the latter
    case the alpha/beta populations of each spatial orbital are averaged, matching
    the restricted (spatial) integrals stored in the FCIDUMP.
    """
    p = np.asarray(populations, dtype=float).ravel()
    if p.size == norb:
        return p
    if p.size == 2 * norb:
        return 0.5 * (p[0::2] + p[1::2])
    raise ValueError(
        f"populations has length {p.size}; expected norb={norb} or 2*norb={2 * norb}"
    )


def population_biased_integrals(
    h1: NDArray,
    eri: NDArray,
    norb: int,
    populations: NDArray,
    *,
    mode: str = "product",
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Reweight one- and two-electron integrals by a qubit-population factor.

    Parameters
    ----------
    h1:
        ``(norb, norb)`` one-electron integrals (MO, symmetric).
    eri:
        Two-electron integrals ``(pq|rs)`` in PySCF chemist ordering (full,
        4-fold or 8-fold packed).
    norb:
        Number of spatial orbitals.
    populations:
        Per-orbital population/biasing vector ``P`` (length ``norb`` or
        ``2 * norb``), typically the measured occupancies (Eq. 7) or a transform
        thereof (e.g. ``P(1 - P)`` fractional-occupancy activity). Values are
        expected to lie in ``[0, 1]`` so the factor only damps integrals.
    mode:
        ``"mean"`` uses ``f = (P_i + P_j + ...) / n_indices`` (default);
        ``"product"`` uses ``f = P_i * P_j * ...``.

    Returns
    -------
    (h1_mod, eri_mod):
        Reweighted integrals; ``eri_mod`` is the full ``(norb,) * 4`` chemist
        tensor. Both retain the permutational symmetry of the inputs.
    """
    from pyscf import ao2mo

    p = spin_to_spatial_populations(populations, norb)
    h1 = np.asarray(h1, dtype=float)
    eri_full = ao2mo.restore(1, np.asarray(eri, dtype=float), norb)

    if mode == "mean":
        w2 = 0.5 * (p[:, None] + p[None, :])
        w4 = 0.25 * (
            p[:, None, None, None]
            + p[None, :, None, None]
            + p[None, None, :, None]
            + p[None, None, None, :]
        )
    elif mode == "product":
        w2 = p[:, None] * p[None, :]
        w4 = (
            p[:, None, None, None]
            * p[None, :, None, None]
            * p[None, None, :, None]
            * p[None, None, None, :]
        )
    else:
        raise ValueError(f"mode must be 'mean' or 'product', got {mode!r}")

    return h1 * w2, eri_full * w4


def propose_configurations(
    h1: NDArray,
    eri: NDArray,
    norb: int,
    nelec: tuple[int, int],
    populations: NDArray,
    reference_configs: NDArray[np.bool_],
    *,
    epsilon1: float = 1e-4,
    mode: str = "product",
    maxiter: int = 1,
    workdir: str | None = None,
    return_new_only: bool = True,
    **dice_kwargs,
) -> NDArray[np.bool_]:
    """Propose new determinants via qubit population-weighted single and double excitations.

    Parameters
    ----------
    h1, eri, norb, nelec:
        Molecular integrals and system definition (as for
        :meth:`DiceSolver.from_integrals`). These are the *true* integrals; the
        reweighting is applied internally.
    populations:
        Per-orbital population/biasing vector (length ``norb`` or ``2 * norb``).
    reference_configs:
        ``(m, 2 * norb)`` boolean determinants to expand away from -- typically the
        current dominant configurations (``|v_k| > epsilon_screen``).
    epsilon1:
        Heat-bath tolerance on the reweighted integrals. Smaller proposes more.
    mode:
        Population factor combination, ``"mean"`` or ``"product"``.
    maxiter:
        Heat-bath macro iterations (1 == a single expansion round).
    workdir:
        Scratch directory for the throwaway solver (removed afterwards).
    return_new_only:
        Return only determinants not already in ``reference_configs`` (default).

    Returns
    -------
    proposals:
        ``(k, 2 * norb)`` boolean determinants proposed for inclusion.
    """
    h1_mod, eri_mod = population_biased_integrals(h1, eri, norb, populations, mode=mode)
    # ecore is a constant shift: it does not affect selection, so drop it.
    expander = DiceSolver.from_integrals(
        h1_mod, eri_mod, norb, nelec, ecore=0.0, workdir=workdir, **dice_kwargs
    )
    try:
        return expander.propose(
            reference_configs,
            epsilon1=epsilon1,
            maxiter=maxiter,
            return_new_only=return_new_only,
        )
    finally:
        expander.close()
