"""
qDRIFT utility functions for GAIN domain QPU runs (v10_10).
Cleaned version of Alexis's utils.py with bug fixes.
"""

import cudaq
import numpy as np


def validate_paulistrings(paulistrings, return_obj_array=False):
    """Validate that all Pauli strings are well-formed."""
    n_terms = len(paulistrings)
    assert n_terms > 0, "No Pauli strings provided."
    assert len(set(map(len, paulistrings))) == 1, (
        "Pauli strings have different lengths."
    )
    paulistrings_obj_array = np.asarray(list(map(list, paulistrings)))
    assert set(paulistrings_obj_array.flatten().tolist()).issubset(
        {"I", "X", "Y", "Z"}
    ), "Non-Pauli character found; strings must consist of I, X, Y, Z."
    if return_obj_array:
        return paulistrings_obj_array


def get_qdrift_parameters(coeffs, t, eps=None, n_samples=None):
    """
    Compute qDRIFT excitation duration tau and number of samples N.

    N = ceil(2 * lambda^2 * t^2 / eps)
    tau = lambda * t / N

    where lambda = L1 norm of coefficients.

    Args:
        coeffs:     Hamiltonian term coefficients
        t:          evolution time
        eps:        target qDRIFT error (provide this OR n_samples)
        n_samples:  number of terms to sample

    Returns:
        (tau, N)
    """
    coeffs = np.asarray(coeffs)
    l1_norm = np.linalg.norm(coeffs, ord=1)
    if n_samples is None:
        assert eps is not None, "Must specify eps or n_samples"
        n_samples = int(np.ceil(2 * l1_norm**2 * t**2 / eps))
    n_samples = max(n_samples, 1)
    tau = l1_norm * t / n_samples
    return tau, n_samples


def sample_qdrift_indices(coeffs, n_samples):
    """
    Sample Hamiltonian term indices proportional to |h_i| / lambda.
    """
    coeffs = np.asarray(coeffs)
    l1_norm = np.linalg.norm(coeffs, ord=1)
    coeff_dist = np.abs(coeffs) / l1_norm
    sampled_indices = np.random.choice(
        np.arange(len(coeffs)), n_samples, p=coeff_dist
    ).tolist()
    return sampled_indices


def build_qdrift_kernel_instance(
    *,
    num_qubits,
    ref_qubits,
    tau,
    paulistrings,
    coefficients,
    sampled_indices,
):
    """Build a CUDA-Q kernel for one qDRIFT circuit (naive JW encoding)."""
    k = cudaq.make_kernel()
    q = k.qalloc(num_qubits)

    # Prepare HF reference state
    for qi, occ in enumerate(ref_qubits):
        if occ:
            k.x(q[qi])

    # qDRIFT product formula: exp(-i * sign * tau * P_j) for each sampled j
    for idx in sampled_indices:
        sign = -1.0 if coefficients[idx] < 0 else 1.0
        angle = -sign * float(tau)
        k.exp_pauli(angle, q, paulistrings[idx])

    k.mz(q)
    return k


def get_qdrift_kernel_instance_generator(
    num_qubits,
    ref_qubits,
    paulistrings,
    coefficients,
    t,
    eps=None,
    n_samples=None,
    filter_identity=False,
):
    """
    Returns a 0-arg callable that builds a fresh qDRIFT kernel per call.
    Each call re-samples the term indices.
    """
    validate_paulistrings(paulistrings)

    if filter_identity:
        identity = "I" * len(paulistrings[0])
        mask = [ps != identity for ps in paulistrings]
        paulistrings = [ps for ps, m in zip(paulistrings, mask) if m]
        coefficients = [c for c, m in zip(coefficients, mask) if m]

    tau, n_samples_eff = get_qdrift_parameters(
        coeffs=coefficients, t=t, eps=eps, n_samples=n_samples
    )

    def _make_kernel():
        sampled = sample_qdrift_indices(coefficients, n_samples_eff)
        return build_qdrift_kernel_instance(
            num_qubits=num_qubits,
            ref_qubits=ref_qubits,
            tau=tau,
            paulistrings=paulistrings,
            coefficients=coefficients,
            sampled_indices=sampled,
        )

    return _make_kernel


# ──────────────────────────────────────────────────────────────
# Number-preserving (topphatt) variants
# ──────────────────────────────────────────────────────────────


def build_number_preserving_qdrift_kernel_instance(
    *,
    num_qubits,
    ref_qubits,
    tau,
    encoding,
    sparse_indices,
    sparse_coeffs,
    sampled_indices,
):
    """Build a CUDA-Q kernel for one qDRIFT circuit (topphatt encoding)."""
    k = cudaq.make_kernel()
    q = k.qalloc(num_qubits)

    # Prepare HF reference state
    for qi, occ in enumerate(ref_qubits):
        if occ:
            k.x(q[qi])

    # qDRIFT product formula with number-preserving encoding
    for idx in sampled_indices:
        operator_index = sparse_indices[idx]
        if len(operator_index) == 2:
            pauli_words = encoding.edge_operator(
                operator_index, coeff=sparse_coeffs[idx]
            )
        elif len(operator_index) == 4:
            pauli_words = encoding.interaction_operator(
                operator_index, coeff=sparse_coeffs[idx]
            )
        else:
            continue

        # First-order Trotter decomposition of this term
        for word, coeff in pauli_words.items():
            angle = float(-np.sign(np.real(coeff))) * float(tau)
            k.exp_pauli(angle, q, word)

    k.mz(q)
    return k


def get_number_preserving_qdrift_kernel_instance_generator(
    num_qubits,
    ref_qubits,
    t,
    encoding,
    sparse_coeffs,
    sparse_indices,
    eps=None,
    n_samples=None,
):
    """
    Returns a 0-arg callable that builds a fresh number-preserving
    qDRIFT kernel per call.
    """
    tau, n_samples_eff = get_qdrift_parameters(
        coeffs=sparse_coeffs, t=t, eps=eps, n_samples=n_samples
    )

    def _make_kernel():
        sampled = sample_qdrift_indices(sparse_coeffs, n_samples_eff)
        return build_number_preserving_qdrift_kernel_instance(
            num_qubits=num_qubits,
            ref_qubits=ref_qubits,
            tau=tau,
            encoding=encoding,
            sparse_indices=sparse_indices,
            sparse_coeffs=sparse_coeffs,
            sampled_indices=sampled,
        )

    return _make_kernel


# ──────────────────────────────────────────────────────────────
# Sparse integral helpers
# ──────────────────────────────────────────────────────────────


def unravel_qdrift_indices(indices, n_modes):
    """Convert flat indices back to (i,j) or (i,j,k,l) tuples."""
    mode_indices = []
    for index in indices:
        if index < n_modes**2:
            mi = np.unravel_index(index, (n_modes, n_modes))
        else:
            mi = np.unravel_index(
                index - n_modes**2, (n_modes, n_modes, n_modes, n_modes)
            )
        mode_indices.append(tuple(int(idx) for idx in mi))
    return mode_indices


def to_sparse_form(one_e_coeffs, two_e_coeffs):
    """Convert dense 1e/2e integrals to sparse (indices, coeffs) form."""
    combined = np.concatenate((one_e_coeffs.flatten(), two_e_coeffs.flatten()))
    nonzero_mask = combined != 0
    flat_indices = np.where(nonzero_mask)[0]
    sparse_coeffs = combined[nonzero_mask]
    sparse_indices = unravel_qdrift_indices(
        flat_indices.tolist(), one_e_coeffs.shape[0]
    )
    return list(sparse_indices), sparse_coeffs.tolist()
