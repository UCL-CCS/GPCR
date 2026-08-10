# Copied from UCL-CSS/QSCI-NVIDIA/evoqsci

from abc import ABC, abstractmethod
from itertools import combinations
from math import comb

import numba as nb
import numpy as np
import symmer
from scipy.sparse.linalg import LinearOperator, eigsh

try:
    import cupy as cp  # type: ignore

    HAS_CUPY = cp.cuda.runtime.getDeviceCount() > 0
except Exception as e:
    cp = None
    HAS_CUPY = False
    raise e


####################################################################################
##################################### utils ########################################
####################################################################################


def measurement_strings_to_binary_array(
    measurements: list[str],
) -> np.ndarray[bool]:
    """
    Convert a list of measurement strings to a numpy array of boolean values.
    e.g. ["1100", "1010"] -> np.assary([[True, True, False, False], [True, False, True, False]])
    """
    measurement_array = np.array(
        list(map(lambda x: list(map(int, x)), measurements))
    ).astype(bool)
    return measurement_array


def filter_configs(
    configs: np.ndarray[bool],
    nelec: tuple[int, int],
    spin_masks: tuple[np.ndarray[bool], np.ndarray[bool]],
) -> np.ndarray[bool]:
    """filter configurations that are not in the correct particle/spin sector"""
    alph_mask = configs[:, spin_masks[0]].sum(axis=1) == nelec[0]
    beta_mask = configs[:, spin_masks[1]].sum(axis=1) == nelec[1]
    return configs[alph_mask & beta_mask]


def binary_strings_fixed_hamming_weight(
    n: int, k: int, max_num: int = np.inf
) -> np.ndarray[bool]:
    """
    Generate all binary strings of length n with k ones, up to max_configs.
    """
    if k < 0 or k > n:
        return np.empty((0, n), dtype=bool)
    if k == 0:
        return np.zeros((1, n), dtype=bool)
    if k == n:
        return np.ones((1, n), dtype=bool)
    # Calculate number of combinations: C(n,k) = n!/(k!(n-k)!)
    num_combinations = comb(n, k)
    num_combinations = min(num_combinations, max_num)
    result = np.zeros((num_combinations, n), dtype=bool)
    combs = combinations(range(n), k)
    # Generate all combinations of positions where we place k ones
    for idx in range(num_combinations):
        result[idx, list(next(combs))] = True
    return result


def get_electronic_configurations_alternating_spin_ab(
    nao: int, nelec: tuple[int, int], max_num_configs: int = np.inf
) -> np.ndarray[bool]:
    """Stored in alternating spin convention ababab... reorder columns if another order is desired.

    By default returns all configurations (FCI limit) but can be truncated with max_num_configs.
    """
    max_num = int(np.ceil(np.sqrt(max_num_configs)))
    alph_configs = binary_strings_fixed_hamming_weight(nao, nelec[0], max_num)
    beta_configs = binary_strings_fixed_hamming_weight(nao, nelec[1], max_num)
    configs = np.zeros((len(alph_configs) * len(beta_configs), 2 * nao), dtype=bool)
    for i in range(len(alph_configs)):
        for j in range(len(beta_configs)):
            configs[i * len(beta_configs) + j, 0::2] = alph_configs[i]
            configs[i * len(beta_configs) + j, 1::2] = beta_configs[j]
    return configs[:max_num_configs]


def validate_paulistrings(paulistrings: list[str], return_obj_array: bool = False):
    """ """
    n_terms = len(paulistrings)
    assert n_terms > 0, "Did not provide any Paulistrings."
    assert len(set(map(len, paulistrings))) == 1, (
        "Paulistrings defined over differing numbers of qubits."
    )
    paulistrings_obj_array = np.asarray(list(map(list, paulistrings)))
    assert set(paulistrings_obj_array.flatten().tolist()).issubset(
        {"I", "X", "Y", "Z"}
    ), "Provided a non-Pauli character, strings must consist of uppercase I, X, Y or Z."
    if return_obj_array:
        return paulistrings_obj_array


def string_to_symplectic(
    paulistrings: list[str],
) -> tuple[np.ndarray[bool], np.ndarray[bool]]:
    """ """
    paulistrings_obj_array = validate_paulistrings(paulistrings, return_obj_array=True)
    x_block = (paulistrings_obj_array == "X") | (paulistrings_obj_array == "Y")
    z_block = (paulistrings_obj_array == "Y") | (paulistrings_obj_array == "Z")
    return x_block, z_block


####################################################################################
################################ solvers / base ####################################
####################################################################################


class HamiltonianConfigurationSubspaceProjection(ABC, LinearOperator):
    def __init__(
        self,
        configs: np.ndarray[bool],
        x_block: np.ndarray[bool],
        z_block: np.ndarray[bool],
        coeffs: np.ndarray[complex],
    ) -> None:
        self.n_terms, self.n_qubits = configs.shape
        assert self.n_qubits < 64, (
            "Only implemented up to 63 qubits as uses uint64 to represent configurations."
        )
        # need to set these for scipy.sparse.linalg.eigsh:
        self.shape = self.n_terms, self.n_terms
        self.dtype = np.dtype(
            "float64"
        )  # This dtype will have a .char attribute 'd', as expected by scipy
        self.configs = configs
        self.x_block = x_block
        self.z_block = z_block
        self.coeffs = coeffs

    @abstractmethod
    def preprocess_data(self):
        raise NotImplementedError

    @abstractmethod
    def _matvec(self):
        raise NotImplementedError

    @classmethod
    def from_symmer(
        cls, operator: symmer.PauliwordOp, configs: symmer.QuantumState
    ) -> "HamiltonianConfigurationSubspaceProjection":
        from warnings import warn

        warn(
            "symmer functionality is being phased out", DeprecationWarning, stacklevel=2
        )
        return cls(
            configs.state_matrix.astype(bool),
            operator.X_block,
            operator.Z_block,
            operator.coeff_vec,
        )

    @classmethod
    def from_paulistrings(
        cls,
        paulistrings: list[str],
        coeffs: np.ndarray[complex],
        configs: np.ndarray[bool],
    ) -> "HamiltonianConfigurationSubspaceProjection":
        x_block, z_block = string_to_symplectic(list(paulistrings))
        configs = np.asarray(configs, dtype=bool)
        coeffs = np.asarray(coeffs, dtype=np.complex128)
        return cls(configs, x_block, z_block, coeffs)

    @classmethod
    def from_dictionary(
        cls, operator_dict: dict[str, complex], configs: np.ndarray[bool]
    ) -> "HamiltonianConfigurationSubspaceProjection":
        paulistrings, coeffs = zip(*operator_dict.items())
        return cls.from_paulistrings(paulistrings, coeffs, configs)

    def solve(self, k=1, tol=1e-8, v0=None) -> tuple[float, np.ndarray[float]]:
        if self.n_terms == 0:
            raise ValueError("Cannot solve with zero configurations")
        elif self.n_terms == 1:
            # in the case that only one config is provided, this will break scipy.sparse.linalg.eigsh
            # need to manually evaluate the single transition energy for this config
            return self._matvec(np.array([1.0]))[0], np.array([1.0])
        else:
            # Check if the operator is identically zero
            eigvals, eigvecs = eigsh(self, tol=tol, k=k, which="SA", v0=v0)
            if k == 1:
                return eigvals[0], eigvecs[:, 0]
            else:
                return eigvals, eigvecs


####################################################################################
############################ solvers / gpu / utils #################################
####################################################################################

# === Fast popcount kernel using CuPy's raw kernel for batch popcount ===
_popcount_kernel = cp.RawKernel(
    r"""
extern "C" __global__
void popcount64(const unsigned long long* input, int* out, int N)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < N) {
        unsigned long long x = input[idx];
        int count = 0;
        while (x) {
            count += x & 1ull;
            x >>= 1;
        }
        out[idx] = count;
    }
}
""",
    "popcount64",
)

# === Fast Hamiltonian matvec kernel - processes all (config, pauli) pairs in parallel ===
_hamiltonian_matvec_kernel = cp.RawKernel(
    r"""
#include <cuda_runtime.h>

// Fast popcount for uint64
__device__ inline int popcount64_device(unsigned long long x) {
    int count = 0;
    while (x) {
        count += x & 1ull;
        x >>= 1;
    }
    return count;
}

// Binary search in sorted array
__device__ inline int binary_search(const unsigned long long* arr, int n, unsigned long long target) {
    int left = 0, right = n - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target) return mid;
        if (arr[mid] < target) left = mid + 1;
        else right = mid - 1;
    }
    return -1;  // Not found
}

extern "C" __global__
void hamiltonian_matvec(
    const unsigned long long* config_ints,      // [n_terms] - configuration integers
    const unsigned long long* x_block,         // [n_pauli] - X block
    const unsigned long long* z_block,         // [n_pauli] - Z block
    const unsigned long long* y_mask,           // [n_pauli] - Y mask (x & z)
    const double2* coeffs,                     // [n_pauli] - coefficients (complex as double2)
    const double2* y_phase,                    // [n_pauli] - precomputed Y phase (complex as double2)
    const unsigned long long* config_ints_sorted, // [n_terms] - sorted configs for lookup
    const long long* sort_idx,                 // [n_terms] - mapping from sorted to original
    const double* v,                           // [n_terms] - input vector
    double* Hv,                                // [n_terms] - output vector (accumulated)
    int n_terms,
    int n_pauli
) {
    // Each thread processes one (config, pauli) pair
    int total_pairs = n_terms * n_pauli;
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx >= total_pairs) return;

    int config_idx = idx / n_pauli;
    int pauli_idx = idx % n_pauli;

    // Compute connection: config XOR x_block
    unsigned long long conn = config_ints[config_idx] ^ x_block[pauli_idx];

    // Binary search to find if connection exists
    int sorted_pos = binary_search(config_ints_sorted, n_terms, conn);
    if (sorted_pos == -1) return;  // Connection doesn't exist

    int conn_idx = sort_idx[sorted_pos];  // Map to original index

    // Compute Z sign: count bits where Z acts but X does not
    unsigned long long z_mask = z_block[pauli_idx] & ~x_block[pauli_idx];
    unsigned long long z_term = z_mask & conn;
    int z_count = popcount64_device(z_term);
    double z_sign = 1.0 - 2.0 * (z_count & 1);

    // Compute Y sign and phase
    unsigned long long y_mask_val = y_mask[pauli_idx];
    double2 y_phase_val = y_phase[pauli_idx];

    double y_sign = 1.0;
    if (y_mask_val != 0) {
        unsigned long long y_term_0 = y_mask_val & ~conn;
        int y_count_0 = popcount64_device(y_term_0);
        y_sign = 1.0 - 2.0 * (y_count_0 & 1);
    }

    // Get coefficient
    double2 coeff = coeffs[pauli_idx];

    // Compute phase: coeff * z_sign * y_sign * y_phase
    double phase_real = coeff.x * z_sign * y_sign * y_phase_val.x - coeff.y * z_sign * y_sign * y_phase_val.y;

    // Contribution: phase_real * v[conn_idx]
    double contrib = phase_real * v[conn_idx];

    // Atomic add to output
    atomicAdd(&Hv[config_idx], contrib);
}
""",
    "hamiltonian_matvec",
)


# === Highly optimized CSR matvec kernel ===
# Optimized for maximum memory bandwidth utilization
_optimized_csr_matvec_kernel = cp.RawKernel(
    r"""
extern "C" __global__
void optimized_csr_matvec(
    const int* __restrict__ row_ptr,      // [n_rows + 1] - CSR row pointers
    const int* __restrict__ col_ind,      // [nnz] - column indices
    const double* __restrict__ values,    // [nnz] - matrix values
    const double* __restrict__ x,          // [n_cols] - input vector
    double* __restrict__ y,                // [n_rows] - output vector
    int n_rows
) {
    // Each thread processes one row
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;

    int start = row_ptr[row];
    int end = row_ptr[row + 1];

    // Simple, efficient dot product
    double sum = 0.0;
    for (int i = start; i < end; i++) {
        sum += values[i] * x[col_ind[i]];
    }

    y[row] = sum;
}
""",
    "optimized_csr_matvec",
)


def _bitwise_count_gpu(x: "cp.ndarray") -> "cp.ndarray":
    """
    Fast vectorized 64-bit popcount using custom CUDA kernel.
    """
    N = int(x.size)
    out = cp.zeros(N, dtype=cp.int32)
    threads = 256
    blocks = (N + threads - 1) // threads
    _popcount_kernel((blocks,), (threads,), (x.ravel(), out, N))
    return out.reshape(x.shape)


def bitwise_count_gpu(x):
    # Vectorized popcount (Hamming weight) for 64-bit integers using cupy
    x = x - ((x >> 1) & cp.uint64(0x5555555555555555))
    x = (x & cp.uint64(0x3333333333333333)) + ((x >> 2) & cp.uint64(0x3333333333333333))
    x = (x + (x >> 4)) & cp.uint64(0x0F0F0F0F0F0F0F0F)
    x = x + (x >> 8)
    x = x + (x >> 16)
    x = x + (x >> 32)
    return x & cp.uint64(0x7F)


#########################################################################################
################## MEMORY-EFFICIENT BATCHED CSR BUILDER ##################
#########################################################################################


def build_csr_structure_batched_gpu(
    configs: np.ndarray[bool],
    x_block: np.ndarray[bool],
    z_block: np.ndarray[bool],
    coeffs: np.ndarray[complex],
    batch_size: int = 1000,
) -> tuple:
    """
    Build CSR structure using two-pass approach to minimize memory usage.
    Pass 1: Count non-zeros per row (process all batches, just count)
    Pass 2: Fill CSR structure (process all batches again, fill with exact allocation)

    This avoids accumulating all triplets in memory at once.

    Returns: (row_ptr, col_ind, values) all on GPU as CuPy arrays
    """
    n_terms, n_qubits = configs.shape
    n_pauli = x_block.shape[0]

    # Encode on CPU first (cheap)
    powers = 1 << np.flip(np.arange(n_qubits, dtype=np.uint64))
    config_ints = powers @ configs.T
    x_block_ints = powers @ x_block.T
    z_block_ints = powers @ z_block.T

    # Sort configs for fast lookup
    sort_idx = np.argsort(config_ints)
    config_ints_sorted = config_ints[sort_idx]

    # Move sorted configs to GPU
    config_ints_sorted_gpu = cp.asarray(config_ints_sorted, dtype=cp.uint64)
    sort_idx_gpu = cp.asarray(sort_idx, dtype=cp.int64)

    # Precompute Y masks and phases on CPU
    y_mask_ints = x_block_ints & z_block_ints
    powers_1j = np.array(
        [1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j], dtype=np.complex128
    )
    y_counts = np.array([int(mask).bit_count() for mask in y_mask_ints], dtype=np.int64)
    y_phases = powers_1j[y_counts & 3]

    # Move Pauli data to GPU
    x_block_gpu = cp.asarray(x_block_ints, dtype=cp.uint64)
    z_block_gpu = cp.asarray(z_block_ints, dtype=cp.uint64)
    y_mask_gpu = cp.asarray(y_mask_ints, dtype=cp.uint64)
    coeffs_gpu = cp.asarray(coeffs, dtype=cp.complex128)
    y_phases_gpu = cp.asarray(y_phases, dtype=cp.complex128)

    config_ints_gpu = cp.asarray(config_ints, dtype=cp.uint64)
    n_batches = (n_pauli + batch_size - 1) // batch_size

    # Process batches incrementally: aggregate each batch immediately, then merge
    # This avoids accumulating all triplets at once
    accumulated_rows = None
    accumulated_cols = None
    accumulated_values = None

    for batch_idx in range(n_batches):
        start_p = batch_idx * batch_size
        end_p = min(start_p + batch_size, n_pauli)
        n_pauli_batch = end_p - start_p

        x_batch = x_block_gpu[start_p:end_p]
        _z_batch = z_block_gpu[start_p:end_p]
        _y_mask_batch = y_mask_gpu[start_p:end_p]
        _coeffs_batch = coeffs_gpu[start_p:end_p]
        _y_phases_batch = y_phases_gpu[start_p:end_p]

        # Compute connections for this batch
        conf_mat = cp.broadcast_to(config_ints_gpu[:, None], (n_terms, n_pauli_batch))
        x_b = cp.broadcast_to(x_batch[None, :], (n_terms, n_pauli_batch))
        conf_conns = conf_mat ^ x_b
        conf_conns_flat = conf_conns.ravel()

        # Find valid connections
        loc = cp.searchsorted(config_ints_sorted_gpu, conf_conns_flat)
        mask_match = (loc < n_terms) & (config_ints_sorted_gpu[loc] == conf_conns_flat)

        if not bool(mask_match.any()):
            continue

        # Extract valid connections
        valid_ids = cp.nonzero(mask_match)[0]
        row_idx_v, local_p_idx_v = cp.divmod(valid_ids, n_pauli_batch)
        p_idx_v = local_p_idx_v + start_p

        loc_v = loc[mask_match]
        conn_vals_v = conf_conns_flat[mask_match]
        conn_map_v = sort_idx_gpu[loc_v]

        # Compute contributions
        coeff_v = coeffs_gpu[p_idx_v]
        z_mask_v = z_block_gpu[p_idx_v]
        y_mask_v = y_mask_gpu[p_idx_v]
        y_phase_v = y_phases_gpu[p_idx_v]

        z_term = (z_mask_v & ~x_block_gpu[p_idx_v]) & conn_vals_v
        z_counts = bitwise_count_gpu(z_term)
        z_sign = 1.0 - 2.0 * (z_counts & cp.uint64(1))

        y_term_0 = y_mask_v & ~conn_vals_v
        y_count_0 = bitwise_count_gpu(y_term_0)
        y_sign = 1.0 - 2.0 * (y_count_0 & cp.uint64(1))

        phase = coeff_v * z_sign * y_sign * y_phase_v
        values_v = phase.real.astype(cp.float64)

        # Aggregate this batch immediately (sort and dedupe)
        key_batch = row_idx_v.astype(cp.int64) * cp.int64(n_terms) + conn_map_v.astype(
            cp.int64
        )
        order_batch = cp.argsort(key_batch)

        key_sorted = key_batch[order_batch]
        rows_sorted = row_idx_v[order_batch]
        cols_sorted = conn_map_v[order_batch]
        vals_sorted = values_v[order_batch]

        # Dedupe within batch
        is_new_batch = cp.empty(len(key_sorted), dtype=cp.bool_)
        is_new_batch[0] = True
        is_new_batch[1:] = key_sorted[1:] != key_sorted[:-1]
        group_starts_batch = cp.nonzero(is_new_batch)[0]

        group_ids_batch = cp.cumsum(is_new_batch.astype(cp.int64)) - 1
        n_groups_batch = int(group_starts_batch.size)

        values_summed_batch = cp.zeros(n_groups_batch, dtype=cp.float64)
        segmented_sum_batch = cp.ElementwiseKernel(
            in_params="int64 gid, float64 val",
            out_params="raw float64 out",
            operation="atomicAdd(&out[gid], val);",
            name="segmented_sum_batch",
        )
        segmented_sum_batch(group_ids_batch, vals_sorted, values_summed_batch)

        rows_unique_batch = rows_sorted[group_starts_batch]
        cols_unique_batch = cols_sorted[group_starts_batch]

        # Merge with accumulated results
        if accumulated_rows is None:
            accumulated_rows = rows_unique_batch
            accumulated_cols = cols_unique_batch
            accumulated_values = values_summed_batch
        else:
            # Concatenate and merge
            rows_combined = cp.concatenate([accumulated_rows, rows_unique_batch])
            cols_combined = cp.concatenate([accumulated_cols, cols_unique_batch])
            vals_combined = cp.concatenate([accumulated_values, values_summed_batch])

            # Sort and dedupe combined
            key_combined = rows_combined.astype(cp.int64) * cp.int64(
                n_terms
            ) + cols_combined.astype(cp.int64)
            order_combined = cp.argsort(key_combined)

            key_sorted_combined = key_combined[order_combined]
            rows_sorted_combined = rows_combined[order_combined]
            cols_sorted_combined = cols_combined[order_combined]
            vals_sorted_combined = vals_combined[order_combined]

            is_new_combined = cp.empty(len(key_sorted_combined), dtype=cp.bool_)
            is_new_combined[0] = True
            is_new_combined[1:] = key_sorted_combined[1:] != key_sorted_combined[:-1]
            group_starts_combined = cp.nonzero(is_new_combined)[0]

            group_ids_combined = cp.cumsum(is_new_combined.astype(cp.int64)) - 1
            n_groups_combined = int(group_starts_combined.size)

            values_summed_combined = cp.zeros(n_groups_combined, dtype=cp.float64)
            segmented_sum_combined = cp.ElementwiseKernel(
                in_params="int64 gid, float64 val",
                out_params="raw float64 out",
                operation="atomicAdd(&out[gid], val);",
                name="segmented_sum_merge",
            )
            segmented_sum_combined(
                group_ids_combined, vals_sorted_combined, values_summed_combined
            )

            accumulated_rows = rows_sorted_combined[group_starts_combined]
            accumulated_cols = cols_sorted_combined[group_starts_combined]
            accumulated_values = values_summed_combined

    if accumulated_rows is None or len(accumulated_rows) == 0:
        row_ptr = cp.zeros(n_terms + 1, dtype=cp.int32)
        col_ind = cp.array([], dtype=cp.int32)
        values = cp.array([], dtype=cp.float64)
        return row_ptr, col_ind, values

    # Build final CSR
    row_counts = cp.bincount(accumulated_rows.astype(cp.int32), minlength=n_terms)
    row_ptr = cp.empty(n_terms + 1, dtype=cp.int32)
    row_ptr[0] = 0
    row_ptr[1:] = cp.cumsum(row_counts).astype(cp.int32)

    # Sort by row, then col
    sort_key = accumulated_rows.astype(cp.int64) * cp.int64(
        n_terms
    ) + accumulated_cols.astype(cp.int64)
    final_order = cp.argsort(sort_key)

    col_ind = accumulated_cols[final_order].astype(cp.int32)
    values = accumulated_values[final_order]

    return row_ptr, col_ind, values


#########################################################################################
################## SPEED EFFICIENT CONFIGURATION CONNECTION DATA UTILS (GPU) ##################
#########################################################################################


def get_matvec_connection_data_gpu(
    configs: np.ndarray[bool],
    x_block: np.ndarray[bool],
    z_block: np.ndarray[bool],
    coeffs: np.ndarray[complex],
) -> tuple:
    """
    Returns flat arrays for all connections and matrix elements for GPU matvecs.

    All heavy lifting (connection discovery and transition evaluation)
    is done on the GPU using CuPy.
    """
    n_terms, n_qubits = configs.shape

    # Move inputs to GPU
    configs_gpu = cp.asarray(configs, dtype=cp.uint8)
    x_block_gpu = cp.asarray(x_block, dtype=cp.uint8)
    z_block_gpu = cp.asarray(z_block, dtype=cp.uint8)
    coeffs_gpu = cp.asarray(coeffs, dtype=cp.complex128)

    # Encode bitstrings as uint64 integers on GPU
    powers_gpu = cp.left_shift(
        cp.ones(n_qubits, dtype=cp.uint64),
        cp.flip(cp.arange(n_qubits, dtype=cp.uint64)),
    )
    config_ints = (cp.sum(configs_gpu * powers_gpu, axis=1)).astype(cp.uint64)
    x_block_ints = (cp.sum(x_block_gpu * powers_gpu, axis=1)).astype(cp.uint64)
    z_block_ints = (cp.sum(z_block_gpu * powers_gpu, axis=1)).astype(cp.uint64)

    n_pauli = x_block_ints.size

    # Prepare sorted list of configurations for fast membership and index lookup
    sort_idx = cp.argsort(config_ints)
    config_ints_sorted = config_ints[sort_idx]

    # All potential connections: shape (n_terms, n_pauli)
    conf_mat = cp.broadcast_to(config_ints[:, None], (n_terms, n_pauli))
    x_b = cp.broadcast_to(x_block_ints[None, :], (n_terms, n_pauli))
    _z_b = cp.broadcast_to(z_block_ints[None, :], (n_terms, n_pauli))
    conf_conns_all = conf_mat ^ x_b

    # Flatten for a single global searchsorted
    conf_conns_flat = conf_conns_all.ravel()

    # Map each candidate connection to a configuration index (if it exists)
    loc = cp.searchsorted(config_ints_sorted, conf_conns_flat)
    mask_match = (loc < n_terms) & (config_ints_sorted[loc] == conf_conns_flat)

    if not bool(mask_match.any()):
        # No non-zero connections in the chosen subspace
        empty_vec = cp.asarray([], dtype=cp.uint64)
        empty_cplx = cp.asarray([], dtype=cp.complex128)
        array_pos_indices = cp.zeros(n_terms + 1, dtype=cp.uint64)
        return empty_vec, empty_cplx, array_pos_indices

    # Indices of valid (conf, pauli) pairs
    valid_ids = cp.nonzero(mask_match)[0]
    row_idx_v, p_idx_v = cp.divmod(valid_ids, n_pauli)

    # Map each connection value to the corresponding configuration index
    conn_sorted_pos = loc[mask_match]
    conn_map_v = sort_idx[conn_sorted_pos]
    conn_vals_v = conf_conns_flat[mask_match]

    # Gather Pauli term data for these pairs
    coeff_v = coeffs_gpu[p_idx_v]
    x_b_v = x_block_ints[p_idx_v]
    z_b_v = z_block_ints[p_idx_v]
    y_mask = x_b_v & z_b_v

    # Precompute ij powers on GPU: [1, 1j, -1, -1j]
    ij_powers = cp.array(
        [1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j],
        dtype=cp.complex128,
    )

    # Z-phase: depends on (Z & ~X) bits that are 1 in the connection
    z_term = (z_b_v & ~x_b_v) & conn_vals_v
    z_counts = bitwise_count_gpu(z_term)
    z_sign = 1.0 - 2.0 * (z_counts & cp.uint64(1))

    # Y-phase and sign
    y_counts = bitwise_count_gpu(y_mask)
    y_phase = ij_powers[(y_counts & cp.uint64(3)).astype(cp.int64)]
    y_count_0 = bitwise_count_gpu(y_mask & ~conn_vals_v)
    y_sign = 1.0 - 2.0 * (y_count_0 & cp.uint64(1))

    # Contribution from each (row, conn, pauli) triple
    contrib = coeff_v * z_sign * y_sign * y_phase  # complex128

    # We now have an "edge list" defined by (row_idx_v, conn_map_v, contrib).
    # Multiple Pauli terms can lead to the same (row, conn); we must sum them.

    # Build a composite key to group by (row_idx, conn_idx)
    key = row_idx_v.astype(cp.int64) * cp.int64(n_terms) + conn_map_v.astype(cp.int64)
    order = cp.argsort(key)

    key_sorted = key[order]
    row_sorted = row_idx_v[order]
    conn_sorted = conn_map_v[order]
    contrib_sorted = contrib[order]

    # Identify group starts
    is_new_group = cp.empty_like(key_sorted, dtype=cp.bool_)
    is_new_group[0] = True
    is_new_group[1:] = key_sorted[1:] != key_sorted[:-1]
    group_start_idx = cp.nonzero(is_new_group)[0]

    n_groups = int(group_start_idx.size)

    # Row and column index per group (connection)
    row_group = row_sorted[group_start_idx]
    conn_group = conn_sorted[group_start_idx]

    # Map each element to its group id via prefix sum
    group_ids = cp.cumsum(is_new_group.astype(cp.int64)) - 1  # 0..n_groups-1

    # Segmented sum of complex contributions per group using atomic adds
    real_group = cp.zeros(n_groups, dtype=cp.float64)
    imag_group = cp.zeros(n_groups, dtype=cp.float64)

    segmented_sum_kernel = cp.ElementwiseKernel(
        in_params="int64 gid, complex128 val",
        out_params="raw float64 real_out, raw float64 imag_out",
        operation="""
            atomicAdd(&real_out[gid], (double)real(val));
            atomicAdd(&imag_out[gid], (double)imag(val));
        """,
        name="segmented_sum_complex",
    )

    segmented_sum_kernel(group_ids, contrib_sorted, real_group, imag_group)

    transitions_vector = (real_group + 1j * imag_group).astype(cp.complex128)
    connections_vector = conn_group.astype(cp.uint64)

    # Build CSR row pointer array on GPU
    counts_per_row = cp.bincount(row_group, minlength=n_terms).astype(cp.uint64)
    array_pos_indices = cp.empty(n_terms + 1, dtype=cp.uint64)
    array_pos_indices[0] = cp.uint64(0)
    array_pos_indices[1:] = cp.cumsum(counts_per_row)

    return connections_vector, transitions_vector, array_pos_indices


@nb.njit(
    nb.types.Array(nb.types.float64, 1, "C")(
        nb.types.Array(nb.types.float64, 1, "C"),
        nb.types.Array(nb.types.uint64, 1, "C"),
        nb.types.Array(nb.types.complex128, 1, "C"),
        nb.types.Array(nb.types.uint64, 1, "C"),
    ),
    fastmath=True,
    inline="always",
    parallel=True,
)
def apply_hamiltonian_from_connection_data_gpu(
    v, connections_data, transitions_data, array_pos_indices
):
    v_out = np.empty_like(v)
    for ind in nb.prange(v.shape[0]):
        start, end = array_pos_indices[ind], array_pos_indices[ind + 1]
        v_out[ind] = np.sum(
            v[connections_data[start:end]] * transitions_data[start:end].real
        )
    return v_out


####################################################################################
################## MEMORY EFFICIENT HAMILTONIAN APPLICATION (GPU) ##################
####################################################################################


@cp.fuse()
def _z_sign(z_term):
    # Efficient fused operation for z_sign
    return 1.0 - 2.0 * (z_term & 1)


@cp.fuse()
def _y_sign(y_count_0):
    # Efficient fused operation for y_sign
    return 1.0 - 2.0 * (y_count_0 & 1)


def apply_hamiltonian_on_the_fly_gpu(
    v: np.ndarray[np.float64],
    config_ints: np.ndarray[np.uint64],
    x_block_ints: np.ndarray[np.uint64],
    z_block_ints: np.ndarray[np.uint64],
    coeffs: np.ndarray[np.complex128],
    powers_1j: np.ndarray[np.complex128],
    config_ints_sorted: np.ndarray[np.uint64] | None = None,
    sort_idx: np.ndarray[np.int64] | None = None,
) -> np.ndarray[np.float64]:
    """
    Highly GPU-optimized Hamiltonian application. All logic is performed using CuPy
    and fused elementwise operations. Custom popcount kernel is used.
    """
    # Move core data to GPU
    v_cp = cp.asarray(v, dtype=cp.float64)
    config_ints_cp = cp.asarray(config_ints, dtype=cp.uint64)
    x_block_cp = cp.asarray(x_block_ints, dtype=cp.uint64)
    z_block_cp = cp.asarray(z_block_ints, dtype=cp.uint64)
    coeffs_cp = cp.asarray(coeffs, dtype=cp.complex128)
    powers_1j_cp = cp.asarray(powers_1j, dtype=cp.complex128)

    n_terms = int(config_ints_cp.size)
    n_pauli = int(x_block_cp.size)

    # Prepare sorted config list for fast lookup
    if config_ints_sorted is None or sort_idx is None:
        sort_idx_np = np.argsort(config_ints)
        config_ints_sorted_np = config_ints[sort_idx_np]
    else:
        sort_idx_np = sort_idx
        config_ints_sorted_np = config_ints_sorted

    config_ints_sorted_cp = cp.asarray(config_ints_sorted_np, dtype=cp.uint64)
    sort_idx_cp = cp.asarray(sort_idx_np, dtype=cp.int64)

    # All possible connections: (n_terms, n_pauli)
    conf_mat = cp.broadcast_to(config_ints_cp[:, None], (n_terms, n_pauli))
    x_b = cp.broadcast_to(x_block_cp[None, :], (n_terms, n_pauli))
    _z_b = cp.broadcast_to(z_block_cp[None, :], (n_terms, n_pauli))
    conf_conns_all = conf_mat ^ x_b

    # Flatten for single large searchsorted
    conf_conns_flat = conf_conns_all.ravel()

    # Map each potential connection to a config index
    loc = cp.searchsorted(config_ints_sorted_cp, conf_conns_flat)
    mask_match = (loc < n_terms) & (config_ints_sorted_cp[loc] == conf_conns_flat)
    if not bool(mask_match.any()):
        return cp.asnumpy(cp.zeros_like(v_cp))

    # The valid indices
    loc_v = loc[mask_match]
    conn_vals_v = conf_conns_flat[mask_match]

    # Flat indices for source row and Pauli term
    row_idx_v, p_idx_v = cp.divmod(
        cp.arange(conf_mat.size, dtype=cp.int64)[mask_match], n_pauli
    )
    conn_map_v = sort_idx_cp[loc_v]

    # Use take for fast array access
    coeff = coeffs_cp.take(p_idx_v)
    x_b_1d = x_block_cp.take(p_idx_v)
    z_b_1d = z_block_cp.take(p_idx_v)
    y_mask = x_b_1d & z_b_1d

    # Compute z_term and signs/phase
    z_term = (z_b_1d & ~x_b_1d) & conn_vals_v
    z_sign = _z_sign(_bitwise_count_gpu(z_term))  # fused

    y_count = _bitwise_count_gpu(y_mask)
    y_phase = powers_1j_cp[(y_count & 3).astype(cp.int64)]

    y_count_0 = _bitwise_count_gpu(y_mask & ~conn_vals_v)
    y_sign = _y_sign(y_count_0)  # fused

    # Contribution for each connection
    v_conn = v_cp[conn_map_v]
    contrib_real = (coeff * z_sign * y_sign * y_phase).real.astype(cp.float64)

    # All heavy work above is highly parallel and kernels are fused.

    weighted = contrib_real * v_conn

    # Reduction per row (origin configuration) - efficient and parallel
    Hv_cp = cp.zeros(n_terms, dtype=cp.float64)
    cp.ElementwiseKernel(
        in_params="int64 row, float64 val",
        out_params="raw float64 out",
        operation="atomicAdd(&out[row], val);",
        name="row_atomic_sum",
    )(row_idx_v, weighted, Hv_cp)

    return cp.asnumpy(Hv_cp)


####################################################################################
############################ solvers / gpu / single ################################
####################################################################################


class HamiltonianConfigurationSubspaceProjectionSpeedEfficientGPU(
    HamiltonianConfigurationSubspaceProjection
):
    def __init__(
        self,
        configs: np.ndarray[bool],
        x_block: np.ndarray[bool],
        z_block: np.ndarray[bool],
        coeffs: np.ndarray[complex],
        parallel: bool = True,
    ) -> None:
        super().__init__(configs, x_block, z_block, coeffs)
        self.parallel = parallel
        self.preprocess_data()

    def preprocess_data(self):
        # precompute all of this data for input into the hamiltonian application function:
        self.connections_data, self.transitions_data, self.array_pos_indices = (
            get_matvec_connection_data_gpu(
                self.configs, self.x_block, self.z_block, self.coeffs
            )
        )
        # Move GPU arrays to CPU (numpy) and convert to correct types for numba input
        # Ensure correct types: nb.uint64[:], nb.complex128[:], nb.uint64[:]
        self.connections_data = np.ascontiguousarray(
            self.connections_data.get().astype(np.uint64)
        )
        self.transitions_data = np.ascontiguousarray(
            self.transitions_data.get().astype(np.complex128)
        )
        self.array_pos_indices = np.ascontiguousarray(
            self.array_pos_indices.get().astype(np.uint64)
        )

    def _matvec(self, v: np.ndarray[float]) -> np.ndarray[float]:
        return apply_hamiltonian_from_connection_data_gpu(
            v, self.connections_data, self.transitions_data, self.array_pos_indices
        )


class HamiltonianConfigurationSubspaceProjectionSpeedEfficientGPU2(
    HamiltonianConfigurationSubspaceProjection
):
    """
    GPU-backed memory-efficient solver: computes connectivity and transition
    contributions on the fly using CuPy, without storing large connection
    dictionaries on the CPU.
    """

    def __init__(
        self,
        configs: np.ndarray[bool],
        x_block: np.ndarray[bool],
        z_block: np.ndarray[bool],
        coeffs: np.ndarray[complex],
    ) -> None:
        if not HAS_CUPY:
            raise ImportError(
                "CuPy is not available; the GPU solver cannot be used. "
                "Install `cupy` matching your CUDA/CUDA-Q environment."
            )
        super().__init__(configs, x_block, z_block, coeffs)
        self.preprocess_data()

    def preprocess_data(self):
        # Encode configurations and Pauli blocks as uint64 integers on CPU
        powers = 1 << np.flip(np.arange(self.n_qubits, dtype=np.uint64))
        self.config_ints = powers @ self.configs.T
        self.x_block_ints = powers @ self.x_block.T
        self.z_block_ints = powers @ self.z_block.T
        self.powers_1j = np.array(
            [1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j],
            dtype=np.complex128,
        )
        # Precompute sorted indices for fast membership tests (CPU)
        self.config_ints_sorted = np.sort(self.config_ints)
        self.config_sort_idx = np.argsort(self.config_ints)

        # === GPU precomputation ===
        # Move operator data to GPU once and build all structural connectivity data.
        # This avoids repeatedly transferring and recomputing static data in each matvec.

        # Core operator data on GPU
        self._config_ints_cp = cp.asarray(self.config_ints, dtype=cp.uint64)
        self._x_block_cp = cp.asarray(self.x_block_ints, dtype=cp.uint64)
        self._z_block_cp = cp.asarray(self.z_block_ints, dtype=cp.uint64)
        self._coeffs_cp = cp.asarray(self.coeffs, dtype=cp.complex128)
        self._powers_1j_cp = cp.asarray(self.powers_1j, dtype=cp.complex128)

        # Sorted configuration mapping on GPU
        self._config_ints_sorted_cp = cp.asarray(
            self.config_ints_sorted, dtype=cp.uint64
        )
        self._sort_idx_cp = cp.asarray(self.config_sort_idx, dtype=cp.int64)

        self._n_terms_gpu = int(self._config_ints_cp.size)
        self._n_pauli_gpu = int(self._x_block_cp.size)

        # All possible connections: shape (n_terms, n_pauli)
        conf_mat = cp.broadcast_to(
            self._config_ints_cp[:, None], (self._n_terms_gpu, self._n_pauli_gpu)
        )
        x_b = cp.broadcast_to(
            self._x_block_cp[None, :], (self._n_terms_gpu, self._n_pauli_gpu)
        )
        _z_b = cp.broadcast_to(
            self._z_block_cp[None, :], (self._n_terms_gpu, self._n_pauli_gpu)
        )
        conf_conns_all = conf_mat ^ x_b

        # Flatten for single large searchsorted
        conf_conns_flat = conf_conns_all.ravel()

        # Map each potential connection to a configuration index
        loc = cp.searchsorted(self._config_ints_sorted_cp, conf_conns_flat)
        mask_match = (loc < self._n_terms_gpu) & (
            self._config_ints_sorted_cp[loc] == conf_conns_flat
        )

        if not bool(mask_match.any()):
            # No non-zero connections in the chosen subspace; store sentinels and exit early.
            self._row_idx_v = None
            self._conn_map_v = None
            self._contrib_real = None
            self._row_atomic_sum_kernel = None
            return

        # Indices of valid (row, pauli) pairs
        loc_v = loc[mask_match]
        conn_vals_v = conf_conns_flat[mask_match]

        flat_indices = cp.arange(conf_mat.size, dtype=cp.int64)[mask_match]
        row_idx_v, p_idx_v = cp.divmod(flat_indices, self._n_pauli_gpu)
        conn_map_v = self._sort_idx_cp[loc_v]

        # Gather Pauli term data for these pairs
        coeff = self._coeffs_cp.take(p_idx_v)
        x_b_1d = self._x_block_cp.take(p_idx_v)
        z_b_1d = self._z_block_cp.take(p_idx_v)
        y_mask = x_b_1d & z_b_1d

        # Compute z_term and signs/phase (operator-only; independent of v)
        z_term = (z_b_1d & ~x_b_1d) & conn_vals_v
        z_sign = _z_sign(_bitwise_count_gpu(z_term))

        y_count = _bitwise_count_gpu(y_mask)
        y_phase = self._powers_1j_cp[(y_count & 3).astype(cp.int64)]

        y_count_0 = _bitwise_count_gpu(y_mask & ~conn_vals_v)
        y_sign = _y_sign(y_count_0)

        # Real-valued contribution per (row, conn, pauli) triple
        contrib_real = (coeff * z_sign * y_sign * y_phase).real.astype(cp.float64)

        # Store precomputed GPU data for fast matvec application
        self._row_idx_v = row_idx_v
        self._conn_map_v = conn_map_v
        self._contrib_real = contrib_real

        # Pre-build reduction kernel to avoid recreating it on every matvec
        self._row_atomic_sum_kernel = cp.ElementwiseKernel(
            in_params="int64 row, float64 val",
            out_params="raw float64 out",
            operation="atomicAdd(&out[row], (double)val);",
            name="row_atomic_sum_on_the_fly",
        )

    def _matvec(self, v: np.ndarray[float]) -> np.ndarray[float]:
        # Handle the trivial case where there are no non-zero connections.
        # if self._row_idx_v is None or self._conn_map_v is None or self._contrib_real is None:
        #     return np.zeros_like(v)

        # Upload the current vector and apply the precomputed operator structure.
        v_cp = cp.asarray(v, dtype=cp.float64)
        v_conn = v_cp[self._conn_map_v]
        weighted = self._contrib_real * v_conn

        Hv_cp = cp.zeros(self._n_terms_gpu, dtype=cp.float64)
        self._row_atomic_sum_kernel(self._row_idx_v, weighted, Hv_cp)

        return cp.asnumpy(Hv_cp)


class HamiltonianConfigurationSubspaceProjectionMemoryEfficientGPU(
    HamiltonianConfigurationSubspaceProjection
):
    """
    GPU-backed memory-efficient solver: computes connectivity and transition
    contributions on the fly using CuPy, without storing large connection
    dictionaries on the CPU.
    """

    def __init__(
        self,
        configs: np.ndarray[bool],
        x_block: np.ndarray[bool],
        z_block: np.ndarray[bool],
        coeffs: np.ndarray[complex],
    ) -> None:
        if not HAS_CUPY:
            raise ImportError(
                "CuPy is not available; the GPU solver cannot be used. "
                "Install `cupy` matching your CUDA/CUDA-Q environment."
            )
        super().__init__(configs, x_block, z_block, coeffs)
        self.preprocess_data()

    def preprocess_data(self):
        """
        Precompute operator data once and keep it resident on the GPU.
        The matvec processes Pauli terms in batches to balance GPU utilization
        with memory efficiency. This avoids the overhead of many small kernel
        launches while keeping memory usage bounded.
        """
        # Encode configurations and Pauli blocks as uint64 integers on CPU
        powers = 1 << np.flip(np.arange(self.n_qubits, dtype=np.uint64))
        self.config_ints = powers @ self.configs.T
        self.x_block_ints = powers @ self.x_block.T
        self.z_block_ints = powers @ self.z_block.T
        self.powers_1j = np.array(
            [1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j],
            dtype=np.complex128,
        )
        # Precompute sorted indices for fast membership tests (CPU)
        self.config_ints_sorted = np.sort(self.config_ints)
        self.config_sort_idx = np.argsort(self.config_ints)

        # Move operator data to GPU once
        self._config_ints_cp = cp.asarray(self.config_ints, dtype=cp.uint64)
        self._x_block_cp = cp.asarray(self.x_block_ints, dtype=cp.uint64)
        self._z_block_cp = cp.asarray(self.z_block_ints, dtype=cp.uint64)
        self._coeffs_cp = cp.asarray(self.coeffs, dtype=cp.complex128)
        self._powers_1j_cp = cp.asarray(self.powers_1j, dtype=cp.complex128)

        # Sorted configuration mapping on GPU
        self._config_ints_sorted_cp = cp.asarray(
            self.config_ints_sorted, dtype=cp.uint64
        )
        self._sort_idx_cp = cp.asarray(self.config_sort_idx, dtype=cp.int64)

        self._n_terms_gpu = int(self._config_ints_cp.size)
        self._n_pauli_gpu = int(self._x_block_cp.size)

        # Per-Pauli static masks (CPU and GPU) to avoid recomputing them
        # inside each matvec.
        y_mask_cpu = self.x_block_ints & self.z_block_ints  # where Y acts
        z_mask_cpu = self.z_block_ints & ~self.x_block_ints  # where "pure" Z acts

        # Precompute constant Y phase per Pauli term on CPU
        y_counts_cpu = np.array(
            [int(int(mask).bit_count()) for mask in y_mask_cpu], dtype=np.int64
        )
        y_phase_cpu = self.powers_1j[(y_counts_cpu & 3).astype(np.int64)]

        self._y_mask_cp = cp.asarray(y_mask_cpu, dtype=cp.uint64)
        self._z_mask_cp = cp.asarray(z_mask_cpu, dtype=cp.uint64)
        self._y_phase_cp = cp.asarray(y_phase_cpu, dtype=cp.complex128)

        # Determine optimal batch size based on available GPU memory
        # For A100 80GB, we can be much more aggressive with batch sizes
        # Each batch creates (n_terms, batch_size) arrays
        # Estimate: n_terms * batch_size * 8 bytes (uint64) for connectivity
        # Use larger batches for better GPU utilization
        try:
            mempool = cp.get_default_memory_pool()
            total_mem = mempool.get_limit()
            # Use up to 20% of total GPU memory per batch for large problems
            # This allows us to process much larger batches
            max_batch_mem = min(total_mem // 5, 16 * 1024**3)  # Max 16GB per batch
            estimated_batch_size = max(100, max_batch_mem // (self._n_terms_gpu * 8))
        except Exception as e:
            print(f"Failed to estimate batch size: {e}")
            # Default to larger batch size for A100-class GPUs
            estimated_batch_size = 2000

        # Use much larger batch sizes: at least 100, can go up to 10000+
        # This maximizes GPU utilization by processing more work per kernel launch
        self._batch_size = max(100, min(10000, estimated_batch_size))

        # Reduction kernel reused across matvec calls
        self._row_atomic_sum_kernel = cp.ElementwiseKernel(
            in_params="int64 row, float64 val",
            out_params="raw float64 out",
            operation="atomicAdd(&out[row], (double)val);",
            name="row_atomic_sum_on_the_fly",
        )

    def _matvec(self, v: np.ndarray[float]) -> np.ndarray[float]:
        """
        Apply H to v using a custom CUDA kernel that processes (config, pauli) pairs
        in parallel. For large problems, processes in batches to stay within CUDA limits.
        """
        # Upload the current vector
        v_cp = cp.asarray(v, dtype=cp.float64)
        Hv_cp = cp.zeros(self._n_terms_gpu, dtype=cp.float64)

        # Convert complex to double2 view for kernel
        coeffs_double2 = self._coeffs_cp.view(cp.float64).reshape(self._n_pauli_gpu, 2)
        y_phase_double2 = self._y_phase_cp.view(cp.float64).reshape(
            self._n_pauli_gpu, 2
        )

        # Determine if we need batching
        total_pairs = int(self._n_terms_gpu) * int(self._n_pauli_gpu)
        threads_per_block = 256
        max_blocks_1d = 65535  # CUDA limit for 1D grid
        max_pairs_per_launch = max_blocks_1d * threads_per_block

        if total_pairs <= max_pairs_per_launch:
            # Single kernel launch is sufficient
            blocks = int((total_pairs + threads_per_block - 1) // threads_per_block)
            _hamiltonian_matvec_kernel(
                (blocks,),
                (threads_per_block,),
                (
                    self._config_ints_cp,  # config_ints
                    self._x_block_cp,  # x_block
                    self._z_block_cp,  # z_block
                    self._y_mask_cp,  # y_mask
                    coeffs_double2,  # coeffs (as double2)
                    y_phase_double2,  # y_phase (as double2)
                    self._config_ints_sorted_cp,  # config_ints_sorted
                    self._sort_idx_cp,  # sort_idx
                    v_cp,  # v
                    Hv_cp,  # Hv (output)
                    self._n_terms_gpu,  # n_terms
                    self._n_pauli_gpu,  # n_pauli
                ),
            )
        else:
            # Process in batches: iterate over Pauli terms in chunks
            # This keeps memory usage bounded while handling large problems
            pairs_per_batch = max_pairs_per_launch
            pauli_per_batch = max(1, pairs_per_batch // self._n_terms_gpu)

            n_batches = (self._n_pauli_gpu + pauli_per_batch - 1) // pauli_per_batch

            for batch_idx in range(n_batches):
                start_pauli = batch_idx * pauli_per_batch
                end_pauli = min(start_pauli + pauli_per_batch, self._n_pauli_gpu)
                n_pauli_batch = end_pauli - start_pauli

                # Extract batch of Pauli data
                x_block_batch = self._x_block_cp[start_pauli:end_pauli]
                _z_block_batch = self._z_block_cp[start_pauli:end_pauli]
                _y_mask_batch = self._y_mask_cp[start_pauli:end_pauli]

                # Use elementwise operations for this batch
                # Broadcast configs and batch Pauli terms
                conf_mat = cp.broadcast_to(
                    self._config_ints_cp[:, None], (self._n_terms_gpu, n_pauli_batch)
                )
                x_b = cp.broadcast_to(
                    x_block_batch[None, :], (self._n_terms_gpu, n_pauli_batch)
                )
                conf_conns = conf_mat ^ x_b
                conf_conns_flat = conf_conns.ravel()

                # Find valid connections
                loc = cp.searchsorted(self._config_ints_sorted_cp, conf_conns_flat)
                mask_match = (loc < self._n_terms_gpu) & (
                    self._config_ints_sorted_cp[loc] == conf_conns_flat
                )

                if not bool(mask_match.any()):
                    continue

                # Process valid connections
                valid_ids = cp.nonzero(mask_match)[0]
                row_idx_v, local_p_idx_v = cp.divmod(valid_ids, n_pauli_batch)
                p_idx_v = local_p_idx_v + start_pauli  # Global Pauli index

                loc_v = loc[mask_match]
                conn_vals_v = conf_conns_flat[mask_match]
                conn_map_v = self._sort_idx_cp[loc_v]

                # Compute contributions
                coeff_v = self._coeffs_cp[p_idx_v]
                z_mask_v = self._z_mask_cp[p_idx_v]
                y_mask_v = self._y_mask_cp[p_idx_v]
                y_phase_v = self._y_phase_cp[p_idx_v]

                z_term = (z_mask_v & ~self._x_block_cp[p_idx_v]) & conn_vals_v
                z_sign = _z_sign(_bitwise_count_gpu(z_term))

                y_term_0 = y_mask_v & ~conn_vals_v
                y_count_0 = _bitwise_count_gpu(y_term_0)
                y_sign = _y_sign(y_count_0)

                phase = coeff_v * z_sign * y_sign * y_phase_v
                contrib_real = phase.real.astype(cp.float64)

                v_conn = v_cp[conn_map_v]
                weighted = contrib_real * v_conn

                # Accumulate using atomic operations
                self._row_atomic_sum_kernel(row_idx_v, weighted, Hv_cp)

        return cp.asnumpy(Hv_cp)


class HamiltonianConfigurationSubspaceProjectionBalancedGPU(
    HamiltonianConfigurationSubspaceProjection
):
    """
    Balanced speed/memory GPU solver: Precomputes full CSR matrix structure once, then uses
    highly optimized CSR matvec kernel for maximum performance.

    Key optimizations:
    - Full CSR structure precomputed on GPU (stays on GPU)
    - Optimized CSR matvec kernel with __ldg (read-only cache) hints
    - No repeated connection discovery or lookup overhead
    - Maximum GPU memory bandwidth utilization
    """

    def __init__(
        self,
        configs: np.ndarray[bool],
        x_block: np.ndarray[bool],
        z_block: np.ndarray[bool],
        coeffs: np.ndarray[complex],
    ) -> None:
        if not HAS_CUPY:
            raise ImportError(
                "CuPy is not available; the GPU solver cannot be used. "
                "Install `cupy` matching your CUDA/CUDA-Q environment."
            )
        super().__init__(configs, x_block, z_block, coeffs)
        self.preprocess_data()

    def preprocess_data(self):
        """
        Precompute full CSR matrix structure on GPU once using batched approach.
        This avoids materializing the full (n_terms, n_pauli) matrix.
        """
        # Determine optimal batch size based on available GPU memory
        # Aim to use at most 50% of available GPU memory for temporary arrays
        try:
            mempool = cp.get_default_memory_pool()
            free_mem = mempool.get_limit() - mempool.used_bytes()
            # Each batch creates (n_terms, batch_size) arrays
            # Estimate: n_terms * batch_size * 8 bytes (uint64) for connectivity
            max_batch_mem = free_mem // 2  # Use at most 50% of free memory
            estimated_batch_size = max(
                100, min(5000, max_batch_mem // (self.n_terms * 8))
            )
        except Exception as e:
            print(f"Failed to estimate batch size: {e}")
            estimated_batch_size = 1000  # Safe default

        # Use batched CSR builder to avoid memory issues
        row_ptr, col_ind, values = build_csr_structure_batched_gpu(
            self.configs,
            self.x_block,
            self.z_block,
            self.coeffs,
            batch_size=int(estimated_batch_size),
        )

        self._row_ptr_gpu = row_ptr
        self._col_ind_gpu = col_ind
        self._values_gpu = values
        self._nnz = int(col_ind.size)
        self._n_terms_gpu = self.n_terms

        # Ensure arrays are contiguous for optimal kernel performance
        self._row_ptr_gpu = cp.ascontiguousarray(self._row_ptr_gpu)
        self._col_ind_gpu = cp.ascontiguousarray(self._col_ind_gpu)
        self._values_gpu = cp.ascontiguousarray(self._values_gpu)

    def _matvec(self, v: np.ndarray[float]) -> np.ndarray[float]:
        """
        Apply H to v using optimized CSR matvec kernel.
        This is extremely fast as it's just a single optimized kernel launch.
        """
        # Upload input vector (minimal overhead)
        v_cp = cp.asarray(v, dtype=cp.float64)
        v_cp = cp.ascontiguousarray(v_cp)  # Ensure contiguous for __ldg

        # Output vector
        Hv_cp = cp.zeros(self._n_terms_gpu, dtype=cp.float64)

        # Launch optimized CSR matvec kernel
        # Use many threads per block for better occupancy
        threads_per_block = 256
        blocks = (self._n_terms_gpu + threads_per_block - 1) // threads_per_block

        _optimized_csr_matvec_kernel(
            (blocks,),
            (threads_per_block,),
            (
                self._row_ptr_gpu,  # row pointers
                self._col_ind_gpu,  # column indices
                self._values_gpu,  # values
                v_cp,  # input vector
                Hv_cp,  # output vector
                self._n_terms_gpu,  # n_rows
            ),
        )

        return cp.asnumpy(Hv_cp)
