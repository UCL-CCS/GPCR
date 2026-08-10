# Copied from UCL-CSS/QSCI-NVIDIA/evoqsci

import symmer
import numpy as np
from math import comb
from itertools import combinations

import numba as nb
from typing import Union
from numpy.typing import NDArray


from abc import ABC, abstractmethod
from scipy.sparse.linalg import LinearOperator, eigsh

_EPS = 1e-8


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
############################### solvers/cpu/utils ##################################
####################################################################################


@nb.njit(nb.uint32(nb.uint64), fastmath=True, cache=True, inline="always")
def bitwise_count(x):
    # Highly efficient "parallel popcount" (Hamming weight) for 64b ints, branchless
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    x = x + (x >> 8)
    x = x + (x >> 16)
    x = x + (x >> 32)
    return x & 0x7F


@nb.njit(fastmath=True, cache=True, inline="never")
def compute_transition_energy(
    conf: np.uint64,
    conn: np.uint64,
    conf_conns_all: np.ndarray,
    x_block_ints: np.ndarray,
    z_block_ints: np.ndarray,
    coeffs: np.ndarray,
    ij_powers: np.ndarray,
) -> np.complex128:
    """
    Compute a single transition matrix element <conf|H|conn>, heavily optimized to minimize allocations and branches.
    """
    n = conf_conns_all.shape[0]
    # Fast code path for diagonal term (conf == conn)
    if conf == conn:
        transition_energy = 0.0 + 0.0j
        for i in range(n):
            if conf_conns_all[i] == conn:
                z_sign = 1.0 - 2.0 * (bitwise_count(z_block_ints[i] & conn) & 1)
                transition_energy += coeffs[i] * z_sign
        return transition_energy

    # Off-diagonal term: collect all Pauliword indices matching this transition
    transition_energy = 0.0 + 0.0j
    for i in range(n):
        if conf_conns_all[i] == conn:
            x_b = x_block_ints[i]
            z_b = z_block_ints[i]
            coeff = coeffs[i]
            y_mask = x_b & z_b

            z_sign = 1.0 - 2.0 * (bitwise_count((z_b & ~x_b) & conn) & 1)
            y_count = bitwise_count(y_mask)
            y_phase = ij_powers[y_count & 3]  # mod 4

            y_count_0 = bitwise_count(y_mask & ~conn)
            y_sign = 1.0 - 2.0 * (y_count_0 & 1)

            # Compute the total phase and contribute
            transition_energy += coeff * z_sign * y_sign * y_phase
    return transition_energy


@nb.njit(
    nb.complex128[:](
        nb.uint64, nb.uint64[:], nb.uint64[:], nb.uint64[:], nb.complex128[:]
    ),
    fastmath=True,
    cache=True,
)
def compute_transition_energies_from_base(
    conf: np.uint64,
    conn_ints: np.ndarray,
    x_block_ints: np.ndarray,
    z_block_ints: np.ndarray,
    coeffs: np.ndarray,
) -> np.ndarray:
    """
    Compute transition matrix elements <conf|H|conn> for a single base config and
    many connection configs. Only connections attached to the base config are
    non-zero; uses conf_conns_all = x_block_ints ^ conf so no full subspace is built.
    """
    n_conn = conn_ints.shape[0]
    result = np.empty(n_conn, dtype=np.complex128)
    conf_conns_all = x_block_ints ^ conf
    ij_powers = np.array(
        [1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j], dtype=np.complex128
    )
    for i in range(n_conn):
        result[i] = compute_transition_energy(
            conf,
            conn_ints[i],
            conf_conns_all,
            x_block_ints,
            z_block_ints,
            coeffs,
            ij_powers,
        )
    return result


@nb.njit(
    nb.complex128[:, :](
        nb.uint64[:],
        nb.uint64[:, :],
        nb.uint64[:],
        nb.uint64[:],
        nb.complex128[:],
    ),
    fastmath=True,
    cache=True,
    parallel=True,
)
def compute_transition_energies_blocks_parallel(
    config_ints: np.ndarray,
    excitation_ints_blocks: np.ndarray,
    x_block_ints: np.ndarray,
    z_block_ints: np.ndarray,
    coeffs: np.ndarray,
) -> np.ndarray:
    """
    Compute <config_i|H|exc_j> for each config block in parallel over configs.
    config_ints (n_configs,), excitation_ints_blocks (n_configs, M).
    Returns (n_configs, M) complex.
    """
    n_configs = config_ints.shape[0]
    M = excitation_ints_blocks.shape[1]
    result = np.empty((n_configs, M), dtype=np.complex128)
    for i in nb.prange(n_configs):
        result[i, :] = compute_transition_energies_from_base(
            config_ints[i],
            excitation_ints_blocks[i, :],
            x_block_ints,
            z_block_ints,
            coeffs,
        )
    return result


def get_transition_energies_config_to_excitations(
    config: np.ndarray,
    excitations: np.ndarray,
    x_block: np.ndarray,
    z_block: np.ndarray,
    coeffs: np.ndarray,
) -> np.ndarray:
    """
    Compute <config|H|exc> for each excitation. Uses direct evaluation (no full
    subspace); only connections from the base config are computed.
    """
    n_qubits = config.shape[0]
    powers = 1 << np.flip(np.arange(n_qubits, dtype=np.uint64))
    config_int = np.dot(config, powers)
    conn_ints = powers @ excitations.T
    x_block_ints = powers @ x_block.T
    z_block_ints = powers @ z_block.T
    return compute_transition_energies_from_base(
        config_int, conn_ints, x_block_ints, z_block_ints, coeffs
    )


def get_transition_energies_blocks_parallel(
    configs: np.ndarray,
    excitation_blocks: "list | np.ndarray",
    x_block: np.ndarray,
    z_block: np.ndarray,
    coeffs: np.ndarray,
) -> np.ndarray:
    """
    Compute <config_i|H|exc_j> for each block in parallel over configs (numba prange).
    configs (n_configs, n_qubits). excitation_blocks: list of (M, n_qubits) or 3D array (n_configs, M, n_qubits).
    Returns (n_configs, M) complex.
    """
    n_qubits = configs.shape[1]
    powers = 1 << np.flip(np.arange(n_qubits, dtype=np.uint64))
    config_ints = (powers.reshape(1, -1) * configs).sum(axis=1).astype(np.uint64)
    if hasattr(excitation_blocks, "ndim") and excitation_blocks.ndim == 3:
        n_configs, M, _ = excitation_blocks.shape
        excitation_ints_blocks = (
            (powers.reshape(1, 1, -1) * excitation_blocks).sum(axis=2).astype(np.uint64)
        )
    else:
        n_configs = len(excitation_blocks)
        M = excitation_blocks[0].shape[0]
        excitation_ints_blocks = np.empty((n_configs, M), dtype=np.uint64)
        for i, block in enumerate(excitation_blocks):
            excitation_ints_blocks[i, :] = powers @ block.T
    x_block_ints = (powers @ x_block.T).astype(np.uint64)
    z_block_ints = (powers @ z_block.T).astype(np.uint64)
    return compute_transition_energies_blocks_parallel(
        config_ints, excitation_ints_blocks, x_block_ints, z_block_ints, coeffs
    )


def get_matrix_element(
    operator: symmer.PauliwordOp,
    config1: symmer.QuantumState,
    config2: symmer.QuantumState,
) -> np.complex128:
    """function for legacy compatibility, not the fastest"""
    from warnings import warn

    warn("symmer functionality is being phased out", DeprecationWarning, stacklevel=2)
    assert (config1.n_terms == 1) and (config2.n_terms == 1)
    ij_powers = np.array(
        [1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j], dtype=np.complex128
    )
    n_qubits = operator.n_qubits
    powers = np.empty(n_qubits, dtype=np.uint64)
    for i in range(n_qubits):
        powers[i] = 1 << (n_qubits - 1 - i)
    config1_int = np.sum(config1.state_matrix[0].astype(bool) * powers)
    config2_int = np.sum(config2.state_matrix[0].astype(bool) * powers)
    x_block_ints = np.sum(operator.X_block * powers, axis=1)
    z_block_ints = np.sum(operator.Z_block * powers, axis=1)
    return compute_transition_energy(
        config1_int,
        config2_int,
        x_block_ints ^ config1_int,
        x_block_ints,
        z_block_ints,
        operator.coeff_vec,
        ij_powers,
    )


#########################################################################################
################## SPEED EFFICIENT CONFIGURATION CONNECTION DATA UTILS ##################
#########################################################################################

# Utility functions to store connection data upfront for speed-efficient matvec evaluation

# signature for JIT numba matvec connection data
ret_type = nb.types.Tuple(
    (
        nb.types.DictType(nb.uint64, nb.uint64[:]),
        nb.types.DictType(nb.uint64, nb.complex128[:]),
    )
)
sig = ret_type(
    nb.boolean[:, :],  # configs
    nb.boolean[:, :],  # X_block
    nb.boolean[:, :],  # Z_block
    nb.complex128[:],  # coefficients
)


@nb.njit(sig, fastmath=True)
def get_matvec_connection_data_numba(
    configs: np.ndarray[bool],
    x_block: np.ndarray[bool],
    z_block: np.ndarray[bool],
    coeffs: np.ndarray[complex],
) -> tuple[dict[int, np.ndarray[int]], dict[int, np.ndarray[complex]]]:
    """ """
    n_terms, n_qubits = configs.shape
    powers = np.empty(n_qubits, dtype=np.uint64)
    for i in range(n_qubits):
        powers[i] = 1 << (n_qubits - 1 - i)
    config_ints = np.sum(configs * powers, axis=1)
    x_block_ints = np.sum(x_block * powers, axis=1)
    z_block_ints = np.sum(z_block * powers, axis=1)
    max_size = x_block_ints.shape[0]

    config_ints_map = dict(zip(config_ints, range(n_terms)))
    connections_dict = nb.typed.Dict.empty(key_type=nb.uint64, value_type=nb.uint64[:])
    transitions_dict = nb.typed.Dict.empty(
        key_type=nb.uint64, value_type=nb.complex128[:]
    )
    transitions_cache = dict()

    # Pre-compute lookup table for 1j powers
    ij_powers = np.array(
        [1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j], dtype=np.complex128
    )

    for ind in np.arange(n_terms, dtype=np.uint64):
        conf = config_ints[ind]
        conf_conns_all = x_block_ints ^ conf
        conf_conns_sub = np.full(
            max_size, n_terms, np.uint64
        )  # those included in subspace
        conf_trans_sub = np.empty(max_size, np.complex128)  # those included in subspace
        # Use boolean array for O(1) duplicate checking
        seen_mask = np.zeros(n_terms, dtype=nb.boolean)
        count = 0
        for conn in conf_conns_all:
            if conn in config_ints_map:
                conn_map = config_ints_map[conn]
                # Replace O(n) "not in" check with O(1) boolean array lookup
                if not seen_mask[conn_map]:
                    seen_mask[conn_map] = True
                    conf_conns_sub[count] = conn_map
                    #### COMPUTE MATRIX ELEMENT ####
                    if (conf, conn) in transitions_cache:
                        # if already cached, reuse the transition energy:
                        transition_energy = transitions_cache[(conf, conn)]
                    else:
                        transition_energy = compute_transition_energy(
                            conf,
                            conn,
                            conf_conns_all,
                            x_block_ints,
                            z_block_ints,
                            coeffs,
                            ij_powers,
                        )
                        # cache the transition for later
                        transitions_cache[(conf, conn)] = transition_energy
                        transitions_cache[(conn, conf)] = transition_energy

                    conf_trans_sub[count] = transition_energy
                    count += 1

        connections_dict[ind] = conf_conns_sub[:count].copy()
        transitions_dict[ind] = conf_trans_sub[:count].copy()

    return connections_dict, transitions_dict


@nb.njit(sig, fastmath=True, parallel=True)
def get_matvec_connection_data_numba_parallel(
    configs: np.ndarray[bool],
    x_block: np.ndarray[bool],
    z_block: np.ndarray[bool],
    coeffs: np.ndarray[complex],
) -> tuple[dict[int, np.ndarray[int]], dict[int, np.ndarray[complex]]]:
    """ """
    n_terms, n_qubits = configs.shape
    powers = np.empty(n_qubits, dtype=np.uint64)
    for i in range(n_qubits):
        powers[i] = 1 << (n_qubits - 1 - i)
    config_ints = np.sum(configs * powers, axis=1)
    x_block_ints = np.sum(x_block * powers, axis=1)
    z_block_ints = np.sum(z_block * powers, axis=1)
    max_size = x_block_ints.shape[0]

    config_ints_map = dict(zip(config_ints, range(n_terms)))

    # Pre-compute lookup table for 1j powers
    ij_powers = np.array(
        [1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j], dtype=np.complex128
    )

    # Results as lists, as Numba dicts are not parallel-safe for writing
    all_conf_conns_sub = [np.full(max_size, n_terms, np.uint64) for _ in range(n_terms)]
    all_conf_trans_sub = [np.empty(max_size, np.complex128) for _ in range(n_terms)]
    all_counts = np.zeros(n_terms, dtype=np.uint64)

    # We cannot safely share a transitions_cache across threads with parallel=True. Accept redundant work.
    for ind in nb.prange(n_terms):
        conf = config_ints[ind]
        conf_conns_all = x_block_ints ^ conf
        conf_conns_sub = all_conf_conns_sub[ind]
        conf_trans_sub = all_conf_trans_sub[ind]
        seen_mask = np.zeros(n_terms, dtype=nb.boolean)
        count = 0
        for conn in conf_conns_all:
            if conn in config_ints_map:
                conn_map = config_ints_map[conn]
                if not seen_mask[conn_map]:
                    seen_mask[conn_map] = True
                    conf_conns_sub[count] = conn_map
                    #### COMPUTE MATRIX ELEMENT ####
                    # Numba disallows regular dict in parallel regions: skip transition cache.
                    # Use the new compute_transition_energy function for transition matrix element
                    transition_energy = compute_transition_energy(
                        conf,
                        conn,
                        conf_conns_all,
                        x_block_ints,
                        z_block_ints,
                        coeffs,
                        ij_powers,
                    )
                    conf_trans_sub[count] = transition_energy
                    count += 1
        all_counts[ind] = count

    # Reduce the temporary arrays into Dicts as required by original function signature
    connections_dict = nb.typed.Dict.empty(key_type=nb.uint64, value_type=nb.uint64[:])
    transitions_dict = nb.typed.Dict.empty(
        key_type=nb.uint64, value_type=nb.complex128[:]
    )

    for ind in np.arange(n_terms, dtype=np.uint64):
        connections_dict[ind] = all_conf_conns_sub[ind][: all_counts[ind]].copy()
        transitions_dict[ind] = all_conf_trans_sub[ind][: all_counts[ind]].copy()

    return connections_dict, transitions_dict


@nb.njit(
    nb.types.Array(nb.types.float64, 1, "C")(
        nb.types.Array(nb.types.float64, 1, "C"),
        nb.types.DictType(nb.uint64, nb.uint64[:]),
        nb.types.DictType(nb.uint64, nb.complex128[:]),
    ),
    fastmath=True,
    inline="always",
    parallel=True,
)
def apply_hamiltonian_from_connection_data(v, connections_dict, transitions_dict):
    v_out = np.empty_like(v)
    for i in nb.prange(v.shape[0]):
        i = np.uint64(i)
        v_out[i] = np.sum(v[connections_dict[i]] * transitions_dict[i].real)
    return v_out


##############################################################################
################## MEMORY EFFICIENT HAMILTONIAN APPLICATION ##################
##############################################################################

# Utility function for memory-efficient matvec evaluation, only computes connections when needed


@nb.njit(
    nb.float64[:](  # Hv output vector
        nb.float64[:],  # v input vectyor
        nb.uint64[:],  # configs_ints
        nb.types.DictType(nb.uint64, nb.uint64),  # configs_ints_map
        nb.uint64[:],  # X_block_ints
        nb.uint64[:],  # Z_block_ints
        nb.complex128[:],  # coefficients
        nb.complex128[:],  # precomputed phases
    ),
    fastmath=True,
    parallel=True,
)
def apply_hamiltonian_on_the_fly(
    v: np.ndarray[np.float64],
    config_ints: np.ndarray[np.uint64],
    config_ints_map: dict[np.uint64, np.uint64],
    x_block_ints: np.ndarray[np.uint64],
    z_block_ints: np.ndarray[np.uint64],
    coeffs: np.ndarray[complex],
    powers_1j: np.ndarray[complex],
) -> tuple[dict[int, np.ndarray[int]], dict[int, np.ndarray[complex]]]:
    """ """
    n_terms = v.shape[0]
    Hv = np.empty_like(v)
    for ind in nb.prange(n_terms):
        conf = config_ints[ind]
        conf_conns_all = x_block_ints ^ conf
        seen_mask = np.zeros(n_terms, dtype=nb.boolean)
        _Hv = 0.0
        for conn in conf_conns_all:
            if conn in config_ints_map:
                conn_map = config_ints_map[conn]
                if not seen_mask[conn_map]:
                    seen_mask[conn_map] = True
                    transition_energy = compute_transition_energy(
                        conf,
                        conn,
                        conf_conns_all,
                        x_block_ints,
                        z_block_ints,
                        coeffs,
                        powers_1j,
                    )
                    _Hv += v[conn_map] * transition_energy.real
        Hv[ind] = _Hv
    return Hv


####################################################################################
################################ solvers/base ######################################
####################################################################################

#####################################################################################################
############################ HamiltonianConfigurationSubspaceProjection #############################
#####################################################################################################
########### This class is the abstract base class for all configuration subspace solvers ############
## Child classes must implement the abstract methods for preprocessing and Hamiltonian application ##
#####################################################################################################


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
################################ config_sampling ###################################
####################################################################################


@nb.njit(cache=True, fastmath=True, inline="always")
def _weighted_choice(cumsum_p: np.ndarray) -> int:
    """Single weighted index; cumsum_p is cumulative sum of probabilities (last element 1)."""
    u = np.random.random()
    return np.searchsorted(cumsum_p, u, side="right") - 1


@nb.njit(cache=True, fastmath=True)
def _occupation_dists_by_spin(
    bitstr: np.ndarray,
    occ_dist: np.ndarray,
    spin_mask_a: np.ndarray,
    spin_mask_b: np.ndarray,
    eps: float,
) -> tuple:
    """Numba helper: occupation distributions per spin (occupied/virtual)."""
    occ_a = (bitstr & spin_mask_a) * occ_dist + eps
    occ_b = (bitstr & spin_mask_b) * occ_dist + eps
    virt_a = ((~bitstr) & spin_mask_a) * occ_dist + eps
    virt_b = ((~bitstr) & spin_mask_b) * occ_dist + eps
    occ_a = occ_a / occ_a.sum()
    occ_b = occ_b / occ_b.sum()
    virt_a = virt_a / virt_a.sum()
    virt_b = virt_b / virt_b.sum()
    return occ_a, occ_b, virt_a, virt_b


@nb.njit(cache=True, fastmath=True)
def _weighted_choice_two(cumsum_p: np.ndarray) -> tuple:
    """Two distinct indices from distribution p (via cumsum); cumsum_p last element 1."""
    n = cumsum_p.shape[0]
    idx0 = _weighted_choice(cumsum_p)
    # p[i] = cumsum[i] - cumsum[i-1]; exclude idx0 and renormalize
    w = np.empty(n)
    w[0] = cumsum_p[0]
    for i in range(1, n):
        w[i] = cumsum_p[i] - cumsum_p[i - 1]
    w[idx0] = 0.0
    s = 0.0
    for i in range(n):
        s += w[i]
    for i in range(n):
        w[i] /= s
    cumsum_w = np.cumsum(w)
    u = np.random.random()
    pos = np.searchsorted(cumsum_w, u, side="right") - 1
    # map position to orbital index (skip idx0)
    idx1 = pos if pos < idx0 else pos + 1
    return idx0, idx1


@nb.njit(cache=True, fastmath=True)
def _sample_single_and_double_for_config(
    bitstr: np.ndarray,
    occ_dist: np.ndarray,
    spin_mask_a: np.ndarray,
    spin_mask_b: np.ndarray,
    n_samples: int,
    out: np.ndarray,
):
    """Fill out (5*n_samples, n_qubits) with single then double excitations from bitstr."""
    _n_spinorbs = bitstr.shape[0]
    occ_a, occ_b, virt_a, virt_b = _occupation_dists_by_spin(
        bitstr, occ_dist, spin_mask_a, spin_mask_b, _EPS
    )
    cum_oa = np.cumsum(occ_a)
    cum_ob = np.cumsum(occ_b)
    cum_va = np.cumsum(virt_a)
    cum_vb = np.cumsum(virt_b)
    # single: 2*n_samples rows (alpha-alpha, beta-beta)
    for j in range(n_samples):
        for k in range(out.shape[1]):
            out[j, k] = 1 if bitstr[k] else 0
        o, v = _weighted_choice(cum_oa), _weighted_choice(cum_va)
        out[j, o] = 1 - out[j, o]
        out[j, v] = 1 - out[j, v]
    for j in range(n_samples, 2 * n_samples):
        for k in range(out.shape[1]):
            out[j, k] = 1 if bitstr[k] else 0
        o, v = _weighted_choice(cum_ob), _weighted_choice(cum_vb)
        out[j, o] = 1 - out[j, o]
        out[j, v] = 1 - out[j, v]
    # double ab->ab
    for j in range(2 * n_samples, 3 * n_samples):
        for k in range(out.shape[1]):
            out[j, k] = 1 if bitstr[k] else 0
        oa, va = _weighted_choice(cum_oa), _weighted_choice(cum_va)
        ob, vb = _weighted_choice(cum_ob), _weighted_choice(cum_vb)
        out[j, oa] = 1 - out[j, oa]
        out[j, va] = 1 - out[j, va]
        out[j, ob] = 1 - out[j, ob]
        out[j, vb] = 1 - out[j, vb]
    # double aa->aa, bb->bb (sample 2 without replacement)
    for idx in range(n_samples):
        j = 3 * n_samples + idx
        for k in range(out.shape[1]):
            out[j, k] = 1 if bitstr[k] else 0
        oa0, oa1 = _weighted_choice_two(cum_oa)
        va0, va1 = _weighted_choice_two(cum_va)
        out[j, oa0] = 1 - out[j, oa0]
        out[j, oa1] = 1 - out[j, oa1]
        out[j, va0] = 1 - out[j, va0]
        out[j, va1] = 1 - out[j, va1]
    for idx in range(n_samples):
        j = 4 * n_samples + idx
        for k in range(out.shape[1]):
            out[j, k] = 1 if bitstr[k] else 0
        ob0, ob1 = _weighted_choice_two(cum_ob)
        vb0, vb1 = _weighted_choice_two(cum_vb)
        out[j, ob0] = 1 - out[j, ob0]
        out[j, ob1] = 1 - out[j, ob1]
        out[j, vb0] = 1 - out[j, vb0]
        out[j, vb1] = 1 - out[j, vb1]


@nb.njit(cache=True, fastmath=True, parallel=True)
def _sample_excitation_blocks_parallel(
    configs: np.ndarray,
    occ_dist: np.ndarray,
    spin_mask_a: np.ndarray,
    spin_mask_b: np.ndarray,
    n_samples: int,
    seed: int,
) -> np.ndarray:
    """Fill (n_configs, 5*n_samples, n_qubits) with sampled excitations; parallel over configs."""
    n_configs, n_qubits = configs.shape
    M = 5 * n_samples
    out = np.empty((n_configs, M, n_qubits), dtype=np.uint8)
    for i in nb.prange(n_configs):
        np.random.seed(seed + i)
        _sample_single_and_double_for_config(
            configs[i], occ_dist, spin_mask_a, spin_mask_b, n_samples, out[i]
        )
    return out


def get_occupation_distributions_by_spin(
    bitstr: NDArray[np.bool_],
    occ_dist: NDArray[np.float64],
    spin_masks: tuple[NDArray[np.bool_], NDArray[np.bool_]],
    eps: float = 1e-8,
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    """
    Get the occupation distributions for each spin component and
    split between occupied and virtual spaces for the input bitstring.
    Add a small epsilon to avoid division by zero in the case of no occupations:
    in this case sampling is uniform over the occupied and virtual spaces.
    """
    occ_dist_a = (bitstr & spin_masks[0]) * occ_dist + eps
    occ_dist_b = (bitstr & spin_masks[1]) * occ_dist + eps
    virt_dist_a = (~bitstr & spin_masks[0]) * occ_dist + eps
    virt_dist_b = (~bitstr & spin_masks[1]) * occ_dist + eps

    occ_dist_a = occ_dist_a / sum(occ_dist_a)
    occ_dist_b = occ_dist_b / sum(occ_dist_b)
    virt_dist_a = virt_dist_a / sum(virt_dist_a)
    virt_dist_b = virt_dist_b / sum(virt_dist_b)

    return occ_dist_a, occ_dist_b, virt_dist_a, virt_dist_b


def sample_singly_excited_configurations(
    bitstr: NDArray[np.bool_],
    occ_dist: NDArray[np.float64],
    spin_masks: tuple[NDArray[np.bool_], NDArray[np.bool_]],
    n_samples_per_excitation_type: int = 100,
) -> NDArray[np.bool_]:
    """Sample single excitations from the occupation distributions.
    Will return 2*n_samples_per_spin configurations, one for each excitation type a->a, b->b.
    """
    occ_dist_a, occ_dist_b, virt_dist_a, virt_dist_b = (
        get_occupation_distributions_by_spin(bitstr, occ_dist, spin_masks)
    )
    assert len(occ_dist_a) == len(virt_dist_a) == len(occ_dist_b) == len(virt_dist_b)
    n_spinorbs = len(occ_dist_a)
    # Sample a random index of an alpha occupied orbital,
    # from the alpha occupation distribution
    # this will be zero at the beta spin indices.
    #
    # Note, the length of occ_dist_a == n_qubits == n_modes
    # with spin_mask_alpha = [1,1,1,0,0,0]
    # occ_dist_b = [0,0,0,0.4,0.5,0.9]
    # generate excited configurations from sampled indices
    configs_out = np.tile(bitstr, (2 * n_samples_per_excitation_type, 1))
    # alpha-alpha excitations
    oa = np.random.choice(
        range(n_spinorbs), n_samples_per_excitation_type, p=occ_dist_a, replace=True
    )
    va = np.random.choice(
        range(n_spinorbs), n_samples_per_excitation_type, p=virt_dist_a, replace=True
    )
    configs_out[np.arange(n_samples_per_excitation_type), np.vstack((oa, va))] ^= True
    # beta-beta excitations
    ob = np.random.choice(
        range(n_spinorbs), n_samples_per_excitation_type, p=occ_dist_b, replace=True
    )
    vb = np.random.choice(
        range(n_spinorbs), n_samples_per_excitation_type, p=virt_dist_b, replace=True
    )
    configs_out[
        np.arange(n_samples_per_excitation_type, 2 * n_samples_per_excitation_type),
        np.vstack((ob, vb)),
    ] ^= True
    return configs_out


def sample_doubly_excited_configurations(
    bitstr: NDArray[np.bool_],
    occ_dist: NDArray[np.float64],
    spin_masks: tuple[NDArray[np.bool_], NDArray[np.bool_]],
    n_samples_per_excitation_type: int = 100,
) -> NDArray[np.bool_]:
    """Sample double excitations from the occupation distributions.
    Will return 3*n_samples_per_spin configurations, one for each excitation type aa->aa, bb->bb, ab->ab.
    """
    occ_dist_a, occ_dist_b, virt_dist_a, virt_dist_b = (
        get_occupation_distributions_by_spin(bitstr, occ_dist, spin_masks)
    )
    assert len(occ_dist_a) == len(virt_dist_a) == len(occ_dist_b) == len(virt_dist_b)
    n_spinorbs = len(occ_dist_a)
    # generate excited configurations from sampled indices
    configs_out = np.tile(bitstr, (3 * n_samples_per_excitation_type, 1))
    # ab -> ab excitations
    oa = np.random.choice(
        range(n_spinorbs), n_samples_per_excitation_type, p=occ_dist_a, replace=True
    )
    va = np.random.choice(
        range(n_spinorbs), n_samples_per_excitation_type, p=virt_dist_a, replace=True
    )
    ob = np.random.choice(
        range(n_spinorbs), n_samples_per_excitation_type, p=occ_dist_b, replace=True
    )
    vb = np.random.choice(
        range(n_spinorbs), n_samples_per_excitation_type, p=virt_dist_b, replace=True
    )
    configs_out[
        np.arange(n_samples_per_excitation_type), np.vstack((oa, ob, va, vb))
    ] ^= True
    # can't vectorize this so easily because we need to sample without replacement
    for idx in range(n_samples_per_excitation_type):
        # aa -> aa excitations
        oa = np.random.choice(range(n_spinorbs), 2, p=occ_dist_a, replace=False)
        va = np.random.choice(range(n_spinorbs), 2, p=virt_dist_a, replace=False)
        configs_out[n_samples_per_excitation_type + idx, np.vstack((oa, va))] ^= True
        # bb -> bb excitations
        oa = np.random.choice(range(n_spinorbs), 2, p=occ_dist_b, replace=False)
        va = np.random.choice(range(n_spinorbs), 2, p=virt_dist_b, replace=False)
        configs_out[2 * n_samples_per_excitation_type + idx, np.vstack((oa, va))] ^= (
            True
        )
    return configs_out


def get_configurations_outside_subspace_occupancy_biased(
    x_block: NDArray[bool],  # x block of the Hamiltonian
    z_block: NDArray[bool],  # z block of the Hamiltonian
    H_coeffs: NDArray[complex],  # coefficients of the Hamiltonian
    wfn_configs: NDArray[bool],  # configurations of the wfn
    wfn_coeffs: NDArray[float],  # coefficients of the wfn
    occ_dist: NDArray[bool],  # occupancy distribution
    n_samples: int,  # number of samples to generate
    spin_masks: tuple[
        NDArray[bool], NDArray[bool]
    ],  # spin masks for alpha and beta electrons
    eps: float = 1e-2,  # threshold for dominant configurations
) -> NDArray[bool]:
    """
    Occupancy biased subspace expansion
    This replaces the old function below with full numbarification and parallelization.
    The new function is faster and more memory efficient.
    """
    # mask dominant configurations to expand from by thresholding the wfn coefficients
    mask_dominant = np.abs(wfn_coeffs) > eps
    configs_to_expand = wfn_configs[mask_dominant]
    coeffs_to_expand = wfn_coeffs[mask_dominant]
    # generate new configurations (numba parallel over configs)
    out = _sample_excitation_blocks_parallel(
        configs_to_expand,
        occ_dist.astype(np.float64),
        spin_masks[0],
        spin_masks[1],
        n_samples,
        seed=0,
    )
    # get matrix elements between each base config and its excitations (numba parallel)
    _interactions = get_transition_energies_blocks_parallel(
        configs_to_expand, out, x_block, z_block, H_coeffs
    )
    # scale by wfn coeff and take magnitude; flatten to match stacked excitations
    interactions = np.abs(_interactions * coeffs_to_expand[:, np.newaxis]).ravel()
    excitations = out.reshape(-1, out.shape[2])
    # bias the interactions by the summed occupancy of the configurations
    interactions *= (excitations * occ_dist).sum(axis=1)
    # get unique configurations to avoid duplication
    excitations, index = np.unique(excitations, axis=0, return_index=True)
    interactions = interactions[index]
    # sort the configurations by interaction strength
    order = np.argsort(interactions)[::-1]
    # return the n_samples with the strongest interactions
    return excitations[order[:n_samples]].astype(bool)


class QSCIDriverOccupancyBiasedExpansion:
    def __init__(
        self,
        initial_config: NDArray[bool],
        x_block: NDArray[bool],
        z_block: NDArray[bool],
        coeffs: NDArray[complex],
        spin_masks: tuple[NDArray[bool], NDArray[bool]],
        nelec: tuple[int, int],
        solver: HamiltonianConfigurationSubspaceProjection,
    ) -> None:
        self.x_block = x_block
        self.z_block = z_block
        self.coeffs = coeffs
        self.spin_masks = spin_masks
        self.nelec = nelec
        self.solver = solver
        self.configs = initial_config.reshape(1, -1)
        if (
            filter_configs(self.configs, self.nelec, self.spin_masks).shape[0]
            != self.configs.shape[0]
        ):
            raise ValueError(
                "Initial configuration is not in the correct particle sector"
            )
        self.n_qubits = self.x_block.shape[1]
        self.solve_configs()

    @classmethod
    def from_paulistrings(
        cls,
        paulistrings: list[str],
        coeffs: NDArray[complex],
        configs: NDArray[bool],
        spin_masks: tuple[NDArray[bool], NDArray[bool]],
        nelec: tuple[int, int],
        solver: HamiltonianConfigurationSubspaceProjection,
    ) -> "QSCIDriverOccupancyBiasedExpansion":
        x_block, z_block = string_to_symplectic(list(paulistrings))
        configs = np.asarray(configs, dtype=bool)
        coeffs = np.asarray(coeffs, dtype=np.complex128)
        return cls(configs, x_block, z_block, coeffs, spin_masks, nelec, solver)

    @classmethod
    def from_dictionary(
        cls,
        operator_dict: dict[str, complex],
        configs: NDArray[bool],
        spin_masks: tuple[NDArray[bool], NDArray[bool]],
        nelec: tuple[int, int],
        solver: HamiltonianConfigurationSubspaceProjection,
    ) -> "QSCIDriverOccupancyBiasedExpansion":
        paulistrings, coeffs = zip(*operator_dict.items())
        return cls.from_paulistrings(
            paulistrings, coeffs, configs, spin_masks, nelec, solver
        )

    def solve_configs(self, v0=None, tol=1e-6) -> tuple[float, NDArray[float]]:
        """Solve the configurations and return the energy and the wavefunction."""
        self.n_configs = self.configs.shape[0]
        self.e, self.v = self.solver(
            self.configs, self.x_block, self.z_block, self.coeffs
        ).solve(tol=tol, v0=v0)
        return self.e, self.v

    def expand_configs(
        self,
        occ_dist: NDArray[float],
        n_samples: int = 1000,
        eps: float = 1e-2,
        noise: float = 1e-3,
        supplementary_configs: NDArray[bool] = None,
        plot_dist: bool = False,
        fig_filename: str = None,
        turn_off_trafo: bool = False,
    ) -> None:
        """Expand the configurations by sampling new configurations outside the subspace, biased by the input distribution."""
        # occupations of one or zero (i.e. orbitals that are fully occupied or fully unoccupied)
        # should be sampled less frequently than those with fracitonal occupation, we transform
        # occ_dist -> 1/2 - |occ_dist - 1/2| and add some noise floor so that it is still possible
        # to sample fully occupied/unoccupied orbs, just less likely than more electronically active regions.
        if not turn_off_trafo:
            dist = noise + 0.5 - abs(occ_dist - 0.5)
        else:
            dist = occ_dist
        if plot_dist or fig_filename is not None:
            from matplotlib import pyplot as plt

            fig, ax = plt.subplots(figsize=(10, 2))
            ax.bar(range(self.n_qubits), dist, color="black")
            ax.set_ylabel("Sampling bias")
            ax.set_xlabel("Orbital index")
            if fig_filename is not None:
                fig.savefig(
                    fig_filename, dpi=300, transparent=True, bbox_inches="tight"
                )
            plt.show()
        exanded_configs = get_configurations_outside_subspace_occupancy_biased(
            self.x_block,
            self.z_block,
            self.coeffs,
            self.configs,
            self.v,
            dist,
            n_samples,
            self.spin_masks,
            eps,
        )
        if supplementary_configs is not None and supplementary_configs.shape[0] > 0:
            exanded_configs = np.vstack([exanded_configs, supplementary_configs])
        self.configs, index = np.unique(
            np.vstack([self.configs, exanded_configs]), axis=0, return_index=True
        )
        v0 = np.random.random(self.configs.shape[0]) * 1e-5
        v0[np.argsort(index)[: self.n_configs]] = self.v
        self.solve_configs(v0=v0)

    def cleanup_configs(self, threshold: float = 1e-6) -> None:
        """Remove configurations with a wavefunction coefficient less than the threshold."""
        mask = np.abs(self.v) > threshold
        self.configs = self.configs[mask]
        self.v = self.v[mask]
        self.solve_configs(v0=self.v)

    def get_dominant_config(self) -> NDArray[bool]:
        """Get the configuration with the largest wavefunction coefficient.
        This can be useful for reference state selection in quantum circuits.
        For many systems this will always return the Hartree-Fock reference,
        however in cases where strong correlation doninates HF might not prevail.
        """
        return self.configs[np.argmax(np.abs(self.v))]

    def expand_configs_from_measurements(
        self,
        measurements: Union[list[str], NDArray[bool]],
        frequencies: NDArray[int],
        n_samples: int = 1000,
        eps: float = 1e-2,
        noise: float = 1e-3,
        plot_dist: bool = False,
        fig_filename: str = None,
        turn_off_trafo: bool = False,
    ) -> None:
        """Expand the configurations by sampling new configurations outside the subspace, biased by the input distribution."""
        if not isinstance(measurements, np.ndarray):
            measurements = list(measurements)
            qubit_numbers = set(map(len, measurements))
            assert len(qubit_numbers) == 1, (
                "All measurements must be on the same number of qubits"
            )
            assert qubit_numbers.pop() == self.n_qubits, (
                "Measurements must be on the same number of qubits as the original configurations"
            )
            measurements = measurement_strings_to_binary_array(measurements)
        frequencies = np.asarray(list(frequencies), dtype=int)
        assert measurements.shape[1] == self.n_qubits
        assert frequencies.shape[0] == measurements.shape[0], (
            "Measurements and frequencies must have the same number of samples"
        )
        # keep any measurements that are valid configurations
        measurements_valid_configs = filter_configs(
            measurements, self.nelec, self.spin_masks
        )
        # we now perform occupancy-biased subspace expansion to generate a larger subspace using the experimental distribution.
        frequencies = frequencies / frequencies.sum()
        occ_dist = np.sum(measurements * frequencies.reshape(-1, 1), axis=0)
        self.expand_configs(
            occ_dist,
            n_samples,
            eps,
            noise,
            measurements_valid_configs,
            plot_dist,
            fig_filename,
            turn_off_trafo,
        )

    def expand_configs_from_current_wfn(
        self,
        n_samples: int = 1000,
        eps: float = 1e-2,
        noise: float = 1e-3,
        plot_dist: bool = False,
        fig_filename: str = None,
    ) -> None:
        """Expand the configurations by sampling new configurations outside the subspace, biased by the current wavefunction."""
        occ_dist = np.sum(self.configs * (abs(self.v).reshape(-1, 1) ** 2), axis=0)
        self.expand_configs(
            occ_dist, n_samples, eps, noise, None, plot_dist, fig_filename
        )
