import os
import numpy as np
from numpy.typing import NDArray
from datetime import datetime
from pathlib import Path
import ferrmion as fr
from pyscf import ao2mo
from symmer.operators import PauliwordOp
import cudaq
from qscilib.frontierflux import FrontierFlux
from qscilib.circuit import (
    allocate_instances,
    frontier_bias_pvec,
    qdrift_n_samples,
    unique_boolean_rows,
    build_sparsto_kernels_per_ref,
)
from qscilib.backends.dice_backend import DiceSolver
from qscilib.expansion import (
    propose_configurations,
    recover_particle_number,
    spin_to_spatial_populations,
)
from qscilib.solver import SCISolver


class IterativeQSCI:
    """
    Iterative solver for QSCI.

    NOTE: it is assumed the solver operates in the canonical spin representation,
    namely alternating alpha/beta (up/down) spin orbitals. Whereas, the circuits
    might leverage an alternative encoding to achieve better performance in terms
    of evolution error against circuit depth. As such, care must be taken to ensure
    configurations are correctly decoded into the canonical spin representation
    before input into the configuration interaction solver. This is governed by the
    `fermionic_decoder` callable, which defaults to the identity function, in the
    standard case that the circuits respect the same spin ordering as the solver.

    """

    n_refs: int = 3  # Number of reference populations for the short-t QPU batch
    n_circuit_instances: int = 80  # Circuit instance budget for allocate at each step
    max_hamming: int = 2  # Maximum Hamming distance for recovery
    # in pvec for SparSto biasing: $p_l \propto |c_l|(g_l+\epsilon_g)^\alpha$
    # where g_l is the flux function g_l = || (I - \Pi_S) P_l\, |\psi> ||
    # and \Pi_S is the projector onto the support of the wavefunction
    alpha: float = 1.5  # Front biasing parameter
    g_eps: float = 0.01  # Front biasing epsilon
    eps_screen: float = 1e-4  # Amplitude cut for which CI dets to expand from
    eps_expand: float = 5e-5  # Dice heat-bath cut on population-reweighted integrals
    eps_evolution: float = 0.1  # Compilation error; keep shallow qDRIFT
    trunc_thresh: float = 1e-6  # Truncation threshold for wavefunction
    alloc_power: float = 0.5  # Allocation power for circuit instances
    shots: int = 4096  # Raise further on the QPU if the shot budget allows
    pop_mode: str = "mean"  # Population expansion mode
    pop_bias: float = 1.0  # Population bias for qubit population dynamics
    pop_floor: float = 0.2  # Activity floor after p(1-p) normalisation
    n_recovered_seed: int = 100  # Recovered dets kept in the quantum Dice seed
    freq_contrast: float = 1.5  # min max/mean frequency ratio to treat counts as peaked
    
    def __init__(
        self,
        h1_mo: NDArray[np.floating],
        eri_mo: NDArray[np.floating],
        norb: int,
        nelec: tuple[int, int],
        ecore: float,
        solver_class: type[DiceSolver] = DiceSolver,
        verbose: bool = True,
        temp_dir: str = "temp",
        mpi_ranks: int = None,
    ) -> None:
        """ """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.temp_dir = Path(temp_dir) / f"qscilib_{timestamp}"
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self._qsci_trace = None
        self._itcount = 0
        self.h1_mo = h1_mo
        self.eri_mo = eri_mo
        self.norb = norb
        self.num_qubits = 2 * norb 
        self.nelec = nelec
        self.ecore = ecore
        self.verbose = verbose
        self.prepare_encoded_hamiltonians()
        # initialize the solver
        if mpi_ranks is None:
            mpi_ranks = os.cpu_count()
        self.solver = solver_class.from_integrals(
            h1_mo, eri_mo, norb, nelec, ecore,
            mpi_prefix=f"mpirun -np {mpi_ranks}",
        )
        self.amps = np.array([])
        self.states = np.array([])

        if self.verbose:
            print(f"> {self.num_qubits = }, {len(self.paulistrings_topphatt) = }")
            
    def prepare_encoded_hamiltonians(self) -> None:
        """
        """
        # build Fermionic and Majorana Hamiltonians
        fham = get_fermionic_hamiltonian(self.h1_mo, self.eri_mo, self.ecore, self.norb)
        mham = fham.to_majorana_sparse()
        # intialize canonical and Topp-Hatt encodings
        canonical = fr.JordanWigner(self.num_qubits)._encoding
        topphatt = fr.JordanWigner(self.num_qubits).topphatt(fham)
        # build the Pauli dictionaries for each encoding scheme
        ham_dict_canonical, ham_dict_topphatt = {}, {}
        for (term,coeff) in zip(mham.indices, mham.coefficients):
            pauli_canonical, phase_canonical = canonical.encode_majorana_product(list(term))
            pauli_topphatt, phase_topphatt = topphatt.encode_majorana_product(list(term))
            ham_dict_canonical[pauli_canonical] = ham_dict_canonical.get(pauli_canonical, 0.0) + (phase_canonical*coeff).real
            ham_dict_topphatt[pauli_topphatt] = ham_dict_topphatt.get(pauli_topphatt, 0.0) + (phase_topphatt*coeff).real
        # remove identity contributions (otherwise this overwhelms circuit 
        # construction and is unecessary as only contributes a global phase)
        if ham_dict_canonical.pop("I"*self.num_qubits) != ham_dict_topphatt.pop("I"*self.num_qubits):
            raise ValueError("Canonical and Topp-Hatt identity contributions do not match")
        # convert to PauliwordOps and check coefficients agree up to signs
        ham_pauli_op_canonical = PauliwordOp.from_dictionary(ham_dict_canonical)
        ham_pauli_op_topphatt = PauliwordOp.from_dictionary(ham_dict_topphatt)
        if not np.all(
                np.isclose(
                    np.abs(ham_pauli_op_canonical.coeff_vec), 
                    np.abs(ham_pauli_op_topphatt.coeff_vec),
                )
            ):
            raise ValueError("Canonical and Topp-Hatt coefficients do not agree up to signs")
        self.flux = FrontierFlux(ham_pauli_op_canonical.X_block, self.num_qubits)
        if self.verbose: print(f"> unique X-patterns = {self.flux.n_unique_patterns}")
        self.paulistrings_topphatt, self.coeffs_topphatt = zip(*ham_dict_topphatt.items())
        # normalized coeffs to scale time for evolution error to be consistent accross systems
        self.l1_norm_topphatt = np.linalg.norm(self.coeffs_topphatt, ord=1)
        self.coeffs_topphatt = np.asarray(self.coeffs_topphatt) / self.l1_norm_topphatt
        # expose the Topp-Hatt encoder to the rest of the class for later configuration decoding
        self.encoding = topphatt

    def update_wf_info(self) -> None:
        """
        Update information from internally stored wavefunction.
        """
        wf = self.solver.wavefunction()
        self.amps = np.abs(np.asarray(wf.coeff_vec))
        self.states = np.asarray(wf.state_matrix, dtype=bool)

    def reset(self, config: NDArray[np.bool]) -> None:
        """
        Reset the solver to given configuration(s). E.g. HF initialization.
        """
        self._itcount = 0
        self.solver.reset(config)
        if self.verbose:
            print(f"> Energy after reset = {self.solver.energy:.8f} Ha\n")
        self.update_wf_info()

    def get_sampling_allocation(
        self, t: float, coeffs: NDArray[np.floating | np.complexfloating]
    ) -> tuple[int, NDArray[np.integer], NDArray[np.bool]]:
        """
        Allocate instances based on wavefunction coefficients.
        """

        n_samples = qdrift_n_samples(coeffs, t, self.eps_evolution)
        top = np.argsort(self.amps)[::-1][: self.n_refs]
        alloc = allocate_instances(
            self.n_circuit_instances, self.amps[top] ** self.alloc_power
        )
        refs = self.states[top]
        return n_samples, alloc, refs

    def _submission_meta_path(self) -> Path:
        return self.temp_dir / f"submission_data_{self._itcount}.npz"

    def _job_dir(self) -> Path:
        return self.temp_dir / f"jobs_{self._itcount}"

    def construct_and_submit_circuits(
        self, t: float, use_async: bool | None = None
    ) -> Path:
        """Construct frontier-biased SparSto circuits and submit them to the backend.

        On remote targets (e.g. ``cudaq.set_target("iqm", ...)``) jobs are submitted
        with ``sample_async`` and future payloads are written under ``jobs_{it}/`` so
        results can be collected later. On local GPU/CPU targets, circuits are
        sampled synchronously and raw counts are stored immediately (local CUDA-Q
        futures cannot be persisted).

        Job order is reference-major: all instances for ref 0, then ref 1, ...
        """

        # Get Biasing vector
        if self.amps is None or self.states is None:
            raise ValueError("Wavefunction information not yet updated.")

        g = self.flux(self.states, self.amps)
        # NOTE: while FrontierFlux is in canonical JW, the coeff vec 
        # only differs up to a sign so can use the Topp-Hatt coeffs here:
        pvec = frontier_bias_pvec(self.coeffs_topphatt, g, alpha=self.alpha, g_eps=self.g_eps)
        
        n_samples, alloc, refs = self.get_sampling_allocation(t, self.coeffs_topphatt)
        if self.verbose:
            print(
                f"> At {t=:.2f} with target error {self.eps_evolution=}, need to sample "
                f"{n_samples} terms per circuit instance."
            )
            print(
                f"> For the {len(refs)} chosen reference determinants, allocating the "
                f"{self.n_circuit_instances} total circuit instances as "
                f"{' - '.join(map(str, alloc.tolist()))}."
            )
        refs = refs[alloc > 0]
        alloc = alloc[alloc > 0]
        # encode the reference states
        refs_topphatt = np.asarray([self.encoding.hartree_fock_state(ref) for ref in refs])

        async_dispatch = _cudaq_use_async_dispatch(use_async)
        target = cudaq.get_target()
        if self.verbose:
            mode = "async (sample_async)" if async_dispatch else "sync (sample)"
            print(f"> CUDA-Q sampling via {mode} on target '{target.name}'")
            
        per_ref_kernels, per_ref_samples = build_sparsto_kernels_per_ref(
            self.paulistrings_topphatt,
            self.coeffs_topphatt,
            self.num_qubits,
            reference_dets=refs_topphatt,
            allocation=alloc,
            pvec=pvec,
            t=t,
            n_samples=n_samples,
        )

        job_dir = self._job_dir()
        if job_dir.exists():
            for stale in job_dir.glob("job_*"):
                stale.unlink()
        else:
            job_dir.mkdir(parents=True, exist_ok=True)

        n_per_ref = np.asarray([len(ks) for ks in per_ref_kernels], dtype=int)
        flat_idx = 0
        if async_dispatch:
            # Submit the full batch before any blocking wait; persist futures in order.
            for kernels in per_ref_kernels:
                for kernel in kernels:
                    fut = cudaq.sample_async(kernel, shots_count=self.shots)
                    (job_dir / f"job_{flat_idx:04d}.future").write_text(str(fut))
                    flat_idx += 1
            dispatch_mode = "async"
        else:
            # Local backends cannot persist futures; store completed counts instead.
            for kernels in per_ref_kernels:
                for kernel in kernels:
                    sample = cudaq.sample(kernel, shots_count=self.shots)
                    bitstrings, frequencies = zip(*sample.items())
                    np.savez(
                        job_dir / f"job_{flat_idx:04d}.npz",
                        bitstrings=np.asarray(bitstrings),
                        frequencies=np.asarray(frequencies, dtype=float),
                    )
                    flat_idx += 1
            dispatch_mode = "sync"

        np.savez(
            self._submission_meta_path(),
            t=t,
            shots=self.shots,
            eps_evolution=self.eps_evolution,
            n_circuit_instances=self.n_circuit_instances,
            n_refs=len(alloc),
            alpha=self.alpha,
            g_eps=self.g_eps,
            alloc_power=self.alloc_power,
            n_samples=n_samples,
            alloc=alloc,
            refs=refs,
            refs_encoded=refs_topphatt,
            pvec=pvec,
            n_per_ref=n_per_ref,
            per_ref_samples=np.array(per_ref_samples, dtype=object),
            n_jobs=flat_idx,
            dispatch_mode=np.asarray(dispatch_mode),
            target_name=np.asarray(target.name),
        )
        if self.verbose:
            print(
                f"> Submitted {flat_idx} circuit(s) "
                f"({len(n_per_ref)} ref(s); mode={dispatch_mode}). "
                f"Job handles in {job_dir}"
            )

        return self._submission_meta_path()

    def save_measurements_and_qubit_populations(self, meta_path: Path) -> None:
        """Collect completed job results and save measurements / qubit populations.

        Requires a prior ``construct_and_submit_circuits(t)`` for the current
        iteration. Remote async jobs are resolved via persisted CUDA-Q futures;
        local sync jobs load the counts written at submission time.
        """
        if isinstance(meta_path, str):
            meta_path = Path(meta_path)

        if not meta_path.exists():
            raise FileNotFoundError(
                f"No submission data at {meta_path}. "
                "Call construct_and_submit_circuits(t) first."
            )
        sub = np.load(meta_path, allow_pickle=False)
        shots = int(sub["shots"])
        n_per_ref = np.asarray(sub["n_per_ref"], dtype=int)
        dispatch_mode = np.asarray(sub["dispatch_mode"]).item()
        job_dir = self._job_dir()

        samples_per_ref = collect_job_samples(
            job_dir,
            n_per_ref=n_per_ref,
            dispatch_mode=dispatch_mode,
        )
        measurements_pooled, population_avg_per_ref, frequencies_per_ref = (
            process_samples_per_ref(
                self.encoding,
                samples_per_ref,
                shots=shots,
            )
        )
        if not (
            len(measurements_pooled)
            == len(population_avg_per_ref)
            == len(frequencies_per_ref)
        ):
            raise ValueError(
                "measurements, populations, and frequencies must have the same length"
            )

        # Save all scalar and shared parameters once
        save_dict = dict(
            t=float(sub["t"]),
            # circuit parameters
            shots=shots,
            eps_evolution=float(sub["eps_evolution"]),
            n_circuit_instances=int(sub["n_circuit_instances"]),
            n_refs=int(sub["n_refs"]),
            # sampling parameters
            alpha=float(sub["alpha"]),
            g_eps=float(sub["g_eps"]),
            alloc_power=float(sub["alloc_power"]),
            n_samples=int(sub["n_samples"]),
            alloc=sub["alloc"],
            refs=sub["refs"],
            refs_encoded=sub["refs_encoded"],
            pvec=sub["pvec"],
        )
        # Add each measurement and population result under its own key for each ref
        for idx, (meas, pop, freq) in enumerate(
            zip(measurements_pooled, population_avg_per_ref, frequencies_per_ref)
        ):
            save_dict[f"measurements_{idx}"] = meas
            save_dict[f"populations_{idx}"] = pop
            save_dict[f"frequencies_{idx}"] = freq
        np.savez(self.temp_dir / f"measurement_data_{self._itcount}.npz", **save_dict)
        if self.verbose:
            print(
                f"> Saved measurement data for {len(measurements_pooled)} ref(s) "
                f"to {self.temp_dir / f'measurement_data_{self._itcount}.npz'}"
            )

    def extract_new_configurations(self) -> NDArray[np.bool]:
        """Recover measurements and run two occupancy-biased Dice expansions.

        Recovered bitstrings are always added to the variational space. Dice
        heat-bath is then called twice per circuit reference, never on a mixed
        seed: once from the screened CI determinants, and once from the circuit
        reference plus a small recovered subset (frequency-ranked when shot
        counts are peaked, otherwise nearest in Hamming distance to the ref).
        """
        meas_data = np.load(self.temp_dir / f"measurement_data_{self._itcount}.npz")
        refs = np.asarray(meas_data["refs"], dtype=bool)
        if self.states.size:
            confs_to_expand = self.states[self.amps > self.eps_screen]
        else:
            confs_to_expand = np.empty((0, self.num_qubits), dtype=bool)

        new_configs = []

        for idx in range(int(meas_data["n_refs"])):
            measurements = np.asarray(meas_data[f"measurements_{idx}"], dtype=bool)
            populations = np.asarray(meas_data[f"populations_{idx}"], dtype=float)
            freq_key = f"frequencies_{idx}"
            if freq_key in meas_data.files:
                frequencies = np.asarray(meas_data[freq_key], dtype=float)
            else:
                frequencies = np.ones(len(measurements), dtype=float)

            p_rec = populations.astype(float, copy=True)
            p_span = float(p_rec.max() - p_rec.min()) if p_rec.size else 0.0
            if p_span > 0.0:
                p_rec = (p_rec - p_rec.min()) / p_span

            recovered, rec_weights = recover_particle_number(
                measurements,
                self.nelec,
                p_rec,
                max_hamming=self.max_hamming,
                greedy=True,
                frequencies=frequencies,
            )
            if recovered.size:
                new_configs.append(recovered)

            spat = spin_to_spatial_populations(populations, self.norb)
            orbital_bias = qubit_population_bias(
                spat, bias=self.pop_bias, floor=self.pop_floor
            )
            propose_kw = dict(
                h1=self.h1_mo,
                eri=self.eri_mo,
                norb=self.norb,
                nelec=self.nelec,
                populations=orbital_bias,
                epsilon1=self.eps_expand,
                mode=self.pop_mode,
                maxiter=1,
            )
            if confs_to_expand.size:
                new_configs.append(
                    propose_configurations(reference_configs=confs_to_expand, **propose_kw)
                )

            ref_i = np.asarray(refs[idx] if refs.ndim == 2 else refs, dtype=bool)
            selected = select_recovered_seed(
                recovered,
                rec_weights,
                ref_i,
                n_keep=self.n_recovered_seed,
                freq_contrast=self.freq_contrast,
            )
            seed_q = ref_i[None, :]
            if selected.size:
                seed_q = np.vstack([seed_q, selected])
            keep, _ = unique_boolean_rows(seed_q)
            seed_q = seed_q[keep]
            new_configs.append(
                propose_configurations(reference_configs=seed_q, **propose_kw)
            )

        nonempty = [c for c in new_configs if np.asarray(c).size]
        if not nonempty:
            return np.empty((0, self.num_qubits), dtype=bool)
        stacked = np.vstack(nonempty)
        keep, _ = unique_boolean_rows(stacked)
        return stacked[keep]

    def solve_expanded_subspace(self, new_configs: NDArray[np.bool]) -> None:
        """
        Solve the configuration interaction problem for a given subspace.
        """
        # Add the new configurations to the wavefunction.
        if self.verbose:
            print(
                f"> Adding {new_configs.shape[0]} new configurations to the wavefunction."
            )
        self.solver.expand(new_configs)
        if self.verbose:
            print(
                f"\t> {self.solver.energy = :.8f} (total configurations = {self.solver.n_configs})"
            )
        # Truncate the wavefunction based on the truncation threshold.
        if self.verbose:
            print(
                f"> Truncating wavefunction with threshold {self.trunc_thresh = :.2e}."
            )
        self.solver.truncate(self.trunc_thresh)
        if self.verbose:
            print(
                f"\t> {self.solver.energy = :.8f} (total configurations = {self.solver.n_configs})\n"
            )
        # Update the wavefunction information.
        self.update_wf_info()
        self._itcount += 1

    def run(
        self,
        ref_init: NDArray[np.bool],
        maxiter: int = 5,
        t_max: float = 1.0,
        conv_tol: float = 1e-5,
    ) -> None:
        """
        Run the iterative solver.
        """
        self.reset(ref_init)
        self._qsci_trace = [(self.solver.energy, self.solver.n_configs)]

        t = 1 / maxiter
        e_prev = 0.0

        def converged() -> bool:
            return (
                abs(e_prev - self.solver.energy) < conv_tol
                or not self._itcount < maxiter
            )

        while not converged():
            e_prev = self.solver.energy

            print(
                f"******* Iteration {self._itcount + 1}/{maxiter} ({t = :.2f}) *******\n"
            )

            # Construct/submit circuits, then collect & save results once jobs complete.
            # NOTE: Term sampling is biased by the flux function, which corresponds with the
            #       effective wavefunction "mass" carried out of the current variational
            #       space by each Hamiltonian Pauli term.
            meta_path = self.construct_and_submit_circuits(t=t)
            self.save_measurements_and_qubit_populations(meta_path=meta_path)

            # Recover near-miss bitstrings, then occupancy-biased expansion from
            # screened CI dets and (separately) from the circuit ref + recovered seed.
            new_configs = self.extract_new_configurations()

            # Add the new configurations to the solver and run the configuration interaction
            # routine. This also truncates the wavefunction based on the truncation threshold.
            # Running this method additionally upticks the internal counter `_itcount`.
            self.solve_expanded_subspace(new_configs)

            self._qsci_trace.append((self.solver.energy, self.solver.n_configs))

            # next time step
            t += (t_max - (1 / maxiter)) / (maxiter - 1)


def get_fermionic_hamiltonian(h1, eri, ecore, norb) -> fr.core.FermionHamiltonian:
    """Get a Fermionic Hamiltonian from MO integrals (interleaved spin-orbitals)."""
    eri_full = ao2mo.restore(1, np.asarray(eri), norb)
    n = 2 * norb
    h2_phys = eri_full.transpose(0, 2, 3, 1)
    h1s = np.zeros((n, n))
    h2s = np.zeros((n, n, n, n))
    for p in range(norb):
        for q in range(norb):
            h1s[2 * p, 2 * q] = h1s[2 * p + 1, 2 * q + 1] = h1[p, q]
            for r in range(norb):
                for s in range(norb):
                    v = h2_phys[p, q, r, s]
                    h2s[2 * p, 2 * q, 2 * r, 2 * s] = v
                    h2s[2 * p + 1, 2 * q + 1, 2 * r + 1, 2 * s + 1] = v
                    h2s[2 * p, 2 * q + 1, 2 * r + 1, 2 * s] = v
                    h2s[2 * p + 1, 2 * q, 2 * r, 2 * s + 1] = v

    fham = fr.molecular_hamiltonian(h1s, 0.5*h2s, float(ecore))
    return fham

def qubit_population_bias(p, noise=1e-4, bias=1.0, floor=0.2):
    """Biasing weight in [0, 1]; bias>0 promotes fractionally occupied orbitals.

    ``floor`` is applied after normalisation so core/virtual orbitals keep a
    residual weight instead of having their integrals zeroed.
    """
    flatten = len(np.asarray(p).shape) == 1
    p = np.asarray(p, dtype=float).reshape(-1, np.asarray(p).shape[-1])
    f = p * (1 - p) + noise
    f = (f / np.max(f, axis=1)[:, None]) ** bias
    if floor:
        f = np.clip(f, floor, 1.0)
    return f.flatten() if flatten else f


def select_recovered_seed(
    recovered: NDArray[np.bool],
    weights: NDArray[np.floating],
    ref: NDArray[np.bool],
    *,
    n_keep: int,
    freq_contrast: float,
) -> NDArray[np.bool]:
    """Choose a small recovered subset for the quantum Dice seed.

    Peaked shot counts (``max/mean >= freq_contrast`` and ``max > 1``) keep the
    most frequent recovered dets. Otherwise ranks by Hamming distance to the
    circuit reference so a singleton/depolarized cloud is not sampled arbitrarily.
    """
    recovered = np.asarray(recovered, dtype=bool)
    if recovered.size == 0:
        return recovered.reshape(0, recovered.shape[-1] if recovered.ndim == 2 else 0)
    weights = np.asarray(weights, dtype=float).ravel()
    n_keep = max(int(n_keep), 0)
    if n_keep == 0:
        return recovered[:0]
    mean = float(weights.mean()) if weights.size else 0.0
    peaked = (
        weights.size
        and mean > 0.0
        and float(weights.max()) > 1.0
        and float(weights.max()) / mean >= float(freq_contrast)
    )
    if peaked:
        order = np.argsort(weights)[::-1]
    else:
        order = np.argsort((recovered != np.asarray(ref, dtype=bool)).sum(axis=1))
    return recovered[order[: min(n_keep, len(order))]]


def _cudaq_use_async_dispatch(use_async: bool | None = None) -> bool:
    """Prefer async sampling on remote QPUs (e.g. IQM); sync on local GPU/CPU.

    Auto-detects from the active ``cudaq`` target when ``use_async`` is ``None``.
    After ``cudaq.set_target("iqm", url=...)`` this returns True; after
    ``cudaq.set_target("nvidia")`` it returns False.
    """
    if use_async is not None:
        return bool(use_async)

    target = cudaq.get_target()
    return target.name == "iqm" or bool(target.is_remote())


def collect_job_samples(job_dir: Path, *, n_per_ref: np.ndarray, dispatch_mode: str):
    """Load job results in submission order, grouped by reference.

    ``dispatch_mode="async"`` reconstructs CUDA-Q futures from ``job_XXXX.future``
    files and blocks on ``.get()``. ``dispatch_mode="sync"`` loads precomputed
    counts from ``job_XXXX.npz`` written at submission time.
    """

    samples_per_ref = []
    flat_idx = 0
    for n_inst in n_per_ref:
        samples = []
        for _ in range(int(n_inst)):
            if dispatch_mode == "async":
                path = job_dir / f"job_{flat_idx:04d}.future"
                if not path.exists():
                    raise FileNotFoundError(f"Missing async job handle: {path}")
                fut = cudaq.AsyncSampleResult(path.read_text())
                samples.append(fut.get())
            elif dispatch_mode == "sync":
                path = job_dir / f"job_{flat_idx:04d}.npz"
                if not path.exists():
                    raise FileNotFoundError(f"Missing sync job result: {path}")
                data = np.load(path, allow_pickle=False)
                # Mimic cudaq.SampleResult.items() → (bitstring, frequency)
                samples.append(
                    list(
                        zip(
                            data["bitstrings"].tolist(),
                            data["frequencies"].tolist(),
                        )
                    )
                )
            else:
                raise ValueError(f"Unknown dispatch_mode={dispatch_mode!r}")
            flat_idx += 1
        samples_per_ref.append(samples)
    return samples_per_ref


def process_samples_per_ref(encoding: fr.JordanWigner, samples_per_ref, *, shots: int):
    """Convert per-ref sample results into unique bitstrings, counts, and mean populations."""
    
    meas_per_ref, pops_avg_per_ref, freqs_per_ref = [], [], []
    
    for samples in samples_per_ref:
        meas_gather = []
        pops_gather = []
        freq_gather = []
        for sample in samples:
            # cudaq.SampleResult or list[(bitstring, frequency)] from sync store
            items = sample.items() if hasattr(sample, "items") else sample
            measurements, frequencies = zip(*items)
            bits = np.array([[int(b) for b in m] for m in measurements], dtype=bool)
            # decode bitstrings here so correct ordering for orbital occupancies (pops)
            bits = encoding.decode(bits)
            freqs = np.asarray(frequencies, dtype=float)
            meas_gather.append(bits)
            freq_gather.append(freqs)
            pops_gather.append(np.sum(bits * (freqs[:, None] / shots), axis=0))

        meas = np.vstack(meas_gather)
        freqs = np.concatenate(freq_gather)
        keep, inverse = unique_boolean_rows(meas)
        meas_per_ref.append(meas[keep])
        freqs_per_ref.append(
            np.bincount(inverse, weights=freqs, minlength=len(keep))
        )
        pops_avg_per_ref.append(np.vstack(pops_gather).mean(axis=0))
        
    return meas_per_ref, pops_avg_per_ref, freqs_per_ref

def estimate_max_time(self, t_init=0.1, max_depth=200, tol=25) -> float:
    """ Estimates the maximum time for a given maximum depth.
        This time will also depend on the compilation error eps_evolution.
    """
    t = t_init
    current_depth = 0
    while abs(current_depth - max_depth) > tol:
        n_samples, alloc, refs = self.get_sampling_allocation(t, self.coeffs_topphatt)
        refs_topphatt = np.asarray([self.encoding.hartree_fock_state(ref) for ref in refs])
        per_ref_kernels, _ = build_sparsto_kernels_per_ref(
            self.paulistrings_topphatt,
            self.coeffs_topphatt,
            self.num_qubits,
            reference_dets=refs_topphatt,
            allocation=alloc,
            pvec=np.clip(np.abs(self.coeffs_topphatt), 0, 1),
            t=t,
            n_samples=n_samples,
        )
        current_depth = max([cudaq.estimate_resources(qc).depth for qc in per_ref_kernels[0]])
        t /= (current_depth / max_depth)        
        if self.verbose: print(t, current_depth)
    
    return t