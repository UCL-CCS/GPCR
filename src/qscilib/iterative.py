from datetime import datetime
from pathlib import Path

import numpy as np
from openfermion import InteractionOperator
from openfermion.transforms.opconversions.jordan_wigner import (
    _jordan_wigner_interaction_op,
)
from pyscf import ao2mo
from symmer.operators import PauliwordOp

from qscilib.circuit import (
    FrontierFlux,
    allocate_instances,
    frontier_bias_pvec,
    get_qdrift_kernel_instance_generator,
    pauli_arrays,
    qdrift_n_samples,
    unique_boolean_rows,
)
from qscilib.dice_backend import DiceSolver
from qscilib.expansion import propose_configurations, recover_particle_number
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

    n_refs: int = 4  # Number of reference determinants for sampling init at each step
    n_circuit_instances: int = 15  # Circuit instance budget for allocate at each step
    max_hamming: int = 2  # Maximum Hamming distance for recovery
    # in pvec for SparSto biasing: $p_l \propto |c_l|(g_l+\epsilon_g)^\alpha$
    # where g_l is the flux function g_l = || (I - \Pi_S) P_l\, |\psi> ||
    # and \Pi_S is the projector onto the support of the wavefunction
    alpha: float = 1.5  # Front biasing parameter
    g_eps: float = 0.01  # Front biasing epsilon
    eps_screen: float = 1e-3  # Screening threshold for population expansion
    eps_evolution: float = 0.1  # Time step for circuit sampling
    trunc_thresh: float = 1e-6  # Truncation threshold for wavefunction
    alloc_power: float = 0.5  # Allocation power for circuit instances
    shots: int = 2048  # Number of shots for circuit sampling
    pop_mode: str = "product"  # Population expansion mode
    pop_bias: float = 1.0  # Population bias for qubit population dynamics

    def __init__(
        self,
        h1_mo: np.ndarray[float],
        eri_mo: np.ndarray[float],
        norb: int,
        nelec: tuple[int, int],
        ecore: float,
        solver_class: SCISolver = DiceSolver,
        verbose: bool = True,
        temp_dir: str = "temp",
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
        self.nelec = nelec
        self.ecore = ecore
        self.verbose = verbose

        # initialize the solver
        self.solver = solver_class.from_integrals(h1_mo, eri_mo, norb, nelec, ecore)
        self.amps = None
        self.states = None

        # TODO: replace naive molecular_pauli_hamiltonian with different Fermionic encoding scheme.
        H_pauli = molecular_pauli_hamiltonian(h1_mo, eri_mo, ecore, norb)

        # TODO: Also need to define a decoding function for nontrivial encodings - placeholder below.
        self.fermionic_decoder = lambda x: x

        # only need the Pauli strings and coefficients for circuit construction:
        self.paulistrings, self.coeffs, self.x_block, self.num_qubits = pauli_arrays(
            H_pauli, drop_identity=True, normalise=True
        )
        if self.verbose:
            print(f"> {self.num_qubits = }, {len(self.paulistrings) = }")

        # build flux function for term biasing based on downstream wf coefficients
        self.flux = FrontierFlux(self.x_block, self.num_qubits)
        if self.verbose:
            print(f"> Unique X-patterns = {self.flux.n_unique_patterns}")

    def update_wf_info(self) -> None:
        """
        Update information from internally stored wavefunction.
        """
        wf = self.solver.wavefunction()
        self.amps = np.abs(np.asarray(wf.coeff_vec))
        self.states = np.asarray(wf.state_matrix, dtype=bool)

    def reset(self, config: np.ndarray[bool]) -> None:
        """
        Reset the solver to given configuration(s). E.g. HF initialization.
        """
        self._itcount = 0
        self.solver.reset(config)
        if self.verbose:
            print(f"> Energy after reset = {self.solver.energy:.8f} Ha\n")
        self.update_wf_info()

    def get_biasing_vector(self) -> np.ndarray[float]:
        """
        Build biasing vector for term selection based on wavefunction coefficients.

        Frontier-biased inclusion probabilities (alpha=0 is plain qDRIFT).
        """
        if self.amps is None or self.states is None:
            raise ValueError("Wavefunction information not yet updated.")
        g = self.flux(self.states, self.amps)
        pvec = frontier_bias_pvec(self.coeffs, g, alpha=self.alpha, g_eps=self.g_eps)
        return pvec

    def get_sampling_allocation(
        self, t: float
    ) -> tuple[int, np.ndarray[int], np.ndarray[bool]]:
        """
        Allocate instances based on wavefunction coefficients.
        """
        n_samples = qdrift_n_samples(self.coeffs, t, self.eps_evolution)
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
        """Construct frontier-biased qDRIFT circuits and submit them to the backend.

        On remote targets (e.g. ``cudaq.set_target("iqm", ...)``) jobs are submitted
        with ``sample_async`` and future payloads are written under ``jobs_{it}/`` so
        results can be collected later. On local GPU/CPU targets, circuits are
        sampled synchronously and raw counts are stored immediately (local CUDA-Q
        futures cannot be persisted).

        Job order is reference-major: all instances for ref 0, then ref 1, ...
        """
        import cudaq

        pvec = self.get_biasing_vector()
        n_samples, alloc, refs = self.get_sampling_allocation(t)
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

        async_dispatch = _cudaq_use_async_dispatch(use_async)
        target = cudaq.get_target()
        if self.verbose:
            mode = "async (sample_async)" if async_dispatch else "sync (sample)"
            print(f"> CUDA-Q sampling via {mode} on target '{target.name}'")

        per_ref_kernels = build_qdrift_kernels_per_ref(
            self.paulistrings,
            self.coeffs,
            self.num_qubits,
            reference_dets=refs,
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
            pvec=pvec,
            n_per_ref=n_per_ref,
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
        measurements_pooled, population_avg_per_ref = process_samples_per_ref(
            samples_per_ref,
            shots=shots,
        )
        if len(measurements_pooled) != len(population_avg_per_ref):
            raise ValueError(
                "measurements_pooled and population_avg_per_ref must have the same length"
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
            pvec=sub["pvec"],
        )
        # Add each measurement and population result under its own key for each ref
        for idx, (meas, pop) in enumerate(
            zip(measurements_pooled, population_avg_per_ref)
        ):
            save_dict[f"measurements_{idx}"] = meas
            save_dict[f"populations_{idx}"] = pop
        np.savez(self.temp_dir / f"measurement_data_{self._itcount}.npz", **save_dict)
        if self.verbose:
            print(
                f"> Saved measurement data for {len(measurements_pooled)} ref(s) "
                f"to {self.temp_dir / f'measurement_data_{self._itcount}.npz'}"
            )

    def extract_new_configurations(self) -> np.ndarray[bool]:
        """
        Extract new configurations from measurements, including .
        """
        meas_data = np.load(self.temp_dir / f"measurement_data_{self._itcount}.npz")

        new_configs = []

        for idx in range(meas_data["n_refs"]):
            measurements = meas_data[f"measurements_{idx}"]
            populations = meas_data[f"populations_{idx}"]
            # Fermionic decoding. For populations need to ensure spin ordering is also canonical.
            measurements_decoded = self.fermionic_decoder(measurements)
            populations_decoded = self.fermionic_decoder(populations)
            # identify any measurements that are already valid configs:
            # in_sector = itsolver.solver.filter_configurations(measurements_decoded)
            # NOTE: no need to filter as the recovery scheme should already capture those configs
            #       (i.e. those with Hamming distance = 0). We perform here just to check how many
            #       additional configs were recovered beyond those already in the sector.
            # recover any near-miss bitstrings using the populations to rebias:
            recovered = recover_particle_number(
                measurements_decoded,
                self.nelec,
                populations_decoded,
                max_hamming=self.max_hamming,
                greedy=True,
            )
            new_configs.append(recovered)
            # Population-biased expansion
            confs_to_expand = self.states[self.amps > self.eps_screen]
            orbital_bias = qubit_population_bias(
                populations_decoded, bias=self.pop_bias
            )
            proposals = propose_configurations(
                self.h1_mo,
                self.eri_mo,
                self.norb,
                self.nelec,
                orbital_bias,
                confs_to_expand,
                epsilon1=self.eps_screen,
                mode=self.pop_mode,
                maxiter=1,
            )
            new_configs.append(proposals)

        # stack and remove duplicates
        new_configs = np.vstack(new_configs)
        new_configs = np.unique(new_configs, axis=0)
        return new_configs

    def solve_expanded_subspace(self, new_configs: np.ndarray[bool]) -> None:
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
        ref_init: np.ndarray[bool],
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

            # Extract new configurations from measurements. this includes a Hamming-based
            # recovery of near-miss bitstrings, and a qubit population biased expansion.
            new_configs = self.extract_new_configurations()

            # Add the new configurations to the solver and run the configuration interaction
            # routine. This also truncates the wavefunction based on the truncation threshold.
            # Running this method additionally upticks the internal counter `_itcount`.
            self.solve_expanded_subspace(new_configs)

            self._qsci_trace.append((self.solver.energy, self.solver.n_configs))

            # next time step
            t += (t_max - (1 / maxiter)) / (maxiter - 1)


# Utils below:


def molecular_pauli_hamiltonian(h1, eri, ecore, norb):
    """symmer PauliwordOp from MO integrals (interleaved spin-orbitals)."""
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
    io = InteractionOperator(float(ecore), h1s, 0.5 * h2s)
    qop = _jordan_wigner_interaction_op(io, n_qubits=n)
    return PauliwordOp.from_openfermion(qop, n_qubits=n)


def qubit_population_bias(p, noise=1e-4, bias=1.0):
    """Biasing weight in [0, 1]; bias>0 promotes fractionally occupied orbitals."""
    flatten = len(np.asarray(p).shape) == 1
    p = np.asarray(p, dtype=float).reshape(-1, np.asarray(p).shape[-1])
    f = p * (1 - p) + noise
    f = (f / np.max(f, axis=1)[:, None]) ** bias
    return f.flatten() if flatten else f


def _cudaq_use_async_dispatch(use_async: bool | None = None) -> bool:
    """Prefer async sampling on remote QPUs (e.g. IQM); sync on local GPU/CPU.

    Auto-detects from the active ``cudaq`` target when ``use_async`` is ``None``.
    After ``cudaq.set_target("iqm", url=...)`` this returns True; after
    ``cudaq.set_target("nvidia")`` it returns False.
    """
    if use_async is not None:
        return bool(use_async)
    import cudaq

    target = cudaq.get_target()
    return target.name == "iqm" or bool(target.is_remote())


def build_qdrift_kernels_per_ref(
    paulistrings,
    coefficients,
    num_qubits,
    reference_dets,
    allocation,
    pvec,
    t,
    *,
    n_samples,
):
    """Build qDRIFT kernels grouped by reference (skips zero-allocation refs)."""
    per_ref_kernels = []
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
        per_ref_kernels.append([gen() for _ in range(int(n_inst))])
    return per_ref_kernels


def collect_job_samples(job_dir: Path, *, n_per_ref: np.ndarray, dispatch_mode: str):
    """Load job results in submission order, grouped by reference.

    ``dispatch_mode="async"`` reconstructs CUDA-Q futures from ``job_XXXX.future``
    files and blocks on ``.get()``. ``dispatch_mode="sync"`` loads precomputed
    counts from ``job_XXXX.npz`` written at submission time.
    """
    import cudaq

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


def process_samples_per_ref(samples_per_ref, *, shots: int):
    """Convert per-ref sample results into unique bitstrings and mean populations."""
    meas_per_ref, pops_avg_per_ref = [], []
    for samples in samples_per_ref:
        meas_gather = []
        pops_gather = []
        for sample in samples:
            # cudaq.SampleResult or list[(bitstring, frequency)] from sync store
            items = sample.items() if hasattr(sample, "items") else sample
            measurements, frequencies = zip(*items)
            bits = np.array([[int(b) for b in m] for m in measurements], dtype=bool)
            freqs = np.asarray(frequencies, dtype=float)
            meas_gather.append(bits)
            pops_gather.append(np.sum(bits * (freqs[:, None] / shots), axis=0))

        meas = np.vstack(meas_gather)
        keep, _ = unique_boolean_rows(meas)
        meas_per_ref.append(meas[keep])
        pops_avg_per_ref.append(np.vstack(pops_gather).mean(axis=0))
    return meas_per_ref, pops_avg_per_ref


def get_measurements(
    paulistrings,
    coefficients,
    num_qubits,
    reference_dets,
    allocation,
    pvec,
    t,
    *,
    n_samples,
    shots,
    use_async: bool | None = None,
    verbose: bool = False,
):
    """Pool frontier-biased qDRIFT circuits; return (unique bits, per-instance pops).

    Convenience wrapper that submits and collects in one call. Prefer
    ``IterativeQSCI.construct_and_submit_circuits`` /
    ``save_measurements_and_qubit_populations`` when submission and result
    collection need to be separated (e.g. IQM queue latency).
    """
    import cudaq

    async_dispatch = _cudaq_use_async_dispatch(use_async)
    if verbose:
        target = cudaq.get_target()
        mode = "async (sample_async)" if async_dispatch else "sync (sample)"
        print(f"> CUDA-Q sampling via {mode} on target '{target.name}'")

    per_ref_kernels = build_qdrift_kernels_per_ref(
        paulistrings,
        coefficients,
        num_qubits,
        reference_dets=reference_dets,
        allocation=allocation,
        pvec=pvec,
        t=t,
        n_samples=n_samples,
    )
    if async_dispatch:
        futures_per_ref = [
            [cudaq.sample_async(k, shots_count=shots) for k in kernels]
            for kernels in per_ref_kernels
        ]
        samples_per_ref = [
            [fut.get() for fut in futures] for futures in futures_per_ref
        ]
    else:
        samples_per_ref = [
            [cudaq.sample(k, shots_count=shots) for k in kernels]
            for kernels in per_ref_kernels
        ]
    return process_samples_per_ref(samples_per_ref, shots=shots)
