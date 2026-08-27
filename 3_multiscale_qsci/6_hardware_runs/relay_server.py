"""IQM-compatible relay server: cudaq submits circuits here as if this were
the real device, and this server executes them on the real device via
Qiskit/IQMProvider and relays back the real results.

cudaq's IQM target cannot authenticate against the real server directly
(rejected with 401 using a token that authenticates successfully via
IQMProvider), so this exists as a stand-in target for cudaq: it accepts
cudaq's compiled circuit, converts it to a Qiskit circuit, submits that to
the real device, and answers cudaq's status/result polling with the real
outcome. From qscilib's point of view, nothing changes -- it only ever
talks to a `cudaq.set_target("iqm", url=...)` target as usual.

Run as a separate process (subprocess.Popen), not a thread: threading shares
the caller's GIL with cudaq's blocking native HTTP calls, which deadlocks.

JobStore fetches the real device's qubits/connectivity itself (so cudaq
compiles circuits that are actually valid on real hardware instead of
routing against an unconstrained graph), and re-fetches it -- along with the
transpilation target and, for REM modes, readout calibration -- on a
--refresh-interval (default: daily) so long-running sessions don't silently
submit against calibration data that's gone stale. See JobStore._refresh.

--mode selects an error-reduction pass applied to every circuit this relay
submits (see error_reduction.py):
  raw           - submit as-is (default).
  twirl         - average over several Pauli-twirled variants of each circuit.
  rem           - full joint readout error mitigation (apply_rem) -- corrects
                  the whole measured bitstring distribution, at a cost that
                  doesn't scale to circuits with many measured qubits and a
                  wide spread of distinct observed outcomes.
  rem_occ       - scalable readout error mitigation (apply_occupation_rem) --
                  corrects each qubit's own marginal occupation probability
                  independently instead of the full joint distribution;
                  O(n_qubits), stays cheap at qubit counts where `rem` does
                  not.
  twirl_rem     - twirl + rem.
  twirl_rem_occ - twirl + rem_occ.
Every submission (raw counts and, where applicable, the mitigated counts) is
saved under --results-dir, tagged with the mode, so runs in different modes
can be compared afterwards.

error_reduction.py (and the iqm-error-reduction-tools package it needs) is
only imported lazily, when --mode actually requires it -- raw mode has no
dependency on that package and must keep working even where it isn't
installed.
"""
import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
from dump_utils import build_qiskit_circuit
from iqm.qiskit_iqm import IQMProvider
from qiskit import QuantumCircuit, transpile

from real_topology import fetch_real_topology
from results_utils import save_results

MOCK_TOKEN = "Bearer good_access_token"
DEFAULT_TWIRL_INSTANCES = 8
REFRESH_INTERVAL_SECONDS = 24 * 60 * 60  # IQM recalibrates roughly daily -- see JobStore._refresh

TWIRL_MODES = ("twirl", "twirl_rem", "twirl_rem_occ")
FULL_REM_MODES = ("rem", "twirl_rem")
OCC_REM_MODES = ("rem_occ", "twirl_rem_occ")


def _real_counts_batch(qiskit_counts, instructions, physical_labels):
    """Build the counts_batch cudaq expects back: exactly the qubits it
    explicitly measured, nothing else.

    Not every qubit touched by a gate is measured -- routing a circuit onto
    real (sparser) hardware connectivity can require SWAP-based routing
    through intermediate qubits that never appear in a `measure` instruction.
    cudaq only expects the qubits it explicitly asked to measure in the
    response (confirmed: including the extra ones, even with a placeholder
    key, breaks cudaq's internal reordering with an invalid-index error), so
    those positions are marginalized out here -- dropped from both the
    bitstring and measurement_keys, summing counts across whatever
    (irrelevant) values they happened to take.

    Qiskit's get_counts() bitstrings are little-endian (rightmost char =
    clbit 0); reversed first so index 0 corresponds to physical_labels[0],
    matching the convention IQM's real counts format uses.
    """
    key_by_qubit = {
        instr["qubits"][0]: instr["args"]["key"]
        for instr in instructions
        if instr["name"] == "measure"
    }
    measured_positions = [i for i, label in enumerate(physical_labels) if label in key_by_qubit]
    measurement_keys = [key_by_qubit[physical_labels[i]] for i in measured_positions]

    counts: dict[str, int] = {}
    for bits, n in qiskit_counts.items():
        reversed_bits = bits[::-1]
        filtered = "".join(reversed_bits[i] for i in measured_positions)
        counts[filtered] = counts.get(filtered, 0) + n

    return [{"measurement_keys": measurement_keys, "counts": counts}]


class JobStore:
    """Submission blocks until the real job actually finishes, storing only
    the terminal state ("ready" or "failed"). This is deliberate: cudaq's
    polling loop is only confirmed to correctly recognize "ready" as done
    (seen twice); whether it correctly treats some intermediate/"pending"
    status as "keep waiting" rather than an error has never been verified.
    Blocking here means cudaq's first status check always sees a terminal
    state, so that gap never gets exercised. Trades away overlap between
    multiple circuit submissions (acceptable for now, revisit if real-hardware
    queue times make this too slow once several circuits are submitted per
    iteration).

    Self-refreshing: re-fetches the backend, the physical qubit indices
    submit() uses as an explicit transpile initial_layout, and -- for REM
    modes -- readout calibration, from scratch whenever more than
    --refresh-interval seconds
    have passed since the last fetch (default: daily, matching IQM's actual
    recalibration cadence). Necessary, not just nice-to-have: a job was
    rejected by the device with "('QB14', 'QB8') is not allowed as locus for
    'cz'" after ~3 days without a refresh, even though it transpiled cleanly
    against data fetched once at startup -- IQMBackend's target reflects a
    snapshot fixed at construction time, not live data, so anything cached
    from an earlier fetch can silently go stale mid-run. Refreshing only the
    calibration_set_id (rather than rebuilding the backend/target from
    scratch) would be cheaper, but a backend's own Target is fixed at
    construction time regardless of what calibration_set_id says afterward,
    so a full re-fetch is what's actually needed."""

    def __init__(self, iqm_server_url, quantum_computer, mode="raw", twirl_instances=DEFAULT_TWIRL_INSTANCES,
                 results_dir=None, refresh_interval=REFRESH_INTERVAL_SECONDS, n_qubits_needed=None,
                 max_shots_per_batch=None, twirl_multicircuit=False, max_circuits_per_job=None,
                 dry_run=False):
        self.iqm_server_url = iqm_server_url
        self.quantum_computer = quantum_computer
        self.mode = mode
        # When True, backend.run() is replaced with a stub returning
        # synthetic all-zero-bitstring counts (see _install_dry_run_stub)
        # once _refresh() constructs the real backend -- every other step
        # (real topology/calibration fetch, cudaq's real compile+routing,
        # this relay's real transpile, circuit_stats) stays exactly as it
        # would for a real hardware run, so circuit-structure analysis (e.g.
        # comparing cudaq's own placement against iqm-qubit-selector's) is
        # faithful without spending any actual QPU shots.
        self.dry_run = dry_run
        self.twirl_instances = twirl_instances
        self.results_dir = results_dir
        self.refresh_interval = refresh_interval
        self.max_shots_per_batch = max_shots_per_batch
        # twirl_multicircuit selects error_reduction.twirl_and_run_multicircuit
        # (many twirl instances submitted together in one job) instead of the
        # default twirl_and_run (one job per instance) -- see that function's
        # docstring for why this matters once twirl_instances is large.
        # Deliberately a separate flag rather than changing what twirl mode
        # does by default, so which dispatch strategy produced a given
        # result stays explicit (recorded in every saved payload) rather
        # than silently redefined.
        self.twirl_multicircuit = twirl_multicircuit
        self.max_circuits_per_job = max_circuits_per_job
        self.n_qubits_needed = n_qubits_needed
        self.rng = np.random.default_rng(42)
        self.jobs = {}
        self.lock = threading.Lock()

        self.backend = None
        self.qubits = None
        self.qubit_connectivity = None
        self.prx_excluded_qubits = None
        self.clean_names = None
        self.real_to_clean = None
        self.clean_to_real = None
        self.readout_errors = None
        self._last_refresh = None
        # cudaq is confirmed to disregard the 'prx' loci advisory entirely
        # (a PRX-ineligible qubit still gets an actual prx placed on it) --
        # not something retried/fixed per submission, so the warning below
        # only needs saying once per refresh cycle (the PRX-ineligible qubit
        # can change across refreshes), not once per circuit.
        self._prx_violation_warned = False
        self._refresh()

    @staticmethod
    def _install_dry_run_stub(backend):
        """Replaces backend.run with a stub returning synthetic
        all-zero-bitstring counts totalling the requested shots -- see
        self.dry_run's docstring in __init__ for why this is safe/faithful
        for circuit-structure analysis. Mirrors qiskit-iqm's real
        backend.run(circuits, shots=N) -> job.result().get_counts()
        interface: a single QuantumCircuit returns one counts dict, a list
        of QuantumCircuits (the multicircuit-dispatch path) returns a list
        of counts dicts in the same order -- both call sites in
        error_reduction.py rely on this shape.
        """
        class _DryRunResult:
            def __init__(self, counts):
                self._counts = counts

            def get_counts(self, *_args, **_kwargs):
                return self._counts

        class _DryRunJob:
            def __init__(self, counts):
                self._counts = counts
                self._id = f"dry-run-{uuid.uuid4()}"

            def result(self):
                return _DryRunResult(self._counts)

            def job_id(self):
                # checkpointing callbacks (see error_reduction.py's
                # on_job_submitted calls) expect this method -- a synthetic
                # ID is fine since nothing ever retrieves a dry-run job by
                # it, unlike a real qiskit-iqm Job's job_id().
                return self._id

        def _dry_run_run(circuits, shots=None, **_kwargs):
            if isinstance(circuits, list):
                counts = [{"0" * qc.num_clbits: shots} for qc in circuits]
            else:
                counts = {"0" * circuits.num_clbits: shots}
            return _DryRunJob(counts)

        backend.run = _dry_run_run

    def _refresh(self):
        provider = IQMProvider(self.iqm_server_url, quantum_computer=self.quantum_computer)
        backend = provider.get_backend()
        topo = fetch_real_topology(
            backend,
            n_qubits_needed=self.n_qubits_needed,
            iqm_server_url=self.iqm_server_url,
            quantum_computer=self.quantum_computer,
        )

        if self.dry_run:
            self._install_dry_run_stub(backend)
        self.backend = backend
        self.qubits = topo["qubits"]
        self.qubit_connectivity = topo["qubit_connectivity"]
        self.prx_excluded_qubits = topo["prx_excluded_qubits"]

        # cudaq is advertised a CLEAN, gapless qubit namespace (QB1..QBN,
        # purely positional, unrelated to real hardware names) instead of
        # our real qubit names directly. Motivation: cudaq's compiled
        # circuits reproducibly reference a qubit name ("QB34") that exists
        # nowhere in what we advertise, in Qiskit's own backend, or in
        # qiskit-iqm's own name table -- confirmed independent of topology
        # shape, transpile strategy, and sync/async dispatch (see
        # real_topology.py's module docstring). "QB34" is exactly the
        # permanently-missing name at this device's one naming gap. NVIDIA's
        # own reference mock server for cudaq's IQM integration (dual
        # NVIDIA/IQM copyright, bundled as a cudaq example) only ever
        # advertises a fully sequential QB1..QB54 namespace with no interior
        # gaps -- softly excluding a qubit from the 'prx' gate's loci only,
        # never from the qubit list itself -- suggesting cudaq's IQM-target
        # compiler may never have been exercised against a namespace with an
        # actual missing name in the middle. Advertising a clean, always-
        # gapless QB1..QBN space (however many real qubits are usable this
        # refresh) sidesteps that entirely: there is no gap for cudaq to
        # mis-derive a name across, regardless of how it internally computes
        # qubit names. submit() translates cudaq's compiled circuit back to
        # real hardware names via clean_to_real before doing anything else.
        self.clean_names = [f"QB{i + 1}" for i in range(len(self.qubits))]
        self.real_to_clean = dict(zip(self.qubits, self.clean_names))
        self.clean_to_real = dict(zip(self.clean_names, self.qubits))

        if self.mode in FULL_REM_MODES + OCC_REM_MODES:
            from error_reduction import calibrate_readout
            print(f"Calibrating readout error rates for all {backend.num_qubits} qubits...", flush=True)
            self.readout_errors, calibration_raw_counts = calibrate_readout(backend)
            if self.results_dir:
                save_results(
                    self.results_dir,
                    label=f"rem_calibration_{self.mode}",
                    payload={
                        "mode": self.mode,
                        "readout_errors": self.readout_errors,
                        "raw_counts": calibration_raw_counts,
                    },
                )

        self._last_refresh = time.time()
        self._prx_violation_warned = False
        n_prx_eligible = len(self.qubits) - len(self.prx_excluded_qubits)
        print(f"Refreshed from {backend.name}: {len(self.qubits)} usable qubits "
              f"({n_prx_eligible} computational-eligible, {len(self.prx_excluded_qubits)} PRX-excluded "
              f"but still routable), {len(self.qubit_connectivity)} connectivity edges", flush=True)

    def _maybe_refresh(self):
        if time.time() - self._last_refresh > self.refresh_interval:
            self._refresh()

    def _checkpoint_job_id(self, job_id, n_shots, batch_idx, instance_idx=None):
        """Called immediately after a real-hardware job is submitted, before
        waiting on its result -- see error_reduction.submit_batched's
        on_job_submitted. Recorded so the job stays recoverable via
        backend.retrieve_job(job_id) even if this process dies before ever
        seeing a result (a hang, a timeout, a crash elsewhere), independent
        of whether the batch/instance counts checkpoint below ever happens."""
        if not self.results_dir:
            return
        save_results(
            self.results_dir,
            label=f"job_submitted_{self.mode}",
            payload={
                "mode": self.mode,
                "job_id": job_id,
                "shots": n_shots,
                "batch_idx": batch_idx,
                "instance_idx": instance_idx,
            },
        )

    def _checkpoint_batch(self, counts, n_shots, batch_idx, instance_idx=None):
        """Called once a batch's real-hardware result is actually in hand --
        see error_reduction.submit_batched's on_batch. Saved immediately
        (not only once the full shots request across every batch/instance
        completes) so a mid-run failure only risks losing whatever batch was
        in flight, not every batch already completed."""
        if not self.results_dir:
            return
        save_results(
            self.results_dir,
            label=f"circuit_{self.mode}_batch",
            payload={
                "mode": self.mode,
                "shots": n_shots,
                "batch_idx": batch_idx,
                "instance_idx": instance_idx,
                "counts": counts,
            },
        )

    def _checkpoint_job_id_multicircuit(self, job_id, n_circuits, n_shots, group_idx):
        """Multicircuit-dispatch counterpart to _checkpoint_job_id -- a
        separate method (not a modification of it) since one job here
        covers a GROUP of twirl instances, not a single (instance, batch)
        pair, and the two checkpoint schemas shouldn't be conflated. See
        error_reduction.twirl_and_run_multicircuit's on_job_submitted."""
        if not self.results_dir:
            return
        save_results(
            self.results_dir,
            label=f"job_submitted_{self.mode}_multicircuit",
            payload={
                "mode": self.mode,
                "job_id": job_id,
                "n_circuits": n_circuits,
                "shots_per_instance": n_shots,
                "group_idx": group_idx,
            },
        )

    def _checkpoint_batch_multicircuit(self, group_counts, n_circuits, n_shots, group_idx):
        """Multicircuit-dispatch counterpart to _checkpoint_batch -- see
        error_reduction.twirl_and_run_multicircuit's on_batch. group_counts
        is a list of each circuit's own raw counts within the group, in
        submission order."""
        if not self.results_dir:
            return
        save_results(
            self.results_dir,
            label=f"circuit_{self.mode}_multicircuit_batch",
            payload={
                "mode": self.mode,
                "n_circuits": n_circuits,
                "shots_per_instance": n_shots,
                "group_idx": group_idx,
                "group_counts": group_counts,
            },
        )

    def submit(self, instructions, shots):
        job_id = str(uuid.uuid4())
        try:
            with self.lock:
                self._maybe_refresh()
                backend, readout_errors, qubits, prx_excluded_qubits, clean_to_real = (
                    self.backend, self.readout_errors, self.qubits, self.prx_excluded_qubits,
                    self.clean_to_real,
                )

                # Translate cudaq's compiled circuit from the clean, gapless
                # qubit namespace advertised over HTTP (see _refresh) back to
                # real hardware qubit names, before anything else touches
                # it. A KeyError here means cudaq referenced a clean name
                # outside QB1..QB{len(clean_to_real)} -- e.g. if it always
                # assumes a fixed qubit count for this device regardless of
                # what's advertised -- which would itself be a new, useful
                # finding rather than something to silently ignore.
                try:
                    instructions = [
                        {**instr, "qubits": [clean_to_real[q] for q in instr.get("qubits", [])]}
                        for instr in instructions
                    ]
                except KeyError as exc:
                    raise RuntimeError(
                        f"cudaq referenced clean qubit name {exc} outside the advertised clean "
                        f"namespace (QB1..QB{len(clean_to_real)}) -- suggests cudaq assumes a fixed "
                        f"qubit count/naming for this device regardless of what's advertised."
                    ) from exc

            # Sanity check on cudaq's own compiled output (now translated to
            # real names): every qubit it references should be one we
            # advertised, under its real name. Should always hold now that
            # translation above already raises on anything outside the
            # clean namespace -- kept as a second, independent check in case
            # clean_to_real itself ever maps to something stale.
            raw_qubits = {q for instr in instructions for q in instr.get("qubits", [])}
            unexpected_qubits = sorted(raw_qubits - set(qubits))
            if unexpected_qubits:
                print(f"WARNING: cudaq's raw instructions reference qubit(s) never advertised via "
                      f"/quantum-architecture: {unexpected_qubits} -- this points at a bug in "
                      f"cudaq's own topology handling, not the device or our transpile step.",
                      flush=True)
                # Saved immediately (not only alongside a successful result
                # below) so this is on record even if the submission then
                # fails, which is the case we actually care about here.
                if self.results_dir:
                    save_results(
                        self.results_dir,
                        label=f"unexpected_qubits_{self.mode}",
                        payload={
                            "mode": self.mode,
                            "unexpected_qubits": unexpected_qubits,
                            "advertised_qubits": qubits,
                            "raw_instructions": instructions,
                        },
                    )

            # Separate check specifically for the new PRX-only exclusion
            # mechanism (see real_topology.py's module docstring): a
            # prx_excluded qubit is still advertised (in qubits/cz/measure),
            # so it won't trip the check above -- but if cudaq places an
            # actual prx there anyway, that means it isn't honoring the
            # per-gate loci we advertise via dynamic-quantum-architecture,
            # which would be useful to know either way.
            if prx_excluded_qubits:
                prx_qubits_used = {
                    instr["qubits"][0] for instr in instructions if instr["name"] == "prx"
                }
                violated = sorted(prx_qubits_used & set(prx_excluded_qubits))
                if violated and not self._prx_violation_warned:
                    # Printed once per refresh cycle, not once per circuit --
                    # confirmed cudaq disregards this advisory consistently,
                    # so repeating the same message on every submission adds
                    # no new information, just log noise.
                    print(f"WARNING: cudaq placed a prx instruction on qubit(s) advertised as "
                          f"PRX-ineligible: {violated} -- cudaq is not honoring the per-gate 'prx' "
                          f"loci from /calibration-sets/default/dynamic-quantum-architecture. "
                          f"(This will keep happening silently for the rest of this refresh cycle.)",
                          flush=True)
                    self._prx_violation_warned = True

            qc, physical_labels = build_qiskit_circuit(instructions)
            # Stats off cudaq's OWN compiled circuit, before this relay's
            # re-transpile below touches it -- qc's gates are already
            # IQM-native (build_qiskit_circuit is a 1:1 format translation,
            # not a re-transpilation), so this is genuinely "what cudaq
            # produced", separate from whatever the re-transpile changes
            # (SWAP insertion to fix cudaq's occasional invalid routing --
            # see the comment below). Comparing this against
            # circuit_stats["depth"]/["n_two_qubit_gates"] below isolates how
            # much of the final depth comes from cudaq's own compilation vs.
            # this relay's routing fix.
            cudaq_op_counts = qc.count_ops()
            cudaq_circuit_stats = {
                "depth": qc.depth(),
                "n_two_qubit_gates": cudaq_op_counts.get("cz", 0),
                "n_single_qubit_gates": cudaq_op_counts.get("r", 0),
                "op_counts": dict(cudaq_op_counts),
            }
            # cudaq compiles against the topology it's given, but its router
            # can still produce an invalid placement for larger circuits --
            # confirmed: an N2 circuit (20 qubits, many cz gates) placed a cz
            # between qubits with no real connectivity at all (not a stale-
            # topology issue -- verified against the real device's own
            # coupling_map/target data directly). Re-transpiling here doesn't
            # trust cudaq's routing for the actual submission; Qiskit's
            # transpiler guarantees valid connectivity via proper SWAP
            # insertion. qc's gates are already IQM-native, so this only
            # affects layout/routing, not gate decomposition.
            #
            # Confirmed by reading qiskit-iqm's own serialize_instructions()
            # (qiskit_to_iqm.py) that it has TWO completely different code
            # paths for turning a transpiled circuit's qubits into the names
            # sent to the device: if
            # circuit.layout.initial_layout.get_registers() != set(circuit.qregs)
            # -- which fires whenever Qiskit's routing pass widens the
            # circuit's register (e.g. to add an ancilla qubit for a SWAP),
            # confirmed to happen here regardless of whether transpile() is
            # given backend= or not -- it SILENTLY IGNORES whatever
            # initial_layout was given and instead treats each qubit's raw
            # local position in the circuit's own register as if it were the
            # physical device index directly. That explains every previous
            # result: our own diagnostics (reading the circuit's qubit
            # objects, always self-consistent) looked clean, while whatever
            # qiskit-iqm actually serialized for submission could silently
            # have been using the wrong index space.
            #
            # Fix: never let Qiskit widen the register in the first place.
            # Build the circuit at the full physical width from the start
            # (backend.num_qubits), placing each of cudaq's named qubits
            # directly at its real physical index via compose(qubits=...),
            # then transpile with an IDENTITY initial_layout. Input width ==
            # output width == device width throughout, so no ancilla ever
            # needs adding and the register-mismatch branch above can't
            # trigger. This also preserves cudaq's own connectivity-aware
            # qubit choices (each named qubit keeps its own real position)
            # rather than remapping them onto some other qubit's position,
            # which qubit_index[:qc.num_qubits] (an earlier attempt) would
            # have done since qc's local qubit order is just an alphabetical
            # sort of whatever names cudaq happened to use, not cudaq's
            # actual per-qubit identity.
            physical_indices = [backend.qubit_name_to_index(label) for label in physical_labels]
            physical_qc = QuantumCircuit(backend.num_qubits, qc.num_clbits)
            physical_qc.compose(qc, qubits=physical_indices, clbits=list(range(qc.num_clbits)), inplace=True)
            # optimization_level=2 + routing_method="sabre": was
            # optimization_level=0 with no routing method (Qiskit's default
            # stochastic router) -- measured directly across 4 real RtoE
            # circuits in --dry-run sessions: this roughly halves depth and
            # cz-gate count versus the old settings in every case (e.g. one
            # circuit: depth 6434->3092, cz 6220->2812), and beat both
            # optimization_level=1 and =3 in every circuit tested (not
            # strictly monotonic with level -- empirically level=2 won, not
            # assumed). Also confirmed level=2 does NOT trigger the
            # register-widening condition that caused a past silent
            # qiskit-iqm bug (serialize_instructions() ignoring
            # initial_layout whenever a routing pass widens the register,
            # verified via circuit.layout.initial_layout.get_registers() ==
            # set(circuit.qregs)) -- physical_qc's full-device-width
            # construction protects against that regardless of routing
            # method, confirmed empirically rather than just assumed.
            # iqm-qubit-selector was tried first (an external calibration-
            # aware layout search) but dropped: too slow for our circuit
            # sizes (multi-minute per large circuit), and its own
            # improvement turned out to come from Sabre routing, not from
            # qubit selection -- it picked the identity layout every time.
            transpiled = transpile(
                physical_qc,
                coupling_map=backend.coupling_map,
                basis_gates=["r", "cz", "measure"],
                optimization_level=2,
                routing_method="sabre",
                initial_layout=list(range(backend.num_qubits)),
            )
            # Structural stats off the pre-twirl transpiled circuit -- Pauli
            # twirling only replaces single-qubit frames around the same
            # fixed cz layout, so depth/gate counts here are representative
            # for twirl modes too, without needing to re-measure every
            # twirl instance separately.
            op_counts = transpiled.count_ops()
            circuit_stats = {
                "cudaq_compiled": cudaq_circuit_stats,
                "depth": transpiled.depth(),
                "n_two_qubit_gates": op_counts.get("cz", 0),
                "n_single_qubit_gates": op_counts.get("r", 0),
                "op_counts": dict(op_counts),
            }

            if self.mode in TWIRL_MODES and self.twirl_multicircuit:
                # Separate dispatch path from the one below (not a
                # modification of it) -- see error_reduction
                # .twirl_and_run_multicircuit's docstring and
                # JobStore.__init__'s twirl_multicircuit comment for why
                # this exists as its own branch rather than replacing the
                # default.
                from error_reduction import twirl_and_run_multicircuit
                raw_qiskit_counts, per_instance_counts = twirl_and_run_multicircuit(
                    backend, transpiled, shots, self.rng, self.twirl_instances,
                    max_circuits_per_job=self.max_circuits_per_job,
                    on_job_submitted=self._checkpoint_job_id_multicircuit,
                    on_batch=self._checkpoint_batch_multicircuit,
                )
            elif self.mode in TWIRL_MODES:
                from error_reduction import twirl_and_run
                # twirl_and_run calls its callbacks positionally as
                # (value, n_shots, instance_idx, batch_idx); _checkpoint_job_id/
                # _checkpoint_batch take (value, n_shots, batch_idx,
                # instance_idx=None) -- reorder explicitly rather than pass
                # the bound methods directly, which would silently swap the
                # two.
                def _twirl_on_job_submitted(job_id, n, instance_idx, batch_idx):
                    self._checkpoint_job_id(job_id, n, batch_idx, instance_idx=instance_idx)

                def _twirl_on_batch(counts, n, instance_idx, batch_idx):
                    self._checkpoint_batch(counts, n, batch_idx, instance_idx=instance_idx)

                raw_qiskit_counts, per_instance_counts = twirl_and_run(
                    backend, transpiled, shots, self.rng, self.twirl_instances,
                    max_shots_per_batch=self.max_shots_per_batch,
                    on_job_submitted=_twirl_on_job_submitted,
                    on_batch=_twirl_on_batch,
                )
            else:
                from error_reduction import submit_batched
                batch_counter = [0]

                def _on_job_submitted(job_id, n):
                    self._checkpoint_job_id(job_id, n, batch_counter[0])

                def _on_batch(counts, n):
                    self._checkpoint_batch(counts, n, batch_counter[0])
                    batch_counter[0] += 1

                raw_qiskit_counts = submit_batched(
                    backend, transpiled, shots, self.max_shots_per_batch,
                    on_job_submitted=_on_job_submitted,
                    on_batch=_on_batch,
                )
                per_instance_counts = None

            # raw_qiskit_counts is the actual hardware measurement -- summed
            # across twirl instances if twirling, otherwise the single
            # backend.run() result -- kept separate from whatever REM
            # produces below so it's never silently overwritten before being
            # saved. Previously this wasn't true: qiskit_counts got
            # reassigned in place by apply_rem/apply_occupation_rem, so only
            # the post-mitigation counts ever reached save_results below,
            # and the real hardware bitstring data (what actually matters
            # once real hardware time has been spent obtaining it) was lost.
            mitigated_qiskit_counts = raw_qiskit_counts
            if self.mode in FULL_REM_MODES:
                from error_reduction import apply_rem
                mitigated_qiskit_counts = apply_rem(raw_qiskit_counts, physical_labels, readout_errors, shots)
            elif self.mode in OCC_REM_MODES:
                from error_reduction import apply_occupation_rem
                mitigated_qiskit_counts = apply_occupation_rem(
                    raw_qiskit_counts, physical_labels, readout_errors, shots
                )

            counts_batch = _real_counts_batch(mitigated_qiskit_counts, instructions, physical_labels)
            job = {"status": "ready", "counts_batch": counts_batch}

            if self.results_dir:
                save_results(
                    self.results_dir,
                    label=f"circuit_{self.mode}",
                    payload={
                        "mode": self.mode,
                        "shots": shots,
                        "physical_labels": physical_labels,
                        "circuit_stats": circuit_stats,
                        # Explicit for traceability, not just inferrable from
                        # mode: which twirl dispatch function (if any)
                        # actually produced raw_counts -- twirl_and_run
                        # (default, one job per instance) vs
                        # twirl_and_run_multicircuit (many instances per
                        # job). "n/a" for non-twirl modes.
                        "twirl_dispatch": (
                            ("multicircuit" if self.twirl_multicircuit else "per_instance")
                            if self.mode in TWIRL_MODES else "n/a"
                        ),
                        "raw_counts": dict(raw_qiskit_counts),
                        "per_instance_counts": per_instance_counts,
                        "mitigated_counts": dict(mitigated_qiskit_counts),
                        "counts_batch": counts_batch,
                    },
                )
        except Exception as exc:
            job = {"status": "failed", "message": str(exc)}
        with self.lock:
            self.jobs[job_id] = job
        return job_id

    def get(self, job_id):
        with self.lock:
            return self.jobs.get(job_id)


def _make_handler(store: JobStore):
    """store.clean_names/store.real_to_clean (and store.qubit_connectivity,
    store.prx_excluded_qubits) are read fresh on every request (not
    captured once at startup) so that a JobStore refresh -- see
    JobStore._refresh -- actually changes what cudaq is told, not just what
    submit() re-transpiles against. cudaq is always given the clean,
    gapless QB1..QBN namespace here, never real hardware qubit names
    directly -- see JobStore._refresh's docstring."""
    class Handler(BaseHTTPRequestHandler):
        def _authorized(self):
            return self.headers.get("Authorization") == MOCK_TOKEN

        def _send_json(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._authorized():
                self._send_json(401, {"detail": "unauthorized"})
                return
            if self.path == "/quantum-architecture":
                # Clean, gapless names/connectivity (see JobStore._refresh
                # for why), not store.qubits/store.qubit_connectivity
                # (real hardware names) directly.
                clean_connectivity = [
                    [store.real_to_clean[a], store.real_to_clean[b]] for a, b in store.qubit_connectivity
                ]
                self._send_json(200, {
                    "quantum_architecture": {
                        "name": "relay",
                        "operations": [],
                        "qubits": store.clean_names,
                        "qubit_connectivity": clean_connectivity,
                    }
                })
            elif self.path == "/calibration-sets/default/dynamic-quantum-architecture":
                clean_names = store.clean_names
                clean_connectivity = [
                    [store.real_to_clean[a], store.real_to_clean[b]] for a, b in store.qubit_connectivity
                ]
                prx_excluded_clean = {store.real_to_clean[q] for q in (store.prx_excluded_qubits or [])}
                prx_clean_qubits = [q for q in clean_names if q not in prx_excluded_clean]
                # cz/measure loci cover every advertised qubit, including
                # prx_excluded ones -- only prx's loci narrow to the
                # computational-eligible subset. This is the same asymmetric
                # pattern capture_only_server.py's mock used for its
                # (previously unused) bad_qubits_prx placeholder: a qubit can
                # be excluded from hosting a computational/logical position
                # without being removed from the topology cudaq sees at all.
                # See real_topology.py's module docstring for why this
                # replaced outright qubit removal for fidelity-based trimming.
                self._send_json(200, {
                    "calibration_set_id": "00000000-0000-0000-0000-000000000000",
                    "qubits": clean_names,
                    "computational_resonators": [],
                    "gates": {
                        "cz": {"implementations": {"crf_crf": {"loci": clean_connectivity}},
                               "default_implementation": "crf_crf", "override_default_implementation": {}},
                        "measure": {"implementations": {"constant": {"loci": [[q] for q in clean_names]}},
                                    "default_implementation": "constant", "override_default_implementation": {}},
                        "prx": {"implementations": {"drag_crf": {"loci": [[q] for q in prx_clean_qubits]}},
                                "default_implementation": "drag_crf", "override_default_implementation": {}},
                    },
                })
            elif self.path.startswith("/circuits/") and self.path.endswith("/status"):
                job_id = self.path.split("/")[2]
                job = store.get(job_id)
                if job is None:
                    self._send_json(404, {"detail": "not found"})
                    return
                self._send_json(200, job["status"])
            elif self.path.startswith("/circuits/") and self.path.endswith("/counts"):
                job_id = self.path.split("/")[2]
                job = store.get(job_id)
                if job is None:
                    self._send_json(404, {"detail": "not found"})
                    return
                self._send_json(200, {
                    "status": job["status"],
                    "message": job.get("message"),
                    "counts_batch": job.get("counts_batch"),
                })
            elif self.path.startswith("/api/v1/jobs/") and self.path.endswith("/artifacts/measurement_counts"):
                job_id = self.path.split("/")[4]
                job = store.get(job_id)
                if job is None:
                    self._send_json(404, {"detail": "not found"})
                    return
                self._send_json(200, job.get("counts_batch"))
            else:
                self._send_json(404, {"detail": "not found"})

        def do_POST(self):
            if not self._authorized():
                self._send_json(401, {"detail": "unauthorized"})
                return
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length))
            circuit = payload["circuits"][0]
            # Field name for the shot count hasn't been independently confirmed;
            # checking both plausible names rather than silently defaulting,
            # since a silent wrong default wouldn't be caught by a test that
            # happens to request the same number as the fallback.
            shots = payload.get("shots") or payload.get("shots_count") or 100
            job_id = store.submit(circuit["instructions"], shots)
            self._send_json(200, {"id": job_id})

        def log_message(self, format, *args):
            pass

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=62446)
    parser.add_argument("--topology-file",
                         help="Unused -- JobStore now fetches topology itself (see JobStore._refresh) so it "
                              "can also re-fetch it periodically. Kept as an accepted-but-ignored argument "
                              "so existing callers that still pass it don't need to change.")
    parser.add_argument("--iqm-server-url", required=True)
    parser.add_argument("--quantum-computer", required=True)
    parser.add_argument(
        "--mode",
        choices=["raw", "twirl", "rem", "rem_occ", "twirl_rem", "twirl_rem_occ"],
        default="raw",
    )
    parser.add_argument("--twirl-instances", type=int, default=DEFAULT_TWIRL_INSTANCES)
    parser.add_argument("--results-dir", default=None,
                         help="If set, every submitted circuit's counts are saved here, tagged by --mode.")
    parser.add_argument("--refresh-interval", type=float, default=REFRESH_INTERVAL_SECONDS,
                         help="Seconds between re-fetching backend/target/calibration from the device "
                              "(default: 86400 = 1 day, matching IQM's recalibration cadence).")
    parser.add_argument("--n-qubits-needed", type=int, default=None,
                         help="If set and more than this many qubits are calibration-valid, marks "
                              "the worst-fidelity excess qubit(s) PRX-ineligible (unavailable to "
                              "host a computational qubit, but still advertised/routable) so exactly "
                              "this many remain computational-eligible (see "
                              "real_topology.select_prx_excluded_qubits). Leave unset to treat every "
                              "calibration-valid qubit as computational-eligible.")
    parser.add_argument("--max-shots-per-batch", type=int, default=None,
                         help="If set, splits a single circuit's shots request into multiple "
                              "backend.run() submissions of at most this many shots each, merging "
                              "the results (see error_reduction.submit_batched/twirl_and_run). No "
                              "hard per-request shots limit was found in the installed iqm-client, "
                              "but batching still limits how much real-hardware time a failure "
                              "partway through a very large request can waste, and each batch's "
                              "job ID and counts are checkpointed to --results-dir as soon as "
                              "they're available. Leave unset to submit the full shots count in a "
                              "single request (existing behavior, unchanged).")
    parser.add_argument("--twirl-multicircuit", action="store_true",
                         help="For twirl modes, dispatch via "
                              "error_reduction.twirl_and_run_multicircuit (many twirl instances "
                              "submitted together in one job) instead of the default twirl_and_run "
                              "(one job per instance). Matters once --twirl-instances is large "
                              "enough that shots // twirl_instances no longer needs shot-level "
                              "batching -- at that point twirl_and_run's one-job-per-instance cost "
                              "is dominated by fixed per-job overhead repeated many times, which "
                              "this avoids. A separate code path, not a redefinition of the "
                              "default -- see error_reduction.twirl_and_run_multicircuit's "
                              "docstring. Recorded as \"twirl_dispatch\" in saved results either way.")
    parser.add_argument("--max-circuits-per-job", type=int, default=None,
                         help="Only used with --twirl-multicircuit: groups twirl instances into "
                              "jobs of at most this many circuits each (see "
                              "error_reduction.twirl_and_run_multicircuit). Leave unset to submit "
                              "all --twirl-instances circuits in a single job.")
    parser.add_argument("--dry-run", action="store_true", dest="dry_run",
                         help="Skip actual QPU execution (backend.run() is stubbed to return "
                              "synthetic all-zero-bitstring counts) while keeping everything else "
                              "real -- topology/calibration fetch, cudaq's real compile+routing, "
                              "this relay's real transpile, circuit_stats. For circuit-structure "
                              "analysis (depth, gate counts) without spending real hardware time. "
                              "Energies/results from a --dry-run session are meaningless -- only "
                              "circuit_stats and the saved circuit_{mode}_*.json files are.")
    args = parser.parse_args()

    store = JobStore(args.iqm_server_url, args.quantum_computer, mode=args.mode,
                      twirl_instances=args.twirl_instances, results_dir=args.results_dir,
                      refresh_interval=args.refresh_interval, n_qubits_needed=args.n_qubits_needed,
                      max_shots_per_batch=args.max_shots_per_batch,
                      twirl_multicircuit=args.twirl_multicircuit,
                      max_circuits_per_job=args.max_circuits_per_job,
                      dry_run=args.dry_run)

    server = HTTPServer(("127.0.0.1", args.port), _make_handler(store))
    print(f"Relay server on :{args.port}, forwarding to {store.backend.name}, mode={args.mode}", flush=True)
    server.serve_forever()
