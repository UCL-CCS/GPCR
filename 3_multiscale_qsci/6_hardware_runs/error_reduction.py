"""Pauli (gate) twirling and readout error mitigation (REM) for real-hardware
circuit submission, built directly on IQMProvider/Qiskit's `backend.run()` --
not iqm-error-reduction-tools' higher-level `REMWorkflow`/`CircuitTwirler`,
which require a `Pulla` (pulse-level) client. Pulla is a different, more
privileged access path than `IQMProvider`, and whether it authenticates
against this device at all has never been checked -- exactly the kind of
untested auth surface that `cudaq`'s IQM target turned out to be. Every
submission here goes through the same `backend.run()` path relay_server.py
already uses successfully.

Twirling: `randomize_circuit` (Poor Man's Pauli Twirling) with its default
`readout_twirling=False` -- gate twirling only, no change to which classical
bit represents which measurement basis. This is the exact configuration
twirl_circuit.py validated as logically equivalent (identical Z-basis
measurement statistics) via statevector comparison. Because there's no
readout-basis change, summing counts across instances is a direct average --
no untwirling step needed.

REM (`apply_rem`): per-qubit readout confusion matrices, characterized once
for the whole device (two hardware jobs: all qubits prepared in |0>, all in
|1>) rather than per-circuit, since transpile may place a given logical
circuit on any subset of physical qubits. `ReadoutErrorMitigation.mitigate_counts()`
is called directly with these matrices; its output is a quasi-probability
distribution (not shot counts), so it's rescaled back to integer counts
summing to the original shot count before being handed back to relay_server.py.

This does a full joint correction over the measured bitstring distribution
(tensor-product confusion-matrix inversion via mthree), which doesn't scale
to circuits with many measured qubits and a wide spread of distinct observed
outcomes -- `apply_occupation_rem` below is the scalable alternative, at the
cost of only correcting each qubit's own marginal occupation probability
rather than the full joint distribution.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile

from iqm.error_reduction_tools.rem.rem_processors import ReadoutErrorMitigation
from iqm.error_reduction_tools.twirling.twirling_api import randomize_circuit
from iqm.error_reduction_tools.utils.qiskit_utils import from_iqm_to_qiskit, from_qiskit_to_iqm

DEFAULT_TWIRL_INSTANCES = 8
CALIBRATION_SHOTS = 4000


def submit_batched(backend, qc, total_shots, max_shots_per_batch=None,
                    on_job_submitted=None, on_batch=None):
    """Submit qc for total_shots total shots via one or more backend.run()
    calls, each at most max_shots_per_batch (None/unset means a single
    batch covering the whole request -- existing single-submission
    behavior, unchanged unless a caller opts in to a smaller batch size).
    Returns the merged counts across all batches.

    No hard per-request shots limit was found in the installed iqm-client
    (only a shots >= 1 floor) -- this exists regardless, because a single
    very large submission that fails partway through (a timeout, a bug
    elsewhere in this process, a hardware hiccup) wastes all the real
    hardware time already spent on it, not just the failing part.
    Batching means only the batch in flight at the time of a failure is
    at risk.

    on_job_submitted(job_id, n_shots), if given, is called immediately
    after each batch's job is submitted -- before waiting on its result --
    so the job ID is on record even if this process dies before ever
    seeing a result (e.g. it hangs, times out, or crashes elsewhere). The
    job keeps running and its result stays retrievable directly from the
    IQM server via backend.retrieve_job(job_id), independent of whether
    this process ever saw it, for as long as the server retains it.

    on_batch(counts, n_shots), if given, is called once each batch's
    result is actually in hand, so a caller can checkpoint it to disk
    before the next batch starts -- rather than only once, at the very
    end, after every batch has already run.
    """
    batch_size = max_shots_per_batch or total_shots
    remaining = total_shots
    merged: dict[str, int] = {}
    while remaining > 0:
        n = min(batch_size, remaining)
        job = backend.run(qc, shots=n)
        if on_job_submitted:
            on_job_submitted(job.job_id(), n)
        counts = dict(job.result().get_counts())
        for bits, c in counts.items():
            merged[bits] = merged.get(bits, 0) + c
        remaining -= n
        if on_batch:
            on_batch(counts, n)
    return merged


def twirl_and_run(backend, transpiled_qc, shots, rgen, n_instances=DEFAULT_TWIRL_INSTANCES,
                   max_shots_per_batch=None, on_job_submitted=None, on_batch=None):
    """Submit n_instances Pauli-twirled variants of an already-transpiled
    circuit and return their summed counts (Qiskit little-endian format),
    along with each instance's own raw counts separately (so per-instance
    hardware data isn't silently discarded once summed -- callers that need
    to persist every real-hardware measurement should save both).

    Each instance's shots_per_instance are themselves submitted via
    submit_batched (see its docstring for max_shots_per_batch/
    on_job_submitted/on_batch) -- on_job_submitted/on_batch here are called
    as (job_id_or_counts, n_shots, instance_idx, batch_idx) so a caller can
    tell which twirl instance and which batch within it a given callback is
    for.

    from_qiskit_to_iqm/from_iqm_to_qiskit are called with no backend, so both
    use the same made-up index<->name convention -- fine, since twirling is a
    local per-gate transformation that doesn't depend on real qubit names,
    only on staying self-consistent across the round trip (same pattern
    twirl_circuit.py already validated). The returned twirled circuit keeps
    the same qubit indices/count as transpiled_qc, so it can be submitted
    directly without transpiling again.
    """
    iqm_circuit, qubit_index_to_name = from_qiskit_to_iqm(transpiled_qc)
    shots_per_instance = max(1, shots // n_instances)

    summed_counts: dict[str, int] = {}
    per_instance_counts: list[dict[str, int]] = []
    for instance_idx in range(n_instances):
        twirled = randomize_circuit(iqm_circuit, rgen)
        twirled_qc = from_iqm_to_qiskit(twirled, qubit_index_to_name)

        batch_counter = [0]

        def _on_job_submitted(job_id, n, _instance_idx=instance_idx):
            if on_job_submitted:
                on_job_submitted(job_id, n, _instance_idx, batch_counter[0])

        def _on_batch(counts, n, _instance_idx=instance_idx):
            if on_batch:
                on_batch(counts, n, _instance_idx, batch_counter[0])
            batch_counter[0] += 1

        instance_counts = submit_batched(
            backend, twirled_qc, shots_per_instance, max_shots_per_batch,
            on_job_submitted=_on_job_submitted, on_batch=_on_batch,
        )
        per_instance_counts.append(instance_counts)
        for bits, n in instance_counts.items():
            summed_counts[bits] = summed_counts.get(bits, 0) + n
    return summed_counts, per_instance_counts


def twirl_and_run_multicircuit(backend, transpiled_qc, shots, rgen, n_instances=DEFAULT_TWIRL_INSTANCES,
                                max_circuits_per_job=None, on_job_submitted=None, on_batch=None):
    """Alternative to twirl_and_run: submits multiple Pauli-twirled circuit
    variants TOGETHER in a single backend.run() call -- IQMBackend.run()
    natively accepts a list of circuits, all sharing one shots count,
    dispatched as ONE real-hardware job -- instead of one circuit per job.

    A deliberately separate function, not a modification of twirl_and_run:
    twirl_and_run is left untouched so every result already produced with
    it (including runs in progress when this was added) stays traceable to
    the exact code that produced it. Both functions are legitimate,
    concurrently-used code paths, not an old-version-replaced-by-new-version
    situation -- callers should record which one actually produced a given
    result (relay_server.py does, via a "twirl_dispatch" field in what it
    saves).

    Motivation: at large n_instances (e.g. 100), each instance's own
    shots_per_instance shrinks enough that the fixed per-job overhead
    (circuit loading/compilation onto the control electronics, dispatch,
    queueing) dominates total time far more than shot count does --
    confirmed empirically on this device: a 25,000-shot batch and a
    100,000-shot batch differ far less in wall-clock time than their 4x
    shot-count difference alone would predict. twirl_and_run pays that
    fixed overhead once per instance (n_instances jobs); this function pays
    it once per GROUP of instances (n_instances / max_circuits_per_job
    jobs), which matters a great deal once n_instances is large enough that
    each instance's own shots_per_instance no longer needs shot-level
    batching (i.e. shots_per_instance <= whatever max_shots_per_batch the
    caller would otherwise use).

    max_circuits_per_job groups instances into jobs of at most this many
    circuits each (None means all n_instances in a single job). No
    confirmed server-side limit on circuits-per-job was found (mirrors
    submit_batched's shots situation -- IQMBackend.max_circuits defaults to
    None, "no hard limit"), but grouping still limits how much hardware
    time a single failed job risks, same rationale as max_shots_per_batch.

    Does not itself do shot-level batching within a group (unlike
    twirl_and_run, which delegates to submit_batched) -- if
    shots_per_instance ever needs splitting too, that's a second dimension
    this function doesn't yet handle; check whether shots // n_instances
    is small enough to submit in one shot before relying on this.

    on_job_submitted(job_id, n_circuits, shots_per_instance, group_idx) and
    on_batch(group_counts, n_circuits, shots_per_instance, group_idx) are
    called per GROUP (not per instance) -- group_counts is a list of each
    circuit's own raw counts within that group, in submission order.
    """
    iqm_circuit, qubit_index_to_name = from_qiskit_to_iqm(transpiled_qc)
    shots_per_instance = max(1, shots // n_instances)
    group_size = max_circuits_per_job or n_instances

    summed_counts: dict[str, int] = {}
    per_instance_counts: list[dict[str, int]] = []

    remaining = n_instances
    group_idx = 0
    while remaining > 0:
        this_group_size = min(group_size, remaining)
        twirled_qcs = [
            from_iqm_to_qiskit(randomize_circuit(iqm_circuit, rgen), qubit_index_to_name)
            for _ in range(this_group_size)
        ]

        job = backend.run(twirled_qcs, shots=shots_per_instance)
        if on_job_submitted:
            on_job_submitted(job.job_id(), this_group_size, shots_per_instance, group_idx)

        result = job.result()
        group_counts = [dict(result.get_counts(i)) for i in range(this_group_size)]
        for counts in group_counts:
            per_instance_counts.append(counts)
            for bits, n in counts.items():
                summed_counts[bits] = summed_counts.get(bits, 0) + n

        if on_batch:
            on_batch(group_counts, this_group_size, shots_per_instance, group_idx)

        remaining -= this_group_size
        group_idx += 1

    return summed_counts, per_instance_counts


def calibrate_readout(backend) -> tuple[dict, dict]:
    """Device-wide readout calibration: prepare every qubit in |0> (all at
    once) and in |1> (all at once, via X), measure, and read each qubit's
    confusion matrix off the marginal counts. Two hardware jobs total,
    covering every qubit on the device up front so REM never needs to
    re-calibrate for whatever physical qubits a later circuit happens to land
    on after transpile.

    An explicit identity initial_layout means circuit qubit i is guaranteed to
    stay physical qubit i throughout -- there are no two-qubit gates here for
    the router to need to satisfy by moving qubits around.

    Returns (readout_errors, raw_counts) -- raw_counts holds the two
    calibration circuits' actual hardware measurements (labeled "prepared_0"/
    "prepared_1"), not just the confusion matrices derived from them, so
    that real-hardware data isn't discarded once the derived matrices exist.
    """
    n = backend.num_qubits
    labels = [backend.index_to_qubit_name(i) for i in range(n)]
    layout = list(range(n))

    qc0 = QuantumCircuit(n, n)
    qc0.measure(range(n), range(n))
    qc1 = QuantumCircuit(n, n)
    qc1.x(range(n))
    qc1.measure(range(n), range(n))

    t0 = transpile(qc0, backend=backend, initial_layout=layout)
    t1 = transpile(qc1, backend=backend, initial_layout=layout)
    counts0 = backend.run(t0, shots=CALIBRATION_SHOTS).result().get_counts()
    counts1 = backend.run(t1, shots=CALIBRATION_SHOTS).result().get_counts()

    total0 = sum(counts0.values())
    total1 = sum(counts1.values())

    readout_errors = {}
    for i, label in enumerate(labels):
        p1_given_0 = sum(c for bits, c in counts0.items() if bits[::-1][i] == "1") / total0
        p0_given_1 = sum(c for bits, c in counts1.items() if bits[::-1][i] == "0") / total1
        # Column j = P(measured | true=j); matches the 2x2 AssignmentMatrix
        # format ReadoutErrorMitigation expects (columns sum to 1).
        readout_errors[label] = np.array([
            [1 - p1_given_0, p0_given_1],
            [p1_given_0, 1 - p0_given_1],
        ])
    raw_counts = {
        "labels": labels,
        "prepared_0": dict(counts0),
        "prepared_1": dict(counts1),
    }
    return readout_errors, raw_counts


def apply_rem(qiskit_counts, physical_labels, readout_errors, total_shots):
    """Mitigate raw (little-endian) Qiskit counts for the qubits in
    physical_labels, returning integer counts rescaled back to total_shots.

    physical_labels[i] is assumed to be the qubit measured to classical bit i
    in qiskit_counts -- the same correspondence _real_counts_batch already
    relies on (Qiskit preserves this through transpile+run regardless of the
    physical layout chosen internally).
    """
    qubit_to_bit_mapping = {label: i for i, label in enumerate(physical_labels)}
    mitigator = ReadoutErrorMitigation(
        readout_errors={label: readout_errors[label] for label in physical_labels}
    )
    result = mitigator.mitigate_counts(
        experiment_counts=[qiskit_counts],
        qubit_to_bit_mapping=qubit_to_bit_mapping,
    )
    quasi_probs = result["mitigated_counts"][0][0]

    counts = {bits: int(round(p * total_shots)) for bits, p in quasi_probs.items()}
    diff = total_shots - sum(counts.values())
    if diff != 0 and counts:
        top_bits = max(counts, key=counts.get)
        counts[top_bits] = max(0, counts[top_bits] + diff)
    return counts


def apply_occupation_rem(qiskit_counts, physical_labels, readout_errors, total_shots):
    """Scalable alternative to apply_rem: corrects each measured qubit's own
    marginal occupation probability independently via a closed-form 2x2
    confusion-matrix inversion, instead of apply_rem's full joint correction
    over the whole measured bitstring distribution.

    Cost is O(n_qubits) for the per-qubit inversions plus O(n_qubits x
    n_distinct_observed_bitstrings) for the reweighting pass below --
    independent of qubit count in a way apply_rem's tensor-product joint
    inversion is not, so this stays cheap at qubit counts (e.g. ~52) where
    apply_rem becomes impractically slow.

    For each qubit i, every observed bitstring with bit i = 1 is reweighted
    by a single odds-ratio factor r_i (derived from inverting qubit i's own
    confusion matrix), chosen so qubit i's own marginal lands on the
    readout-corrected value; bitstrings with bit i = 0 keep weight 1. This
    reweights the bitstrings actually observed -- it never invents or drops
    any -- which matters because qscilib's Hamming-based near-miss recovery
    (in extract_new_configurations) needs the real correlated bitstring
    structure, not just corrected marginals.

    Each qubit's r_i is computed from the RAW marginals directly (not
    iterated to convergence across qubits, e.g. via iterative proportional
    fitting), so the corrected marginals are only exact if the qubits' own
    readout errors are uncorrelated with each other -- the explicit tradeoff
    for O(n_qubits) scaling instead of an exact (but intractable) joint fit.
    """
    n = len(physical_labels)
    total = sum(qiskit_counts.values())

    weights = []
    for i, label in enumerate(physical_labels):
        p1_raw = sum(c for bits, c in qiskit_counts.items() if bits[::-1][i] == "1") / total
        p1_raw = min(max(p1_raw, 1e-9), 1 - 1e-9)

        M = readout_errors[label]  # columns = true state, rows = measured state
        p_true = np.linalg.solve(M, [1 - p1_raw, p1_raw])
        p1_target = float(np.clip(p_true[1], 1e-9, 1 - 1e-9))

        weights.append((p1_target * (1 - p1_raw)) / (p1_raw * (1 - p1_target)))

    reweighted: dict[str, float] = {}
    for bits, c in qiskit_counts.items():
        reversed_bits = bits[::-1]
        w = 1.0
        for i in range(n):
            if reversed_bits[i] == "1":
                w *= weights[i]
        reweighted[bits] = c * w

    total_weighted = sum(reweighted.values())
    scale = total_shots / total_weighted if total_weighted else 0.0
    counts = {bits: int(round(w * scale)) for bits, w in reweighted.items()}
    diff = total_shots - sum(counts.values())
    if diff != 0 and counts:
        top_bits = max(counts, key=counts.get)
        counts[top_bits] = max(0, counts[top_bits] + diff)
    return counts
