"""Shared real-device topology extraction, used by every script that seeds
the relay/mock with real connectivity before cudaq compiles against it.

Prefers qiskit's calibration-aware Target API over the older, gate-agnostic
coupling_map: coupling_map reflects static physical connectivity (which
qubit pairs are physically wired together), not which pairs are currently
calibrated for a specific gate. A pair can be physically coupled but
temporarily uncalibrated -- confirmed: a coupling_map-derived topology was
accepted by a small GHZ circuit (few cz gates, none happened to land on an
uncalibrated pair) but rejected by the real device for a larger N2 circuit
with "('QB1', 'QB12') is not allowed as locus for 'cz'" -- the real
validation checks against live calibration, not raw physical connectivity.

Bad-qubit exclusion (compute_bad_qubits): cudaq's own routing only ever sees
/quantum-architecture (this module's output), never per-gate calibration, so
a qubit missing calibration for some gate it would still be selected for has
to be excluded here, before cudaq ever sees it as available. This logic was
originally written for capture_only_server.py's mock (which only ever had a
hardcoded, unused bad_qubits_prx placeholder, since the mock has no live
calibration data to check against) and is applied here for the first time
against a real device's live calibration.

MANUALLY_EXCLUDED_QUBITS: a second, separate exclusion list, for qubits that
are NOT caught by compute_bad_qubits at all -- qubits missing calibration
for a gate they'd still be considered available for, but that
compute_bad_qubits can't see because they never show up in the qubit list it
checks (backend.num_qubits/index_to_qubit_name()) in the first place. Add an
entry here if a qubit that IS visible through that interface turns out to
need excluding anyway.

QB34 is NOT such a case, and does not belong on this list, even though it
repeatedly caused real GPCR circuit submissions to fail with "Job status:
failed, reason: 'QB34'": confirmed that
backend.client.get_dynamic_quantum_architecture(...).qubits lists 54 qubits
including QB34, while backend.num_qubits/index_to_qubit_name() -- what
Qiskit's own IQMBackend construction exposes, and everything downstream
(compute_bad_qubits, the transpile target, cudaq's own topology) is built
from -- only exposes 53, excluding QB34 entirely. Also confirmed QB34 has no
calibrated 'cz' locus with anything in the current calibration set, ruling
out a shared-coupler explanation. Nothing built from data available to this
client can reference QB34, by construction, yet execution still fails
citing it -- an inconsistency in IQM's own stack (between what their Qiskit
backend construction exposes and what their execution/validation layer
does), reported upstream. There is no client-side mitigation for this; it
needs an answer from IQM/LRZ.

PRX-only exclusion for discretionary (fidelity-based) trimming: an earlier
version of this module handled n_qubits_needed by removing the worst-fidelity
qubit(s) from `qubits`/`qubit_connectivity` entirely (select_best_qubits),
same mechanism as compute_bad_qubits' hard exclusion. That shrank the
qubit COUNT/naming cudaq was told about on every run where trimming kicked
in (e.g. 53 -> 52), and every phantom-qubit reference cudaq's raw compiled
instructions were caught making (via JobStore.submit()'s advertised-vs-actual
check) coincided with a run where the advertised count had just changed --
first QB34 (permanently absent from our count), then QB15 (freshly excluded
that same run). That correlation is why discretionary exclusion is done
differently here: select_prx_excluded_qubits marks a qubit ineligible to
host a computational/logical qubit WITHOUT removing it from `qubits` or
from `cz`/`measure` loci -- it stays a real, nameable qubit cudaq can still
use as a SWAP-routing helper, only unavailable for `prx` (see
relay_server.py's dynamic-quantum-architecture handler, gates['prx']). This
mirrors capture_only_server.py's original bad_qubits_prx placeholder (a
mechanism that existed in the mock from the start, just never previously
exercised with real qubits).

IMPORTANT: this PRX-only mechanism, on its own, did NOT fix the QB34
problem, and should not be read as having solved it -- confirmed
afterward that cudaq disregards the 'prx' loci entirely for placement
decisions (a fidelity-excluded qubit still got an actual prx instruction
placed on it; see relay_server.py's PRX-ineligible-violation check). QB34
itself was root-caused separately: cudaq's IQM-target compiler appears
unable to handle a genuine numbering gap in the qubit namespace at all,
regardless of how it's advertised -- the actual fix is JobStore._refresh()
relabeling the entire qubit space into a clean, always-gapless QB1..QBN
namespace before ever telling cudaq about it, translating back to real
hardware names only once cudaq's compiled circuit comes back (see that
function's docstring for the full account). This module's PRX-only
mechanism is still worth keeping -- it correctly avoids the qubit-count
churn that made earlier debugging harder to interpret -- but it is not,
by itself, what makes cudaq avoid a specific qubit.
"""

MANUALLY_EXCLUDED_QUBITS: set[str] = set()


def compute_bad_qubits(all_qubits: list[str], gates) -> set[str]:
    """Qubits missing a working implementation for at least one gate.

    ``gates`` is a DynamicQuantumArchitecture.gates mapping (gate name ->
    GateInfo, with GateInfo.implementations[name].loci giving the calibrated
    loci for that implementation) -- as returned by
    ``backend.client.get_dynamic_quantum_architecture(...)``.
    """
    bad: set[str] = set()
    for gate_info in gates.values():
        calibrated: set[str] = set()
        for impl in gate_info.implementations.values():
            for locus in impl.loci:
                calibrated.update(locus)
        bad.update(set(all_qubits) - calibrated)
    return bad


def _fetch_qubit_errors(iqm_server_url: str, quantum_computer: str) -> dict[str, float]:
    """Best-effort per-qubit error score (mean error over every calibrated
    gate/locus that qubit participates in; higher = worse). Requires
    constructing a second backend with use_metrics=True -- same caveat as
    calibration_snapshot.py: untested against this specific BEAST deployment
    until proven otherwise, so this returns {} (not raises) on failure.
    """
    from iqm.qiskit_iqm import IQMProvider

    errors_by_qubit: dict[str, list] = {}
    try:
        metrics_backend = IQMProvider(iqm_server_url, quantum_computer=quantum_computer).get_backend(use_metrics=True)
    except Exception as exc:
        print(f"Per-qubit fidelity data unavailable ({exc}) -- PRX-eligibility selection will fall "
              f"back to connectivity-degree only.")
        return {}

    for name in metrics_backend.target.operation_names:
        for locus, props in (metrics_backend.target[name] or {}).items():
            if locus is None or props is None or props.error is None:
                continue
            for i in locus:
                q = metrics_backend.index_to_qubit_name(i)
                errors_by_qubit.setdefault(q, []).append(props.error)

    if not errors_by_qubit:
        print("Per-qubit fidelity data unavailable (empty) -- PRX-eligibility selection will fall "
              "back to connectivity-degree only.")
        return {}

    return {q: sum(v) / len(v) for q, v in errors_by_qubit.items()}


def select_prx_excluded_qubits(usable_qubits, n_needed: int, iqm_server_url: str, quantum_computer: str,
                                connectivity=None):
    """Chooses which (len(usable_qubits) - n_needed) qubits should be marked
    PRX-ineligible -- unavailable to host an actual computational/logical
    qubit -- while remaining fully present everywhere else (the qubit list,
    cz loci, measure loci). See the module docstring for why this no longer
    removes qubits from the topology outright the way the earlier
    select_best_qubits did.

    Prefers excluding the worst-fidelity qubit(s) first (mean error via a
    best-effort use_metrics=True query, see _fetch_qubit_errors); falls back
    to lowest connectivity-degree if fidelity data isn't available. No
    connectivity-preservation check is needed (unlike the old
    select_best_qubits): an excluded qubit stays in the graph as a
    potential SWAP-routing helper, it's just never assigned a logical
    position, so removing it from consideration can't disconnect anything.
    """
    usable_qubits = list(usable_qubits)
    n_to_exclude = len(usable_qubits) - n_needed
    if n_to_exclude <= 0:
        return []

    error_by_qubit = _fetch_qubit_errors(iqm_server_url, quantum_computer)

    if error_by_qubit:
        ranked = sorted(usable_qubits, key=lambda q: -error_by_qubit.get(q, 0.0))
    else:
        degree = {q: 0 for q in usable_qubits}
        for a, b in (connectivity or []):
            if a in degree and b in degree:
                degree[a] += 1
                degree[b] += 1
        ranked = sorted(usable_qubits, key=lambda q: degree[q])

    excluded = ranked[:n_to_exclude]
    for q in excluded:
        score_desc = f"mean error {error_by_qubit[q]:.4f}" if q in error_by_qubit else "lowest cz-degree"
        print(f"Marking {q} PRX-ineligible ({score_desc}) -- kept in the topology as a routing-only "
              f"qubit, to reach {n_needed} computational qubits.")
    return excluded


def fetch_real_topology(backend, n_qubits_needed: int | None = None,
                         iqm_server_url: str | None = None, quantum_computer: str | None = None) -> dict:
    """qubits/qubit_connectivity are the full, calibration-valid set --
    stable regardless of n_qubits_needed. If n_qubits_needed is given and
    fewer qubits would otherwise be needed for computation, the worst
    n_qubits_needed of them are instead reported separately in
    prx_excluded_qubits (a subset of qubits, not removed from it) -- see
    select_prx_excluded_qubits."""
    qubit_names = [backend.index_to_qubit_name(i) for i in range(backend.num_qubits)]

    dqa = backend.client.get_dynamic_quantum_architecture(backend._calibration_set_id)
    bad_qubits = compute_bad_qubits(qubit_names, dqa.gates) | (
        MANUALLY_EXCLUDED_QUBITS & set(qubit_names)
    )
    if bad_qubits:
        print(f"Excluding {len(bad_qubits)} qubit(s) (missing calibration and/or manually "
              f"excluded): {sorted(bad_qubits)}")
    usable_qubits = [q for q in qubit_names if q not in bad_qubits]

    try:
        cz_pairs = list(backend.target["cz"].keys())
        connectivity = [
            [backend.index_to_qubit_name(a), backend.index_to_qubit_name(b)]
            for a, b in cz_pairs
        ]
        print(f"Topology from backend.target['cz']: {len(connectivity)} calibrated pairs")
    except Exception as exc:
        print(f"backend.target['cz'] unavailable ({exc}), falling back to coupling_map "
              f"(static physical connectivity -- may include uncalibrated pairs)")
        connectivity = [
            [backend.index_to_qubit_name(a), backend.index_to_qubit_name(b)]
            for a, b in backend.coupling_map.get_edges()
        ]

    connectivity = [pair for pair in connectivity if pair[0] not in bad_qubits and pair[1] not in bad_qubits]

    prx_excluded_qubits: list[str] = []
    if n_qubits_needed is not None and len(usable_qubits) > n_qubits_needed:
        if iqm_server_url is None or quantum_computer is None:
            print(f"n_qubits_needed={n_qubits_needed} given but iqm_server_url/quantum_computer "
                  f"not provided -- skipping PRX-eligibility trimming, treating all "
                  f"{len(usable_qubits)} calibration-valid qubits as computational-eligible.")
        else:
            prx_excluded_qubits = select_prx_excluded_qubits(
                usable_qubits, n_qubits_needed, iqm_server_url, quantum_computer, connectivity=connectivity
            )

    return {
        "qubits": usable_qubits,
        "qubit_connectivity": connectivity,
        "prx_excluded_qubits": prx_excluded_qubits,
    }
