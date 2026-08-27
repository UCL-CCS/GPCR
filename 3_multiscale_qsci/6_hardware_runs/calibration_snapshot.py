"""Captures IQM's own device calibration metadata for provenance, so it can
be saved alongside a run's results -- separate from error_reduction.py's REM
confusion matrices, which are our own measurement, not IQM's.

calibration_set_id is always available and cheap to get: it's an exact
pointer to which calibration was live during the run, letting anyone with
IQM's own tooling look up the full official calibration later even if
nothing else here worked.

Per-qubit T1/T2/frequency and per-gate error/duration additionally require
constructing a backend with use_metrics=True. IQMProvider's own docstring
notes this is disabled by default "until quality metrics become available on
the Resonance API" -- untested against this specific BEAST deployment, so
this is wrapped and best-effort: a failure here is recorded in the snapshot,
not raised, and never blocks the actual circuit-submission run.
"""
from iqm.qiskit_iqm import IQMProvider


def capture_calibration_snapshot(iqm_server_url: str, quantum_computer: str) -> dict:
    snapshot: dict = {}
    try:
        backend = IQMProvider(iqm_server_url, quantum_computer=quantum_computer).get_backend(use_metrics=True)
    except Exception as exc:
        return {"error": f"backend construction with use_metrics=True failed: {exc}"}

    snapshot["calibration_set_id"] = str(backend._calibration_set_id)

    qubit_properties = backend.target.qubit_properties
    if qubit_properties:
        snapshot["qubits"] = {
            backend.index_to_qubit_name(i): {"t1": p.t1, "t2": p.t2, "frequency": p.frequency}
            for i, p in enumerate(qubit_properties)
            if p is not None
        }
    else:
        snapshot["qubits"] = None
        snapshot["qubits_note"] = "no per-qubit metrics available from this server"

    gates: dict[str, list] = {}
    for name in backend.target.operation_names:
        entries = []
        for locus, props in (backend.target[name] or {}).items():
            if locus is None or props is None:
                continue
            entries.append({
                "locus": [backend.index_to_qubit_name(i) for i in locus],
                "error": props.error,
                "duration": props.duration,
            })
        if entries:
            gates[name] = entries
    snapshot["gates"] = gates or None
    if not gates:
        snapshot["gates_note"] = "no per-gate error/duration metrics available from this server"

    return snapshot
