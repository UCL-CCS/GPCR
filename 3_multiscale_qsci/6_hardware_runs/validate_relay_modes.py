"""Validates all six --mode options (raw, twirl, rem, rem_occ, twirl_rem,
twirl_rem_occ) against real hardware using the same 3-qubit GHZ circuit
validate_relay.py already established a known-good pattern for, before
trusting any of them inside qscilib's adaptive N2 loop.

None of the error-reduction modes have been exercised end-to-end against
real hardware before this script -- only the underlying library primitives
(twirl_circuit.py, rem_aer_dryrun.py) were checked in isolation, against a
simulator or via a pure logical-equivalence check, never through the relay
against real counts. Run this once after wiring up
error_reduction.py/relay_server.py's --mode, and again after any change to
either file.

Usage: python validate_relay_modes.py [shots]
"""
import json
import os
import subprocess
import sys
import tempfile

import cudaq
from iqm.qiskit_iqm import IQMProvider

from beast_auth import load_iqm_token
from relay_client_utils import ghz, wait_for_server

RELAY_PORT = 62447  # different from run_n2_relay_beast.py's port, in case both run near each other
HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ["raw", "twirl", "rem", "rem_occ", "twirl_rem", "twirl_rem_occ"]


def run_mode(mode, real_url, quantum_computer, topo_path, results_dir, shots, real_token):
    print(f"\n=== mode: {mode} ===")
    # relay_server.py needs the REAL token to authenticate to eqe. Passing an
    # explicit env= (rather than relying on ambient os.environ) decouples the
    # child's token from whatever this process's os.environ["IQM_TOKEN"] holds
    # at spawn time -- necessary because this same loop overwrites it below
    # with the relay's fake local credential for cudaq's own target, and
    # subprocess.Popen would otherwise inherit that for every mode after the
    # first (confirmed: caused an AuthenticationError against eqe on the
    # second mode in the loop).
    child_env = dict(os.environ)
    child_env["IQM_TOKEN"] = real_token
    proc = subprocess.Popen([
        sys.executable, os.path.join(HERE, "relay_server.py"),
        "--port", str(RELAY_PORT),
        "--topology-file", topo_path,
        "--iqm-server-url", real_url,
        "--quantum-computer", quantum_computer,
        "--mode", mode,
        "--results-dir", results_dir,
    ], env=child_env)
    try:
        # REM modes calibrate the whole device before serving -- allow more time.
        if not wait_for_server(RELAY_PORT, timeout=120 if "rem" in mode else 30):
            raise RuntimeError(f"relay server did not become ready in time for mode={mode}")

        os.environ["IQM_TOKEN"] = "good_access_token"
        cudaq.set_target("iqm", url=f"http://127.0.0.1:{RELAY_PORT}")

        result = cudaq.sample(ghz, 3, shots_count=shots)
        counts = dict(result.items())
        top2 = sorted(counts.items(), key=lambda kv: -kv[1])[:2]
        top2_frac = sum(c for _, c in top2) / shots
        print(f"counts: {counts}")
        print(f"top 2 outcomes: {top2} ({top2_frac:.0%} of shots)")
        return top2_frac >= 0.8  # loose threshold -- GHZ-like, allows for real noise
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        cudaq.set_target("iqm", url=f"http://127.0.0.1:{RELAY_PORT}")  # detach before next mode reuses the port


def main():
    shots = int(sys.argv[1]) if len(sys.argv) > 1 else 200

    real_token = load_iqm_token()
    real_url = os.environ.get("IQM_SERVER_URL", "https://qan06.beast.lrz.de")
    quantum_computer = os.environ.get("IQM_QUANTUM_COMPUTER", "eqe")
    results_dir = os.path.join(HERE, "results", "validate_modes")

    print("Fetching real device topology...")
    backend = IQMProvider(real_url, quantum_computer=quantum_computer).get_backend()
    qubit_names = [backend.index_to_qubit_name(i) for i in range(backend.num_qubits)]
    connectivity = [[backend.index_to_qubit_name(a), backend.index_to_qubit_name(b)]
                     for a, b in backend.coupling_map.get_edges()]

    tmp_dir = tempfile.mkdtemp(prefix="relay_topo_")
    topo_path = os.path.join(tmp_dir, "topology.json")
    with open(topo_path, "w") as f:
        json.dump({"qubits": qubit_names, "qubit_connectivity": connectivity}, f)

    verdicts = {}
    for mode in MODES:
        verdicts[mode] = run_mode(mode, real_url, quantum_computer, topo_path, results_dir, shots, real_token)

    print("\n=== summary ===")
    all_ok = True
    for mode, ok in verdicts.items():
        print(f"  {mode:10s}: {'PASS' if ok else 'FAIL'}")
        all_ok = all_ok and ok
    print(f"\nresults saved under {results_dir}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
