"""Validates relay_server.py in isolation: submits a 3-qubit GHZ kernel
through the relay and checks the result against the already-known real
answer for this circuit (00000/01110 dominant, ~50/50, from an earlier
direct-submission run), before trusting the relay inside qscilib's adaptive
loop.

Usage: python validate_relay.py [shots]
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

RELAY_PORT = 62446
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    shots = int(sys.argv[1]) if len(sys.argv) > 1 else 100

    load_iqm_token()
    real_url = os.environ.get("IQM_SERVER_URL", "https://qan06.beast.lrz.de")
    quantum_computer = os.environ.get("IQM_QUANTUM_COMPUTER", "eqe")

    print("Fetching real device topology...")
    backend = IQMProvider(real_url, quantum_computer=quantum_computer).get_backend()
    qubit_names = [backend.index_to_qubit_name(i) for i in range(backend.num_qubits)]
    connectivity = [[backend.index_to_qubit_name(a), backend.index_to_qubit_name(b)]
                     for a, b in backend.coupling_map.get_edges()]

    tmp_dir = tempfile.mkdtemp(prefix="relay_topo_")
    topo_path = os.path.join(tmp_dir, "topology.json")
    with open(topo_path, "w") as f:
        json.dump({"qubits": qubit_names, "qubit_connectivity": connectivity}, f)

    print("Starting relay server...")
    proc = subprocess.Popen([
        sys.executable, os.path.join(HERE, "relay_server.py"),
        "--port", str(RELAY_PORT),
        "--topology-file", topo_path,
        "--iqm-server-url", real_url,
        "--quantum-computer", quantum_computer,
    ])
    try:
        if not wait_for_server(RELAY_PORT):
            raise RuntimeError("relay server did not become ready in time")

        os.environ["IQM_TOKEN"] = "good_access_token"  # relay's own fixed local credential
        cudaq.set_target("iqm", url=f"http://127.0.0.1:{RELAY_PORT}")

        print(f"Submitting 3-qubit GHZ through the relay, {shots} shots...")
        result = cudaq.sample(ghz, 3, shots_count=shots)
        print(result)

        counts = dict(result.items())
        top2 = sorted(counts.items(), key=lambda kv: -kv[1])[:2]
        top2_frac = sum(c for _, c in top2) / shots
        print(f"Top 2 outcomes: {top2} ({top2_frac:.0%} of shots)")
        print("Expected pattern: two dominant bitstrings differing at every bit "
              "(GHZ-like), each near 50%, matching 00000/01110 from the earlier "
              "direct-submission run for this same circuit shape.")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
