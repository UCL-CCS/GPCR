"""Shared helpers for scripts that launch relay_server.py as a subprocess and
then submit circuits to it via cudaq: waiting for the relay's HTTP port to
come up, and the 3-qubit GHZ kernel the validation scripts use as a
known-good circuit to check the relay against."""
import time
import urllib.request

import cudaq


def wait_for_server(port, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/quantum-architecture",
                headers={"Authorization": "Bearer good_access_token"},
            )
            urllib.request.urlopen(req, timeout=1)
            return True
        except Exception:
            time.sleep(0.3)
    return False


@cudaq.kernel
def ghz(n: int):
    qubits = cudaq.qvector(n)
    h(qubits[0])
    for i in range(1, n):
        x.ctrl(qubits[0], qubits[i])
    mz(qubits)
