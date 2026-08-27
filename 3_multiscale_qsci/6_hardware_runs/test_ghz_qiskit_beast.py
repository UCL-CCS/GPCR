"""GHZ connectivity check against BEAST's IQM QPU using plain Qiskit +
IQMProvider (no cudaq). Confirms this authentication path works, isolating
whether a given failure is specific to cudaq's IQM plugin or something more
fundamental (network, credentials, device availability).

Standalone, not part of GPCR/qscilib.
"""
import os

from qiskit import QuantumCircuit
from iqm.qiskit_iqm import IQMProvider

from beast_auth import load_iqm_token

load_iqm_token()

# Bare URL here -- IQMProvider takes the device name as its own argument,
# unlike cudaq's IQM target which needs it baked into the URL path.
IQM_SERVER_URL = os.environ.get("IQM_SERVER_URL", "https://qan06.beast.lrz.de")
QUANTUM_COMPUTER = os.environ.get("IQM_QUANTUM_COMPUTER", "eqe")

print(f"IQM_SERVER_URL = {IQM_SERVER_URL}")
print(f"quantum_computer = {QUANTUM_COMPUTER}")

provider = IQMProvider(IQM_SERVER_URL, quantum_computer=QUANTUM_COMPUTER)
backend = provider.get_backend()
print(f"Backend: {backend.name}")
print(f"Number of qubits: {backend.num_qubits}")

n = 3
qc = QuantumCircuit(n, n)
qc.h(0)
for i in range(1, n):
    qc.cx(0, i)
qc.measure(range(n), range(n))
print(qc.draw())

shots = 100
print(f"Submitting {n}-qubit GHZ circuit, {shots} shots...")
job = backend.run(qc, shots=shots)
result = job.result()
print(result.get_counts())
