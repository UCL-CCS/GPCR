"""Shared helpers for loading a captured IQM-native circuit (instructions
JSON, as written by capture_only_server.py or received by relay_server.py)
and reconstructing it as a Qiskit circuit."""
import json
import math
import os

from qiskit import QuantumCircuit

TWO_PI = 2.0 * math.pi


def load_instructions(run_dir: str) -> list:
    with open(os.path.join(run_dir, "circuit.json")) as f:
        return json.load(f)


def build_qiskit_circuit(instructions: list) -> QuantumCircuit:
    """IQM-native prx/cz/measure instructions -> an equivalent Qiskit circuit.

    Not a re-transpilation: cudaq already compiled to this native gate set;
    this is a straight 1:1 format translation (prx -> Qiskit's r(theta, phi),
    which is the same phased-RX gate IQM's prx implements).
    """
    physical_labels = sorted({qb for instr in instructions for qb in instr["qubits"]})
    physical_index = {label: i for i, label in enumerate(physical_labels)}
    n = len(physical_labels)

    qc = QuantumCircuit(n, n)
    for instr in instructions:
        name = instr["name"]
        if name == "prx":
            idx = physical_index[instr["qubits"][0]]
            theta = instr["args"]["angle_t"] * TWO_PI
            phi = instr["args"]["phase_t"] * TWO_PI
            qc.r(theta, phi, idx)
        elif name == "cz":
            i0 = physical_index[instr["qubits"][0]]
            i1 = physical_index[instr["qubits"][1]]
            qc.cz(i0, i1)
        elif name == "measure":
            idx = physical_index[instr["qubits"][0]]
            qc.measure(idx, idx)
        else:
            raise ValueError(f"unhandled instruction type: {name}")
    return qc, physical_labels
