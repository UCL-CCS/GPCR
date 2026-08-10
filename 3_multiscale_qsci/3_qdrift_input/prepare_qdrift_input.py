#!/usr/bin/env python3
"""
_08_prepare_qdrift_input.py

Prepares qDRIFT input files from embedding outputs (spin_integrals.h5 + H_std.json + H_emb.json).

For naive mode:
  → naive_input.json = {"hf_psi": {...}, "Hq_emb": {...}, "Hq_std": {...}}
    - Hq_emb: for qDRIFT circuit sampling (embedded potential → better bitstrings)
    - Hq_std: for QSCI diagonalization (correct physical energy)

For numberpreserving mode:
  → optimised_encoding.json  (topphatt encoding + sparse integrals from EMB + HF state)
  → topphatt_H_std.json      (for QSCI diagonalization)
  → topphatt_H_emb.json      (for reference / verification)

Usage:
  python _08_prepare_qdrift_input.py \\
      --h5 /path/to/spin_integrals.h5 \\
      --h-std /path/to/H_std.json \\
      --h-emb /path/to/H_emb.json \\
      --output-dir /path/to/output \\
      --mode both
"""

import argparse
import json
import os
import sys
import time

import h5py

# scripts/helpers/ holds the shared qdrift library (was _08_utils.py).
import sys as _sys
from pathlib import Path as _Path

_H = _Path(__file__).resolve().parent.parent / "scripts" / "helpers"
if str(_H) not in _sys.path:
    _sys.path.insert(0, str(_H))


def prepare_naive(h5_path, h_std_path, h_emb_path, output_dir):
    """Create naive_input.json with BOTH std and emb Hamiltonians."""
    print("  Preparing naive input...")

    # Load HF state from H5
    with h5py.File(h5_path, "r") as f:
        hf_state = f["fermionic_hf_state_emb"][()].astype(int)
    hf_bitstring = "".join(str(b) for b in hf_state)

    # Load standard Pauli Hamiltonian (for QSCI diagonalization)
    with open(h_std_path) as f:
        h_std_dict = json.load(f)

    # Load embedded Pauli Hamiltonian (for qDRIFT sampling)
    if h_emb_path and os.path.exists(h_emb_path):
        with open(h_emb_path) as f:
            h_emb_dict = json.load(f)
        print(f"    H_emb: {len(h_emb_dict)} terms (for sampling)")
    else:
        print("    WARNING: H_emb.json not found, using H_std for sampling too")
        h_emb_dict = h_std_dict

    naive_data = {
        "hf_psi": {hf_bitstring: 1.0},
        "Hq_emb": h_emb_dict,  # for qDRIFT circuit sampling
        "Hq_std": h_std_dict,  # for QSCI diagonalization
    }

    out_path = os.path.join(output_dir, "naive_input.json")
    with open(out_path, "w") as f:
        json.dump(naive_data, f)

    n_qubits = len(hf_bitstring)
    l1_std = sum(abs(v) for v in h_std_dict.values())
    l1_emb = sum(abs(v) for v in h_emb_dict.values())
    print(f"    HF state:  {hf_bitstring[:20]}... ({n_qubits} qubits)")
    print(f"    H_std:     {len(h_std_dict)} terms, L1={l1_std:.4f} (diagonalization)")
    print(f"    H_emb:     {len(h_emb_dict)} terms, L1={l1_emb:.4f} (sampling)")
    print(f"    Saved:     {out_path}")
    return out_path


def prepare_numberpreserving(h5_path, h_std_path, h_emb_path, output_dir):
    """
    Create optimised_encoding.json (with EMB integrals for sampling),
    topphatt_H_std.json (for diagonalization), and topphatt_H_emb.json.
    """
    print("  Preparing number-preserving input (topphatt)...")
    t0 = time.perf_counter()

    import ferrmion as fr
    from symmer.operators.base import PauliwordOp, QuantumState

    # Load integrals
    with h5py.File(h5_path, "r") as f:
        energy_core_emb = f["energy_core_emb"][()]
        hcore_spin_mo_emb = f["hcore_spin_mo_emb"][()]
        energy_core_std = f["energy_core_std"][()]
        hcore_spin_mo_std = f["hcore_spin_mo_std"][()]
        eri_spin_mo = f["eri_spin_mo"][()]
        fermionic_hf_state = f["fermionic_hf_state_emb"][()]

    n_modes = len(fermionic_hf_state)
    print(f"    n_modes (spin-orbitals): {n_modes}")

    # Build fermionic Hamiltonians
    fham_emb = fr.molecular_hamiltonian(
        hcore_spin_mo_emb, 0.5 * eri_spin_mo, energy_core_emb
    )
    fham_std = fr.molecular_hamiltonian(
        hcore_spin_mo_std, 0.5 * eri_spin_mo, energy_core_std
    )

    # Run topphatt encoding
    print("    Running TernaryTree + topphatt...")
    jw = fr.TernaryTree(n_modes).JW()
    qham_emb = PauliwordOp.from_dictionary(jw.encode_topphatt(fham_emb))
    qham_std = PauliwordOp.from_dictionary(jw.encode(fham_std))

    # Get qubit HF state
    hf_state = QuantumState(
        jw.hartree_fock_state(fermionic_hf_state=fermionic_hf_state)
    )

    # Verify
    hf_psi_naive = QuantumState(fermionic_hf_state)
    with open(h_std_path) as f:
        H_std_naive = PauliwordOp.from_dictionary(json.load(f))
    E_naive = float(H_std_naive.expval(hf_psi_naive).real)
    E_topphatt = float(qham_std.expval(hf_state).real)
    print(f"    E(naive JW)    = {E_naive:.6f}")
    print(f"    E(topphatt JW) = {E_topphatt:.6f}")
    print(f"    Difference     = {abs(E_naive - E_topphatt):.2e}")

    # Save topphatt Pauli Hamiltonians
    std_dict = {
        pstr: float(coeff.real) for pstr, coeff in qham_std.to_dictionary.items()
    }
    emb_dict = {
        pstr: float(coeff.real) for pstr, coeff in qham_emb.to_dictionary.items()
    }

    topphatt_h_std_path = os.path.join(output_dir, "topphatt_H_std.json")
    with open(topphatt_h_std_path, "w") as f:
        json.dump(std_dict, f)
    print(f"    topphatt H_std: {len(std_dict)} terms (diagonalization)")

    topphatt_h_emb_path = os.path.join(output_dir, "topphatt_H_emb.json")
    with open(topphatt_h_emb_path, "w") as f:
        json.dump(emb_dict, f)
    print(f"    topphatt H_emb: {len(emb_dict)} terms (reference)")

    # Create sparse form from EMBEDDED integrals (for sampling)
    from qdrift_utils import to_sparse_form

    sparse_indices, sparse_coeffs = to_sparse_form(hcore_spin_mo_emb, eri_spin_mo)

    # Save optimised encoding (sparse integrals are from EMB)
    encoding_data = {}
    encoding_data["hf_state"] = hf_state.state_matrix.astype(bool)[0].tolist()
    encoding_data["sparse_indices"] = sparse_indices
    encoding_data["sparse_coeffs"] = sparse_coeffs
    encoding_data["note"] = "sparse integrals from embedded Hamiltonian (for sampling)"
    encoding_data.update(jw.to_json())

    encoding_path = os.path.join(output_dir, "optimised_encoding.json")
    with open(encoding_path, "w") as f:
        json.dump(encoding_data, f)

    t1 = time.perf_counter()
    print(f"    Sparse terms:  {len(sparse_coeffs)} (from emb integrals)")
    print(f"    Saved:         {encoding_path}")
    print(f"    Time:          {t1 - t0:.1f} s")
    return encoding_path, topphatt_h_std_path


def main():
    parser = argparse.ArgumentParser(
        description="Prepare qDRIFT input from embedding outputs"
    )
    parser.add_argument("--h5", required=True, help="Path to spin_integrals.h5")
    parser.add_argument("--h-std", required=True, help="Path to H_std.json")
    parser.add_argument(
        "--h-emb", default=None, help="Path to H_emb.json (auto-detected if not given)"
    )
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument(
        "--mode", default="both", choices=["naive", "numberpreserving", "both"]
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.h5):
        print(f"ERROR: {args.h5} not found")
        sys.exit(1)
    if not os.path.exists(args.h_std):
        print(f"ERROR: {args.h_std} not found")
        sys.exit(1)

    # Auto-detect H_emb.json
    h_emb_path = args.h_emb
    if h_emb_path is None:
        h_emb_path = args.h_std.replace("H_std.json", "H_emb.json")
        if not os.path.exists(h_emb_path):
            h_emb_path = None

    print(f"Preparing qDRIFT input (mode={args.mode})")
    print(f"  H5:     {args.h5}")
    print(f"  H_std:  {args.h_std}")
    print(f"  H_emb:  {h_emb_path or '(not found, will use H_std)'}")
    print(f"  Output: {args.output_dir}")

    if args.mode in ("naive", "both"):
        prepare_naive(args.h5, args.h_std, h_emb_path, args.output_dir)

    if args.mode in ("numberpreserving", "both"):
        prepare_numberpreserving(args.h5, args.h_std, h_emb_path, args.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
