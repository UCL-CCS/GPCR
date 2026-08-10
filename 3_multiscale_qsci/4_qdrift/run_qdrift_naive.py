#!/usr/bin/env python3
"""
_08_run_qdrift_naive.py

Runs naive (JW-encoded) qDRIFT on the IQM QPU.
Uses H_emb for circuit sampling (embedded potential → better bitstrings).
H_std is stored for QSCI diagonalization in the analysis notebook.
Saves raw bitstring counts after EVERY sample for fault tolerance.

Specify EITHER --eps OR --n-samples. If both, --n-samples takes precedence.
"""

import argparse
import json
import os
import csv
import time
import sys

import cudaq
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qdrift_utils import get_qdrift_kernel_instance_generator, get_qdrift_parameters

# scripts/helpers/ holds the shared qdrift library (was _08_utils.py).
import sys as _sys
from pathlib import Path as _Path

_H = _Path(__file__).resolve().parent.parent / "scripts" / "helpers"
if str(_H) not in _sys.path:
    _sys.path.insert(0, str(_H))


def main():
    parser = argparse.ArgumentParser(description="Naive qDRIFT on QPU")
    parser.add_argument("--input", required=True, help="naive_input.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--t-total", type=float, default=0.1)
    parser.add_argument("--eps", type=float, default=500)
    parser.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help="Fixed N per instance (overrides eps if set)",
    )
    parser.add_argument("--n-steps", type=int, default=2)
    parser.add_argument("--n-instances", type=int, default=2)
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--n-qubits", type=int, default=52)
    parser.add_argument("--qpu-target", default="iqm")
    parser.add_argument("--qpu-url", default=os.environ.get("QPU_URL"))
    parser.add_argument(
        "--filter-identity",
        action="store_true",
        default=False,
        help="Remove identity Pauli term before sampling (global phase, no effect)",
    )

    args = parser.parse_args()

    # ── Load input ──
    print(f"Loading: {args.input}")
    with open(args.input) as f:
        H_data = json.load(f)

    hf_dict = H_data["hf_psi"]
    hf_bitstring = list(hf_dict.keys())[0]
    hf = [bool(int(i)) for i in hf_bitstring]

    # Use H_emb for sampling (embedded potential → better bitstrings)
    # Fall back to Hq for backward compatibility with old naive_input.json
    H_emb = H_data.get("Hq_emb", H_data.get("Hq"))
    H_std = H_data.get("Hq_std", H_data.get("Hq"))

    if "Hq_emb" in H_data:
        print(f"  Using H_emb for sampling ({len(H_emb)} terms)")
        print(f"  H_std available for diagonalization ({len(H_std)} terms)")
    elif "Hq" in H_data:
        print("  WARNING: Old format (single Hq), using same H for sampling and diag")
    else:
        print("  ERROR: No Hamiltonian found in input")
        sys.exit(1)

    pauliwords, coeffs = zip(*H_emb.items())
    coeffs = list(coeffs)

    n_qubits = len(hf_bitstring)
    if args.n_qubits != n_qubits:
        print(
            f"  WARNING: --n-qubits={args.n_qubits} but HF state has {n_qubits} qubits, using {n_qubits}"
        )

    l1_norm_emb = np.linalg.norm(coeffs, ord=1)
    l1_norm_std = (
        np.linalg.norm(list(H_std.values()), ord=1)
        if H_std is not H_emb
        else l1_norm_emb
    )
    print(f"  Pauli terms: {len(pauliwords)}")
    print(f"  Qubits:      {n_qubits}")
    print(f"  L1 norm (emb, sampling):  {l1_norm_emb:.4f}")
    print(f"  L1 norm (std, diag):      {l1_norm_std:.4f}")
    print(f"  HF state:    {hf_bitstring[:30]}...")
    if args.n_samples is not None:
        print(f"  Mode:        fixed N_samples={args.n_samples}")
    else:
        print(f"  Mode:        eps={args.eps}")

    # ── Output directory ──
    os.makedirs(args.output_dir, exist_ok=True)
    info_path = os.path.join(args.output_dir, "qdrift_info.json")

    # ── Initialize info ──
    qdrift_info = {
        "mode": "naive",
        "sampling_hamiltonian": "emb" if "Hq_emb" in H_data else "std",
        "t_total": args.t_total,
        "eps": args.eps,
        "n_samples_fixed": args.n_samples,
        "n_steps": args.n_steps,
        "n_instances": args.n_instances,
        "shots": args.shots,
        "n_qubits": n_qubits,
        "n_pauli_terms": len(pauliwords),
        "l1_norm_emb": float(l1_norm_emb),
        "l1_norm_std": float(l1_norm_std),
        "qpu_target": args.qpu_target,
        "qpu_url": args.qpu_url,
        "runs": [],
    }

    # ── Connect to QPU ──
    print(f"\nConnecting to QPU: {args.qpu_target} @ {args.qpu_url}")
    cudaq.set_target(args.qpu_target, url=args.qpu_url)

    # ── Time grid ──
    dt = args.t_total / args.n_steps
    times_list = list(np.arange(1, 1 + args.n_steps) * dt)

    # ── Sampling loop ──
    print(f"\n{'=' * 60}")
    print(
        f"START SAMPLING: {args.n_steps} steps x {args.n_instances} instances x {args.shots} shots"
    )
    print(f"{'=' * 60}\n")

    for step, t in enumerate(times_list):
        t_current = float(t)
        print(f"  Step {step}/{args.n_steps - 1}  t={t_current:.6f}")

        # qDRIFT parameters from EMBEDDED coefficients
        if args.n_samples is not None:
            tau, n_samples = get_qdrift_parameters(
                coeffs=coeffs, t=t_current, n_samples=args.n_samples
            )
        else:
            tau, n_samples = get_qdrift_parameters(
                coeffs=coeffs, t=t_current, eps=args.eps
            )
        print(
            f"    tau={tau:.6e}  N_samples={n_samples}"
            f"{'  (fixed)' if args.n_samples else f'  (eps={args.eps})'}"
        )

        # Build kernel generator using EMBEDDED Hamiltonian
        kernel_gen = get_qdrift_kernel_instance_generator(
            num_qubits=n_qubits,
            ref_qubits=hf,
            paulistrings=pauliwords,
            coefficients=coeffs,
            t=t_current,
            eps=args.eps if args.n_samples is None else None,
            n_samples=args.n_samples,
            filter_identity=args.filter_identity,
        )

        for ind in range(args.n_instances):
            print(f"    Instance {ind}/{args.n_instances - 1} ... ", end="", flush=True)

            t0 = time.perf_counter()
            sampling_result = cudaq.sample(kernel_gen(), shots_count=args.shots)
            t1 = time.perf_counter()
            wall_time = t1 - t0

            counts = {b: int(c) for b, c in sampling_result.items()}

            # Save counts immediately (fault tolerance)
            csv_name = f"counts_step{step}_t{t_current:.8f}_ind{ind}.csv"
            csv_path = os.path.join(args.output_dir, csv_name)
            with open(csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["bitstring", "count"])
                for bitstring, count in counts.items():
                    w.writerow([bitstring, count])

            run_info = {
                "step": step,
                "t_step": t_current,
                "tau": float(tau),
                "ind": ind,
                "n_samples": n_samples,
                "shots": args.shots,
                "n_unique_bitstrings": len(counts),
                "sample_time_s": wall_time,
                "counts_csv": csv_name,
            }
            qdrift_info["runs"].append(run_info)

            with open(info_path, "w") as f:
                json.dump(qdrift_info, f, indent=2)

            print(f"{wall_time:.1f}s  {len(counts)} unique bitstrings")

    print(f"\n{'=' * 60}")
    print("SAMPLING FINISHED")
    print(f"  Counts dir: {args.output_dir}")
    print(f"  Info:       {info_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
