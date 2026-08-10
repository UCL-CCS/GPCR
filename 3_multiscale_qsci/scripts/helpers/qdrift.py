#!/usr/bin/env python3
"""
_08_qdrift.py

qDRIFT sampling on QPU for a single embedded Hamiltonian.
Called by 08_setup_qdrift_qpu_execution.sh for each geometry.

Reads: H_emb.json + spin_integrals.h5 from step 06
Writes: raw counts CSVs + qdrift_info.json

All parameters passed via command-line arguments.
"""

from __future__ import annotations

import argparse
import json
import os
import csv
import time
import sys

import numpy as np


# ══════════════════════════════════════════════════════════════
# qDRIFT utilities (from utils.py, self-contained)
# ══════════════════════════════════════════════════════════════


def validate_paulistrings(paulistrings, return_obj_array=False):
    n_terms = len(paulistrings)
    assert n_terms > 0, "No Pauli strings provided."
    assert len(set(map(len, paulistrings))) == 1, (
        "Pauli strings have differing lengths."
    )
    obj = np.asarray(list(map(list, paulistrings)))
    assert set(obj.flatten().tolist()).issubset({"I", "X", "Y", "Z"}), (
        "Non-Pauli character found."
    )
    if return_obj_array:
        return obj


def get_qdrift_parameters(coeffs, t, eps=None, n_samples=None):
    coeffs = np.asarray(coeffs)
    l1_norm = np.linalg.norm(coeffs, ord=1)
    if n_samples is None:
        assert eps is not None, "Need eps or n_samples"
        n_samples = int(np.ceil(2 * l1_norm**2 * t**2 / eps))
    tau = l1_norm * t / n_samples
    return tau, n_samples


def sample_qdrift_indices(coeffs, n_samples):
    coeffs = np.asarray(coeffs)
    l1_norm = np.linalg.norm(coeffs, ord=1)
    coeff_dist = abs(coeffs) / l1_norm
    return np.random.choice(np.arange(len(coeffs)), n_samples, p=coeff_dist).tolist()


def build_qdrift_kernel_instance(
    *,
    num_qubits,
    ref_qubits,
    tau,
    paulistrings,
    coefficients,
    sampled_indices,
):
    import cudaq

    k = cudaq.make_kernel()
    q = k.qalloc(num_qubits)

    for qi, occ in enumerate(ref_qubits):
        if occ:
            k.x(q[qi])

    for idx in sampled_indices:
        sign = -1.0 if coefficients[idx] < 0 else 1.0
        angle = -sign * float(tau)
        k.exp_pauli(angle, q, paulistrings[idx])

    k.mz(q)
    return k


def get_qdrift_kernel_instance_generator(
    num_qubits,
    ref_qubits,
    paulistrings,
    coefficients,
    t,
    eps=None,
    n_samples=None,
    filter_identity=False,
):
    validate_paulistrings(paulistrings)

    if filter_identity:
        identity = "I" * len(paulistrings[0])
        mask = [ps != identity for ps in paulistrings]
        paulistrings = [ps for ps, m in zip(paulistrings, mask) if m]
        coefficients = [c for c, m in zip(coefficients, mask) if m]

    tau, n_samples_eff = get_qdrift_parameters(
        coeffs=coefficients, t=t, eps=eps, n_samples=n_samples
    )

    def qdrift_kernel_instance():
        sampled_indices = sample_qdrift_indices(coefficients, n_samples_eff)
        return build_qdrift_kernel_instance(
            num_qubits=num_qubits,
            ref_qubits=ref_qubits,
            tau=tau,
            paulistrings=paulistrings,
            coefficients=coefficients,
            sampled_indices=sampled_indices,
        )

    return qdrift_kernel_instance


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════


def parse_args():
    p = argparse.ArgumentParser(description="qDRIFT QPU execution for one geometry")
    p.add_argument(
        "--embedding-dir", required=True, help="Step 06 output dir for this geometry"
    )
    p.add_argument("--output-dir", required=True, help="Output dir for raw counts")
    p.add_argument("--label", default="", help="Geometry label (R, TS, T1)")

    # qDRIFT parameters
    p.add_argument("--t-total", type=float, default=0.1, help="Total evolution time")
    p.add_argument("--eps", type=float, default=500, help="qDRIFT error bound")
    p.add_argument("--n-steps", type=int, default=2, help="Number of time steps")
    p.add_argument(
        "--n-instances", type=int, default=2, help="qDRIFT instances per step"
    )
    p.add_argument("--shots", type=int, default=1000, help="Shots per instance")

    # QPU target
    p.add_argument("--target", default="iqm", help="CUDA-Q target")
    p.add_argument("--target-url", default=os.environ.get("QPU_URL"), help="QPU URL")

    # Use H_emb or H_std
    p.add_argument(
        "--hamiltonian",
        default="emb",
        choices=["emb", "std"],
        help="Which Hamiltonian to use (emb=embedded, std=standard)",
    )

    return p.parse_args()


def main():
    args = parse_args()
    import h5py

    emb_dir = args.embedding_dir
    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print(f"qDRIFT QPU Execution: {args.label}")
    print(f"  Embedding dir: {emb_dir}")
    print(f"  Output dir:    {out_dir}")
    print(f"  Hamiltonian:   H_{args.hamiltonian}")
    print(f"  t_total={args.t_total}  eps={args.eps}")
    print(
        f"  n_steps={args.n_steps}  n_instances={args.n_instances}  shots={args.shots}"
    )
    print(f"  Target: {args.target} @ {args.target_url}")
    print("=" * 60)

    # ── Load Hamiltonian ──
    ham_file = f"H_{args.hamiltonian}.json"
    ham_path = os.path.join(emb_dir, ham_file)
    if not os.path.exists(ham_path):
        print(f"ERROR: {ham_path} not found")
        sys.exit(1)

    with open(ham_path) as f:
        H = json.load(f)

    print(f"Loaded {ham_file}: {len(H)} Pauli terms")

    # ── Load HF state ──
    h5_path = os.path.join(emb_dir, "spin_integrals.h5")
    with h5py.File(h5_path, "r") as h5f:
        hf_state_arr = np.asarray(h5f["fermionic_hf_state_emb"]).astype(bool)

    hf = [bool(b) for b in hf_state_arr]
    n_qubits = len(hf)
    hf_str = "".join(str(int(b)) for b in hf)

    print(f"HF state: {hf_str[:30]}... ({n_qubits} qubits)")
    print(f"  Occupied: {sum(hf)}  Virtual: {n_qubits - sum(hf)}")

    # ── Extract Pauli data ──
    pauliwords = list(H.keys())
    coeffs = [float(v) if not isinstance(v, list) else float(v[0]) for v in H.values()]

    # Validate
    validate_paulistrings(pauliwords)
    assert len(pauliwords[0]) == n_qubits, (
        f"Pauli string length {len(pauliwords[0])} != n_qubits {n_qubits}"
    )

    # ── qDRIFT parameters ──
    tau, n_samples = get_qdrift_parameters(coeffs=coeffs, t=args.t_total, eps=args.eps)
    print("\nqDRIFT parameters:")
    print(f"  L1 norm:   {np.linalg.norm(coeffs, ord=1):.4f}")
    print(f"  tau:       {tau:.8e}")
    print(f"  N_samples: {n_samples}")

    # ── Connect to QPU ──
    import cudaq

    print(f"\nConnecting to QPU: {args.target} @ {args.target_url}")
    cudaq.set_target(args.target, url=args.target_url)

    # ── Initialize info JSON ──
    qdrift_info = {
        "label": args.label,
        "hamiltonian": args.hamiltonian,
        "ham_file": ham_file,
        "n_qubits": n_qubits,
        "n_pauli_terms": len(H),
        "hf_state": hf_str,
        "t_total": args.t_total,
        "eps": args.eps,
        "n_steps": args.n_steps,
        "n_instances": args.n_instances,
        "shots": args.shots,
        "tau": float(tau),
        "n_samples": int(n_samples),
        "target": args.target,
        "target_url": args.target_url,
        "runs": [],
    }

    # ── Time grid ──
    dt = args.t_total / args.n_steps
    times = [float((step + 1) * dt) for step in range(args.n_steps)]

    # ── Sampling loop ──
    print("\nSTART SAMPLING LOOP\n")
    t_wall_start = time.time()

    for step, t_current in enumerate(times):
        print(f"  Step {step}/{args.n_steps}  t={t_current:.8f}")

        qdrift_gen = get_qdrift_kernel_instance_generator(
            num_qubits=n_qubits,
            ref_qubits=hf,
            paulistrings=pauliwords,
            coefficients=coeffs,
            t=t_current,
            eps=args.eps,
        )

        tau_step, n_samples_step = get_qdrift_parameters(
            coeffs=coeffs, t=t_current, eps=args.eps
        )
        print(f"    tau={tau_step:.8e}  n_samples={n_samples_step}")

        for ind in range(args.n_instances):
            print(f"    Instance {ind}/{args.n_instances} ... ", end="", flush=True)

            t0 = time.perf_counter()
            sampling_result = cudaq.sample(qdrift_gen(), shots_count=args.shots)
            t1 = time.perf_counter()

            # Save counts
            counts = {b: int(c) for b, c in sampling_result.items()}
            csv_name = f"counts_t{t_current:.8f}_ind{ind}.csv"
            csv_path = os.path.join(out_dir, csv_name)

            with open(csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["bitstring", "count"])
                for bitstring, count in counts.items():
                    w.writerow([bitstring, count])

            print(f"done ({t1 - t0:.1f}s, {len(counts)} unique bitstrings)")

            qdrift_info["runs"].append(
                {
                    "step": step,
                    "t": float(t_current),
                    "tau": float(tau_step),
                    "ind": int(ind),
                    "n_samples": int(n_samples_step),
                    "shots": int(args.shots),
                    "sample_time_s": float(t1 - t0),
                    "n_unique_bitstrings": len(counts),
                    "counts_csv": csv_name,
                }
            )

    t_wall_total = time.time() - t_wall_start
    qdrift_info["total_wall_time_s"] = t_wall_total

    print(f"\nSAMPLING FINISHED in {t_wall_total:.1f}s\n")

    # ── Save info ──
    info_path = os.path.join(out_dir, "qdrift_info.json")
    with open(info_path, "w") as f:
        json.dump(qdrift_info, f, indent=2)
    print(f"Wrote: {info_path}")
    print(f"Counts: {out_dir}/counts_*.csv")

    # ── Also save input for reproducibility ──
    input_json = {
        "hf_psi": {hf_str: 1},
        "Hq": H,
    }
    input_path = os.path.join(out_dir, f"qdrift_input_{args.hamiltonian}.json")
    with open(input_path, "w") as f:
        json.dump(input_json, f)
    print(f"Wrote: {input_path}")

    print(f"\n{'=' * 60}")
    print(f"qDRIFT complete: {args.label}")
    print(f"  {len(qdrift_info['runs'])} runs × {args.shots} shots")
    print(f"  Wall time: {t_wall_total:.1f}s")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
