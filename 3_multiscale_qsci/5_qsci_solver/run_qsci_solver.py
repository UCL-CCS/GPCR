#!/usr/bin/env python3
"""
run_qsci_solver.py

Step 5 — QSCI diagonalization of the qDRIFT bitstrings.

Fast QSCI solver: diagonalizes once per Krylov time step (not per instance).
Supports pooling bitstrings from multiple QPU runs.

Reads QPU data from one or more counts directories, each with qdrift_info.json.
Merges all runs, groups by step, accumulates configs, diagonalizes at step boundaries.

Usage:
  python run_qsci_solver.py \\
      --counts-dirs ../4_qdrift/<GEOM>/raw_counts [more/raw_counts ...] \\
      --input-dir ../3_qdrift_input/<GEOM> \\
      --output-dir /path/to/output \\
      [--skip-expansion]
"""

import argparse
import csv
import json
import os
import sys
import time as timer
from collections import defaultdict
from pathlib import Path

import numpy as np

# scripts/helpers/ holds solvers_gpu.py and configuration_expansion.py
HELPERS = Path(__file__).resolve().parent.parent / "scripts" / "helpers"


def filter_configs(configs, nelec, spin_masks):
    """Filter configurations to correct (N_α, N_β) sector."""
    alph_ok = configs[:, spin_masks[0]].sum(axis=1) == nelec[0]
    beta_ok = configs[:, spin_masks[1]].sum(axis=1) == nelec[1]
    return configs[alph_ok & beta_ok]


def load_bitstrings(csv_path):
    """Load bitstrings and counts from a QPU CSV file."""
    bitstrings, counts = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            raw = row["bitstring"][::-1]
            bitstrings.append(raw)
            counts.append(int(row["count"]))
    return bitstrings, counts


def merge_qdrift_runs(counts_dirs):
    """Load and merge qdrift_info from multiple directories.

    Groups all CSV files by step, pooling instances across runs.
    Returns:
        merged_steps: dict {step: [(csv_path, t_step, source_idx, ind), ...]}
        all_steps: sorted list of unique step indices
        total_runs: total number of individual circuit runs
    """
    merged_steps = defaultdict(list)
    total_runs = 0

    for src_idx, counts_dir in enumerate(counts_dirs):
        info_path = os.path.join(counts_dir, "qdrift_info.json")
        if not os.path.exists(info_path):
            print(f"  WARNING: {info_path} not found — skipping")
            continue

        with open(info_path) as f:
            info = json.load(f)

        n_runs = len(info["runs"])
        total_runs += n_runs
        print(f"  Source {src_idx}: {counts_dir}")
        print(
            f"    {n_runs} runs, t={info.get('t_total')}, "
            f"N={info.get('n_samples_fixed')}, "
            f"steps={info.get('n_steps')}, "
            f"instances={info.get('n_instances')}"
        )

        for run in info["runs"]:
            csv_path = os.path.join(counts_dir, run["counts_csv"])
            step = run["step"]
            t_step = run["t_step"]
            ind = run["ind"]
            merged_steps[step].append((csv_path, t_step, src_idx, ind))

    all_steps = sorted(merged_steps.keys())
    print(f"\n  Merged: {total_runs} total runs across {len(counts_dirs)} sources")
    print(f"  Steps: {len(all_steps)} unique ({all_steps[0]}–{all_steps[-1]})")
    for step in all_steps:
        print(f"    Step {step}: {len(merged_steps[step])} instances")

    return merged_steps, all_steps, total_runs


def run_plain_qsci_fast(
    merged_steps,
    all_steps,
    hamiltonian,
    hf_str,
    nelec,
    spin_masks,
    HamiltonianConfigurationSolver,
    output_dir,
):
    """Run plain filter+diagonalize, solving once per step."""
    print(f"\n{'=' * 75}")
    print("QSCI (fast): Plain filter + diagonalize (per-step)")
    print(f"{'=' * 75}")

    configs_pool = set()
    configs_pool.add(hf_str)

    results_path = os.path.join(output_dir, "results_plain.csv")
    with open(results_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "step",
                "t_step",
                "n_instances",
                "n_new_bitstrings",
                "n_raw_pool",
                "n_filtered",
                "energy_Ha",
                "solve_time_s",
            ]
        )

    for step in all_steps:
        instances = merged_steps[step]
        t_step = instances[0][1]  # all same t_step within a step

        # Load all bitstrings for this step
        n_new_total = 0
        for csv_path, _, src_idx, ind in instances:
            if not os.path.exists(csv_path):
                print(f"  ✗ Missing: {csv_path}")
                continue
            bitstrings, counts = load_bitstrings(csv_path)
            n_before = len(configs_pool)
            configs_pool.update(bitstrings)
            n_new_total += len(configs_pool) - n_before

        # Filter and diagonalize once
        configs_array = np.array([[bool(int(c)) for c in s] for s in configs_pool])
        configs_filtered = filter_configs(configs_array, nelec, spin_masks)

        t0 = timer.perf_counter()
        H_proj = HamiltonianConfigurationSolver.from_dictionary(
            hamiltonian, configs_filtered
        )
        e_qsci, v_qsci = H_proj.solve()
        solve_time = timer.perf_counter() - t0

        print(
            f"  Step {step:2d} (t={t_step:.4f}): {len(instances)} inst, "
            f"+{n_new_total} new, {len(configs_filtered)}/{len(configs_pool)} filtered, "
            f"E={e_qsci:.8f} Ha, {solve_time:.1f}s"
        )

        with open(results_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    step,
                    f"{t_step:.6f}",
                    len(instances),
                    n_new_total,
                    len(configs_pool),
                    len(configs_filtered),
                    f"{e_qsci:.12f}",
                    f"{solve_time:.2f}",
                ]
            )

    print(f"\n  Saved: {results_path}")
    return results_path


def run_expansion_qsci_fast(
    merged_steps,
    all_steps,
    hamiltonian,
    hf_state,
    nelec,
    spin_masks,
    HamiltonianConfigurationSolver,
    QSCIDriverOccupancyBiasedExpansion,
    output_dir,
    expansion_n_samples,
    expansion_eps,
    cleanup_threshold,
):
    """Run QSCI with occupancy-biased expansion, solving once per step."""
    print(f"\n{'=' * 75}")
    print("QSCI (fast): Occupancy-biased expansion (per-step)")
    print(
        f"  n_samples={expansion_n_samples}, eps={expansion_eps}, cleanup={cleanup_threshold}"
    )
    print(f"{'=' * 75}")

    qsci_driver = QSCIDriverOccupancyBiasedExpansion.from_dictionary(
        hamiltonian, hf_state, spin_masks, nelec, HamiltonianConfigurationSolver
    )

    results_path = os.path.join(output_dir, "results_expansion.csv")
    with open(results_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "step",
                "t_step",
                "n_instances",
                "n_configs_before_expand",
                "n_configs_after_expand",
                "n_configs_after_cleanup",
                "energy_Ha",
                "solve_time_s",
            ]
        )

    for step in all_steps:
        instances = merged_steps[step]
        t_step = instances[0][1]

        # Collect all bitstrings and counts for this step
        all_bitstrings = []
        all_counts = []
        for csv_path, _, src_idx, ind in instances:
            if not os.path.exists(csv_path):
                continue
            bitstrings, counts = load_bitstrings(csv_path)
            all_bitstrings.extend(bitstrings)
            all_counts.extend(counts)

        n_before = qsci_driver.n_configs

        t0 = timer.perf_counter()
        qsci_driver.expand_configs_from_measurements(
            all_bitstrings,
            all_counts,
            n_samples=expansion_n_samples,
            eps=expansion_eps,
        )
        n_after_expand = qsci_driver.n_configs

        qsci_driver.cleanup_configs(cleanup_threshold)
        n_after_cleanup = qsci_driver.n_configs

        e_qsci = qsci_driver.e
        solve_time = timer.perf_counter() - t0

        print(
            f"  Step {step:2d} (t={t_step:.4f}): {len(instances)} inst, "
            f"{n_before}→{n_after_expand}→{n_after_cleanup} configs, "
            f"E={e_qsci:.8f} Ha, {solve_time:.1f}s"
        )

        with open(results_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    step,
                    f"{t_step:.6f}",
                    len(instances),
                    n_before,
                    n_after_expand,
                    n_after_cleanup,
                    f"{e_qsci:.12f}",
                    f"{solve_time:.2f}",
                ]
            )

    print(f"\n  Saved: {results_path}")
    return results_path


def main():
    parser = argparse.ArgumentParser(
        description="Fast QSCI solver (per-step, multi-source)"
    )
    parser.add_argument(
        "--counts-dirs",
        required=True,
        nargs="+",
        help="One or more directories with qdrift_info.json + CSVs",
    )
    parser.add_argument(
        "--input-dir", required=True, help="Directory with naive_input.json"
    )
    parser.add_argument(
        "--output-dir", required=True, help="Output directory for results"
    )
    parser.add_argument("--expansion-n-samples", type=int, default=1000)
    parser.add_argument("--expansion-eps", type=float, default=1e-2)
    parser.add_argument("--cleanup-threshold", type=float, default=1e-5)
    parser.add_argument(
        "--scripts-dir",
        default=None,
        help="Directory with solvers_gpu.py and configuration_expansion.py "
        "(default: ../scripts/helpers)",
    )
    parser.add_argument(
        "--skip-expansion", action="store_true", help="Skip occupancy-biased expansion"
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Import solvers ──
    helpers = Path(args.scripts_dir) if args.scripts_dir else HELPERS
    if str(helpers) not in sys.path:
        sys.path.insert(0, str(helpers))
    from configuration_expansion import QSCIDriverOccupancyBiasedExpansion
    from solvers_gpu import (
        HamiltonianConfigurationSubspaceProjectionBalancedGPU as HamiltonianConfigurationSolver,
    )

    # ── Load and merge QPU metadata ──
    print(f"Loading QPU data from {len(args.counts_dirs)} source(s)...")
    merged_steps, all_steps, total_runs = merge_qdrift_runs(args.counts_dirs)

    # ── Load Hamiltonian ──
    naive_path = os.path.join(args.input_dir, "naive_input.json")
    print(f"\nLoading Hamiltonian: {naive_path}")
    with open(naive_path) as f:
        naive_data = json.load(f)

    hamiltonian = naive_data["Hq_emb"]
    hf_str = list(naive_data["hf_psi"].keys())[0]
    hf_state = np.array([bool(int(c)) for c in hf_str])
    n_qubits = len(hf_state)

    alpha_mask = np.zeros(n_qubits, dtype=bool)
    beta_mask = np.zeros(n_qubits, dtype=bool)
    alpha_mask[0::2] = True
    beta_mask[1::2] = True
    spin_masks = (alpha_mask, beta_mask)

    nalpha = int(hf_state[alpha_mask].sum())
    nbeta = int(hf_state[beta_mask].sum())
    nelec = (nalpha, nbeta)

    print(f"  Hamiltonian: {len(hamiltonian)} Pauli terms")
    print(f"  Qubits: {n_qubits}, nelec: ({nalpha}, {nbeta})")
    print(f"  HF: {hf_str[:30]}...")

    # ── Save run info ──
    run_info = {
        "counts_dirs": args.counts_dirs,
        "input_dir": args.input_dir,
        "output_dir": args.output_dir,
        "n_sources": len(args.counts_dirs),
        "total_runs": total_runs,
        "n_steps": len(all_steps),
        "n_qubits": n_qubits,
        "nelec": nelec,
        "n_pauli_terms": len(hamiltonian),
        "expansion_n_samples": args.expansion_n_samples,
        "expansion_eps": args.expansion_eps,
        "cleanup_threshold": args.cleanup_threshold,
        "hamiltonian_used": "H_emb",
        "mode": "fast_per_step",
    }
    with open(os.path.join(args.output_dir, "qsci_run_info.json"), "w") as f:
        json.dump(run_info, f, indent=2)

    # ── Run plain QSCI ──
    run_plain_qsci_fast(
        merged_steps,
        all_steps,
        hamiltonian,
        hf_str,
        nelec,
        spin_masks,
        HamiltonianConfigurationSolver,
        args.output_dir,
    )

    # ── Report correlation energy ──
    hf_config = hf_state[np.newaxis, :]
    H_hf = HamiltonianConfigurationSolver.from_dictionary(hamiltonian, hf_config)
    e_hf, _ = H_hf.solve()

    import pandas as pd

    df = pd.read_csv(os.path.join(args.output_dir, "results_plain.csv"))
    e_final = float(df["energy_Ha"].iloc[-1])
    n_final = int(df["n_filtered"].iloc[-1])

    print(f"\n  E_HF(H_emb):  {e_hf:.8f} Ha")
    print(f"  E_QSCI final: {e_final:.8f} Ha ({n_final} configs)")
    print(f"  ΔE(H_emb):    {(e_final - e_hf) * 627.509:+.2f} kcal/mol")

    # ── Run expansion QSCI ──
    if not args.skip_expansion:
        run_expansion_qsci_fast(
            merged_steps,
            all_steps,
            hamiltonian,
            hf_state,
            nelec,
            spin_masks,
            HamiltonianConfigurationSolver,
            QSCIDriverOccupancyBiasedExpansion,
            args.output_dir,
            args.expansion_n_samples,
            args.expansion_eps,
            args.cleanup_threshold,
        )
    else:
        print("\n  Expansion skipped (--skip-expansion)")

    print(f"\n{'=' * 75}")
    print(f"Done. Results in {args.output_dir}")
    print(f"{'=' * 75}")


if __name__ == "__main__":
    main()
