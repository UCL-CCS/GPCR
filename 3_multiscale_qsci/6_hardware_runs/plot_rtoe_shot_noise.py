"""Checks whether occupation-estimate uncertainty actually shrinks like the
expected shot-noise scaling (std ~ 1/sqrt(N)) as more shots are used, via
bootstrap resampling from a single circuit's ALREADY-COLLECTED raw counts --
no new hardware runs needed. Deviation from the theoretical line (e.g.
plateauing at large N) would point at a noise source beyond simple shot
statistics (e.g. drift during the run, correlated readout error).

Method: for a range of sample sizes N (log-spaced up to the circuit's total
shots), repeatedly draw N samples WITH REPLACEMENT from the empirical
bitstring distribution (i.e. an ordinary statistical bootstrap -- resampling
from the data we already have approximates what re-running at fewer shots
would have looked like), compute each qubit's occupation estimate per draw,
then take the standard deviation across draws per qubit, averaged over all
qubits. Compared against the closed-form binomial prediction
sqrt(p(1-p)/N) using each qubit's own full-dataset occupation as p.

Uses raw_counts (not mitigated_counts) by default -- shot noise is a
property of the actual measurement, not of the classical correction applied
afterward; --mitigated switches to checking the corrected counts instead if
that's what's actually of interest.

Usage: python plot_rtoe_shot_noise.py <circuit.json> [--mitigated] [--n-trials 300] [--out rtoe_shot_noise.png]
"""
import argparse
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def occupation_from_counts(counts, physical_labels):
    """Same little-endian-reversal convention as plot_rtoe_occupation.py --
    duplicated rather than imported so this script has no dependency on
    that one; kept in sync by the shared docstring note in both files."""
    n = len(physical_labels)
    total = sum(counts.values())
    ones = [0] * n
    for bits, c in counts.items():
        reversed_bits = bits[::-1]
        for i in range(n):
            if reversed_bits[i] == "1":
                ones[i] += c
    return np.array([o / total for o in ones])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", help="A single circuit_{mode}_<timestamp>.json file from relay_server.py.")
    parser.add_argument("--mitigated", action="store_true",
                         help="Bootstrap mitigated_counts instead of raw_counts.")
    parser.add_argument("--n-trials", type=int, default=300, dest="n_trials",
                         help="Bootstrap trials per sample size (default: 300).")
    parser.add_argument("--n-points", type=int, default=10, dest="n_points",
                         help="Number of log-spaced sample sizes to check (default: 10).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="figures/rtoe_shot_noise.png")
    args = parser.parse_args()

    with open(args.file) as f:
        payload = json.load(f)

    physical_labels = payload["physical_labels"]
    counts = payload["mitigated_counts"] if args.mitigated else payload["raw_counts"]
    total_shots = sum(counts.values())
    if total_shots < 20:
        raise SystemExit(f"only {total_shots} total shots in this file -- too few for a "
                          f"meaningful bootstrap (need enough headroom below total_shots "
                          f"for the sample-size range to be informative).")

    bitstrings = list(counts.keys())
    weights = np.array([counts[b] for b in bitstrings], dtype=float)
    weights /= weights.sum()

    p_full = occupation_from_counts(counts, physical_labels)  # best available per-qubit estimate

    sample_sizes = np.unique(np.geomspace(4, total_shots, args.n_points).astype(int))

    rng = np.random.default_rng(args.seed)
    empirical_std_by_n = []
    for n_samples in sample_sizes:
        per_trial_occ = np.empty((args.n_trials, len(physical_labels)))
        for t in range(args.n_trials):
            draw = rng.choice(len(bitstrings), size=n_samples, p=weights)
            drawn_counts: dict[str, int] = {}
            for idx in draw:
                b = bitstrings[idx]
                drawn_counts[b] = drawn_counts.get(b, 0) + 1
            per_trial_occ[t] = occupation_from_counts(drawn_counts, physical_labels)
        empirical_std_by_n.append(per_trial_occ.std(axis=0).mean())  # mean over qubits

    empirical_std_by_n = np.array(empirical_std_by_n)
    theoretical_std_by_n = np.array([
        np.mean(np.sqrt(p_full * (1 - p_full) / n)) for n in sample_sizes
    ])

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.loglog(sample_sizes, empirical_std_by_n, "o-", color="royalblue", label="bootstrap (empirical)")
    ax.loglog(sample_sizes, theoretical_std_by_n, "--", color="black", label=r"theoretical $\sqrt{p(1-p)/N}$")
    ax.set_xlabel("Shots (N)")
    ax.set_ylabel("Mean per-qubit occupation std, averaged over 52 qubits")
    which = "mitigated" if args.mitigated else "raw"
    ax.set_title(f"Shot-noise scaling check ({which} counts, {total_shots} total shots)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
