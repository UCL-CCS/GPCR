"""Plots CI-subspace growth (n_configs vs. iteration) for one or more RtoE
runs -- how fast each variant/mode's adaptive expansion adds new
configurations per iteration, independent of the energy comparison
plot_rtoe_energetics.py does. A variant/mode that plateaus early (small
deltas between iterations) is converging its search faster than one still
growing rapidly at the last iteration, regardless of which one currently
has the lower energy.

Usage: python plot_rtoe_config_growth.py <result1.json> <result2.json> ... [--out rtoe_config_growth.png]
Example: python plot_rtoe_config_growth.py results_rtoe/rtoe_*_raw_*.json --out rtoe_config_growth_raw.png
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def load_run(path):
    with open(path) as f:
        payload = json.load(f)
    if "trace" not in payload:
        raise ValueError(f"{path} has no 'trace' field -- not a qsci run result")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", help="Result JSON files, one per variant/mode.")
    parser.add_argument("--out", default="figures/rtoe_config_growth.png")
    args = parser.parse_args()

    runs = [load_run(p) for p in args.files]

    fig, ax = plt.subplots(figsize=(7, 5))
    for run in runs:
        iters = [pt["iter"] for pt in run["trace"]]
        n_configs = [pt["n_configs"] for pt in run["trace"]]
        label = f"{run.get('variant', '?')} / {run.get('mode', '?')}"
        ax.plot(iters, n_configs, marker="o", label=label)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Number of configurations")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
