"""Plots |energy - FCI| vs. CI subspace size (n_configs) for one or more
IterativeQSCI real-hardware runs, in the same style as
GPCR-main/notebooks/6-iterative-qsci-usage.ipynb's own convergence plot
(log-scale error, shaded chemical-accuracy band) -- so raw/twirl/rem/
twirl_rem runs of the same molecule can be compared on one figure. Also
handles multiple VARIANTS of the same system (e.g. RtoE's four structures) --
see --energy below -- since error-vs-reference isn't the only axis worth
comparing runs on.

Reads the run's "mode"/"variant"/"trace" directly from each JSON file rather
than parsing filenames, so it works regardless of what --label was used when
the run was made. Legend labels are "{variant}/{mode}" (falling back to "?"
for whichever field is missing) so comparing runs that differ by variant,
by mode, or both, is always unambiguous -- comparing 4 variants that all
share mode="raw" used to show "raw" four times with no way to tell the
lines apart.

Meant to run locally after scp'ing results down from BEAST -- no
cudaq/qscilib/pyscf needed, only matplotlib.

Usage: python plot_convergence.py <result1.json> <result2.json> ... [--energy] [--out convergence.png]
Example (error vs reference, several modes of one variant):
  python plot_convergence.py results/n2_full_*.json --out n2_full_convergence.png
Example (raw energy vs CI size, several variants of one mode -- --energy):
  python plot_convergence.py results_rtoe/rtoe_*_raw_*.json --energy --out rtoe_energy_vs_configs.png
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

CHEMICAL_ACCURACY_HA = 0.0016


def load_run(path):
    with open(path) as f:
        payload = json.load(f)
    if "trace" not in payload:
        raise ValueError(f"{path} has no 'trace' field -- not a qsci run result (calibration snapshot?)")
    return payload


def run_label(run):
    return f"{run.get('variant', '?')}/{run.get('mode', '?')}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", help="Result JSON files, one per mode/variant to compare.")
    parser.add_argument("--energy", action="store_true",
                         help="Plot raw energy vs. n_configs instead of |error| vs. n_configs. Useful "
                              "for comparing DIFFERENT variants/systems (whose absolute energies aren't "
                              "meant to line up the way error-vs-a-shared-reference would), since raw "
                              "energy has no natural log scale (values are negative) and the chemical-"
                              "accuracy band only means something in error units -- both are dropped "
                              "in this mode.")
    parser.add_argument("--out", default="figures/convergence.png")
    args = parser.parse_args()

    runs = [load_run(p) for p in args.files]

    fig, ax = plt.subplots()
    for run in runs:
        n_configs = [pt["n_configs"] for pt in run["trace"]]
        if args.energy:
            ys = [pt["energy"] for pt in run["trace"]]
        else:
            ys = [pt["abs_error_ha"] for pt in run["trace"]]
        ax.plot(n_configs, ys, marker="o", label=run_label(run))

    ax.set_xlabel("Number of configurations")
    if args.energy:
        ax.set_ylabel("Energy [Ha]")
    else:
        ax.set_ylabel("Error [Ha]")
        ax.set_yscale("log")
        ax.fill_between(
            ax.get_xlim(), 0, CHEMICAL_ACCURACY_HA, color="gray", alpha=0.2, label="Chemical accuracy"
        )
    ax.legend()

    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
