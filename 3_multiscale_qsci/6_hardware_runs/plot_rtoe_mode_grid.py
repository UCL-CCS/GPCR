"""Consolidates all four RtoE variants' mode-comparison plots (see
plot_convergence.py) into one 2x2 grid figure -- one subplot per variant,
each showing |error| vs n_configs for every mode that variant has a result
for. Colors are fixed per mode (not matplotlib's default per-axes cycle) so
the same mode is the same color across all four subplots, and a single
shared legend (rather than one per subplot) lists every mode actually
present anywhere in the input files.

Reads variant/mode from each JSON's own fields (not filenames), same as
plot_convergence.py, so it's agnostic to what --label was used at run time.

Usage: python plot_rtoe_mode_grid.py <result1.json> <result2.json> ... [--out rtoe_mode_grid.png]
Example: python plot_rtoe_mode_grid.py results_rtoe/rtoe_*.json --out rtoe_mode_grid.png
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

CHEMICAL_ACCURACY_HA = 0.0016
VARIANT_ORDER = ["R_free", "T1_restr", "TH_restr", "E_free"]
MODE_COLORS = {
    "raw": "tab:blue",
    "twirl": "tab:green",
    "rem_occ": "tab:orange",
    "twirl_rem_occ": "tab:red",
}


def load_run(path):
    with open(path) as f:
        payload = json.load(f)
    if "trace" not in payload:
        raise ValueError(f"{path} has no 'trace' field -- not a qsci run result (calibration snapshot?)")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", help="Result JSON files across variants/modes.")
    parser.add_argument("--out", default="figures/rtoe_mode_grid.png")
    args = parser.parse_args()

    runs = [load_run(p) for p in args.files]

    variants = [v for v in VARIANT_ORDER if any(r.get("variant") == v for r in runs)]
    variants += sorted({r.get("variant", "?") for r in runs} - set(variants))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=False, sharey=True)
    axes = axes.flatten()

    modes_seen = set()
    for ax, variant in zip(axes, variants):
        variant_runs = [r for r in runs if r.get("variant") == variant]
        for run in sorted(variant_runs, key=lambda r: r.get("mode", "?")):
            mode = run.get("mode", "?")
            modes_seen.add(mode)
            n_configs = [pt["n_configs"] for pt in run["trace"]]
            errs = [pt["abs_error_ha"] for pt in run["trace"]]
            ax.plot(n_configs, errs, marker="o", color=MODE_COLORS.get(mode, "gray"), label=mode)
        ax.set_title(variant)
        ax.set_yscale("log")
        ax.set_xlabel("Number of configurations")
        ax.fill_between(ax.get_xlim(), 0, CHEMICAL_ACCURACY_HA, color="gray", alpha=0.2)
    axes[0].set_ylabel("Error [Ha]")
    axes[2].set_ylabel("Error [Ha]")

    for ax in axes[len(variants):]:
        ax.axis("off")

    handles = [plt.Line2D([0], [0], color=MODE_COLORS.get(m, "gray"), marker="o", label=m)
               for m in sorted(modes_seen)]
    handles.append(plt.Line2D([0], [0], color="gray", alpha=0.2, lw=8, label="Chemical accuracy"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.02))

    fig.tight_layout()
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
