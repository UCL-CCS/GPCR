"""Reaction-coordinate energy diagram for the RtoE system: plots each
variant's best-so-far QSCI energy (from real hardware) alongside its
extrapolated-HCI reference and HF upper bound, all relative to R_free, in
kcal/mol -- the same convention notebooks/3-extrapolated-hci.ipynb uses for
its own classical-method comparison (Seufert experimental, DFT-in-DFT-in-MD,
RHF-in-DFT-in-MD, HCI at two fidelities), so this is directly comparable
against that plot rather than a standalone figure.

Works with a partial set of results (e.g. while other variants are still
running on BEAST) -- reports which variants are missing rather than
requiring all four before producing anything, so it's safe to run early and
re-run as more results land.

Best-energy-so-far vs different CI subspace sizes across variants: each
QSCI point is that variant's OWN final (most-converged) trace energy,
whatever n_configs it happened to reach -- not matched across variants to a
common n_configs. That's a real caveat for how directly comparable the QSCI
series is variant-to-variant (a variant that only reached 900 configs is a
shallower search than one that reached 5000), so each point is annotated
with its own n_configs directly on the plot rather than left invisible.

Assumes the default --label "rtoe" from run_rtoe_relay_beast.py (matches
result files named rtoe_{variant}_{mode}_<timestamp>.json) -- pass --label
if a run used something else.

Usage: python plot_rtoe_energetics.py [--results-dir results] [--mode raw] [--out rtoe_reaction_energetics.png]
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

HARTREE_TO_KCAL = 627.509474  # matches notebooks/3-extrapolated-hci.ipynb cell 14's conversion factor

# Order and short labels match notebooks/3-extrapolated-hci.ipynb's own
# convention (labels = ["R", "T1", "TH", "E"]) so results here are directly
# comparable to that notebook's reaction-coordinate diagram.
VARIANT_ORDER = ["R_free", "T1_restr", "TH_restr", "E_free"]
VARIANT_LABELS = {"R_free": "R", "T1_restr": "T1", "TH_restr": "TH", "E_free": "E"}


def load_latest_result(results_dir, label, variant, mode):
    # Anchored on a digit right after mode (timestamp start) so mode="twirl"
    # can't glob-match "twirl_rem_occ"'s result files -- underscore isn't a
    # glob word boundary, so the old "_*.json" pattern silently picked up
    # twirl_rem_occ's file (sorts last) and mislabeled it as "twirl".
    pattern = os.path.join(results_dir, f"{label}_{variant}_{mode}_[0-9]*.json")
    matches = sorted(glob.glob(pattern))
    if not matches:
        return None
    with open(matches[-1]) as f:
        return json.load(f)


def relative_series(results, zero_variant, key):
    """{variant: (payload[key] - results[zero_variant][key]) * HARTREE_TO_KCAL},
    skipping any variant where key is missing/None (e.g. reference_energy
    for a system with no REFERENCE_ENERGIES entry)."""
    zero = results[zero_variant].get(key)
    if zero is None:
        return {}
    return {
        v: (payload[key] - zero) * HARTREE_TO_KCAL
        for v, payload in results.items()
        if payload.get(key) is not None
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results_rtoe")
    parser.add_argument("--label", default="rtoe",
                         help="--label used when the runs were made (default: rtoe, "
                              "run_rtoe_relay_beast.py's own default).")
    parser.add_argument("--mode", default="raw",
                         help="Which mode's results to use (default: raw). Only one mode "
                              "at a time -- rerun with a different --mode/--out to compare "
                              "modes on separate figures.")
    parser.add_argument("--out", default="figures/rtoe_reaction_energetics.png")
    args = parser.parse_args()

    results = {}
    missing = []
    for variant in VARIANT_ORDER:
        payload = load_latest_result(args.results_dir, args.label, variant, args.mode)
        if payload is None:
            missing.append(variant)
        else:
            results[variant] = payload

    if missing:
        print(f"Missing results for: {missing} (mode={args.mode}) -- plotting the "
              f"{len(results)} variant(s) available so far.")
    if not results:
        raise SystemExit("No results found at all -- nothing to plot.")

    # Relative to R_free if available, else whichever variant happens to be
    # present first -- an arbitrary but consistent zero point either way.
    zero_variant = "R_free" if "R_free" in results else next(iter(results))

    qsci_energy = lambda p: p["trace"][-1]["energy"]
    qsci_n_configs = lambda p: p["trace"][-1]["n_configs"]

    zero_qsci = qsci_energy(results[zero_variant])
    qsci_rel = {v: (qsci_energy(p) - zero_qsci) * HARTREE_TO_KCAL for v, p in results.items()}
    ref_rel = relative_series(results, zero_variant, "reference_energy")
    hf_rel = relative_series(results, zero_variant, "e_hf")

    present_variants = [v for v in VARIANT_ORDER if v in results]
    xlabels = [VARIANT_LABELS[v] for v in present_variants]

    fig, ax = plt.subplots(figsize=(7, 5))

    for label, series, color, marker in [
        ("HF (in DFT embedding)", hf_rel, "darkslategrey", "o"),
        ("Extrapolated HCI reference", ref_rel, "maroon", "D"),
        (f"QSCI (real hardware, {args.mode})", qsci_rel, "royalblue", "s"),
    ]:
        xs = [i for i, v in enumerate(present_variants) if v in series]
        ys = [series[v] for v in present_variants if v in series]
        if not xs:
            continue
        ax.plot(xs, ys, marker=marker, color=color, label=label, linewidth=2, markersize=8)

    for i, v in enumerate(present_variants):
        n = qsci_n_configs(results[v])
        ax.annotate(f"n={n}", (i, qsci_rel[v]), textcoords="offset points",
                    xytext=(8, -4), fontsize=8, color="royalblue")

    ax.set_xticks(range(len(present_variants)))
    ax.set_xticklabels(xlabels)
    ax.set_ylabel(f"Energy relative to {VARIANT_LABELS[zero_variant]} [kcal/mol]")
    ax.set_title("RtoE reaction-coordinate energetics")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
