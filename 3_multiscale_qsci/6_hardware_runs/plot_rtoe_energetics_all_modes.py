"""Consolidates plot_rtoe_energetics.py's per-mode reaction-coordinate
diagrams into one figure: HF and extrapolated-HCI reference plotted once,
with every error-reduction mode's QSCI series overlaid on top (instead of
one figure per --mode) -- so raw/twirl/rem_occ/twirl_rem_occ can be
compared directly against each other and against the reference on a single
reaction coordinate.

Same relative-to-R_free, kcal/mol convention as plot_rtoe_energetics.py.
HF/reference values are per-variant constants (don't depend on mode), so
they're read from whichever mode's file for that variant loads first.

Works with a partial mode/variant set, same as plot_rtoe_energetics.py --
reports what's missing rather than requiring everything.

Usage: python plot_rtoe_energetics_all_modes.py [--results-dir results_rtoe] [--modes raw,twirl,rem_occ,twirl_rem_occ] [--out rtoe_reaction_energetics_all_modes.png]
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

HARTREE_TO_KCAL = 627.509474  # matches notebooks/3-extrapolated-hci.ipynb cell 14's conversion factor

VARIANT_ORDER = ["R_free", "T1_restr", "TH_restr", "E_free"]
VARIANT_LABELS = {"R_free": "R", "T1_restr": "T1", "TH_restr": "TH", "E_free": "E"}
MODE_COLORS = {
    "raw": "tab:blue",
    "twirl": "tab:green",
    "rem_occ": "tab:orange",
    "twirl_rem_occ": "tab:red",
}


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results_rtoe")
    parser.add_argument("--label", default="rtoe",
                         help="--label used when the runs were made (default: rtoe, "
                              "run_rtoe_relay_beast.py's own default).")
    parser.add_argument("--modes", default="raw,twirl,rem_occ,twirl_rem_occ",
                         help="Comma-separated modes to overlay (default: all four).")
    parser.add_argument("--out", default="figures/rtoe_reaction_energetics_all_modes.png")
    args = parser.parse_args()
    modes = args.modes.split(",")

    # results[mode][variant] = payload
    results = {mode: {} for mode in modes}
    missing = []
    for mode in modes:
        for variant in VARIANT_ORDER:
            payload = load_latest_result(args.results_dir, args.label, variant, mode)
            if payload is None:
                missing.append(f"{variant}/{mode}")
            else:
                results[mode][variant] = payload

    if missing:
        print(f"Missing: {missing} -- plotting whatever's available.")

    any_variant_payloads = {v: p for mode_results in results.values() for v, p in mode_results.items()}
    if not any_variant_payloads:
        raise SystemExit("No results found at all -- nothing to plot.")

    present_variants = [v for v in VARIANT_ORDER if v in any_variant_payloads]
    zero_variant = "R_free" if "R_free" in present_variants else present_variants[0]
    xlabels = [VARIANT_LABELS[v] for v in present_variants]

    # HF/reference are mode-independent -- one payload per variant is enough,
    # whichever mode happened to have it.
    ref_payload = any_variant_payloads
    zero_ref = ref_payload[zero_variant].get("reference_energy")
    zero_hf = ref_payload[zero_variant].get("e_hf")
    ref_rel = {v: (p["reference_energy"] - zero_ref) * HARTREE_TO_KCAL
               for v, p in ref_payload.items() if p.get("reference_energy") is not None} if zero_ref is not None else {}
    hf_rel = {v: (p["e_hf"] - zero_hf) * HARTREE_TO_KCAL
              for v, p in ref_payload.items() if p.get("e_hf") is not None} if zero_hf is not None else {}

    fig, ax = plt.subplots(figsize=(8.5, 6))

    for label, series, color, marker, style in [
        ("HF (in DFT embedding)", hf_rel, "darkslategrey", "o", "--"),
        ("Extrapolated HCI reference", ref_rel, "maroon", "D", "--"),
    ]:
        xs = [i for i, v in enumerate(present_variants) if v in series]
        ys = [series[v] for v in present_variants if v in series]
        if xs:
            ax.plot(xs, ys, marker=marker, color=color, label=label, linewidth=2,
                    markersize=8, linestyle=style)

    zero_qsci_by_mode = {}
    for mode in modes:
        mode_results = results[mode]
        if zero_variant not in mode_results:
            continue
        zero_qsci_by_mode[mode] = mode_results[zero_variant]["trace"][-1]["energy"]

    for mode in modes:
        mode_results = results[mode]
        if mode not in zero_qsci_by_mode:
            continue
        zero_qsci = zero_qsci_by_mode[mode]
        qsci_rel = {v: (p["trace"][-1]["energy"] - zero_qsci) * HARTREE_TO_KCAL
                    for v, p in mode_results.items()}
        xs = [i for i, v in enumerate(present_variants) if v in qsci_rel]
        ys = [qsci_rel[v] for v in present_variants if v in qsci_rel]
        if not xs:
            continue
        ax.plot(xs, ys, marker="s", color=MODE_COLORS.get(mode, "gray"),
                label=f"QSCI ({mode})", linewidth=2, markersize=7)

    ax.set_xticks(range(len(present_variants)))
    ax.set_xticklabels(xlabels)
    ax.set_ylabel(f"Energy relative to {VARIANT_LABELS[zero_variant]} [kcal/mol]")
    ax.set_title("RtoE reaction-coordinate energetics -- all modes")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
