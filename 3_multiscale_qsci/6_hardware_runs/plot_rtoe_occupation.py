"""Plots per-qubit occupation probability (n_i = P(measured bit_i = 1), the
Jordan-Wigner occupation -- see gpcr_hardware_methods.tex's REM description)
raw vs error-corrected, for rem_occ/twirl_rem_occ circuit results. Shows
what readout error mitigation is actually doing at the qubit level, rather
than only its net effect on the final energy.

Reads relay_server.py's per-circuit save files (circuit_{mode}_<timestamp>.json
-- raw_counts, mitigated_counts, physical_labels), NOT the top-level
rtoe_{variant}_{mode}_<timestamp>.json summary files plot_rtoe_energetics.py
uses. Takes explicit file paths rather than trying to auto-detect which
circuit files belong to which run: relay_server.py doesn't tag these with a
variant name (only mode), so multiple variants sharing a mode would
otherwise need fragile timestamp-window inference. Find the right files
directly, e.g.:
  ls -t results_rtoe/circuit_rem_occ_*.json | head -4
(the run just made; sorted newest first) and pass them explicitly.

If multiple files are given, their counts are summed together (more total
shots -> a less noisy occupation estimate), which is only valid if they're
all from the SAME run (same physical qubits in the same physical_labels
order) -- this is checked, not assumed.

Usage: python plot_rtoe_occupation.py <circuit1.json> [<circuit2.json> ...] [--out rtoe_occupation.png]
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def load_circuit_result(path):
    with open(path) as f:
        payload = json.load(f)
    for key in ("raw_counts", "mitigated_counts", "physical_labels"):
        if key not in payload:
            raise ValueError(f"{path} has no '{key}' field -- not a relay_server.py "
                              f"circuit_{{mode}}_<timestamp>.json result")
    return payload


def occupation_from_counts(counts, physical_labels):
    """counts: {bitstring: n}, Qiskit's own little-endian format (rightmost
    char = clbit 0) -- reversed first so index i corresponds to
    physical_labels[i], matching relay_server.py's _real_counts_batch
    convention exactly, not assumed independently."""
    n = len(physical_labels)
    total = sum(counts.values())
    ones = [0] * n
    for bits, c in counts.items():
        reversed_bits = bits[::-1]
        for i in range(n):
            if reversed_bits[i] == "1":
                ones[i] += c
    return [o / total for o in ones]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", help="circuit_{mode}_<timestamp>.json file(s) from one run.")
    parser.add_argument("--out", default="figures/rtoe_occupation.png")
    args = parser.parse_args()

    payloads = [load_circuit_result(p) for p in args.files]

    physical_labels = payloads[0]["physical_labels"]
    mode = payloads[0].get("mode", "?")
    for p in payloads[1:]:
        if p["physical_labels"] != physical_labels:
            raise ValueError(
                "physical_labels differ across the given files -- they're not all from the "
                "same run, refusing to sum their counts together (would silently mix qubits)."
            )

    raw_summed: dict[str, int] = {}
    mit_summed: dict[str, int] = {}
    for p in payloads:
        for bits, c in p["raw_counts"].items():
            raw_summed[bits] = raw_summed.get(bits, 0) + c
        for bits, c in p["mitigated_counts"].items():
            mit_summed[bits] = mit_summed.get(bits, 0) + c

    raw_occ = occupation_from_counts(raw_summed, physical_labels)
    mit_occ = occupation_from_counts(mit_summed, physical_labels)

    n = len(physical_labels)
    x = list(range(n))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, height_ratios=[2, 1])

    ax1.plot(x, raw_occ, "o-", color="grey", label="raw", markersize=4, linewidth=1)
    ax1.plot(x, mit_occ, "s-", color="royalblue", label=f"mitigated ({mode})", markersize=4, linewidth=1)
    ax1.set_ylabel(r"Occupation $n_i = P(\mathrm{bit}_i=1)$")
    ax1.set_title(f"Per-qubit occupation, raw vs mitigated ({sum(p.get('shots', 0) for p in payloads)} total shots)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    diff = [m - r for m, r in zip(mit_occ, raw_occ)]
    ax2.bar(x, diff, color=["crimson" if d < 0 else "seagreen" for d in diff])
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("mitigated - raw")
    ax2.set_xlabel("Qubit index (physical_labels order)")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
