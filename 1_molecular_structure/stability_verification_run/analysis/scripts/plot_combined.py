#!/usr/bin/env python3
"""
plot_combined.py — Overlay plots from multiple MD runs.

Usage:
    python plot_combined.py \
        --run-dirs run_1/ run_2/ run_3/ \
        --run-labels run_1 run_2 run_3 \
        --output-dir combined_analysis/plots/
"""

import argparse
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_xvg(path):
    if not os.path.isfile(path):
        return None
    return np.loadtxt(path, comments=["@", "#"])


COLORS = ["C0", "C1", "C2", "C3", "C4"]


def plot_combined_overview(run_dirs, labels, output_dir):
    datasets = [
        ("basic/rmsd.xvg", "RMSD (nm)"),
        ("nh_distance/nh_dist.xvg", "N-H distance (nm)"),
        ("basic/energy.xvg", "Potential (kJ/mol)"),
        ("basic/temperature.xvg", "Temperature (K)"),
        ("basic/pressure.xvg", "Pressure (bar)"),
    ]

    fig, axs = plt.subplots(
        len(datasets), 1, figsize=(12, 3 * len(datasets)), sharex=False
    )
    for ax_idx, (relpath, ylabel) in enumerate(datasets):
        for i, (rd, label) in enumerate(zip(run_dirs, labels)):
            data = load_xvg(os.path.join(rd, relpath))
            if data is not None:
                t_ns = data[:, 0] / 1000.0
                axs[ax_idx].plot(
                    t_ns,
                    data[:, 1],
                    lw=0.4,
                    alpha=0.7,
                    color=COLORS[i % len(COLORS)],
                    label=label,
                )
        axs[ax_idx].set_ylabel(ylabel, fontsize=9)
        axs[ax_idx].legend(fontsize=7, loc="upper right")

    axs[-1].set_xlabel("Time (ns)")
    plt.suptitle("Combined MD Analysis", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "combined_overview.png"), dpi=150)
    plt.close()
    print("  Saved: combined_overview.png")


def plot_combined_nh(run_dirs, labels, output_dir):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [3, 1]}
    )
    for i, (rd, label) in enumerate(zip(run_dirs, labels)):
        data = load_xvg(os.path.join(rd, "nh_distance/nh_dist.xvg"))
        if data is not None:
            t_ns = data[:, 0] / 1000.0
            dist_A = data[:, 1] * 10.0
            imin = dist_A.argmin()
            ax1.plot(
                t_ns,
                dist_A,
                lw=0.4,
                alpha=0.7,
                color=COLORS[i % len(COLORS)],
                label=f"{label} (min={dist_A[imin]:.2f} Å)",
            )
            ax1.scatter(
                t_ns[imin],
                dist_A[imin],
                color=COLORS[i % len(COLORS)],
                s=40,
                zorder=5,
                edgecolors="black",
                linewidth=0.5,
            )
            ax2.hist(
                dist_A,
                bins=50,
                alpha=0.5,
                color=COLORS[i % len(COLORS)],
                orientation="horizontal",
                label=label,
                density=True,
            )

    ax1.set_xlabel("Time (ns)")
    ax1.set_ylabel("ND1–HG1 distance (Å)")
    ax1.legend(fontsize=8)
    ax2.set_xlabel("Density")
    ax2.set_ylabel("Distance (Å)")
    ax2.legend(fontsize=7)
    plt.suptitle("ND1–HG1 Distance — All Runs", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "combined_nh_distance.png"), dpi=150)
    plt.close()
    print("  Saved: combined_nh_distance.png")


def plot_combined_water_cn(run_dirs, labels, output_dir):
    gps_atoms = ["Leu_O", "Leu_N", "Thr_OG1", "His_ND1"]
    fig, axs = plt.subplots(1, len(gps_atoms), figsize=(4 * len(gps_atoms), 4))

    for j, ga in enumerate(gps_atoms):
        for i, (rd, label) in enumerate(zip(run_dirs, labels)):
            cn = load_xvg(os.path.join(rd, f"water_network/cn_{ga}.xvg"))
            if cn is not None:
                axs[j].plot(
                    cn[:, 0] * 10,
                    cn[:, 1],
                    lw=1,
                    color=COLORS[i % len(COLORS)],
                    label=label,
                )
        axs[j].axvline(3.5, color="gray", ls="--", lw=0.5)
        axs[j].set_xlabel("r (Å)")
        axs[j].set_ylabel("Coordination Number")
        axs[j].set_title(ga, fontsize=10)
        axs[j].legend(fontsize=7)

    plt.suptitle("Water Coordination Numbers — GPS Atoms", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "combined_water_cn.png"), dpi=150)
    plt.close()
    print("  Saved: combined_water_cn.png")


def plot_combined_bridges(run_dirs, labels, output_dir):
    # NOTE: hardcoded — keep in sync with CANDIDATES in water_network_analysis.sh
    candidates = ["ALA364", "VAL322", "TYR384", "CYM366", "CYM379"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(candidates))
    width = 0.8 / max(len(run_dirs), 1)

    for i, (rd, label) in enumerate(zip(run_dirs, labels)):
        occs = []
        for cand in candidates:
            bf = os.path.join(rd, f"water_network/bridge_count_{cand}.xvg")
            data = load_xvg(bf)
            occ = (data[:, 1] > 0).mean() * 100 if data is not None else 0
            occs.append(occ)
        ax.bar(
            x + i * width,
            occs,
            width,
            label=label,
            color=COLORS[i % len(COLORS)],
            alpha=0.8,
        )

    ax.set_xticks(x + width * (len(run_dirs) - 1) / 2)
    ax.set_xticklabels(candidates, fontsize=9)
    ax.set_ylabel("Bridge Occupancy (%)")
    ax.set_title("Water Bridge Persistence — GPS ↔ water ↔ candidate")
    ax.legend(fontsize=8)
    ax.axhline(20, color="green", ls="--", lw=0.8, alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "combined_bridge_occupancy.png"), dpi=150)
    plt.close()
    print("  Saved: combined_bridge_occupancy.png")


def write_summary(run_dirs, labels, output_dir):
    gps_atoms = ["Leu_O", "Leu_N", "Thr_OG1", "His_ND1"]
    # NOTE: hardcoded — keep in sync with CANDIDATES in water_network_analysis.sh
    candidates = ["ALA364", "VAL322", "TYR384", "CYM366", "CYM379"]

    path = os.path.join(output_dir, "combined_summary.txt")
    with open(path, "w") as f:
        f.write("Combined MD Analysis Summary\n")
        f.write("=" * 50 + "\n")

        for rd, label in zip(run_dirs, labels):
            f.write(f"\n--- {label} ---\n")

            nh = load_xvg(os.path.join(rd, "nh_distance/nh_dist.xvg"))
            if nh is not None:
                dist_A = nh[:, 1] * 10.0
                f.write(
                    f"  NH: min={dist_A.min():.2f} Å  "
                    f"mean={dist_A.mean():.2f} Å  "
                    f"std={dist_A.std():.2f} Å  "
                    f"at t={nh[dist_A.argmin(), 0]:.0f} ps\n"
                )

            for ga in gps_atoms:
                cn = load_xvg(os.path.join(rd, f"water_network/cn_{ga}.xvg"))
                if cn is not None:
                    idx = np.searchsorted(cn[:, 0], 0.35)
                    if idx < len(cn):
                        f.write(f"  CN({ga}, 3.5A) = {cn[idx, 1]:.2f}\n")

            for cand in candidates:
                bf = os.path.join(rd, f"water_network/bridge_count_{cand}.xvg")
                data = load_xvg(bf)
                if data is not None:
                    occ = (data[:, 1] > 0).mean() * 100
                    f.write(f"  Bridge({cand}) = {occ:.1f}%\n")

    print("  Saved: combined_summary.txt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--run-labels", nargs="+")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    labels = args.run_labels or [f"run_{i + 1}" for i in range(len(args.run_dirs))]
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Generating combined plots for {len(args.run_dirs)} runs")

    plot_combined_overview(args.run_dirs, labels, args.output_dir)
    plot_combined_nh(args.run_dirs, labels, args.output_dir)
    plot_combined_water_cn(args.run_dirs, labels, args.output_dir)
    plot_combined_bridges(args.run_dirs, labels, args.output_dir)
    write_summary(args.run_dirs, labels, args.output_dir)


if __name__ == "__main__":
    main()
