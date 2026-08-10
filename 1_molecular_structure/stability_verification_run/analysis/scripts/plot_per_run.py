#!/usr/bin/env python3
"""
plot_per_run.py — Generate all plots for a single MD run.

Usage:
    python plot_per_run.py --run-dir run_1/ --output-dir run_1/plots/
"""

import argparse
import os
import glob
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_xvg(path):
    if not os.path.isfile(path):
        return None
    return np.loadtxt(path, comments=["@", "#"])


def plot_overview(run_dir, output_dir):
    panels = [
        ("basic/rmsd.xvg", "RMSD (nm)", "RMSD"),
        ("nh_distance/nh_dist.xvg", "N-H distance (nm)", "ND1–HG1 Distance"),
        ("basic/energy.xvg", "Potential (kJ/mol)", "Potential Energy"),
        ("basic/temperature.xvg", "Temperature (K)", "Temperature"),
        ("basic/pressure.xvg", "Pressure (bar)", "Pressure"),
    ]

    available = []
    for relpath, ylabel, title in panels:
        data = load_xvg(os.path.join(run_dir, relpath))
        if data is not None:
            available.append((data, ylabel, title))

    if not available:
        print("  No data found for overview plot")
        return

    fig, axs = plt.subplots(
        len(available), 1, figsize=(10, 2.5 * len(available)), sharex=True
    )
    if len(available) == 1:
        axs = [axs]

    for ax, (data, ylabel, title) in zip(axs, available):
        t_ns = data[:, 0] / 1000.0
        ax.plot(t_ns, data[:, 1], lw=0.5, alpha=0.8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10, loc="left")
        ax.tick_params(labelsize=8)

    axs[-1].set_xlabel("Time (ns)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "overview.png"), dpi=150)
    plt.close()
    print("  Saved: overview.png")


def plot_nh_distance(run_dir, output_dir):
    nh = load_xvg(os.path.join(run_dir, "nh_distance/nh_dist.xvg"))
    if nh is None:
        return

    t_ns = nh[:, 0] / 1000.0
    dist_A = nh[:, 1] * 10.0
    imin = dist_A.argmin()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t_ns, dist_A, lw=0.5, alpha=0.8, label="ND1–HG1")
    ax.scatter(
        t_ns[imin],
        dist_A[imin],
        color="red",
        zorder=5,
        s=40,
        label=f"Min: {dist_A[imin]:.2f} Å at {t_ns[imin]:.1f} ns",
    )
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("N–H distance (Å)")
    ax.set_title("ND1–HG1 Distance")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "nh_distance.png"), dpi=150)
    plt.close()
    print("  Saved: nh_distance.png")


def plot_water_rdf(run_dir, output_dir):
    wn_dir = os.path.join(run_dir, "water_network")
    rdf_files = sorted(glob.glob(os.path.join(wn_dir, "rdf_*.xvg")))
    if not rdf_files:
        return

    n = len(rdf_files)
    fig, axs = plt.subplots(n, 2, figsize=(10, 2.5 * n))
    if n == 1:
        axs = axs.reshape(1, -1)

    for i, rdf_f in enumerate(rdf_files):
        name = os.path.basename(rdf_f).replace("rdf_", "").replace(".xvg", "")
        rdf = load_xvg(rdf_f)
        cn = load_xvg(os.path.join(wn_dir, f"cn_{name}.xvg"))

        if rdf is not None:
            axs[i, 0].plot(rdf[:, 0] * 10, rdf[:, 1], lw=1)
            axs[i, 0].set_ylabel(f"g(r) — {name}", fontsize=8)
            axs[i, 0].axvline(3.5, color="gray", ls="--", lw=0.5)
        if cn is not None:
            axs[i, 1].plot(cn[:, 0] * 10, cn[:, 1], lw=1, color="C1")
            axs[i, 1].set_ylabel(f"CN — {name}", fontsize=8)
            axs[i, 1].axvline(3.5, color="gray", ls="--", lw=0.5)
            idx35 = np.searchsorted(cn[:, 0], 0.35)
            if idx35 < len(cn):
                axs[i, 1].scatter(3.5, cn[idx35, 1], color="red", s=20, zorder=5)
                axs[i, 1].annotate(
                    f"{cn[idx35, 1]:.2f}",
                    (3.5, cn[idx35, 1]),
                    fontsize=7,
                    xytext=(5, 5),
                    textcoords="offset points",
                )

    axs[-1, 0].set_xlabel("r (Å)")
    axs[-1, 1].set_xlabel("r (Å)")
    plt.suptitle("Water RDF & Coordination Number — GPS Atoms", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "water_rdf.png"), dpi=150)
    plt.close()
    print("  Saved: water_rdf.png")


def plot_water_bridges(run_dir, output_dir):
    wn_dir = os.path.join(run_dir, "water_network")
    bridge_files = sorted(glob.glob(os.path.join(wn_dir, "bridge_count_*.xvg")))
    if not bridge_files:
        return

    fig, ax = plt.subplots(figsize=(10, 4))
    for bf in bridge_files:
        name = os.path.basename(bf).replace("bridge_count_", "").replace(".xvg", "")
        data = load_xvg(bf)
        if data is not None:
            t_ns = data[:, 0] / 1000.0
            occ = (data[:, 1] > 0).mean() * 100
            ax.plot(t_ns, data[:, 1], lw=0.8, label=f"{name} ({occ:.0f}%)", alpha=0.8)

    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("# bridging waters")
    ax.set_title("Water Bridge Persistence (GPS ↔ water ↔ candidate)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "water_bridges.png"), dpi=150)
    plt.close()
    print("  Saved: water_bridges.png")


def plot_water_coordination(run_dir, output_dir):
    wn_dir = os.path.join(run_dir, "water_network")
    nc_files = sorted(glob.glob(os.path.join(wn_dir, "ncontacts_water_*.xvg")))
    if not nc_files:
        return

    fig, ax = plt.subplots(figsize=(10, 4))
    for nf in nc_files:
        name = os.path.basename(nf).replace("ncontacts_water_", "").replace(".xvg", "")
        data = load_xvg(nf)
        if data is not None:
            t_ns = data[:, 0] / 1000.0
            avg = data[:, 1].mean()
            ax.plot(
                t_ns, data[:, 1], lw=0.5, alpha=0.7, label=f"{name} (avg={avg:.2f})"
            )

    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("# waters within 3.5 Å")
    ax.set_title("Water Coordination — GPS Atoms")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "water_coordination_timeseries.png"), dpi=150)
    plt.close()
    print("  Saved: water_coordination_timeseries.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Generating per-run plots: {args.run_dir}")

    plot_overview(args.run_dir, args.output_dir)
    plot_nh_distance(args.run_dir, args.output_dir)
    plot_water_rdf(args.run_dir, args.output_dir)
    plot_water_bridges(args.run_dir, args.output_dir)
    plot_water_coordination(args.run_dir, args.output_dir)


if __name__ == "__main__":
    main()
