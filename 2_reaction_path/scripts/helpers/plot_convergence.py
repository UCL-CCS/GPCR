#!/usr/bin/env python3
"""
_04_plot_convergence.py — Plot energy + distance convergence for QM/MM reoptimizations.

6-panel layout (3x2):
  Row 1: GROMACS dE (kJ/mol)    |  CP2K dE (kcal/mol)
  Row 2: N-H distance (rc1)     |  C-O distance (rc2)
  Row 3: O-H distance           |  N-O distance

Usage:
    python _04_plot_convergence.py R/                         # single point
    python _04_plot_convergence.py R/ T1/ --labels R T1       # compare
    python _04_plot_convergence.py R/ --output convergence.png
"""

from __future__ import annotations
import argparse
import subprocess
import tempfile
import sys
from pathlib import Path
import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("ERROR: matplotlib required")
    sys.exit(1)

# ── Atom definitions (must match 03_pes_analysis_v8.sh) ──
DIST_ATOMS = {
    "N": {"resid": 381, "name": "ND1"},
    "H": {"resid": 383, "name": "HG1"},
    "O": {"resid": 383, "name": "OG1"},
    "C": {"resid": 382, "name": "C"},
}
DIST_PAIRS = [
    ("N", "H", "N-H (rc1, proton transfer)"),
    ("C", "O", "C-O (rc2, nucleophilic attack)"),
    ("O", "H", "O-H (hydroxyl bond)"),
    ("N", "O", "N-O (donor-acceptor)"),
]


def find_atom_index_gro(gro_file: Path, resid: int, name: str) -> int | None:
    with open(gro_file) as f:
        lines = f.readlines()
    for line in lines[2:]:
        if len(line) < 20:
            continue
        try:
            rn = int(line[0:5].strip())
            an = line[10:15].strip()
            anum = int(line[15:20].strip())
        except (ValueError, IndexError):
            continue
        if rn == resid and an == name:
            return anum
    return None


def get_atom_indices(gro_file: Path) -> dict[str, int] | None:
    indices = {}
    for label, spec in DIST_ATOMS.items():
        idx = find_atom_index_gro(gro_file, spec["resid"], spec["name"])
        if idx is None:
            return None
        indices[label] = idx
    return indices


def extract_distances_from_trr(
    point_dir: Path,
    atom_indices: dict[str, int],
    gmx_cmd: str = "gmx_mpi_d",
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """Extract distances from .trr via gmx traj -ox."""
    trr = point_dir / "reopt.trr"
    tpr = point_dir / "reopt.tpr"
    if not trr.exists() or trr.stat().st_size < 100 or not tpr.exists():
        return None

    idx_list = [atom_indices[k] for k in ["N", "H", "O", "C"]]
    ndx_path = tempfile.mktemp(suffix=".ndx")
    coords_path = tempfile.mktemp(suffix=".xvg")
    try:
        with open(ndx_path, "w") as f:
            f.write("[ dist_atoms ]\n")
            f.write(" ".join(str(i) for i in idx_list) + "\n")

        result = subprocess.run(
            [
                gmx_cmd,
                "traj",
                "-f",
                str(trr),
                "-s",
                str(tpr),
                "-n",
                ndx_path,
                "-ox",
                coords_path,
            ],
            input="0\n",
            capture_output=True,
            text=True,
            timeout=120,
        )

        if result.returncode != 0:
            print(f"    gmx traj failed: {result.stderr[-200:]}")
            return None

        times, all_coords = [], []
        with open(coords_path) as f:
            for line in f:
                if line.startswith(("#", "@")):
                    continue
                parts = line.split()
                if len(parts) < 13:
                    continue
                times.append(float(parts[0]))
                all_coords.append(
                    np.array([float(x) for x in parts[1:13]]).reshape(4, 3)
                )

        if not all_coords:
            return None

        times = np.array(times)
        coords = np.array(all_coords)  # (nframes, 4, 3) in nm
        atom_map = {"N": 0, "H": 1, "O": 2, "C": 3}

        dists = {}
        for a1, a2, pair_label in DIST_PAIRS:
            d = (
                np.linalg.norm(
                    coords[:, atom_map[a1]] - coords[:, atom_map[a2]], axis=1
                )
                * 10.0
            )
            dists[pair_label] = (times, d)
        return dists
    except Exception as e:
        print(f"    Distance extraction failed: {e}")
        return None
    finally:
        Path(ndx_path).unlink(missing_ok=True)
        Path(coords_path).unlink(missing_ok=True)


def get_distances_from_gro(
    gro_file: Path, atom_indices: dict[str, int]
) -> dict[str, float]:
    coords = {}
    with open(gro_file) as f:
        lines = f.readlines()
    for line in lines[2:]:
        if len(line) < 44:
            continue
        try:
            anum = int(line[15:20].strip())
            x = float(line[20:28]) * 10.0
            y = float(line[28:36]) * 10.0
            z = float(line[36:44]) * 10.0
        except (ValueError, IndexError):
            continue
        for label, idx in atom_indices.items():
            if anum == idx:
                coords[label] = np.array([x, y, z])
    if len(coords) != 4:
        return {}
    result = {}
    for a1, a2, pair_label in DIST_PAIRS:
        result[pair_label] = float(np.linalg.norm(coords[a1] - coords[a2]))
    return result


def extract_energy_from_edr(edr_file: Path, gmx_cmd: str = "gmx_mpi_d"):
    tmp_path = tempfile.mktemp(suffix=".xvg")
    try:
        result = subprocess.run(
            [gmx_cmd, "energy", "-f", str(edr_file), "-o", tmp_path],
            input="Potential\n",
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            raise RuntimeError(f"gmx energy failed:\n{result.stderr[-500:]}")
        steps, energies = [], []
        with open(tmp_path) as f:
            for line in f:
                if line.startswith(("#", "@")):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    steps.append(float(parts[0]))
                    energies.append(float(parts[1]))
        return np.array(steps), np.array(energies)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def extract_cp2k_energies(point_dir: Path):
    for name in ["reopt_cp2k.out", "pes_cp2k.out"]:
        f = point_dir / name
        if f.exists():
            energies = []
            for line in f.read_text().splitlines():
                if "Total FORCE_EVAL ( QMMM )" in line:
                    try:
                        energies.append(float(line.split()[-1]))
                    except (ValueError, IndexError):
                        pass
            if energies:
                return list(range(len(energies))), energies
    return [], []


def plot_convergence(point_dirs, labels, output_file, gmx_cmd="gmx_mpi_d"):
    n = len(point_dirs)
    colors = plt.cm.tab10(np.linspace(0, 1, max(n, 3)))
    fig, axes = plt.subplots(3, 2, figsize=(14, 13))

    ax_gro, ax_cp2k = axes[0, 0], axes[0, 1]
    dist_axes = {
        DIST_PAIRS[0][2]: axes[1, 0],
        DIST_PAIRS[1][2]: axes[1, 1],
        DIST_PAIRS[2][2]: axes[2, 0],
        DIST_PAIRS[3][2]: axes[2, 1],
    }

    for i, (pdir, label) in enumerate(zip(point_dirs, labels)):
        c = colors[i]

        # Row 1: Energies
        edr = pdir / "reopt.edr"
        if edr.exists():
            try:
                steps, e = extract_energy_from_edr(edr, gmx_cmd)
                if len(e) > 0:
                    rel = e - e[0]
                    ax_gro.plot(steps, rel, "-o", color=c, label=label, ms=2, lw=1)
                    ax_gro.annotate(
                        f"d={rel[-1]:.1f} ({len(steps)} steps)",
                        xy=(steps[-1], rel[-1]),
                        fontsize=7,
                        color=c,
                        textcoords="offset points",
                        xytext=(5, 5),
                    )
            except RuntimeError as ex:
                print(f"  WARNING: {label}: {ex}")

        cp2k_s, cp2k_e = extract_cp2k_energies(pdir)
        if cp2k_e:
            ce = np.array(cp2k_e)
            rel_c = (ce - ce[0]) * 627.509
            ax_cp2k.plot(cp2k_s, rel_c, "-o", color=c, label=label, ms=2, lw=1)
            ax_cp2k.annotate(
                f"d={rel_c[-1]:.2f} kcal/mol ({len(ce)} evals)",
                xy=(cp2k_s[-1], rel_c[-1]),
                fontsize=7,
                color=c,
                textcoords="offset points",
                xytext=(5, 5),
            )

        # Rows 2-3: Distances
        gro_cands = [pdir / "conf.gro", pdir / "reopt.gro", pdir / "pes.gro"]
        gro = next((g for g in gro_cands if g.exists()), None)
        if gro is None:
            continue

        atom_idx = get_atom_indices(gro)
        if atom_idx is None:
            print(f"  WARNING: atoms not found in {gro.name}")
            continue

        dist_data = extract_distances_from_trr(pdir, atom_idx, gmx_cmd)
        if dist_data:
            for pair_label, (times, dists) in dist_data.items():
                ax = dist_axes.get(pair_label)
                if ax:
                    ax.plot(times, dists, "-o", color=c, label=label, ms=2, lw=1)
                    ax.annotate(
                        f"{dists[-1]:.3f} A",
                        xy=(times[-1], dists[-1]),
                        fontsize=7,
                        color=c,
                        textcoords="offset points",
                        xytext=(5, 5),
                    )
        else:
            print(f"  NOTE: No .trr for {label}, showing initial/final only")
            init_d = get_distances_from_gro(gro, atom_idx)
            final_gro = pdir / "reopt.gro"
            final_d = (
                get_distances_from_gro(final_gro, atom_idx)
                if final_gro.exists()
                else {}
            )
            for pair_label, ax in dist_axes.items():
                vals, xlbls = [], []
                if pair_label in init_d:
                    vals.append(init_d[pair_label])
                    xlbls.append("init")
                if pair_label in final_d:
                    vals.append(final_d[pair_label])
                    xlbls.append("final")
                if vals:
                    ax.bar([f"{label}\n{x}" for x in xlbls], vals, color=c, alpha=0.7)

    # Format
    ax_gro.set(
        xlabel="Minimization step",
        ylabel="dE (kJ/mol)",
        title="GROMACS potential energy change",
    )
    ax_gro.legend(fontsize=8)
    ax_gro.grid(True, alpha=0.3)
    ax_gro.axhline(y=0, color="gray", ls="--", lw=0.5)

    ax_cp2k.set(
        xlabel="CP2K evaluation",
        ylabel="dE (kcal/mol)",
        title="CP2K QMMM energy change",
    )
    ax_cp2k.legend(fontsize=8)
    ax_cp2k.grid(True, alpha=0.3)
    ax_cp2k.axhline(y=0, color="gray", ls="--", lw=0.5)

    for pair_label, ax in dist_axes.items():
        short = pair_label.split("(")[0].strip()
        ax.set(xlabel="Time / step", ylabel=f"{short} (A)", title=pair_label)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("QM/MM Reoptimization Convergence", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(output_file), dpi=150, bbox_inches="tight")
    print(f"  Plot saved: {output_file}")

    # Text summary
    sf = output_file.with_suffix(".txt")
    with open(sf, "w") as f:
        f.write("QM/MM Reoptimization Convergence Summary\n" + "=" * 60 + "\n\n")
        for pdir, label in zip(point_dirs, labels):
            f.write(f"{label}:\n")
            edr = pdir / "reopt.edr"
            if edr.exists():
                try:
                    steps, e = extract_energy_from_edr(edr, gmx_cmd)
                    if len(e) > 0:
                        f.write(f"  GROMACS steps:    {len(steps)}\n")
                        f.write(f"  E(first):         {e[0]:.2f} kJ/mol\n")
                        f.write(f"  E(last):          {e[-1]:.2f} kJ/mol\n")
                        f.write(f"  dE(total):        {e[-1] - e[0]:.2f} kJ/mol\n")
                        p90 = int(0.9 * len(e))
                        f.write(f"  dE(last 10%):     {e[-1] - e[p90]:.2f} kJ/mol\n")
                except RuntimeError:
                    pass
            _, cp2k_e = extract_cp2k_energies(pdir)
            if cp2k_e:
                f.write(f"  CP2K evals:       {len(cp2k_e)}\n")
                f.write(f"  CP2K E(last):     {cp2k_e[-1]:.10f} Ha\n")
                f.write(
                    f"  CP2K dE:          {(cp2k_e[-1] - cp2k_e[0]) * 627.509:.4f} kcal/mol\n"
                )
            gro_cands = [pdir / "reopt.gro", pdir / "conf.gro"]
            gro = next((g for g in gro_cands if g.exists()), None)
            if gro:
                idx = get_atom_indices(gro)
                if idx:
                    d = get_distances_from_gro(gro, idx)
                    if d:
                        f.write(f"  Distances ({gro.name}):\n")
                        for pl, dv in d.items():
                            f.write(f"    {pl}: {dv:.3f} A\n")
            f.write("\n")
    print(f"  Summary saved: {sf}")


def main():
    ap = argparse.ArgumentParser(description="Plot QM/MM reoptimization convergence.")
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--output", "-o", type=Path, default=None)
    ap.add_argument("--gmx", default="gmx_mpi_d")
    args = ap.parse_args()
    labels = args.labels or [d.name for d in args.dirs]
    assert len(labels) == len(args.dirs), (
        f"{len(labels)} labels for {len(args.dirs)} dirs"
    )
    output = args.output or (args.dirs[0] / "convergence.png")
    plot_convergence([d.resolve() for d in args.dirs], labels, output, args.gmx)


if __name__ == "__main__":
    main()
