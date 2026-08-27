"""Runs qscilib's IterativeQSCI for the GPCR reaction-path system (reactant/
transition-state/product, 26 active orbitals, 26 electrons, 52 qubits) against
real hardware via the relay -- same architecture as beast_deploy/run_n2_relay_beast.py,
adapted for this system's HDF5 integral input instead of a pyscf molecule, and
for qscilib's fermion-encoding branch (Topp-Hatt circuit construction; see
GPCR-ferrmion_integration/src/qscilib/iterative.py).

Deliberately routes through the relay to BEAST's on-prem "eqe" device, not
IQM Resonance cloud ("emerald") -- the reference script
(scripts/test_resonance_gpcr_system.py in the fermion-integration branch)
targets Resonance directly via cudaq, which is both untested by us and uses
the same direct-cudaq-target pattern that hit a 401 against BEAST's eqe. This
script never does that; cudaq only ever talks to our local relay.

52 qubits is close to eqe's full 53-qubit budget -- there is almost no slack
for SWAP-based routing, unlike the 20-qubit N2 case. Whether this routes at
all on real hardware is untested; start with --maxiter 1 --shots 64
--n-circuit-instances 2 (this script's defaults) as a mechanical smoke test
before any larger run.

Usage:
  python run_gpcr_relay_beast.py --variant R
  python run_gpcr_relay_beast.py --variant TS --mode rem_occ
  python run_gpcr_relay_beast.py --variant P --mode twirl_rem_occ --label gpcr_full \\
      --maxiter 5 --shots 256 --n-circuit-instances 6
"""
import argparse
import os
import subprocess
import sys

import cudaq
import h5py
import numpy as np
from iqm.qiskit_iqm import IQMProvider

from beast_auth import load_iqm_token
from calibration_snapshot import capture_calibration_snapshot
from real_topology import fetch_real_topology
from relay_client_utils import wait_for_server
from results_utils import save_results
import qscilib.iterative as qscilib_iterative
from qscilib.iterative import IterativeQSCI

RELAY_PORT = 62448  # different from beast_deploy's run_n2_relay_beast.py (62446), in case both run near each other
HERE = os.path.dirname(os.path.abspath(__file__))

# Precomputed HCI reference energies (max budget 1M configurations), from
# scripts/test_resonance_gpcr_system.py in the fermion-integration branch.
# There is no exact FCI reference for this system -- the full CI space
# (C(26,13)^2 ~ 1e14 determinants) is intractable classically, so HCI (itself
# an approximation, just a much more thorough one) is the best available
# benchmark, not a rigorous lower bound the way FCI was for N2.
HCI_ENERGIES = {
    "R": -4212.987369507209,
    "TS": -4212.847254177483,
    "P": -4212.994446404007,
}


def load_gpcr_integrals(system_setup_dir, variant):
    """Load and validate the restricted (spin-summed) integrals for one
    variant (R/TS/P), following exactly the reduction
    scripts/test_resonance_gpcr_system.py performs on the spin-orbital data.
    """
    integral_file = os.path.join(system_setup_dir, f"global_{variant}", f"spin_integrals_{variant}.h5")
    if not os.path.exists(integral_file):
        raise SystemExit(f"integral file not found: {integral_file}")

    with h5py.File(integral_file, "r") as f:
        ncas = int(f["ncas"][()])
        nelecas = tuple(f["nelecas"][()].tolist())
        ecore = float(f["energy_shift"][()])
        eri_spin = f["eri_spin"][()]
        h1e_spin = f["h1e_spin"][()]
        hf_energy = float(f["e_hf_in_dft"][()])

        if not np.allclose(h1e_spin[::2, ::2], h1e_spin[1::2, 1::2]):
            raise ValueError("Core integrals are unrestricted")
        if not (
            np.allclose(eri_spin[::2, ::2, ::2, ::2], eri_spin[1::2, 1::2, 1::2, 1::2])
            and np.allclose(eri_spin[::2, ::2, ::2, ::2], eri_spin[0::2, 1::2, 1::2, 0::2])
            and np.allclose(eri_spin[::2, ::2, ::2, ::2], eri_spin[1::2, 0::2, 0::2, 1::2])
        ):
            raise ValueError("Electron repulsion integrals are unrestricted")

        h1e = h1e_spin[::2, ::2]
        eri = eri_spin[0::2, 0::2, 0::2, 0::2].transpose(0, 3, 2, 1)

    return h1e, eri, ncas, nelecas, ecore, hf_energy


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["R", "TS", "P"], default="R",
                         help="Reactant, transition-state, or product (default: R).")
    parser.add_argument("--system-setup-dir",
                         default=os.path.join(HERE, "..", "GPCR-ferrmion_integration", "system_setup"),
                         help="Directory containing global_{R,TS,P}/spin_integrals_*.h5.")

    parser.add_argument("--mode", choices=["raw", "twirl", "rem", "rem_occ", "twirl_rem", "twirl_rem_occ"],
                         default="raw",
                         help="Error-reduction pass applied to every circuit submission (default: raw).")
    parser.add_argument("--results-dir", default=os.path.join(HERE, "results"))
    parser.add_argument("--label", default="gpcr",
                         help="Prefix for saved result files (default: gpcr). Include the variant if "
                              "you want it in the filename too, e.g. --label gpcr_R.")
    parser.add_argument("--twirl-instances", type=int, default=8, dest="twirl_instances")

    parser.add_argument("--maxiter", type=int, default=2,
                         help="IterativeQSCI adaptive iterations (default: 2 -- a cheap smoke test, not "
                              "a real convergence run; scale up once routing/mechanics are confirmed). "
                              "Must be >= 2: qscilib.iterative.IterativeQSCI.run() has a ZeroDivisionError "
                              "at maxiter=1 (line 476, t += (t_max - (1/maxiter)) / (maxiter - 1), "
                              "unguarded against maxiter-1==0) -- upstream bug, not fixed here.")
    parser.add_argument("--t-max", type=float, default=1.0, dest="t_max")
    parser.add_argument("--conv-tol", type=float, default=1e-4, dest="conv_tol")
    parser.add_argument("--shots", type=int, default=64,
                         help="Shots per circuit (default: 64, cheap smoke-test scale; "
                              "test_resonance_gpcr_system.py suggests 256 for real use).")
    parser.add_argument("--n-circuit-instances", type=int, default=2, dest="n_circuit_instances",
                         help="Circuit instances per iteration (default: 2, cheap smoke-test scale; "
                              "test_resonance_gpcr_system.py suggests 6 for real use).")
    parser.add_argument("--max-shots-per-batch", type=int, default=None, dest="max_shots_per_batch",
                         help="Passed through to relay_server.py's --max-shots-per-batch -- splits "
                              "each circuit's shots into multiple backend.run() submissions of at "
                              "most this many shots each, so a failure partway through a large "
                              "request doesn't waste every shot already run, and each batch's "
                              "results are checkpointed to --results-dir as soon as they're ready. "
                              "Leave unset for a single submission per circuit (default).")
    parser.add_argument("--twirl-multicircuit", action="store_true", dest="twirl_multicircuit",
                         help="Passed through to relay_server.py's --twirl-multicircuit -- dispatches "
                              "twirl modes via error_reduction.twirl_and_run_multicircuit (many "
                              "twirl instances submitted together in one job) instead of the default "
                              "twirl_and_run (one job per instance). Matters once --twirl-instances "
                              "is large enough that shots // twirl_instances no longer needs "
                              "shot-level batching -- see that function's docstring. A separate code "
                              "path, not a redefinition of the default.")
    parser.add_argument("--max-circuits-per-job", type=int, default=None, dest="max_circuits_per_job",
                         help="Passed through to relay_server.py's --max-circuits-per-job -- only "
                              "used with --twirl-multicircuit; groups twirl instances into jobs of "
                              "at most this many circuits each. Leave unset to submit all "
                              "--twirl-instances circuits in a single job.")
    parser.add_argument("--sync", action="store_true",
                         help="Force qscilib's IterativeQSCI to dispatch circuits with cudaq.sample() "
                              "(blocking, one at a time) instead of the default cudaq.sample_async() "
                              "(batch-submits every circuit instance before waiting on any of them) -- "
                              "qscilib.iterative.IterativeQSCI.run() always auto-detects dispatch mode "
                              "from the active cudaq target and has no passthrough for this, so it's "
                              "forced here by monkeypatching qscilib.iterative._cudaq_use_async_dispatch "
                              "rather than editing qscilib itself. A diagnostic test, not a permanent "
                              "setting: if the persistent QB34 hardware rejection only happens under "
                              "async batch dispatch, this rules that in or out.")
    return parser.parse_args()


def main():
    args = parse_args()

    load_iqm_token()
    real_url = os.environ.get("IQM_SERVER_URL", "https://qan06.beast.lrz.de")
    quantum_computer = os.environ.get("IQM_QUANTUM_COMPUTER", "eqe")

    print("Fetching real device topology...")
    backend = IQMProvider(real_url, quantum_computer=quantum_computer).get_backend()
    topo = fetch_real_topology(backend)

    print("Capturing device calibration snapshot (best-effort)...")
    calibration = capture_calibration_snapshot(real_url, quantum_computer)
    calibration_path = save_results(
        args.results_dir, label=f"calibration_{args.label}_{args.variant}_{args.mode}", payload=calibration
    )
    print(f"saved: {calibration_path}")

    h1e, eri, ncas, nelecas, ecore, hf_energy = load_gpcr_integrals(args.system_setup_dir, args.variant)
    hci_energy = HCI_ENERGIES[args.variant]

    if 2 * ncas > len(topo["qubits"]):
        raise SystemExit(
            f"variant {args.variant!r} needs {ncas} orbitals ({2 * ncas} qubits), more than the "
            f"{len(topo['qubits'])} currently-usable qubits {quantum_computer} has "
            f"({backend.num_qubits} total, {backend.num_qubits - len(topo['qubits'])} excluded)."
        )
    print(f"ncas = {ncas}   nelecas = {nelecas}   qubits = {2 * ncas}")
    print(f"HF (in DFT embedding) = {hf_energy:.8f} Ha")
    print(f"HCI reference (max 1M configs) = {hci_energy:.8f} Ha   "
          f"(correlation energy = {hci_energy - hf_energy:+.4f} Ha)")

    print(f"Starting relay server (mode={args.mode})...")
    relay_args = [
        sys.executable, os.path.join(HERE, "relay_server.py"),
        "--port", str(RELAY_PORT),
        "--iqm-server-url", real_url,
        "--quantum-computer", quantum_computer,
        "--mode", args.mode,
        "--results-dir", args.results_dir,
        "--twirl-instances", str(args.twirl_instances),
        "--n-qubits-needed", str(2 * ncas),
    ]
    if args.max_shots_per_batch is not None:
        relay_args += ["--max-shots-per-batch", str(args.max_shots_per_batch)]
    if args.twirl_multicircuit:
        relay_args += ["--twirl-multicircuit"]
    if args.max_circuits_per_job is not None:
        relay_args += ["--max-circuits-per-job", str(args.max_circuits_per_job)]
    proc = subprocess.Popen(relay_args)
    try:
        # Was 300s for REM modes (2 real calibration jobs) vs 15s otherwise --
        # that distinction is now stale: JobStore._refresh() always makes a
        # real hardware call (select_prx_excluded_qubits' use_metrics=True
        # fidelity query, whenever --n-qubits-needed is set, which this
        # script always does) regardless of --mode. Confirmed to matter on
        # the RtoE system this script's pattern was copied into: 3 of 4
        # --mode twirl runs hit "relay server did not become ready in time"
        # at 15s in the same sweep where every REM-mode run (300s) succeeded
        # -- not because twirl itself is special but because 15s was never
        # reliably enough once this fidelity query existed. One generous
        # timeout for every mode, not a mode-conditional one.
        startup_timeout = 300
        if not wait_for_server(RELAY_PORT, timeout=startup_timeout):
            raise RuntimeError("relay server did not become ready in time")

        os.environ["IQM_TOKEN"] = "good_access_token"  # relay's own fixed local credential
        cudaq.set_target("iqm", url=f"http://127.0.0.1:{RELAY_PORT}")

        if args.sync:
            print("--sync: forcing cudaq.sample() (blocking, one at a time) instead of "
                  "cudaq.sample_async() (batch-submits before waiting) -- see --sync's help.")
            qscilib_iterative._cudaq_use_async_dispatch = lambda use_async=None: False

        itsolver = IterativeQSCI(h1e, eri, ncas, nelecas, ecore, verbose=True)
        ref_config = itsolver.solver.hartree_fock_configuration()

        itsolver.shots = args.shots
        itsolver.n_circuit_instances = args.n_circuit_instances

        itsolver.run(ref_init=ref_config, maxiter=args.maxiter, t_max=args.t_max, conv_tol=args.conv_tol)

        print("\nConvergence trace:")
        trace = []
        for i, (e, m) in enumerate(itsolver._qsci_trace):
            err = abs(e - hci_energy)
            print(f"  iter {i}: energy = {e:.8f} Ha   n_configs = {m}   |err vs HCI| = {err:.2e} Ha")
            # Field named abs_error_ha (not abs_error_vs_hci_ha) so
            # plot_convergence.py works unmodified -- it's an error against
            # this system's HCI reference (there's no exact FCI to compare
            # against; see HCI_ENERGIES' docstring above), not against FCI.
            trace.append({"iter": i, "energy": e, "n_configs": m, "abs_error_ha": err})

        path = save_results(
            args.results_dir,
            label=f"{args.label}_{args.variant}_{args.mode}",
            payload={
                "mode": args.mode,
                "variant": args.variant,
                "ncas": ncas,
                "nelecas": nelecas,
                "e_hf": hf_energy,
                "hci_energy": hci_energy,
                "maxiter": args.maxiter,
                "t_max": args.t_max,
                "conv_tol": args.conv_tol,
                "shots": itsolver.shots,
                "n_circuit_instances": itsolver.n_circuit_instances,
                "trace": trace,
            },
        )
        print(f"\nsaved: {path}")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
