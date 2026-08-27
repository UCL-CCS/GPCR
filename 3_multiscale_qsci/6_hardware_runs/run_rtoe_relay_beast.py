"""Runs qscilib's IterativeQSCI for the RtoE reaction-path system (four
embedded structures -- R_free, E_free, T1_restr, TH_restr -- 26 active
orbitals, 26 electrons, 52 qubits each) against real hardware via the relay.

A deliberately separate script from run_gpcr_relay_beast.py (not a
modification of it): that script is thoroughly hardware-validated for the
GPCR RtoP system and is left untouched so every GPCR result stays traceable
to the exact code that produced it. This script mirrors its structure --
same relay architecture, same qubit-count-driven safety check, same
h5 integral schema (confirmed identical: ncas, nelecas, energy_shift,
eri_spin, h1e_spin, e_hf_in_dft, same restricted-symmetry properties) -- but
is its own file so RtoE-specific changes (variant names, its own reference
energies) never risk GPCR's already-working behavior.

REFERENCE_ENERGIES below holds extrapolated Heat-bath CI energies per
variant (from notebooks/3-extrapolated-hci.ipynb -- see that dict's own
comment for the full provenance), the RtoE equivalent of GPCR's
HCI_ENERGIES. e_hf_in_dft is also tracked regardless, as the sanity-check
upper bound described by the source team ("essentially the HF state applied
to the Hamiltonian ... which should then be further and further reduced by
the QSCI loop") -- if a variant is ever run without a REFERENCE_ENERGIES
entry, convergence falls back to tracking energy decreasing below that
upper bound instead of error against a known answer.

Usage:
  python run_rtoe_relay_beast.py --variant R_free
  python run_rtoe_relay_beast.py --variant T1_restr --mode rem_occ
  python run_rtoe_relay_beast.py --variant TH_restr --mode twirl_rem_occ --label rtoe_full \\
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

RELAY_PORT = 62450  # different from beast_deploy's 62446 and beast_deploy_2's 62448, in case any run near each other
HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["R_free", "E_free", "T1_restr", "TH_restr"]

# Extrapolated Heat-bath CI reference energies (PT2 correction -> 0 via
# linear regression against several epsilon1 thresholds -- see that
# notebook's markdown for the method), from
# notebooks/3-extrapolated-hci.ipynb (cell 1's "final values" series,
# cross-checked directly against each variant's own "Extrapolated HCI
# energy" comment in cell 10). Variant name mapping confirmed from that
# notebook's own subnames = ["R_free", "T1_restr", "TH_restr", "E_free"],
# which matches its labels = ["R", "T1", "TH", "E"] order exactly. A
# non-extrapolated epsilon1=5e-5 estimate also exists in the same notebook
# (close but less precise); the extrapolated values are used here since the
# notebook itself presents them as the accurate answer ("at which point the
# variational estimate should be optimal").
REFERENCE_ENERGIES = {
    "R_free": -4213.0576491392,
    "T1_restr": -4212.9976082108,
    "TH_restr": -4212.9912670837,
    "E_free": -4212.9431643122,
}


def load_rtoe_integrals(system_setup_dir, variant):
    """Load and validate the restricted (spin-summed) integrals for one
    variant. Same h5 schema and reduction as GPCR's load_gpcr_integrals --
    confirmed directly against the actual RtoE files (R_free and T1_restr
    both checked) before writing this, not assumed.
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
    parser.add_argument("--variant", choices=VARIANTS, default="R_free",
                         help="Which RtoE structure to run (default: R_free).")
    parser.add_argument("--system-setup-dir",
                         default=os.path.expanduser("~/gpcr/RtoE"),
                         help="Directory containing global_{variant}/spin_integrals_*.h5. "
                              "Absolute default (not HERE-relative) since this script's own "
                              "deployment location isn't fixed yet.")

    parser.add_argument("--mode", choices=["raw", "twirl", "rem", "rem_occ", "twirl_rem", "twirl_rem_occ"],
                         default="raw",
                         help="Error-reduction pass applied to every circuit submission (default: raw).")
    parser.add_argument("--results-dir", default=os.path.join(HERE, "results_rtoe"),
                         help="Default: results_rtoe/, deliberately separate from GPCR's results/ "
                              "so the two systems' (many, similarly-named) checkpoint files never "
                              "get interleaved.")
    parser.add_argument("--label", default="rtoe",
                         help="Prefix for saved result files (default: rtoe). Include the variant if "
                              "you want it in the filename too, e.g. --label rtoe_R_free.")
    parser.add_argument("--twirl-instances", type=int, default=8, dest="twirl_instances")

    parser.add_argument("--maxiter", type=int, default=2,
                         help="IterativeQSCI adaptive iterations (default: 2 -- a cheap smoke test, not "
                              "a real convergence run; scale up once routing/mechanics are confirmed). "
                              "Must be >= 2: qscilib.iterative.IterativeQSCI.run() has a ZeroDivisionError "
                              "at maxiter=1 -- upstream bug, not fixed here (same as GPCR's script).")
    parser.add_argument("--t-max", type=float, default=1.0, dest="t_max")
    parser.add_argument("--conv-tol", type=float, default=1e-4, dest="conv_tol")
    parser.add_argument("--t-schedule", type=str, default=None, dest="t_schedule",
                         help="Comma-separated explicit per-iteration time-step values, e.g. "
                              "'0.02,0.04,0.06,0.08,0.1' -- overrides the default maxiter/t_max "
                              "linear ramp (see qscilib.iterative.IterativeQSCI.run()'s t_schedule "
                              "param for why: the default ties the FIRST step to 1/maxiter, so "
                              "maxiter=5 can't reach an independently-small first step like 0.02 "
                              "without this). Length must equal --maxiter. --t-max is ignored when "
                              "this is given.")
    parser.add_argument("--eps-evolution", type=float, default=None, dest="eps_evolution",
                         help="Overrides qscilib's IterativeQSCI.eps_evolution (default: qscilib's own "
                              "default, 0.1). This is the qDRIFT compilation-error target that, together "
                              "with t, determines n_samples (and hence circuit depth) via "
                              "qscilib.circuit.qdrift_n_samples -- larger eps_evolution or smaller t both "
                              "mean fewer sampled terms, shallower circuits. Leave unset for the old "
                              "default-0.1 behavior.")
    parser.add_argument("--shots", type=int, default=64,
                         help="Shots per circuit (default: 64, cheap smoke-test scale).")
    parser.add_argument("--n-circuit-instances", type=int, default=2, dest="n_circuit_instances",
                         help="Circuit instances per iteration (default: 2, cheap smoke-test scale).")
    parser.add_argument("--max-shots-per-batch", type=int, default=None, dest="max_shots_per_batch",
                         help="Passed through to relay_server.py's --max-shots-per-batch -- splits "
                              "each circuit's shots into multiple backend.run() submissions of at "
                              "most this many shots each. Leave unset for a single submission per "
                              "circuit (default).")
    parser.add_argument("--twirl-multicircuit", action="store_true", dest="twirl_multicircuit",
                         help="Passed through to relay_server.py's --twirl-multicircuit -- dispatches "
                              "twirl modes via error_reduction.twirl_and_run_multicircuit (many twirl "
                              "instances submitted together in one job) instead of the default "
                              "twirl_and_run (one job per instance).")
    parser.add_argument("--max-circuits-per-job", type=int, default=None, dest="max_circuits_per_job",
                         help="Passed through to relay_server.py's --max-circuits-per-job -- only used "
                              "with --twirl-multicircuit.")
    parser.add_argument("--dry-run", action="store_true", dest="dry_run",
                         help="Passed through to relay_server.py's --dry-run -- skips actual QPU "
                              "execution while keeping cudaq's real compile+routing and this relay's "
                              "real transpile, so circuit_stats is faithful without spending real "
                              "hardware time. Energies/results from a --dry-run session are meaningless.")
    parser.add_argument("--sync", action="store_true",
                         help="Force qscilib's IterativeQSCI to dispatch circuits with cudaq.sample() "
                              "(blocking, one at a time) instead of the default cudaq.sample_async(). "
                              "See run_gpcr_relay_beast.py's --sync help for the full explanation.")
    args = parser.parse_args()

    if args.t_schedule is not None:
        args.t_schedule = [float(x) for x in args.t_schedule.split(",")]
        if len(args.t_schedule) != args.maxiter:
            parser.error(
                f"--t-schedule has {len(args.t_schedule)} value(s) but --maxiter={args.maxiter} "
                f"-- lengths must match (see qscilib.iterative.IterativeQSCI.run()'s t_schedule param)."
            )
    return args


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

    h1e, eri, ncas, nelecas, ecore, hf_energy = load_rtoe_integrals(args.system_setup_dir, args.variant)
    reference_energy = REFERENCE_ENERGIES.get(args.variant)

    if 2 * ncas > len(topo["qubits"]):
        raise SystemExit(
            f"variant {args.variant!r} needs {ncas} orbitals ({2 * ncas} qubits), more than the "
            f"{len(topo['qubits'])} currently-usable qubits {quantum_computer} has "
            f"({backend.num_qubits} total, {backend.num_qubits - len(topo['qubits'])} excluded)."
        )
    print(f"ncas = {ncas}   nelecas = {nelecas}   qubits = {2 * ncas}")
    print(f"HF (in DFT embedding, sanity-check upper bound) = {hf_energy:.8f} Ha")
    if reference_energy is not None:
        print(f"Reference energy = {reference_energy:.8f} Ha   "
              f"(correlation energy = {reference_energy - hf_energy:+.4f} Ha)")
    else:
        print("No reference energy available for this variant yet -- tracking raw energy "
              "against the HF upper bound only (should monotonically decrease below it).")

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
    if args.dry_run:
        relay_args += ["--dry-run"]
        print("--dry-run: relay will stub out actual QPU execution -- no real hardware time will "
              "be spent, and energies/results from this run are meaningless (circuit_stats is the "
              "point).")
    proc = subprocess.Popen(relay_args)
    try:
        # Was 300s for REM modes (2 real calibration jobs) vs 15s otherwise --
        # that distinction is now stale: JobStore._refresh() always makes a
        # real hardware call (select_prx_excluded_qubits' use_metrics=True
        # fidelity query, whenever --n-qubits-needed is set, which this
        # script always does) regardless of --mode. Confirmed to matter: 3 of
        # 4 --mode twirl runs hit "relay server did not become ready in time"
        # at 15s in the same sweep where every REM-mode run (300s) succeeded,
        # not because twirl itself is special but because 15s was never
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

        if args.eps_evolution is not None:
            itsolver.eps_evolution = args.eps_evolution

        if args.t_schedule is not None:
            print(f"--t-schedule given: {args.t_schedule} -- overriding the default maxiter/t_max "
                  f"linear ramp (--t-max={args.t_max} is ignored).")
        itsolver.run(ref_init=ref_config, maxiter=args.maxiter, t_max=args.t_max, conv_tol=args.conv_tol,
                      t_schedule=args.t_schedule)

        print("\nConvergence trace:")
        trace = []
        for i, (e, m) in enumerate(itsolver._qsci_trace):
            if reference_energy is not None:
                err = abs(e - reference_energy)
                print(f"  iter {i}: energy = {e:.8f} Ha   n_configs = {m}   |err vs reference| = {err:.2e} Ha")
            else:
                err = None
                below_hf = hf_energy - e
                print(f"  iter {i}: energy = {e:.8f} Ha   n_configs = {m}   below HF by = {below_hf:.2e} Ha")
            # abs_error_ha is None (not omitted) when there's no reference yet --
            # plot_convergence.py should be checked/extended before plotting an
            # RtoE run with no reference; it currently assumes this field exists.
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
                "reference_energy": reference_energy,
                "maxiter": args.maxiter,
                "t_max": args.t_max,
                "t_schedule": args.t_schedule,
                "conv_tol": args.conv_tol,
                "shots": itsolver.shots,
                "n_circuit_instances": itsolver.n_circuit_instances,
                # Every other IterativeQSCI setting, read directly off the
                # instance rather than hardcoded -- these are qscilib's own
                # class-level defaults (see README_RTOE.md's "Full
                # IterativeQSCI settings" table), never overridden by this
                # script, but recorded explicitly here so each result file
                # is self-describing even if qscilib's defaults change later.
                "n_refs": itsolver.n_refs,
                "max_hamming": itsolver.max_hamming,
                "alpha": itsolver.alpha,
                "g_eps": itsolver.g_eps,
                "eps_screen": itsolver.eps_screen,
                "eps_evolution": itsolver.eps_evolution,
                "trunc_thresh": itsolver.trunc_thresh,
                "alloc_power": itsolver.alloc_power,
                "pop_mode": itsolver.pop_mode,
                "pop_bias": itsolver.pop_bias,
                "solver_class": type(itsolver.solver).__name__,
                "trace": trace,
            },
        )
        print(f"\nsaved: {path}")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
