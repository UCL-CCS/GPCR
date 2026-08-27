"""Reprocesses an ALREADY-COMPLETED IterativeQSCI run's saved measurement
data with a different eps_screen and/or max_hamming, without touching the
QPU again.

Both eps_screen and max_hamming only feed
IterativeQSCI.extract_new_configurations() -- a purely classical step
(Hamming-based near-miss recovery, using max_hamming; population-biased
config proposals, screened by eps_screen) that reads that iteration's
measurement_data_{it}.npz. That file is written by
save_measurements_and_qubit_populations() BEFORE extract_new_configurations()
is ever called, so it doesn't depend on either parameter and is safe to
reuse verbatim.

This does NOT re-run construct_and_submit_circuits() (no new hardware
jobs). It rebuilds an IterativeQSCI on the same integrals, points its
temp_dir at the EXISTING run's folder (instead of the fresh one __init__
would normally create), overrides eps_screen, then replays only the two
classical steps -- extract_new_configurations() + solve_expanded_subspace()
-- once per already-saved iteration, mirroring run()'s own loop body minus
its hardware-submission half.

Caveat worth flagging: the circuit BIASING (pvec, frontier flux) used when
the original data was collected was computed from the wavefunction
trajectory under the ORIGINAL eps_screen, not the new one -- reprocessing
changes which measured bitstrings get kept/expanded, not what was sampled.
That's exactly the intended reuse (get more configs out of the same
measurements via less aggressive screening), just not literally identical
to a from-scratch hardware run at the new eps_screen.

Usage:
  python replay_with_eps_screen.py --variant T1_restr --mode twirl \\
      --temp-dir temp/qscilib_20260826_134609 --eps-screen 1e-4 \\
      --label rtoe_eps1e-4
  python replay_with_eps_screen.py --variant T1_restr --mode twirl \\
      --temp-dir temp/qscilib_20260826_134609 --eps-screen 1e-3 --max-hamming 5 \\
      --label rtoe_hamming5
"""
import argparse
import glob
import os
from pathlib import Path

from run_rtoe_relay_beast import REFERENCE_ENERGIES, load_rtoe_integrals
from results_utils import save_results
from qscilib.iterative import IterativeQSCI

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=list(REFERENCE_ENERGIES))
    parser.add_argument("--mode", required=True,
                         help="Original mode this data was collected under (raw/twirl/rem_occ/"
                              "twirl_rem_occ) -- recorded in the output for traceability; "
                              "reprocessing itself is mode-agnostic (mode only ever affected "
                              "collection, not this classical step).")
    parser.add_argument("--temp-dir", required=True,
                         help="Existing temp/qscilib_<timestamp> folder holding the original "
                              "run's measurement_data_*.npz files.")
    parser.add_argument("--eps-screen", type=float, required=True, dest="eps_screen")
    parser.add_argument("--max-hamming", type=int, default=None, dest="max_hamming",
                         help="Override max_hamming for the Hamming-based near-miss recovery "
                              "(default: leave qscilib's own default, 2, unchanged).")
    parser.add_argument("--system-setup-dir", default=os.path.expanduser("~/gpcr/RtoE"))
    parser.add_argument("--results-dir", default="results_rtoe")
    parser.add_argument("--label", default="rtoe_replay")
    args = parser.parse_args()

    n_saved = len(glob.glob(os.path.join(args.temp_dir, "measurement_data_*.npz")))
    if n_saved == 0:
        raise SystemExit(f"No measurement_data_*.npz found in {args.temp_dir} -- wrong path?")
    print(f"Found {n_saved} saved iteration(s) of measurement data in {args.temp_dir}.")

    h1e, eri, ncas, nelecas, ecore, hf_energy = load_rtoe_integrals(args.system_setup_dir, args.variant)
    reference_energy = REFERENCE_ENERGIES.get(args.variant)

    itsolver = IterativeQSCI(h1e, eri, ncas, nelecas, ecore, verbose=True)
    itsolver.temp_dir = Path(args.temp_dir)  # reuse the existing run's saved data instead of a fresh dir
    itsolver.eps_screen = args.eps_screen
    if args.max_hamming is not None:
        itsolver.max_hamming = args.max_hamming
    ref_config = itsolver.solver.hartree_fock_configuration()

    itsolver.reset(ref_config)
    trace = [{"iter": 0, "energy": itsolver.solver.energy, "n_configs": itsolver.solver.n_configs,
              "abs_error_ha": abs(itsolver.solver.energy - reference_energy) if reference_energy else None}]

    for it in range(n_saved):
        print(f"\n******* Replaying iteration {it + 1}/{n_saved} with eps_screen={args.eps_screen:.1e} *******\n")
        new_configs = itsolver.extract_new_configurations()
        itsolver.solve_expanded_subspace(new_configs)
        e = itsolver.solver.energy
        n = itsolver.solver.n_configs
        err = abs(e - reference_energy) if reference_energy is not None else None
        trace.append({"iter": it + 1, "energy": e, "n_configs": n, "abs_error_ha": err})

    print("\nReplayed convergence trace:")
    for pt in trace:
        if pt["abs_error_ha"] is not None:
            print(f"  iter {pt['iter']}: energy = {pt['energy']:.8f} Ha   n_configs = {pt['n_configs']}   "
                  f"|err vs reference| = {pt['abs_error_ha']:.2e} Ha")
        else:
            print(f"  iter {pt['iter']}: energy = {pt['energy']:.8f} Ha   n_configs = {pt['n_configs']}")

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
            "eps_screen": args.eps_screen,
            "source_temp_dir": args.temp_dir,
            "replay_of_saved_measurements": True,
            "n_refs": itsolver.n_refs,
            "max_hamming": itsolver.max_hamming,
            "alpha": itsolver.alpha,
            "g_eps": itsolver.g_eps,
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


if __name__ == "__main__":
    main()
