#!/usr/bin/env python3
"""
_06_embedding_v10_10.py

Projection-based WF-in-DFT embedding for GAIN domain QM/MM.

Workflow:
  1. Global ROKS (load from checkpoint or run fresh)
  2. AVAS on global MOs → active/environment partition
  3. Embedding potential construction
  4. Embedded ROKS with modified Hcore
  5. CAS integrals from global OR embedded MOs (--mo-source)
  6. Qubit Hamiltonian construction

Bugs fixed from v10b_7/v10b_8:
  - dm0 for ROKS: 3D (alpha, beta) initial guess
  - dump_chk: use chkfile.dump_scf() for QMMM-wrapped SCF
  - energy_core_emb naming in embedded MO mode

Energy formulas:
  Linearized:  E = E_act_expen + E_cross + E_env + Tr[V_emb · Δρ]
  Exact:       E = E_act_expen + E_DFT(ρ_env + ρ_act) - E_DFT(ρ_act)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import csv
from pathlib import Path
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="WF-in-DFT embedding (v10_10)")
    p.add_argument("--npz", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--basis", default="def2-svp")
    p.add_argument("--xc", default="PBE", help="Global DFT functional")
    p.add_argument(
        "--xc-active",
        default=None,
        help="Active region functional (default: same as --xc)",
    )
    p.add_argument(
        "--mo-source",
        default="global",
        choices=["global", "embedded"],
        help="CAS MO source: 'global' (AVAS on global ROKS) or "
        "'embedded' (re-AVAS on embedded ROKS)",
    )
    p.add_argument("--max-cycle", type=int, default=300)
    p.add_argument("--max-memory", type=int, default=16000)
    p.add_argument("--mu-val", type=float, default=1e6)
    p.add_argument("--active-atoms", required=True)
    p.add_argument(
        "--core-atoms",
        default="",
        help="Atoms getting 2s+2p; others get 2p only. "
        "Empty=all 2s+2p, NONE=all 2p only",
    )
    p.add_argument("--target-qubits", type=int, required=True)
    p.add_argument("--label", default="")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument(
        "--global-chkfile",
        default=None,
        help="Path to global ROKS checkpoint. If exists, load instead of "
        "rerunning. If not exists, run and save to this path.",
    )
    return p.parse_args()


def setup_threads(n):
    for v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[v] = str(n)


def json_safe(obj):
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def build_integrals_mm(
    mol,
    mo_coeff,
    active_mo_idxs,
    ncas,
    nelec_cas,
    emb_core=None,
    ncore=0,
    mm_coords=None,
    mm_charges=None,
):
    from pyscf import scf, ao2mo, qmmm

    nao = mol.nao
    C_cas = mo_coeff[:, active_mo_idxs]
    if ncore > 0:
        C_core = mo_coeff[:, np.arange(ncore)]
        dm_core = 2.0 * C_core @ C_core.T
        vj, vk = scf.hf.get_jk(mol, dm_core)
        v_core = vj - 0.5 * vk
    else:
        dm_core = np.zeros((nao, nao))
        v_core = np.zeros((nao, nao))
    h1_ao = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    if mm_coords is not None and mm_charges is not None:
        mm_scf = qmmm.mm_charge(scf.RHF(mol), mm_coords, mm_charges, unit="A")
        h1_ao = mm_scf.get_hcore()
        E_nuc = mm_scf.energy_nuc()
    else:
        E_nuc = mol.energy_nuc()
    h1_cas_std = C_cas.T @ (h1_ao + v_core) @ C_cas
    if emb_core is not None:
        h1_cas_emb = C_cas.T @ (h1_ao + emb_core + v_core) @ C_cas
        emb_MO = C_cas.T @ emb_core @ C_cas
    else:
        h1_cas_emb = h1_cas_std.copy()
        emb_MO = np.zeros((ncas, ncas))
    energy_core_std = float(
        E_nuc
        + np.einsum("ij,ji->", h1_ao, dm_core)
        + 0.5 * np.einsum("ij,ji->", v_core, dm_core)
    )
    if emb_core is not None:
        energy_core_emb = float(
            E_nuc
            + np.einsum("ij,ji->", h1_ao + emb_core, dm_core)
            + 0.5 * np.einsum("ij,ji->", v_core, dm_core)
        )
    else:
        energy_core_emb = energy_core_std
    emb_MO_shift = energy_core_emb - energy_core_std
    eri_cas = ao2mo.kernel(mol, C_cas, compact=False).reshape(ncas, ncas, ncas, ncas)
    n2 = 2 * ncas
    h1s_emb = np.zeros((n2, n2))
    h1s_emb[0::2, 0::2] = h1_cas_emb
    h1s_emb[1::2, 1::2] = h1_cas_emb
    h1s_std = np.zeros((n2, n2))
    h1s_std[0::2, 0::2] = h1_cas_std
    h1s_std[1::2, 1::2] = h1_cas_std
    phys = eri_cas.transpose(0, 3, 2, 1)
    eri_spin = np.zeros((n2, n2, n2, n2))
    eri_spin[0::2, 0::2, 0::2, 0::2] = phys
    eri_spin[1::2, 1::2, 1::2, 1::2] = phys
    eri_spin[0::2, 1::2, 1::2, 0::2] = phys
    eri_spin[1::2, 0::2, 0::2, 1::2] = phys
    return (
        energy_core_emb,
        h1s_emb,
        eri_spin,
        h1s_std,
        energy_core_std,
        emb_MO,
        emb_MO_shift,
    )


def rhf_det_energy_spatial(ecore, h1e, eri_chemist, nelec):
    nocc = nelec[0]
    dm = np.zeros(h1e.shape)
    for i in range(nocc):
        dm[i, i] = 2.0
    e1 = float(np.einsum("ij,ji->", h1e, dm))
    e2 = 0.5 * float(np.einsum("ijkl,ji,lk->", eri_chemist, dm, dm))
    e2 -= 0.25 * float(np.einsum("ijkl,jk,li->", eri_chemist, dm, dm))
    return ecore + e1 + e2


def main():
    args = parse_args()
    setup_threads(args.threads)
    if args.xc_active is None:
        args.xc_active = args.xc

    from pyscf import gto, scf, qmmm, ao2mo as ao2mo_mod
    from pyscf.mcscf import avas
    from nbed.qsci.wf_embedding import get_mu_projector, get_embedding_potential
    from nbed.qsci.ham_builder import build_molecular_H, qubit_op_to_dict
    import h5py

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "embedding.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(str(log_path)),
            logging.StreamHandler(sys.stdout),
        ],
    )
    t_start = time.time()
    ACTIVE_ATOM_INDICES = [int(x) for x in args.active_atoms.split(",")]
    TARGET_QUBITS = args.target_qubits

    logging.info("=" * 60)
    logging.info("Embedding v10_10: %s", args.label)
    logging.info("  Global XC:     %s", args.xc)
    logging.info("  Active XC:     %s", args.xc_active)
    logging.info("  MO source:     %s", args.mo_source)
    logging.info("  Active atoms:  %s", ACTIVE_ATOM_INDICES)
    logging.info("  Target qubits: %d", TARGET_QUBITS)
    logging.info("=" * 60)

    # ── 1. Load data ──
    npz_path = args.npz
    json_path = npz_path.replace(".npz", ".json")
    data = np.load(npz_path, allow_pickle=True)
    with open(json_path) as f:
        meta = json.load(f)
    qm_elements = meta["geometry"]["qm_elements"]
    mm_coords = data["mm_coords_angstrom"]
    mm_charges = data["mm_charges_e"]
    charge = meta["system"]["charge"]
    spin = meta["system"]["spin_2s"]
    logging.info(
        "QM atoms: %d, MM charges: %d, charge=%d, spin=%d",
        len(qm_elements),
        len(mm_charges),
        charge,
        spin,
    )

    # ── 2. Global DFT ──
    pyscf_atom_lines = meta["pyscf_input"]["atom_string"]
    atom_str = "; ".join(pyscf_atom_lines)
    mol = gto.Mole(
        atom=atom_str,
        basis=args.basis,
        charge=charge,
        spin=spin,
        unit="Angstrom",
        max_memory=args.max_memory,
        verbose=4,
    ).build()
    mf_base = scf.ROKS(mol)
    mf_base.xc = args.xc
    global_scf = qmmm.mm_charge(mf_base, mm_coords, mm_charges, unit="A")
    global_scf.max_cycle = args.max_cycle

    chk = args.global_chkfile
    if chk and os.path.exists(chk):
        logging.info("Loading global ROKS/%s from checkpoint: %s", args.xc, chk)
        chk_data = scf.chkfile.load(chk, "scf")
        global_scf.__dict__.update(chk_data)
        logging.info("Global DFT E_tot = %.12f Ha (from checkpoint)", global_scf.e_tot)
    else:
        logging.info("Running global ROKS/%s ...", args.xc)
        global_scf.kernel()
        if not global_scf.converged:
            logging.warning("Global SCF did NOT converge!")
        logging.info("Global DFT E_tot = %.12f Ha", global_scf.e_tot)
        if chk:
            from pyscf.scf import chkfile as chkfile_mod

            chkfile_mod.dump_scf(
                global_scf.mol,
                chk,
                global_scf.e_tot,
                global_scf.mo_energy,
                global_scf.mo_coeff,
                global_scf.mo_occ,
            )
            logging.info("Saved global checkpoint: %s", chk)
    S = global_scf.get_ovlp()

    # ── 3. AVAS ──
    # Core atom AO control
    if args.core_atoms.strip().upper() == "NONE":
        core_atom_set = set()
        all_full = False
        logging.info("AO mode: ALL atoms get 2p only (--core-atoms NONE)")
    elif args.core_atoms.strip() == "":
        core_atom_set = set()
        all_full = True
    else:
        core_atom_set = {int(x) for x in args.core_atoms.split(",") if x.strip()}
        all_full = False

    avas_ao_labels = []
    for idx in ACTIVE_ATOM_INDICES:
        elem = mol.atom_pure_symbol(idx)
        if all_full or idx in core_atom_set:
            if elem == "H":
                avas_ao_labels.append(f"{idx} H 1s")
            elif elem == "N":
                avas_ao_labels += [f"{idx} N 2s", f"{idx} N 2p"]
            elif elem == "O":
                avas_ao_labels += [f"{idx} O 2s", f"{idx} O 2p"]
            elif elem == "C":
                avas_ao_labels += [f"{idx} C 2s", f"{idx} C 2p"]
            elif elem == "S":
                avas_ao_labels += [f"{idx} S 3s", f"{idx} S 3p"]
        else:
            if elem == "H":
                avas_ao_labels.append(f"{idx} H 1s")
            elif elem == "N":
                avas_ao_labels.append(f"{idx} N 2p")
            elif elem == "O":
                avas_ao_labels.append(f"{idx} O 2p")
            elif elem == "C":
                avas_ao_labels.append(f"{idx} C 2p")
            elif elem == "S":
                avas_ao_labels.append(f"{idx} S 3p")
    logging.info("AVAS AO labels (%d): %s", len(avas_ao_labels), avas_ao_labels)

    thresholds = [
        0.00001,
        0.0001,
        0.001,
        0.005,
        0.01,
        0.02,
        0.05,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.4,
        0.5,
    ]
    avas_scan = []
    for th in thresholds:
        nc, ne, _ = avas.avas(global_scf, avas_ao_labels, threshold=th, verbose=0)
        avas_scan.append({"threshold": th, "ncas": nc, "nelec": ne, "qubits": 2 * nc})
        logging.info(
            "  AVAS thresh=%.5f  ncas=%d  nelec=%d  qubits=%d", th, nc, ne, 2 * nc
        )
    valid = [x for x in avas_scan if x["qubits"] <= TARGET_QUBITS]
    if not valid:
        logging.error("No AVAS threshold gives qubits <= %d", TARGET_QUBITS)
        sys.exit(1)
    best = max(valid, key=lambda x: x["qubits"])
    AVAS_THRESHOLD = best["threshold"]
    logging.info(
        "Selected AVAS threshold=%.5f  ncas=%d  qubits=%d",
        AVAS_THRESHOLD,
        best["ncas"],
        best["qubits"],
    )

    # Save AVAS scan to CSV
    ao_mode = (
        "full"
        if all_full
        else ("all_2p" if len(core_atom_set) == 0 else "core_full_ring_2p")
    )
    avas_csv_path = out_dir / "avas_scan.csv"
    with open(avas_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "label",
                "ao_mode",
                "threshold",
                "ncas",
                "nelec",
                "qubits",
                "fits_target",
                "is_best",
            ]
        )
        for s in avas_scan:
            is_best = s["threshold"] == AVAS_THRESHOLD
            w.writerow(
                [
                    args.label,
                    ao_mode,
                    f"{s['threshold']:.5f}",
                    s["ncas"],
                    s["nelec"],
                    s["qubits"],
                    s["qubits"] <= TARGET_QUBITS,
                    is_best,
                ]
            )
    logging.info("AVAS scan saved: %s", avas_csv_path)

    ncas_avas, nelec_avas, mo_avas = avas.avas(
        global_scf, avas_ao_labels, threshold=AVAS_THRESHOLD, canonicalize=True
    )
    n_inactive_occ = (mol.nelectron - nelec_avas) // 2
    ACTIVE_MO_INDICES = list(range(n_inactive_occ, n_inactive_occ + ncas_avas))
    global_scf.mo_coeff = mo_avas.copy()
    C = global_scf.mo_coeff
    logging.info(
        "AVAS: %d MOs, %d electrons, %d qubits", ncas_avas, nelec_avas, 2 * ncas_avas
    )

    # ── 4. Density partition ──
    nao = mol.nao
    active_idxs = np.array(ACTIVE_MO_INDICES, dtype=int)
    env_mo_idxs = np.setdiff1d(np.arange(nao), active_idxs)
    occ_idxs_full = (global_scf.mo_occ > 0).nonzero()[0]
    act_idxs_occ = np.intersect1d(active_idxs, occ_idxs_full)
    env_idxs_occ = np.intersect1d(env_mo_idxs, occ_idxs_full)
    rdm_1_global = global_scf.make_rdm1(mo_coeff=C, mo_occ=global_scf.mo_occ)
    occ_act = np.zeros_like(global_scf.mo_occ)
    occ_act[act_idxs_occ] = global_scf.mo_occ[act_idxs_occ]
    dm_loc_act = global_scf.make_rdm1(mo_coeff=C, mo_occ=occ_act)
    occ_env = np.zeros_like(global_scf.mo_occ)
    occ_env[env_idxs_occ] = global_scf.mo_occ[env_idxs_occ]
    dm_loc_env = global_scf.make_rdm1(mo_coeff=C, mo_occ=occ_env)
    if dm_loc_act.ndim == 3:
        dm_loc_act_tot = dm_loc_act[0] + dm_loc_act[1]
        dm_loc_env_tot = dm_loc_env[0] + dm_loc_env[1]
        n_act = float(np.trace(dm_loc_act[0] @ S) + np.trace(dm_loc_act[1] @ S))
        n_env = float(np.trace(dm_loc_env[0] @ S) + np.trace(dm_loc_env[1] @ S))
    else:
        dm_loc_act_tot = dm_loc_act
        dm_loc_env_tot = dm_loc_env
        n_act = float(np.trace(dm_loc_act @ S))
        n_env = float(np.trace(dm_loc_env @ S))
    dm_low_tot = dm_loc_act_tot
    logging.info(
        "Electrons: active=%.1f  env=%.1f  total=%.1f", n_act, n_env, n_act + n_env
    )

    # ── 5. Embedding potential ──
    C_loc_env_occ = C[:, env_idxs_occ]
    P_env_ao = float(args.mu_val) * get_mu_projector(C_loc_env_occ, S)
    G_EMB = get_embedding_potential(global_scf, rdm_1_global, dm_loc_act, S)
    if isinstance(G_EMB, (tuple, list)) and len(G_EMB) == 2:
        G_EMB_combined = G_EMB[0] + G_EMB[1]
    elif isinstance(G_EMB, np.ndarray) and G_EMB.ndim == 3:
        G_EMB_combined = G_EMB[0] + G_EMB[1]
    else:
        G_EMB_combined = np.asarray(G_EMB)
    emb_core_ao = P_env_ao + G_EMB_combined
    logging.info(
        "||G_EMB||=%.4f  ||P_env||=%.4f",
        np.linalg.norm(G_EMB_combined),
        np.linalg.norm(P_env_ao),
    )

    # ── 6. Embedded ROKS (DFT on active region) ──
    N_act_int = int(np.round(n_act))
    charge_sub = int(mol.atom_charges().sum()) - N_act_int
    mol_act = gto.Mole(
        atom=mol.atom,
        basis=mol.basis,
        charge=charge_sub,
        spin=mol.spin,
        max_memory=mol.max_memory,
        verbose=4,
    ).build()
    emb_scf_base = scf.ROKS(mol_act)
    emb_scf_base.xc = args.xc_active
    emb_scf = qmmm.mm_charge(emb_scf_base, mm_coords, mm_charges, unit="A")
    hcore_std_ao = emb_scf.get_hcore()
    hcore_mod = hcore_std_ao + emb_core_ao
    emb_scf.get_hcore = lambda *a: hcore_mod
    emb_scf.max_cycle = args.max_cycle
    logging.info("Running embedded ROKS/%s ...", args.xc_active)
    # ROKS expects (2, nao, nao) for alpha/beta initial guess
    if dm_loc_act.ndim == 3:
        dm0_emb = dm_loc_act.copy()
    else:
        # Closed-shell fallback: split total density equally
        dm0_emb = np.array([dm_loc_act * 0.5, dm_loc_act * 0.5])
    emb_scf.kernel(dm0=dm0_emb)
    logging.info(
        "Embedded ROKS converged=%s  E=%.12f", emb_scf.converged, emb_scf.e_tot
    )
    chk_path = out_dir / "emb_subsystem_scf.h5"
    emb_scf.dump_chk(str(chk_path))

    # ── 7. Energy decomposition ──
    rdm1_act_high = emb_scf.make_rdm1(mo_coeff=emb_scf.mo_coeff, mo_occ=emb_scf.mo_occ)
    dm_high_tot = (
        (rdm1_act_high[0] + rdm1_act_high[1])
        if rdm1_act_high.ndim == 3
        else rdm1_act_high
    )
    dm_diff = dm_high_tot - dm_low_tot
    dm_diff_norm = np.linalg.norm(dm_diff)
    dm_low_norm = np.linalg.norm(dm_low_tot)

    # Linearized
    correction_lin = float(np.einsum("ij,ji->", emb_core_ao, dm_diff))
    E_DFT_cheap = float(global_scf.energy_tot(dm=rdm_1_global))
    E_env_cheap = float(global_scf.energy_tot(dm=dm_loc_env))
    E_act_cheap = float(global_scf.energy_tot(dm=dm_loc_act))
    E_cross = E_DFT_cheap - E_env_cheap - E_act_cheap
    scf_no_mod = qmmm.mm_charge(scf.ROKS(mol_act), mm_coords, mm_charges, unit="A")
    scf_no_mod.xc = args.xc_active
    E_act_expen = float(scf_no_mod.energy_tot(dm=rdm1_act_high))
    E_full_lin = E_cross + E_env_cheap + E_act_expen + correction_lin

    # Exact
    def eval_dft_energy_2d(dm_2d, mol_obj=mol):
        es = qmmm.mm_charge(scf.RKS(mol_obj), mm_coords, mm_charges, unit="A")
        es.xc = args.xc
        return float(es.energy_tot(dm=dm_2d))

    dm_mixed_2d = dm_loc_env_tot + dm_high_tot
    E_DFT_mixed = eval_dft_energy_2d(dm_mixed_2d)
    E_DFT_of_high = eval_dft_energy_2d(dm_high_tot)
    E_full_exact = E_act_expen + E_DFT_mixed - E_DFT_of_high
    lin_error_kcal = (E_full_lin - E_full_exact) * 627.509

    logging.info("Energy decomposition:")
    logging.info("  E_DFT_cheap:        %.12f Ha", E_DFT_cheap)
    logging.info("  E_act_expen (ROKS):  %.12f Ha", E_act_expen)
    logging.info("  E_full (linearized): %.12f Ha", E_full_lin)
    logging.info("  E_full (exact):      %.12f Ha", E_full_exact)
    logging.info("  linearization error: %.2f kcal/mol", lin_error_kcal)
    logging.info("  ||dm_diff||/||dm_act|| = %.4f", dm_diff_norm / dm_low_norm)

    # ── 8. Subsystem decomposition ──
    hcore = global_scf.get_hcore()
    D_act_tot = dm_loc_act_tot
    D_env_tot = dm_loc_env_tot
    veff_act = global_scf.get_veff(dm=dm_loc_act)
    veff_env = global_scf.get_veff(dm=dm_loc_env)
    veff_tot = global_scf.get_veff(dm=rdm_1_global)
    e_act_elec = float(
        np.einsum("ij,ji->", hcore, D_act_tot) + veff_act.ecoul + veff_act.exc
    )
    e_env_elec = float(
        np.einsum("ij,ji->", hcore, D_env_tot) + veff_env.ecoul + veff_env.exc
    )
    J_act = np.asarray(global_scf.get_j(dm=dm_loc_act))
    J_env = np.asarray(global_scf.get_j(dm=dm_loc_env))
    if J_act.ndim == 3:
        J_act = np.sum(J_act, axis=0)
    if J_env.ndim == 3:
        J_env = np.sum(J_env, axis=0)
    j_cross = 0.5 * float(
        np.einsum("ij,ij", D_act_tot, J_env) + np.einsum("ij,ij", D_env_tot, J_act)
    )
    xc_cross = float(veff_tot.exc) - float(veff_act.exc) - float(veff_env.exc)
    two_e_cross = j_cross + xc_cross
    E_nuc = float(global_scf.energy_nuc())
    E_dft_reconstructed = E_nuc + e_act_elec + e_env_elec + two_e_cross
    recon_err = abs(E_dft_reconstructed - E_DFT_cheap)
    logging.info("DFT reconstruction error: %.2e Ha", recon_err)
    assert recon_err < 1e-6, f"DFT reconstruction failed: {recon_err}"

    # ── 9. Build CAS integrals (branches on --mo-source) ──
    if args.mo_source == "embedded":
        # ── 9a. Re-run AVAS on embedded ROKS → CAS from embedded MOs ──
        logging.info("MO source: EMBEDDED — re-running AVAS on embedded ROKS orbitals")
        avas_scan_emb = []
        for th in thresholds:
            nc, ne, _ = avas.avas(emb_scf, avas_ao_labels, threshold=th, verbose=0)
            avas_scan_emb.append(
                {"threshold": th, "ncas": nc, "nelec": ne, "qubits": 2 * nc}
            )
            logging.info("  AVAS(emb) thresh=%.5f  ncas=%d  qubits=%d", th, nc, 2 * nc)
        valid_emb = [x for x in avas_scan_emb if x["qubits"] <= TARGET_QUBITS]
        if not valid_emb:
            logging.error(
                "No AVAS threshold on embedded MOs gives qubits <= %d", TARGET_QUBITS
            )
            sys.exit(1)
        best_emb = max(valid_emb, key=lambda x: x["qubits"])
        AVAS_THRESHOLD_EMB = best_emb["threshold"]
        logging.info(
            "Selected AVAS(emb) threshold=%.5f  ncas=%d  qubits=%d",
            AVAS_THRESHOLD_EMB,
            best_emb["ncas"],
            best_emb["qubits"],
        )
        # Save embedded AVAS CSV
        with open(out_dir / "avas_scan_embedded.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "label",
                    "ao_mode",
                    "orbital_source",
                    "threshold",
                    "ncas",
                    "nelec",
                    "qubits",
                    "fits_target",
                    "is_best",
                ]
            )
            for s in avas_scan_emb:
                w.writerow(
                    [
                        args.label,
                        ao_mode,
                        "embedded",
                        f"{s['threshold']:.5f}",
                        s["ncas"],
                        s["nelec"],
                        s["qubits"],
                        s["qubits"] <= TARGET_QUBITS,
                        s["threshold"] == AVAS_THRESHOLD_EMB,
                    ]
                )
        ncas_emb, nelec_emb, mo_emb = avas.avas(
            emb_scf, avas_ao_labels, threshold=AVAS_THRESHOLD_EMB, canonicalize=True
        )
        emb_scf.mo_coeff = mo_emb.copy()
        C_for_cas = emb_scf.mo_coeff
        n_inactive_occ_cas = (mol_act.nelectron - nelec_emb) // 2
        cas_mo_idxs = np.arange(n_inactive_occ_cas, n_inactive_occ_cas + ncas_emb)
        ncas = int(ncas_emb)
        occ_for_cas = emb_scf.mo_occ
        logging.info(
            "  Compare: global AVAS=%d MOs, embedded AVAS=%d MOs", ncas_avas, ncas_emb
        )
    else:
        # ── 9b. Use global ROKS MOs for CAS (default) ──
        logging.info("MO source: GLOBAL — using global ROKS MOs for CAS")
        C_for_cas = global_scf.mo_coeff
        cas_mo_idxs = np.setdiff1d(active_idxs, env_idxs_occ)
        ncas = len(cas_mo_idxs)
        occ_for_cas = global_scf.mo_occ
        AVAS_THRESHOLD_EMB = None
        avas_scan_emb = None

    occ_in_cas = occ_for_cas[cas_mo_idxs]
    n_alpha_cas = int(np.sum(occ_in_cas >= 1))
    n_beta_cas = int(np.sum(occ_in_cas == 2))
    nelec_cas = (n_alpha_cas, n_beta_cas)
    ncore_elec = int((mol_act.nelectron - sum(nelec_cas)) // 2)
    C_cas = C_for_cas[:, cas_mo_idxs]
    dm_loc_act_MO = C_cas.T @ S @ dm_low_tot @ S @ C_cas
    logging.info(
        "CAS: ncas=%d  nelec=%s  ncore=%d  qubits=%d  (from %s MOs)",
        ncas,
        nelec_cas,
        ncore_elec,
        2 * ncas,
        args.mo_source,
    )

    (
        energy_core_emb_H,
        hcore_spin_mo_emb,
        eri_spin_mo,
        hcore_spin_mo_std,
        energy_core_std,
        emb_MO,
        emb_MO_shift,
    ) = build_integrals_mm(
        mol_act,
        C_for_cas,
        cas_mo_idxs,
        ncas,
        nelec_cas,
        emb_core=emb_core_ao,
        ncore=ncore_elec,
        mm_coords=mm_coords,
        mm_charges=mm_charges,
    )
    fermionic_hf_state = np.zeros(2 * ncas, dtype=bool)
    fermionic_hf_state[0::2][: nelec_cas[0]] = True
    fermionic_hf_state[1::2][: nelec_cas[1]] = True

    # ── 10. Sanity checks ──
    h1_spatial = hcore_spin_mo_std[0::2, 0::2]
    eri_alpha = eri_spin_mo[0::2, 0::2, 0::2, 0::2]
    eri_chemist = eri_alpha.transpose(0, 3, 2, 1)
    E_DFT_det = rhf_det_energy_spatial(
        energy_core_std, h1_spatial, eri_chemist, nelec_cas
    )
    h1_emb_spatial = hcore_spin_mo_emb[0::2, 0::2]
    E_DFT_det_emb = rhf_det_energy_spatial(
        energy_core_emb_H, h1_emb_spatial, eri_chemist, nelec_cas
    )

    # CAS-HF optimization
    fake_atoms = "; ".join([f"H 0 0 {i * 100.0}" for i in range(ncas)])
    mol_cas = gto.M(
        atom=fake_atoms, basis="sto-3g", charge=ncas - sum(nelec_cas), spin=0, verbose=0
    )
    mol_cas.incore_anyway = True
    mf_cas = scf.RHF(mol_cas)
    mf_cas.get_hcore = lambda *a: h1_spatial
    mf_cas.get_ovlp = lambda *a: np.eye(ncas)
    mf_cas._eri = ao2mo_mod.restore(8, eri_chemist, ncas)
    mf_cas.energy_nuc = lambda *a: energy_core_std
    mf_cas.max_cycle = 200
    mf_cas.verbose = 4
    dm0_cas = np.zeros((ncas, ncas))
    for i in range(nelec_cas[0]):
        dm0_cas[i, i] = 2.0
    mf_cas.kernel(dm0=dm0_cas)
    E_CAS_HF = float(mf_cas.e_tot)
    cas_hf_improvement = (E_DFT_det - E_CAS_HF) * 627.509

    # ── 10b. Total energies ──
    env_plus_cross = e_env_elec + two_e_cross
    E_act_DFT = E_nuc + e_act_elec
    E_total_DFT = E_act_DFT + env_plus_cross
    dm_hf_spatial = np.zeros((ncas, ncas))
    for i in range(nelec_cas[0]):
        dm_hf_spatial[i, i] = 2.0
    correction_MO = float(np.einsum("ij,ji->", emb_MO, dm_hf_spatial - dm_loc_act_MO))
    E_total_DFT_det = E_DFT_det + env_plus_cross + correction_MO
    E_total_CAS_HF = E_CAS_HF + env_plus_cross + correction_MO

    mo_tag = f" ({args.mo_source} MOs)"
    logging.info("Energy summary%s:", mo_tag)
    logging.info("  %-35s  %16s  %14s", "Method", "E_total (Ha)", "vs DFT (kcal)")
    logging.info("  %-35s  %16.10f  %+14.2f", "DFT-in-DFT", E_total_DFT, 0.0)
    logging.info(
        "  %-35s  %16.10f  %+14.2f",
        f"ROKS/{args.xc_active}-in-DFT (lin)",
        E_full_lin,
        (E_full_lin - E_total_DFT) * 627.509,
    )
    logging.info(
        "  %-35s  %16.10f  %+14.2f",
        f"ROKS/{args.xc_active}-in-DFT (exact)",
        E_full_exact,
        (E_full_exact - E_total_DFT) * 627.509,
    )
    logging.info(
        "  %-35s  %16.10f  %+14.2f",
        "DFT-det-in-DFT" + mo_tag,
        E_total_DFT_det,
        (E_total_DFT_det - E_total_DFT) * 627.509,
    )
    logging.info(
        "  %-35s  %16.10f  %+14.2f",
        "CAS-HF-in-DFT" + mo_tag,
        E_total_CAS_HF,
        (E_total_CAS_HF - E_total_DFT) * 627.509,
    )

    # ── 11. Build qubit Hamiltonians ──
    logging.info("Building qubit Hamiltonians...")
    H_emb = qubit_op_to_dict(
        build_molecular_H(energy_core_emb_H, hcore_spin_mo_emb, eri_spin_mo)
    )
    H_std = qubit_op_to_dict(
        build_molecular_H(energy_core_std, hcore_spin_mo_std, eri_spin_mo)
    )

    # ── 12. Save outputs ──
    h5_path = out_dir / "spin_integrals.h5"
    with h5py.File(h5_path, "w") as h5f:
        h5f.create_dataset(
            "energy_core_emb", data=np.array([energy_core_emb_H], dtype=np.float64)
        )
        h5f.create_dataset(
            "hcore_spin_mo_emb", data=np.asarray(hcore_spin_mo_emb, dtype=np.float64)
        )
        h5f.create_dataset(
            "eri_spin_mo", data=np.asarray(eri_spin_mo, dtype=np.float64)
        )
        h5f.create_dataset(
            "hcore_spin_mo_std", data=np.asarray(hcore_spin_mo_std, dtype=np.float64)
        )
        h5f.create_dataset(
            "energy_core_std", data=np.array([energy_core_std], dtype=np.float64)
        )
        h5f.create_dataset(
            "fermionic_hf_state_emb", data=np.asarray(fermionic_hf_state, dtype=bool)
        )
        h5f.create_dataset(
            "embedding_potential_MO", data=np.asarray(emb_MO, dtype=np.float64)
        )
        h5f.create_dataset(
            "embedding_potential_MO_shift",
            data=np.array([emb_MO_shift], dtype=np.float64),
        )
        h5f.create_dataset(
            "dm_loc_act_MO", data=np.asarray(dm_loc_act_MO, dtype=np.float64)
        )
        h5f.create_dataset(
            "emb_core_ao", data=np.asarray(emb_core_ao, dtype=np.float64)
        )
        # Exact formula data
        h5f.create_dataset("cas_mo_coeff", data=np.asarray(C_cas, dtype=np.float64))
        h5f.create_dataset(
            "dm_loc_env_ao", data=np.asarray(dm_loc_env_tot, dtype=np.float64)
        )
        if dm_loc_act.ndim == 3:
            h5f.create_dataset(
                "dm_loc_act_ao_alpha", data=np.asarray(dm_loc_act[0], dtype=np.float64)
            )
            h5f.create_dataset(
                "dm_loc_act_ao_beta", data=np.asarray(dm_loc_act[1], dtype=np.float64)
            )
        else:
            h5f.create_dataset(
                "dm_loc_act_ao", data=np.asarray(dm_loc_act, dtype=np.float64)
            )
        h5f.attrs["ncas"] = int(ncas)
        h5f.attrs["nelec_alpha"] = int(nelec_cas[0])
        h5f.attrs["nelec_beta"] = int(nelec_cas[1])
        h5f.attrs["n_qubits_jw"] = int(2 * ncas)
        h5f.attrs["ncore"] = int(ncore_elec)
        h5f.attrs["basis"] = args.basis
        h5f.attrs["xc_cheap"] = args.xc
        h5f.attrs["xc_active"] = args.xc_active
        h5f.attrs["mo_source"] = args.mo_source
        h5f.attrs["charge_subsystem"] = int(charge_sub)
    logging.info("Saved: %s", h5_path)

    for name, H in [("H_emb", H_emb), ("H_std", H_std)]:
        p = out_dir / f"{name}.json"
        with open(p, "w") as f:
            json.dump(H, f)

    ao_mode = (
        "full"
        if all_full
        else ("all_2p" if len(core_atom_set) == 0 else "core_full_ring_2p")
    )
    embedding_info = json_safe(
        {
            "label": args.label,
            "ncas": ncas,
            "cas_MO_idx": cas_mo_idxs.tolist(),
            "cas_orbital_source": args.mo_source,
            "nelec_cas": list(nelec_cas),
            "ncore": ncore_elec,
            "avas_threshold_global": AVAS_THRESHOLD,
            "avas_threshold_embedded": AVAS_THRESHOLD_EMB,
            "target_qubits": TARGET_QUBITS,
            "actual_qubits": 2 * ncas,
            "active_atom_indices": ACTIVE_ATOM_INDICES,
            "core_atom_indices": sorted(core_atom_set)
            if not all_full
            else ACTIVE_ATOM_INDICES,
            "ao_mode": ao_mode,
            "basis": args.basis,
            "xc_cheap": args.xc,
            "xc_active": args.xc_active,
            "mu_val": args.mu_val,
            "global_scf_converged": bool(global_scf.converged),
            "emb_scf_converged": bool(emb_scf.converged),
            "npz_file": args.npz,
            "chk_file": str(chk_path),
            "energies": {
                "E_DFT_cheap": E_DFT_cheap,
                "E_act_expen": E_act_expen,
                "E_full_linearized": E_full_lin,
                "E_full_exact": E_full_exact,
                "linearization_error_kcal": lin_error_kcal,
                "E_DFT_mixed": E_DFT_mixed,
                "E_DFT_of_high": E_DFT_of_high,
                "e_env_elec": e_env_elec,
                "e_act_elec": e_act_elec,
                "two_e_cross": two_e_cross,
                "j_cross": j_cross,
                "xc_cross": xc_cross,
                "E_nuc": E_nuc,
                "E_dft_reconstructed": E_dft_reconstructed,
                "E_env_cheap": E_env_cheap,
                "E_act_cheap": E_act_cheap,
                "E_cross": E_cross,
                "correction_linearized": correction_lin,
                "E_DFT_det_from_CAS": E_DFT_det,
                "E_DFT_det_emb_from_CAS": E_DFT_det_emb,
                "E_CAS_HF_from_CAS": E_CAS_HF,
                "E_total_DFT_in_DFT": E_total_DFT,
                "E_total_DFT_det_in_DFT": E_total_DFT_det,
                "E_total_CAS_HF_in_DFT": E_total_CAS_HF,
                "correction_MO_DFT_det": correction_MO,
                "cas_hf_improvement_kcal": cas_hf_improvement,
                "cas_hf_converged": bool(mf_cas.converged),
            },
            "diagnostics": {
                "dm_diff_norm": float(dm_diff_norm),
                "dm_low_norm": float(dm_low_norm),
                "dm_ratio": float(dm_diff_norm / dm_low_norm),
                "perturbative": bool(dm_diff_norm / dm_low_norm < 0.3),
                "n_act_electrons": float(n_act),
                "n_env_electrons": float(n_env),
                "dft_recon_error_Ha": float(recon_err),
            },
            "avas_scan_global": avas_scan,
            "avas_scan_embedded": avas_scan_emb,
        }
    )
    info_path = out_dir / "embedding_info.json"
    with open(info_path, "w") as f:
        json.dump(embedding_info, f, indent=2)

    csv_path = out_dir / "energy_summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "label",
                "xc_global",
                "xc_active",
                "E_DFT_Ha",
                "E_exact_Ha",
                "E_linearized_Ha",
                "lin_error_kcal",
                "dm_ratio",
                "ncas",
                "qubits",
                "avas_threshold",
            ]
        )
        w.writerow(
            [
                args.label,
                args.xc,
                args.xc_active,
                f"{E_DFT_cheap:.12f}",
                f"{E_full_exact:.12f}",
                f"{E_full_lin:.12f}",
                f"{lin_error_kcal:.4f}",
                f"{dm_diff_norm / dm_low_norm:.4f}",
                ncas,
                2 * ncas,
                f"{AVAS_THRESHOLD:.5f}",
            ]
        )

    t_elapsed = time.time() - t_start
    logging.info("=" * 60)
    logging.info("DONE in %.1f s", t_elapsed)
    logging.info("  Active: ROKS/%s  Global: ROKS/%s", args.xc_active, args.xc)
    logging.info("  E_DFT:       %.10f Ha", E_DFT_cheap)
    logging.info(
        "  E_exact:     %.10f Ha  (%+.2f kcal vs DFT)",
        E_full_exact,
        (E_full_exact - E_total_DFT) * 627.509,
    )
    logging.info(
        "  E_linearized:%.10f Ha  (%+.2f kcal vs DFT)",
        E_full_lin,
        (E_full_lin - E_total_DFT) * 627.509,
    )
    logging.info("  lin error:   %.2f kcal/mol", lin_error_kcal)
    logging.info("=" * 60)


if __name__ == "__main__":
    main()
