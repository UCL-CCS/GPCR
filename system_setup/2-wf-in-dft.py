import json
import logging
import os
import argparse
import warnings
import h5py
import numpy

import sys
sys.path.insert(0, "/home/lex/Documents/code/codebases/gpu4pyscf")

import sys
sys.path.insert(0, "/home/lex/Documents/code/codebases/gpu4pyscf")

import nbed.backend
nbed.backend.set_backend(use_gpu=True)
import cupy as np
from gpu4pyscf import qmmm


from pyscf import ao2mo, scf, gto, dft
from pyscf import qmmm as qmmm_std

from nbed.act_env_space import lowdin_populations, orbital_spread
from nbed.cas_space import (report_cas_orbitals, select_cas_by_mp2_no,
                            valence_virtual_rotation)
from nbed.emb_scf import EmbedSCF
from nbed.hamiltonian import build_spin_integrals


max_memory_MB = 100_000 

target_atoms = [
            # O-H jump
            ("O", 98-1), 
            ("H", 99-1),

            # stabilizing N
            ('N', 63-1),

            # C attack site
            ("C", 90-1),

            # C=O ester
            ("O", 91-1),
            
            # N amide
            ("N", 92-1),

            # water attack (hydrolysis)
            ("O", 140-1),
            ("H", 141-1),
        ]

_, FRAGMENT_atm_idx = zip(*target_atoms)
FRAGMENT_atm_idx = numpy.array(FRAGMENT_atm_idx)

MAX_SPREAD = 3.0 # Bohr

## the occupied Lowdin populations on these 8 atoms fall into three groups: 13 orbitals
## above 0.87, 8 more between 0.49 and 0.64 (bonds shared with the environment), then a
## cliff to ~0.03. 21 keeps the fragment and its bonds and stops before the cliff; the
## total occupied population on the fragment is only ~17.3, so more than this is asking
## for orbitals the target atoms do not hold.
N_OCC_FRAG = 13           # fragment occupied orbitals 
N_VIR_FRAG = 13           # only defines the embedding block; the CAS is chosen later

MU_VAL = 1e6
HUZ_SHIFT = 1e3

# =========================== the active space ===========================
N_CAS_OCC = 13            # active occupied; the other N_OCC_FRAG - N_CAS_OCC become frozen core
N_CAS_VIR = 13            # requested active virtuals, capped below by the valence space
N_POOL = N_CAS_VIR      # requested screening pool, capped below by the valence space

## The fragment's minimal valence space has rank 26 and the occupied orbitals already use
## most of it, so only a handful of virtuals carry valence character to be ranked by.
## Past that the weights are exactly zero and which virtuals the pool takes is decided by
## round-off, which is not reproducible between geometries, so N_POOL is reduced at
## runtime to what the valence space can actually order.
##
## N_CAS_VIR is pinned rather than reduced, because the target is a fixed
## CAS(26e, 26o) = 52 qubit Hamiltonian and R, TS and P have to share one CAS size for
## their energies to be comparable. Set to None to let the valence space choose instead.
## Valence weight only decides what enters the pool; the CAS virtuals themselves are
## picked out of it by MP2 natural occupation, so check sel.cas_natural_occ in the log:
## trailing values near 1e-5 mean the last few orbitals are padding.
FORCE_CAS_VIR = 13

N_ACT_OCC = N_OCC_FRAG if N_CAS_OCC is None else N_CAS_OCC   # None means "keep them all"
N_FROZEN_CORE = N_OCC_FRAG - N_CAS_OCC

basis_set = "def2svp"
XC_dft_in_dft = "B3LYP"

MAX_CYCLE = 75
CONV_TOL = 1e-8
DFT_IN_DFT_TOL = 1e-6     # huzinaga is exact; anything above this is a broken partition


parser = argparse.ArgumentParser()
parser.add_argument("-i","--index", type=int,
                    help="get mol idx")
args = parser.parse_args()
arr_idx = int(args.index) 

cwd = os.getcwd()
geom_dir = os.path.join(cwd, "optimized_RtoP_NEB")

xyz_files = sorted([xyz for xyz in os.listdir(geom_dir) if xyz.endswith(".xyz")])
xyz_file  = xyz_files[arr_idx]
subname = xyz_file.split("_")[0]

xyz_path = os.path.join(geom_dir, xyz_file)
in_out_dir = os.path.join(cwd, f"global_{subname}")
chk_file  = os.path.join(in_out_dir, f"{subname}_RKS_loc.chk")
os.makedirs(in_out_dir, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(in_out_dir, f"wf_in_dft{subname}.log"),
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    force=True,
)
logging.getLogger().addHandler(logging.StreamHandler())

## select_cas_by_mp2_no reports an over-large pool through warnings.warn, which would
## otherwise land in the slurm .err file and never reach the run log
logging.captureWarnings(True)
warnings.simplefilter("always")

### use E environment!
json_env_path = os.path.join(geom_dir, f"E_free.json")
npz_env_path  = os.path.join(geom_dir, f"E_free.npz")
with open(json_env_path, "r") as infile:
    json_data = json.load(infile)
numpy_data = numpy.load(npz_env_path)

mm_charges_e = numpy_data['mm_charges_e']
mm_coords_angstrom = numpy_data['mm_coords_angstrom']

def add_QMMM_region(pyscf_scf_obj):
    pyscf_scf_obj = qmmm.mm_charge(pyscf_scf_obj,
                mm_coords_angstrom, 
                mm_charges_e, 
                unit="A")
    return pyscf_scf_obj


## load global SCF
## the chkfile stores only mol / e_tot / mo_coeff / mo_energy / mo_occ, so xc, max_cycle
## and conv_tol have to be restated here. Left at the RKS default the functional would
## silently be LDA,VWN while 1-global.py ran B3LYP, and every quantity EmbedSCF derives
## from global_dft (G_emb_ao, E_env, E_cross) would belong to the wrong functional.
mol = scf.chkfile.load_mol(chk_file)
global_dft = dft.RKS(mol, xc=XC_dft_in_dft)
global_dft.__dict__.update(scf.chkfile.load(chk_file, "scf"))
global_dft.max_cycle = MAX_CYCLE
global_dft.conv_tol = CONV_TOL
global_dft.verbose = 4
global_dft.max_memory = max_memory_MB
global_dft.xc = "B3LYP"
global_dft = global_dft.to_gpu()
global_dft = add_QMMM_region(global_dft)
C_loc = np.asarray(global_dft.mo_coeff)

logging.info(f"loaded {chk_file}")
logging.info(f"  xc {global_dft.xc}   nao {mol.nao}   nmo {C_loc.shape[1]}   "
             f"nelec {mol.nelec}   charge {mol.charge}   e_tot {global_dft.e_tot:.10f}")
assert C_loc.shape[1] == mol.nao, "number of MOs differs from nao"


_, pop = lowdin_populations(mol, C_loc, FRAGMENT_atm_idx, drop_core_1s=True)
pop = np.asarray(pop)
eligible = np.asarray(orbital_spread(mol, C_loc) <= MAX_SPREAD )
occ_pool = np.where((global_dft.mo_occ > 0) & eligible)[0]
vir_pool = np.where((global_dft.mo_occ == 0) & eligible)[0]

pick_occ = np.sort(occ_pool[np.argsort(-pop[occ_pool])[:N_OCC_FRAG]])
pick_vir = np.sort(vir_pool[np.argsort(-pop[vir_pool])[:N_VIR_FRAG]])
## slicing a short array is silent, so the fragment would just come out smaller
assert len(pick_occ) == N_OCC_FRAG, (
    f"only {len(pick_occ)} of {N_OCC_FRAG} occupied orbitals survive MAX_SPREAD")
assert len(pick_vir) == N_VIR_FRAG, (
    f"only {len(pick_vir)} of {N_VIR_FRAG} virtual orbitals survive MAX_SPREAD")
active = np.concatenate([pick_occ, pick_vir])
environment = np.setdiff1d(np.arange(mol.nao), active)

logging.info(f"occupied populations on {FRAGMENT_atm_idx}, all {int((global_dft.mo_occ > 0).sum())} of them:")
logging.info(f"  {np.round(pop[global_dft.mo_occ > 0], 3)}")
logging.info(f"\nfragment occupied  {pick_occ}   populations {np.round(pop[pick_occ], 3)}")
logging.info(f"left to environment: populations "
      f"{np.round(np.sort(pop[np.setdiff1d(np.where(global_dft.mo_occ > 0)[0], pick_occ)])[::-1], 3)}")
logging.info(f"\n-> fragment keeps {2 * N_OCC_FRAG} of {mol.nelectron} electrons")
## the total occupied population on the target atoms caps how many orbitals can honestly
## be called fragment: asking for more than this forces environment orbitals into the
## active block at near-zero population
logging.info(f"total occupied population on the fragment: {pop[global_dft.mo_occ > 0].sum():.2f}"
             f"   (orbitals with pop > 0.8: {int((pop[global_dft.mo_occ > 0] > 0.8).sum())}, "
             f"> 0.5: {int((pop[global_dft.mo_occ > 0] > 0.5).sum())})")
logging.info(f"weakest selected occupied population: {pop[pick_occ].min():.3f}, "
             f"strongest rejected: "
             f"{pop[np.setdiff1d(np.where(global_dft.mo_occ > 0)[0], pick_occ)].max():.3f}")


##
emb = EmbedSCF(global_dft, active, 
               environment, C_loc, 
               global_dft.mo_occ,
               global_dft.get_ovlp(),
                   max_memory_MB,
                   mu_val=MU_VAL)


e_dft_in_dft, emb_dft, emb_corr_dft, \
    env_cols_dft, env_plus_corr_dft = emb.build_emb_dft(XC_dft_in_dft,
                                                        proj_type="huz", 
                                                        huz_level_shift=HUZ_SHIFT,
                                                        scf_modify_function=add_QMMM_region)

emb.check_embedding(emb_dft.mo_coeff, emb_dft.mo_occ,
                     emb_dft.mo_energy, emb_dft.get_ovlp(),
                       "DFT-in-DFT")
exactness_err = e_dft_in_dft - global_dft.e_tot
logging.info(f"\nDFT-in-DFT        = {e_dft_in_dft:.10f}")
logging.info(f"global DFT        = {global_dft.e_tot:.10f}")
logging.info(f"difference        = {exactness_err:+.3e}   <- huzinaga is exact, this must be ~0")
logging.info(f"subsystem nelec   = {emb_dft.mol.nelec}   charge {emb_dft.mol.charge}")
# assert emb_dft.converged, "the DFT-in-DFT embedded SCF did not converge"
logging.info(f"DFT-in-DFT converged {emb_dft.converged}")
assert abs(exactness_err) < DFT_IN_DFT_TOL, (
    f"DFT-in-DFT misses global DFT by {exactness_err:.3e} Ha; the partition, the "
    "projector or the global functional is wrong, so nothing downstream is meaningful")


e_hf_in_dft, emb_hf, emb_corr_hf, env_cols_hf, env_plus_corr_hf = emb.build_emb_hf(
                        proj_type="huz", huz_level_shift=HUZ_SHIFT,
                        scf_modify_function=add_QMMM_region
                    )

emb.check_embedding(emb_hf.mo_coeff, emb_hf.mo_occ, emb_hf.mo_energy, emb_hf.get_ovlp(), "HF-in-DFT")
logging.info(f"\nHF-in-DFT        = {e_hf_in_dft:.10f}")
logging.info(f"subsystem nelec  = {emb_hf.mol.nelec}")
# assert emb_hf.converged, "the HF-in-DFT embedded SCF did not converge"
logging.info(f"HF-in-DFT converged {emb_hf.converged}")

### is the MP2 screening pool meaningful? (notebook 4, section 4)
## the fragment valence projector has the rank of the fragment's minimal valence space,
## and the occupied orbitals already use most of it up. Past the remaining rank the
## weights are exactly zero, so which virtuals the pool takes is decided by round-off
## and the CAS stops being reproducible between geometries.
vir_safe = np.setdiff1d(np.where(emb_hf.mo_occ == 0)[0], env_cols_hf)
_, valence_weights, _ = valence_virtual_rotation(emb_hf.mol, emb_hf.mo_coeff[:, vir_safe],
                                                 FRAGMENT_atm_idx)
valence_weights = np.asarray(valence_weights)
n_orderable = int((valence_weights > 1e-6).sum())
n_substantial = int((valence_weights > 0.01).sum())
logging.info(f"\n{len(vir_safe)} environment-free virtuals; fragment valence weight, descending:")
logging.info(f"  {np.round(valence_weights[:max(N_POOL, 20)], 4)}")
logging.info(f"  {n_substantial} carry real valence character (> 0.01)")
logging.info(f"  {n_orderable} are orderable at all (> 1e-6); beyond that it is round-off")

## shrink the request to what the valence space can actually order
n_pool_use = min(N_POOL, n_orderable)
n_cas_vir_use = min(N_CAS_VIR, n_substantial, n_pool_use)
if FORCE_CAS_VIR is not None:
    n_cas_vir_use = FORCE_CAS_VIR
    n_pool_use = max(n_pool_use, n_cas_vir_use)
logging.info(f"  requested N_POOL {N_POOL} / N_CAS_VIR {N_CAS_VIR}"
             f"  ->  using n_pool_use {n_pool_use} / n_cas_vir_use {n_cas_vir_use}"
             f"{'  (FORCE_CAS_VIR)' if FORCE_CAS_VIR is not None else ''}")
logging.info(f"  CAS will be ({2 * N_CAS_OCC}e, {N_CAS_OCC + n_cas_vir_use}o) "
             f"= {2 * (N_CAS_OCC + n_cas_vir_use)} qubits")
logging.info("  >>> R, TS and P must agree on n_cas_vir_use; if they do not, set "
             "FORCE_CAS_VIR to the smallest and rerun all three")
assert n_cas_vir_use >= 1, "the fragment valence space supports no CAS virtuals at all"

#### active space!
sel = select_cas_by_mp2_no(emb_hf, FRAGMENT_atm_idx, n_cas_vir=n_cas_vir_use, n_cas_occ=N_CAS_OCC,
                           n_pool=n_pool_use, env_cols=env_cols_hf, ovlp=emb_hf.get_ovlp())

occ_cols = np.where(emb_hf.mo_occ > 0)[0]
frozen_core = np.setdiff1d(occ_cols, sel.cas_occ_cols)

logging.info(f"all {len(occ_cols)} fragment occupied orbitals, ranked by MP2 depletion:")
logging.info(f"  natural occupations {np.round(sel.fragment_natural_occ, 5)}")
logging.info(f"  -> active in the CAS  : columns {sel.cas_occ_cols}, occupations "
      f"{np.round(sel.fragment_natural_occ[:N_ACT_OCC], 5)}")
if N_FROZEN_CORE:
    logging.info(f"  -> frozen HF core     : columns {frozen_core}, occupations "
          f"{np.round(sel.fragment_natural_occ[N_ACT_OCC:], 5)}")
else:
    logging.info("  -> frozen HF core     : none, every fragment occupied orbital stays active")
logging.info(f"\nCAS virtuals              : {sel.cas_vir_cols}   MP2 natural occ "
      f"{np.round(sel.cas_natural_occ, 5)}")
logging.info(f"\nCAS({sel.nelecas[0] + sel.nelecas[1]}e, {sel.ncas}o), columns {sel.mo_cas_idxs}")
assert not np.intersect1d(sel.mo_cas_idxs, env_cols_hf).size, "CAS contains an environment orbital"

logging.info(f"\n{report_cas_orbitals(emb_hf.mol, sel.c_full[:, sel.mo_cas_idxs], FRAGMENT_atm_idx, N_ACT_OCC, mo_energy=emb_hf.mo_energy[sel.mo_cas_idxs],
                                       occ_no=sel.cas_natural_occ)}")


ecore, h1e, eri = emb.get_mo_integrals(emb_hf, sel.c_full, sel.ncas, sel.nelecas,
                                       mo_cas_idxs=sel.mo_cas_idxs)
h1e_spin, eri_spin = build_spin_integrals(h1e, eri, sel.ncas)

## Check ecore against a quantity we already know, and repair it if this build of nbed
## seeds get_mo_integrals' CASCI from a plain Mole.
##
## The determinant [frozen core + every CAS-occupied orbital] IS the embedded HF
## determinant, because select_cas_by_mp2_no only rotates inside the occupied block, so
## rebuilding its energy from the CAS integrals has to return emb_hf.e_tot. A CASCI
## seeded from emb.mol_act takes energy_nuc from a plain Mole and so drops the QM nuclei
## <-> MM charge term (~150 Ha here, and geometry dependent, so it would wreck the R/TS/P
## profile); a CASCI seeded from emb_hf already carries it. This tells the two apart
## instead of assuming, and doubles as a check that the frozen core is folded in right.
n_occ_cas = sel.nelecas[0]
eri_s1 = ao2mo.restore(1, eri, sel.ncas)
o = slice(0, n_occ_cas)
e_ref_det = (ecore + 2 * numpy.trace(h1e[o, o])
             + 2 * numpy.einsum("iijj->", eri_s1[o, o, o, o])
             - numpy.einsum("ijji->", eri_s1[o, o, o, o]))
ecore_repair = emb_hf.e_tot - e_ref_det
nuc_mm_term = emb_hf.energy_nuc() - emb.mol_act.energy_nuc()

logging.info(f"\nreference determinant from the CAS integrals = {e_ref_det:.10f}")
logging.info(f"embedded HF energy                           = {emb_hf.e_tot:.10f}")
logging.info(f"mismatch                                     = {ecore_repair:+.3e}")
logging.info(f"QM nuclei <-> MM term                        = {nuc_mm_term:+.10f}")
assert abs(ecore_repair) < 1e-6 or abs(ecore_repair - nuc_mm_term) < 1e-6, (
    f"ecore is off by {ecore_repair:.6e} Ha, which is neither zero nor the QM/MM nuclear "
    f"term {nuc_mm_term:.6e}; something other than the CASCI seed is wrong")
if abs(ecore_repair) < 1e-6:
    logging.info("ecore already carries the QM/MM nuclear term (CASCI seeded from emb_hf)")
else:
    logging.info("ecore was missing the QM/MM nuclear term (CASCI seeded from a plain "
                 "Mole); repairing it")

ecore_total = ecore + ecore_repair
energy_shift = env_plus_corr_hf + ecore_total

logging.info(f"\necore (from get_mo_integrals) = {ecore:.10f}")
logging.info(f"ecore after the check        = {ecore_total:.10f}")
logging.info(f"env + embedding corrections  = {env_plus_corr_hf:.10f}")
logging.info(f"total constant to add to the CAS Hamiltonian = {energy_shift:.10f}")

# Hq = build_molecular_H(energy_shift, h1e_spin, eri_spin)
## save integral data!
output_file = os.path.join(in_out_dir, f"spin_integrals_{subname}.h5" )
with h5py.File(output_file, 'w') as h5file:
    # Create datasets in the HDF5 file
    h5file.create_dataset('h1e_spin', data=h1e_spin)
    h5file.create_dataset('eri_spin', data=eri_spin)

    ## the only constant downstream should use: E_total = <H_cas> + energy_shift
    h5file.create_dataset('energy_shift', data=float(energy_shift))
    h5file.create_dataset('ecore', data=float(ecore_total))
    h5file.create_dataset('ecore_raw', data=float(ecore))
    h5file.create_dataset('ecore_repair', data=float(ecore_repair))
    h5file.create_dataset('nuc_mm_term', data=float(nuc_mm_term))
    h5file.create_dataset('env_plus_corr_hf', data=env_plus_corr_hf)

    h5file.create_dataset('mo_cas_idxs', data=sel.mo_cas_idxs.get())
    h5file.create_dataset('C_cas', data=sel.c_full.get())
    h5file.create_dataset('nelecas', data=sel.nelecas)

    h5file.create_dataset('cas_occ_cols', data=sel.cas_occ_cols.get())
    h5file.create_dataset('hf_emb_full', data=emb_hf.mo_occ.get())

    h5file.create_dataset('cas_ref', data=emb_hf.mo_occ[sel.cas_occ_cols].get())
    h5file.create_dataset('cas_natural_occ', data=sel.cas_natural_occ.get())
    

    ## the effective CAS sizes, so R/TS/P can be checked for consistency afterwards
    h5file.create_dataset('ncas', data=int(sel.ncas))
    h5file.create_dataset('n_cas_vir_use', data=n_cas_vir_use)
    h5file.create_dataset('n_pool_use', data=n_pool_use)
    h5file.create_dataset('n_occ_frag', data=N_OCC_FRAG)

    ## reference energies, so a downstream solver can be checked without rerunning this
    h5file.create_dataset('e_hf_in_dft', data=float(e_hf_in_dft))
    h5file.create_dataset('e_dft_in_dft', data=float(e_dft_in_dft))
    h5file.create_dataset('e_global_dft', data=float(global_dft.e_tot))

logging.info(f"\nwrote {output_file}")
logging.info("Finished calculation")
