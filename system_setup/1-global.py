import json
import logging
import os
import argparse
import numpy as np
from pyscf import gto, scf, dft, qmmm, lo


max_memory = 190_000  # memory in Mb

max_workers = None

cheap_xc = "B3LYP"
basis_set = "def2svp"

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

OUTPUT_DIR = os.path.join(cwd, f"global_{subname}")
os.makedirs(OUTPUT_DIR, exist_ok=True)


logging.basicConfig(
    filename=os.path.join(OUTPUT_DIR, f"global_{subname}.log"),
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    force=True,
)
logging.getLogger().addHandler(logging.StreamHandler())

### use E environment!
json_env_path = os.path.join(geom_dir, f"E_free.json")
npz_env_path  = os.path.join(geom_dir, f"E_free.npz")
with open(json_env_path, "r") as infile:
    json_data = json.load(infile)
numpy_data = np.load(npz_env_path)

mm_charges_e = numpy_data['mm_charges_e']
mm_coords_angstrom = numpy_data['mm_coords_angstrom']


xyz_path = os.path.join(geom_dir, xyz_file)
assert os.path.isfile(xyz_path)
mol  = gto.M(atom=xyz_path, 
                max_memory=max_memory,
                basis=basis_set,
                charge=-1,
                spin=0).build()


## legacy from geometry optimization (useful for reference)
# active_atoms = np.array([
#     63,64,69,70,67,68,65,66,
#     60,61,62,58,59,56,57,54,170,55,
#     71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,
#     90,91,92,93,94,95,96,97,98,99,100,101,102,103,
#     104,105,106,107,108,109,125, 126,127,128,
#     140,141,142 #<-- water
# ], dtype=int) -1
# all_idxs = np.arange(0, mol.natm)
# frozen_atoms = np.setdiff1d(all_idxs, active_atoms)



mf = scf.RKS(mol, cheap_xc) #.to_gpu() # no denisty fitting!
mf = qmmm.mm_charge(mf,
                   mm_coords_angstrom, 
                   mm_charges_e, 
                   unit="A")

logging.info(f"nao: {mf.mol.nao:>10}")
logging.info(f"xc: {mf.xc:>10}")
logging.info("type:", type(mf))

logging.info(mf.mol.nao)
logging.info(mf.mol.nelec)
logging.info(mf.mol.spin)


## run SCF
mf.chkfile     = os.path.join(OUTPUT_DIR, f"{subname}_RKS.chk")
mf.max_cycle   = 500
mf.verbose     = 1
mf.kernel()

logging.info("SCF converged:", mf.converged)
max_stab_iter = 5
stab_iter = 0
new_C, _, internal_stab, _ = mf.stability(internal=True, return_status=True)
while not (mf.converged and internal_stab):
    if stab_iter>max_stab_iter:
        break
    else:
        dm_new = mf.make_rdm1(new_C, mf.mo_occ)
        new_C, _, internal_stab, _ = mf.stability(internal=True, return_status=True)
        stab_iter+=1

logging.info("SCF converged, internal stability, iter:", mf.converged, internal_stab, stab_iter)
mf.dump_chk(os.path.join(OUTPUT_DIR, f"{subname}_RKS_stability.chk"))

## localize the orbitals
S = mf.get_ovlp()

C_can_occ = mf.mo_coeff[:, mf.mo_occ>0]
C_can_vir = mf.mo_coeff[:, mf.mo_occ==0]

pipmez_occ = lo.PipekMezey(mf.mol, C_can_occ)
C_loc_occ = pipmez_occ.kernel()

pipmez_vir = lo.PipekMezey(mf.mol, C_can_vir)
C_loc_vir = pipmez_vir.kernel()


C_loc = np.hstack((C_loc_occ, C_loc_vir))
assert np.allclose(C_loc.T @ S @ C_loc, np.eye(S.shape[0])), "orbitals not orthogonal"
mf.mo_coeff = C_loc
final_chk = os.path.join(OUTPUT_DIR, f"{subname}_RKS_loc.chk")
mf.dump_chk(final_chk)


## sanity check when lading .chk file!
mol_load = scf.chkfile.load_mol(final_chk)
mf_load = scf.RKS(mol_load)
mf_load.__dict__.update(scf.chkfile.load(final_chk, "scf"))
assert np.isclose(mf_load.e_tot, mf.e_tot), "energy wrong"
assert np.allclose(mf_load.mo_coeff, C_loc), "MOs wrong"

logging.info("Finished calculation")
