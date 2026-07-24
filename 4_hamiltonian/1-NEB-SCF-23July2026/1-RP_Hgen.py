import argparse
from pyscf import gto, scf, lo, qmmm
from pyscf.tools.molden import dump_scf
# from gpu4pyscf import qmmm


import numpy as np
import os
import logging 
import json


max_memory = 190_000 # memory in Mb
cheap_xc = "B3LYP"
basis_set = "def2svp"


cwd = os.getcwd()
geom_dir = os.path.join(cwd, "optimized_RtoP")


parser = argparse.ArgumentParser()
parser.add_argument("-i","--index", type=int,
                    help="get mol idx")
args = parser.parse_args()
arr_idx = int(args.index) 


xyz_files_SCF  = [
    ("R_traj.xyz",  "RKS"),
    ("TS_traj.xyz", "RKS"),
    ('P_traj.xyz',  "RKS"),
    
    ("R_traj.xyz",  "RHF"),
    ("TS_traj.xyz", "RHF"),
    ('P_traj.xyz',  "RHF"),

    ]

xyz_file = xyz_files_SCF[arr_idx][0]
SCF_type = xyz_files_SCF[arr_idx][1]

OUTPUT_DIR = os.path.join(cwd, f"global_{SCF_type}_chk_files")
os.makedirs(OUTPUT_DIR, exist_ok=True)

subname = xyz_file.split(".")[0]

logging.basicConfig(filename=os.path.join(OUTPUT_DIR, f'{subname}.log'),
                    filemode='w', 
                    level=logging.INFO)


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



if SCF_type == "RKS":
    mf = scf.RKS(mol, cheap_xc) 
elif SCF_type == "RHF":
    mf = scf.RHF(mol) 

mf = qmmm.mm_charge(mf,
                   mm_coords_angstrom, 
                   mm_charges_e, 
                   unit="A")

logging.info(f"nao: {mf.mol.nao:>5}")
if SCF_type == "RKS":
    logging.info(f"xc: {mf.xc:>5}")
logging.info(f"type: {str(type(mf)):>5}")

logging.info(f"nao: {mf.mol.nao:>5}")
logging.info(f"nelec_alph: {mf.mol.nelec[0]:>5}")
logging.info(f"nelec_beta: {mf.mol.nelec[1]:>5}")
logging.info(f"spin (2S) : {mf.mol.spin:>5}")

## run SCF
mf.chkfile     = os.path.join(OUTPUT_DIR, f"{subname}_{SCF_type}.chk")
mf.max_cycle   = 500
mf.verbose     = 1
mf.kernel()

logging.info(f"SCF converged: {mf.converged :>5}")
max_stab_iter = 4
stab_iter = 0
new_C, _, internal_stab, _ = mf.stability(internal=True, return_status=True)
while not (mf.converged and internal_stab):
    if stab_iter>max_stab_iter:
        break
    else:
        dm_new = mf.make_rdm1(new_C, mf.mo_occ)
        new_C, _, internal_stab, _ = mf.stability(internal=True, return_status=True)
        stab_iter+=1

logging.info(f"SCF converged after stability:{mf.converged:>5}")
logging.info(f"internal stability: {internal_stab:>5}")
logging.info(f"internal iter: {stab_iter:>5}")

mf.dump_chk(os.path.join(OUTPUT_DIR, f"{subname}_{SCF_type}_stability.chk"))

## get orbital output!
dump_scf(mf, os.path.join(OUTPUT_DIR, f"{subname}_{SCF_type}_stability_ORBS.molden"))

## localize the orbitals
S = mf.get_ovlp()

C_can_occ = mf.mo_coeff[:, mf.mo_occ>0]
C_can_vir = mf.mo_coeff[:, mf.mo_occ==0]

pipmez_occ = lo.PipekMezey(mf.mol, C_can_occ)
C_loc_occ = pipmez_occ.kernel()

pipmez_vir = lo.PipekMezey(mf.mol, C_can_vir)
C_loc_vir = pipmez_vir.kernel() 


C_loc = np.hstack((C_loc_occ, C_loc_vir))
assert np.allclose(C_loc.conj().T @ S @ C_loc, np.eye(S.shape[0])), "orbitals not orthogonal"
mf.mo_coeff = C_loc
final_chk = os.path.join(OUTPUT_DIR, f"{subname}_{SCF_type}_loc.chk")
mf.dump_chk(final_chk)

## get orbital output!
dump_scf(mf, os.path.join(OUTPUT_DIR, f"{subname}_{SCF_type}_loc_ORBS.molden"))

## sanity check when lading .chk file!
mol_load = scf.chkfile.load_mol(final_chk)

if SCF_type == "RKS":
    mf_load = scf.RKS(mol_load, cheap_xc)
elif SCF_type == "RHF":
    mf_load = scf.RHF(mol_load)

mf_load.__dict__.update(scf.chkfile.load(final_chk, "scf"))
assert np.isclose(mf_load.e_tot, mf.e_tot), "energy wrong"
assert np.allclose(mf_load.mo_coeff, C_loc), "MOs wrong"

