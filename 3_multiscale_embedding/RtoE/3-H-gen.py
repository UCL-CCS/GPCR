import h5py
from nbed.hamiltonian import build_molecular_H, qubit_op_to_dict
import argparse
import os
import json
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("-i","--index", type=int,
                    help="get mol idx")
args = parser.parse_args()
arr_idx = int(args.index) 

subnames = ["R_free", "T1_restr", "TH_restr", "E_free"]
subname  = subnames[arr_idx] 

cwd = os.getcwd()
sub_dir = os.path.join(cwd, f"global_{subname}")
integral_file = os.path.join(sub_dir, f"spin_integrals_{subname}.h5")

output_dir = os.path.join(cwd, f"H_data_{subname}")
os.makedirs(output_dir, exist_ok=True)


with h5py.File(integral_file, 'r') as f:
    # print(f.keys())
    e_global_dft = f['e_global_dft'][()]
    e_hf_in_dft = f['e_hf_in_dft'][()]
    e_dft_in_dft = f['e_dft_in_dft'][()]

    eri_spin = f['eri_spin'][()]
    h1e_spin = f['h1e_spin'][()]
    energy_shift = f['energy_shift'][()]


    mo_cas_idxs = f['mo_cas_idxs'][()]
    ncas = f['ncas'][()]
    nelecas = f['nelecas'][()]


cas_state = np.zeros(2*ncas, dtype=int)
cas_state[0::2][:nelecas[0]]=1
cas_state[1::2][:nelecas[1]]=1

meta_data = {
    "e_global_dft": float(e_global_dft),
    "e_hf_in_dft": float(e_hf_in_dft),
    "e_dft_in_dft": float(e_dft_in_dft),

    "ncas": int(ncas),
    "nelecas": (int(nelecas[0]), int(nelecas[1])),
}

H_data = {
    "Hq": qubit_op_to_dict(build_molecular_H(energy_shift, h1e_spin, eri_spin)),
    "psi_ref": cas_state.tolist(),
    
}

outpath1 = os.path.join(output_dir, f"{subname}_H_data.json")
with open(outpath1, "w") as fout1:
    json.dump(H_data, fout1)

outpath2 = os.path.join(output_dir,  f"{subname}_meta_data.json")
with open(outpath2, "w") as fout2:
    json.dump(meta_data, fout2)


