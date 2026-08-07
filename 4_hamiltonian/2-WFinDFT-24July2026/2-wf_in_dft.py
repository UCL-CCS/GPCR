import os
from pyscf import gto, scf, qmmm, mcscf, ao2mo
import numpy as np
import matplotlib.pyplot as plt

from nbed.qsci.wf_embedding import get_mu_projector, get_embedding_potential
from nbed.qsci.ham_builder import build_integrals, build_molecular_H, qubit_op_to_dict
import json
import h5py
import argparse

max_memory = 190_000
ncas = 26 ## gives 52 qubit problem


def get_active_orbs(active_ao_idx, C, scf_obj, ncas):
    S = scf_obj.get_ovlp()
    S_inv = np.linalg.pinv(S)
    S_allA = S[:, active_ao_idx]        # (nao, n_active_aos)
    S_Aall = S[active_ao_idx, :]        # (n_active, nao)
    S_AA   = S[np.ix_(active_ao_idx, active_ao_idx)]
    P = S_inv @ S_allA @ np.linalg.pinv(S_AA) @ S_Aall
    overlap_psi_and_psi_act_ao = []
    for i in range(C.shape[1]):
        psi = C[:, i]
        psi_proj  = P @ psi # = P @ psi
        overlap_act = psi.conj().T @ S @ psi_proj
        overlap_psi_and_psi_act_ao.append(overlap_act)


    # Choose some occupied and some virtual orbitals
    nocc_active = ncas//2
    nvir_active = ncas - nocc_active

    occ_overlap = np.abs(overlap_psi_and_psi_act_ao)
    occ_overlap[scf_obj.mo_occ==0] = 0 ## zero virtual orbitals

    vir_overlap = np.abs(overlap_psi_and_psi_act_ao)
    vir_overlap[scf_obj.mo_occ>0] = 0 ## zero occ orbitals


    ## order by most important
    occ_idx_act = np.argsort(-occ_overlap)[:nocc_active]
    vir_idx_act = np.argsort(-vir_overlap)[:nvir_active]

    ## get all occupied and virtual indices
    occ_idxs_all = (scf_obj.mo_occ>0).nonzero()[0]
    vir_idxs_all = (scf_obj.mo_occ==0).nonzero()[0]

    core_idx = np.setdiff1d(occ_idxs_all, occ_idx_act)
    vir_idx  = np.setdiff1d(vir_idxs_all, vir_idx_act)

    ## get active and enviro indices
    active_idxs = np.concatenate([occ_idx_act, vir_idx_act])
    enviro_idxs = np.setdiff1d(np.arange(scf_obj.mol.nao), active_idxs)
    
    return active_idxs,enviro_idxs, core_idx, occ_idx_act, vir_idx_act, vir_idx

cwd = os.getcwd()


parser = argparse.ArgumentParser()
parser.add_argument("-i","--index", type=int,
                    help="get mol idx")
args = parser.parse_args()
arr_idx = int(args.index) 

subsystems = [
    ("R",  "RKS"),
    ("TS", "RKS"),
    ("P",  "RKS"),
    
    # ("R", "RHF"),
    # ("TS","RHF"),
    # ("P", "RHF"),

    ]
subsystem = subsystems[arr_idx][0]
SCF_type = subsystems[arr_idx][1]

OUTPUT_DIR = os.path.join(cwd,f"integrals_{SCF_type}")
os.makedirs(OUTPUT_DIR, exist_ok=True)


### use E environment!
geom_dir = os.path.join(cwd, "optimized_RtoP")
json_env_path = os.path.join(geom_dir, f"E_free.json")
npz_env_path  = os.path.join(geom_dir, f"E_free.npz")
with open(json_env_path, "r") as infile:
    json_data = json.load(infile)
numpy_data = np.load(npz_env_path)
mm_charges_e = numpy_data['mm_charges_e']
mm_coords_angstrom = numpy_data['mm_coords_angstrom']


## LOAD CHECKPOINT FILES
chk_dir = os.path.join(cwd, f"global_{SCF_type}_chk_files")

chk_file = os.path.join(chk_dir, f"{subsystem}_traj_{SCF_type}_loc.chk")
mol = scf.chkfile.load_mol(chk_file)
mol.max_memory = max_memory
global_scf = scf.RKS(mol)
global_scf.__dict__.update(scf.chkfile.load(chk_file, "scf"))

## add qm mm embedding!
global_scf = qmmm.mm_charge(global_scf,
                   mm_coords_angstrom, 
                   mm_charges_e, 
                   unit="A")

### Perform AVAS 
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


ao_labels = mol.ao_labels()
ao_list = []
for ao in ao_labels:
    idx, sym, orb = ao.split()
    if (sym, int(idx)) in target_atoms and orb.startswith(('2s', '2p', '3s')):
        ao_list.append(ao)

ao_idxs_of_interest = mol.search_ao_label(ao_list) 



active_idxs, enviro_idxs, core_idx, occ_idx_act, vir_idx_act, vir_idx = get_active_orbs(ao_idxs_of_interest, 
                                                                global_scf.mo_coeff, 
                                                                global_scf, 
                                                                ncas)
assert len(active_idxs) == ncas, "active idxs wrong"

## now build wf-in-dft terms
mo_occ_active = global_scf.mo_occ[active_idxs].astype(int)
C_active = global_scf.mo_coeff[:, active_idxs]

mo_occ_enviro = global_scf.mo_occ[enviro_idxs].astype(int)
C_enviro = global_scf.mo_coeff[:, enviro_idxs]

rdm_1_global = global_scf.make_rdm1(mo_coeff=global_scf.mo_coeff, mo_occ=global_scf.mo_occ)

dm_loc_act = global_scf.make_rdm1(mo_coeff=C_active, mo_occ=mo_occ_active)
dm_loc_env = global_scf.make_rdm1(mo_coeff=C_enviro, mo_occ=mo_occ_enviro)


## check densities and electron counts!
n_elec_act = np.trace(dm_loc_act @ global_scf.get_ovlp()) 
n_elec_env = np.trace(dm_loc_env @ global_scf.get_ovlp()) 
assert np.isclose(n_elec_act+n_elec_env, global_scf.mol.nelectron), "number of e- wrong"
assert np.allclose(rdm_1_global, dm_loc_act+dm_loc_env), "rdm1 wrong"



###
nelec_active = (int( (mo_occ_active>0).sum()),
                int( (mo_occ_active>1).sum()))
assert np.isclose(np.sum(nelec_active), n_elec_act), "number of e- wrong"

## build active subsystem 
charge_subsystem = global_scf.mol.nelectron - int(sum(nelec_active))

coords   =  global_scf.mol.atom_coords(unit='A')
atm_list = [ global_scf.mol.atom_pure_symbol(atm_idx) for atm_idx in range(global_scf.mol.natm)]
mol_act = gto.Mole(
                atom=zip(atm_list, coords), 
                unit='A',
                basis=global_scf.mol.basis,
                charge=charge_subsystem + global_scf.mol.charge,
                spin= nelec_active[0] - nelec_active[1],
                max_memory = max_memory, # memory in Mb
            ).build()


## can change functional there!
global_scf_act = scf.RKS(mol_act, xc=global_scf.xc)
global_scf_act = qmmm.mm_charge(global_scf_act,
                   mm_coords_angstrom, 
                   mm_charges_e, 
                   unit="A")

assert np.isclose(mol_act.nelectron, int(np.round(n_elec_act))), "number of e- wrong in active system"

# mu shift projector! 
mu_val = 1_000_000
C_loc_env_occ = C_enviro[:, mo_occ_enviro>0]
P_env_ao = get_mu_projector(C_loc_env_occ, global_scf_act.get_ovlp())

# embedding potential! 
G_glob = global_scf.get_fock(global_scf.get_veff(dm=rdm_1_global))
G_act  = global_scf.get_fock(global_scf.get_veff(dm=dm_loc_act))
G_EMB = G_glob - G_act # common hcore cancels in subtraction!

hcore_std = global_scf_act.get_hcore()
# modify core potential here!
hcore_mod = hcore_std + mu_val*P_env_ao + G_EMB         
global_scf_act.get_hcore = lambda *args: hcore_mod

## not NO nuclear energy const
E_nuclear    = global_scf.energy_nuc()
E_DFT_cheap = global_scf.energy_elec(dm = rdm_1_global)[0]
E_env_cheap = global_scf.energy_elec(dm = dm_loc_env)[0]
E_act_cheap = global_scf.energy_elec(dm = dm_loc_act)[0]
E_cross = E_DFT_cheap - E_env_cheap - E_act_cheap

# embedded system here!
E_act_emb = global_scf_act.energy_elec(dm = dm_loc_act)[0]

## get energy from active calc!
corr_emb =  np.einsum("ij,ji->", (dm_loc_act), 
                                 (hcore_mod-hcore_std) )
E_emb_calc = E_cross + E_env_cheap + (E_act_emb-corr_emb) + E_nuclear

## includes nuclear energy const
E_full = global_scf.energy_tot(dm = rdm_1_global)
E_dft_in_dft = E_cross + E_env_cheap + E_act_cheap + E_nuclear


# assert np.isclose(E_full, E_dft_in_dft), "Energy not correct"
print(E_full, E_dft_in_dft, E_emb_calc, flush=True)
print(E_act_cheap, E_act_emb, flush=True)

###### NOTE: need HF object of active system as want variational integrals! (not veff from dft)
rhf_obj = scf.RHF(mol_act) # uses active mol not global one
## add qm mm embedding!
rhf_obj = qmmm.mm_charge(rhf_obj,
                   mm_coords_angstrom, 
                   mm_charges_e, 
                   unit="A")

## overwrite hcore for embedding!
rhf_obj.get_hcore = lambda *args: hcore_mod
mycas = mcscf.CASCI(rhf_obj, ncas, nelec_active)

## get C in active subspace!
C_emb_ordered_subspace = mcscf.addons.sort_mo(mycas, 
                global_scf.mo_coeff, 
                active_idxs, 
                base=0)

h1emb_mo, energy_core_emb = mycas.get_h1eff(mo_coeff=C_emb_ordered_subspace)
energy_core_emb -= E_nuclear ## remove nuclear energy const as included in get_h1eff function
eri_cas = mycas.get_h2eff(mo_coeff=C_emb_ordered_subspace)
eri_cas_mo_S1 = ao2mo.restore(1, 
                              eri_cas,
                              mycas.ncas)
eri_spin_mo = np.zeros((2*mycas.ncas, 2*mycas.ncas, 2*mycas.ncas, 2*mycas.ncas), dtype=float)
phys_S1 = eri_cas_mo_S1.transpose(0, 3, 2, 1)
eri_spin_mo[ ::2, ::2, ::2, ::2] = phys_S1
eri_spin_mo[1::2,1::2,1::2,1::2] = phys_S1
eri_spin_mo[0::2,1::2,1::2,0::2] = phys_S1
eri_spin_mo[1::2,0::2,0::2,1::2] = phys_S1

h1emb_mo_spin = np.zeros((2*mycas.ncas, 2*mycas.ncas), dtype=float)
h1emb_mo_spin[0::2, 0::2] = h1emb_mo_spin[1::2, 1::2] = h1emb_mo 


H_emd = qubit_op_to_dict(build_molecular_H(energy_core_emb, h1emb_mo_spin, eri_spin_mo))


ref_state_cas = np.zeros(2*ncas, dtype=bool)
ref_state_cas[0::2] = mo_occ_active>0
ref_state_cas[1::2] = mo_occ_active>1


output_file1 = os.path.join(OUTPUT_DIR, f"H_emb_{subsystem}_{SCF_type}.json" )
with open(output_file1, "w") as outf:
    json.dump(H_emd, outf, indent=2)


## save integral data!
output_file2 = os.path.join(OUTPUT_DIR, f"wf_in_dft_info_{subsystem}_{SCF_type}.h5" )
with h5py.File(output_file2, 'w') as h5file:
    # Create datasets in the HDF5 file

    h5file.create_dataset('rdm1ao_global', data=rdm_1_global)
    h5file.create_dataset('rdm1ao_loc_env', data=dm_loc_env)
    h5file.create_dataset('rdm1ao_loc_act', data=dm_loc_act)

    h5file.create_dataset('active_idxs', data=active_idxs)
    h5file.create_dataset('enviro_idxs', data=enviro_idxs)
    h5file.create_dataset('C_active', data=C_active)
    h5file.create_dataset('C_enviro', data=C_enviro)
    h5file.create_dataset('C_global', data=global_scf.mo_coeff)

    h5file.create_dataset('hcore_ao_mod', data=hcore_mod)
    h5file.create_dataset('hcore_ao_std', data=hcore_std)

    h5file.create_dataset('G_EMB_ao', data=G_EMB)
    h5file.create_dataset('P_env_ao', data=P_env_ao)
    h5file.create_dataset('mu_val', data=int(mu_val))

    h5file.create_dataset('E_nuclear', data=E_nuclear)
    h5file.create_dataset('E_DFT_act_emb', data=E_act_emb)
    h5file.create_dataset('E_DFT_act', data=E_act_cheap)
    h5file.create_dataset('E_DFT_env', data=E_env_cheap)
    h5file.create_dataset('E_DFT_cross', data=E_cross)
    h5file.create_dataset('E_DFT_full_cheap', data=E_full)

    h5file.create_dataset('ncas', data=mycas.ncas)
    h5file.create_dataset('ncore', data=mycas.ncore)
    h5file.create_dataset('nelec_cas', data=mycas.nelecas)
    h5file.create_dataset('ref_state_cas', data=ref_state_cas)


# https://doi.org/10.1063/1.4864040 EQ 8 
wf_correction_const =  np.einsum("ij,ji->", (dm_loc_act), 
                                            (hcore_mod - hcore_std) )

## save integral data!
output_file3 = os.path.join(OUTPUT_DIR, f"spin_integrals_{subsystem}_{SCF_type}.h5" )
with h5py.File(output_file3, 'w') as h5file:
    # Create datasets in the HDF5 file
    h5file.create_dataset('energy_core_emb', data=energy_core_emb)
    h5file.create_dataset('h1emb_mo_spin', data=h1emb_mo_spin)
    h5file.create_dataset('eri_spin_mo', data=eri_spin_mo)    
    h5file.create_dataset('ref_state_cas', data=ref_state_cas)

    h5file.create_dataset('wf_correction_const', data=wf_correction_const)
    h5file.create_dataset('E_DFT_act', data=E_act_cheap)
    h5file.create_dataset('E_DFT_env', data=E_env_cheap)
    h5file.create_dataset('E_DFT_cross', data=E_cross)

    
print("DONE")
