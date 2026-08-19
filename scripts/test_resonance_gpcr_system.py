from qscilib.iterative import IterativeQSCI
import os
import getpass
import cudaq
import h5py
import numpy as np
from pathlib import Path
import argparse

####################################
### Read in the GPCR Hamiltonian ###
####################################
parser = argparse.ArgumentParser()
parser.add_argument("--arr_idx", type=int, default=1)
args = parser.parse_args()
arr_idx = args.arr_idx
# arr_idx is one of 0, 1, 2 corresponding to:
# 1 -> R  = reactant
# 2 -> TS = transition state
# 3 -> P  = product
subnames = ["R", "TS", "P"]
subname  = subnames[arr_idx]
# precomputed HCI energies (with max budget 1M configurations) 
# for the three systems for benchmarking:
hci_energies = {
    "R": -4212.987369507209,
    "TS":-4212.847254177483,
    "P": -4212.994446404007,
}
hci_energy = hci_energies[subname]

integral_file = Path(f"../system_setup/global_{subname}/spin_integrals_{subname}.h5")
assert integral_file.exists()

with h5py.File(integral_file, 'r') as f:
    
    ncas = int(f['ncas'][()])
    nelecas = tuple(f['nelecas'][()].tolist())
    ecore = f['energy_shift'][()]
    eri_spin = f['eri_spin'][()]
    h1e_spin = f['h1e_spin'][()]
    hf_energy = f['e_hf_in_dft'][()]
    
    if not np.allclose(h1e_spin[::2,::2], h1e_spin[1::2,1::2]):
        raise ValueError("Core intergrals are unrestricted")
    if not (
        np.allclose(eri_spin[::2,::2,::2,::2], eri_spin[1::2,1::2,1::2,1::2]) and
        np.allclose(eri_spin[::2,::2,::2,::2], eri_spin[0::2,1::2,1::2,0::2]) and
        np.allclose(eri_spin[::2,::2,::2,::2], eri_spin[1::2,0::2,0::2,1::2])
        ):
        raise ValueError("Electron repulsion intergrals are unrestricted")
    
    h1e = h1e_spin[::2,::2]
    eri = eri_spin[0::2,0::2,0::2,0::2].transpose(0, 3, 2, 1)

print(f"HCI energy = {hci_energy} Ha")
print(f"HF energy = {hf_energy} Ha")
print(f"Correlation energy = {hci_energy - hf_energy} Ha")

# Prefer a pre-exported token; fall back to an interactive prompt.
if "IQM_TOKEN" not in os.environ:
    os.environ["IQM_TOKEN"] = getpass.getpass("IQM Resonance API token: ")
# Emerald on IQM Resonance (Cocos). IQM_SERVER_URL overrides `url` if set.
IQM_URL = os.environ.get(
    "IQM_SERVER_URL",
    "https://cocos.resonance.meetiqm.com/emerald",
)
# Set emulate=True to transpile against Emerald's live architecture but run
# locally (still needs IQM_TOKEN + network to fetch the QPU topology).
cudaq.set_target("iqm", url=IQM_URL)  # , emulate=True

print(f"CUDA-Q target = {cudaq.get_target()}")
print(f"IQM URL       = {IQM_URL}")

itsolver = IterativeQSCI(h1e, eri, ncas, nelecas, ecore, verbose=True)

# example initial reference configuration below. Can just be a single HF reference or several.
ref_config = itsolver.solver.hartree_fock_configuration()
# NOTE: if config is in the encoded space can map back into canonical space:
#       ref_config = itsolver.fermionic_decoder(itsolver.solver.hartree_fock_configuration())
itsolver.reset(ref_config)

itsolver.shots = 256
itsolver.n_circuit_instances = 6
# NOTE: total number of shots is (shots * n_circuit_instances)

# STEPS (1-3)
t = 0.2
# Construct/submit circuits, then collect & save once jobs complete.
# NOTE: Term sampling is biased by the flux function, which corresponds with the
#       effective wavefunction "mass" carried out of the current variational
#       space by each Hamiltonian Pauli term.
meta_path = itsolver.construct_and_submit_circuits(t=t)

# once the circuit jobs are complete, we can collect the measurements,
# estimate qubit populations, and save the results for use in the next step.
itsolver.save_measurements_and_qubit_populations(meta_path=meta_path)

# STEP (4)
# Extract new configurations from measurements. this includes a Hamming-based
# recovery of near-miss bitstrings, and a qubit population biased expansion.
new_configs = itsolver.extract_new_configurations()

# STEP (5)
# Add the new configurations to the solver and run the configuration interaction
# routine. This also truncates the wavefunction based on the truncation threshold.
# Running this method additionally upticks the internal counter `_itcount`.
itsolver.solve_expanded_subspace(new_configs)

# Return to `itsolver.construct_and_submit_circuits(t=t)`, replacing `t` with the 
# desired next time step. Note that there is an `IterativeQSCI.run` method that 
# automates this, but if we need to manually intercept circuits and apply error 
# mitiagation before returning the results from the backend, it might be preferable 
# to manually call the method above as and when needed.

print(f"{hci_energy =             :.5f}")
print(f"{itsolver.solver.energy = :.5f}")
print(f"Error = {itsolver.solver.energy - hci_energy:.5f}")