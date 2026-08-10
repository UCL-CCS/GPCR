from math import comb
from pyscf import gto, scf, ao2mo, fci
from qscilib.iterative import IterativeQSCI
import os
import getpass
import cudaq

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

mol = gto.M(atom="N 0 0 0; N 0 0 3.0", basis="sto-3g", spin=0, verbose=0)
mf = scf.RHF(mol).run()

norb = mf.mo_coeff.shape[1]
nelec = mol.nelec
h1_mo = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
eri_mo = ao2mo.kernel(mol, mf.mo_coeff)
ecore = float(mol.energy_nuc())

e_fci = fci.FCI(mf).kernel()[0]
n_dets = comb(norb, nelec[0]) * comb(norb, nelec[1])
print(
    f"norb = {norb}   nelec = {nelec}   qubits = {2 * norb}   FCI determinants = {n_dets}"
)
print(f"RHF = {mf.e_tot:.8f} Ha")
print(f"FCI = {e_fci:.8f} Ha   (correlation energy = {e_fci - mf.e_tot:+.4f} Ha)")

itsolver = IterativeQSCI(h1_mo, eri_mo, norb, nelec, ecore, verbose=True)

# example initial reference configuration below. Can just be a single HF reference or several.
ref_config = itsolver.solver.hartree_fock_configuration()
# NOTE: if config is in the encoded space can map back into canonical space:
#       ref_config = itsolver.fermionic_decoder(itsolver.solver.hartree_fock_configuration())
itsolver.reset(ref_config)

itsolver.shots = 128
itsolver.n_circuit_instances = 4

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
