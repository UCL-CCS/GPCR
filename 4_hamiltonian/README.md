# generating qubit Hamiltonian operators

1. Need to optimize structures (reactant, transition state, product) from previous runs. This requries users specific inputs and cannot be generalized to all systems. We recommend ASE.
    - global calculation on structures from NEB calculation given in NEB-SCF
    - NEB info can be found in optimized_RtoP subfolder
2. Once have global SCF structures generate the WF-in-DFT Hamiltonians
- see 2-WFinDFT folder. The integrals_RKS subfolder contains the necessary integral information.
