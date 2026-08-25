# Generation of qubit Hamiltonians

0. Users will have to optimize geometries themselves (as each system will be different). The `optimized_RtoP_NEB` dir contains such structures.
1. `1-global.py` is then used to perform full system DFT
2. `2-wf-in-dft.py` is then used to do WF-in-DFT and generate the required integrals to build the embedded Hamiltonian
    - this requires the python package [nbed](https://github.com/UCL-CCS/Nbed)
3. `3-H-gen.py` builds the naive JW encoded Hamiltonian

