# multiscale_embedding_qdrift_notebook_data

Input and output for `multiscale_embedding_qdrift_input.ipynb`, kept separate from
the batch drivers in `1_pyscf_interface/` … `4_qdrift/`.

Everything derived from an environment is filed under its `ENV_NAME`, so several
environments can be built and compared side by side. The folders follow the
pipeline stages.

```
structures/<GEOM>/            build-mode inputs for one geometry:
                                *.gro                            the QM/MM structure
                                *_cp2k.pdb / reopt_cp2k.pdb      CP2K partition
                                cp2k_opt.inp                     CP2K input (&LINK)

structures/topology/          the force field, shared by every geometry:
                                topol.top
                                toppar/*.itp   (or the .itp files flat beside
                                                topol.top -- both layouts resolve)

qmmm_environment/<ENV_NAME>/  the QM region and its MM point-charge field.
                              Depends only on the environment.
                                qm.xyz  mm.npz  linkh.xyz   reload-mode inputs
                                interface.npz  interface.json

embedding/<ENV_NAME>/         WF-in-DFT embedding. Depends on the environment and
                              the active space.
                                checkpoint/global_roks.h5   shared by all regions
                                <REGION>/
                                    spin_integrals.h5
                                    H_emb.json  H_std.json
                                    embedding_info.json

qdrift_input/<ENV_NAME>/      naive_input.json — one file, holding
                                hf_psi   the HF reference bitstring
                                Hq_emb   qubit Hamiltonian for circuit sampling
                                Hq_std   qubit Hamiltonian for QSCI diagonalization

qdrift_output/<ENV_NAME>/     raw bitstring counts from the QPU (written after every
                              sample, so a partial run is recoverable)
```

`structures/` and the reload inputs are the only things you supply; everything else
is generated. The `.npz`, `.h5` and raw counts are large and are archived on Zenodo
rather than committed.
