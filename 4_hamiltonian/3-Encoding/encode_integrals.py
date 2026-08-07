"""
Encode hamiltonian integrals
"""

import json
from pathlib import Path

import ferrmion as fr
import h5py
import numpy as np

INPUT_DIR = Path(__file__).parent / Path("../2-WFinDFT-24July2026/integrals_RKS/")
OUTPUT_DIR = Path(__file__).parent / Path("data/")

if not OUTPUT_DIR.exists:
    OUTPUT_DIR.mkdir()

print("\nEncoding hamiltonian integrals...")
for subsystem in ["P", "R", "TS"]:
    input_file = INPUT_DIR / Path(f"spin_integrals_{subsystem}_RKS.h5")
    print(f"\nOpening input file {input_file}...")

    if not input_file.exists():
        raise FileNotFoundError(f"{input_file}")

    with h5py.File(input_file, "r") as infile:
        energy_core_emb: float = infile["energy_core_emb"][
            ()
        ]  # core constant (no nuclear repulsion)
        h1emb_mo_spin: np.typing.NDArray = np.array(
            infile["h1emb_mo_spin"][()]
        )  #  core_spin_integrals
        eri_spin_mo: np.typing.NDArray = np.array(
            infile["eri_spin_mo"][()]
        )  # eri_spin_integrals

    n_modes = eri_spin_mo.shape[0]
    print("\t Creating hamiltonian...")
    fham: fr.FermionHamiltonian = fr.molecular_hamiltonian(
        h1emb_mo_spin, eri_spin_mo, energy_core_emb
    )

    print("\t Optimising & Encoding hamiltonian (JW-TOPPHATT)...")
    encoding: fr.TernaryTree = fr.JordanWigner(n_modes)
    H_emb: fr.QubitHamiltonian = encoding.encode(fham)

    H_emb_dict = {k: np.real(v) for k, v in H_emb.to_dict().items()}

    encoding_file = OUTPUT_DIR / Path(f"encoding_{subsystem}_RKS.json")
    print(f"\t Saving optimised encoding to {encoding_file}...")
    with open(encoding_file, "w") as outf:
        json.dump(encoding.to_json(), outf, indent=2)

    hamiltonian_file = OUTPUT_DIR / Path(f"H_emb_{subsystem}_RKS.json,")
    print(f"\t Saving optimised hamiltonian to {hamiltonian_file}...")
    with open(hamiltonian_file, "w") as outf:
        json.dump(H_emb_dict, outf, indent=2)
