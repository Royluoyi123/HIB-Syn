"""Generate 1024-bit Morgan fingerprints from a drug SMILES CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


def generate(input_csv: Union[str, Path], output: Union[str, Path], radius: int = 2, n_bits: int = 1024) -> Path:
    table = pd.read_csv(input_csv, encoding="utf-8-sig")
    name_col = next((c for c in table.columns if c.lower() in {"drug_name", "drug", "name"}), table.columns[0])
    smiles_col = next((c for c in table.columns if c.lower() in {"smiles", "canonical_smiles"}), None)
    if smiles_col is None: raise ValueError("SMILES column was not found.")
    names, fingerprints, invalid = [], [], []
    for name, smiles in table[[name_col, smiles_col]].itertuples(index=False, name=None):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            invalid.append(str(name)); continue
        vector = np.zeros(n_bits, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(molecule, radius, nBits=n_bits), vector)
        names.append(str(name)); fingerprints.append(vector)
    if invalid: raise ValueError(f"Invalid SMILES for {len(invalid)} drugs: {invalid[:10]}")
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, drug_names=np.asarray(names), fingerprints=np.stack(fingerprints), radius=np.int64(radius), n_bits=np.int64(n_bits))
    print(f"Saved {len(names)} fingerprints with {n_bits} bits to {output}")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_dir = Path(__file__).resolve().parent / "dataset" / "GDSC"
    parser.add_argument("--input", default=str(dataset_dir / "drug_smiles.csv"))
    parser.add_argument("--output", default=str(dataset_dir / "morgan.npz"))
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--n-bits", type=int, default=1024)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args(); generate(args.input, args.output, args.radius, args.n_bits)
