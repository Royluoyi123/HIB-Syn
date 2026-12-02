"""Data loading and molecular graph construction for HIB-Syn."""

from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data

try:
    from .mutation import load_mutation_features
except ImportError:
    from mutation import load_mutation_features


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "dataset"


@dataclass
class DataState:
    expression_mean: List[float]
    expression_std: List[float]
    mutation_columns: List[str]
    drug_dims: Dict[str, int]
    cell_dims: Dict[str, int]

    def to_dict(self) -> Dict: return asdict(self)

    @classmethod
    def from_dict(cls, value: Dict) -> "DataState": return cls(**value)


def dataset_dir(data_root: Union[str, Path], dataset: str) -> Path:
    path = Path(data_root) / dataset
    if not path.is_dir(): raise FileNotFoundError("Dataset directory not found: {}".format(path))
    return path


def read_split(root: Union[str, Path], dataset: str, setting: str, split: str, fold: int) -> pd.DataFrame:
    path = dataset_dir(root, dataset) / setting / "{}_{}.csv".format(split, fold)
    if not path.exists(): raise FileNotFoundError("Split file not found: {}".format(path))
    table = pd.read_csv(path, encoding="utf-8-sig")
    required = {"drug_a", "drug_b", "cell_line", "synergy"}
    if not required.issubset(table.columns): raise ValueError("{} must contain {}".format(path, sorted(required)))
    return table


def _load_pickle(path: Path) -> Dict[str, np.ndarray]:
    with path.open("rb") as handle: values = pickle.load(handle)
    return {str(name): np.asarray(vector, dtype=np.float32) for name, vector in values.items()}


def _load_fingerprints(path: Path) -> Dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError("Morgan fingerprints not found: {}\nRun generate_morgan.py first (see README).".format(path))
    archive = np.load(path, allow_pickle=False)
    fingerprints = np.asarray(archive["fingerprints"], dtype=np.float32)
    if fingerprints.ndim != 2 or fingerprints.shape[1] != 1024: raise ValueError("Expected 1024-bit fingerprints in {}".format(path))
    return {str(name): vector for name, vector in zip(archive["drug_names"], fingerprints)}


def _load_expression(
    path: Path,
    train_cells: Sequence[str],
    state: Optional[DataState],
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    table = pd.read_csv(path, encoding="utf-8-sig")
    names = table.iloc[:, 0].astype(str).str.strip().tolist()
    values = table.iloc[:, 1:].apply(
        pd.to_numeric,
        errors="coerce",
    ).fillna(0.0).to_numpy(dtype=np.float32)

    if state is None:
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        std[std < 1e-8] = 1.0
    else:
        mean = np.asarray(state.expression_mean, dtype=np.float32)
        std = np.asarray(state.expression_std, dtype=np.float32)

        if mean.size != values.shape[1]:
            raise ValueError(
                "Checkpoint expression dimension does not match {}".format(path)
            )

    values = (values - mean) / std
    return {name: row for name, row in zip(names, values)}, mean, std


def _bond_type(bond: Chem.Bond) -> int:
    mapping = {Chem.rdchem.BondType.SINGLE: 0, Chem.rdchem.BondType.DOUBLE: 1, Chem.rdchem.BondType.TRIPLE: 2, Chem.rdchem.BondType.AROMATIC: 3}
    return mapping.get(bond.GetBondType(), 4)


def smiles_to_graph(smiles: str) -> Data:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None: raise ValueError("Invalid SMILES: {}".format(smiles))
    atoms = [[min(atom.GetAtomicNum(), 118), min(atom.GetTotalDegree(), 10), max(-5, min(atom.GetFormalCharge(), 5)) + 5, min(int(atom.GetHybridization()), 8), min(atom.GetTotalNumHs(), 8), int(atom.GetIsAromatic()), min(int(atom.GetChiralTag()), 3)] for atom in molecule.GetAtoms()]
    edges, bonds = [], []
    for bond in molecule.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feature = [_bond_type(bond), min(int(bond.GetStereo()), 6), int(bond.GetIsConjugated()), int(bond.IsInRing())]
        edges.extend(((left, right), (right, left))); bonds.extend((feature, feature))
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2, 0), dtype=torch.long)
    edge_attr = torch.tensor(bonds, dtype=torch.long) if bonds else torch.empty((0, 4), dtype=torch.long)
    return Data(x=torch.tensor(atoms, dtype=torch.long), edge_index=edge_index, edge_attr=edge_attr)


class FeatureStore:
    def __init__(self, data_root: Union[str, Path], dataset: str, train_cells: Sequence[str], morgan_path: Optional[Union[str, Path]] = None, mutation_path: Optional[Union[str, Path]] = None, mutation_format: str = "auto", mutation_prevalence: float = 0.0, state: Optional[DataState] = None):
        root, base = Path(data_root), dataset_dir(data_root, dataset)
        smiles_table = pd.read_csv(base / "drug_smiles.csv", encoding="utf-8-sig")
        self.smiles = dict(zip(smiles_table.iloc[:, 0].astype(str), smiles_table.iloc[:, 1].astype(str)))
        fingerprint_file = Path(morgan_path) if morgan_path else base / "morgan.npz"
        self.morgan = _load_fingerprints(fingerprint_file)
        self.drug_llm = _load_pickle(root / "LLM_features" / "ensem_emb_deepsynergydrug_default_all.pickle")
        self.cell_llm = _load_pickle(root / "LLM_features" / "ensem_emb_deepsynergycellline_default_all.pickle")
        self.expression, mean, std = _load_expression(base / "cell_line_gene_expression.csv", train_cells, state)
        all_cells = list(self.expression)
        mutation_file = root / dataset / "cell_line_gene_mutation.csv"
        columns = state.mutation_columns if state else None

        self.mutation, processor = load_mutation_features(
            mutation_file,
            train_cells,
            all_cells,
            mutation_prevalence,
            mutation_format,
            columns,
            )

        mutation_columns = list(processor.columns)
        self.graphs = {name: smiles_to_graph(smiles) for name, smiles in self.smiles.items()}
        self.state = DataState(mean.tolist(), std.tolist(), mutation_columns, {"morgan": 1024, "graph": 0, "llm": len(next(iter(self.drug_llm.values())))}, {"expression": len(next(iter(self.expression.values()))), "llm": len(next(iter(self.cell_llm.values()))), **({"mutation": len(mutation_columns)} if mutation_columns else {})})

    def validate(self, table: pd.DataFrame) -> None:
        drugs = set(table["drug_a"].astype(str)) | set(table["drug_b"].astype(str)); cells = set(table["cell_line"].astype(str))
        for name, values in (("SMILES", self.smiles), ("Morgan", self.morgan), ("drug LLM", self.drug_llm)):
            missing = sorted(drugs - set(values))
            if missing: raise KeyError("Missing {} for {} drugs: {}".format(name, len(missing), missing[:10]))
        for name, values in (("expression", self.expression), ("cell LLM", self.cell_llm)):
            missing = sorted(cells - set(values))
            if missing: raise KeyError("Missing {} for {} cells: {}".format(name, len(missing), missing[:10]))


class SynergyDataset(Dataset):
    def __init__(self, table: pd.DataFrame, store: FeatureStore):
        self.table, self.store = table.reset_index(drop=True), store
        store.validate(self.table)

    def __len__(self) -> int: return len(self.table)

    def __getitem__(self, index: int) -> Dict:
        row = self.table.iloc[index]; drug_a, drug_b, cell = str(row.drug_a), str(row.drug_b), str(row.cell_line)
        cell_features = {"expression": self.store.expression[cell], "llm": self.store.cell_llm[cell]}
        if self.store.mutation is not None: cell_features["mutation"] = self.store.mutation[cell]
        return {"drug_a": {"morgan": self.store.morgan[drug_a], "graph": self.store.graphs[drug_a], "llm": self.store.drug_llm[drug_a]}, "drug_b": {"morgan": self.store.morgan[drug_b], "graph": self.store.graphs[drug_b], "llm": self.store.drug_llm[drug_b]}, "cell": cell_features, "label": float(row.synergy), "names": (drug_a, drug_b, cell)}


def _stack_entity(samples: Sequence[Dict], key: str) -> Dict[str, Union[torch.Tensor, Batch]]:
    entity = {}
    for modality in samples[0][key]:
        values = [sample[key][modality] for sample in samples]
        entity[modality] = Batch.from_data_list(values) if modality == "graph" else torch.as_tensor(np.stack(values), dtype=torch.float32)
    return entity


def collate(samples: Sequence[Dict]) -> Dict:
    return {"drug_a": _stack_entity(samples, "drug_a"), "drug_b": _stack_entity(samples, "drug_b"), "cell": _stack_entity(samples, "cell"), "label": torch.tensor([sample["label"] for sample in samples], dtype=torch.float32), "names": [sample["names"] for sample in samples]}


def build_data(data_root: Union[str, Path], dataset: str, setting: str, fold: int, batch_size: int, workers: int = 0, morgan_path: Optional[Union[str, Path]] = None, mutation_path: Optional[Union[str, Path]] = None, mutation_format: str = "auto", mutation_prevalence: float = 0.0, state: Optional[DataState] = None, prediction_csv: Optional[Union[str, Path]] = None) -> Tuple[DataLoader, Optional[DataLoader], FeatureStore]:
    if prediction_csv:
        table = pd.read_csv(prediction_csv, encoding="utf-8-sig"); train_cells = table["cell_line"].astype(str).tolist()
        required = {"drug_a", "drug_b", "cell_line"}
        if not required.issubset(table.columns): raise ValueError("Prediction CSV must contain {}".format(sorted(required)))
        if "synergy" not in table: table["synergy"] = 0.0
        store = FeatureStore(data_root, dataset, train_cells, morgan_path, mutation_path, mutation_format, mutation_prevalence, state)
        return DataLoader(SynergyDataset(table, store), batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=collate), None, store
    train_table, test_table = read_split(data_root, dataset, setting, "train", fold), read_split(data_root, dataset, setting, "test", fold)
    store = FeatureStore(data_root, dataset, train_table["cell_line"].astype(str).tolist(), morgan_path, mutation_path, mutation_format, mutation_prevalence, state)
    train = DataLoader(SynergyDataset(train_table, store), batch_size=batch_size, shuffle=True, num_workers=workers, collate_fn=collate)
    test = DataLoader(SynergyDataset(test_table, store), batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=collate)
    return train, test, store
