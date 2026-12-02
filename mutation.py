"""Load and preprocess optional cell-line mutation features.

Supported inputs
----------------
Wide table (recommended)::

    cell_name,TP53,KRAS,EGFR,...
    A2058,1,0,0,...

Long table::

    cell_name,gene,mutation
    A2058,BRAF,1

The long-table value column is optional; each listed event then receives value 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


CELL_COLUMNS = ("cell_name", "cell_line", "cell", "name")
GENE_COLUMNS = ("gene", "gene_name", "symbol", "hugo_symbol")
VALUE_COLUMNS = ("mutation", "value", "mutated", "is_mutated", "score")
MISSING_TOKENS = {"", "na", "nan", "none", "null", "wt", "wildtype", "wild_type", "false", "no"}


def _find_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lookup = {str(column).strip().lower(): column for column in columns}
    return next((lookup[name] for name in candidates if name in lookup), None)


def _numeric_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert numeric, boolean, and mutation strings into finite float values."""
    def convert(series: pd.Series) -> pd.Series:
        if pd.api.types.is_numeric_dtype(series): return pd.to_numeric(series, errors="coerce")
        text = series.fillna("").astype(str).str.strip().str.lower()
        numeric = pd.to_numeric(text, errors="coerce")
        return numeric.where(numeric.notna(), (~text.isin(MISSING_TOKENS)).astype(float))
    return frame.apply(convert).replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)


def _read_wide(table: pd.DataFrame, cell_column: str) -> pd.DataFrame:
    matrix = _numeric_values(table.drop(columns=[cell_column]))
    matrix.columns = matrix.columns.astype(str)
    matrix.index = table[cell_column].astype(str).str.strip()
    matrix = matrix.groupby(level=0, sort=False).max()
    if matrix.shape[1] == 0: raise ValueError("Mutation CSV has no feature columns.")
    return matrix


def _read_long(table: pd.DataFrame, cell_column: str, gene_column: str, value_column: Optional[str]) -> pd.DataFrame:
    events = table[[cell_column, gene_column] + ([value_column] if value_column else [])].copy()
    events[cell_column] = events[cell_column].astype(str).str.strip()
    events[gene_column] = events[gene_column].astype(str).str.strip()
    events["__value__"] = _numeric_values(events[[value_column]])[value_column] if value_column else 1.0
    matrix = events.pivot_table(index=cell_column, columns=gene_column, values="__value__", aggfunc="max", fill_value=0.0)
    matrix.index.name = None
    return matrix.astype(np.float32)


def read_mutation_csv(path: Union[str, Path], format: str = "auto") -> pd.DataFrame:
    """Return a cell-indexed mutation matrix from a wide or long CSV."""
    table = pd.read_csv(path, encoding="utf-8-sig")
    cell_column = _find_column(table.columns, CELL_COLUMNS) or table.columns[0]
    gene_column = _find_column(table.columns, GENE_COLUMNS)
    detected = "long" if gene_column and table.shape[1] <= 6 else "wide"
    format = detected if format == "auto" else format
    if format not in {"wide", "long"}: raise ValueError("format must be one of: auto, wide, long")
    if format == "wide": return _read_wide(table, cell_column)
    if gene_column is None: raise ValueError("Long mutation CSV needs a gene column such as 'gene' or 'Hugo_Symbol'.")
    return _read_long(table, cell_column, gene_column, _find_column(table.columns, VALUE_COLUMNS))


@dataclass
class MutationProcessor:
    """Fit mutation columns on training cells and transform all later inputs identically."""

    columns: Tuple[str, ...] = ()
    prevalence_threshold: float = 0.0

    def fit(self, matrix: pd.DataFrame, training_cells: Iterable[str]) -> "MutationProcessor":
        cells = [str(cell) for cell in dict.fromkeys(training_cells) if str(cell) in matrix.index]
        if not cells: raise ValueError("No training cell lines overlap the mutation CSV.")
        train = matrix.loc[cells]
        prevalence = (train != 0).mean(axis=0)
        keep = prevalence[prevalence >= self.prevalence_threshold].index.astype(str).tolist()
        if not keep: raise ValueError("No mutation features remain after prevalence filtering.")
        self.columns = tuple(keep)
        return self

    def transform(self, matrix: pd.DataFrame, cells: Optional[Iterable[str]] = None) -> Dict[str, np.ndarray]:
        if not self.columns: raise RuntimeError("Call fit() before transform().")
        aligned = matrix.reindex(columns=self.columns, fill_value=0.0)
        selected = list(dict.fromkeys(map(str, cells))) if cells is not None else aligned.index.astype(str).tolist()
        aligned = aligned.reindex(selected, fill_value=0.0).astype(np.float32)
        return {cell: row for cell, row in zip(aligned.index.astype(str), aligned.to_numpy(copy=True))}

    def fit_transform(self, matrix: pd.DataFrame, training_cells: Iterable[str], all_cells: Optional[Iterable[str]] = None) -> Dict[str, np.ndarray]:
        return self.fit(matrix, training_cells).transform(matrix, all_cells)

    @property
    def output_dim(self) -> int: return len(self.columns)


def load_mutation_features(path: Union[str, Path], training_cells: Iterable[str], all_cells: Iterable[str], prevalence_threshold: float = 0.0, format: str = "auto", columns: Optional[Sequence[str]] = None) -> Tuple[Dict[str, np.ndarray], MutationProcessor]:
    """Convenience API used by the HIB-Syn data pipeline."""
    matrix = read_mutation_csv(path, format)
    processor = MutationProcessor(tuple(columns or ()), prevalence_threshold)
    features = processor.transform(matrix, all_cells) if columns else processor.fit_transform(matrix, training_cells, all_cells)
    return features, processor
