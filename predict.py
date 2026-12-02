"""Predict synergy for drug_a, drug_b, cell_line rows using a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from .data import DEFAULT_DATA_ROOT, DataState, build_data
    from .model import HIBSyn
    from .train import move_entity, resolve_device
except ImportError:
    from data import DEFAULT_DATA_ROOT, DataState, build_data
    from model import HIBSyn
    from train import move_entity, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True); parser.add_argument("--input", required=True); parser.add_argument("--output", required=True)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT)); parser.add_argument("--morgan-path"); parser.add_argument("--mutation-path"); parser.add_argument("--mutation-format", choices=("auto", "wide", "long"), default="auto")
    parser.add_argument("--batch-size", type=int, default=256); parser.add_argument("--workers", type=int, default=0); parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args(); device = resolve_device(args.device); checkpoint = torch.load(args.checkpoint, map_location=device)
    state = DataState.from_dict(checkpoint["data_state"])
    loader, _, _ = build_data(args.data_root, checkpoint["dataset"], checkpoint["setting"], checkpoint["fold"], args.batch_size, args.workers, args.morgan_path, args.mutation_path, args.mutation_format, state=state, prediction_csv=args.input)
    model = HIBSyn(**checkpoint["model_args"]).to(device); model.load_state_dict(checkpoint["model"]); model.eval(); values = []
    with torch.no_grad():
        for batch in loader:
            output, _, _ = model(move_entity(batch["drug_a"], device), move_entity(batch["drug_b"], device), move_entity(batch["cell"], device)); values.append(output.cpu().numpy())
    prediction = np.concatenate(values); table = pd.read_csv(args.input, encoding="utf-8-sig")
    table["synergy_probability" if checkpoint["task"] == "classification" else "synergy_score"] = 1.0 / (1.0 + np.exp(-prediction)) if checkpoint["task"] == "classification" else prediction
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True); table.to_csv(output, index=False); print("Saved {} predictions to {}".format(len(table), output))


if __name__ == "__main__": main()
