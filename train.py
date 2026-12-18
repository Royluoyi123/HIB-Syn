"""Train and evaluate HIB-Syn."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, matthews_corrcoef, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

from typing import Dict, Optional
from sklearn.metrics import (
    auc,
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
)

try:
    from .data import DEFAULT_DATA_ROOT, build_data, collate
    from .model import HIBSyn
except ImportError:
    from data import DEFAULT_DATA_ROOT, build_data, collate
    from model import HIBSyn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--dataset", choices=("GDSC", "DrugCombDB"), default="DrugCombDB")
    parser.add_argument("--setting", choices=("warm_start", "drug", "drug_pairs", "cell_line"), default="warm_start")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--morgan-path")
    parser.add_argument("--mutation-path") 
    parser.add_argument("--mutation-format", choices=("auto", "wide", "long"), default="auto")
    parser.add_argument("--mutation-prevalence", type=float, default=0.0)
    parser.add_argument("--task", choices=("classification", "regression"), default="classification") 
    parser.add_argument("--epochs", type=int, default=100) 
    parser.add_argument("--batch-size", type=int, default=512) 
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4) 
    parser.add_argument("--weight-decay", type=float, default=1e-5) 
    parser.add_argument("--patience", type=int, default=20) 
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--hidden-dim", type=int, default=256) 
    parser.add_argument("--latent-dim", type=int, default=128) 
    parser.add_argument("--graph-layers", type=int, default=3) 
    parser.add_argument("--transformer-layers", type=int, default=2) 
    parser.add_argument("--heads", type=int, default=4) 
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.5) 
    parser.add_argument("--gate-prior", type=float, default=0.5) 
    parser.add_argument("--redundancy-weight", type=float, default=1.0) 
    parser.add_argument("--lambda-adaptive", type=float, default=1e-4)
    parser.add_argument("--lambda-fusion", type=float, default=1e-4)
    parser.add_argument("--no-class-balance", action="store_true") 
    parser.add_argument("--seed", type=int, default=42) 
    parser.add_argument("--device", default="cuda:3") 
    parser.add_argument("--output-dir", default=str(DEFAULT_DATA_ROOT.parent / "results"))
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    if value != "auto": return torch.device(value)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def move_entity(entity: Dict, device: torch.device) -> Dict: return {name: value.to(device) for name, value in entity.items()}







def get_best_threshold_by_f1(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """根据标签和概率找出使 F1 最大的阈值。"""
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)

    if thresholds.size == 0:
        return 0.5

    # precision、recall 比 thresholds 多一个元素，计算时去掉最后一个。
    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )
    return float(thresholds[np.argmax(f1_scores)])


def metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    task: str,
    threshold: Optional[float] = None,
) -> Dict[str, float]:
    labels = np.asarray(labels).reshape(-1).astype(int)
    predictions = np.asarray(predictions).reshape(-1)

    # predictions 是模型输出的 logits；先转为概率。
    predictions = np.nan_to_num(predictions, nan=0.0, posinf=30.0, neginf=-30.0)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(predictions, -30, 30)))

    # 没传阈值时，按参考代码选取使 F1 最大的阈值。
    # 正式测试时建议传入在验证集上选好的 threshold。
    if threshold is None:
        threshold = get_best_threshold_by_f1(labels, probabilities)

    classes = (probabilities >= threshold).astype(int)

    precision, recall, _ = precision_recall_curve(labels, probabilities)
    aupr = auc(recall, precision)

    auc_score = (
        roc_auc_score(labels, probabilities)
        if np.unique(labels).size == 2
        else float("nan")
    )

    return {
        "auc": float(auc_score),
        "aupr": float(aupr),
        "acc": float(accuracy_score(labels, classes)),
        "bacc": float(balanced_accuracy_score(labels, classes)),
        "f1": float(f1_score(labels, classes, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, classes)),
        "kappa": float(cohen_kappa_score(labels, classes)),
    }


def run_epoch(model: HIBSyn, loader: DataLoader, device: torch.device, task: str, lambda_adaptive: float, lambda_fusion: float, optimizer=None, pos_weight=None) -> Tuple[float, Dict[str, float]]:
    training = optimizer is not None 
    model.train(training) 
    total, labels, predictions = 0.0, [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            if training: 
                optimizer.zero_grad(set_to_none=True)
            target = batch["label"].to(device) 
            output, ib, _ = model(move_entity(batch["drug_a"], device), move_entity(batch["drug_b"], device), move_entity(batch["cell"], device))
            prediction_loss =  F.binary_cross_entropy_with_logits(output, target, pos_weight=pos_weight)
            loss = prediction_loss + lambda_adaptive * ib["adaptive_ib"] + lambda_fusion * ib["fusion_ib"]
            if training: 
                loss.backward() 
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0) 
                optimizer.step()
            total += float(loss.detach()) * target.numel() 
            labels.append(target.detach().cpu())
            predictions.append(output.detach().cpu())
    labels_array, prediction_array = torch.cat(labels).numpy(), torch.cat(predictions).numpy()
    return total / len(loader.dataset), metrics(labels_array, prediction_array, task)


def main() -> None:
    args = parse_args(); 
    seed_everything(args.seed) 
    device = resolve_device(args.device)
    train_loader, test_loader, store = build_data(args.data_root, args.dataset, args.setting, args.fold, args.batch_size, args.workers, args.morgan_path, args.mutation_path, args.mutation_format, args.mutation_prevalence)
    model_args = {"drug_dims": store.state.drug_dims,  #{'morgan': 1024, 'graph': 0, 'llm': 1536}
                  "cell_dims": store.state.cell_dims,  # {'expression': 972, 'llm': 1536, 'mutation': 972}
                  "hidden_dim": args.hidden_dim, 
                  "latent_dim": args.latent_dim, 
                  "graph_layers": args.graph_layers, 
                  "transformer_layers": args.transformer_layers, 
                  "heads": args.heads, 
                  "dropout": args.dropout, 
                  "temperature": args.temperature, 
                  "gate_prior": args.gate_prior, 
                  "redundancy_weight": args.redundancy_weight}
    model = HIBSyn(**model_args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max" if args.task == "classification" else "min", factor=0.5, patience=10)
    train_labels = train_loader.dataset.table["synergy"].to_numpy(dtype=np.float32)
    positive = max(float(train_labels.sum()), 1.0) 
    pos_weight = torch.tensor([(len(train_labels) - positive) / positive], device=device) 

    output = Path(args.output_dir) / args.dataset / args.setting / f"fold_{args.fold}"
    output.mkdir(parents=True, exist_ok=True) 
    checkpoint_path = output / "best_model.pt" 
    history_path = output / "history.jsonl"
    best, stale = (-float("inf") if args.task == "classification" else float("inf")), 0
    with history_path.open("w", encoding="utf-8") as history:
        for epoch in range(1, args.epochs + 1):
            train_loss, train_metrics = run_epoch(model, train_loader, device, args.task, args.lambda_adaptive, args.lambda_fusion, optimizer, pos_weight)
            train_eval_loss, train_eval_metrics = run_epoch(model, train_loader, device, args.task, args.lambda_adaptive, args.lambda_fusion, pos_weight=pos_weight)
            test_loss, test_metrics = run_epoch(model, test_loader, device, args.task, args.lambda_adaptive, args.lambda_fusion, pos_weight=pos_weight)
            monitor = train_eval_metrics["auc"] if args.task == "classification" else train_eval_loss; improved = monitor > best if args.task == "classification" else monitor < best
            scheduler.step(monitor)
            record = {"epoch": epoch, "train_loss": train_loss, "train_eval_loss": train_eval_loss, "test_loss": test_loss, "train": train_eval_metrics, "test": test_metrics}; history.write(json.dumps(record) + "\n"); history.flush()
            print("epoch {:03d} train_loss={:.4f} test_loss={:.4f} val={}".format(epoch, train_loss, test_loss, test_metrics))
            if improved:
                best, stale = monitor, 0
                torch.save({"model": model.state_dict(), "model_args": model_args, "data_state": store.state.to_dict(), "task": args.task, "dataset": args.dataset, "setting": args.setting, "fold": args.fold}, checkpoint_path)
            else: 
                stale += 1
            if stale >= args.patience: 
                print("Early stopping at epoch {}".format(epoch)) 
                break
    checkpoint = torch.load(checkpoint_path, map_location=device); model.load_state_dict(checkpoint["model"])
    test_loss, test_metrics = run_epoch(model, test_loader, device, args.task, args.lambda_adaptive, args.lambda_fusion, pos_weight=pos_weight)
    result = {"test_loss": test_loss, "test": test_metrics, "best_training": best}; (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("test={}".format(test_metrics)); print("checkpoint={}".format(checkpoint_path))


if __name__ == "__main__": main()
