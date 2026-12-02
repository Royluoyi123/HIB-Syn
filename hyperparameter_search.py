#!/usr/bin/env python3
"""Exhaustive HIB-Syn hyperparameter search over five predefined folds.

Run from the directory containing the HIB-Syn folder, for example:
    python HIB-Syn/hyperparameter_search.py --dataset DrugCombDB --setting warm_start
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterator, List, Optional


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPT = PROJECT_DIR / "train.py"
CLASSIFICATION_METRICS = ("auc", "aupr", "acc", "bacc", "f1", "mcc", "kappa")
REGRESSION_METRICS = ("mse", "rmse", "pearson")
METRIC_ALIASES = {"auroc": "auc"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-script", type=Path, default=TRAIN_SCRIPT)
    parser.add_argument("--data-root", type=Path, default=PROJECT_DIR / "dataset")
    parser.add_argument("--dataset", choices=("GDSC", "DrugCombDB"), default="DrugCombDB")
    parser.add_argument("--setting", choices=("warm_start", "drug", "drug_pairs", "cell_line"), default="warm_start")
    parser.add_argument("--task", choices=("classification", "regression"), default="classification")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Result directory. Default: "
            "HIB-Syn/results/<dataset>/hparam_search/<setting>."
        ),
    )
    parser.add_argument(
        "--max-combinations",
        type=int,
        default=None,
        help="Optional cap for a quick test. Omit to run the full Cartesian grid.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size-choices", default="512")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--morgan-path", type=Path)
    parser.add_argument("--mutation-path", type=Path)
    parser.add_argument("--mutation-format", choices=("auto", "wide", "long"), default="auto")
    parser.add_argument("--mutation-prevalence", type=float, default=0.0)
    parser.add_argument(
        "--select-metric",
        default=None,
        help="Metric used to select the best combination; default: auc for classification, mse for regression.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def parameter_space(batch_sizes: List[int]) -> Dict[str, List]:
    return {
        "hidden_dim": [256, 512],
        "latent_dim": [256, 512],
        "graph_layers": [3],
        "transformer_layers": [2],
        "heads": [4],
        "dropout": [0.1, 0.3, 0.5],
        "temperature": [0.2, 0.5],
        "gate_prior": [0.3, 0.7],
        "redundancy_weight": [0.5, 1.0],
        "lambda_adaptive": [1e-4, 1e-3],
        "lambda_fusion": [1e-4, 1e-3],
        "lr": [1e-5, 1e-4, 1e-3],
        "weight_decay": [1e-5, 0.0],
        "batch_size": batch_sizes,
    }


def iter_trials(space: Dict[str, List]) -> Iterator[Dict]:
    names = list(space)
    for values in itertools.product(*(space[name] for name in names)):
        params = dict(zip(names, values))
        if params["latent_dim"] % params["heads"] == 0:
            yield params


def count_trials(space: Dict[str, List]) -> int:
    return sum(1 for _ in iter_trials(space))


def read_test_metrics(metrics_path: Path, metric_names: List[str]) -> Dict[str, float]:
    with metrics_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    values = payload.get("test", payload)
    result = {}
    for metric in metric_names:
        value = values.get(metric)
        if value is None:
            raise KeyError(
                f"Metric '{metric}' not found in {metrics_path}; "
                f"found {sorted(values)}"
            )
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(
                f"Metric '{metric}' is not finite in {metrics_path}: {value}"
            )
        result[metric] = value
    return result


def read_summary(summary_path: Path) -> List[Dict]:
    """Load results from an earlier run, if present."""
    if not summary_path.is_file() or summary_path.stat().st_size == 0:
        return []
    with summary_path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_summary(summary_path: Path, columns: List[str], rows: List[Dict]) -> None:
    """Atomically replace the summary so interruption cannot leave it empty."""
    temporary_path = summary_path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
    temporary_path.replace(summary_path)


def sort_summary(rows: List[Dict], metric: str, maximize: bool) -> None:
    rows.sort(
        key=lambda item: (
            item.get("status") != "complete",
            (
                -float(item[f"{metric}_mean"])
                if maximize
                else float(item[f"{metric}_mean"])
            )
            if item.get("status") == "complete"
            else 0.0,
            item["trial"],
        )
    )


def restore_best(
    rows: List[Dict],
    metric: str,
    maximize: bool,
) -> tuple[Optional[float], Optional[int]]:
    """Recover the best score from completed trials in the existing summary."""
    completed = []
    for row in rows:
        if row.get("status") != "complete":
            continue
        try:
            score = float(row[f"{metric}_mean"])
            trial = int(row["trial"].replace("trial_", "", 1))
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(score):
            completed.append((score, trial))

    if not completed:
        return None, None
    return (max(completed) if maximize else min(completed))


def parameters_match(row: Dict, params: Dict) -> bool:
    """Return whether a saved trial still represents the current grid entry."""
    try:
        return all(
            math.isclose(float(row[name]), float(value), rel_tol=1e-12, abs_tol=0.0)
            for name, value in params.items()
        )
    except (KeyError, TypeError, ValueError):
        return False


def main() -> None:
    args = parse_args()
    args.train_script = args.train_script.resolve()
    args.data_root = args.data_root.resolve()
    args.output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else PROJECT_DIR / "results" / args.dataset / "hparam_search" / args.setting
    )
    if not args.train_script.is_file():
        raise FileNotFoundError(f"Training script not found: {args.train_script}")
    if args.max_combinations is not None and args.max_combinations < 1:
        raise ValueError("--max-combinations must be positive")

    batch_sizes = [
        int(value.strip())
        for value in args.batch_size_choices.split(",")
        if value.strip()
    ]
    if not batch_sizes or any(value < 1 for value in batch_sizes):
        raise ValueError("--batch-size-choices must be comma-separated positive integers")

    metric_names = list(
        CLASSIFICATION_METRICS
        if args.task == "classification"
        else REGRESSION_METRICS
    )
    metric = (args.select_metric or ("auc" if args.task == "classification" else "mse")).lower()
    metric = METRIC_ALIASES.get(metric, metric)
    if metric not in metric_names:
        raise ValueError(
            f"--select-metric must be one of {metric_names}; received '{metric}'"
        )
    maximize = metric.lower() not in {"mse", "rmse", "mae", "loss", "test_loss"}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for stale_trial_dir in args.output_dir.glob(".hib_syn_trial_*"):
        if stale_trial_dir.is_dir():
            shutil.rmtree(stale_trial_dir)

    space = parameter_space(batch_sizes)
    total_combinations = count_trials(space)
    run_count = min(total_combinations, args.max_combinations or total_combinations)
    print(
        f"Full grid: {total_combinations:,} combinations; "
        f"this run: {run_count:,} combinations x 5 folds = {run_count * 5:,} training runs.",
        flush=True,
    )

    parameter_names = list(space)
    columns = [
        "trial",
        "status",
        *parameter_names,
        *(
            column
            for metric_name in metric_names
            for column in (
                f"{metric_name}_mean",
                f"{metric_name}_std",
            )
        ),
        "error",
    ]
    summary_path = args.output_dir / "search_summary.csv"
    best_root = args.output_dir / "best_models"
    sort_metric = "auc" if args.task == "classification" else metric
    sort_maximize = sort_metric not in {"mse", "rmse", "mae", "loss", "test_loss"}

    summary_rows = read_summary(summary_path)
    summary_by_trial = {
        row["trial"]: row
        for row in summary_rows
        if row.get("trial")
    }

    selected_trials = list(itertools.islice(iter_trials(space), run_count))
    completed_trials = {
        f"trial_{index:08d}"
        for index, params in enumerate(selected_trials, start=1)
        if (
            summary_by_trial.get(f"trial_{index:08d}", {}).get("status")
            == "complete"
            and parameters_match(
                summary_by_trial[f"trial_{index:08d}"],
                params,
            )
        )
    }
    completed_rows = [summary_by_trial[name] for name in completed_trials]
    best_score, best_trial = restore_best(completed_rows, metric, maximize)
    remaining_count = run_count - len(completed_trials)
    print(
        f"Resume check: {len(completed_trials):,} completed, "
        f"{remaining_count:,} remaining.",
        flush=True,
    )
    sort_summary(summary_rows, sort_metric, sort_maximize)
    write_summary(summary_path, columns, summary_rows)


    for trial_index, params in enumerate(iter_trials(space), start=1):
        if args.max_combinations is not None and trial_index > args.max_combinations:
            break

        trial_name = f"trial_{trial_index:08d}"
        if trial_name in completed_trials:
            print(
                f"[{trial_index:,}/{run_count:,}] {trial_name} already complete; skipping.",
                flush=True,
            )
            continue

        row = {
            "trial": trial_name,
            "status": "running",
            **params,
            "error": "",
        }
        summary_by_trial[trial_name] = row
        summary_rows = list(summary_by_trial.values())
        sort_summary(summary_rows, sort_metric, sort_maximize)
        write_summary(summary_path, columns, summary_rows)
        fold_metrics: List[Dict[str, float]] = []

        print(
            f"\n[{trial_index:,}/{run_count:,}] params={params}",
            flush=True,
        )

        try:
            # All per-fold checkpoints, metrics, and histories live in this
            # temporary directory and are removed after this combination.
            with tempfile.TemporaryDirectory(
                prefix="hib_syn_trial_",
            ) as temporary_name:
                trial_temp = Path(temporary_name)
                fold_model_paths = []

                for fold in range(1, 6):
                    fold_out = trial_temp / f"fold_{fold}_output"
                    command = [
                        sys.executable,
                        "-u",
                        str(args.train_script),
                        "--data-root", str(args.data_root),
                        "--dataset", args.dataset,
                        "--setting", args.setting,
                        "--task", args.task,
                        "--fold", str(fold),
                        "--epochs", str(args.epochs),
                        "--patience", str(args.patience),
                        "--batch-size", str(params["batch_size"]),
                        "--workers", str(args.workers),
                        "--device", args.device,
                        "--output-dir", str(fold_out),
                        "--seed", str(args.seed + fold),
                        "--mutation-format", args.mutation_format,
                        "--mutation-prevalence", str(args.mutation_prevalence),
                        "--hidden-dim", str(params["hidden_dim"]),
                        "--latent-dim", str(params["latent_dim"]),
                        "--graph-layers", str(params["graph_layers"]),
                        "--transformer-layers", str(params["transformer_layers"]),
                        "--heads", str(params["heads"]),
                        "--dropout", str(params["dropout"]),
                        "--temperature", str(params["temperature"]),
                        "--gate-prior", str(params["gate_prior"]),
                        "--redundancy-weight", str(params["redundancy_weight"]),
                        "--lambda-adaptive", str(params["lambda_adaptive"]),
                        "--lambda-fusion", str(params["lambda_fusion"]),
                        "--lr", str(params["lr"]),
                        "--weight-decay", str(params["weight_decay"]),
                    ]
                    if args.morgan_path:
                        command += ["--morgan-path", str(args.morgan_path.resolve())]
                    if args.mutation_path:
                        command += ["--mutation-path", str(args.mutation_path.resolve())]

                    print(
                        f"  starting fold {fold}/5; epoch output:",
                        flush=True,
                    )
                    subprocess.run(
                        command,
                        check=True,
                        stderr=subprocess.STDOUT,
                    )

                    fold_dir = fold_out / args.dataset / args.setting / f"fold_{fold}"
                    metrics_path = fold_dir / "metrics.json"
                    model_path = fold_dir / "best_model.pt"
                    current_metrics = read_test_metrics(metrics_path, metric_names)
                    fold_metrics.append(current_metrics)
                    if not model_path.is_file():
                        raise FileNotFoundError(f"Best model not found: {model_path}")
                    fold_model_paths.append(model_path)
                    print(
                        "  fold {}: {}".format(
                            fold,
                            ", ".join(
                                f"{name}={current_metrics[name]:.6f}"
                                for name in metric_names
                            ),
                        ),
                        flush=True,
                    )

                row["status"] = "complete"
                metric_means = {}
                metric_stds = {}
                for metric_name in metric_names:
                    values = [item[metric_name] for item in fold_metrics]
                    metric_means[metric_name] = mean(values)
                    metric_stds[metric_name] = (
                        stdev(values) if len(values) > 1 else 0.0
                    )
                    row[f"{metric_name}_mean"] = metric_means[metric_name]
                    row[f"{metric_name}_std"] = metric_stds[metric_name]

                trial_mean = metric_means[metric]
                trial_std = metric_stds[metric]

                is_better = (
                    best_score is None
                    or (trial_mean > best_score if maximize else trial_mean < best_score)
                )
                if is_better:
                    if best_root.exists():
                        shutil.rmtree(best_root)
                    best_root.mkdir(parents=True)
                    for fold, model_path in enumerate(fold_model_paths, start=1):
                        shutil.copy2(model_path, best_root / f"fold_{fold}.pt")
                    best_score = trial_mean
                    best_trial = trial_index
                    print(
                        f"  new best: mean {metric}={trial_mean:.6f} "
                        f"+/- {trial_std:.6f}",
                        flush=True,
                    )

        except Exception as exc:
            row["status"] = "failed"
            row["error"] = str(exc)
            print(f"  failed: {exc}", flush=True)

        summary_by_trial[trial_name] = row
        summary_rows = list(summary_by_trial.values())
        sort_summary(summary_rows, sort_metric, sort_maximize)
        write_summary(summary_path, columns, summary_rows)
    if best_score is None:
        raise RuntimeError(f"No successful trial. See {summary_path}")
    print(
        f"\nSearch finished. Best trial {best_trial}: "
        f"{metric}={best_score:.6f}",
        flush=True,
    )
    print(f"Five-fold models: {best_root}", flush=True)
    print(f"Summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
