# HIB-Syn

Hierarchical Information Bottleneck Learning for Multimodal Drug Synergy Prediction

## Environment

Python 3.10 is recommended. Training can run on a CPU or on an NVIDIA GPU with a CUDA-enabled build of PyTorch compatible with the installed driver.

From the repository root, create a virtual environment and install the dependencies. The activation command below is for macOS and Linux.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The project depends on PyTorch (≥2.0), PyTorch Geometric (≥2.3), RDKit (≥2022.9), NumPy, pandas, and scikit-learn. See [requirements.txt](requirements.txt) for the full list. The LLM embeddings are precomputed and loaded from disk.

## Datasets

The repository includes the datasets in [`dataset/`](dataset/), alongside `train.py`. Keep the directory and file names as shown below. GDSC and DrugCombDB have the same input layout and share the embeddings in `LLM_features/`.

```text
HIB-Syn/
├── train.py
└── dataset/
    ├── GDSC/
    │   ├── drug_smiles.csv
    │   ├── cell_line_gene_expression.csv
    │   ├── cell_line_gene_mutation.csv
    │   ├── morgan.npz
    │   ├── warm_start/
    │   │   ├── train_1.csv … train_5.csv
    │   │   └── test_1.csv  … test_5.csv
    │   ├── drug/
    │   ├── drug_pairs/
    │   └── cell_line/
    ├── DrugCombDB/                 # Same layout as GDSC
    ├── A375/
    ├── AstraZeneca/
    └── LLM_features/
        ├── ensem_emb_deepsynergydrug_default_all.pickle
        └── ensem_emb_deepsynergycellline_default_all.pickle
```

- The training script accepts `GDSC` and `DrugCombDB` as dataset names. Each split directory contains `train_<fold>.csv` and `test_<fold>.csv` files with the columns `drug_a`, `drug_b`, `cell_line`, and `synergy`. Use binary labels (0 or 1) for classification.
- The first two columns of `drug_smiles.csv` contain the drug name and SMILES string. The first column of `cell_line_gene_expression.csv` contains the cell line name. The loader reads `cell_line_gene_mutation.csv` from the same dataset directory.
- To use data stored elsewhere, point `--data-root` to the directory containing the selected dataset folder and `LLM_features/`. Use `--morgan-path` to specify a different fingerprint file.

The supplied `morgan.npz` files are ready to use. To regenerate the GDSC fingerprints, run:

```bash
python generate_morgan.py \
  --input dataset/GDSC/drug_smiles.csv \
  --output dataset/GDSC/morgan.npz \
  --radius 2 --n-bits 1024
```

## Training

Run the first GDSC `warm_start` fold from the repository root:

```bash
python train.py \
  --data-root dataset \
  --dataset GDSC --setting warm_start --fold 1 \
  --morgan-path dataset/GDSC/morgan.npz \
  --output-dir results --device auto
```

With `--device auto`, the script uses CUDA when available and otherwise runs on the CPU. To select a device explicitly, use `--device cpu` or `--device cuda:0`. To train on DrugCombDB, set `--dataset DrugCombDB` and use `dataset/DrugCombDB/morgan.npz` for the fingerprint file. Classification is the default task.

This command writes `best_model.pt`, `history.jsonl`, and `metrics.json` to `results/GDSC/warm_start/fold_1/`. The training script monitors `test_<fold>.csv` to select the best checkpoint, so the reported metrics describe the same split used for checkpoint selection.

## Project files

| File | Purpose |
| --- | --- |
| `data.py`, `mutation.py` | Load datasets and features, construct molecular graphs, and process mutation tables |
| `model.py` | Define the HIB-Syn model |
| `generate_morgan.py` | Generate 1024-bit Morgan fingerprints from SMILES |
| `train.py` | Train and evaluate the model and save checkpoints |
| `hyperparameter_search.py` | Search hyperparameter combinations |
| `predict.py` | Run batch prediction from a trained checkpoint |

The local directories `results/`, `ablation/`, and `experiments/` are excluded from Git.
