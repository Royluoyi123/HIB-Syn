# HIB-Syn

HIB-Syn 用于预测药物组合在指定细胞系中的协同作用。模型结合药物分子图、Morgan 指纹和预计算的 LLM 嵌入，以及细胞系的基因表达、突变和 LLM 嵌入。两种药物共享编码器，药物 A、药物 B 和细胞系表示经过 Transformer 后拼接，输出协同预测。

## 运行环境

建议使用 **Python 3.10**。可以用 CPU 运行，也可以用支持 CUDA 的 NVIDIA GPU 加速训练。GPU 用户需要安装与本机驱动兼容的 CUDA 版 PyTorch。没有 NVIDIA GPU 时，训练命令使用 `--device cpu`。

在仓库根目录（包含 `README.md` 和 `train.py` 的目录）执行以下命令。激活命令适用于 macOS 和 Linux：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

依赖为 PyTorch（≥2.0）、PyTorch Geometric（≥2.3）、RDKit（≥2022.9）、NumPy、pandas 和 scikit-learn。版本下限见 [requirements.txt](requirements.txt)。LLM 嵌入从本地文件读取，运行训练无需调用 LLM API。

## 数据集目录

克隆代码后，把你已获取的数据放在 **仓库根目录下的 `dataset/`**，与 `train.py` 同级。目录名区分大小写。GDSC 和 DrugCombDB 各有一套输入文件，共用 `LLM_features/` 中的嵌入。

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
    ├── DrugCombDB/                 # 文件与划分目录同 GDSC
    └── LLM_features/
        ├── ensem_emb_deepsynergydrug_default_all.pickle
        └── ensem_emb_deepsynergycellline_default_all.pickle
```

- 每个划分目录使用同样的 `train_<fold>.csv` 和 `test_<fold>.csv` 命名。CSV 至少包含 `drug_a`、`drug_b`、`cell_line` 和 `synergy` 四列。随附划分中的 `synergy` 为分类标签时，使用 0 和 1。
- 药物 SMILES 表的前两列依次为药名和 SMILES，表达表首列为细胞系名称。将突变表命名为 `cell_line_gene_mutation.csv` 并放在相应数据集目录内，当前加载器会直接读取该文件。
- 如果数据存放在仓库外，训练时把 `--data-root` 指向包含 `GDSC/`、`DrugCombDB/` 或所用数据集子目录及 `LLM_features/` 的目录，并用 `--morgan-path` 指定对应的指纹文件。

已有 `morgan.npz` 时可直接训练。如果需要重新生成指纹，以 GDSC 为例：

```bash
python generate_morgan.py \
  --input dataset/GDSC/drug_smiles.csv \
  --output dataset/GDSC/morgan.npz \
  --radius 2 --n-bits 1024
```

## 训练

从仓库根目录运行 GDSC 的 `warm_start` 第 1 折：

```bash
python train.py \
  --data-root dataset \
  --dataset GDSC --setting warm_start --fold 1 \
  --morgan-path dataset/GDSC/morgan.npz \
  --output-dir results --device auto
```

`--device auto` 优先使用 CUDA，否则回退到 CPU。也可以显式指定 `--device cpu` 或 `--device cuda:0`。运行 DrugCombDB 时，同时把 `--dataset` 改为 `DrugCombDB`，把指纹路径改为 `dataset/DrugCombDB/morgan.npz`。默认任务为分类。

以上命令将检查点 `best_model.pt`、训练记录 `history.jsonl` 和指标 `metrics.json` 写到 `results/GDSC/warm_start/fold_1/`。当前训练脚本用 `test_<fold>.csv` 监控训练并选择检查点，因此其中的指标对应参与模型选择的划分。

## 主要文件

| 文件 | 用途 |
| --- | --- |
| `data.py`、`mutation.py` | 加载数据和特征，构建分子图并处理突变表 |
| `model.py` | HIB-Syn 模型 |
| `generate_morgan.py` | 从 SMILES 生成 1024 位 Morgan 指纹 |
| `train.py` | 训练、评估并保存检查点 |
| `hyperparameter_search.py` | 超参数搜索 |
| `predict.py` | 使用训练好的检查点批量预测 |

`dataset/`、`results/`、`ablation/` 和 `experiments/` 是本地目录，已在 `.gitignore` 中排除。
