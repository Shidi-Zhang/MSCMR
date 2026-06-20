# MSCMR

MSCMR 是一个面向临床用药推荐的深度学习框架，融合了诊断、手术、药物分子结构、因果图和 DDI 约束。模型以患者多次就诊记录为输入，预测当前就诊应推荐的药物集合，并在训练过程中约束潜在药物相互作用风险。

## 项目结构

```text
MSCMR/
├── data/
│   ├── mimic3/
│   ├── mimic4/
│   └── eicu/
├── saved/
├── src/
│   ├── main.py
│   ├── training.py
│   ├── util.py
│   ├── modules/
│   │   ├── MSCMR.py
│   │   ├── causal_construction.py
│   │   ├── homo_relation_graph.py
│   │   └── structure_learner_context.py
│   ├── utils/
│   │   ├── generate_biobert_emb.py
│   │   ├── generate_biobert_emb_iv.py
│   │   ├── generate_biobert_emb_eicu.py
│   │   └── biobert/
│   └── molt5-base-smiles2caption/
└── README.md
```

核心文件说明：

- `src/main.py`：训练和测试入口，负责加载数据、构建模型、启动训练/测试。
- `src/modules/MSCMR.py`：MSCMR 主模型，包括分子表示、结构学习、因果审查和 DDI 损失。
- `src/modules/structure_learner_context.py`：结合 BioBERT 与 MolT5 表征的动态结构学习模块。
- `src/modules/causal_construction.py`：构造 visit 级因果图和诊断/手术到药物的因果效应。
- `src/training.py`：训练、验证、测试和指标统计。
- `data/*/processing.py`：MIMIC-III / MIMIC-IV 数据预处理脚本。

## 大模型文件下载

由于 BioBERT 和 MolT5 的模型权重文件较大，建议不要直接上传到 GitHub。本项目默认不包含以下两个目录中的大模型文件：

```text
src/utils/biobert/
src/molt5-base-smiles2caption/
```

请在运行代码前自行下载对应模型，并放到上面的本地路径。

BioBERT 下载地址：

- Hugging Face: https://huggingface.co/dmis-lab/biobert-base-cased-v1.1
- 官方 GitHub: https://github.com/dmis-lab/biobert

MolT5 下载地址：

- Hugging Face: https://huggingface.co/laituan245/molt5-base-smiles2caption

推荐使用 `huggingface_hub` 下载：

```bash
pip install huggingface_hub

huggingface-cli download dmis-lab/biobert-base-cased-v1.1 \
  --local-dir src/utils/biobert

huggingface-cli download laituan245/molt5-base-smiles2caption \
  --local-dir src/molt5-base-smiles2caption
```

如果在 Windows PowerShell 中运行，可以写成单行：

```powershell
huggingface-cli download dmis-lab/biobert-base-cased-v1.1 --local-dir src/utils/biobert
huggingface-cli download laituan245/molt5-base-smiles2caption --local-dir src/molt5-base-smiles2caption
```

下载完成后，请确认目录中至少包含类似文件：

```text
src/utils/biobert/config.json
src/utils/biobert/pytorch_model.bin
src/utils/biobert/vocab.txt

src/molt5-base-smiles2caption/config.json
src/molt5-base-smiles2caption/pytorch_model.bin
src/molt5-base-smiles2caption/tokenizer.json
src/molt5-base-smiles2caption/spiece.model
```

本项目代码使用本地路径加载模型，因此建议保持目录名不变。

## 环境要求

建议使用 Linux 或 Windows + Conda 环境运行。GPU 训练需要 NVIDIA GPU、CUDA 驱动以及支持 CUDA 的 PyTorch。

推荐环境：

- Python 3.8+
- PyTorch CUDA 版本
- torch-geometric
- transformers
- sentencepiece
- numpy
- pandas
- scikit-learn
- matplotlib
- networkx
- dill
- rdkit
- tqdm
- statsmodels
- dowhy
- cdt

示例安装方式：

```bash
conda create -n mscmr python=3.8 -y
conda activate mscmr

# 请根据本机 CUDA 版本安装对应的 PyTorch CUDA 包
# 例如 CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

pip install torch-geometric transformers sentencepiece numpy pandas scikit-learn matplotlib networkx dill tqdm statsmodels dowhy cdt
conda install -c conda-forge rdkit -y
```

安装完成后可以检查 GPU 是否可用：

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

输出 `True` 说明 PyTorch 可以使用 GPU。

## 数据准备

项目默认读取已经处理好的数据文件：

```text
data/{dataset}/output/records_final.pkl
data/{dataset}/output/voc_final.pkl
data/{dataset}/output/ddi_A_final.pkl
data/{dataset}/output/ddi_mask_H.pkl
data/{dataset}/input/idx2drug.pkl
data/{dataset}/graphs/Diag_Med_relevance.pkl
data/{dataset}/graphs/Proc_Med_relevance.pkl
data/{dataset}/embeddings/biobert_diag_emb.pt
data/{dataset}/embeddings/biobert_proc_emb.pt
```

其中 `{dataset}` 可取：

- `mimic3`
- `mimic4`

如果需要重新预处理数据，可以进入对应数据目录运行：

```bash
cd data/mimic3
python processing.py
```

或：

```bash
cd data/mimic4
python processing.py
```

## BioBERT 表征生成

模型会优先加载诊断和手术的 BioBERT 预训练表征：

```text
data/{dataset}/embeddings/biobert_diag_emb.pt
data/{dataset}/embeddings/biobert_proc_emb.pt
```

如果文件不存在，程序会给出 warning，并退化为随机初始化 embedding。

生成 MIMIC-III 表征：

```bash
cd src
python utils/generate_biobert_emb.py
```

生成 MIMIC-IV 表征：

```bash
cd src
python utils/generate_biobert_emb_iv.py
```

注意：如果脚本中的项目路径与你本地目录名不一致，请将脚本里的数据路径改为当前项目路径。

## 开启 GPU

```bash
cd src
python main.py --dataset mimic3 --device 0
```

如果想强制使用 CPU，可以传入负数：

```bash
cd src
python main.py --dataset mimic3 --device -1
```

## 训练

由于代码中的数据路径是相对 `src/` 写的，建议从 `src` 目录启动训练：

```bash
cd src
python main.py --dataset mimic3 --device 0 --epochs 25 --dim 128 --lr 5e-4 --dp 0.7
```

MIMIC-IV：

```bash
cd src
python main.py --dataset mimic4 --device 0 --epochs 25 --dim 128 --lr 5e-4 --dp 0.7
```

常用参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--dataset` | `mimic3` | 数据集名称，支持 `mimic3` / `mimic4` |
| `--device` | `0` | GPU 编号；负数表示 CPU |
| `--dim` | `128` | 模型隐藏维度 |
| `--batch_size` | `1` | 梯度累积 batch size |
| `--lr` | `5e-4` | 学习率 |
| `--dp` | `0.7` | dropout ratio |
| `--regular` | `0.005` | 正则化参数 |
| `--target_ddi` | `0.06` | 训练期望 DDI rate |
| `--coef` | `2.5` | DDI loss annealing 系数 |
| `--epochs` | `25` | 训练轮数 |

训练完成后，模型会保存到：

```text
saved/{dataset}/trained_model_{best_jaccard}
```

## 测试

使用已经训练好的模型进行测试：

```bash
cd src
python main.py --dataset mimic3 --Test True --resume_path ../saved/mimic3/trained_model_0.5598 --device 0
```

如果使用 MIMIC-IV：

```bash
cd src
python main.py --dataset mimic4 --Test True --resume_path ../saved/mimic4/trained_model_0.5052 --device 0
```

测试阶段会输出：

- DDI Rate
- Jaccard
- PRAUC
- Average Precision
- Average Recall
- Average F1
- Average Medication Count
- False Positive Rate
- False Negative Rate

## Debug 模式

Debug 模式会只使用少量样本和较少 epoch，适合检查代码流程：

```bash
cd src
python main.py --dataset mimic3 --debug True --device 0
```

## 注意事项

1. 请优先从 `src` 目录运行 `main.py`，否则 `../data/...` 和本地 MolT5 路径可能找不到。
2. 使用 GPU 前，请确认 `torch.cuda.is_available()` 输出为 `True`。
3. 如果出现 `No module named dill`、`No module named torch_geometric` 等错误，说明当前 Python 环境缺少依赖。
4. 因果图和因果效应文件如果不存在，程序会自动构建，但这个过程可能非常耗时。
5. `saved/{dataset}` 目录需要存在，否则保存模型和图像报告时可能报错。
6. 如果使用 `mimic4`，请确认 `src/util.py` 中与数据集相关的默认路径没有仍然固定为 `mimic3`。

## 快速开始

```bash
conda activate mscmr
cd src

# 检查 GPU
python -c "import torch; print(torch.cuda.is_available())"

# 开始训练
python main.py --dataset mimic3 --device 0 --epochs 25

# 使用训练好的模型测试
python main.py --dataset mimic3 --Test True --resume_path ../saved/mimic3/trained_model_0.5598 --device 0
```
