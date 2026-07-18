# MSCMR

MSCMR is a deep learning framework for clinical medication recommendation that integrates diagnoses, procedures, drug molecular structures, causal graphs, and drug-drug interaction (DDI) constraints. Given a patient's longitudinal visit records, the model predicts the set of medications to recommend for the current visit while constraining the potential risk of drug-drug interactions during training.

## Project Structure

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

Key files:

- `src/main.py`: The training and testing entry point. It loads data, constructs the model, and starts training or testing.
- `src/modules/MSCMR.py`: The main MSCMR model, including molecular representations, structure learning, causal review, and the DDI loss.
- `src/modules/structure_learner_context.py`: A dynamic structure-learning module that combines BioBERT and MolT5 representations.
- `src/modules/causal_construction.py`: Constructs visit-level causal graphs and estimates the causal effects of diagnoses and procedures on medications.
- `src/training.py`: Implements training, validation, testing, and metric calculation.
- `data/*/processing.py`: Data preprocessing scripts for MIMIC-III and MIMIC-IV.

## Downloading Large Model Files

Because the BioBERT and MolT5 model weights are large, we recommend not uploading them directly to GitHub. By default, this project does not include the large model files in the following directories:

```text
src/utils/biobert/
src/molt5-base-smiles2caption/
```

Before running the code, download the corresponding models and place them in the local directories shown above.

BioBERT download links:

- Hugging Face: https://huggingface.co/dmis-lab/biobert-base-cased-v1.1
- Official GitHub repository: https://github.com/dmis-lab/biobert

MolT5 download link:

- Hugging Face: https://huggingface.co/laituan245/molt5-base-smiles2caption

We recommend downloading the models with `huggingface_hub`:

```bash
pip install huggingface_hub

huggingface-cli download dmis-lab/biobert-base-cased-v1.1 \
  --local-dir src/utils/biobert

huggingface-cli download laituan245/molt5-base-smiles2caption \
  --local-dir src/molt5-base-smiles2caption
```

When using Windows PowerShell, run each command on a single line:

```powershell
huggingface-cli download dmis-lab/biobert-base-cased-v1.1 --local-dir src/utils/biobert
huggingface-cli download laituan245/molt5-base-smiles2caption --local-dir src/molt5-base-smiles2caption
```

After downloading, verify that the directories contain at least the following files or their equivalents:

```text
src/utils/biobert/config.json
src/utils/biobert/pytorch_model.bin
src/utils/biobert/vocab.txt

src/molt5-base-smiles2caption/config.json
src/molt5-base-smiles2caption/pytorch_model.bin
src/molt5-base-smiles2caption/tokenizer.json
src/molt5-base-smiles2caption/spiece.model
```

The project loads these models from local paths, so we recommend keeping the directory names unchanged.

## Requirements

We recommend running the project on Linux or Windows with Conda. GPU training requires an NVIDIA GPU, a CUDA driver, and a CUDA-enabled build of PyTorch.

Recommended environment:

- Python 3.8+
- CUDA-enabled PyTorch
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

Example installation:

```bash
conda create -n mscmr python=3.8 -y
conda activate mscmr

# Install the PyTorch CUDA package that matches your local CUDA version.
# For example, for CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

pip install torch-geometric transformers sentencepiece numpy pandas scikit-learn matplotlib networkx dill tqdm statsmodels dowhy cdt
conda install -c conda-forge rdkit -y
```

After installation, check whether the GPU is available:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

An output of `True` indicates that PyTorch can use the GPU.

## Data Preparation

By default, the project loads the following preprocessed data files:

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

Supported values of `{dataset}` are:

- `mimic3`
- `mimic4`

To preprocess the data again, enter the corresponding dataset directory and run:

```bash
cd data/mimic3
python processing.py
```

or:

```bash
cd data/mimic4
python processing.py
```

## Generating BioBERT Representations

The model preferentially loads pretrained BioBERT representations for diagnoses and procedures:

```text
data/{dataset}/embeddings/biobert_diag_emb.pt
data/{dataset}/embeddings/biobert_proc_emb.pt
```

If these files do not exist, the program issues a warning and falls back to randomly initialized embeddings.

Generate MIMIC-III representations:

```bash
cd src
python utils/generate_biobert_emb.py
```

Generate MIMIC-IV representations:

```bash
cd src
python utils/generate_biobert_emb_iv.py
```

Note: If the project path in a script does not match your local directory name, update the data path in that script to point to the current project directory.

## Using a GPU

```bash
cd src
python main.py --dataset mimic3 --device 0
```

To force the program to use the CPU, pass a negative device ID:

```bash
cd src
python main.py --dataset mimic3 --device -1
```

## Training

Because the data paths in the code are relative to `src/`, we recommend starting training from the `src` directory:

```bash
cd src
python main.py --dataset mimic3 --device 0 --epochs 25 --dim 128 --lr 5e-4 --dp 0.7
```

For MIMIC-IV:

```bash
cd src
python main.py --dataset mimic4 --device 0 --epochs 25 --dim 128 --lr 5e-4 --dp 0.7
```

Common arguments:

| Argument       | Default  | Description                                  |
| -------------- | -------- | -------------------------------------------- |
| `--dataset`    | `mimic3` | Dataset name; supports `mimic3` and `mimic4` |
| `--device`     | `0`      | GPU ID; a negative value selects the CPU     |
| `--dim`        | `128`    | Model hidden dimension                       |
| `--batch_size` | `1`      | Batch size for gradient accumulation         |
| `--lr`         | `5e-4`   | Learning rate                                |
| `--dp`         | `0.7`    | Dropout ratio                                |
| `--regular`    | `0.005`  | Regularization coefficient                   |
| `--target_ddi` | `0.06`   | Target DDI rate during training              |
| `--coef`       | `2.5`    | DDI loss annealing coefficient               |
| `--epochs`     | `25`     | Number of training epochs                    |

After training, the model is saved to:

```text
saved/{dataset}/trained_model_{best_jaccard}
```

## Testing

Test a trained model with:

```bash
cd src
python main.py --dataset mimic3 --Test True --resume_path ../saved/mimic3/trained_model_0.5598 --device 0
```

For MIMIC-IV:

```bash
cd src
python main.py --dataset mimic4 --Test True --resume_path ../saved/mimic4/trained_model_0.5052 --device 0
```

The testing stage reports:

- DDI Rate
- Jaccard
- PRAUC
- Average Precision
- Average Recall
- Average F1
- Average Medication Count
- False Positive Rate
- False Negative Rate

## Debug Mode

Debug mode uses a small number of samples and fewer epochs, making it useful for checking the execution flow:

```bash
cd src
python main.py --dataset mimic3 --debug True --device 0
```

## Notes

1. Run `main.py` from the `src` directory whenever possible; otherwise, the program may not find `../data/...` or the local MolT5 path.
2. Before using the GPU, verify that `torch.cuda.is_available()` returns `True`.
3. Errors such as `No module named dill` or `No module named torch_geometric` indicate that dependencies are missing from the active Python environment.
4. If the causal graph and causal effect files do not exist, the program builds them automatically. This process may take a long time.
5. The `saved/{dataset}` directory must exist; otherwise, errors may occur when saving the model or graph reports.
6. When using `mimic4`, verify that dataset-specific default paths in `src/util.py` are not still hard-coded to `mimic3`.

## Quick Start

```bash
conda activate mscmr
cd src

# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"

# Start training
python main.py --dataset mimic3 --device 0 --epochs 25

# Test a trained model
python main.py --dataset mimic3 --Test True --resume_path ../saved/mimic3/trained_model_0.5598 --device 0
```
