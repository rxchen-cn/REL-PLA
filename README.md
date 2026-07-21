# REL-PLA

REL-PLA is a retrieval-enhanced method for protein-ligand binding affinity prediction. It uses ESM-2 and ChemBERTa to encode proteins and ligands, and combines similar-sample retrieval, Llama 3 8B, and LoRA for binding affinity prediction.

## 1. Environment Setup

```bash
conda create -n relpla python=3.10 -y
conda activate relpla
pip install -r requirements.txt
```

## 2. Download Pretrained Models

This project uses the following models:

- `meta-llama/Meta-Llama-3-8B`
- `facebook/esm2_t33_650M_UR50D`
- `DeepChem/ChemBERTa-77M-MTR`

Download the models and specify their local paths in `configs/pdbbind.yaml` and `configs/pdbbind_general.yaml`:

```yaml
encoder:
  protein_model_name: "your/model/path/esm2_t33_650M_UR50D"
  ligand_model_name: "your/model/path/ChemBERTa-77M-MTR"

model:
  llm_path: "your/model/path/Meta-Llama-3-8B"
```

## 3. Reproduction

The following commands use `configs/pdbbind.yaml`, which trains on the PDBbind refined set.

### Precompute Embeddings

```bash
python scripts/precompute_embeddings.py --config configs/pdbbind.yaml
```

### Build the Retrieval Cache

```bash
python scripts/build_retrieval_cache.py --config configs/pdbbind.yaml
```

### Train

```bash
python scripts/train.py --config configs/pdbbind.yaml
```

### Evaluate

```bash
python scripts/eval.py --config configs/pdbbind.yaml
```

To reproduce the PDBbind general experiment, replace the configuration file in the commands above with `configs/pdbbind_general.yaml`.
