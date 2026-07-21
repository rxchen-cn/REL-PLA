from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class DataConfig:
    train_csv: str = "datasets/pdbbind/train.csv"
    val_csv: str = "datasets/pdbbind/val.csv"
    test_csv: str = "datasets/pdbbind/test.csv"
    extra_test_csv: Optional[str] = None
    extra_test_name: Optional[str] = None


@dataclass
class EncoderConfig:
    protein_model_name: str = "your/model/path/esm2_t33_650M_UR50D"
    ligand_model_name: str = "your/model/path/ChemBERTa-77M-MTR"
    protein_max_length: int = 1080
    ligand_max_length: int = 256
    batch_size: int = 8


@dataclass
class RetrievalConfig:
    top_k: int = 10
    sample_k: int = 3
    train_repeat: int = 3
    protein_weight: float = 0.5
    ligand_weight: float = 0.5
    ligand_fp_bits: int = 1024


@dataclass
class PromptConfig:
    affinity_text_format: str = "{:.2f}"
    affinity_prefix: str = "Binding affinity: "
    similarity_text_format: str = "{:.4f}"
    similarity_prefix: str = "Similarity: "
    header_text: str = (
        "You are given several protein-ligand complexes with known binding affinities.\n"
        "Infer the binding affinity of a new complex based on their similarity.\n\n"
    )
    query_text: str = "[Query]\n"
    use_bos_token: bool = True


@dataclass
class ModelConfig:
    llm_path: str = "your/model/path/Meta-Llama-3-8B"
    hidden_size: int = 4096
    freeze_llm: bool = True
    lora_enable: bool = True
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    protein_num_queries: int = 32
    protein_abstractor_layers: int = 2
    protein_abstractor_heads: int = 16
    protein_abstractor_intermediate_size: int = 3072
    ligand_num_queries: int = 12
    ligand_abstractor_layers: int = 2
    ligand_abstractor_heads: int = 12
    ligand_abstractor_intermediate_size: int = 1024
    abstractor_dropout: float = 0.1
    reg_head_dropout: float = 0.1
    append_modality_eos: bool = True
    torch_dtype: str = "bfloat16"  # float32 | float16 | bfloat16


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 30
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    eval_batch_size: int = 16
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    min_lr_ratio: float = 0.0
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    num_workers: int = 0
    log_every: int = 20
    output_dir: str = "outputs/pdbbind"
    report_to_wandb: bool = True
    wandb_project: str = "rel-pla"
    run_name: Optional[str] = None
    device: str = "cuda"


@dataclass
class ArtifactConfig:
    embedding_dir: str = "artifacts/embeddings/pdbbind"
    retrieval_cache_path: str = "artifacts/retrieval/pdbbind_neighbors.pt"
    best_ckpt_path: str = "outputs/pdbbind/best.pt"


@dataclass
class RelPLAConfig:
    data: DataConfig = field(default_factory=DataConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    artifact: ArtifactConfig = field(default_factory=ArtifactConfig)


def _normalize_split_name(name: str) -> str:
    split_name = str(name).strip()
    if not split_name:
        raise ValueError("Split name cannot be empty.")
    if not split_name.replace("_", "").isalnum():
        raise ValueError(
            f"Invalid split name `{split_name}`. Only letters, digits, and underscores are allowed."
        )
    return split_name


def get_split_paths(data_cfg: DataConfig, include_train: bool = True) -> Dict[str, str]:
    split_paths: Dict[str, str] = {}
    if include_train:
        split_paths["train"] = data_cfg.train_csv
    split_paths["val"] = data_cfg.val_csv
    split_paths["test"] = data_cfg.test_csv

    extra_csv = str(data_cfg.extra_test_csv).strip() if data_cfg.extra_test_csv is not None else ""
    if extra_csv:
        extra_name_raw = str(data_cfg.extra_test_name).strip() if data_cfg.extra_test_name is not None else ""
        if not extra_name_raw:
            raise ValueError("data.extra_test_name must be set when data.extra_test_csv is provided.")
        extra_name = _normalize_split_name(extra_name_raw)
        if extra_name in split_paths:
            raise ValueError(f"Duplicate split name `{extra_name}` in data config.")
        split_paths[extra_name] = extra_csv

    return split_paths


def _update_dataclass(dc_obj: Any, payload: Dict[str, Any]) -> None:
    for key, value in payload.items():
        if not hasattr(dc_obj, key):
            raise KeyError(f"Unknown config field: {dc_obj.__class__.__name__}.{key}")
        cur = getattr(dc_obj, key)
        if hasattr(cur, "__dataclass_fields__") and isinstance(value, dict):
            _update_dataclass(cur, value)
        else:
            setattr(dc_obj, key, value)


def load_config(path: str | Path) -> RelPLAConfig:
    cfg = RelPLAConfig()
    with open(path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    if not isinstance(payload, dict):
        raise ValueError("Config file must contain a mapping.")
    _update_dataclass(cfg, payload)

    run_name = cfg.train.run_name
    if run_name is None:
        cfg.train.run_name = Path(path).stem
    return cfg


def save_config(config: RelPLAConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "data": vars(config.data),
        "encoder": vars(config.encoder),
        "retrieval": vars(config.retrieval),
        "prompt": vars(config.prompt),
        "model": vars(config.model),
        "train": vars(config.train),
        "artifact": vars(config.artifact),
    }
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
