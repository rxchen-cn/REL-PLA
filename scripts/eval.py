#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relpla.config import get_split_paths, load_config
from relpla.data import EvalRagDataset, RagBatchCollator, load_embedding_store
from relpla.metrics import compute_regression_metrics
from relpla.model import RelPLARegressor
from relpla.retrieval import rank_neighbors_from_components
from relpla.utils import ensure_parent, resolve_device, seed_worker, set_seed


def _neighbors_from_raw_cache(cache: dict, split: str, cfg) -> tuple[np.ndarray, np.ndarray]:
    protein_key = f"{split}_protein_sim"
    ligand_key = f"{split}_ligand_sim"
    protein_sim = cache.get(protein_key)
    ligand_sim = cache.get(ligand_key)
    if protein_sim is None or ligand_sim is None:
        raise ValueError(
            f"Retrieval cache missing `{protein_key}` or `{ligand_key}`. "
            "Please rerun scripts/build_retrieval_cache.py."
        )

    protein_rows = protein_sim.numpy()
    ligand_rows = ligand_sim.numpy()
    neighbor_ids, neighbor_scores = rank_neighbors_from_components(
        protein_rows=protein_rows,
        ligand_rows=ligand_rows,
        protein_weight=cfg.retrieval.protein_weight,
        ligand_weight=cfg.retrieval.ligand_weight,
        top_k=cfg.retrieval.top_k,
        remove_self=False,
    )
    return neighbor_ids, neighbor_scores.astype(np.float32, copy=False)


def _build_eval_loader(split: str, cfg, train_store, cache: dict) -> DataLoader:
    emb_dir = Path(cfg.artifact.embedding_dir)
    query_store = load_embedding_store(emb_dir / f"{split}.pt")
    neighbor_ids, neighbor_scores = _neighbors_from_raw_cache(cache, split=split, cfg=cfg)
    dataset = EvalRagDataset(
        query_store=query_store,
        train_store=train_store,
        query_neighbor_ids=neighbor_ids,
        query_neighbor_scores=neighbor_scores,
        sample_k=cfg.retrieval.sample_k,
    )
    return DataLoader(
        dataset,
        batch_size=cfg.train.eval_batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        collate_fn=RagBatchCollator(),
        worker_init_fn=seed_worker,
    )


@torch.no_grad()
def _predict(model: torch.nn.Module, loader: DataLoader, device: torch.device, split: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true = []
    y_pred = []
    query_idx = []
    batch_iter = tqdm(loader, total=len(loader), desc=f"Evaluating {split}", unit="batch")
    for batch in batch_iter:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(
            query_h_p=batch["query_h_p"],
            query_h_l=batch["query_h_l"],
            query_m_p=batch["query_m_p"],
            query_m_l=batch["query_m_l"],
            neighbor_h_p=batch["neighbor_h_p"],
            neighbor_h_l=batch["neighbor_h_l"],
            neighbor_m_p=batch["neighbor_m_p"],
            neighbor_m_l=batch["neighbor_m_l"],
            neighbor_y=batch["neighbor_y"],
            neighbor_s=batch["neighbor_s"],
            labels=None,
        )
        y_pred.append(out["pred"].detach().cpu().numpy().reshape(-1))
        y_true.append(batch["query_y"].detach().cpu().numpy().reshape(-1))
        query_idx.append(batch["query_idx"].detach().cpu().numpy().reshape(-1))

    y_true_arr = np.concatenate(y_true) if y_true else np.empty(0, dtype=np.float32)
    y_pred_arr = np.concatenate(y_pred) if y_pred else np.empty(0, dtype=np.float32)
    query_idx_arr = np.concatenate(query_idx) if query_idx else np.empty(0, dtype=np.int64)

    if query_idx_arr.size > 0:
        order = np.argsort(query_idx_arr)
        y_true_arr = y_true_arr[order]
        y_pred_arr = y_pred_arr[order]

    return y_true_arr, y_pred_arr


def _print_metrics(split: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    metrics = compute_regression_metrics(y_true, y_pred)
    metrics = {f"{split}_{k}": v for k, v in metrics.items()}
    print(f"[{split}_metrics]", metrics)
    return metrics


def _plot_scatter(ax, y_true: np.ndarray, y_pred: np.ndarray, split: str, metrics: dict[str, float]) -> None:
    if y_true.size == 0:
        ax.set_title(f"{split.upper()} Scatter (empty)")
        ax.set_xlabel("True")
        ax.set_ylabel("Pred")
        return

    lower = float(min(np.min(y_true), np.min(y_pred)))
    upper = float(max(np.max(y_true), np.max(y_pred)))
    if np.isclose(lower, upper):
        lower -= 0.5
        upper += 0.5

    ax.scatter(y_true, y_pred, alpha=0.7, s=20, edgecolors="none")
    ax.plot([lower, upper], [lower, upper], linestyle="--", linewidth=1.2, color="tab:red")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("True affinity")
    ax.set_ylabel("Pred affinity")
    ax.set_title(
        f"{split.upper()} Scatter\n"
        f"RMSE={metrics[f'{split}_rmse']:.3f}  Pearson={metrics[f'{split}_pearson']:.3f}"
    )


def _plot_hist(ax, y_true: np.ndarray, y_pred: np.ndarray, split: str) -> None:
    if y_true.size == 0:
        ax.set_title(f"{split.upper()} Histogram (empty)")
        ax.set_xlabel("Affinity")
        ax.set_ylabel("Count")
        return

    combined = np.concatenate([y_true, y_pred])
    lower = float(np.min(combined))
    upper = float(np.max(combined))
    if np.isclose(lower, upper):
        lower -= 0.5
        upper += 0.5
    bins = np.linspace(lower, upper, num=min(21, max(6, combined.size // 5 + 1)))

    ax.hist(y_true, bins=bins, alpha=0.60, label="True", color="tab:blue")
    ax.hist(y_pred, bins=bins, alpha=0.60, label="Pred", color="tab:orange")
    ax.set_xlabel("Affinity")
    ax.set_ylabel("Count")
    ax.set_title(f"{split.upper()} Distribution (True vs Pred)")
    ax.legend()


def _save_figure(
    output_path: Path,
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    metrics_by_split: dict[str, dict[str, float]],
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required for plotting eval figures.") from exc

    ensure_parent(output_path)
    num_rows = max(1, len(predictions))
    fig, axes = plt.subplots(num_rows, 2, figsize=(14, 5 * num_rows))
    if num_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (split, (y_true, y_pred)) in enumerate(predictions.items()):
        _plot_scatter(axes[row_idx, 0], y_true, y_pred, split=split, metrics=metrics_by_split[split])
        _plot_hist(axes[row_idx, 1], y_true, y_pred, split=split)

    fig.suptitle("Evaluation Predictions", fontsize=15)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--plot-out", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.train.seed)
    cfg.train.report_to_wandb = False
    ckpt_path = Path(args.ckpt or cfg.artifact.best_ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    default_plot_path = Path(cfg.train.output_dir) / f"{ckpt_path.stem}_eval_plots.png"
    plot_path = Path(args.plot_out) if args.plot_out is not None else default_plot_path

    device = resolve_device(cfg.train.device)
    train_store = load_embedding_store(Path(cfg.artifact.embedding_dir) / "train.pt")
    cache = torch.load(cfg.artifact.retrieval_cache_path, map_location="cpu")
    if cfg.retrieval.sample_k > cfg.retrieval.top_k:
        raise ValueError(
            f"retrieval.sample_k={cfg.retrieval.sample_k} cannot exceed retrieval.top_k={cfg.retrieval.top_k}."
        )

    split_paths = get_split_paths(cfg.data, include_train=False)
    eval_loaders = {
        split: _build_eval_loader(split=split, cfg=cfg, train_store=train_store, cache=cache)
        for split in split_paths
    }

    model = RelPLARegressor(cfg.model, cfg.prompt).to(device)
    payload = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(payload["model_state"], strict=True)

    print(f"[checkpoint] loaded best model from {ckpt_path}")
    predictions = {}
    metrics_by_split = {}
    for split, loader in eval_loaders.items():
        y_true, y_pred = _predict(model, loader, device=device, split=split)
        predictions[split] = (y_true, y_pred)
        metrics_by_split[split] = _print_metrics(split, y_true, y_pred)

    _save_figure(
        output_path=plot_path,
        predictions=predictions,
        metrics_by_split=metrics_by_split,
    )
    print(f"[plot] saved to {plot_path}")


if __name__ == "__main__":
    main()
