#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relpla.config import get_split_paths, load_config
from relpla.data import EvalRagDataset, RagBatchCollator, TrainRagDataset, load_embedding_store
from relpla.model import RelPLARegressor
from relpla.retrieval import rank_neighbors_from_components
from relpla.trainer import RelPLATrainer
from relpla.utils import (
    cleanup_distributed,
    init_distributed,
    is_main_process,
    make_generator,
    resolve_device,
    seed_worker,
    set_seed,
)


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
    remove_self = split == "train"
    neighbor_ids, neighbor_scores = rank_neighbors_from_components(
        protein_rows=protein_rows,
        ligand_rows=ligand_rows,
        protein_weight=cfg.retrieval.protein_weight,
        ligand_weight=cfg.retrieval.ligand_weight,
        top_k=cfg.retrieval.top_k,
        remove_self=remove_self,
    )
    return neighbor_ids, neighbor_scores.astype(np.float32, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.train.seed)
    distributed, rank, local_rank, world_size = init_distributed()
    set_seed(cfg.train.seed + rank)
    if distributed and str(cfg.train.device).startswith("cuda"):
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = resolve_device(cfg.train.device)

    emb_dir = Path(cfg.artifact.embedding_dir)
    split_paths = get_split_paths(cfg.data, include_train=True)
    train_store = load_embedding_store(emb_dir / "train.pt")
    eval_stores = {
        split: load_embedding_store(emb_dir / f"{split}.pt")
        for split in split_paths
        if split != "train"
    }

    cache = torch.load(cfg.artifact.retrieval_cache_path, map_location="cpu")
    if cfg.retrieval.sample_k > cfg.retrieval.top_k:
        raise ValueError(
            f"retrieval.sample_k={cfg.retrieval.sample_k} cannot exceed retrieval.top_k={cfg.retrieval.top_k}."
        )

    train_neighbors, train_neighbor_scores = _neighbors_from_raw_cache(cache, split="train", cfg=cfg)

    train_ds = TrainRagDataset(
        query_store=train_store,
        train_store=train_store,
        train_neighbor_ids=train_neighbors,
        train_neighbor_scores=train_neighbor_scores,
        sample_k=cfg.retrieval.sample_k,
        repeat=cfg.retrieval.train_repeat,
        seed=cfg.train.seed,
    )
    eval_datasets = {}
    for split, query_store in eval_stores.items():
        neighbor_ids, neighbor_scores = _neighbors_from_raw_cache(cache, split=split, cfg=cfg)
        eval_datasets[split] = EvalRagDataset(
            query_store=query_store,
            train_store=train_store,
            query_neighbor_ids=neighbor_ids,
            query_neighbor_scores=neighbor_scores,
            sample_k=cfg.retrieval.sample_k,
        )

    collator = RagBatchCollator()
    train_sampler = (
        DistributedSampler(
            train_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=cfg.train.seed,
        )
        if distributed
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=cfg.train.num_workers,
        collate_fn=collator,
        worker_init_fn=seed_worker,
        generator=make_generator(cfg.train.seed + rank),
    )
    eval_loaders = {}
    for split_idx, (split, dataset) in enumerate(eval_datasets.items()):
        sampler = (
            DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                seed=cfg.train.seed,
            )
            if distributed
            else None
        )
        eval_loaders[split] = DataLoader(
            dataset,
            batch_size=cfg.train.eval_batch_size,
            shuffle=False,
            sampler=sampler,
            num_workers=cfg.train.num_workers,
            collate_fn=collator,
            worker_init_fn=seed_worker,
            generator=make_generator(cfg.train.seed + 10000 + rank + split_idx),
        )

    model = RelPLARegressor(cfg.model, cfg.prompt).to(device)
    if distributed:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)
    trainer = RelPLATrainer(model=model, config=cfg, device=device)

    if is_main_process():
        print("[warning] dataset is used as-is (known overlap/duplicates are not removed).")
        print(f"[eval_splits] {', '.join(eval_loaders.keys())}")
    try:
        trainer.fit(train_loader, eval_loaders)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
