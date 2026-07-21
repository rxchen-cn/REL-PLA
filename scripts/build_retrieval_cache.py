#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relpla.config import get_split_paths, load_config
from relpla.data import load_embedding_store
from relpla.retrieval import build_similarity_components_for_split
from relpla.utils import ensure_parent


def _select_split_paths(split_paths: dict[str, str], requested: list[str] | None) -> dict[str, str]:
    if not requested:
        return split_paths

    selected: dict[str, str] = {}
    for split in requested:
        if split not in split_paths:
            available = ", ".join(split_paths.keys())
            raise ValueError(f"Unknown split `{split}`. Available splits: {available}")
        selected[split] = split_paths[split]
    return selected


def _has_compatible_pair(payload: dict, split: str, expected_shape: tuple[int, int]) -> bool:
    protein_key = f"{split}_protein_sim"
    ligand_key = f"{split}_ligand_sim"
    protein_tensor = payload.get(protein_key)
    ligand_tensor = payload.get(ligand_key)
    if not isinstance(protein_tensor, torch.Tensor) or not isinstance(ligand_tensor, torch.Tensor):
        return False
    return tuple(protein_tensor.shape) == expected_shape and tuple(ligand_tensor.shape) == expected_shape


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--incremental", action="store_true")
    parser.add_argument("--splits", nargs="+", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    emb_dir = Path(cfg.artifact.embedding_dir)
    split_paths = get_split_paths(cfg.data, include_train=True)
    split_paths = _select_split_paths(split_paths, args.splits)
    if args.splits and not args.incremental and "train" not in split_paths:
        raise ValueError("Using --splits without --incremental requires including `train`, otherwise the cache is incomplete.")

    train = load_embedding_store(emb_dir / "train.pt")
    eval_stores = {
        split: load_embedding_store(emb_dir / f"{split}.pt")
        for split in split_paths
        if split != "train"
    }

    cache_path = Path(cfg.artifact.retrieval_cache_path)
    payload = {}
    if args.incremental and cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        print(f"[loaded] existing retrieval cache -> {cache_path}")

    changed = False
    train_shape = (train.size, train.size)
    if "train" in split_paths:
        if args.incremental and _has_compatible_pair(payload, "train", train_shape):
            print(f"[skip] train similarity already present with shape {train_shape}")
        else:
            protein_sim, ligand_sim = build_similarity_components_for_split(
                query_proteins=train.proteins,
                query_smiles=train.smiles,
                train_proteins=train.proteins,
                train_smiles=train.smiles,
                ligand_fp_bits=cfg.retrieval.ligand_fp_bits,
                split_name="train",
                show_progress=True,
            )
            payload["train_protein_sim"] = torch.from_numpy(protein_sim.astype(np.float32))
            payload["train_ligand_sim"] = torch.from_numpy(ligand_sim.astype(np.float32))
            changed = True
            print(f"[saved] train similarity -> shape={train_shape}")

    for split, store in eval_stores.items():
        expected_shape = (store.size, train.size)
        if args.incremental and _has_compatible_pair(payload, split, expected_shape):
            print(f"[skip] {split} similarity already present with shape {expected_shape}")
            continue

        protein_sim, ligand_sim = build_similarity_components_for_split(
            query_proteins=store.proteins,
            query_smiles=store.smiles,
            train_proteins=train.proteins,
            train_smiles=train.smiles,
            ligand_fp_bits=cfg.retrieval.ligand_fp_bits,
            split_name=split,
            show_progress=True,
        )
        payload[f"{split}_protein_sim"] = torch.from_numpy(protein_sim.astype(np.float32))
        payload[f"{split}_ligand_sim"] = torch.from_numpy(ligand_sim.astype(np.float32))
        changed = True
        print(f"[saved] {split} similarity -> shape={expected_shape}")

    if not changed and args.incremental:
        print(f"[skip] retrieval cache already contains all requested splits: {', '.join(split_paths.keys())}")
        return

    ensure_parent(cache_path)
    torch.save(payload, cache_path)
    print(f"[saved] retrieval cache -> {cache_path}")


if __name__ == "__main__":
    main()
