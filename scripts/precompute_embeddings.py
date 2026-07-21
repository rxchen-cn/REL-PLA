#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relpla.config import get_split_paths, load_config
from relpla.data import EmbeddingStore, read_split_csv, save_embedding_store
from relpla.encoders import FrozenLigandEncoder, FrozenProteinEncoder
from relpla.utils import resolve_device, set_seed
from tqdm.auto import tqdm


def _encode_split(protein_encoder, ligand_encoder, table, batch_size: int, device: torch.device):
    h_p, h_l = [], []
    total = len(table.smiles)

    for i in tqdm(
        range(0, total, batch_size),
        total=(total + batch_size - 1) // batch_size,
        desc="Encoding",
        unit="batch",
    ):
        p_batch = table.proteins[i : i + batch_size]
        s_batch = table.smiles[i : i + batch_size]
        p_hidden, p_mask = protein_encoder(p_batch, device=device)
        l_hidden, l_mask = ligand_encoder(s_batch, device=device)

        for row_hidden, row_mask in zip(p_hidden, p_mask):
            length = int(row_mask.sum().item())
            h_p.append(row_hidden[:length].contiguous())
        for row_hidden, row_mask in zip(l_hidden, l_mask):
            length = int(row_mask.sum().item())
            h_l.append(row_hidden[:length].contiguous())

    return h_p, h_l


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--incremental", action="store_true")
    parser.add_argument("--splits", nargs="+", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.train.seed)
    split_paths = get_split_paths(cfg.data, include_train=True)
    split_paths = _select_split_paths(split_paths, args.splits)

    out_dir = Path(cfg.artifact.embedding_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pending_split_paths: dict[str, str] = {}
    for split, path in split_paths.items():
        save_path = out_dir / f"{split}.pt"
        if args.incremental and save_path.exists():
            print(f"[skip] {split}: {save_path} already exists")
            continue
        pending_split_paths[split] = path

    if not pending_split_paths:
        print(f"[skip] all requested embeddings already exist: {', '.join(split_paths.keys())}")
        return

    device = resolve_device(cfg.train.device)

    protein_encoder = FrozenProteinEncoder(
        model_name=cfg.encoder.protein_model_name,
        max_length=cfg.encoder.protein_max_length,
    )
    ligand_encoder = FrozenLigandEncoder(
        model_name=cfg.encoder.ligand_model_name,
        max_length=cfg.encoder.ligand_max_length,
    )
    protein_encoder.to(device)
    ligand_encoder.to(device)
    protein_encoder.eval()
    ligand_encoder.eval()

    for split, path in pending_split_paths.items():
        save_path = out_dir / f"{split}.pt"
        table = read_split_csv(path)
        hp, hl = _encode_split(
            protein_encoder,
            ligand_encoder,
            table,
            batch_size=cfg.encoder.batch_size,
            device=device,
        )
        store = EmbeddingStore(
            protein=hp,
            ligand=hl,
            affinity=torch.tensor(table.affinities, dtype=torch.float32),
            smiles=table.smiles,
            proteins=table.proteins,
        )
        save_embedding_store(save_path, store)
        print(f"[saved] {split}: {save_path} ({store.size} samples)")


if __name__ == "__main__":
    main()
