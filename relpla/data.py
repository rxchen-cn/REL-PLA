from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


REQUIRED_COLUMNS = ["SMILES", "Protein", "Y"]


@dataclass
class SplitTable:
    smiles: List[str]
    proteins: List[str]
    affinities: np.ndarray


@dataclass
class EmbeddingStore:
    protein: List[torch.Tensor]  # list[[Lp_i, 1280]]
    ligand: List[torch.Tensor]  # list[[Ll_i, 384]]
    affinity: torch.Tensor  # [N]
    smiles: List[str]
    proteins: List[str]

    @property
    def size(self) -> int:
        return int(self.affinity.shape[0])


def _normalize_sequence_list(value, expected_dim: int, name: str) -> List[torch.Tensor]:
    if isinstance(value, list):
        seqs = [torch.as_tensor(x).float() for x in value]
    else:
        tensor = torch.as_tensor(value).float()
        if tensor.dim() == 2:
            seqs = [row.unsqueeze(0) for row in tensor]
        elif tensor.dim() == 3:
            seqs = [row for row in tensor]
        else:
            raise ValueError(f"Unsupported `{name}` shape: {tuple(tensor.shape)}")

    out: List[torch.Tensor] = []
    for seq in seqs:
        if seq.dim() != 2 or seq.shape[-1] != expected_dim:
            raise ValueError(f"Each `{name}` entry must have shape [L, {expected_dim}], got {tuple(seq.shape)}")
        out.append(seq.contiguous())
    return out


def read_split_csv(path: str | Path) -> SplitTable:
    df = pd.read_csv(path)
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing required column `{col}` in {path}")
    smiles = df["SMILES"].astype(str).tolist()
    proteins = df["Protein"].astype(str).tolist()
    affinities = df["Y"].astype(float).to_numpy()
    return SplitTable(smiles=smiles, proteins=proteins, affinities=affinities)


def save_embedding_store(path: str | Path, store: EmbeddingStore) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "protein": [x.cpu() for x in store.protein],
            "ligand": [x.cpu() for x in store.ligand],
            "affinity": store.affinity.cpu(),
            "smiles": list(store.smiles),
            "proteins": list(store.proteins),
        },
        path,
    )


def load_embedding_store(path: str | Path) -> EmbeddingStore:
    payload = torch.load(path, map_location="cpu")
    return EmbeddingStore(
        protein=_normalize_sequence_list(payload["protein"], expected_dim=1280, name="protein"),
        ligand=_normalize_sequence_list(payload["ligand"], expected_dim=384, name="ligand"),
        affinity=payload["affinity"].float(),
        smiles=list(payload["smiles"]),
        proteins=list(payload["proteins"]),
    )


class TrainRagDataset(Dataset):
    def __init__(
        self,
        query_store: EmbeddingStore,
        train_store: EmbeddingStore,
        train_neighbor_ids: np.ndarray,
        train_neighbor_scores: np.ndarray,
        sample_k: int,
        repeat: int,
        seed: int,
    ) -> None:
        self.query_store = query_store
        self.train_store = train_store
        self.sample_k = sample_k
        self.train_neighbor_scores = np.asarray(train_neighbor_scores, dtype=np.float32)

        rng = np.random.RandomState(seed)
        records: list[tuple[int, np.ndarray, np.ndarray]] = []
        for q_idx in range(query_store.size):
            cands = np.asarray(train_neighbor_ids[q_idx], dtype=np.int64)
            cand_scores = self.train_neighbor_scores[q_idx]
            if cands.size < sample_k:
                raise ValueError(
                    f"Not enough neighbors for query={q_idx}: {cands.size} < sample_k={sample_k}"
                )
            for _ in range(repeat):
                chosen_pos = rng.choice(np.arange(cands.size), size=sample_k, replace=False)
                chosen_ids = cands[chosen_pos].astype(np.int64)
                chosen_scores = cand_scores[chosen_pos].astype(np.float32)
                records.append((q_idx, chosen_ids, chosen_scores))
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        q_idx, neigh, neigh_scores = self.records[idx]
        return {
            "query_h_p": self.query_store.protein[q_idx],
            "query_h_l": self.query_store.ligand[q_idx],
            "query_y": self.query_store.affinity[q_idx],
            "neighbor_h_p": [self.train_store.protein[int(i)] for i in neigh],
            "neighbor_h_l": [self.train_store.ligand[int(i)] for i in neigh],
            "neighbor_y": self.train_store.affinity[neigh],
            "neighbor_s": torch.from_numpy(neigh_scores),
        }


class EvalRagDataset(Dataset):
    def __init__(
        self,
        query_store: EmbeddingStore,
        train_store: EmbeddingStore,
        query_neighbor_ids: np.ndarray,
        query_neighbor_scores: np.ndarray,
        sample_k: int,
    ) -> None:
        self.query_store = query_store
        self.train_store = train_store
        self.sample_k = sample_k
        self.query_neighbor_ids = np.asarray(query_neighbor_ids, dtype=np.int64)
        self.query_neighbor_scores = np.asarray(query_neighbor_scores, dtype=np.float32)

    def __len__(self) -> int:
        return self.query_store.size

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        neigh = self.query_neighbor_ids[idx][: self.sample_k]
        neigh_scores = self.query_neighbor_scores[idx][: self.sample_k]
        return {
            "query_idx": torch.tensor(idx, dtype=torch.long),
            "query_h_p": self.query_store.protein[idx],
            "query_h_l": self.query_store.ligand[idx],
            "query_y": self.query_store.affinity[idx],
            "neighbor_h_p": [self.train_store.protein[int(i)] for i in neigh],
            "neighbor_h_l": [self.train_store.ligand[int(i)] for i in neigh],
            "neighbor_y": self.train_store.affinity[neigh],
            "neighbor_s": torch.from_numpy(neigh_scores),
        }


class RagBatchCollator:
    @staticmethod
    def _pad_sequences(seqs: List[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(int(x.shape[0]) for x in seqs)
        hidden = int(seqs[0].shape[-1])
        batch = torch.zeros(len(seqs), max_len, hidden, dtype=seqs[0].dtype)
        mask = torch.zeros(len(seqs), max_len, dtype=torch.long)
        for i, seq in enumerate(seqs):
            seq = seq.float()
            length = int(seq.shape[0])
            batch[i, :length] = seq
            mask[i, :length] = 1
        return batch, mask

    @staticmethod
    def _pad_nested_sequences(seqs: List[List[torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = len(seqs)
        num_items = len(seqs[0])
        max_len = max(int(x.shape[0]) for row in seqs for x in row)
        hidden = int(seqs[0][0].shape[-1])
        batch = torch.zeros(batch_size, num_items, max_len, hidden, dtype=seqs[0][0].dtype)
        mask = torch.zeros(batch_size, num_items, max_len, dtype=torch.long)
        for i, row in enumerate(seqs):
            for j, seq in enumerate(row):
                seq = seq.float()
                length = int(seq.shape[0])
                batch[i, j, :length] = seq
                mask[i, j, :length] = 1
        return batch, mask

    def __call__(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {
            "query_y": torch.stack([x["query_y"] for x in batch], dim=0),
            "neighbor_y": torch.stack([x["neighbor_y"] for x in batch], dim=0),
            "neighbor_s": torch.stack([x["neighbor_s"] for x in batch], dim=0),
        }
        if "query_idx" in batch[0]:
            out["query_idx"] = torch.stack([x["query_idx"] for x in batch], dim=0)
        out["query_h_p"], out["query_m_p"] = self._pad_sequences([x["query_h_p"] for x in batch])
        out["query_h_l"], out["query_m_l"] = self._pad_sequences([x["query_h_l"] for x in batch])
        out["neighbor_h_p"], out["neighbor_m_p"] = self._pad_nested_sequences([x["neighbor_h_p"] for x in batch])
        out["neighbor_h_l"], out["neighbor_m_l"] = self._pad_nested_sequences([x["neighbor_h_l"] for x in batch])
        return out
