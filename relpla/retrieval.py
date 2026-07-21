from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Mapping, Sequence

import numpy as np
from numba import njit
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from tqdm.auto import tqdm


@dataclass
class SimilarityCache:
    train_protein: np.ndarray
    train_ligand: np.ndarray
    eval_splits: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


def _seq_to_uint8(seq: str) -> np.ndarray:
    return np.frombuffer(seq.encode("ascii", errors="ignore"), dtype=np.uint8)


def _pick_best_transition(
    cand_score: int,
    cand_matches: int,
    cand_aligned_len: int,
    best_score: int,
    best_matches: int,
    best_aligned_len: int,
) -> tuple[int, int, int]:
    if cand_score > best_score:
        return cand_score, cand_matches, cand_aligned_len
    if cand_score < best_score:
        return best_score, best_matches, best_aligned_len
    if cand_matches > best_matches:
        return cand_score, cand_matches, cand_aligned_len
    if cand_matches < best_matches:
        return best_score, best_matches, best_aligned_len
    if cand_aligned_len < best_aligned_len:
        return cand_score, cand_matches, cand_aligned_len
    return best_score, best_matches, best_aligned_len


_pick_best_transition_impl = njit(cache=True)(_pick_best_transition)


def _nw_identity_impl(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    match_score: int,
    mismatch_score: int,
    gap_score: int,
) -> float:
    la, lb = int(seq_a.shape[0]), int(seq_b.shape[0])
    if la == 0 or lb == 0:
        return 0.0

    prev_score = np.empty(lb + 1, dtype=np.int32)
    prev_matches = np.empty(lb + 1, dtype=np.int32)
    prev_aligned_len = np.empty(lb + 1, dtype=np.int32)

    prev_score[0] = 0
    prev_matches[0] = 0
    prev_aligned_len[0] = 0
    for j in range(1, lb + 1):
        prev_score[j] = prev_score[j - 1] + gap_score
        prev_matches[j] = 0
        prev_aligned_len[j] = prev_aligned_len[j - 1] + 1

    for i in range(1, la + 1):
        cur_score = np.empty(lb + 1, dtype=np.int32)
        cur_matches = np.empty(lb + 1, dtype=np.int32)
        cur_aligned_len = np.empty(lb + 1, dtype=np.int32)

        cur_score[0] = prev_score[0] + gap_score
        cur_matches[0] = 0
        cur_aligned_len[0] = prev_aligned_len[0] + 1

        a_i = seq_a[i - 1]
        for j in range(1, lb + 1):
            is_match = 1 if a_i == seq_b[j - 1] else 0

            best_score = prev_score[j - 1] + (match_score if is_match else mismatch_score)
            best_matches = prev_matches[j - 1] + is_match
            best_aligned_len = prev_aligned_len[j - 1] + 1

            best_score, best_matches, best_aligned_len = _pick_best_transition_impl(
                prev_score[j] + gap_score,
                prev_matches[j],
                prev_aligned_len[j] + 1,
                best_score,
                best_matches,
                best_aligned_len,
            )
            best_score, best_matches, best_aligned_len = _pick_best_transition_impl(
                cur_score[j - 1] + gap_score,
                cur_matches[j - 1],
                cur_aligned_len[j - 1] + 1,
                best_score,
                best_matches,
                best_aligned_len,
            )

            cur_score[j] = best_score
            cur_matches[j] = best_matches
            cur_aligned_len[j] = best_aligned_len

        prev_score = cur_score
        prev_matches = cur_matches
        prev_aligned_len = cur_aligned_len

    if prev_aligned_len[lb] == 0:
        return 0.0
    return float(prev_matches[lb]) / float(prev_aligned_len[lb])


_nw_identity_numba = njit(cache=True)(_nw_identity_impl)


def protein_identity(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Needleman-Wunsch global-alignment sequence identity in [0,1]."""
    return _nw_identity_numba(seq_a, seq_b, 1, -1, -1)


@lru_cache(maxsize=8)
def _get_morgan_generator(n_bits: int):
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)


def _sanitize_smiles_for_fingerprint(smiles: str):
    block = rdBase.BlockLogs()
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None

        sanitize_attempts = (
            Chem.SanitizeFlags.SANITIZE_ALL,
            Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
            Chem.SanitizeFlags.SANITIZE_ALL
            ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
            ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
        )
        for sanitize_ops in sanitize_attempts:
            work_mol = Chem.Mol(mol)
            flag = Chem.SanitizeMol(work_mol, sanitizeOps=sanitize_ops, catchErrors=True)
            if flag == Chem.SanitizeFlags.SANITIZE_NONE:
                return work_mol
        return None
    finally:
        del block


def smiles_to_morgan_fp(
    smiles: str,
    n_bits: int = 1024,
):
    """Build an n_bits Morgan fingerprint from SMILES using RDKit."""
    if n_bits <= 0:
        raise ValueError("n_bits must be > 0")
    s = smiles.strip()
    if not s:
        return None

    mol = _sanitize_smiles_for_fingerprint(s)
    if mol is None:
        return None
    generator = _get_morgan_generator(n_bits)
    return generator.GetFingerprint(mol)


def dice_similarity(fp_a, fp_b) -> float:
    if fp_a is None or fp_b is None:
        return 0.0

    return float(DataStructs.DiceSimilarity(fp_a, fp_b))


def _unique_with_inverse(items: Sequence[str]) -> tuple[list[str], np.ndarray]:
    uniq: list[str] = []
    idx_map: dict[str, int] = {}
    inv = np.empty(len(items), dtype=np.int32)
    for i, x in enumerate(items):
        j = idx_map.get(x)
        if j is None:
            j = len(uniq)
            idx_map[x] = j
            uniq.append(x)
        inv[i] = j
    return uniq, inv


def _protein_similarity_unique(
    query_proteins: Sequence[str],
    train_proteins: Sequence[str],
    desc: str | None = None,
    show_progress: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_unique, q_inv = _unique_with_inverse(query_proteins)
    t_unique, t_inv = _unique_with_inverse(train_proteins)

    q_arr = [_seq_to_uint8(x) for x in q_unique]
    t_arr = [_seq_to_uint8(x) for x in t_unique]

    sim = np.empty((len(q_unique), len(t_unique)), dtype=np.float32)
    row_iter = range(len(q_arr))
    if show_progress:
        row_iter = tqdm(row_iter, total=len(q_arr), desc=desc or "Protein similarity", unit="row")

    for i in row_iter:
        qa = q_arr[i]
        row = sim[i]
        for j, tb in enumerate(t_arr):
            row[j] = protein_identity(qa, tb)
    return sim, q_inv, t_inv


def _ligand_similarity_unique(
    query_smiles: Sequence[str],
    train_smiles: Sequence[str],
    n_bits: int,
    desc: str | None = None,
    show_progress: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_unique, q_inv = _unique_with_inverse(query_smiles)
    t_unique, t_inv = _unique_with_inverse(train_smiles)

    q_fp = [smiles_to_morgan_fp(x, n_bits=n_bits) for x in q_unique]
    t_fp = [smiles_to_morgan_fp(x, n_bits=n_bits) for x in t_unique]

    sim = np.empty((len(q_unique), len(t_unique)), dtype=np.float32)
    row_iter = range(len(q_fp))
    if show_progress:
        row_iter = tqdm(row_iter, total=len(q_fp), desc=desc or "Ligand similarity", unit="row")

    for i in row_iter:
        fa = q_fp[i]
        row = sim[i]
        for j, fb in enumerate(t_fp):
            row[j] = dice_similarity(fa, fb)
    return sim, q_inv, t_inv


def _sorted_rows_all(
    combined_rows: np.ndarray,
    remove_self: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n_query, n_train = combined_rows.shape
    work = combined_rows.copy()
    if remove_self:
        if n_query != n_train:
            raise ValueError("remove_self=True requires n_query == n_train")
        work[np.arange(n_query), np.arange(n_query)] = -np.inf
        order = np.argsort(-work, axis=1)[:, : max(0, n_train - 1)]
    else:
        order = np.argsort(-work, axis=1)

    scores = np.take_along_axis(work, order, axis=1).astype(np.float32, copy=False)
    return order.astype(np.int64, copy=False), scores


def _raw_similarity_components(
    query_proteins: Sequence[str],
    query_smiles: Sequence[str],
    train_proteins: Sequence[str],
    train_smiles: Sequence[str],
    ligand_fp_bits: int,
    split_name: str | None = None,
    show_progress: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    split_prefix = f"{split_name} " if split_name else ""
    p_sim_u, p_q_inv, p_t_inv = _protein_similarity_unique(
        query_proteins,
        train_proteins,
        desc=f"{split_prefix}protein sim",
        show_progress=show_progress,
    )
    l_sim_u, l_q_inv, l_t_inv = _ligand_similarity_unique(
        query_smiles,
        train_smiles,
        n_bits=ligand_fp_bits,
        desc=f"{split_prefix}ligand sim",
        show_progress=show_progress,
    )

    p_rows = p_sim_u[p_q_inv][:, p_t_inv]
    l_rows = l_sim_u[l_q_inv][:, l_t_inv]
    return p_rows.astype(np.float32, copy=False), l_rows.astype(np.float32, copy=False)


def combine_similarity_components(
    protein_rows: np.ndarray,
    ligand_rows: np.ndarray,
    protein_weight: float,
    ligand_weight: float,
) -> np.ndarray:
    p_weight = float(protein_weight)
    l_weight = float(ligand_weight)
    if p_weight < 0 or l_weight < 0:
        raise ValueError("protein_weight and ligand_weight must be >= 0")
    w_sum = p_weight + l_weight
    if w_sum == 0:
        raise ValueError("protein_weight + ligand_weight must be > 0")
    p_weight /= w_sum
    l_weight /= w_sum
    return (p_weight * protein_rows + l_weight * ligand_rows).astype(np.float32, copy=False)


def rank_neighbors_from_components(
    protein_rows: np.ndarray,
    ligand_rows: np.ndarray,
    protein_weight: float,
    ligand_weight: float,
    top_k: int,
    remove_self: bool,
) -> tuple[np.ndarray, np.ndarray]:
    combined_rows = combine_similarity_components(
        protein_rows=protein_rows,
        ligand_rows=ligand_rows,
        protein_weight=protein_weight,
        ligand_weight=ligand_weight,
    )
    ids, scores = _sorted_rows_all(combined_rows, remove_self=remove_self)
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")
    available = int(ids.shape[1])
    k = min(int(top_k), available)
    return ids[:, :k], scores[:, :k]


def build_similarity_components_for_split(
    query_proteins: Sequence[str],
    query_smiles: Sequence[str],
    train_proteins: Sequence[str],
    train_smiles: Sequence[str],
    ligand_fp_bits: int = 1024,
    split_name: str | None = None,
    show_progress: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    return _raw_similarity_components(
        query_proteins=query_proteins,
        query_smiles=query_smiles,
        train_proteins=train_proteins,
        train_smiles=train_smiles,
        ligand_fp_bits=ligand_fp_bits,
        split_name=split_name,
        show_progress=show_progress,
    )


def build_similarity_cache_from_strings(
    train_proteins: Sequence[str],
    train_smiles: Sequence[str],
    eval_splits: Mapping[str, tuple[Sequence[str], Sequence[str]]],
    ligand_fp_bits: int = 1024,
    show_progress: bool = False,
) -> SimilarityCache:
    train_protein, train_ligand = build_similarity_components_for_split(
        query_proteins=train_proteins,
        query_smiles=train_smiles,
        train_proteins=train_proteins,
        train_smiles=train_smiles,
        ligand_fp_bits=ligand_fp_bits,
        split_name="train",
        show_progress=show_progress,
    )

    eval_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split_name, (query_proteins, query_smiles) in eval_splits.items():
        eval_cache[split_name] = build_similarity_components_for_split(
            query_proteins=query_proteins,
            query_smiles=query_smiles,
            train_proteins=train_proteins,
            train_smiles=train_smiles,
            ligand_fp_bits=ligand_fp_bits,
            split_name=split_name,
            show_progress=show_progress,
        )

    return SimilarityCache(
        train_protein=train_protein,
        train_ligand=train_ligand,
        eval_splits=eval_cache,
    )
