"""Phase 2 - Heuristic Transferring: dataset retrieval to per-step priors."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

EPS = 1e-8


def dataset_similarities(
    reference_embeddings: np.ndarray,
    dataset_ids: Sequence[str],
    query_embedding: np.ndarray,
    encoder: Optional[Any] = None,
) -> List[Tuple[str, float]]:
    """u_i = sim(z_new, z_i) for every reference dataset."""
    if encoder is not None and hasattr(encoder, "predict_similarity"):
        sims = encoder.predict_similarity(reference_embeddings, query_embedding)
    else:
        sims = cosine_similarity(reference_embeddings, query_embedding.reshape(1, -1)).ravel()
    ranked = sorted(zip(dataset_ids, sims.tolist()), key=lambda item: (-item[1], str(item[0])))
    return [(d, s) for d, s in ranked if np.isfinite(s)]


def top_k_neighbors(similarities: Sequence[Tuple[str, float]], top_k: int) -> List[Tuple[str, float]]:
    """N_K(D_new): the K most behaviorally similar reference datasets"""
    return list(similarities[: max(1, top_k)])


def top_h_pipelines(performance_matrix: pd.DataFrame, neighbors: Sequence[Tuple[str, float]], top_h: int,
                    ties: str = "none") -> Dict[str, List[Tuple[str, float]]]:
    """P^H_i: the H highest-scoring reference pipelines for each retrieved neighbor.
    ties="equal" also keeps every pipeline whose score equals the H-th best (1e-9 absorbs float parsing only), so with
    ties the set can hold more than H; without a tie at the H-th place it is the same H pipelines. ties="none": exactly H."""
    if ties not in ("none", "equal"):
        raise ValueError(f"ties={ties!r}; expected 'none' or 'equal'")
    result: Dict[str, List[Tuple[str, float]]] = {}
    for dataset_id, _sim in neighbors:
        if dataset_id not in performance_matrix.columns:
            continue
        scores = pd.to_numeric(performance_matrix[dataset_id], errors="coerce").dropna().sort_values(ascending=False)
        h = max(1, top_h)
        if ties == "equal" and len(scores) > h:
            result[dataset_id] = list(scores[scores >= scores.iloc[h - 1] - 1e-9].items())
        else:
            result[dataset_id] = list(scores.head(h).items())
    return result


def aggregate_heuristics(
    top_h: Mapping[str, Sequence[Tuple[str, float]]],
    pipeline_configs: Sequence[Mapping[str, Any]],
    operators: Mapping[str, Sequence[str]],
    performance_matrix: Optional[pd.DataFrame] = None,
) -> Dict[str, np.ndarray]:
    """eta_{s,o} = Avg(S(p) : p_s = o) over the transferred set P_trans.

    An option o of step s that no pipeline in P_trans uses has no average. With `performance_matrix` (the measured library
    matrix) it gets the mean measured score of every reference pipeline with p_s = o on the retrieved neighbours' columns, so
    two absent options are told apart by the neighbours' own data. Without it, or when no such score exists, it gets the
    step's lowest observed value (the behaviour before 2026-12-16, transfer.absent_eta = "step_min")."""
    cfg_by_name = {str(cfg["name"]): cfg for cfg in pipeline_configs}
    transferred = [(name, score) for records in top_h.values() for name, score in records]
    columns = [d for d in top_h if performance_matrix is not None and d in performance_matrix.columns]
    measured = [pd.to_numeric(performance_matrix[d], errors="coerce") for d in columns] if columns else []

    eta: Dict[str, np.ndarray] = {}
    for step, step_operators in operators.items():
        values = np.full(len(step_operators), np.nan)
        for idx, operator in enumerate(step_operators):
            scores = [
                score for name, score in transferred
                if cfg_by_name.get(name, {}).get(step) == operator and np.isfinite(score)
            ]
            if scores:
                values[idx] = float(np.mean(scores))
                continue
            column_scores = [float(v) for col in measured for name, v in col.items()
                             if np.isfinite(v) and cfg_by_name.get(str(name), {}).get(step) == operator]
            if column_scores:
                values[idx] = float(np.mean(column_scores))
        observed = values[np.isfinite(values)]
        values[~np.isfinite(values)] = float(np.min(observed)) if observed.size else 1.0
        eta[step] = values
    return eta


def library_mean_scores(performance_matrix: pd.DataFrame) -> pd.Series:
    """Each reference pipeline's mean measured score over the library datasets (empty cells left out)."""
    return performance_matrix.apply(pd.to_numeric, errors="coerce").mean(axis=1, skipna=True)


def rank_pipelines(scores: pd.Series, library_mean: Optional[pd.Series] = None) -> List[Tuple[str, float]]:
    """(name, score) of one neighbour's column, best first. Equal scores: the pipeline with the higher library-wide mean
    score first, then the name (transfer.tie_break = "library_mean"); without library_mean the rows keep their order
    (transfer.tie_break = "row_order", the behaviour before 2026-12-16, where the first row of a tie always won)."""
    items = [(str(n), float(v)) for n, v in scores.items() if np.isfinite(v)]
    if library_mean is None:
        return sorted(items, key=lambda item: -item[1])
    lib = {str(n): float(v) for n, v in library_mean.items()}
    return sorted(items, key=lambda item: (-item[1], -lib.get(item[0], -np.inf), item[0]))


def normalize_with_floor(raw_eta: Mapping[str, np.ndarray], floor: float = 0.05) -> Dict[str, np.ndarray]:
    floor = min(max(float(floor), 0.0), 0.95)
    normalized: Dict[str, np.ndarray] = {}
    for step, raw in raw_eta.items():
        arr = np.asarray(raw, dtype=float)
        lo, hi = float(arr.min()), float(arr.max())
        normalized[step] = np.ones_like(arr) if hi - lo <= EPS else np.clip(
            floor + (1.0 - floor) * (arr - lo) / (hi - lo + EPS), floor, 1.0
        )
    return normalized
