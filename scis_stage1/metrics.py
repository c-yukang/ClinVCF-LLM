from __future__ import annotations
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

def _safe_average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(labels) == 0 or np.unique(labels).size < 2:
        return float('nan')
    return float(average_precision_score(labels, scores))

def _safe_roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(labels) == 0 or np.unique(labels).size < 2:
        return float('nan')
    return float(roc_auc_score(labels, scores))

def family_ranking_metrics(family_ids: Sequence[str], candidate_ids: Sequence[str], labels: Sequence[float], scores: Sequence[float], prefix: str, excluded_family_ids: Iterable[str]=()) -> Dict[str, float]:
    grouped: Dict[str, List[tuple[str, float, float]]] = defaultdict(list)
    excluded = {str(family_id) for family_id in excluded_family_ids}
    for (family_id, candidate_id, label, score) in zip(family_ids, candidate_ids, labels, scores):
        if str(family_id) in excluded:
            continue
        grouped[family_id].append((candidate_id, float(label), float(score)))
    best_positive_ranks: List[int] = []
    complete_positive_ranks: List[int] = []
    reciprocal_ranks: List[float] = []
    complete_reciprocal_ranks: List[float] = []
    for items in grouped.values():
        if not any((label > 0.5 for (_, label, _) in items)):
            continue
        score_counts: Dict[float, int] = defaultdict(int)
        for (_, _, score) in items:
            score_counts[score] += 1
        rank_by_score: Dict[float, int] = {}
        occupied = 0
        for score in sorted(score_counts, reverse=True):
            occupied += score_counts[score]
            rank_by_score[score] = occupied
        positive_ranks = [rank_by_score[score] for (_, label, score) in items if label > 0.5]
        best_rank = min(positive_ranks)
        complete_rank = max(positive_ranks)
        best_positive_ranks.append(best_rank)
        complete_positive_ranks.append(complete_rank)
        reciprocal_ranks.append(1.0 / best_rank)
        complete_reciprocal_ranks.append(1.0 / complete_rank)
    if not best_positive_ranks:
        return {f'family_count_{prefix}': 0.0, f'family_mrr_{prefix}': float('nan'), f'family_mean_rank_{prefix}': float('nan'), f'family_median_rank_{prefix}': float('nan'), **{f'family_hit_at_{k}_{prefix}': float('nan') for k in (1, 3, 5, 10)}, f'family_complete_mrr_{prefix}': float('nan'), f'family_complete_mean_rank_{prefix}': float('nan'), f'family_complete_median_rank_{prefix}': float('nan'), **{f'family_complete_hit_at_{k}_{prefix}': float('nan') for k in (1, 3, 5, 10)}}
    ranks = np.asarray(best_positive_ranks, dtype=np.float64)
    complete_ranks = np.asarray(complete_positive_ranks, dtype=np.float64)
    result = {f'family_count_{prefix}': float(len(ranks)), f'family_mrr_{prefix}': float(np.mean(reciprocal_ranks)), f'family_mean_rank_{prefix}': float(np.mean(ranks)), f'family_median_rank_{prefix}': float(np.median(ranks)), f'family_complete_mrr_{prefix}': float(np.mean(complete_reciprocal_ranks)), f'family_complete_mean_rank_{prefix}': float(np.mean(complete_ranks)), f'family_complete_median_rank_{prefix}': float(np.median(complete_ranks))}
    for k in (1, 3, 5, 10):
        result[f'family_hit_at_{k}_{prefix}'] = float(np.mean(ranks <= k))
        result[f'family_complete_hit_at_{k}_{prefix}'] = float(np.mean(complete_ranks <= k))
    return result

def compute_validation_metrics(family_ids: Sequence[str], candidate_ids: Sequence[str], labels_y1: Sequence[float], scores_y1: Sequence[float], labels_y2: Optional[Sequence[float]]=None, scores_y2: Optional[Sequence[float]]=None, excluded_family_ranking_ids: Iterable[str]=()) -> Dict[str, float]:
    y1 = np.asarray(labels_y1, dtype=np.int64)
    p1 = np.asarray(scores_y1, dtype=np.float64)
    metrics = {'candidate_ap_y1': _safe_average_precision(y1, p1), 'candidate_roc_auc_y1': _safe_roc_auc(y1, p1), 'candidate_count': float(len(y1)), 'candidate_positive_y1': float(y1.sum())}
    metrics.update(family_ranking_metrics(family_ids, candidate_ids, y1, p1, 'y1', excluded_family_ranking_ids))
    if (labels_y2 is None) != (scores_y2 is None):
        raise ValueError('labels_y2 and scores_y2 must either both be set or both be None')
    if labels_y2 is not None and scores_y2 is not None:
        y2 = np.asarray(labels_y2, dtype=np.int64)
        p2 = np.asarray(scores_y2, dtype=np.float64)
        metrics.update({'candidate_ap_y2': _safe_average_precision(y2, p2), 'candidate_roc_auc_y2': _safe_roc_auc(y2, p2), 'candidate_positive_y2': float(y2.sum())})
        metrics.update(family_ranking_metrics(family_ids, candidate_ids, y2, p2, 'y2', excluded_family_ranking_ids))
    return metrics
