"""Shared per-user rank normalization and multi-signal score blending (Step 9.1).

Used identically by:
  - Validation ablation (src/ranking/fix_ranker_val.py)
  - Online FastAPI serving (src/api/app.py)
  - Offline test evaluation (src/evaluation/evaluate_test.py)
"""

import numpy as np
from scipy.stats import rankdata


def rank_normalize(scores: np.ndarray) -> np.ndarray:
    """Rank-normalize a 1D score array to [0.0, 1.0] (highest -> 1.0, lowest -> 0.0).

    Uses average ranks for ties so identical scores receive identical normalized values.
    """
    arr = np.asarray(scores, dtype=float)
    n = len(arr)
    if n == 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.array([1.0], dtype=float)
    ranks = rankdata(arr, method="average")  # 1 .. n
    return (ranks - 1.0) / float(n - 1)


def compute_blended_scores(
    lgb_scores: np.ndarray,
    cand_scores: np.ndarray,
    pop_scores: np.ndarray,
    w_lgb: float = 1.0,
    w_cand: float = 0.0,
    w_pop: float = 0.0,
) -> np.ndarray:
    """Combine LightGBM, candidate source, and popularity scores via per-user rank-norm.

    If w_cand == 0 and w_pop == 0, returns raw lgb_scores directly.
    Otherwise rank-normalizes each signal to [0, 1] before taking the weighted sum.
    """
    lgb_arr = np.asarray(lgb_scores, dtype=float)
    if len(lgb_arr) == 0:
        return np.array([], dtype=float)

    if w_cand == 0.0 and w_pop == 0.0:
        return lgb_arr.copy()

    n_lgb = rank_normalize(lgb_arr)
    n_cand = rank_normalize(np.asarray(cand_scores, dtype=float))
    n_pop = rank_normalize(np.asarray(pop_scores, dtype=float))
    return float(w_lgb) * n_lgb + float(w_cand) * n_cand + float(w_pop) * n_pop
