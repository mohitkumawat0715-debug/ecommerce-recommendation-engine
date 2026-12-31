"""Step 10 (Part 4): Maximal Marginal Relevance (MMR) Diversity Re-Ranking.

Re-ranks a candidate list (e.g., top 50) using:
    MMR(i) = lambda * rel_norm(i) - (1 - lambda) * max_{j in Selected} cos_sim(i, j)
where cos_sim(i, j) is TF-IDF cosine similarity between items i and j.

- lambda = 1.0 -> pure relevance (exact original order preserved)
- lambda = 0.7 -> balanced relevance and content diversity
- Default in API is OFF (mmr_lambda=None); only applied when explicitly requested.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

from src.candidates.content_ann import _load_ann_state
from src.candidates.generator import score_user_candidates
from src.evaluation.evaluate_test import compute_ndcg_at_k
from src.ranking.features import build_features
from src.ranking.predict import predict_scores
from src.ranking.scoring import compute_blended_scores

CONFIG_PATH = Path("config.yaml")


def mmr_rerank(
    items: List[Dict[str, Any]],
    sim_matrix: np.ndarray,
    k: int,
    mmr_lambda: float = 0.7,
) -> List[Dict[str, Any]]:
    """Re-rank `items` (already sorted by relevance desc) with MMR using `sim_matrix`.

    Args:
        items: List of candidate dicts with numeric `"score"` (length N).
        sim_matrix: N x N pairwise similarity matrix in [0, 1] aligned with `items`.
        k: Number of items to select.
        mmr_lambda: Trade-off in [0.0, 1.0]; 1.0 preserves original order.
    """
    n = len(items)
    if n == 0 or k <= 0:
        return []

    lam = min(1.0, max(0.0, float(mmr_lambda)))
    take = min(k, n)
    if lam >= 1.0:
        return [dict(it) for it in items[:take]]

    raw_scores = np.array([float(it["score"]) for it in items], dtype=float)
    s_min, s_max = float(raw_scores.min()), float(raw_scores.max())
    if s_max > s_min:
        rel_norm = (raw_scores - s_min) / (s_max - s_min)
    else:
        rel_norm = np.ones(n, dtype=float)

    selected_indices: List[int] = [0]  # Always pick highest-relevance item first
    remaining = set(range(1, n))

    while len(selected_indices) < take and remaining:
        best_idx = -1
        best_mmr = -1e18
        for idx in sorted(remaining):
            max_sim = max(float(sim_matrix[idx, s_idx]) for s_idx in selected_indices)
            mmr_score = lam * float(rel_norm[idx]) - (1.0 - lam) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    return [dict(items[i]) for i in selected_indices]


def build_tfidf_sim_submatrix(
    item_ids: List[str], config_path: Path = CONFIG_PATH
) -> np.ndarray:
    """Compute N x N TF-IDF cosine similarity matrix for `item_ids` using existing matrix."""
    state = _load_ann_state(config_path)
    tfidf_matrix: sp.csr_matrix = state["matrix"]
    item_to_idx: Dict[str, int] = state["item_to_idx"]

    n = len(item_ids)
    if n == 0:
        return np.zeros((0, 0), dtype=float)

    valid_positions = []
    row_indices = []
    for pos, iid in enumerate(item_ids):
        idx = item_to_idx.get(str(iid))
        if idx is not None:
            valid_positions.append(pos)
            row_indices.append(idx)

    sim = np.zeros((n, n), dtype=float)
    if row_indices:
        sub = tfidf_matrix[row_indices]
        sub_sim = (sub @ sub.T).toarray()
        sub_sim = np.clip(sub_sim, 0.0, 1.0)
        for a_i, pos_a in enumerate(valid_positions):
            for b_i, pos_b in enumerate(valid_positions):
                sim[pos_a, pos_b] = float(sub_sim[a_i, b_i])
    return sim


def evaluate_mmr_on_validation(
    lambdas: Tuple[float, ...] = (1.0, 0.9, 0.7, 0.5),
    config_path: Path = CONFIG_PATH,
) -> Dict[str, Any]:
    """Measure MMR lambda tradeoff strictly on the 46 held-out validation users (NEVER test)."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    m_cfg = cfg["ranking_model"]
    blend_cfg = cfg["scoring"]["blend_weights"]
    price_thresholds = cfg["feature_store"]["price_buckets"]
    candidate_k = int(cfg["candidate_k"])
    seed = int(m_cfg["seed"])

    rank_df = pd.read_parquet(paths["rank_train"])
    items_df = pd.read_parquet(paths["processed_items"])
    fs_users = pd.read_parquet(paths["fs_users"])
    fs_items = pd.read_parquet(paths["fs_items"])
    fs_ui = pd.read_parquet(
        paths["fs_user_item"], columns=["user_id", "item_id", "ui_has_purchased"]
    )

    rel_map = m_cfg["relevance_grades"]
    rank_df["relevance"] = np.where(
        rank_df["positive_type"] == "purchase",
        int(rel_map["purchase"]),
        np.where(
            rank_df["positive_type"] == "cart",
            int(rel_map["cart"]),
            int(rel_map["negative"]),
        ),
    ).astype(int)

    # Exact same 46 held-out users as Step 6 / Step 9.1
    unique_users = sorted(rank_df["user_id"].astype(str).unique().tolist())
    rng = np.random.default_rng(seed)
    shuffled = list(unique_users)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * float(m_cfg["val_user_fraction"]))))
    val_users = sorted(shuffled[:n_val])

    val_gt: Dict[str, Dict[str, float]] = {}
    pos_va = rank_df[(rank_df["user_id"].isin(val_users)) & (rank_df["label"] == 1)]
    for row in pos_va.itertuples(index=False):
        val_gt.setdefault(str(row.user_id), {})[str(row.item_id)] = float(row.relevance)

    item_to_cat = dict(zip(items_df["item_id"].astype(str), items_df["category"].astype(str)))
    max_i_score = float(fs_items["i_score"].max()) if len(fs_items) > 0 else 1.0
    item_norm_pop = {
        str(r.item_id): (float(r.i_score) / max_i_score if max_i_score > 0 else 0.0)
        for r in fs_items.itertuples(index=False)
    }

    purchased_by_user: Dict[str, set] = {}
    for r in fs_ui[fs_ui["ui_has_purchased"]].itertuples(index=False):
        purchased_by_user.setdefault(str(r.user_id), set()).add(str(r.item_id))

    # Precompute top-50 V5-ranked list & similarity submatrix for each held-out user
    user_top50: Dict[str, Tuple[List[Dict[str, Any]], np.ndarray]] = {}
    for uid in val_users:
        top_cands, cand_lookup = score_user_candidates(uid, top_k=candidate_k, config_path=config_path)
        cand_ids = [c["item_id"] for c in top_cands]
        feat_df = build_features(
            uid, cand_ids, cand_lookup, fs_users, fs_items, item_norm_pop, price_thresholds
        )
        lgb_scores = predict_scores(feat_df, config_path=config_path)
        cand_scores = [float(c["source_score"]) for c in top_cands]
        pop_scores = [float(item_norm_pop.get(str(c["item_id"]), 0.0)) for c in top_cands]
        scores = compute_blended_scores(
            lgb_scores,
            cand_scores,
            pop_scores,
            w_lgb=float(blend_cfg["lgb"]),
            w_cand=float(blend_cfg["candidate"]),
            w_pop=float(blend_cfg["popularity"]),
        )
        excl = purchased_by_user.get(uid, set())
        ranked = [
            {"item_id": str(c["item_id"]), "score": float(sc)}
            for c, sc in zip(top_cands, scores)
            if str(c["item_id"]) not in excl
        ]
        ranked.sort(key=lambda r: (-r["score"], r["item_id"]))
        top50 = ranked[:50]
        sim_mat = build_tfidf_sim_submatrix([x["item_id"] for x in top50], config_path=config_path)
        user_top50[uid] = (top50, sim_mat)

    rows = []
    for lam in lambdas:
        ndcg10_l = []
        cats10_l = []
        cats20_l = []
        for uid in val_users:
            gt_rel = val_gt.get(uid, {})
            if not gt_rel:
                continue
            top50, sim_mat = user_top50[uid]
            reranked = mmr_rerank(top50, sim_mat, k=20, mmr_lambda=lam)
            rec_ids = [x["item_id"] for x in reranked]
            ndcg10_l.append(compute_ndcg_at_k(rec_ids, gt_rel, 10))
            cats10_l.append(len({item_to_cat[i] for i in rec_ids[:10] if i in item_to_cat}))
            cats20_l.append(len({item_to_cat[i] for i in rec_ids[:20] if i in item_to_cat}))

        rows.append(
            {
                "mmr_lambda": float(lam),
                "ndcg_at_10": round(float(np.mean(ndcg10_l)), 4),
                "avg_unique_categories_top10": round(float(np.mean(cats10_l)), 2),
                "avg_unique_categories_top20": round(float(np.mean(cats20_l)), 2),
                "evaluated_users": int(len(ndcg10_l)),
            }
        )

    out_path = Path("data/processed/mmr_validation_summary.json")
    summary = {
        "protocol": "Held-out 46 validation users (zero test.parquet access); V5 top-50 -> MMR top-20.",
        "results": rows,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== MMR VALIDATION TABLE (46 HELD-OUT VAL USERS, ZERO TEST ACCESS) ===")
    for r in rows:
        print(
            f"  lambda={r['mmr_lambda']:.1f} | NDCG@10={r['ndcg_at_10']:.4f} "
            f"| Avg Cats@10={r['avg_unique_categories_top10']:.2f} "
            f"| Avg Cats@20={r['avg_unique_categories_top20']:.2f}"
        )
    print(f"Saved -> {out_path}\n")
    return summary


def main() -> None:
    evaluate_mmr_on_validation()


if __name__ == "__main__":
    main()
