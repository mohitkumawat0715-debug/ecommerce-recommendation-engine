"""Step 9 (Part A): One-Shot Final Offline Evaluation on Held-Out TEST Split.

Compares three frozen systems on future test.parquet interactions without any
retraining or tuning on test results:
  A) Popularity baseline: global i_score order excluding train+val purchased items
  B) Candidate score only: Step 4 generator top items sorted by source_score
  C) Full system: Step 4 candidates (top 200) -> Step 7 shared build_features ->
     Step 6 LightGBM LambdaMART -> Step 7 post-processing (filters + diversity caps, explore=0)

Outputs:
  - data/processed/test_evaluation.json
  - data/processed/test_per_user.csv (System C per-user metrics on Primary GT)
"""

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import yaml

from src.candidates.generator import score_user_candidates
from src.postprocess.postprocess import apply_postprocess
from src.ranking.features import build_features
from src.ranking.predict import predict_scores
from src.ranking.scoring import compute_blended_scores

CONFIG_PATH = Path("config.yaml")


def _load_config(config_path: Path = CONFIG_PATH) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# =============================================================================
# Reusable Offline Metric Functions (unit-tested in tests/test_evaluation.py)
# =============================================================================

def compute_recall_at_k(recommended: List[str], gt_items: Set[str], k: int) -> float:
    """Fraction of ground-truth items found in top-k recommendations."""
    if not gt_items or k <= 0:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in gt_items)
    return float(hits / len(gt_items))


def compute_precision_at_k(recommended: List[str], gt_items: Set[str], k: int) -> float:
    """Fraction of top-k recommended items that are in ground truth."""
    if k <= 0:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in gt_items)
    return float(hits / k)


def compute_hit_rate_at_k(recommended: List[str], gt_items: Set[str], k: int) -> float:
    """1.0 if at least one ground-truth item appears in top-k, else 0.0."""
    if not gt_items or k <= 0:
        return 0.0
    return 1.0 if any(item in gt_items for item in recommended[:k]) else 0.0


def compute_ndcg_at_k(
    recommended: List[str], gt_rel: Dict[str, float], k: int
) -> float:
    """Normalized Discounted Cumulative Gain at k supporting binary or graded relevance."""
    if not gt_rel or k <= 0:
        return 0.0

    dcg = 0.0
    for rank_idx, item in enumerate(recommended[:k], start=1):
        rel = float(gt_rel.get(item, 0.0))
        if rel > 0.0:
            dcg += (2.0**rel - 1.0) / np.log2(rank_idx + 1.0)

    ideal_rels = sorted(gt_rel.values(), reverse=True)[:k]
    idcg = sum(
        (2.0**float(rel) - 1.0) / np.log2(rank_idx + 1.0)
        for rank_idx, rel in enumerate(ideal_rels, start=1)
        if rel > 0.0
    )
    return float(dcg / idcg) if idcg > 0.0 else 0.0


# =============================================================================
# Ground Truth Extraction (excluding train + val purchased pairs)
# =============================================================================

def build_test_ground_truth(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Set[str]]]:
    """Build Primary (purchase-only) and Secondary (cart+purchase) test ground truth.

    Excludes any (user_id, item_id) already purchased in train OR val.
    Returns:
      - primary_gt: user_id -> {item_id: 1.0}
      - secondary_gt: user_id -> {item_id: 2.0 if purchase else 1.0}
      - prior_purchased_by_user: user_id -> set of item_ids purchased in train or val
    """
    prior_purchased_by_user: Dict[str, Set[str]] = defaultdict(set)
    for df in (train_df, val_df):
        purch = df[df["event"] == "purchase"][["user_id", "item_id"]].drop_duplicates()
        for row in purch.itertuples(index=False):
            prior_purchased_by_user[str(row.user_id)].add(str(row.item_id))

    # Primary GT: test purchase events only (binary rel=1.0)
    primary_gt: Dict[str, Dict[str, float]] = defaultdict(dict)
    test_purch = test_df[test_df["event"] == "purchase"][["user_id", "item_id"]].drop_duplicates()
    for row in test_purch.itertuples(index=False):
        uid, iid = str(row.user_id), str(row.item_id)
        if iid in prior_purchased_by_user[uid]:
            continue
        primary_gt[uid][iid] = 1.0

    # Secondary GT: test cart + purchase (graded: purchase=2.0, cart=1.0)
    secondary_gt: Dict[str, Dict[str, float]] = defaultdict(dict)
    test_cp = test_df[test_df["event"].isin(["cart", "purchase"])][
        ["user_id", "item_id", "event"]
    ].drop_duplicates()
    for row in test_cp.itertuples(index=False):
        uid, iid, ev = str(row.user_id), str(row.item_id), str(row.event)
        if iid in prior_purchased_by_user[uid]:
            continue
        grade = 2.0 if ev == "purchase" else 1.0
        secondary_gt[uid][iid] = max(secondary_gt[uid].get(iid, 0.0), grade)

    return dict(primary_gt), dict(secondary_gt), dict(prior_purchased_by_user)


# =============================================================================
# System Recommendations (exact API paths for System C)
# =============================================================================

def _evaluate_recommendations_against_gt(
    user_recs: Dict[str, List[str]],
    gt_map: Dict[str, Dict[str, float]],
    item_to_cat: Dict[str, str],
    total_catalog_items: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute averaged per-user offline metrics, catalog coverage, and diversity."""
    rec10_l, rec20_l = [], []
    ndcg10_l, ndcg20_l = [], []
    p10_l, hr10_l, div20_l = [], [], []
    covered_top20: Set[str] = set()
    per_user_rows: List[Dict[str, Any]] = []

    for uid in sorted(gt_map.keys()):
        gt_rel = gt_map[uid]
        if not gt_rel:
            continue
        gt_items = set(gt_rel.keys())
        recs = user_recs.get(uid, [])
        top20 = recs[:20]

        r10 = compute_recall_at_k(recs, gt_items, 10)
        r20 = compute_recall_at_k(recs, gt_items, 20)
        n10 = compute_ndcg_at_k(recs, gt_rel, 10)
        n20 = compute_ndcg_at_k(recs, gt_rel, 20)
        p10 = compute_precision_at_k(recs, gt_items, 10)
        hr10 = compute_hit_rate_at_k(recs, gt_items, 10)
        hits10 = sum(1 for it in recs[:10] if it in gt_items)

        cats_20 = {item_to_cat[it] for it in top20 if it in item_to_cat}
        covered_top20.update(top20)

        rec10_l.append(r10)
        rec20_l.append(r20)
        ndcg10_l.append(n10)
        ndcg20_l.append(n20)
        p10_l.append(p10)
        hr10_l.append(hr10)
        div20_l.append(len(cats_20))

        per_user_rows.append(
            {
                "user_id": uid,
                "gt_count": len(gt_items),
                "hits@10": int(hits10),
                "recall@10": round(r10, 4),
                "ndcg@10": round(n10, 4),
            }
        )

    metrics = {
        "evaluated_users": int(len(rec10_l)),
        "recall_at_10": round(float(np.mean(rec10_l)), 4),
        "recall_at_20": round(float(np.mean(rec20_l)), 4),
        "ndcg_at_10": round(float(np.mean(ndcg10_l)), 4),
        "ndcg_at_20": round(float(np.mean(ndcg20_l)), 4),
        "precision_at_10": round(float(np.mean(p10_l)), 4),
        "hit_rate_at_10": round(float(np.mean(hr10_l)), 4),
        "coverage_pct_top20": round(
            float(len(covered_top20) / max(1, total_catalog_items) * 100.0), 2
        ),
        "unique_items_top20": int(len(covered_top20)),
        "avg_unique_categories_top20": round(float(np.mean(div20_l)), 2),
    }
    return metrics, per_user_rows


def run_test_evaluation(config_path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Run one-shot honest test evaluation comparing Systems A, B, and C."""
    cfg = _load_config(config_path)
    paths = cfg["paths"]
    candidate_k = int(cfg["candidate_k"])
    div_cfg = cfg["diversity"]
    price_thresholds = cfg["feature_store"]["price_buckets"]

    # Load frozen train-only artifacts + train/val/test splits
    train_df = pd.read_parquet(paths["processed_train"])
    val_df = pd.read_parquet(paths["processed_val"])
    test_df = pd.read_parquet(paths["processed_test"])
    items_df = pd.read_parquet(paths["processed_items"])
    fs_users = pd.read_parquet(paths["fs_users"])
    fs_items = pd.read_parquet(paths["fs_items"])
    fs_ui = pd.read_parquet(
        paths["fs_user_item"], columns=["user_id", "item_id", "ui_has_purchased"]
    )

    primary_gt, secondary_gt, prior_purchased = build_test_ground_truth(
        train_df, val_df, test_df
    )
    all_eval_users = sorted(set(primary_gt.keys()) | set(secondary_gt.keys()))

    # Fast lookups matching API startup state
    items_by_id = {
        str(r.item_id): {
            "item_id": str(r.item_id),
            "title": str(r.title),
            "category": str(r.category),
            "brand": str(r.brand),
            "price": float(r.price),
        }
        for r in items_df.itertuples(index=False)
    }
    item_to_cat = {iid: m["category"] for iid, m in items_by_id.items()}
    total_catalog_items = len(items_by_id)

    global_pop_order = (
        fs_items.sort_values(["i_score", "item_id"], ascending=[False, True])["item_id"]
        .astype(str)
        .tolist()
    )
    max_i_score = float(fs_items["i_score"].max()) if len(fs_items) > 0 else 1.0
    item_norm_pop = {
        str(r.item_id): (float(r.i_score) / max_i_score if max_i_score > 0 else 0.0)
        for r in fs_items.itertuples(index=False)
    }

    train_purchased: Dict[str, Set[str]] = defaultdict(set)
    train_interacted: Dict[str, Set[str]] = defaultdict(set)
    for r in fs_ui.itertuples(index=False):
        uid, iid = str(r.user_id), str(r.item_id)
        train_interacted[uid].add(iid)
        if bool(r.ui_has_purchased):
            train_purchased[uid].add(iid)

    recs_a_pop: Dict[str, List[str]] = {}
    recs_b_cand: Dict[str, List[str]] = {}
    recs_c_full: Dict[str, List[str]] = {}

    for uid in all_eval_users:
        # System A: Popularity baseline (global i_score order, exclude train+val purchased)
        excl_a = prior_purchased.get(uid, set())
        recs_a_pop[uid] = [iid for iid in global_pop_order if iid not in excl_a][:20]

        # System B & C share the exact Step 4 candidate pool (top candidate_k=200)
        top_cands, cand_lookup = score_user_candidates(
            user_id=uid, top_k=candidate_k, config_path=config_path
        )
        cand_ids = [c["item_id"] for c in top_cands]

        # System B: Candidate score only (already sorted by source_score desc)
        recs_b_cand[uid] = cand_ids[:20]

        # System C: Exact API serving path (shared build_features -> LightGBM + blend -> postprocess, explore=0)
        feat_df = build_features(
            user_id=uid,
            item_ids=cand_ids,
            cand_lookup=cand_lookup,
            fs_users=fs_users,
            fs_items=fs_items,
            item_norm_pop=item_norm_pop,
            price_thresholds=price_thresholds,
        )
        lgb_scores = predict_scores(feat_df, config_path=config_path)
        blend_cfg = cfg.get("scoring", {}).get("blend_weights", {"lgb": 1.0, "candidate": 0.0, "popularity": 0.0})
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

        ranked_list = []
        for cand, score in zip(top_cands, scores):
            iid = str(cand["item_id"])
            meta = items_by_id[iid]
            ranked_list.append(
                {
                    "item_id": iid,
                    "title": meta["title"],
                    "category": meta["category"],
                    "brand": meta["brand"],
                    "price": meta["price"],
                    "score": float(score),
                    "reason": str(cand["reason"]),
                    "sources": list(cand["sources"]),
                }
            )
        ranked_list.sort(key=lambda r: (-r["score"], r["item_id"]))

        final_items, _ = apply_postprocess(
            ranked_items=ranked_list,
            k=20,
            purchased_items=train_purchased.get(uid, set()),
            interacted_items=train_interacted.get(uid, set()),
            popular_pool=[],
            explore=0.0,
            seed=42,
            max_per_category_ref=int(div_cfg["max_items_per_category"]),
            max_per_brand_ref=int(div_cfg["max_items_per_brand"]),
            reference_k=int(div_cfg["reference_k"]),
            apply_diversity=bool(div_cfg.get("enabled", True)),
        )
        recs_c_full[uid] = [it["item_id"] for it in final_items]

    # Compute Primary GT (purchase only) and Secondary GT (cart + purchase) tables
    p_a, _ = _evaluate_recommendations_against_gt(recs_a_pop, primary_gt, item_to_cat, total_catalog_items)
    p_b, _ = _evaluate_recommendations_against_gt(recs_b_cand, primary_gt, item_to_cat, total_catalog_items)
    p_c, per_user_c = _evaluate_recommendations_against_gt(
        recs_c_full, primary_gt, item_to_cat, total_catalog_items
    )

    s_a, _ = _evaluate_recommendations_against_gt(recs_a_pop, secondary_gt, item_to_cat, total_catalog_items)
    s_b, _ = _evaluate_recommendations_against_gt(recs_b_cand, secondary_gt, item_to_cat, total_catalog_items)
    s_c, _ = _evaluate_recommendations_against_gt(recs_c_full, secondary_gt, item_to_cat, total_catalog_items)

    primary_pairs = sum(len(v) for v in primary_gt.values())
    secondary_pairs = sum(len(v) for v in secondary_gt.values())

    summary = {
        "note": (
            "Frozen system (train-only features & candidates, val-trained ranker) "
            "evaluated once on future test.parquet with zero test tuning."
        ),
        "ground_truth": {
            "primary_purchase_only": {
                "eligible_users": len(primary_gt),
                "gt_pairs": int(primary_pairs),
            },
            "secondary_cart_and_purchase": {
                "eligible_users": len(secondary_gt),
                "gt_pairs": int(secondary_pairs),
            },
        },
        "primary_purchase_only": {
            "A_popularity_baseline": p_a,
            "B_candidate_score_only": p_b,
            "C_full_system_lgbm": p_c,
        },
        "secondary_cart_and_purchase": {
            "A_popularity_baseline": s_a,
            "B_candidate_score_only": s_b,
            "C_full_system_lgbm": s_c,
        },
        "full_system_beats_both_on_primary_ndcg10": bool(
            p_c["ndcg_at_10"] > p_a["ndcg_at_10"] and p_c["ndcg_at_10"] > p_b["ndcg_at_10"]
        ),
        "full_system_beats_both_on_secondary_ndcg10": bool(
            s_c["ndcg_at_10"] > s_a["ndcg_at_10"] and s_c["ndcg_at_10"] > s_b["ndcg_at_10"]
        ),
    }

    out_json = Path("data/processed/test_evaluation.json")
    out_csv = Path("data/processed/test_per_user.csv")
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(per_user_c).to_csv(out_csv, index=False)

    print("\n=== FINAL HONEST TEST EVALUATION (FROZEN SYSTEM) ===")
    print(f"Primary GT (purchase only)   : {len(primary_gt)} users, {primary_pairs} pairs")
    print(f"Secondary GT (cart+purchase) : {len(secondary_gt)} users, {secondary_pairs} pairs")
    print("\nPrimary GT (Purchase Only):")
    for label, m in [
        ("A) Popularity     ", p_a),
        ("B) Candidate score", p_b),
        ("C) Full system    ", p_c),
    ]:
        print(
            f"  {label} | R@10={m['recall_at_10']:.4f} | R@20={m['recall_at_20']:.4f} "
            f"| NDCG@10={m['ndcg_at_10']:.4f} | NDCG@20={m['ndcg_at_20']:.4f} "
            f"| P@10={m['precision_at_10']:.4f} | HR@10={m['hit_rate_at_10']:.4f} "
            f"| Cov={m['coverage_pct_top20']:.2f}% | Div={m['avg_unique_categories_top20']:.2f}"
        )
    print("\nSecondary GT (Cart + Purchase, Graded):")
    for label, m in [
        ("A) Popularity     ", s_a),
        ("B) Candidate score", s_b),
        ("C) Full system    ", s_c),
    ]:
        print(
            f"  {label} | R@10={m['recall_at_10']:.4f} | R@20={m['recall_at_20']:.4f} "
            f"| NDCG@10={m['ndcg_at_10']:.4f} | NDCG@20={m['ndcg_at_20']:.4f} "
            f"| P@10={m['precision_at_10']:.4f} | HR@10={m['hit_rate_at_10']:.4f}"
        )
    print(f"\nSaved -> {out_json} and {out_csv}\n")
    return summary


def main() -> None:
    run_test_evaluation()


if __name__ == "__main__":
    main()
