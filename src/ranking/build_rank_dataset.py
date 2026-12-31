"""Step 5: Build Pointwise Labeled Training Dataset for ML Ranking.

Core Design (strictly leak-free):
  - Features come ONLY from Step 3 train-only feature store (fs_users, fs_items, fs_user_item)
    and Step 4 train-only candidate generator (score_user_candidates).
  - Positives come from future VAL behavior (val.parquet: event in {cart, purchase}),
    excluding items the user already purchased in train.
  - Negatives use a 1:4 hard negative mix per positive:
      * 2 candidate negatives (user's top-100 candidates, not val positive, unseen in train)
      * 1 same-category negative (same category as positive item, unseen in train, not val positive)
      * 1 popular negative (global top-50 popular, unseen in train, not val positive)
  - test.parquet is NEVER read or touched in this step.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd
import yaml

from src.candidates.generator import score_user_candidates
from src.candidates.popularity import popular_items
from src.ranking.features import (
    ALL_FEATURE_COLS,
    enrich_pair_features,
)


def _load_config(config_path: Path = Path("config.yaml")) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _sample_from_pool(
    pool: List[str],
    n: int,
    forbidden: Set[str],
    rng: np.random.Generator,
) -> List[str]:
    """Sample up to n unique items from pool excluding forbidden items."""
    eligible = [item for item in pool if item not in forbidden]
    if not eligible or n <= 0:
        return []
    take = min(n, len(eligible))
    chosen_idx = rng.choice(len(eligible), size=take, replace=False)
    return [eligible[int(i)] for i in chosen_idx]


def build_rank_dataset(config_path: Path = Path("config.yaml")) -> Dict[str, Any]:
    """Construct data/processed/rank_train.parquet and rank_dataset_summary.json."""
    cfg = _load_config(config_path)
    paths = cfg["paths"]
    rd_cfg = cfg["ranking_dataset"]
    price_thresholds = cfg["feature_store"]["price_buckets"]

    seed = int(rd_cfg["random_seed"])
    neg_mix = rd_cfg["negative_mix"]
    n_cand_neg = int(neg_mix["candidate"])
    n_cat_neg = int(neg_mix["same_category"])
    n_pop_neg = int(neg_mix["popular"])
    cand_top_k = int(rd_cfg["candidate_top_k"])
    pop_pool_k = int(rd_cfg["popular_pool_k"])

    rng = np.random.default_rng(seed)

    # Load train-only feature tables & val future events (NEVER touch test.parquet)
    fs_users = pd.read_parquet(paths["fs_users"])
    fs_items = pd.read_parquet(paths["fs_items"])
    fs_ui = pd.read_parquet(paths["fs_user_item"], columns=["user_id", "item_id", "ui_has_purchased"])
    val_df = pd.read_parquet(paths["processed_val"])

    # Build train interaction & train purchase sets per user
    train_interacted: Dict[str, Set[str]] = defaultdict(set)
    train_purchased: Dict[str, Set[str]] = defaultdict(set)
    for row in fs_ui.itertuples(index=False):
        uid = str(row.user_id)
        iid = str(row.item_id)
        train_interacted[uid].add(iid)
        if bool(row.ui_has_purchased):
            train_purchased[uid].add(iid)

    # Catalog lookups
    item_to_cat = dict(zip(fs_items["item_id"].astype(str), fs_items["category"].astype(str)))
    cat_to_items: Dict[str, List[str]] = (
        fs_items.groupby("category")["item_id"].apply(lambda s: sorted(s.astype(str).tolist())).to_dict()
    )
    max_i_score = float(fs_items["i_score"].max()) if len(fs_items) > 0 else 1.0
    item_norm_pop = {
        str(row.item_id): (float(row.i_score) / max_i_score if max_i_score > 0 else 0.0)
        for row in fs_items.itertuples(index=False)
    }
    global_pop_pool = [
        c["item_id"] for c in popular_items(k=pop_pool_k, category=None, config_path=config_path)
    ]

    # 1. Extract VAL positives: event in {cart, purchase}
    val_pos_events = val_df[val_df["event"].isin(["cart", "purchase"])].copy()
    val_pos_events["is_purchase"] = (val_pos_events["event"] == "purchase").astype(int)

    # All val positive pairs per user (used to guarantee no val positive is ever sampled as negative)
    all_val_pos_by_user: Dict[str, Set[str]] = defaultdict(set)
    for row in val_pos_events[["user_id", "item_id"]].drop_duplicates().itertuples(index=False):
        all_val_pos_by_user[str(row.user_id)].add(str(row.item_id))

    # Deduplicate to unique (user_id, item_id); purchase takes precedence over cart
    pos_grouped = (
        val_pos_events.groupby(["user_id", "item_id"], as_index=False)["is_purchase"]
        .max()
        .sort_values(["user_id", "item_id"])
    )

    valid_users = set(fs_users["user_id"].astype(str).tolist())
    positives_by_user: Dict[str, List[tuple]] = defaultdict(list)
    excluded_already_purchased = 0

    for row in pos_grouped.itertuples(index=False):
        uid = str(row.user_id)
        iid = str(row.item_id)
        if uid not in valid_users:
            continue
        # Exclude pairs user already purchased in TRAIN
        if iid in train_purchased[uid]:
            excluded_already_purchased += 1
            continue
        pos_type = "purchase" if int(row.is_purchase) == 1 else "cart"
        positives_by_user[uid].append((iid, pos_type))

    # 2. Sample hard negatives (1:4 mix) & attach Step 4 candidate scores
    records: List[Dict[str, Any]] = []
    fallback_events = 0
    fallback_users: Set[str] = set()

    for uid in sorted(positives_by_user.keys()):
        user_positives = positives_by_user[uid]

        # Reuse Step 4 generator logic once per user
        top_cands, cand_lookup = score_user_candidates(
            user_id=uid, top_k=cand_top_k, config_path=config_path
        )
        top_cand_ids = [c["item_id"] for c in top_cands]

        # Forbidden items for negative sampling:
        #   - all train-interacted items (view/cart/purchase)
        #   - all val positive items
        #   - any negative already picked for this user
        used_or_forbidden: Set[str] = set(train_interacted[uid]) | set(all_val_pos_by_user[uid])

        def _make_record(item_id: str, label: int, pos_type: str, neg_type: str) -> Dict[str, Any]:
            info = cand_lookup.get(item_id)
            if info is not None:
                c_cooc = float(info["cand_cooc_score"])
                c_ann = float(info["cand_ann_score"])
                c_pop = float(info["cand_popularity_score"])
                c_cnt = int(info["cand_source_count"])
                in_top100 = int(info["in_candidates_top_k"])
            else:
                c_cooc = 0.0
                c_ann = 0.0
                c_pop = float(item_norm_pop.get(item_id, 0.0))
                c_cnt = 0
                in_top100 = 0

            return {
                "user_id": uid,
                "item_id": item_id,
                "label": label,
                "positive_type": pos_type,
                "negative_type": neg_type,
                "cand_cooc_score": c_cooc,
                "cand_ann_score": c_ann,
                "cand_popularity_score": c_pop,
                "cand_source_count": c_cnt,
                "in_candidates_top100": in_top100,
            }

        for pos_item, pos_type in user_positives:
            records.append(_make_record(pos_item, label=1, pos_type=pos_type, neg_type="none"))

            pos_cat = item_to_cat[pos_item]
            same_cat_pool = cat_to_items.get(pos_cat, [])

            # a) Candidate negatives (target = 2)
            cand_negs = _sample_from_pool(top_cand_ids, n_cand_neg, used_or_forbidden, rng)
            used_or_forbidden.update(cand_negs)
            for neg_id in cand_negs:
                records.append(_make_record(neg_id, label=0, pos_type="none", neg_type="candidate"))

            shortfall = n_cand_neg - len(cand_negs)
            if shortfall > 0:
                fallback_events += 1
                fallback_users.add(uid)

            # b) Same-category negatives (target = 1 + any candidate shortfall)
            cat_target = n_cat_neg + shortfall
            cat_negs = _sample_from_pool(same_cat_pool, cat_target, used_or_forbidden, rng)
            used_or_forbidden.update(cat_negs)
            for neg_id in cat_negs:
                records.append(_make_record(neg_id, label=0, pos_type="none", neg_type="same_category"))

            cat_shortfall = cat_target - len(cat_negs)
            if cat_shortfall > 0:
                fallback_events += 1
                fallback_users.add(uid)

            # c) Popular negatives (target = 1 + any remaining shortfall)
            pop_target = n_pop_neg + cat_shortfall
            pop_negs = _sample_from_pool(global_pop_pool, pop_target, used_or_forbidden, rng)
            used_or_forbidden.update(pop_negs)
            for neg_id in pop_negs:
                records.append(_make_record(neg_id, label=0, pos_type="none", neg_type="popular"))

    df = pd.DataFrame(records)

    # 3 & 4. Join train-only user/item features & compute fresh cross features
    # via the shared feature builder (guarantees zero train/serve skew with API).
    df = enrich_pair_features(df, fs_users, fs_items, price_thresholds)

    # Sort deterministically: user_id asc, label desc, item_id asc
    df = df.sort_values(["user_id", "label", "item_id"], ascending=[True, False, True]).reset_index(
        drop=True
    )

    # Reorder columns cleanly
    meta_cols = ["user_id", "item_id", "label", "positive_type", "negative_type"]
    feature_cols = list(ALL_FEATURE_COLS)
    df = df[meta_cols + feature_cols]

    # Verify zero NaNs and zero infs
    nan_per_col = {col: int(df[col].isna().sum()) for col in df.columns}
    total_nans = sum(nan_per_col.values())
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    total_infs = int(np.isinf(df[num_cols].to_numpy(dtype=float)).sum())
    if total_nans > 0 or total_infs > 0:
        raise ValueError(f"Invalid values in rank_train: NaNs={total_nans}, infs={total_infs}")

    # Persist rank_train.parquet
    out_path = Path(paths["rank_train"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    # Compute summary & sanity checks
    pos_df = df[df["label"] == 1]
    neg_df = df[df["label"] == 0]

    pos_cand_sim = float((pos_df["cand_cooc_score"] + pos_df["cand_ann_score"]).mean())
    neg_cand_sim = float((neg_df["cand_cooc_score"] + neg_df["cand_ann_score"]).mean())
    pos_cat_match = float(pos_df["category_match"].mean())
    neg_cat_match = float(neg_df["category_match"].mean())
    pct_pos_in_top100 = float(pos_df["in_candidates_top100"].mean() * 100.0)

    pos_counts = pos_df["positive_type"].value_counts().to_dict()
    neg_counts = neg_df["negative_type"].value_counts().to_dict()

    summary = {
        "total_rows": int(len(df)),
        "positives": int(len(pos_df)),
        "negatives": int(len(neg_df)),
        "pos_to_neg_ratio": f"1:{len(neg_df) / max(1, len(pos_df)):.2f}",
        "excluded_already_purchased_in_train": int(excluded_already_purchased),
        "positives_split": {
            "purchase": int(pos_counts.get("purchase", 0)),
            "cart": int(pos_counts.get("cart", 0)),
        },
        "negatives_split": {
            "candidate": int(neg_counts.get("candidate", 0)),
            "same_category": int(neg_counts.get("same_category", 0)),
            "popular": int(neg_counts.get("popular", 0)),
        },
        "fallback_events": int(fallback_events),
        "fallback_users_count": int(len(fallback_users)),
        "unique_users": int(df["user_id"].nunique()),
        "unique_items": int(df["item_id"].nunique()),
        "pct_positives_in_top100": round(pct_pos_in_top100, 2),
        "feature_count": int(len(feature_cols)),
        "feature_columns": feature_cols,
        "sanity_checks": {
            "avg_cand_sim_positives": round(pos_cand_sim, 4),
            "avg_cand_sim_negatives": round(neg_cand_sim, 4),
            "positives_higher_cand_sim": bool(pos_cand_sim > neg_cand_sim),
            "avg_category_match_positives": round(pos_cat_match, 4),
            "avg_category_match_negatives": round(neg_cat_match, 4),
        },
        "total_nans": int(total_nans),
        "total_infs": int(total_infs),
        "nan_per_column": nan_per_col,
    }

    summary_path = Path(paths["rank_dataset_summary"])
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== RANKING TRAINING DATASET SUMMARY ===")
    print(f"Total rows      : {summary['total_rows']} (pos={summary['positives']}, neg={summary['negatives']}, ratio={summary['pos_to_neg_ratio']})")
    print(f"Positives split : purchase={summary['positives_split']['purchase']}, cart={summary['positives_split']['cart']} (excluded train-purchased={excluded_already_purchased})")
    print(f"Negatives split : candidate={summary['negatives_split']['candidate']}, same_category={summary['negatives_split']['same_category']}, popular={summary['negatives_split']['popular']} (fallbacks={fallback_events})")
    print(f"Unique users    : {summary['unique_users']} | Unique items: {summary['unique_items']} | Features: {summary['feature_count']}")
    print(f"Pos in top-100  : {summary['pct_positives_in_top100']:.2f}%")
    print(f"Sanity cand_sim : pos={pos_cand_sim:.4f} vs neg={neg_cand_sim:.4f} (pos > neg: {pos_cand_sim > neg_cand_sim})")
    print(f"Sanity cat_match: pos={pos_cat_match:.4f} vs neg={neg_cat_match:.4f}")
    print(f"NaNs / Infs     : {total_nans} / {total_infs}")
    print(f"Saved -> {out_path} and {summary_path}\n")

    return summary


def main() -> None:
    build_rank_dataset()


if __name__ == "__main__":
    main()
