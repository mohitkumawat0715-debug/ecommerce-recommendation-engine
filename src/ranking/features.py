"""Shared feature engineering for Ranking Training (Step 5) and Online Serving (Step 7).

Centralizing all user/item joins and fresh cross-feature calculations here
guarantees ZERO train/serve skew between build_rank_dataset.py and FastAPI.
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

USER_NUM_COLS = [
    "u_events",
    "u_views",
    "u_carts",
    "u_purchases",
    "u_score",
    "u_unique_items",
    "u_unique_categories",
    "u_recency_days",
    "u_active_days",
    "u_purchase_rate",
    "u_cart_rate",
    "u_aov",
    "u_total_spent",
    "u_avg_price_viewed",
]
USER_CAT_COLS = ["u_top_category", "u_top_brand"]

ITEM_NUM_COLS = [
    "price",
    "i_events",
    "i_views",
    "i_carts",
    "i_purchases",
    "i_score",
    "i_unique_users",
    "i_popularity_rank",
    "i_conversion_rate",
    "i_cart_rate",
    "i_recency_days",
]
ITEM_CAT_COLS = ["category", "brand", "price_bucket"]

CAND_FEATURE_COLS = [
    "cand_cooc_score",
    "cand_ann_score",
    "cand_popularity_score",
    "cand_source_count",
    "in_candidates_top100",
]

CROSS_FEATURE_COLS = [
    "category_match",
    "brand_match",
    "price_gap_to_aov",
    "price_ratio_to_aov",
    "price_bucket_match",
]

ALL_FEATURE_COLS = (
    CAND_FEATURE_COLS
    + USER_NUM_COLS
    + ITEM_NUM_COLS
    + CROSS_FEATURE_COLS
    + ITEM_CAT_COLS
    + USER_CAT_COLS
)


def price_to_bucket(price: float, thresholds: Dict[str, float]) -> str:
    """Map an INR price to budget / mid / premium / luxury using config thresholds."""
    if price < thresholds["budget_max"]:
        return "budget"
    if price < thresholds["mid_max"]:
        return "mid"
    if price <= thresholds["premium_max"]:
        return "premium"
    return "luxury"


def enrich_pair_features(
    pairs_df: pd.DataFrame,
    fs_users: pd.DataFrame,
    fs_items: pd.DataFrame,
    price_thresholds: Dict[str, float],
) -> pd.DataFrame:
    """Join train-only user & item features and compute fresh cross features.

    Used identically by both offline training data generation (Step 5) and
    real-time FastAPI serving (Step 7). Handles cold/unknown users safely.
    """
    df = pairs_df.merge(
        fs_users[["user_id"] + USER_NUM_COLS + USER_CAT_COLS],
        on="user_id",
        how="left",
    ).merge(
        fs_items[["item_id"] + ITEM_NUM_COLS + ITEM_CAT_COLS],
        on="item_id",
        how="left",
    )

    # Cold-user safe defaults (never NaN/inf)
    for col in USER_NUM_COLS:
        df[col] = df[col].fillna(0.0).astype(float)
    for col in USER_CAT_COLS:
        df[col] = df[col].fillna("__COLD_USER__").astype(str)

    for col in ITEM_NUM_COLS:
        df[col] = df[col].fillna(0.0).astype(float)
    for col in ITEM_CAT_COLS:
        df[col] = df[col].fillna("__UNKNOWN__").astype(str)

    # Fresh user-item cross features
    df["category_match"] = (df["category"] == df["u_top_category"]).astype(int)
    df["brand_match"] = (df["brand"] == df["u_top_brand"]).astype(int)

    ref_price = np.where(df["u_aov"] > 0.0, df["u_aov"], df["u_avg_price_viewed"])
    safe_denom = np.where(ref_price > 0.0, ref_price, 1.0)

    df["price_gap_to_aov"] = (df["price"] - ref_price).astype(float)
    df["price_ratio_to_aov"] = (df["price"] / safe_denom).astype(float)

    # Cold user (ref_price == 0) gets price_bucket_match = 0
    user_price_bucket = pd.Series(ref_price).apply(
        lambda p: price_to_bucket(float(p), price_thresholds) if float(p) > 0.0 else "__COLD_USER__"
    )
    df["price_bucket_match"] = (df["price_bucket"].values == user_price_bucket.values).astype(int)

    return df


def build_features(
    user_id: str,
    item_ids: List[str],
    cand_lookup: Dict[str, Dict[str, Any]],
    fs_users: pd.DataFrame,
    fs_items: pd.DataFrame,
    item_norm_pop: Dict[str, float],
    price_thresholds: Dict[str, float],
) -> pd.DataFrame:
    """Build exact ranker feature DataFrame for one user and a list of candidate item_ids."""
    rows = []
    uid = str(user_id)
    for iid in item_ids:
        item_str = str(iid)
        info = cand_lookup.get(item_str)
        if info is not None:
            rows.append(
                {
                    "user_id": uid,
                    "item_id": item_str,
                    "cand_cooc_score": float(info["cand_cooc_score"]),
                    "cand_ann_score": float(info["cand_ann_score"]),
                    "cand_popularity_score": float(info["cand_popularity_score"]),
                    "cand_source_count": int(info["cand_source_count"]),
                    "in_candidates_top100": int(info["in_candidates_top_k"]),
                }
            )
        else:
            rows.append(
                {
                    "user_id": uid,
                    "item_id": item_str,
                    "cand_cooc_score": 0.0,
                    "cand_ann_score": 0.0,
                    "cand_popularity_score": float(item_norm_pop.get(item_str, 0.0)),
                    "cand_source_count": 0,
                    "in_candidates_top100": 0,
                }
            )

    pairs_df = pd.DataFrame(rows)
    return enrich_pair_features(pairs_df, fs_users, fs_items, price_thresholds)
