"""Implicit Feedback & Feature Store Builder (Step 3).

Reads ONLY data/processed/train.parquet and data/processed/items.parquet
(strictly no val/test events to prevent temporal leakage) and builds:
  1. data/processed/fs_users.parquet
  2. data/processed/fs_items.parquet
  3. data/processed/fs_user_item.parquet
  4. data/processed/feature_summary.json

All implicit feedback weights and price-bucket thresholds are loaded from config.yaml.
"""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: Path = Path("config.yaml")) -> Dict[str, Any]:
    """Load centralized YAML configuration."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _assign_price_bucket(price: float, thresholds: Dict[str, float]) -> str:
    """Map INR price into budget / mid / premium / luxury using config thresholds."""
    if price < thresholds["budget_max"]:
        return "budget"
    if price < thresholds["mid_max"]:
        return "mid"
    if price <= thresholds["premium_max"]:
        return "premium"
    return "luxury"


def _top_by_score(
    df: pd.DataFrame, group_col: str, target_col: str
) -> pd.Series:
    """Return the target_col value with the highest sum of implicit score per group.

    Uses deterministic alphabetical tie-breaking on target_col.
    """
    agg = (
        df.groupby([group_col, target_col], as_index=False)["score"]
        .sum()
        .sort_values([group_col, "score", target_col], ascending=[True, False, True])
    )
    top = agg.drop_duplicates(subset=[group_col], keep="first")
    return top.set_index(group_col)[target_col]


def _check_numeric_health(df: pd.DataFrame, table_name: str) -> Dict[str, int]:
    """Count NaNs and infs across numeric columns to ensure clean ML inputs."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    nan_count = int(df[numeric_cols].isna().sum().sum()) if numeric_cols else 0
    inf_count = (
        int(np.isinf(df[numeric_cols].to_numpy(dtype=float)).sum())
        if numeric_cols
        else 0
    )
    if nan_count > 0 or inf_count > 0:
        raise ValueError(
            f"{table_name} has invalid numeric values: NaN={nan_count}, inf={inf_count}"
        )
    return {"nan_count": nan_count, "inf_count": inf_count}


def build_feature_tables(
    config_path: Path = Path("config.yaml"),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build fs_users, fs_items, fs_user_item strictly from train.parquet + items.parquet."""
    cfg = load_config(config_path)
    paths = cfg["paths"]
    weights: Dict[str, float] = cfg["implicit_weights"]
    price_thresholds: Dict[str, float] = cfg["feature_store"]["price_buckets"]
    missing_recency_days: float = float(cfg["feature_store"]["missing_recency_days"])

    train_path = Path(paths["processed_train"])
    items_path = Path(paths["processed_items"])

    # CRITICAL LEAKAGE RULE: Read ONLY train.parquet (never val.parquet or test.parquet)
    train_df = pd.read_parquet(train_path)
    items_df = pd.read_parquet(items_path)

    train_df["ts"] = pd.to_datetime(train_df["ts"])
    ref_ts = train_df["ts"].max()

    # Map implicit feedback weights from config.yaml (view=1, cart=3, purchase=5)
    train_df["score"] = train_df["event"].map(weights).astype(float)
    if train_df["score"].isna().any():
        unknown = train_df.loc[train_df["score"].isna(), "event"].unique().tolist()
        raise ValueError(f"Unmapped event types found in train.parquet: {unknown}")

    # Enrich train events with catalog metadata needed for aggregations
    enriched = train_df.merge(
        items_df[["item_id", "category", "brand", "price"]],
        on="item_id",
        how="left",
    )
    enriched["is_view"] = (enriched["event"] == "view").astype(int)
    enriched["is_cart"] = (enriched["event"] == "cart").astype(int)
    enriched["is_purchase"] = (enriched["event"] == "purchase").astype(int)
    enriched["event_date"] = enriched["ts"].dt.date

    # =========================================================================
    # 1. fs_users.parquet (one row per user)
    # =========================================================================
    user_base = enriched.groupby("user_id", as_index=False).agg(
        u_events=("event", "count"),
        u_views=("is_view", "sum"),
        u_carts=("is_cart", "sum"),
        u_purchases=("is_purchase", "sum"),
        u_score=("score", "sum"),
        u_unique_items=("item_id", "nunique"),
        u_unique_categories=("category", "nunique"),
        u_last_ts=("ts", "max"),
        u_active_days=("event_date", "nunique"),
    )

    user_base["u_recency_days"] = (
        (ref_ts - user_base["u_last_ts"]).dt.total_seconds() / 86400.0
    ).astype(float)
    user_base["u_purchase_rate"] = np.where(
        user_base["u_events"] > 0, user_base["u_purchases"] / user_base["u_events"], 0.0
    )
    user_base["u_cart_rate"] = np.where(
        user_base["u_events"] > 0, user_base["u_carts"] / user_base["u_events"], 0.0
    )

    # Purchased price aggregates (u_aov, u_total_spent)
    purchased = enriched[enriched["event"] == "purchase"]
    purchase_stats = purchased.groupby("user_id", as_index=False).agg(
        u_aov=("price", "mean"),
        u_total_spent=("price", "sum"),
    )

    # Viewed price aggregate (u_avg_price_viewed)
    viewed = enriched[enriched["event"] == "view"]
    view_stats = viewed.groupby("user_id", as_index=False).agg(
        u_avg_price_viewed=("price", "mean"),
    )

    # Top category & brand by implicit score
    top_cat = _top_by_score(enriched, "user_id", "category").rename("u_top_category")
    top_brand = _top_by_score(enriched, "user_id", "brand").rename("u_top_brand")

    fs_users = (
        user_base.merge(purchase_stats, on="user_id", how="left")
        .merge(view_stats, on="user_id", how="left")
        .merge(top_cat, on="user_id", how="left")
        .merge(top_brand, on="user_id", how="left")
    )
    fs_users["u_aov"] = fs_users["u_aov"].fillna(0.0).astype(float)
    fs_users["u_total_spent"] = fs_users["u_total_spent"].fillna(0.0).astype(float)
    fs_users["u_avg_price_viewed"] = fs_users["u_avg_price_viewed"].fillna(0.0).astype(float)
    fs_users = fs_users.sort_values("user_id").reset_index(drop=True)

    # =========================================================================
    # 2. fs_items.parquet (ALL 300 catalog items, zero-filled if unseen in train)
    # =========================================================================
    item_agg = enriched.groupby("item_id", as_index=False).agg(
        i_events=("event", "count"),
        i_views=("is_view", "sum"),
        i_carts=("is_cart", "sum"),
        i_purchases=("is_purchase", "sum"),
        i_score=("score", "sum"),
        i_unique_users=("user_id", "nunique"),
        i_last_ts=("ts", "max"),
    )

    fs_items = items_df[["item_id", "category", "brand", "price"]].copy()
    fs_items["price_bucket"] = fs_items["price"].apply(
        lambda p: _assign_price_bucket(float(p), price_thresholds)
    )
    fs_items = fs_items.merge(item_agg, on="item_id", how="left")

    for col in ["i_events", "i_views", "i_carts", "i_purchases", "i_unique_users"]:
        fs_items[col] = fs_items[col].fillna(0).astype(int)
    fs_items["i_score"] = fs_items["i_score"].fillna(0.0).astype(float)

    fs_items["i_popularity_rank"] = (
        fs_items["i_score"].rank(method="min", ascending=False).astype(int)
    )
    fs_items["i_conversion_rate"] = np.where(
        fs_items["i_views"] > 0, fs_items["i_purchases"] / fs_items["i_views"], 0.0
    ).astype(float)
    fs_items["i_cart_rate"] = np.where(
        fs_items["i_views"] > 0, fs_items["i_carts"] / fs_items["i_views"], 0.0
    ).astype(float)

    # i_last_ts may be NaT if an item had zero train events; i_recency_days filled with 999.0
    recency_series = (ref_ts - fs_items["i_last_ts"]).dt.total_seconds() / 86400.0
    fs_items["i_recency_days"] = recency_series.fillna(missing_recency_days).astype(float)
    fs_items = fs_items.sort_values("item_id").reset_index(drop=True)

    # =========================================================================
    # 3. fs_user_item.parquet (one row per observed (user_id, item_id) in train)
    # =========================================================================
    fs_user_item = enriched.groupby(["user_id", "item_id"], as_index=False).agg(
        ui_events=("event", "count"),
        ui_views=("is_view", "sum"),
        ui_carts=("is_cart", "sum"),
        ui_purchases=("is_purchase", "sum"),
        ui_score=("score", "sum"),
        ui_last_ts=("ts", "max"),
    )
    fs_user_item["ui_recency_days"] = (
        (ref_ts - fs_user_item["ui_last_ts"]).dt.total_seconds() / 86400.0
    ).astype(float)
    fs_user_item["ui_has_purchased"] = (fs_user_item["ui_purchases"] > 0).astype(bool)

    # Join user preferences and item attributes for cross features
    fs_user_item = fs_user_item.merge(
        fs_users[["user_id", "u_top_category", "u_top_brand", "u_aov", "u_avg_price_viewed"]],
        on="user_id",
        how="left",
    ).merge(
        items_df[["item_id", "category", "brand", "price"]],
        on="item_id",
        how="left",
    )

    fs_user_item["category_match"] = (
        fs_user_item["category"] == fs_user_item["u_top_category"]
    ).astype(int)
    fs_user_item["brand_match"] = (
        fs_user_item["brand"] == fs_user_item["u_top_brand"]
    ).astype(int)

    # price_diff_ratio = item price / (u_aov if u_aov > 0 else u_avg_price_viewed), safe divide
    denom = np.where(
        fs_user_item["u_aov"] > 0,
        fs_user_item["u_aov"],
        fs_user_item["u_avg_price_viewed"],
    )
    fs_user_item["price_diff_ratio"] = np.where(
        denom > 0, fs_user_item["price"] / denom, 1.0
    ).astype(float)

    # Keep only the final feature columns for fs_user_item
    fs_user_item = fs_user_item[
        [
            "user_id",
            "item_id",
            "ui_events",
            "ui_views",
            "ui_carts",
            "ui_purchases",
            "ui_score",
            "ui_last_ts",
            "ui_recency_days",
            "ui_has_purchased",
            "category_match",
            "brand_match",
            "price_diff_ratio",
        ]
    ].sort_values(["user_id", "item_id"]).reset_index(drop=True)

    # Validate zero NaN / inf in all numeric columns
    health = {
        "fs_users": _check_numeric_health(fs_users, "fs_users"),
        "fs_items": _check_numeric_health(fs_items, "fs_items"),
        "fs_user_item": _check_numeric_health(fs_user_item, "fs_user_item"),
    }

    # Persist Parquet tables
    fs_users.to_parquet(paths["fs_users"], index=False)
    fs_items.to_parquet(paths["fs_items"], index=False)
    fs_user_item.to_parquet(paths["fs_user_item"], index=False)

    # Build feature_summary.json
    top_users_df = fs_users.sort_values("u_score", ascending=False).head(5)
    top_items_df = (
        fs_items.merge(items_df[["item_id", "title"]], on="item_id", how="left")
        .sort_values("i_score", ascending=False)
        .head(5)
    )

    summary = {
        "source_data": str(train_path),
        "train_only_confirmed": True,
        "reference_ts": str(ref_ts),
        "implicit_weights": weights,
        "row_counts": {
            "fs_users": int(len(fs_users)),
            "fs_items": int(len(fs_items)),
            "fs_user_item": int(len(fs_user_item)),
        },
        "users_zero_purchases": int((fs_users["u_purchases"] == 0).sum()),
        "items_zero_train_events": int((fs_items["i_events"] == 0).sum()),
        "numeric_health": health,
        "top_5_users": [
            {
                "user_id": row["user_id"],
                "u_score": float(row["u_score"]),
                "u_top_category": row["u_top_category"],
                "u_purchases": int(row["u_purchases"]),
                "u_aov": round(float(row["u_aov"]), 2),
            }
            for _, row in top_users_df.iterrows()
        ],
        "top_5_items": [
            {
                "item_id": row["item_id"],
                "title": row["title"],
                "category": row["category"],
                "i_score": float(row["i_score"]),
                "i_purchases": int(row["i_purchases"]),
            }
            for _, row in top_items_df.iterrows()
        ],
    }

    summary_path = Path(paths["feature_summary"])
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== FEATURE STORE BUILD COMPLETE (TRAIN ONLY) ===")
    print(f"Reference time (max train.ts): {ref_ts}")
    print(f"fs_users     : {len(fs_users)} rows -> {paths['fs_users']}")
    print(f"fs_items     : {len(fs_items)} rows -> {paths['fs_items']}")
    print(f"fs_user_item : {len(fs_user_item)} rows -> {paths['fs_user_item']}")
    print(f"Summary saved -> {summary_path}")
    return fs_users, fs_items, fs_user_item, summary


def main() -> None:
    build_feature_tables()


if __name__ == "__main__":
    main()
