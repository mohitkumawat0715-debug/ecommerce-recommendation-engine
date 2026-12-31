"""Step 10 (Part 5): Fairness & Exposure Audit across all 500 known users.

Measures exposure distribution of the current V5 system (top-20, explore=0)
without applying quotas:
  - Category exposure share vs catalog share vs train purchase share
  - Top-5 brand exposure share vs rest
  - Long-tail share (% of recommended impressions outside global top-50 popular)
  - Item exposure Gini coefficient (0 = perfectly equal, 1 = completely concentrated)
  - % of catalog items never recommended (coverage gap)

Saves data/processed/fairness_summary.json.
"""

from collections import Counter
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml

from src.serving.build_cache import build_recommendation_cache

CONFIG_PATH = Path("config.yaml")


def compute_gini(counts: np.ndarray) -> float:
    """Compute Gini coefficient in [0, 1] for non-negative item exposure counts."""
    arr = np.sort(np.asarray(counts, dtype=float))
    n = len(arr)
    total = float(arr.sum())
    if n == 0 or total <= 0.0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(idx * arr) / (n * total)) - ((n + 1.0) / n))


def run_fairness_audit(config_path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Audit category/brand/long-tail exposure and Gini across all 500 users' top-20."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    paths = cfg["paths"]

    cache_path = Path("data/processed/recommendation_cache.parquet")
    if not cache_path.exists():
        build_recommendation_cache(config_path)

    cache_df = pd.read_parquet(cache_path)
    items_df = pd.read_parquet(paths["processed_items"])
    fs_items = pd.read_parquet(paths["fs_items"])
    train_df = pd.read_parquet(paths["processed_train"])

    total_recs = int(len(cache_df))
    total_catalog = int(len(items_df))

    # Enrich recommendations with category and brand
    rec_enriched = cache_df.merge(
        items_df[["item_id", "category", "brand"]], on="item_id", how="left"
    )

    # Train purchase share per category
    train_purch = train_df[train_df["event"] == "purchase"].merge(
        items_df[["item_id", "category"]], on="item_id", how="left"
    )
    total_purch = max(1, len(train_purch))

    cat_exposure = rec_enriched["category"].value_counts()
    cat_catalog = items_df["category"].value_counts()
    cat_purch = train_purch["category"].value_counts()

    category_audit = []
    for cat in sorted(cat_catalog.index.tolist()):
        exp_pct = float(cat_exposure.get(cat, 0) / max(1, total_recs) * 100.0)
        cat_pct = float(cat_catalog.get(cat, 0) / total_catalog * 100.0)
        pur_pct = float(cat_purch.get(cat, 0) / total_purch * 100.0)
        gap_vs_purch = exp_pct - pur_pct
        category_audit.append(
            {
                "category": cat,
                "exposure_share_pct": round(exp_pct, 2),
                "catalog_share_pct": round(cat_pct, 2),
                "purchase_share_pct": round(pur_pct, 2),
                "gap_vs_purchase_pp": round(gap_vs_purch, 2),
            }
        )

    most_over = max(category_audit, key=lambda r: r["gap_vs_purchase_pp"])
    most_under = min(category_audit, key=lambda r: r["gap_vs_purchase_pp"])

    # Brand concentration: top-5 brands vs rest
    brand_counts = rec_enriched["brand"].value_counts()
    top5_brands = brand_counts.head(5)
    top5_brand_share_pct = float(top5_brands.sum() / max(1, total_recs) * 100.0)

    # Long-tail share: % of recommendations outside global top-50 popular items
    top50_pop_ids = set(
        fs_items.sort_values(["i_score", "item_id"], ascending=[False, True])
        .head(50)["item_id"]
        .astype(str)
        .tolist()
    )
    long_tail_count = int((~cache_df["item_id"].astype(str).isin(top50_pop_ids)).sum())
    long_tail_share_pct = float(long_tail_count / max(1, total_recs) * 100.0)

    # Item exposure Gini & never-recommended %
    item_exp_counter = Counter(cache_df["item_id"].astype(str).tolist())
    all_item_counts = np.array(
        [item_exp_counter.get(str(iid), 0) for iid in items_df["item_id"].astype(str).tolist()],
        dtype=float,
    )
    gini = compute_gini(all_item_counts)
    never_rec_count = int((all_item_counts == 0).sum())
    never_rec_pct = float(never_rec_count / total_catalog * 100.0)

    summary = {
        "users_audited": int(cache_df["user_id"].nunique()),
        "total_impressions_top20": total_recs,
        "catalog_size": total_catalog,
        "category_audit": category_audit,
        "most_over_exposed_category": most_over,
        "most_under_exposed_category": most_under,
        "top5_brands": [
            {"brand": str(b), "impressions": int(c), "share_pct": round(float(c / total_recs * 100.0), 2)}
            for b, c in top5_brands.items()
        ],
        "top5_brand_share_pct": round(top5_brand_share_pct, 2),
        "rest_brand_share_pct": round(100.0 - top5_brand_share_pct, 2),
        "long_tail_share_pct": round(long_tail_share_pct, 2),
        "item_exposure_gini": round(gini, 4),
        "never_recommended_items": never_rec_count,
        "never_recommended_pct": round(never_rec_pct, 2),
    }

    out_path = Path("data/processed/fairness_summary.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FAIRNESS & EXPOSURE AUDIT (500 USERS, TOP-20, V5 EXPLORE=0) ===")
    for row in category_audit:
        print(
            f"  {row['category']:12s} | Exp={row['exposure_share_pct']:5.2f}% "
            f"| Cat={row['catalog_share_pct']:5.2f}% | Purch={row['purchase_share_pct']:5.2f}% "
            f"| Gap={row['gap_vs_purchase_pp']:+6.2f}pp"
        )
    print(f"Top-5 brands share    : {summary['top5_brand_share_pct']:.2f}% (rest: {summary['rest_brand_share_pct']:.2f}%)")
    print(f"Long-tail share (>50) : {summary['long_tail_share_pct']:.2f}%")
    print(f"Item exposure Gini    : {summary['item_exposure_gini']:.4f}")
    print(f"Never recommended     : {never_rec_count}/{total_catalog} ({summary['never_recommended_pct']:.2f}%)")
    print(f"Most over-exposed     : {most_over['category']} ({most_over['gap_vs_purchase_pp']:+.2f}pp vs purchase share)")
    print(f"Most under-exposed    : {most_under['category']} ({most_under['gap_vs_purchase_pp']:+.2f}pp vs purchase share)")
    print(f"Saved -> {out_path}\n")
    return summary


def main() -> None:
    run_fairness_audit()


if __name__ == "__main__":
    main()
