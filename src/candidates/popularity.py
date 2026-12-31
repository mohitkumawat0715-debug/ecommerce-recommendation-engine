"""Source C: Popular-Per-Category Cold-Start Fallback Candidate Generator (Step 4).

Uses train-only feature tables from Step 3 (fs_items.parquet and fs_users.parquet):
  - popular_items(k, category=None): Top items globally or within a category by i_score.
  - popular_for_user(user_id, k): Top items from the user's u_top_category first,
    backfilled with global popular items to reach k (or global popular for cold users).
"""

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yaml

_ITEMS_DF: Optional[pd.DataFrame] = None
_USER_TOP_CAT: Optional[Dict[str, str]] = None


@lru_cache(maxsize=4)
def _load_config(config_path: Path = Path("config.yaml")) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_tables(config_path: Path = Path("config.yaml")) -> None:
    """Lazy-load fs_items.parquet and fs_users.parquet into memory."""
    global _ITEMS_DF, _USER_TOP_CAT
    if _ITEMS_DF is not None and _USER_TOP_CAT is not None:
        return

    cfg = _load_config(config_path)
    items_df = pd.read_parquet(cfg["paths"]["fs_items"])
    users_df = pd.read_parquet(cfg["paths"]["fs_users"], columns=["user_id", "u_top_category"])

    max_score = float(items_df["i_score"].max()) if len(items_df) > 0 else 1.0
    items_df = items_df.sort_values(["i_score", "item_id"], ascending=[False, True]).reset_index(
        drop=True
    )
    items_df["norm_pop_score"] = (
        items_df["i_score"] / max_score if max_score > 0 else 0.0
    ).clip(0.0, 1.0)

    _ITEMS_DF = items_df
    _USER_TOP_CAT = dict(zip(users_df["user_id"].astype(str), users_df["u_top_category"].astype(str)))


def popular_items(
    k: Optional[int] = None,
    category: Optional[str] = None,
    reason: Optional[str] = None,
    config_path: Path = Path("config.yaml"),
) -> List[Dict]:
    """Return top-k popular items (globally or within a category) by train i_score."""
    cfg = _load_config(config_path)
    if k is None:
        k = int(cfg["candidates"]["popularity"]["default_k"])

    _load_tables(config_path)
    assert _ITEMS_DF is not None

    df = _ITEMS_DF
    if category is not None:
        df = df[df["category"] == category]
        default_reason = "popular_in_category"
    else:
        default_reason = "popular_global"

    tag = reason if reason is not None else default_reason
    subset = df.head(k)

    return [
        {
            "item_id": str(row.item_id),
            "category": str(row.category),
            "source": "popularity",
            "source_score": float(row.norm_pop_score),
            "reason": tag,
        }
        for row in subset.itertuples(index=False)
    ]


def popular_for_user(
    user_id: str,
    k: Optional[int] = None,
    config_path: Path = Path("config.yaml"),
) -> List[Dict]:
    """Return top-k popular items in user's top category first, then global popular."""
    cfg = _load_config(config_path)
    if k is None:
        k = int(cfg["candidates"]["popularity"]["default_k"])

    _load_tables(config_path)
    assert _USER_TOP_CAT is not None

    top_cat = _USER_TOP_CAT.get(str(user_id))
    if top_cat is None:
        return popular_items(k=k, category=None, reason="popular_cold_start", config_path=config_path)

    cat_candidates = popular_items(
        k=k, category=top_cat, reason="popular_in_top_category", config_path=config_path
    )
    seen = {c["item_id"] for c in cat_candidates}

    if len(cat_candidates) < k:
        global_fill = popular_items(
            k=k + len(seen), category=None, reason="popular_global", config_path=config_path
        )
        for cand in global_fill:
            if cand["item_id"] not in seen:
                cat_candidates.append(cand)
                seen.add(cand["item_id"])
                if len(cat_candidates) >= k:
                    break

    return cat_candidates[:k]
