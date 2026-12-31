"""Source A: Behavior-based Item-Item Co-occurrence Candidate Generator (Step 4).

Builds item-item co-occurrence strictly from data/processed/train.parquet:
  - A user's session is the set of unique items they interacted with in train.
  - Pair counts co_count(a, b) count how many distinct users interacted with both a and b.
  - Cosine normalization prevents popular items from dominating raw counts:
        sim(a, b) = co_count(a, b) / sqrt(users_of_a * users_of_b)
  - Retains top_n neighbours per item with co_count >= min_co_count (from config.yaml).
"""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from math import sqrt
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yaml

_COOC_CACHE: Optional[Dict[str, List[Tuple[str, float]]]] = None


@lru_cache(maxsize=4)
def _load_config(config_path: Path = Path("config.yaml")) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_cooccurrence(config_path: Path = Path("config.yaml")) -> pd.DataFrame:
    """Compute cosine-normalized item-item co-occurrence from train.parquet and save Parquet."""
    global _COOC_CACHE
    cfg = _load_config(config_path)
    train_path = Path(cfg["paths"]["processed_train"])
    out_path = Path(cfg["paths"]["cooccurrence"])
    min_co_count = int(cfg["candidates"]["cooccurrence"]["min_co_count"])
    top_n = int(cfg["candidates"]["cooccurrence"]["top_n"])

    # LEAKAGE RULE: strictly train.parquet only
    train_df = pd.read_parquet(train_path, columns=["user_id", "item_id"])

    # Session = unique items per user in train
    user_items = train_df.groupby("user_id")["item_id"].unique()

    item_user_counts: Counter = Counter()
    pair_counts: Counter = Counter()

    for items in user_items:
        unique_sorted = sorted(set(str(i) for i in items))
        for item in unique_sorted:
            item_user_counts[item] += 1
        for a, b in combinations(unique_sorted, 2):
            pair_counts[(a, b)] += 1

    # Expand symmetric pairs (a -> b and b -> a) meeting min_co_count
    neighbours_by_item: Dict[str, List[Tuple[str, int, float]]] = defaultdict(list)
    for (a, b), co_cnt in pair_counts.items():
        if co_cnt < min_co_count:
            continue
        denom = sqrt(item_user_counts[a] * item_user_counts[b])
        sim = min(1.0, max(0.0, float(co_cnt / denom))) if denom > 0 else 0.0
        neighbours_by_item[a].append((b, int(co_cnt), sim))
        neighbours_by_item[b].append((a, int(co_cnt), sim))

    rows = []
    for item_id, nbrs in sorted(neighbours_by_item.items()):
        # Sort by similarity descending, then co_count descending, then neighbour_id ascending
        nbrs.sort(key=lambda x: (-x[2], -x[1], x[0]))
        for nbr_id, co_cnt, sim in nbrs[:top_n]:
            rows.append(
                {
                    "item_id": item_id,
                    "neighbour_id": nbr_id,
                    "co_count": co_cnt,
                    "similarity": sim,
                }
            )

    cooc_df = pd.DataFrame(rows, columns=["item_id", "neighbour_id", "co_count", "similarity"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cooc_df.to_parquet(out_path, index=False)

    # Refresh in-memory cache
    _COOC_CACHE = None

    avg_nbrs = len(cooc_df) / max(1, cooc_df["item_id"].nunique()) if len(cooc_df) else 0.0
    print(f"Saved {len(cooc_df)} co-occurrence pairs -> {out_path} (avg {avg_nbrs:.2f} neighbours/item)")
    return cooc_df


def _load_cooc_cache(config_path: Path = Path("config.yaml")) -> Dict[str, List[Tuple[str, float]]]:
    """Load cooccurrence.parquet into a fast in-memory adjacency lookup."""
    global _COOC_CACHE
    if _COOC_CACHE is not None:
        return _COOC_CACHE

    cfg = _load_config(config_path)
    cooc_path = Path(cfg["paths"]["cooccurrence"])
    if not cooc_path.exists():
        build_cooccurrence(config_path)

    df = pd.read_parquet(cooc_path)
    cache: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for row in df.itertuples(index=False):
        cache[str(row.item_id)].append((str(row.neighbour_id), float(row.similarity)))

    _COOC_CACHE = dict(cache)
    return _COOC_CACHE


def cooccurrence_similar(
    item_id: str,
    k: Optional[int] = None,
    config_path: Path = Path("config.yaml"),
) -> List[Tuple[str, float]]:
    """Return top-k co-occurrence neighbours as [(neighbour_id, similarity), ...]."""
    cfg = _load_config(config_path)
    if k is None:
        k = int(cfg["candidates"]["cooccurrence"]["top_n"])

    cache = _load_cooc_cache(config_path)
    return cache.get(str(item_id), [])[:k]


def main() -> None:
    build_cooccurrence()


if __name__ == "__main__":
    main()
