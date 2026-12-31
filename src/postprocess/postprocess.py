"""Step 7: Post-Processing Layer (Filters, Diversity Caps, Epsilon-Greedy Exploration).

Takes LightGBM-ranked candidate items and applies:
  1. Business filters: deduplication, already-purchased removal, optional category & max_price.
  2. Diversity caps: max_per_category and max_per_brand (scaled with k), with ranked backfill
     so diversity never truncates the response below k when eligible items exist.
  3. Epsilon-greedy exploration: reserves the last round(k * explore) slots for unseen
     popular items using a deterministic seed (explore=0 -> pure exploitation).
"""

from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


def compute_scaled_cap(ref_cap: int, k: int, reference_k: int = 20) -> int:
    """Scale a reference cap (defined for reference_k=20) proportionally to k (min 1)."""
    if reference_k <= 0:
        return max(1, ref_cap)
    return max(1, int(round(ref_cap * (k / reference_k))))


def apply_postprocess(
    ranked_items: List[Dict[str, Any]],
    k: int,
    purchased_items: Set[str],
    interacted_items: Set[str],
    popular_pool: List[Dict[str, Any]],
    explore: float = 0.1,
    seed: int = 42,
    category_filter: Optional[str] = None,
    max_price: Optional[float] = None,
    max_per_category_ref: int = 8,
    max_per_brand_ref: int = 4,
    reference_k: int = 20,
    apply_diversity: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Filter, diversify, and apply epsilon-greedy exploration to ranked candidates."""
    # 1. Business Filters (deduplicate + exclude already purchased + optional category/price)
    seen: Set[str] = set()
    filtered: List[Dict[str, Any]] = []
    for item in ranked_items:
        iid = str(item["item_id"])
        if iid in seen or iid in purchased_items:
            continue
        if category_filter is not None and item["category"] != category_filter:
            continue
        if max_price is not None and float(item["price"]) > max_price:
            continue
        seen.add(iid)
        filtered.append(dict(item))

    # 2. Compute exploit vs exploration slot budgets
    clamped_explore = min(0.5, max(0.0, float(explore)))
    n_explore = int(round(k * clamped_explore)) if clamped_explore > 0.0 else 0
    n_explore = min(n_explore, k)
    n_exploit = max(0, k - n_explore)

    # 3. Diversity Caps (scaled proportionally with k; optional via apply_diversity)
    cat_cap = compute_scaled_cap(max_per_category_ref, k, reference_k)
    brand_cap = compute_scaled_cap(max_per_brand_ref, k, reference_k)

    cat_counts: Counter = Counter()
    brand_counts: Counter = Counter()
    exploit_selected: List[Dict[str, Any]] = []
    overflow: List[Dict[str, Any]] = []

    if apply_diversity:
        for item in filtered:
            if len(exploit_selected) >= n_exploit:
                overflow.append(item)
                continue
            cat = str(item["category"])
            brand = str(item["brand"])
            if cat_counts[cat] < cat_cap and brand_counts[brand] < brand_cap:
                exploit_selected.append(item)
                cat_counts[cat] += 1
                brand_counts[brand] += 1
            else:
                overflow.append(item)
    else:
        exploit_selected = filtered[:n_exploit]
        overflow = filtered[n_exploit:]

    # Backfill from overflow ignoring caps if diversity shortened the exploit list
    diversity_backfilled = False
    if len(exploit_selected) < n_exploit:
        diversity_backfilled = True
        need = n_exploit - len(exploit_selected)
        exploit_selected.extend(overflow[:need])
        overflow = overflow[need:]

    selected_ids = {str(it["item_id"]) for it in exploit_selected}

    # 4. Epsilon-Greedy Exploration for the last n_explore slots
    explore_selected: List[Dict[str, Any]] = []
    if n_explore > 0:
        explore_candidates: List[Dict[str, Any]] = []
        for pop_item in popular_pool:
            iid = str(pop_item["item_id"])
            if iid in interacted_items or iid in purchased_items or iid in selected_ids:
                continue
            if category_filter is not None and pop_item["category"] != category_filter:
                continue
            if max_price is not None and float(pop_item["price"]) > max_price:
                continue
            explore_candidates.append(pop_item)

        if explore_candidates:
            rng = np.random.default_rng(int(seed))
            take = min(n_explore, len(explore_candidates))
            chosen_idx = rng.choice(len(explore_candidates), size=take, replace=False)
            for idx in chosen_idx:
                chosen = dict(explore_candidates[int(idx)])
                chosen["reason"] = "exploration"
                chosen["sources"] = ["exploration"]
                explore_selected.append(chosen)
                selected_ids.add(str(chosen["item_id"]))

        # If exploration pool was smaller than n_explore, backfill from overflow
        if len(explore_selected) < n_explore:
            for item in overflow:
                iid = str(item["item_id"])
                if iid not in selected_ids:
                    explore_selected.append(item)
                    selected_ids.add(iid)
                    if len(explore_selected) >= n_explore:
                        break

    final_items = exploit_selected + explore_selected
    for rank_idx, item in enumerate(final_items, start=1):
        item["rank"] = rank_idx

    meta = {
        "cat_cap": cat_cap,
        "brand_cap": brand_cap,
        "n_exploit": len(exploit_selected),
        "n_explore": sum(1 for it in final_items if it.get("reason") == "exploration"),
        "diversity_backfilled": diversity_backfilled,
    }
    return final_items, meta
