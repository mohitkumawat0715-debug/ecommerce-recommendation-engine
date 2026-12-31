"""Merged Multi-Source Candidate Generator (Step 4, refactored for Step 5 reuse).

Combines three train-only candidate sources:
  A) Item-item co-occurrence (behavior-based)
  B) TF-IDF + ANN similar items (content-based)
  C) Popular-per-category fallback (cold-start)

Provides:
  - similar_items(item_id, k): PDP 'Similar items' candidates
  - score_user_candidates(user_id, top_k): Per-item candidate scores + top-k list
    (shared by Step 4 candidate generation and Step 5 ranking feature builder)
  - candidates_for_user(user_id, k): Home/Email personalized candidate pool
"""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import yaml

from src.candidates.content_ann import ann_similar
from src.candidates.cooccurrence import cooccurrence_similar
from src.candidates.popularity import popular_for_user, popular_items

_USER_SET: Optional[Set[str]] = None
_USER_SEEDS: Optional[Dict[str, List[tuple]]] = None
_USER_PURCHASED: Optional[Dict[str, Set[str]]] = None
_ITEM_NORM_POP: Optional[Dict[str, float]] = None


@lru_cache(maxsize=4)
def _load_config(config_path: Path = Path("config.yaml")) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_user_history(config_path: Path = Path("config.yaml")) -> None:
    """Lazy-load train-only user history and item normalized popularity."""
    global _USER_SET, _USER_SEEDS, _USER_PURCHASED, _ITEM_NORM_POP
    if (
        _USER_SET is not None
        and _USER_SEEDS is not None
        and _USER_PURCHASED is not None
        and _ITEM_NORM_POP is not None
    ):
        return

    cfg = _load_config(config_path)
    users_df = pd.read_parquet(cfg["paths"]["fs_users"], columns=["user_id"])
    ui_df = pd.read_parquet(
        cfg["paths"]["fs_user_item"],
        columns=["user_id", "item_id", "ui_score", "ui_has_purchased"],
    )
    items_df = pd.read_parquet(cfg["paths"]["fs_items"], columns=["item_id", "i_score"])

    _USER_SET = set(users_df["user_id"].astype(str).tolist())

    max_i_score = float(items_df["i_score"].max()) if len(items_df) > 0 else 1.0
    _ITEM_NORM_POP = {
        str(row.item_id): (float(row.i_score) / max_i_score if max_i_score > 0 else 0.0)
        for row in items_df.itertuples(index=False)
    }

    seeds: Dict[str, List[tuple]] = defaultdict(list)
    purchased: Dict[str, Set[str]] = defaultdict(set)

    ui_sorted = ui_df.sort_values(["user_id", "ui_score", "item_id"], ascending=[True, False, True])
    for row in ui_sorted.itertuples(index=False):
        uid = str(row.user_id)
        iid = str(row.item_id)
        seeds[uid].append((iid, float(row.ui_score)))
        if bool(row.ui_has_purchased):
            purchased[uid].add(iid)

    _USER_SEEDS = dict(seeds)
    _USER_PURCHASED = dict(purchased)


def _assign_pair_reason(has_cooc: bool, has_ann: bool) -> str:
    """Assign human-readable reason based on which similarity sources matched."""
    if has_cooc and has_ann:
        return "similar_and_bought_together"
    if has_cooc:
        return "users_also_interacted"
    return "similar_content"


def similar_items(
    item_id: str,
    k: Optional[int] = None,
    config_path: Path = Path("config.yaml"),
) -> List[Dict[str, Any]]:
    """Merge co-occurrence + content ANN candidates for a seed item (PDP)."""
    cfg = _load_config(config_path)
    default_k = int(cfg["candidates"]["generator"]["similar_items_k"])
    if k is None:
        k = default_k

    # Retrieve full per-source pool before merging so items present in both sources
    # properly combine cooc_score + ann_score even when caller requests small k (e.g. k=5).
    fetch_k = max(k, default_k)
    seed = str(item_id)
    cooc_list = cooccurrence_similar(seed, k=fetch_k, config_path=config_path)
    ann_list = ann_similar(seed, k=fetch_k, config_path=config_path)

    merged: Dict[str, Dict[str, Any]] = {}

    for nbr_id, sim in cooc_list:
        if nbr_id == seed:
            continue
        merged[nbr_id] = {
            "item_id": nbr_id,
            "cooc_score": float(sim),
            "ann_score": 0.0,
            "sources": ["cooccurrence"],
        }

    for nbr_id, sim in ann_list:
        if nbr_id == seed:
            continue
        if nbr_id in merged:
            merged[nbr_id]["ann_score"] = float(sim)
            merged[nbr_id]["sources"].append("content_ann")
        else:
            merged[nbr_id] = {
                "item_id": nbr_id,
                "cooc_score": 0.0,
                "ann_score": float(sim),
                "sources": ["content_ann"],
            }

    results: List[Dict[str, Any]] = []
    for rec in merged.values():
        has_cooc = rec["cooc_score"] > 0.0
        has_ann = rec["ann_score"] > 0.0
        combined = rec["cooc_score"] + rec["ann_score"]
        rec["source"] = "+".join(rec["sources"])
        rec["source_score"] = float(combined)
        rec["reason"] = _assign_pair_reason(has_cooc, has_ann)
        results.append(rec)

    results.sort(key=lambda r: (-r["source_score"], r["item_id"]))
    return results[:k]


def score_user_candidates(
    user_id: str,
    top_k: Optional[int] = None,
    config_path: Path = Path("config.yaml"),
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Compute per-item aggregated candidate scores and the ranked top-k candidate list.

    Returns:
        (top_k_candidates, item_score_lookup)
        - top_k_candidates: deduplicated, excluded-filtered top-k list (for Step 4 serving/eval)
        - item_score_lookup: dict[item_id -> {cand_cooc_score, cand_ann_score,
          cand_popularity_score, cand_source_count, in_candidates_top_k}]
          computed across all seed-connected items (including seed items themselves if
          connected from other seeds) for Step 5 ranking feature extraction.
    """
    cfg = _load_config(config_path)
    gen_cfg = cfg["candidates"]["generator"]
    if top_k is None:
        top_k = int(gen_cfg["user_candidates_k"])

    seed_top_n = int(gen_cfg["user_seed_top_n"])
    sim_k = int(gen_cfg["similar_items_k"])
    pop_weight = float(cfg["candidates"]["popularity"]["base_score_weight"])

    _load_user_history(config_path)
    assert (
        _USER_SET is not None
        and _USER_SEEDS is not None
        and _USER_PURCHASED is not None
        and _ITEM_NORM_POP is not None
    )

    uid = str(user_id)

    # Cold-start user fallback: never crash
    if uid not in _USER_SET:
        cold_cands = popular_items(
            k=top_k, category=None, reason="popular_cold_start", config_path=config_path
        )
        top_list = [
            {
                "item_id": c["item_id"],
                "source": "popularity",
                "sources": ["popularity"],
                "source_score": float(c["source_score"]),
                "cooc_score": 0.0,
                "ann_score": 0.0,
                "reason": "popular_cold_start",
            }
            for c in cold_cands
        ]
        lookup = {
            c["item_id"]: {
                "cand_cooc_score": 0.0,
                "cand_ann_score": 0.0,
                "cand_popularity_score": float(c["source_score"]),
                "cand_source_count": 1,
                "in_candidates_top_k": 1,
            }
            for c in top_list
        }
        return top_list, lookup

    top_seeds = _USER_SEEDS.get(uid, [])[:seed_top_n]
    seed_item_ids = {item_id for item_id, _ in top_seeds}
    purchased_ids = _USER_PURCHASED.get(uid, set())
    excluded_ids = seed_item_ids | purchased_ids

    # Track full seed-to-item aggregated scores (for ranking feature lookup)
    full_agg: Dict[str, Dict[str, Any]] = {}

    for seed_item, seed_ui_score in top_seeds:
        neighbours = similar_items(seed_item, k=sim_k, config_path=config_path)
        for nbr in neighbours:
            cand_id = nbr["item_id"]
            if cand_id not in full_agg:
                full_agg[cand_id] = {
                    "item_id": cand_id,
                    "cand_cooc_score": 0.0,
                    "cand_ann_score": 0.0,
                    "cooc_max": 0.0,
                    "ann_max": 0.0,
                    "sources": set(),
                    "pop_reason": None,
                    "pop_base_score": 0.0,
                }
            full_agg[cand_id]["cand_cooc_score"] += float(seed_ui_score * nbr["cooc_score"])
            full_agg[cand_id]["cand_ann_score"] += float(seed_ui_score * nbr["ann_score"])
            full_agg[cand_id]["cooc_max"] = max(full_agg[cand_id]["cooc_max"], float(nbr["cooc_score"]))
            full_agg[cand_id]["ann_max"] = max(full_agg[cand_id]["ann_max"], float(nbr["ann_score"]))
            full_agg[cand_id]["sources"].update(nbr["sources"])

    # Add popularity fallback candidates
    pop_cands = popular_for_user(uid, k=top_k, config_path=config_path)
    for pc in pop_cands:
        cand_id = pc["item_id"]
        base_score = pop_weight * float(pc["source_score"])
        if cand_id not in full_agg:
            full_agg[cand_id] = {
                "item_id": cand_id,
                "cand_cooc_score": 0.0,
                "cand_ann_score": 0.0,
                "cooc_max": 0.0,
                "ann_max": 0.0,
                "sources": {"popularity"},
                "pop_reason": pc["reason"],
                "pop_base_score": base_score,
            }
        else:
            full_agg[cand_id]["sources"].add("popularity")
            full_agg[cand_id]["pop_base_score"] = base_score
            if full_agg[cand_id]["pop_reason"] is None:
                full_agg[cand_id]["pop_reason"] = pc["reason"]

    # Build filtered top_k_candidates list (excluding already-purchased & seed items)
    results: List[Dict[str, Any]] = []
    for cand_id, rec in full_agg.items():
        if cand_id in excluded_ids:
            continue
        src_list = sorted(rec["sources"])
        has_cooc = "cooccurrence" in rec["sources"]
        has_ann = "content_ann" in rec["sources"]
        if has_cooc or has_ann:
            reason = _assign_pair_reason(has_cooc, has_ann)
        else:
            reason = rec["pop_reason"] or "popular_global"

        total_score = rec["cand_cooc_score"] + rec["cand_ann_score"] + rec["pop_base_score"]
        results.append(
            {
                "item_id": cand_id,
                "source": "+".join(src_list),
                "sources": src_list,
                "source_score": float(total_score),
                "cooc_score": float(rec["cooc_max"]),
                "ann_score": float(rec["ann_max"]),
                "cand_cooc_score": float(rec["cand_cooc_score"]),
                "cand_ann_score": float(rec["cand_ann_score"]),
                "reason": reason,
            }
        )

    results.sort(key=lambda r: (-r["source_score"], r["item_id"]))
    top_results = results[:top_k]
    top_id_set = {r["item_id"] for r in top_results}

    # Build per-item feature lookup dictionary for Step 5
    lookup: Dict[str, Dict[str, Any]] = {}
    for cand_id, rec in full_agg.items():
        lookup[cand_id] = {
            "cand_cooc_score": float(rec["cand_cooc_score"]),
            "cand_ann_score": float(rec["cand_ann_score"]),
            "cand_popularity_score": float(_ITEM_NORM_POP.get(cand_id, 0.0)),
            "cand_source_count": int(len(rec["sources"])),
            "in_candidates_top_k": 1 if cand_id in top_id_set else 0,
        }

    return top_results, lookup


def candidates_for_user(
    user_id: str,
    k: Optional[int] = None,
    config_path: Path = Path("config.yaml"),
) -> List[Dict[str, Any]]:
    """Generate personalized candidate pool for a user, or cold-start popular fallback."""
    top_results, _ = score_user_candidates(user_id=user_id, top_k=k, config_path=config_path)
    return top_results
