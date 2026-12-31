"""Offline Candidate Recall & Catalog Coverage Evaluator (Step 4).

Builds all train-only candidate artifacts (co-occurrence + TF-IDF ANN),
then measures Candidate Recall@50, Recall@100, and Catalog Coverage on
the chronological validation split (data/processed/val.parquet).
Saves structured report to data/processed/candidate_summary.json.
"""

import json
from pathlib import Path
from typing import Any, Dict, Set

import pandas as pd
import yaml

from src.candidates.content_ann import build_content_ann, get_ann_engine_info
from src.candidates.cooccurrence import build_cooccurrence
from src.candidates.generator import candidates_for_user, similar_items


def _load_config(config_path: Path = Path("config.yaml")) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_candidate_evaluation(config_path: Path = Path("config.yaml")) -> Dict[str, Any]:
    """Build candidate indices from train and evaluate recall + coverage on val purchases."""
    cfg = _load_config(config_path)
    paths = cfg["paths"]

    # 1. Build train-only artifacts
    cooc_df = build_cooccurrence(config_path)
    ann_meta = build_content_ann(config_path)
    engine_info = get_ann_engine_info()

    # 2. Load catalog & validation purchases (val is strictly read-only evaluation)
    items_df = pd.read_parquet(paths["processed_items"])
    item_meta = items_df.set_index("item_id")[["title", "category"]].to_dict(orient="index")
    total_catalog_items = int(len(items_df))

    val_df = pd.read_parquet(paths["processed_val"])
    val_purchases = val_df[val_df["event"] == "purchase"][["user_id", "item_id"]].drop_duplicates()

    val_user_targets = (
        val_purchases.groupby("user_id")["item_id"].apply(set).to_dict()
    )

    total_pairs = int(len(val_purchases))
    hits_at_50 = 0
    hits_at_100 = 0
    covered_items: Set[str] = set()

    for user_id, target_items in val_user_targets.items():
        cands = candidates_for_user(str(user_id), k=100, config_path=config_path)
        cand_ids_100 = [c["item_id"] for c in cands]
        cand_ids_50 = set(cand_ids_100[:50])
        cand_ids_100_set = set(cand_ids_100)

        covered_items.update(cand_ids_100_set)
        hits_at_50 += len(target_items & cand_ids_50)
        hits_at_100 += len(target_items & cand_ids_100_set)

    recall_50 = (hits_at_50 / total_pairs) if total_pairs > 0 else 0.0
    recall_100 = (hits_at_100 / total_pairs) if total_pairs > 0 else 0.0
    coverage_pct = (len(covered_items) / total_catalog_items * 100.0) if total_catalog_items > 0 else 0.0

    # 3. Generate viva-ready examples for top item (item_126) and top user (user_231)
    ex_sim_raw = similar_items("item_126", k=5, config_path=config_path)
    ex_sim_126 = [
        {
            "item_id": r["item_id"],
            "title": item_meta[r["item_id"]]["title"],
            "category": item_meta[r["item_id"]]["category"],
            "cooc_score": round(r["cooc_score"], 4),
            "ann_score": round(r["ann_score"], 4),
            "source_score": round(r["source_score"], 4),
            "reason": r["reason"],
        }
        for r in ex_sim_raw
    ]

    ex_user_raw = candidates_for_user("user_231", k=5, config_path=config_path)
    ex_user_231 = [
        {
            "item_id": r["item_id"],
            "title": item_meta[r["item_id"]]["title"],
            "category": item_meta[r["item_id"]]["category"],
            "source_score": round(r["source_score"], 4),
            "sources": r["sources"],
            "reason": r["reason"],
        }
        for r in ex_user_raw
    ]

    avg_nbrs = (
        float(len(cooc_df) / cooc_df["item_id"].nunique())
        if len(cooc_df) > 0
        else 0.0
    )

    summary = {
        "engine_used": engine_info["engine"],
        "engine_reason": engine_info["reason"],
        "cooccurrence_rows": int(len(cooc_df)),
        "avg_neighbours_per_item": round(avg_nbrs, 2),
        "tfidf_vocab_size": int(ann_meta["vocab_size"]),
        "tfidf_matrix_shape": ann_meta["matrix_shape"],
        "val_purchase_users": int(len(val_user_targets)),
        "val_purchase_pairs": total_pairs,
        "hits_at_50": int(hits_at_50),
        "hits_at_100": int(hits_at_100),
        "recall_at_50": round(recall_50, 4),
        "recall_at_100": round(recall_100, 4),
        "unique_recommended_items": int(len(covered_items)),
        "total_catalog_items": total_catalog_items,
        "coverage_pct": round(coverage_pct, 2),
        "example_similar_item_126": ex_sim_126,
        "example_candidates_user_231": ex_user_231,
    }

    out_path = Path(paths["candidate_summary"])
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== CANDIDATE GENERATION EVALUATION SUMMARY ===")
    print(f"ANN Engine    : {summary['engine_used']} ({summary['engine_reason']})")
    print(f"Co-occurrence : {summary['cooccurrence_rows']} pairs (avg {summary['avg_neighbours_per_item']} nbrs/item)")
    print(f"TF-IDF        : vocab={summary['tfidf_vocab_size']}, shape={tuple(summary['tfidf_matrix_shape'])}")
    print(f"Val Purchases : {total_pairs} pairs across {len(val_user_targets)} users")
    print(f"Recall@50     : {summary['recall_at_50']:.4f} ({hits_at_50}/{total_pairs})")
    print(f"Recall@100    : {summary['recall_at_100']:.4f} ({hits_at_100}/{total_pairs})")
    print(f"Coverage      : {summary['coverage_pct']:.2f}% ({len(covered_items)}/{total_catalog_items} items)")
    print(f"Summary saved -> {out_path}\n")

    return summary


def main() -> None:
    run_candidate_evaluation()


if __name__ == "__main__":
    main()
