"""Step 10 (Part 6): Offline Batch Recommendation Cache Builder & Benchmark.

Precomputes top-20 recommendations (V5 system, explore=0) for all 500 known users
and saves data/processed/recommendation_cache.parquet with columns:
  user_id, item_id, rank, score, reason, generated_at

Also benchmarks cache lookup time for 100 users vs live API logic time.
Pattern: Nightly batch cache serves email/push/homepage pre-renders, while
the live FastAPI endpoint remains active for real-time session & filter queries.
"""

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Set

import pandas as pd
import yaml

from src.candidates.generator import score_user_candidates
from src.postprocess.postprocess import apply_postprocess
from src.ranking.features import build_features
from src.ranking.predict import predict_scores
from src.ranking.scoring import compute_blended_scores

CONFIG_PATH = Path("config.yaml")


def build_recommendation_cache(config_path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Precompute top-20 recommendations for all 500 users and benchmark lookup vs live."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    top_k = int(cfg["top_k"])
    candidate_k = int(cfg["candidate_k"])
    div_cfg = cfg["diversity"]
    blend_cfg = cfg["scoring"]["blend_weights"]
    price_thresholds = cfg["feature_store"]["price_buckets"]

    items_df = pd.read_parquet(paths["processed_items"])
    fs_users = pd.read_parquet(paths["fs_users"])
    fs_items = pd.read_parquet(paths["fs_items"])
    fs_ui = pd.read_parquet(
        paths["fs_user_item"], columns=["user_id", "item_id", "ui_has_purchased"]
    )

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
    max_i_score = float(fs_items["i_score"].max()) if len(fs_items) > 0 else 1.0
    item_norm_pop = {
        str(r.item_id): (float(r.i_score) / max_i_score if max_i_score > 0 else 0.0)
        for r in fs_items.itertuples(index=False)
    }

    purchased_by_user: Dict[str, Set[str]] = defaultdict(set)
    interacted_by_user: Dict[str, Set[str]] = defaultdict(set)
    for r in fs_ui.itertuples(index=False):
        uid, iid = str(r.user_id), str(r.item_id)
        interacted_by_user[uid].add(iid)
        if bool(r.ui_has_purchased):
            purchased_by_user[uid].add(iid)

    all_users = sorted(fs_users["user_id"].astype(str).tolist())
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    def _compute_for_user(uid: str) -> List[Dict[str, Any]]:
        top_cands, cand_lookup = score_user_candidates(uid, top_k=candidate_k, config_path=config_path)
        cand_ids = [c["item_id"] for c in top_cands]
        feat_df = build_features(
            uid, cand_ids, cand_lookup, fs_users, fs_items, item_norm_pop, price_thresholds
        )
        lgb_scores = predict_scores(feat_df, config_path=config_path)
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
        ranked = [
            {
                "item_id": str(c["item_id"]),
                "category": items_by_id[str(c["item_id"])]["category"],
                "brand": items_by_id[str(c["item_id"])]["brand"],
                "price": items_by_id[str(c["item_id"])]["price"],
                "score": float(sc),
                "reason": str(c["reason"]),
                "sources": list(c["sources"]),
            }
            for c, sc in zip(top_cands, scores)
        ]
        ranked.sort(key=lambda r: (-r["score"], r["item_id"]))
        final_items, _ = apply_postprocess(
            ranked_items=ranked,
            k=top_k,
            purchased_items=purchased_by_user.get(uid, set()),
            interacted_items=interacted_by_user.get(uid, set()),
            popular_pool=[],
            explore=0.0,
            seed=42,
            max_per_category_ref=int(div_cfg["max_items_per_category"]),
            max_per_brand_ref=int(div_cfg["max_items_per_brand"]),
            reference_k=int(div_cfg["reference_k"]),
            apply_diversity=bool(div_cfg.get("enabled", True)),
        )
        return final_items

    # Build full 500-user cache
    t_build_start = perf_counter()
    cache_rows = []
    for uid in all_users:
        recs = _compute_for_user(uid)
        for it in recs:
            cache_rows.append(
                {
                    "user_id": uid,
                    "item_id": it["item_id"],
                    "rank": int(it["rank"]),
                    "score": round(float(it["score"]), 4),
                    "reason": it["reason"],
                    "generated_at": generated_at,
                }
            )
    total_build_s = perf_counter() - t_build_start
    avg_build_ms = (total_build_s * 1000.0) / max(1, len(all_users))

    cache_df = pd.DataFrame(cache_rows)
    cache_path = Path("data/processed/recommendation_cache.parquet")
    cache_df.to_parquet(cache_path, index=False)

    # Benchmark 100-user cache lookup (in-memory dict loaded from Parquet) vs live API logic
    bench_users = all_users[:100]
    loaded_cache = pd.read_parquet(cache_path)
    cache_index = {
        uid: grp.to_dict(orient="records")
        for uid, grp in loaded_cache.groupby("user_id", sort=False)
    }

    t_cache_start = perf_counter()
    for uid in bench_users:
        _ = cache_index.get(uid, [])
    cache_100_ms = (perf_counter() - t_cache_start) * 1000.0

    t_live_start = perf_counter()
    for uid in bench_users:
        _ = _compute_for_user(uid)
    live_100_ms = (perf_counter() - t_live_start) * 1000.0

    summary = {
        "users_cached": int(len(all_users)),
        "total_rows": int(len(cache_df)),
        "total_build_time_s": round(total_build_s, 2),
        "avg_build_time_per_user_ms": round(avg_build_ms, 2),
        "benchmark_100_users": {
            "cache_lookup_total_ms": round(cache_100_ms, 3),
            "cache_lookup_avg_ms": round(cache_100_ms / 100.0, 4),
            "live_compute_total_ms": round(live_100_ms, 2),
            "live_compute_avg_ms": round(live_100_ms / 100.0, 2),
            "speedup_factor": round(live_100_ms / max(cache_100_ms, 1e-6), 1),
        },
        "cache_path": str(cache_path),
    }

    summary_path = Path("data/processed/cache_summary.json")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== BATCH CANDIDATE CACHE SUMMARY (500 USERS, TOP-20) ===")
    print(f"Total build time : {summary['total_build_time_s']:.2f}s ({summary['avg_build_time_per_user_ms']:.2f} ms/user)")
    print(f"100-user lookup  : cache={summary['benchmark_100_users']['cache_lookup_total_ms']:.3f} ms total "
          f"({summary['benchmark_100_users']['cache_lookup_avg_ms']:.4f} ms/user)")
    print(f"100-user live    : live={summary['benchmark_100_users']['live_compute_total_ms']:.2f} ms total "
          f"({summary['benchmark_100_users']['live_compute_avg_ms']:.2f} ms/user)")
    print(f"Speedup          : ~{summary['benchmark_100_users']['speedup_factor']}x faster via precomputed cache")
    print(f"Saved -> {cache_path} and {summary_path}\n")
    return summary


def main() -> None:
    build_recommendation_cache()


if __name__ == "__main__":
    main()
