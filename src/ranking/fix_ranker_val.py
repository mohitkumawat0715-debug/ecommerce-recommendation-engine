"""Step 9.1: Ranker Fix & Model Selection using FULL-CATALOG VALIDATION ONLY.

STRICT RULE:
  test.parquet is NEVER read or touched in this script. All model selection,
  feature selection, regularization, diversity, and blend decisions are made
  strictly on the 20% held-out users (46 users, seed=42) from rank_train.parquet
  evaluated on FULL-CATALOG ranking (top 200 candidates -> top 20).

Variants compared on identical 46 held-out users & full-catalog protocol:
  - Popularity baseline (global i_score order, excluding train purchased)
  - Candidate score baseline (Step 4 generator top-200 sorted by source_score)
  - V0: Current Step 6 model config (all 40 features, diversity ON)
  - V1: Current Step 6 model config, diversity OFF
  - V2: Drop brand + u_top_brand categoricals (keep brand_match), diversity OFF
  - V3: V2 + stronger regularization (num_leaves=15, min_data_in_leaf=40,
        lambda_l2=5.0, feature_fraction=0.8), diversity OFF
  - V4: Blend 0.6 * rank_norm(V3 lgb) + 0.4 * rank_norm(candidate_source_score)
  - V5: Blend 0.5 * rank_norm(V3 lgb) + 0.3 * rank_norm(candidate_source_score)
        + 0.2 * rank_norm(i_score)

After selecting the winner strictly by held-out full-catalog NDCG@10, retrains
the selected model configuration on 100% of rank_train.parquet and persists
updated model artifacts + data/processed/ranker_fix_summary.json.
"""

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from src.candidates.generator import score_user_candidates
from src.evaluation.evaluate_test import (
    compute_hit_rate_at_k,
    compute_ndcg_at_k,
    compute_recall_at_k,
)
from src.postprocess.postprocess import apply_postprocess
from src.ranking.features import build_features
from src.ranking.predict import prepare_feature_matrix
from src.ranking.scoring import compute_blended_scores
from src.ranking.train_ranker import EXCLUDED_COLS, _build_category_mappings

CONFIG_PATH = Path("config.yaml")


def _load_config(config_path: Path = CONFIG_PATH) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _train_lgb_variant(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    cat_mappings: Dict[str, Dict[str, int]],
    params: Dict[str, Any],
    num_boost_round: int,
    early_stopping_rounds: int,
) -> Tuple[lgb.Booster, int]:
    """Train a LightGBM LambdaMART variant on 80% users with early stopping on 20% users."""
    X_tr = prepare_feature_matrix(tr_df, feature_cols, cat_mappings)
    y_tr = tr_df["relevance"].to_numpy(dtype=int)
    g_tr = tr_df.groupby("user_id", sort=False).size().tolist()

    X_va = prepare_feature_matrix(va_df, feature_cols, cat_mappings)
    y_va = va_df["relevance"].to_numpy(dtype=int)
    g_va = va_df.groupby("user_id", sort=False).size().tolist()

    train_ds = lgb.Dataset(X_tr, label=y_tr, group=g_tr, categorical_feature=cat_cols)
    val_ds = lgb.Dataset(
        X_va, label=y_va, group=g_va, categorical_feature=cat_cols, reference=train_ds
    )

    model = lgb.train(
        params=params,
        train_set=train_ds,
        num_boost_round=num_boost_round,
        valid_sets=[val_ds],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    best_iter = max(1, int(model.best_iteration))
    return model, best_iter


def _eval_full_catalog_val(
    user_recs: Dict[str, List[str]],
    val_gt: Dict[str, Dict[str, float]],
) -> Dict[str, float]:
    """Compute full-catalog NDCG@10 (graded), Recall@10, HitRate@10 on held-out val users."""
    ndcg10_l, rec10_l, hr10_l = [], [], []
    for uid in sorted(val_gt.keys()):
        gt_rel = val_gt[uid]
        if not gt_rel:
            continue
        gt_items = set(gt_rel.keys())
        recs = user_recs.get(uid, [])
        ndcg10_l.append(compute_ndcg_at_k(recs, gt_rel, 10))
        rec10_l.append(compute_recall_at_k(recs, gt_items, 10))
        hr10_l.append(compute_hit_rate_at_k(recs, gt_items, 10))

    return {
        "evaluated_users": int(len(ndcg10_l)),
        "ndcg_at_10": round(float(np.mean(ndcg10_l)), 4),
        "recall_at_10": round(float(np.mean(rec10_l)), 4),
        "hit_rate_at_10": round(float(np.mean(hr10_l)), 4),
    }


def run_validation_fix(config_path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Run full-catalog held-out validation across V0-V5, select winner, and retrain on 100%."""
    cfg = _load_config(config_path)
    paths = cfg["paths"]
    m_cfg = cfg["ranking_model"]
    div_cfg = cfg["diversity"]
    price_thresholds = cfg["feature_store"]["price_buckets"]
    candidate_k = int(cfg["candidate_k"])
    seed = int(m_cfg["seed"])

    # STRICT RULE: Load ONLY train/val artifacts (NEVER test.parquet)
    df = pd.read_parquet(paths["rank_train"])
    items_df = pd.read_parquet(paths["processed_items"])
    fs_users = pd.read_parquet(paths["fs_users"])
    fs_items = pd.read_parquet(paths["fs_items"])
    fs_ui = pd.read_parquet(
        paths["fs_user_item"], columns=["user_id", "item_id", "ui_has_purchased"]
    )

    rel_map = m_cfg["relevance_grades"]
    df["relevance"] = np.where(
        df["positive_type"] == "purchase",
        int(rel_map["purchase"]),
        np.where(
            df["positive_type"] == "cart",
            int(rel_map["cart"]),
            int(rel_map["negative"]),
        ),
    ).astype(int)

    # Exact same 80/20 user split as Step 6 (seed=42)
    unique_users = sorted(df["user_id"].astype(str).unique().tolist())
    rng = np.random.default_rng(seed)
    shuffled_users = list(unique_users)
    rng.shuffle(shuffled_users)
    n_val_users = max(1, int(round(len(shuffled_users) * float(m_cfg["val_user_fraction"]))))
    val_users = sorted(shuffled_users[:n_val_users])
    val_user_set = set(val_users)
    train_user_set = set(shuffled_users[n_val_users:])

    tr_df = (
        df[df["user_id"].isin(train_user_set)]
        .sort_values(["user_id", "item_id"])
        .reset_index(drop=True)
    )
    va_df = (
        df[df["user_id"].isin(val_user_set)]
        .sort_values(["user_id", "item_id"])
        .reset_index(drop=True)
    )

    # Build held-out user ground truth from their val positives (already excludes train purchases)
    val_gt: Dict[str, Dict[str, float]] = defaultdict(dict)
    pos_va = va_df[va_df["label"] == 1]
    for row in pos_va.itertuples(index=False):
        val_gt[str(row.user_id)][str(row.item_id)] = float(row.relevance)

    # Fast lookups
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
    i_score_map = dict(zip(fs_items["item_id"].astype(str), fs_items["i_score"].astype(float)))
    max_i_score = float(fs_items["i_score"].max()) if len(fs_items) > 0 else 1.0
    item_norm_pop = {k: (v / max_i_score if max_i_score > 0 else 0.0) for k, v in i_score_map.items()}
    global_pop_order = (
        fs_items.sort_values(["i_score", "item_id"], ascending=[False, True])["item_id"]
        .astype(str)
        .tolist()
    )

    train_purchased: Dict[str, Set[str]] = defaultdict(set)
    train_interacted: Dict[str, Set[str]] = defaultdict(set)
    for r in fs_ui.itertuples(index=False):
        uid, iid = str(r.user_id), str(r.item_id)
        train_interacted[uid].add(iid)
        if bool(r.ui_has_purchased):
            train_purchased[uid].add(iid)

    # Precompute candidates (top 200) and shared feature DataFrames for the 46 held-out users
    val_user_cands: Dict[str, List[Dict[str, Any]]] = {}
    val_user_feats: Dict[str, pd.DataFrame] = {}
    for uid in val_users:
        top_cands, cand_lookup = score_user_candidates(
            user_id=uid, top_k=candidate_k, config_path=config_path
        )
        cand_ids = [c["item_id"] for c in top_cands]
        feat_df = build_features(
            user_id=uid,
            item_ids=cand_ids,
            cand_lookup=cand_lookup,
            fs_users=fs_users,
            fs_items=fs_items,
            item_norm_pop=item_norm_pop,
            price_thresholds=price_thresholds,
        )
        val_user_cands[uid] = top_cands
        val_user_feats[uid] = feat_df

    # Base LGB params (Step 6)
    base_params = {
        "objective": str(m_cfg["objective"]),
        "metric": str(m_cfg["metric"]),
        "ndcg_eval_at": list(m_cfg["ndcg_eval_at"]),
        "learning_rate": float(m_cfg["learning_rate"]),
        "num_leaves": int(m_cfg["num_leaves"]),
        "min_data_in_leaf": int(m_cfg["min_data_in_leaf"]),
        "feature_fraction": float(m_cfg["feature_fraction"]),
        "bagging_fraction": float(m_cfg["bagging_fraction"]),
        "bagging_freq": int(m_cfg["bagging_freq"]),
        "lambda_l2": float(m_cfg["lambda_l2"]),
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    reg_params = dict(base_params)
    reg_params.update(
        {
            "num_leaves": 15,
            "min_data_in_leaf": 40,
            "lambda_l2": 5.0,
            "feature_fraction": 0.8,
        }
    )

    all_features = [c for c in df.columns if c not in EXCLUDED_COLS]
    all_cats = list(m_cfg["categorical_features"])
    all_cat_map = _build_category_mappings(df, all_cats)

    no_brand_features = [c for c in all_features if c not in {"brand", "u_top_brand"}]
    no_brand_cats = [c for c in all_cats if c not in {"brand", "u_top_brand"}]
    no_brand_cat_map = _build_category_mappings(df, no_brand_cats)

    # Train 3 underlying LightGBM models strictly on 80% users
    model_v0, iter_v0 = _train_lgb_variant(
        tr_df, va_df, all_features, all_cats, all_cat_map, base_params,
        int(m_cfg["num_boost_round"]), int(m_cfg["early_stopping_rounds"]),
    )
    model_v2, iter_v2 = _train_lgb_variant(
        tr_df, va_df, no_brand_features, no_brand_cats, no_brand_cat_map, base_params,
        int(m_cfg["num_boost_round"]), int(m_cfg["early_stopping_rounds"]),
    )
    model_v3, iter_v3 = _train_lgb_variant(
        tr_df, va_df, no_brand_features, no_brand_cats, no_brand_cat_map, reg_params,
        int(m_cfg["num_boost_round"]), int(m_cfg["early_stopping_rounds"]),
    )

    def _score_users(
        model: lgb.Booster,
        best_iter: int,
        feat_cols: List[str],
        cat_map: Dict[str, Dict[str, int]],
        use_diversity: bool,
        w_lgb: float = 1.0,
        w_cand: float = 0.0,
        w_pop: float = 0.0,
    ) -> Dict[str, List[str]]:
        out_recs: Dict[str, List[str]] = {}
        for uid in val_users:
            cands = val_user_cands[uid]
            fdf = val_user_feats[uid]
            X = prepare_feature_matrix(fdf, feat_cols, cat_map)
            lgb_scores = model.predict(X, num_iteration=best_iter)
            cand_scores = np.array([float(c["source_score"]) for c in cands], dtype=float)
            pop_scores = np.array([float(i_score_map.get(c["item_id"], 0.0)) for c in cands], dtype=float)
            final_scores = compute_blended_scores(
                lgb_scores, cand_scores, pop_scores, w_lgb=w_lgb, w_cand=w_cand, w_pop=w_pop
            )

            ranked = []
            for cand, sc in zip(cands, final_scores):
                iid = str(cand["item_id"])
                meta = items_by_id[iid]
                ranked.append(
                    {
                        "item_id": iid,
                        "category": meta["category"],
                        "brand": meta["brand"],
                        "price": meta["price"],
                        "score": float(sc),
                        "reason": str(cand["reason"]),
                        "sources": list(cand["sources"]),
                    }
                )
            ranked.sort(key=lambda r: (-r["score"], r["item_id"]))

            if use_diversity:
                final_items, _ = apply_postprocess(
                    ranked_items=ranked,
                    k=20,
                    purchased_items=train_purchased.get(uid, set()),
                    interacted_items=train_interacted.get(uid, set()),
                    popular_pool=[],
                    explore=0.0,
                    seed=42,
                    max_per_category_ref=int(div_cfg["max_items_per_category"]),
                    max_per_brand_ref=int(div_cfg["max_items_per_brand"]),
                    reference_k=int(div_cfg["reference_k"]),
                )
                out_recs[uid] = [it["item_id"] for it in final_items]
            else:
                excl = train_purchased.get(uid, set())
                out_recs[uid] = [r["item_id"] for r in ranked if r["item_id"] not in excl][:20]
        return out_recs

    # Baselines on identical 46 held-out users
    recs_pop = {
        uid: [iid for iid in global_pop_order if iid not in train_purchased.get(uid, set())][:20]
        for uid in val_users
    }
    recs_cand = {uid: [c["item_id"] for c in val_user_cands[uid]][:20] for uid in val_users}

    # Variants V0 to V5
    recs_v0 = _score_users(model_v0, iter_v0, all_features, all_cat_map, use_diversity=True)
    recs_v1 = _score_users(model_v0, iter_v0, all_features, all_cat_map, use_diversity=False)
    recs_v2 = _score_users(model_v2, iter_v2, no_brand_features, no_brand_cat_map, use_diversity=False)
    recs_v3 = _score_users(model_v3, iter_v3, no_brand_features, no_brand_cat_map, use_diversity=False)
    recs_v4 = _score_users(
        model_v3, iter_v3, no_brand_features, no_brand_cat_map,
        use_diversity=False, w_lgb=0.6, w_cand=0.4, w_pop=0.0,
    )
    recs_v5 = _score_users(
        model_v3, iter_v3, no_brand_features, no_brand_cat_map,
        use_diversity=False, w_lgb=0.5, w_cand=0.3, w_pop=0.2,
    )

    table = {
        "Popularity_baseline": _eval_full_catalog_val(recs_pop, val_gt),
        "Candidate_score_baseline": _eval_full_catalog_val(recs_cand, val_gt),
        "V0_current_div_on": _eval_full_catalog_val(recs_v0, val_gt),
        "V1_current_div_off": _eval_full_catalog_val(recs_v1, val_gt),
        "V2_no_brand_cats": _eval_full_catalog_val(recs_v2, val_gt),
        "V3_no_brand_strong_reg": _eval_full_catalog_val(recs_v3, val_gt),
        "V4_blend_lgb_cand_60_40": _eval_full_catalog_val(recs_v4, val_gt),
        "V5_blend_lgb_cand_pop_50_30_20": _eval_full_catalog_val(recs_v5, val_gt),
    }

    variant_specs = {
        "V0_current_div_on": (all_features, all_cats, all_cat_map, base_params, iter_v0, True, (1.0, 0.0, 0.0)),
        "V1_current_div_off": (all_features, all_cats, all_cat_map, base_params, iter_v0, False, (1.0, 0.0, 0.0)),
        "V2_no_brand_cats": (no_brand_features, no_brand_cats, no_brand_cat_map, base_params, iter_v2, False, (1.0, 0.0, 0.0)),
        "V3_no_brand_strong_reg": (no_brand_features, no_brand_cats, no_brand_cat_map, reg_params, iter_v3, False, (1.0, 0.0, 0.0)),
        "V4_blend_lgb_cand_60_40": (no_brand_features, no_brand_cats, no_brand_cat_map, reg_params, iter_v3, False, (0.6, 0.4, 0.0)),
        "V5_blend_lgb_cand_pop_50_30_20": (no_brand_features, no_brand_cats, no_brand_cat_map, reg_params, iter_v3, False, (0.5, 0.3, 0.2)),
    }

    # Select winning variant strictly by held-out full-catalog NDCG@10 (tie-break Recall@10)
    best_variant = max(
        variant_specs.keys(),
        key=lambda k: (table[k]["ndcg_at_10"], table[k]["recall_at_10"]),
    )
    sel_feats, sel_cats, sel_cat_map, sel_params, sel_iter, sel_div, sel_weights = variant_specs[
        best_variant
    ]

    # Retrain selected model on 100% of rank_train.parquet for sel_iter rounds
    full_df = df.sort_values(["user_id", "item_id"]).reset_index(drop=True)
    X_full = prepare_feature_matrix(full_df, sel_feats, sel_cat_map)
    y_full = full_df["relevance"].to_numpy(dtype=int)
    g_full = full_df.groupby("user_id", sort=False).size().tolist()

    full_ds = lgb.Dataset(X_full, label=y_full, group=g_full, categorical_feature=sel_cats)
    final_model = lgb.train(params=sel_params, train_set=full_ds, num_boost_round=sel_iter)

    # Persist updated production model, feature list, and category mappings
    final_model.save_model(str(paths["lgb_ranker"]))
    with Path(paths["ranker_feature_list"]).open("w", encoding="utf-8") as f:
        json.dump(sel_feats, f, indent=2)
    with Path(paths["ranker_category_mappings"]).open("w", encoding="utf-8") as f:
        json.dump(sel_cat_map, f, indent=2)

    pop_ndcg = table["Popularity_baseline"]["ndcg_at_10"]
    cand_ndcg = table["Candidate_score_baseline"]["ndcg_at_10"]
    win_ndcg = table[best_variant]["ndcg_at_10"]

    summary = {
        "protocol": (
            "Full-catalog held-out user validation (46 users from rank_train, seed=42; "
            "top-200 candidates -> top-20). Zero test.parquet usage."
        ),
        "best_iterations": {"V0_V1": iter_v0, "V2": iter_v2, "V3_V4_V5": iter_v3},
        "validation_table": table,
        "selected_variant": best_variant,
        "selected_config": {
            "feature_count": len(sel_feats),
            "categorical_features": sel_cats,
            "best_iteration": sel_iter,
            "use_diversity_caps": sel_div,
            "blend_weights": {
                "lgb": sel_weights[0],
                "candidate": sel_weights[1],
                "popularity": sel_weights[2],
            },
            "lgb_params": {
                "num_leaves": sel_params["num_leaves"],
                "min_data_in_leaf": sel_params["min_data_in_leaf"],
                "lambda_l2": sel_params["lambda_l2"],
                "feature_fraction": sel_params["feature_fraction"],
            },
        },
        "beats_popularity_on_val": bool(win_ndcg > pop_ndcg),
        "beats_candidate_on_val": bool(win_ndcg > cand_ndcg),
        "selection_reason": (
            f"Highest held-out full-catalog validation NDCG@10 ({win_ndcg:.4f}) among V0-V5 "
            f"(vs Popularity {pop_ndcg:.4f}, Candidate {cand_ndcg:.4f})."
        ),
    }

    out_path = Path("data/processed/ranker_fix_summary.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== STEP 9.1 FULL-CATALOG HELD-OUT VALIDATION (46 USERS, ZERO TEST ACCESS) ===")
    for name, m in table.items():
        print(
            f"  {name:32s} | NDCG@10={m['ndcg_at_10']:.4f} | Recall@10={m['recall_at_10']:.4f} "
            f"| HitRate@10={m['hit_rate_at_10']:.4f}"
        )
    print(f"\nSelected Variant: {best_variant}")
    print(f"Reason: {summary['selection_reason']}")
    print(f"Retrained on 100% rank_train ({len(full_df)} rows, {sel_iter} rounds) -> {paths['lgb_ranker']}")
    print(f"Saved summary -> {out_path}\n")
    return summary


def main() -> None:
    run_validation_fix()


if __name__ == "__main__":
    main()
