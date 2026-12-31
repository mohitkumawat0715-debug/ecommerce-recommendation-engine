"""Step 6: Train LightGBM LambdaMART Ranker and Compare Against Baselines.

Workflow (strictly no test.parquet access):
  1. Load data/processed/rank_train.parquet.
  2. Assign graded relevance: purchase=2, cart=1, negative=0.
  3. Encode categorical columns to integer codes and save mappings (unknown -> -1).
  4. Split BY USER (80% train users, 20% held-out validation users, seed=42).
  5. Train LightGBM LambdaMART (objective='lambdarank', metric='ndcg') with early stopping.
  6. Compare 3 rankings on held-out validation users:
       A) Popularity only (i_score descending)
       B) Candidate score only (cand_cooc_score + cand_ann_score descending)
       C) LightGBM LambdaMART score descending
     Metrics: NDCG@5, NDCG@10 (graded), Precision@5, Precision@10, MAP (binary).
  7. Retrain final production model on 100% of rank_train.parquet using best_iteration
     and save lgb_ranker.txt, feature list, category mappings, and ranker_summary.json.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from src.ranking.predict import prepare_feature_matrix

EXCLUDED_COLS = {
    "user_id",
    "item_id",
    "label",
    "relevance",
    "positive_type",
    "negative_type",
}


def _load_config(config_path: Path = Path("config.yaml")) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _dcg_at_k(relevances: np.ndarray, k: int) -> float:
    rel = relevances[:k]
    if len(rel) == 0:
        return 0.0
    discounts = np.log2(np.arange(2, len(rel) + 2))
    return float(np.sum((np.power(2.0, rel) - 1.0) / discounts))


def _ndcg_at_k(relevances: np.ndarray, k: int) -> float:
    dcg = _dcg_at_k(relevances, k)
    ideal = _dcg_at_k(np.sort(relevances)[::-1], k)
    return float(dcg / ideal) if ideal > 0.0 else 0.0


def _precision_at_k(labels: np.ndarray, k: int) -> float:
    top_k = labels[:k]
    return float(np.sum(top_k > 0) / k) if k > 0 else 0.0


def _average_precision(labels: np.ndarray) -> float:
    total_pos = int(np.sum(labels > 0))
    if total_pos == 0:
        return 0.0
    hits = 0
    prec_sum = 0.0
    for idx, y in enumerate(labels, start=1):
        if y > 0:
            hits += 1
            prec_sum += hits / idx
    return float(prec_sum / total_pos)


def evaluate_ranking_predictions(
    df: pd.DataFrame, score_col: str
) -> Dict[str, float]:
    """Compute per-user NDCG@5, NDCG@10, Precision@5, Precision@10, MAP then average."""
    ndcg5_list: List[float] = []
    ndcg10_list: List[float] = []
    p5_list: List[float] = []
    p10_list: List[float] = []
    map_list: List[float] = []

    for _, grp in df.groupby("user_id", sort=False):
        if int((grp["label"] > 0).sum()) == 0:
            continue
        ordered = grp.sort_values([score_col, "item_id"], ascending=[False, True])
        rels = ordered["relevance"].to_numpy(dtype=float)
        labs = ordered["label"].to_numpy(dtype=int)

        ndcg5_list.append(_ndcg_at_k(rels, 5))
        ndcg10_list.append(_ndcg_at_k(rels, 10))
        p5_list.append(_precision_at_k(labs, 5))
        p10_list.append(_precision_at_k(labs, 10))
        map_list.append(_average_precision(labs))

    return {
        "ndcg_at_5": round(float(np.mean(ndcg5_list)), 4),
        "ndcg_at_10": round(float(np.mean(ndcg10_list)), 4),
        "precision_at_5": round(float(np.mean(p5_list)), 4),
        "precision_at_10": round(float(np.mean(p10_list)), 4),
        "map": round(float(np.mean(map_list)), 4),
        "evaluated_users": int(len(ndcg5_list)),
    }


def _build_category_mappings(
    df: pd.DataFrame, cat_cols: List[str]
) -> Dict[str, Dict[str, int]]:
    """Build deterministic string -> integer code mappings for categorical columns."""
    mappings: Dict[str, Dict[str, int]] = {}
    for col in cat_cols:
        uniques = sorted(df[col].dropna().astype(str).unique().tolist())
        mappings[col] = {val: idx for idx, val in enumerate(uniques)}
    return mappings


def train_ranker(config_path: Path = Path("config.yaml")) -> Dict[str, Any]:
    """Train LambdaMART ranker, run baseline comparison, and save production artifacts."""
    cfg = _load_config(config_path)
    paths = cfg["paths"]
    m_cfg = cfg["ranking_model"]

    seed = int(m_cfg["seed"])
    val_frac = float(m_cfg["val_user_fraction"])
    cat_cols: List[str] = list(m_cfg["categorical_features"])
    rel_map = m_cfg["relevance_grades"]

    # 1. Load Step 5 ranking training dataset (NEVER touch test.parquet)
    df = pd.read_parquet(paths["rank_train"])

    # 2. Graded relevance: purchase=2, cart=1, negative=0
    df["relevance"] = np.where(
        df["positive_type"] == "purchase",
        int(rel_map["purchase"]),
        np.where(
            df["positive_type"] == "cart",
            int(rel_map["cart"]),
            int(rel_map["negative"]),
        ),
    ).astype(int)

    # 3. Feature list & category mappings
    feature_cols = [c for c in df.columns if c not in EXCLUDED_COLS]
    cat_mappings = _build_category_mappings(df, cat_cols)

    # 4. Split BY USER (80% train users, 20% held-out validation users, seed=42)
    unique_users = sorted(df["user_id"].astype(str).unique().tolist())
    rng = np.random.default_rng(seed)
    shuffled_users = list(unique_users)
    rng.shuffle(shuffled_users)

    n_val_users = max(1, int(round(len(shuffled_users) * val_frac)))
    val_users = set(shuffled_users[:n_val_users])
    train_users = set(shuffled_users[n_val_users:])
    assert len(train_users & val_users) == 0, "User overlap between train and val!"

    tr_df = (
        df[df["user_id"].isin(train_users)]
        .sort_values(["user_id", "item_id"])
        .reset_index(drop=True)
    )
    va_df = (
        df[df["user_id"].isin(val_users)]
        .sort_values(["user_id", "item_id"])
        .reset_index(drop=True)
    )

    X_tr = prepare_feature_matrix(tr_df, feature_cols, cat_mappings)
    y_tr = tr_df["relevance"].to_numpy(dtype=int)
    g_tr = tr_df.groupby("user_id", sort=False).size().tolist()

    X_va = prepare_feature_matrix(va_df, feature_cols, cat_mappings)
    y_va = va_df["relevance"].to_numpy(dtype=int)
    g_va = va_df.groupby("user_id", sort=False).size().tolist()

    lgb_params = {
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

    train_ds = lgb.Dataset(X_tr, label=y_tr, group=g_tr, categorical_feature=cat_cols)
    val_ds = lgb.Dataset(
        X_va, label=y_va, group=g_va, categorical_feature=cat_cols, reference=train_ds
    )

    # 5. Train validation model with early stopping
    val_model = lgb.train(
        params=lgb_params,
        train_set=train_ds,
        num_boost_round=int(m_cfg["num_boost_round"]),
        valid_sets=[val_ds],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(int(m_cfg["early_stopping_rounds"]), verbose=False)],
    )
    best_iter = max(1, int(val_model.best_iteration))

    # 6. Baseline comparison on held-out validation users (A vs B vs C)
    eval_df = va_df[["user_id", "item_id", "label", "relevance"]].copy()
    eval_df["score_popularity"] = va_df["i_score"].to_numpy(dtype=float)
    eval_df["score_candidate"] = (
        va_df["cand_cooc_score"].to_numpy(dtype=float)
        + va_df["cand_ann_score"].to_numpy(dtype=float)
    )
    eval_df["score_lgbm"] = val_model.predict(X_va, num_iteration=best_iter)

    metrics_pop = evaluate_ranking_predictions(eval_df, "score_popularity")
    metrics_cand = evaluate_ranking_predictions(eval_df, "score_candidate")
    metrics_lgbm = evaluate_ranking_predictions(eval_df, "score_lgbm")

    # 7. Retrain final production model on 100% of rank_train.parquet for best_iter rounds
    full_df = df.sort_values(["user_id", "item_id"]).reset_index(drop=True)
    X_full = prepare_feature_matrix(full_df, feature_cols, cat_mappings)
    y_full = full_df["relevance"].to_numpy(dtype=int)
    g_full = full_df.groupby("user_id", sort=False).size().tolist()

    full_ds = lgb.Dataset(X_full, label=y_full, group=g_full, categorical_feature=cat_cols)
    final_model = lgb.train(
        params=lgb_params,
        train_set=full_ds,
        num_boost_round=best_iter,
    )

    # Save artifacts
    model_path = Path(paths["lgb_ranker"])
    feat_path = Path(paths["ranker_feature_list"])
    cat_path = Path(paths["ranker_category_mappings"])
    summary_path = Path(paths["ranker_summary"])

    model_path.parent.mkdir(parents=True, exist_ok=True)
    final_model.save_model(str(model_path))

    with feat_path.open("w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)
    with cat_path.open("w", encoding="utf-8") as f:
        json.dump(cat_mappings, f, indent=2)

    # Top 15 features by gain importance
    gains = final_model.feature_importance(importance_type="gain")
    feat_imp = sorted(
        zip(feature_cols, [float(g) for g in gains]),
        key=lambda x: (-x[1], x[0]),
    )
    top_15_features = [
        {"feature": name, "gain": round(val, 4)} for name, val in feat_imp[:15]
    ]

    beats_both_ndcg10 = (
        metrics_lgbm["ndcg_at_10"] > metrics_pop["ndcg_at_10"]
        and metrics_lgbm["ndcg_at_10"] > metrics_cand["ndcg_at_10"]
    )
    beats_both_ndcg5 = (
        metrics_lgbm["ndcg_at_5"] > metrics_pop["ndcg_at_5"]
        and metrics_lgbm["ndcg_at_5"] > metrics_cand["ndcg_at_5"]
    )

    summary = {
        "lightgbm_version": lgb.__version__,
        "train_users": int(len(train_users)),
        "val_users": int(len(val_users)),
        "train_rows": int(len(tr_df)),
        "val_rows": int(len(va_df)),
        "total_rows_final_model": int(len(full_df)),
        "feature_count": int(len(feature_cols)),
        "best_iteration": best_iter,
        "validation_metrics": {
            "popularity_only": metrics_pop,
            "candidate_score_only": metrics_cand,
            "lightgbm_lambdamart": metrics_lgbm,
        },
        "beats_both_baselines_ndcg5": bool(beats_both_ndcg5),
        "beats_both_baselines_ndcg10": bool(beats_both_ndcg10),
        "top_15_features_by_gain": top_15_features,
    }

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== LIGHTGBM LAMBDAMART TRAINING SUMMARY ===")
    print(f"LightGBM version : {lgb.__version__}")
    print(f"User split       : train={len(train_users)} users ({len(tr_df)} rows), val={len(val_users)} users ({len(va_df)} rows)")
    print(f"Best iteration   : {best_iter}")
    print("\nHeld-Out User Validation Comparison (A vs B vs C):")
    for label, m in [
        ("A) Popularity only ", metrics_pop),
        ("B) Candidate score ", metrics_cand),
        ("C) LightGBM Ranker ", metrics_lgbm),
    ]:
        print(
            f"  {label} | NDCG@5={m['ndcg_at_5']:.4f} | NDCG@10={m['ndcg_at_10']:.4f} "
            f"| P@5={m['precision_at_5']:.4f} | P@10={m['precision_at_10']:.4f} | MAP={m['map']:.4f}"
        )
    print(f"\nSaved model -> {model_path}")
    print(f"Saved summary -> {summary_path}\n")

    return summary


def main() -> None:
    train_ranker()


if __name__ == "__main__":
    main()
