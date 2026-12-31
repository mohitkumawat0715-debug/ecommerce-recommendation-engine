"""Pytest suite for Step 6 LightGBM LambdaMART Ranker and inference helper."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ranking.predict import load_ranker_artifacts, predict_scores
from src.ranking.scoring import compute_blended_scores, rank_normalize

PROCESSED_DIR = Path("data/processed")


def test_model_file_and_feature_list_exist_and_load() -> None:
    """Saved model, feature list, and category mappings must exist and load cleanly."""
    assert (PROCESSED_DIR / "lgb_ranker.txt").exists()
    assert (PROCESSED_DIR / "ranker_feature_list.json").exists()
    assert (PROCESSED_DIR / "ranker_category_mappings.json").exists()

    booster, feature_list, cat_mappings = load_ranker_artifacts()
    assert booster.num_trees() > 0
    assert len(feature_list) == 38
    assert len(cat_mappings) == 3
    assert "brand" not in feature_list and "u_top_brand" not in feature_list


def test_blend_score_rank_normalizes_correctly() -> None:
    """rank_normalize must map scores to [0, 1] and compute_blended_scores must combine them."""
    norm = rank_normalize(np.array([10.0, 50.0, 30.0]))
    assert np.allclose(norm, [0.0, 1.0, 0.5])

    # Single element maps to 1.0; ties get average rank 0.5
    assert np.allclose(rank_normalize(np.array([42.0])), [1.0])
    assert np.allclose(rank_normalize(np.array([5.0, 5.0, 5.0])), [0.5, 0.5, 0.5])

    blended = compute_blended_scores(
        lgb_scores=np.array([1.0, 3.0, 2.0]),       # rank_norm -> [0.0, 1.0, 0.5]
        cand_scores=np.array([100.0, 20.0, 50.0]),  # rank_norm -> [1.0, 0.0, 0.5]
        pop_scores=np.array([5.0, 15.0, 10.0]),     # rank_norm -> [0.0, 1.0, 0.5]
        w_lgb=0.5,
        w_cand=0.3,
        w_pop=0.2,
    )
    # Expected: [0.3, 0.7, 0.5]
    assert np.allclose(blended, [0.3, 0.7, 0.5])
    assert (blended >= 0.0).all() and (blended <= 1.0).all()


def test_predict_scores_returns_one_score_per_row_no_nan() -> None:
    """predict_scores must return 1 finite float per input row."""
    df = pd.read_parquet(PROCESSED_DIR / "rank_train.parquet").head(25)
    scores = predict_scores(df)
    assert isinstance(scores, np.ndarray)
    assert len(scores) == len(df)
    assert not np.isnan(scores).any()
    assert not np.isinf(scores).any()


def test_unknown_category_and_missing_column_do_not_crash() -> None:
    """Inference must map unseen categories to -1 and fill missing columns safely."""
    df = pd.read_parquet(PROCESSED_DIR / "rank_train.parquet").head(5).copy()
    df["category"] = "BrandNewUnseenCategory"
    df["brand"] = "UnknownBrandXYZ"
    df["u_top_category"] = "AlienCategory"
    df = df.drop(columns=["price_gap_to_aov"])

    scores = predict_scores(df)
    assert len(scores) == 5
    assert not np.isnan(scores).any()
    assert not np.isinf(scores).any()


def test_feature_list_excludes_identifiers_and_targets() -> None:
    """Feature list must never include user_id, item_id, label, relevance, or type tags."""
    with (PROCESSED_DIR / "ranker_feature_list.json").open("r", encoding="utf-8") as f:
        feature_list = json.load(f)

    forbidden = {"user_id", "item_id", "label", "relevance", "positive_type", "negative_type"}
    overlap = set(feature_list) & forbidden
    assert len(overlap) == 0, f"Forbidden columns leaked into feature list: {overlap}"
