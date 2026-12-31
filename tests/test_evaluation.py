"""Pytest suite for Step 9 Offline Test Evaluation & A/B Exploration Simulator."""

import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.ab_simulator import simulate_single_seed
from src.evaluation.evaluate_test import (
    build_test_ground_truth,
    compute_hit_rate_at_k,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
)

PROCESSED_DIR = Path("data/processed")


def test_metrics_on_handmade_example() -> None:
    """Verify Recall@K, Precision@K, HitRate@K, and binary/graded NDCG@K against exact math."""
    recommended = ["a", "b", "c", "d", "e"]
    gt_items = {"b", "d"}  # hits at ranks 2 and 4

    assert compute_recall_at_k(recommended, gt_items, k=3) == 0.5
    assert compute_recall_at_k(recommended, gt_items, k=5) == 1.0
    assert compute_precision_at_k(recommended, gt_items, k=4) == 0.5
    assert compute_hit_rate_at_k(recommended, gt_items, k=1) == 0.0
    assert compute_hit_rate_at_k(recommended, gt_items, k=2) == 1.0

    # Binary NDCG@4: hits at rank 2 (1/log2(3)) and rank 4 (1/log2(5)); ideal at ranks 1, 2
    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(5))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    actual_ndcg = compute_ndcg_at_k(recommended, {"b": 1.0, "d": 1.0}, k=4)
    assert math.isclose(actual_ndcg, expected_dcg / expected_idcg, rel_tol=1e-9)

    # Graded NDCG@4: b has rel=1 (gain=1) at rank 2, d has rel=2 (gain=3) at rank 4
    exp_g_dcg = (1.0 / math.log2(3)) + (3.0 / math.log2(5))
    exp_g_idcg = (3.0 / math.log2(2)) + (1.0 / math.log2(3))
    actual_g_ndcg = compute_ndcg_at_k(recommended, {"b": 1.0, "d": 2.0}, k=4)
    assert math.isclose(actual_g_ndcg, exp_g_dcg / exp_g_idcg, rel_tol=1e-9)


def test_ground_truth_excludes_train_and_val_purchased_pairs() -> None:
    """Test ground truth must exclude any (user_id, item_id) purchased in train OR val."""
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    primary_gt, secondary_gt, prior_purchased = build_test_ground_truth(
        train_df, val_df, test_df
    )
    assert len(primary_gt) > 0 and len(secondary_gt) > 0

    for uid, items_dict in primary_gt.items():
        prior = prior_purchased.get(uid, set())
        assert len(set(items_dict.keys()) & prior) == 0

    for uid, items_dict in secondary_gt.items():
        prior = prior_purchased.get(uid, set())
        assert len(set(items_dict.keys()) & prior) == 0


def test_ab_simulator_reproducible_with_same_seed() -> None:
    """Running simulate_single_seed twice with identical seed must produce identical outputs."""
    r1 = simulate_single_seed(epsilon=0.1, seed=42, n_users=50, n_rounds=100)
    r2 = simulate_single_seed(epsilon=0.1, seed=42, n_users=50, n_rounds=100)
    assert r1["final_ctr"] == r2["final_ctr"]
    assert r1["total_clicks"] == r2["total_clicks"]
    assert np.array_equal(r1["cum_ctr_curve"], r2["cum_ctr_curve"])


def test_ab_simulator_ctr_values_between_0_and_1() -> None:
    """Simulated cumulative CTR values must always stay strictly within [0.0, 1.0]."""
    for eps in [0.0, 0.05, 0.1, 0.2]:
        res = simulate_single_seed(epsilon=eps, seed=7, n_users=50, n_rounds=100)
        assert 0.0 <= res["final_ctr"] <= 1.0
        assert (res["cum_ctr_curve"] >= 0.0).all()
        assert (res["cum_ctr_curve"] <= 1.0).all()
