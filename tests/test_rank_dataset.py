"""Pytest suite for Step 5 Ranking Training Dataset (data/processed/rank_train.parquet)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROCESSED_DIR = Path("data/processed")


@pytest.fixture(scope="module")
def rank_df() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "rank_train.parquet")


@pytest.fixture(scope="module")
def train_df() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "train.parquet")


@pytest.fixture(scope="module")
def val_df() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "val.parquet")


@pytest.fixture(scope="module")
def fs_users() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "fs_users.parquet")


def test_no_duplicate_user_item_pairs(rank_df: pd.DataFrame) -> None:
    """Each (user_id, item_id) pair must appear at most once in rank_train.parquet."""
    dups = rank_df.duplicated(subset=["user_id", "item_id"]).sum()
    assert dups == 0, f"Found {dups} duplicate (user_id, item_id) rows"


def test_labels_binary_and_ratio_approx_1_to_4(rank_df: pd.DataFrame) -> None:
    """Labels must be strictly {0, 1} with approximately 4 negatives per positive."""
    assert set(rank_df["label"].unique()) == {0, 1}
    n_pos = int((rank_df["label"] == 1).sum())
    n_neg = int((rank_df["label"] == 0).sum())
    assert n_pos > 0 and n_neg > 0
    ratio = n_neg / n_pos
    assert 3.8 <= ratio <= 4.2, f"Expected ~1:4 ratio, got 1:{ratio:.2f}"


def test_no_negative_in_val_positives(rank_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
    """No negative (label=0) pair may appear among val cart/purchase positives."""
    val_pos_pairs = set(
        zip(
            val_df.loc[val_df["event"].isin(["cart", "purchase"]), "user_id"].astype(str),
            val_df.loc[val_df["event"].isin(["cart", "purchase"]), "item_id"].astype(str),
        )
    )
    neg_df = rank_df[rank_df["label"] == 0]
    neg_pairs = set(zip(neg_df["user_id"].astype(str), neg_df["item_id"].astype(str)))
    overlap = neg_pairs & val_pos_pairs
    assert len(overlap) == 0, f"Negative pairs leaked from val positives: {list(overlap)[:5]}"


def test_no_negative_interacted_in_train(rank_df: pd.DataFrame, train_df: pd.DataFrame) -> None:
    """No negative item may have been interacted with (view/cart/purchase) by that user in train."""
    train_pairs = set(zip(train_df["user_id"].astype(str), train_df["item_id"].astype(str)))
    neg_df = rank_df[rank_df["label"] == 0]
    neg_pairs = set(zip(neg_df["user_id"].astype(str), neg_df["item_id"].astype(str)))
    overlap = neg_pairs & train_pairs
    assert len(overlap) == 0, f"Negative pairs were interacted with in train: {list(overlap)[:5]}"


def test_no_nan_or_inf_in_numeric_features(rank_df: pd.DataFrame) -> None:
    """Zero NaNs across all columns and zero infs across all numeric features."""
    assert int(rank_df.isna().sum().sum()) == 0
    num_cols = rank_df.select_dtypes(include=[np.number]).columns
    assert int(np.isinf(rank_df[num_cols].to_numpy(dtype=float)).sum()) == 0


def test_val_only_positives_and_train_only_feature_timestamps(
    rank_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    fs_users: pd.DataFrame,
) -> None:
    """Confirm positives come strictly from val (not test) and features come strictly from train."""
    val_pos_pairs = set(
        zip(
            val_df.loc[val_df["event"].isin(["cart", "purchase"]), "user_id"].astype(str),
            val_df.loc[val_df["event"].isin(["cart", "purchase"]), "item_id"].astype(str),
        )
    )
    train_purchased_pairs = set(
        zip(
            train_df.loc[train_df["event"] == "purchase", "user_id"].astype(str),
            train_df.loc[train_df["event"] == "purchase", "item_id"].astype(str),
        )
    )
    expected_pos_pairs = val_pos_pairs - train_purchased_pairs

    pos_df = rank_df[rank_df["label"] == 1]
    actual_pos_pairs = set(zip(pos_df["user_id"].astype(str), pos_df["item_id"].astype(str)))
    assert actual_pos_pairs == expected_pos_pairs

    # Feature timestamps strictly <= max(train.ts)
    max_train_ts = pd.to_datetime(train_df["ts"]).max()
    assert pd.to_datetime(fs_users["u_last_ts"]).max() <= max_train_ts
