"""Pytest suite for Step 3 Implicit Feedback & Feature Store tables."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROCESSED_DIR = Path("data/processed")
CONFIG_PATH = Path("config.yaml")


@pytest.fixture(scope="module")
def cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def train_df() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    df["ts"] = pd.to_datetime(df["ts"])
    return df


@pytest.fixture(scope="module")
def fs_users() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "fs_users.parquet")


@pytest.fixture(scope="module")
def fs_items() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "fs_items.parquet")


@pytest.fixture(scope="module")
def fs_user_item() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "fs_user_item.parquet")


def test_fs_users_row_count_and_uniqueness(fs_users: pd.DataFrame) -> None:
    """fs_users must have 500 rows with unique user_id."""
    assert len(fs_users) == 500
    assert fs_users["user_id"].is_unique


def test_fs_items_row_count_and_uniqueness(fs_items: pd.DataFrame) -> None:
    """fs_items must have all 300 catalog items with unique item_id."""
    assert len(fs_items) == 300
    assert fs_items["item_id"].is_unique


def test_no_negative_scores_and_valid_rates_and_no_nan_inf(
    fs_users: pd.DataFrame, fs_items: pd.DataFrame, fs_user_item: pd.DataFrame
) -> None:
    """Scores must be non-negative, rates in [0, 1], and numeric columns free of NaN/inf."""
    assert (fs_users["u_score"] >= 0).all()
    assert (fs_items["i_score"] >= 0).all()
    assert (fs_user_item["ui_score"] >= 0).all()

    for col in ["u_purchase_rate", "u_cart_rate"]:
        assert ((fs_users[col] >= 0.0) & (fs_users[col] <= 1.0)).all(), f"Out-of-range {col}"

    for col in ["i_conversion_rate", "i_cart_rate"]:
        assert ((fs_items[col] >= 0.0) & (fs_items[col] <= 1.0)).all(), f"Out-of-range {col}"

    for name, df in [("fs_users", fs_users), ("fs_items", fs_items), ("fs_user_item", fs_user_item)]:
        num_cols = df.select_dtypes(include=[np.number]).columns
        assert df[num_cols].isna().sum().sum() == 0, f"NaN found in {name} numeric columns"
        assert np.isinf(df[num_cols].to_numpy(dtype=float)).sum() == 0, f"inf found in {name} numeric columns"


def test_u_score_matches_manual_calculation(
    train_df: pd.DataFrame, fs_users: pd.DataFrame, cfg: dict
) -> None:
    """Verify u_score matches manual 1/3/5 implicit weight sum for a sample user."""
    weights = cfg["implicit_weights"]
    assert weights == {"view": 1, "cart": 3, "purchase": 5}

    sample_user = "user_231"
    user_events = train_df[train_df["user_id"] == sample_user]
    manual_score = (
        (user_events["event"] == "view").sum() * weights["view"]
        + (user_events["event"] == "cart").sum() * weights["cart"]
        + (user_events["event"] == "purchase").sum() * weights["purchase"]
    )
    stored_score = float(fs_users.loc[fs_users["user_id"] == sample_user, "u_score"].iloc[0])
    assert stored_score == float(manual_score)


def test_features_built_strictly_from_train_only(
    train_df: pd.DataFrame,
    fs_users: pd.DataFrame,
    fs_items: pd.DataFrame,
    fs_user_item: pd.DataFrame,
) -> None:
    """Confirm no val/test timestamps leaked into any feature table."""
    max_train_ts = train_df["ts"].max()
    assert pd.to_datetime(fs_users["u_last_ts"]).max() <= max_train_ts
    assert pd.to_datetime(fs_items["i_last_ts"].dropna()).max() <= max_train_ts
    assert pd.to_datetime(fs_user_item["ui_last_ts"]).max() <= max_train_ts
