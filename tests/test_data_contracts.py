"""Pytest suite for Step 2 data contracts and chronological split integrity."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.schemas import Event, Product

RAW_EVENTS_PATH = Path("data/raw/events.csv")
RAW_ITEMS_PATH = Path("data/raw/items.csv")
PROCESSED_DIR = Path("data/processed")


@pytest.fixture(scope="module")
def raw_events() -> pd.DataFrame:
    assert RAW_EVENTS_PATH.exists(), f"Missing {RAW_EVENTS_PATH}"
    return pd.read_csv(RAW_EVENTS_PATH)


@pytest.fixture(scope="module")
def raw_items() -> pd.DataFrame:
    assert RAW_ITEMS_PATH.exists(), f"Missing {RAW_ITEMS_PATH}"
    return pd.read_csv(RAW_ITEMS_PATH)


def test_valid_event_values_only(raw_events: pd.DataFrame) -> None:
    """Events must contain only {view, cart, purchase} and have no nulls."""
    required_cols = {"user_id", "item_id", "event", "ts"}
    assert required_cols.issubset(raw_events.columns)
    assert raw_events[list(required_cols)].isna().sum().sum() == 0

    allowed = {"view", "cart", "purchase"}
    observed = set(raw_events["event"].unique())
    assert observed.issubset(allowed), f"Unexpected event values: {observed - allowed}"
    assert observed == allowed, f"Expected all 3 funnel event types, got: {observed}"

    # Verify Pydantic Event schema parses sample records cleanly
    sample = raw_events.head(5).to_dict(orient="records")
    for row in sample:
        parsed = Event(**row)
        assert parsed.event.value in allowed


def test_items_unique_and_positive_price(raw_items: pd.DataFrame) -> None:
    """Catalog item_id must be unique, price > 0, and title/category non-empty."""
    required_cols = {"item_id", "title", "category", "brand", "price", "desc_text", "tags"}
    assert required_cols.issubset(raw_items.columns)
    assert raw_items["item_id"].is_unique, "Duplicate item_id found in items.csv"
    assert (raw_items["price"] > 0).all(), "Found non-positive price in items.csv"
    assert raw_items["title"].astype(str).str.strip().ne("").all()
    assert raw_items["category"].astype(str).str.strip().ne("").all()

    # Verify Pydantic Product schema parses sample records cleanly
    sample = raw_items.head(5).to_dict(orient="records")
    for row in sample:
        parsed = Product(**row)
        assert parsed.price > 0


def test_no_event_item_missing_from_catalog(
    raw_events: pd.DataFrame, raw_items: pd.DataFrame
) -> None:
    """Every item_id referenced in events.csv must exist in items.csv."""
    catalog_ids = set(raw_items["item_id"].unique())
    event_ids = set(raw_events["item_id"].unique())
    missing = event_ids - catalog_ids
    assert len(missing) == 0, f"Event item_ids missing from catalog: {missing}"


def test_time_split_order_and_no_leakage() -> None:
    """Verify train -> val -> test chronological order with zero temporal leakage."""
    summary_path = PROCESSED_DIR / "split_summary.json"
    assert summary_path.exists(), f"Missing {summary_path}"

    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    assert summary["leakage_check_passed"] is True

    fmt = summary["storage_format"]
    if fmt == "parquet":
        train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
        val_df = pd.read_parquet(PROCESSED_DIR / "val.parquet")
        test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    else:
        train_df = pd.read_csv(PROCESSED_DIR / "train.csv", parse_dates=["ts"])
        val_df = pd.read_csv(PROCESSED_DIR / "val.csv", parse_dates=["ts"])
        test_df = pd.read_csv(PROCESSED_DIR / "test.csv", parse_dates=["ts"])

    train_ts = pd.to_datetime(train_df["ts"])
    val_ts = pd.to_datetime(val_df["ts"])
    test_ts = pd.to_datetime(test_df["ts"])

    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0
    assert len(train_df) + len(val_df) + len(test_df) == summary["total_events"]
    assert train_ts.max() < val_ts.min(), "Leakage: max(train.ts) >= min(val.ts)"
    assert val_ts.max() < test_ts.min(), "Leakage: max(val.ts) >= min(test.ts)"
