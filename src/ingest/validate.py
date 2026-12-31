"""Data contract validator for raw events.csv and items.csv (Step 2).

Validates schema, null constraints, allowed event types, referential integrity,
catalog uniqueness, positive prices, and timestamp validity.
Raises ValueError on any failure rather than silently mutating bad data.
"""

from pathlib import Path
from typing import List, Tuple

import pandas as pd

REQUIRED_EVENT_COLS = ["user_id", "item_id", "event", "ts"]
REQUIRED_ITEM_COLS = ["item_id", "title", "category", "brand", "price", "desc_text", "tags"]
ALLOWED_EVENTS = {"view", "cart", "purchase"}


def validate_raw_data(
    events_path: Path = Path("data/raw/events.csv"),
    items_path: Path = Path("data/raw/items.csv"),
) -> List[Tuple[str, bool, str]]:
    """Run all data contract checks and print a PASS/FAIL validation report.

    Raises:
        FileNotFoundError: If events.csv or items.csv does not exist.
        ValueError: If any validation check fails.
    """
    if not events_path.exists():
        raise FileNotFoundError(f"Missing raw events file: {events_path}")
    if not items_path.exists():
        raise FileNotFoundError(f"Missing raw items file: {items_path}")

    events_df = pd.read_csv(events_path)
    items_df = pd.read_csv(items_path)

    results: List[Tuple[str, bool, str]] = []

    # 1. Required columns present in both files
    missing_event_cols = [c for c in REQUIRED_EVENT_COLS if c not in events_df.columns]
    missing_item_cols = [c for c in REQUIRED_ITEM_COLS if c not in items_df.columns]
    cols_ok = (len(missing_event_cols) == 0) and (len(missing_item_cols) == 0)
    results.append(
        (
            "Required columns present",
            cols_ok,
            "All required columns present"
            if cols_ok
            else f"Missing event cols: {missing_event_cols}, item cols: {missing_item_cols}",
        )
    )

    # Stop early if core columns are missing since downstream checks depend on them
    if not cols_ok:
        _print_report(results)
        raise ValueError("Validation failed: required columns are missing.")

    # 2. No nulls in events (user_id, item_id, event, ts)
    null_counts = events_df[REQUIRED_EVENT_COLS].isna().sum().to_dict()
    no_null_events = all(v == 0 for v in null_counts.values())
    results.append(
        (
            "No null values in events",
            no_null_events,
            "0 nulls across user_id, item_id, event, ts"
            if no_null_events
            else f"Null counts: {null_counts}",
        )
    )

    # 3. Event values strictly in {view, cart, purchase}
    observed_events = set(events_df["event"].dropna().unique())
    invalid_events = observed_events - ALLOWED_EVENTS
    events_valid = len(invalid_events) == 0
    results.append(
        (
            "Valid event values {view, cart, purchase}",
            events_valid,
            f"Observed: {sorted(observed_events)}"
            if events_valid
            else f"Invalid event types found: {sorted(invalid_events)}",
        )
    )

    # 4. Referential integrity: every event item_id exists in items.csv
    catalog_ids = set(items_df["item_id"].dropna().unique())
    event_ids = set(events_df["item_id"].dropna().unique())
    missing_from_catalog = event_ids - catalog_ids
    ref_ok = len(missing_from_catalog) == 0
    results.append(
        (
            "All event item_ids exist in items.csv",
            ref_ok,
            f"All {len(event_ids)} referenced items exist in catalog ({len(catalog_ids)} items)"
            if ref_ok
            else f"{len(missing_from_catalog)} item_ids missing from catalog: {sorted(list(missing_from_catalog))[:5]}",
        )
    )

    # 5. items.csv item_id uniqueness
    dup_items = int(items_df["item_id"].duplicated().sum())
    unique_items_ok = (dup_items == 0) and (int(items_df["item_id"].isna().sum()) == 0)
    results.append(
        (
            "items.csv item_id unique & non-null",
            unique_items_ok,
            f"{len(items_df)} unique item_ids"
            if unique_items_ok
            else f"Found {dup_items} duplicate item_ids or null item_ids",
        )
    )

    # 6. items.csv price > 0
    numeric_prices = pd.to_numeric(items_df["price"], errors="coerce")
    bad_prices = int((numeric_prices.isna() | (numeric_prices <= 0)).sum())
    price_ok = bad_prices == 0
    results.append(
        (
            "items.csv price > 0",
            price_ok,
            f"Min price: {numeric_prices.min():.2f}, Max price: {numeric_prices.max():.2f} INR"
            if price_ok
            else f"Found {bad_prices} items with null or <= 0 price",
        )
    )

    # 7. items.csv no empty/null title or category
    empty_title = int((items_df["title"].isna() | (items_df["title"].astype(str).str.strip() == "")).sum())
    empty_cat = int((items_df["category"].isna() | (items_df["category"].astype(str).str.strip() == "")).sum())
    text_ok = (empty_title == 0) and (empty_cat == 0)
    results.append(
        (
            "items.csv non-empty title & category",
            text_ok,
            f"All {len(items_df)} items have valid title and category"
            if text_ok
            else f"Empty titles: {empty_title}, empty categories: {empty_cat}",
        )
    )

    # 8. ts is valid datetime + report min/max date
    parsed_ts = pd.to_datetime(events_df["ts"], errors="coerce")
    bad_ts = int(parsed_ts.isna().sum())
    ts_ok = bad_ts == 0
    ts_detail = (
        f"Min date: {parsed_ts.min()} | Max date: {parsed_ts.max()}"
        if ts_ok
        else f"Found {bad_ts} unparseable timestamps"
    )
    results.append(("events.csv ts valid datetime", ts_ok, ts_detail))

    _print_report(results)

    failed = [name for name, passed, _ in results if not passed]
    if failed:
        raise ValueError(f"Data contract validation failed on checks: {failed}")

    return results


def _print_report(results: List[Tuple[str, bool, str]]) -> None:
    """Print a clean, readable PASS/FAIL validation report."""
    print("\n=== DATA CONTRACT VALIDATION REPORT ===")
    for name, passed, detail in results:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")
    print("=======================================\n")


def main() -> None:
    validate_raw_data()


if __name__ == "__main__":
    main()
