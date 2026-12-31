"""Time-based chronological train / validation / test split (Step 2).

Split logic (no random split to prevent temporal data leakage):
  1. Sort events strictly by timestamp `ts` ascending.
  2. D = 80th percentile timestamp of all events.
  3. train = events where ts <= D   (~80%)
  4. rest  = events where ts > D    (~20%)
  5. D_val = 50th percentile timestamp of `rest` (chronological midpoint).
  6. val   = rest where ts <= D_val (~10%)
  7. test  = rest where ts > D_val  (~10%)

Enforces strict no-leakage invariant:
  max(train.ts) < min(val.ts)  AND  max(val.ts) < min(test.ts)
"""

import json
from pathlib import Path
from typing import Dict

import pandas as pd


def _has_pyarrow() -> bool:
    """Return True if pyarrow is importable for writing Parquet files."""
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def _summarize_split(df: pd.DataFrame) -> Dict:
    """Compute row count, date range, unique users/items, and event breakdown."""
    counts = df["event"].value_counts().to_dict()
    return {
        "rows": int(len(df)),
        "min_ts": str(df["ts"].min()),
        "max_ts": str(df["ts"].max()),
        "unique_users": int(df["user_id"].nunique()),
        "unique_items": int(df["item_id"].nunique()),
        "events": {
            "view": int(counts.get("view", 0)),
            "cart": int(counts.get("cart", 0)),
            "purchase": int(counts.get("purchase", 0)),
        },
    }


def run_time_split(
    events_path: Path = Path("data/raw/events.csv"),
    items_path: Path = Path("data/raw/items.csv"),
    processed_dir: Path = Path("data/processed"),
) -> Dict:
    """Split events chronologically into train/val/test and persist processed files."""
    events_df = pd.read_csv(events_path)
    items_df = pd.read_csv(items_path)

    events_df["ts"] = pd.to_datetime(events_df["ts"])
    events_df = events_df.sort_values("ts", kind="mergesort").reset_index(drop=True)

    # 80th percentile cutoff D
    cutoff_d = events_df["ts"].quantile(0.80)
    train_df = events_df[events_df["ts"] <= cutoff_d].copy()
    rest_df = events_df[events_df["ts"] > cutoff_d].copy()

    # Split remaining 20% chronologically into two halves using median timestamp of rest
    cutoff_val = rest_df["ts"].quantile(0.50)
    val_df = rest_df[rest_df["ts"] <= cutoff_val].copy()
    test_df = rest_df[rest_df["ts"] > cutoff_val].copy()

    # Strict temporal no-leakage check
    train_max = train_df["ts"].max()
    val_min = val_df["ts"].min()
    val_max = val_df["ts"].max()
    test_min = test_df["ts"].min()

    leakage_free = bool((train_max < val_min) and (val_max < test_min))
    print("=== TIME-BASED SPLIT LEAKAGE CHECK ===")
    print(f"max(train.ts) = {train_max}  <  min(val.ts)  = {val_min}  -> {train_max < val_min}")
    print(f"max(val.ts)   = {val_max}  <  min(test.ts) = {test_min} -> {val_max < test_min}")
    if not leakage_free:
        raise ValueError(
            "Temporal leakage detected! Strict ordering max(train.ts) < min(val.ts) "
            "and max(val.ts) < min(test.ts) failed."
        )
    print("LEAKAGE CHECK: PASS (strict chronological separation confirmed)\n")

    processed_dir.mkdir(parents=True, exist_ok=True)
    use_parquet = _has_pyarrow()
    storage_format = "parquet" if use_parquet else "csv"

    if use_parquet:
        train_df.to_parquet(processed_dir / "train.parquet", index=False)
        val_df.to_parquet(processed_dir / "val.parquet", index=False)
        test_df.to_parquet(processed_dir / "test.parquet", index=False)
        items_df.to_parquet(processed_dir / "items.parquet", index=False)
        print("Saved train.parquet, val.parquet, test.parquet, items.parquet to data/processed/")
    else:
        print("WARNING: pyarrow not available; falling back to CSV in data/processed/")
        train_df.to_csv(processed_dir / "train.csv", index=False)
        val_df.to_csv(processed_dir / "val.csv", index=False)
        test_df.to_csv(processed_dir / "test.csv", index=False)
        items_df.to_csv(processed_dir / "items.csv", index=False)

    summary = {
        "storage_format": storage_format,
        "total_events": int(len(events_df)),
        "total_users": int(events_df["user_id"].nunique()),
        "total_items": int(len(items_df)),
        "cutoff_d_80pct": str(cutoff_d),
        "cutoff_val_mid": str(cutoff_val),
        "leakage_check_passed": leakage_free,
        "splits": {
            "train": _summarize_split(train_df),
            "val": _summarize_split(val_df),
            "test": _summarize_split(test_df),
        },
    }

    summary_path = processed_dir / "split_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved split summary -> {summary_path}")

    return summary


def main() -> None:
    run_time_split()


if __name__ == "__main__":
    main()
