"""Inference helper for the LightGBM LambdaMART Ranker (Step 6).

Provides `predict_scores(df)` which:
  - Loads the saved LightGBM model, ordered feature list, and category mappings.
  - Safely handles missing columns (fills numeric with 0.0, categorical with -1).
  - Safely maps unknown/unseen category strings to -1 without crashing.
  - Returns a 1D numpy float array of ranker scores aligned with `df`.
"""

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml


@lru_cache(maxsize=4)
def _load_config(config_path: Path = Path("config.yaml")) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=2)
def load_ranker_artifacts(
    config_path: Path = Path("config.yaml"),
) -> Tuple[lgb.Booster, List[str], Dict[str, Dict[str, int]]]:
    """Load trained LightGBM Booster, ordered feature list, and category mappings."""
    cfg = _load_config(config_path)
    paths = cfg["paths"]

    model_path = Path(paths["lgb_ranker"])
    feat_path = Path(paths["ranker_feature_list"])
    cat_path = Path(paths["ranker_category_mappings"])

    booster = lgb.Booster(model_file=str(model_path))
    with feat_path.open("r", encoding="utf-8") as f:
        feature_list: List[str] = json.load(f)
    with cat_path.open("r", encoding="utf-8") as f:
        cat_mappings: Dict[str, Dict[str, int]] = json.load(f)

    return booster, feature_list, cat_mappings


def prepare_feature_matrix(
    df: pd.DataFrame,
    feature_list: List[str],
    cat_mappings: Dict[str, Dict[str, int]],
) -> pd.DataFrame:
    """Align columns to `feature_list` and encode categoricals (unknown -> -1)."""
    out = pd.DataFrame(index=df.index)

    for col in feature_list:
        if col in cat_mappings:
            mapping = cat_mappings[col]
            if col in df.columns:
                series = df[col].astype(str)
                out[col] = series.map(mapping).fillna(-1).astype(int)
            else:
                out[col] = -1
        else:
            if col in df.columns:
                numeric = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
                out[col] = numeric.fillna(0.0).astype(float)
            else:
                out[col] = 0.0

    return out


def predict_scores(
    df: pd.DataFrame,
    config_path: Path = Path("config.yaml"),
) -> np.ndarray:
    """Predict LambdaMART ranking scores for each row in `df`."""
    if len(df) == 0:
        return np.array([], dtype=float)

    booster, feature_list, cat_mappings = load_ranker_artifacts(config_path)
    X = prepare_feature_matrix(df, feature_list, cat_mappings)
    preds = booster.predict(X)
    return np.asarray(preds, dtype=float)
