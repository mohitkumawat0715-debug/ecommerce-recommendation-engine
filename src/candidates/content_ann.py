"""Source B: Content-Based TF-IDF + ANN Candidate Generator (Step 4).

Builds L2-normalized TF-IDF item vectors strictly from data/processed/items.parquet:
  - Text = title + category + brand + tags (with '|' replaced by space) + desc_text
  - TF-IDF parameters (max_features, ngram_range, min_df) loaded from config.yaml
  - ANN Engine:
      * Uses FAISS (IndexFlatIP on L2-normalized vectors) if `import faiss` succeeds.
      * Falls back transparently to scikit-learn `NearestNeighbors(metric="cosine")`
        when FAISS is unavailable (e.g., Python 3.14 on Windows without prebuilt wheels).
  - Persists:
      * data/processed/tfidf_matrix.npz
      * data/processed/tfidf_vectorizer.joblib
      * data/processed/item_index.json
"""

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

try:
    import faiss  # type: ignore

    _FAISS_AVAILABLE = True
    _FAISS_IMPORT_ERROR = ""
except ImportError as exc:
    faiss = None
    _FAISS_AVAILABLE = False
    _FAISS_IMPORT_ERROR = str(exc)


_ANN_STATE: Optional[Dict[str, Any]] = None


@lru_cache(maxsize=4)
def _load_config(config_path: Path = Path("config.yaml")) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_ann_engine_info() -> Dict[str, str]:
    """Report which ANN engine is actually active and why."""
    if _FAISS_AVAILABLE:
        return {
            "engine": "faiss",
            "reason": "faiss-cpu imported successfully; using IndexFlatIP on L2-normalized TF-IDF vectors.",
        }
    return {
        "engine": "sklearn",
        "reason": f"FAISS unavailable ({_FAISS_IMPORT_ERROR}); using sklearn NearestNeighbors(metric='cosine') fallback.",
    }


def _build_item_text(items_df: pd.DataFrame) -> pd.Series:
    """Combine title, category, brand, cleaned tags, and desc_text into one text field."""
    clean_tags = items_df["tags"].fillna("").astype(str).str.replace("|", " ", regex=False)
    return (
        items_df["title"].fillna("").astype(str)
        + " "
        + items_df["category"].fillna("").astype(str)
        + " "
        + items_df["brand"].fillna("").astype(str)
        + " "
        + clean_tags
        + " "
        + items_df["desc_text"].fillna("").astype(str)
    )


def build_content_ann(config_path: Path = Path("config.yaml")) -> Dict[str, Any]:
    """Fit TF-IDF on items.parquet, persist artifacts, and initialize the ANN index."""
    global _ANN_STATE
    cfg = _load_config(config_path)
    items_path = Path(cfg["paths"]["processed_items"])
    matrix_path = Path(cfg["paths"]["tfidf_matrix"])
    vec_path = Path(cfg["paths"]["tfidf_vectorizer"])
    index_path = Path(cfg["paths"]["item_index"])

    ann_cfg = cfg["candidates"]["content_ann"]
    max_features = int(ann_cfg["max_features"])
    ngram_range = (int(ann_cfg["ngram_min"]), int(ann_cfg["ngram_max"]))
    min_df = int(ann_cfg["min_df"])

    items_df = pd.read_parquet(items_path).sort_values("item_id").reset_index(drop=True)
    corpus = _build_item_text(items_df)

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        stop_words="english",
        norm="l2",
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    tfidf_matrix = normalize(tfidf_matrix, norm="l2", copy=False)

    item_ids = items_df["item_id"].astype(str).tolist()
    item_to_idx = {item_id: idx for idx, item_id in enumerate(item_ids)}

    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    sp.save_npz(matrix_path, tfidf_matrix)
    joblib.dump(vectorizer, vec_path)

    engine_info = get_ann_engine_info()
    meta = {
        "engine": engine_info["engine"],
        "engine_reason": engine_info["reason"],
        "num_items": len(item_ids),
        "vocab_size": int(len(vectorizer.vocabulary_)),
        "matrix_shape": [int(tfidf_matrix.shape[0]), int(tfidf_matrix.shape[1])],
        "item_to_idx": item_to_idx,
        "idx_to_item": item_ids,
    }
    with index_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    _ANN_STATE = None
    _load_ann_state(config_path)

    print(
        f"Built TF-IDF + ANN ({engine_info['engine']}): "
        f"vocab={meta['vocab_size']}, shape={tuple(meta['matrix_shape'])}"
    )
    return meta


def _load_ann_state(config_path: Path = Path("config.yaml")) -> Dict[str, Any]:
    """Load persisted TF-IDF matrix and construct in-memory FAISS or sklearn index."""
    global _ANN_STATE
    if _ANN_STATE is not None:
        return _ANN_STATE

    cfg = _load_config(config_path)
    matrix_path = Path(cfg["paths"]["tfidf_matrix"])
    index_path = Path(cfg["paths"]["item_index"])

    if not matrix_path.exists() or not index_path.exists():
        build_content_ann(config_path)

    tfidf_matrix = sp.load_npz(matrix_path)
    with index_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    if _FAISS_AVAILABLE:
        dense = np.ascontiguousarray(tfidf_matrix.toarray().astype(np.float32))
        index = faiss.IndexFlatIP(dense.shape[1])
        index.add(dense)
        _ANN_STATE = {
            "engine": "faiss",
            "index": index,
            "dense": dense,
            "matrix": tfidf_matrix,
            "item_to_idx": meta["item_to_idx"],
            "idx_to_item": meta["idx_to_item"],
            "meta": meta,
        }
    else:
        nn = NearestNeighbors(metric="cosine", algorithm="brute")
        nn.fit(tfidf_matrix)
        _ANN_STATE = {
            "engine": "sklearn",
            "index": nn,
            "matrix": tfidf_matrix,
            "item_to_idx": meta["item_to_idx"],
            "idx_to_item": meta["idx_to_item"],
            "meta": meta,
        }

    return _ANN_STATE


def ann_similar(
    item_id: str,
    k: Optional[int] = None,
    config_path: Path = Path("config.yaml"),
) -> List[Tuple[str, float]]:
    """Return top-k content-similar items as [(item_id, similarity), ...], excluding seed."""
    cfg = _load_config(config_path)
    if k is None:
        k = int(cfg["candidates"]["content_ann"]["top_n"])

    state = _load_ann_state(config_path)
    item_to_idx = state["item_to_idx"]
    idx_to_item = state["idx_to_item"]

    if str(item_id) not in item_to_idx:
        return []

    seed_idx = item_to_idx[str(item_id)]
    n_items = len(idx_to_item)
    fetch_k = min(n_items, k + 1)

    results: List[Tuple[str, float]] = []
    if state["engine"] == "faiss":
        query_vec = state["dense"][seed_idx : seed_idx + 1]
        scores, indices = state["index"].search(query_vec, fetch_k)
        for idx, score in zip(indices[0], scores[0]):
            if int(idx) == seed_idx or int(idx) < 0:
                continue
            sim = min(1.0, max(0.0, float(score)))
            results.append((idx_to_item[int(idx)], sim))
            if len(results) >= k:
                break
    else:
        query_vec = state["matrix"][seed_idx]
        distances, indices = state["index"].kneighbors(query_vec, n_neighbors=fetch_k)
        for idx, dist in zip(indices[0], distances[0]):
            if int(idx) == seed_idx:
                continue
            sim = min(1.0, max(0.0, float(1.0 - dist)))
            results.append((idx_to_item[int(idx)], sim))
            if len(results) >= k:
                break

    return results


def ann_similar_text(
    text: str,
    k: int = 8,
    config_path: Path = Path("config.yaml"),
) -> List[Tuple[str, float]]:
    """Find top-k existing catalog items similar to a brand-new cold item's text.

    Transforms `text` using the EXISTING fitted TF-IDF vectorizer (no refitting)
    and queries the EXISTING FAISS/sklearn index.
    """
    cfg = _load_config(config_path)
    vec_path = Path(cfg["paths"]["tfidf_vectorizer"])
    state = _load_ann_state(config_path)
    if "vectorizer" not in state:
        state["vectorizer"] = joblib.load(vec_path)

    vectorizer: TfidfVectorizer = state["vectorizer"]
    idx_to_item = state["idx_to_item"]
    fetch_k = min(len(idx_to_item), max(1, int(k)))

    q_sparse = vectorizer.transform([str(text)])
    q_sparse = normalize(q_sparse, norm="l2", copy=False)

    results: List[Tuple[str, float]] = []
    if state["engine"] == "faiss":
        q_dense = np.ascontiguousarray(q_sparse.toarray().astype(np.float32))
        scores, indices = state["index"].search(q_dense, fetch_k)
        for idx, score in zip(indices[0], scores[0]):
            if int(idx) < 0:
                continue
            sim = min(1.0, max(0.0, float(score)))
            results.append((idx_to_item[int(idx)], sim))
    else:
        distances, indices = state["index"].kneighbors(q_sparse, n_neighbors=fetch_k)
        for idx, dist in zip(indices[0], distances[0]):
            sim = min(1.0, max(0.0, float(1.0 - dist)))
            results.append((idx_to_item[int(idx)], sim))

    return results[:k]


def main() -> None:
    build_content_ann()


if __name__ == "__main__":
    main()
