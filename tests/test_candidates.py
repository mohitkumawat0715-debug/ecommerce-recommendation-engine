"""Pytest suite for Step 4 Candidate Generation (Co-occurrence + ANN + Popularity)."""

from pathlib import Path

import pandas as pd

from src.candidates.content_ann import ann_similar
from src.candidates.cooccurrence import cooccurrence_similar
from src.candidates.generator import candidates_for_user, similar_items
from src.candidates.popularity import popular_items

PROCESSED_DIR = Path("data/processed")


def test_similar_items_returns_k_and_excludes_seed() -> None:
    """similar_items must return k items and never include the seed item itself."""
    seed_item = "item_126"
    k = 20
    results = similar_items(seed_item, k=k)
    assert len(results) == k
    returned_ids = [r["item_id"] for r in results]
    assert seed_item not in returned_ids
    assert len(set(returned_ids)) == k  # deduplicated
    for r in results:
        assert "source" in r and "source_score" in r and "reason" in r


def test_all_similarity_scores_between_0_and_1() -> None:
    """Both co-occurrence and ANN similarity scores must lie in [0.0, 1.0]."""
    seed_item = "item_126"
    for _, sim in cooccurrence_similar(seed_item, k=50):
        assert 0.0 <= sim <= 1.0
    for _, sim in ann_similar(seed_item, k=50):
        assert 0.0 <= sim <= 1.0
    for r in similar_items(seed_item, k=50):
        assert 0.0 <= r["cooc_score"] <= 1.0
        assert 0.0 <= r["ann_score"] <= 1.0


def test_candidates_for_user_excludes_already_purchased() -> None:
    """candidates_for_user must exclude items the user already purchased in train."""
    user_id = "user_231"
    ui_df = pd.read_parquet(PROCESSED_DIR / "fs_user_item.parquet")
    purchased = set(
        ui_df.loc[(ui_df["user_id"] == user_id) & (ui_df["ui_has_purchased"]), "item_id"].astype(str)
    )
    assert len(purchased) > 0, "Expected user_231 to have train purchases"

    cands = candidates_for_user(user_id, k=100)
    assert len(cands) > 0
    cand_ids = {c["item_id"] for c in cands}
    overlap = cand_ids & purchased
    assert len(overlap) == 0, f"Already purchased items leaked into candidates: {overlap}"


def test_cold_user_returns_popular_items_without_crash() -> None:
    """Unknown user_id must gracefully return global popular items with popular_cold_start."""
    fake_user = "user_999999_cold"
    cands = candidates_for_user(fake_user, k=20)
    assert len(cands) == 20
    assert all(c["reason"] == "popular_cold_start" for c in cands)
    assert all(c["source"] == "popularity" for c in cands)


def test_popular_items_with_category_returns_only_that_category() -> None:
    """popular_items(category=...) must strictly return items from that category only."""
    target_category = "Electronics"
    cands = popular_items(k=15, category=target_category)
    assert len(cands) == 15
    assert all(c["category"] == target_category for c in cands)
