"""Pytest suite for Step 7 FastAPI Online Serving & Post-Processing."""

from collections import Counter
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from src.api.app import app
from src.postprocess.postprocess import apply_postprocess

PROCESSED_DIR = Path("data/processed")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client: TestClient) -> None:
    """GET /health must return ok with loaded model, item/user counts, and ANN engine."""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["items_count"] == 300
    assert body["users_count"] == 500
    assert body["ann_engine"] in {"faiss", "sklearn"}


def test_recommend_user_231_sorted_and_excludes_purchased(client: TestClient) -> None:
    """GET /recommend returns k items sorted by score desc before exploration, no purchased items."""
    resp = client.get("/recommend", params={"user_id": "user_231", "k": 20, "explore": 0.1, "seed": 42})
    assert resp.status_code == 200
    body = resp.json()

    assert body["user_id"] == "user_231"
    assert body["cold_start"] is False
    assert body["k"] == 20
    assert body["latency_ms"] >= 0.0
    assert body["candidate_count"] > 0
    assert len(body["items"]) == 20

    # Last 2 slots are exploration (20 * 0.1 = 2); exploit prefix must be sorted by score desc
    exploit_items = [it for it in body["items"] if it["reason"] != "exploration"]
    explore_items = [it for it in body["items"] if it["reason"] == "exploration"]
    assert len(explore_items) == 2
    exploit_scores = [it["score"] for it in exploit_items]
    assert exploit_scores == sorted(exploit_scores, reverse=True)

    # No already-purchased items from train
    ui_df = pd.read_parquet(PROCESSED_DIR / "fs_user_item.parquet")
    purchased = set(
        ui_df.loc[(ui_df["user_id"] == "user_231") & (ui_df["ui_has_purchased"]), "item_id"].astype(str)
    )
    returned_ids = {it["item_id"] for it in body["items"]}
    assert len(returned_ids & purchased) == 0


def test_recommend_explore_zero_is_deterministic(client: TestClient) -> None:
    """Calling /recommend twice with explore=0 must produce identical item order."""
    r1 = client.get("/recommend", params={"user_id": "user_231", "k": 20, "explore": 0.0, "seed": 42})
    r2 = client.get("/recommend", params={"user_id": "user_231", "k": 20, "explore": 0.0, "seed": 42})
    assert r1.status_code == 200 and r2.status_code == 200
    ids1 = [it["item_id"] for it in r1.json()["items"]]
    ids2 = [it["item_id"] for it in r2.json()["items"]]
    assert ids1 == ids2
    assert all(it["reason"] != "exploration" for it in r1.json()["items"])


def test_recommend_cold_user_returns_cold_start_no_crash(client: TestClient) -> None:
    """Unknown user_id must return cold_start=true and popular_cold_start items with HTTP 200."""
    resp = client.get("/recommend", params={"user_id": "cold_user_xyz", "k": 10, "explore": 0.0})
    assert resp.status_code == 200
    body = resp.json()
    assert body["cold_start"] is True
    assert len(body["items"]) == 10
    assert all(it["reason"] == "popular_cold_start" for it in body["items"])


def test_similar_item_126_and_unknown_404(client: TestClient) -> None:
    """GET /similar/{item_id} returns similar items excluding seed, and 404 for unknown item."""
    resp = client.get("/similar/item_126", params={"k": 10})
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert len(items) == 10
    assert all(it["item_id"] != "item_126" for it in items)

    resp_404 = client.get("/similar/unknown_item_999")
    assert resp_404.status_code == 404


def test_cross_sell_excludes_cart_items(client: TestClient) -> None:
    """GET /cross-sell must exclude all items already in the cart."""
    cart = ["item_126", "item_116"]
    resp = client.get("/cross-sell", params={"item_ids": ",".join(cart), "k": 10})
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert len(items) > 0
    returned_ids = {it["item_id"] for it in items}
    assert len(returned_ids & set(cart)) == 0
    assert all(it["reason"] == "frequently_bought_together" for it in items)


def test_diversity_category_and_brand_caps_respected(client: TestClient) -> None:
    """When diversity caps are enabled, no category exceeds 8 and no brand exceeds 4 for k=20."""
    # Construct 30 ranked items across 3 categories & 6 brands to test strict cap enforcement
    synthetic_ranked = [
        {
            "item_id": f"item_{i:03d}",
            "category": ["Home", "Electronics", "Fashion"][i % 3],
            "brand": f"Brand_{i % 6}",
            "price": 1000.0,
            "score": float(100 - i),
            "reason": "similar_and_bought_together",
            "sources": ["cooccurrence", "content_ann"],
        }
        for i in range(30)
    ]
    diversified, _ = apply_postprocess(
        ranked_items=synthetic_ranked,
        k=20,
        purchased_items=set(),
        interacted_items=set(),
        popular_pool=[],
        explore=0.0,
        seed=42,
        max_per_category_ref=8,
        max_per_brand_ref=4,
        reference_k=20,
        apply_diversity=True,
    )
    assert len(diversified) == 20
    cat_counts = Counter(it["category"] for it in diversified)
    brand_counts = Counter(it["brand"] for it in diversified)
    assert max(cat_counts.values()) <= 8, f"Category cap exceeded: {cat_counts}"
    assert max(brand_counts.values()) <= 4, f"Brand cap exceeded: {brand_counts}"


def test_user_profile_and_items_catalog_endpoints(client: TestClient) -> None:
    """GET /users/{id}/profile and GET /items must work for warm/cold users and category filter."""
    warm = client.get("/users/user_231/profile")
    assert warm.status_code == 200
    assert warm.json()["cold_start"] is False
    assert warm.json()["u_top_category"] == "Home"

    cold = client.get("/users/unknown_user_404/profile")
    assert cold.status_code == 200
    assert cold.json() == {"user_id": "unknown_user_404", "cold_start": True}

    items = client.get("/items", params={"category": "Home", "limit": 5})
    assert items.status_code == 200
    assert items.json()["count"] == 5
    assert all(it["category"] == "Home" for it in items.json()["items"])
