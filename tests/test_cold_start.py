"""Pytest suite for Step 10 Cold-Start, Session, MMR Diversity, and Cache."""

from fastapi.testclient import TestClient
import numpy as np
import pytest

from src.api.app import app
from src.postprocess.mmr import mmr_rerank


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_cold_user_with_landing_category_returns_only_that_category(client: TestClient) -> None:
    """Cold user + valid landing_category must return popular items strictly in that category."""
    resp = client.get(
        "/recommend",
        params={"user_id": "brand_new_visitor_99", "landing_category": "Electronics", "k": 10},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["cold_start"] is True
    assert body["intent_category"] == "Electronics"
    assert len(body["items"]) == 10
    assert all(it["category"] == "Electronics" for it in body["items"])
    assert all(it["reason"] == "popular_in_category" for it in body["items"])


def test_cold_user_invalid_landing_category_returns_400(client: TestClient) -> None:
    """Invalid landing_category for a cold user must return HTTP 400 with valid categories."""
    resp = client.get(
        "/recommend",
        params={"user_id": "brand_new_visitor_99", "landing_category": "InvalidCatXYZ", "k": 5},
    )
    assert resp.status_code == 400
    assert "Valid categories" in resp.json()["detail"]


def test_cold_item_similar_returns_k_items_descending(client: TestClient) -> None:
    """POST /cold-item/similar must return k items sorted by similarity descending + boost note."""
    payload = {
        "title": "Noise Smart Wireless Earbuds Pro",
        "category": "Electronics",
        "brand": "Noise",
        "price": 2999,
        "k": 8,
    }
    resp = client.post("/cold-item/similar", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["items"]) == 8
    sims = [it["similarity"] for it in body["items"]]
    assert sims == sorted(sims, reverse=True)
    assert body["suggested_exploration_slot"]["exploration_boost"] is True


def test_session_recommend_excludes_session_items_and_handles_unknown(client: TestClient) -> None:
    """GET /session-recommend excludes session items, reports skipped unknowns, 400 if all unknown."""
    resp = client.get("/session-recommend", params={"item_ids": "item_126,unknown_999,item_135", "k": 10})
    assert resp.status_code == 200
    body = resp.json()
    assert body["skipped_items"] == ["unknown_999"]
    assert len(body["items"]) == 10
    returned_ids = {it["item_id"] for it in body["items"]}
    assert "item_126" not in returned_ids and "item_135" not in returned_ids
    assert all(it["reason"] == "based_on_recent_views" for it in body["items"])

    resp_bad = client.get("/session-recommend", params={"item_ids": "bad_1,bad_2", "k": 5})
    assert resp_bad.status_code == 400


def test_mmr_lambda_one_preserves_original_order_and_lower_lambda_diversifies() -> None:
    """MMR with lambda=1.0 must keep exact original order; lower lambda penalizes duplicates."""
    items = [
        {"item_id": "a", "score": 10.0},
        {"item_id": "b", "score": 9.5},   # very similar to 'a'
        {"item_id": "c", "score": 8.0},   # dissimilar to 'a'
    ]
    sim_matrix = np.array(
        [
            [1.0, 0.99, 0.05],
            [0.99, 1.0, 0.05],
            [0.05, 0.05, 1.0],
        ],
        dtype=float,
    )

    pure_rel = mmr_rerank(items, sim_matrix, k=3, mmr_lambda=1.0)
    assert [it["item_id"] for it in pure_rel] == ["a", "b", "c"]

    diverse = mmr_rerank(items, sim_matrix, k=3, mmr_lambda=0.5)
    assert [it["item_id"] for it in diverse] == ["a", "c", "b"]
