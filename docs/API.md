# Online Serving API & Post-Processing Documentation (Step 7)

The recommendation service is built with **FastAPI** (`src/api/app.py`). All artifacts (catalog, train-only feature store, co-occurrence table, TF-IDF + FAISS ANN index, and LightGBM LambdaMART model) are loaded **once at startup** via FastAPI's `lifespan` hook so every request runs purely in-memory with zero disk I/O.

---

## 1. Starting the Server

```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Interactive Swagger docs: `http://127.0.0.1:8000/docs`

---

## 2. Endpoints Reference

| Endpoint | Purpose | Example Request |
|---|---|---|
| `GET /health` | Service health, loaded model status, catalog/user counts, active ANN engine | `http://127.0.0.1:8000/health` |
| `GET /recommend` | Personalized Home Feed: multi-source candidates (`k=200`) -> shared feature builder -> LightGBM LambdaMART -> post-processing | `http://127.0.0.1:8000/recommend?user_id=user_231&k=20&explore=0.1` |
| `GET /similar/{item_id}` | PDP *"Similar items"* from Step 4 merged co-occurrence + FAISS ANN (`404` if unknown item) | `http://127.0.0.1:8000/similar/item_126?k=20` |
| `GET /cross-sell` | Cart *"Frequently bought together"* via aggregated co-occurrence, excluding cart items | `http://127.0.0.1:8000/cross-sell?item_ids=item_126,item_116&k=10` |
| `GET /users/{user_id}/profile` | User's top category, top brand, purchases, AOV, recency (`cold_start: true` for unknown users) | `http://127.0.0.1:8000/users/user_231/profile` |
| `GET /items` | Product catalog listing for UI browsing (`category` optional) | `http://127.0.0.1:8000/items?category=Home&limit=20` |

### Example Response (`GET /recommend?user_id=user_231&k=20&explore=0.1&seed=42`)
```json
{
  "user_id": "user_231",
  "cold_start": false,
  "k": 20,
  "latency_ms": 82.27,
  "candidate_count": 200,
  "items": [
    {
      "rank": 1,
      "item_id": "item_251",
      "title": "Penguin Illustrated Atomic Habits Guide Series 1",
      "category": "Books",
      "brand": "Penguin",
      "price": 769.0,
      "score": 1.013,
      "reason": "similar_and_bought_together",
      "sources": ["content_ann", "cooccurrence", "popularity"]
    }
  ]
}
```

---

## 3. Zero Train/Serve Skew

Both `src/ranking/build_rank_dataset.py` (Step 5) and `src/api/app.py` (Step 7) call the **exact same shared feature builder** in `src/ranking/features.py` (`enrich_pair_features` / `build_features`), and `src/ranking/predict.py` orders columns strictly from `data/processed/ranker_feature_list.json` while mapping unseen categories to `-1`.

---

## 4. Post-Processing Layer (`src/postprocess/postprocess.py`)

1. **Business Filters**: Deduplicates `item_id`, removes items already purchased by the user in train, and applies optional `category` and `max_price` query filters.
2. **Diversity Caps (from `config.yaml`)**:
   - `max_items_per_category = 8` and `max_items_per_brand = 4` for `k = 20` (scaled proportionally for other `k`, minimum 1).
   - Walks the LightGBM-ranked list in order; if caps reduce the list below `k`, backfills remaining slots from the overflow ranked list so the API never returns an artificially short list.
3. **Epsilon-Greedy Exploration**:
   - Controlled by `explore` (default `0.1`, valid range `0.0` to `0.5`) and `seed` (default `42`).
   - For `k = 20` and `explore = 0.1`, the last `2` slots are sampled reproducibly from unseen popular items not already in the list, tagged with `reason = "exploration"`, `sources = ["exploration"]`.
   - `explore = 0` disables exploration for pure, deterministic exploitation.

---

## 5. Cold-Start Behaviour

When an unknown `user_id` hits `/recommend`:
- `cold_start` is set to `true`.
- Candidates come from global popular items (`reason = "popular_cold_start"`).
- User numeric features default to `0.0` and `category_match = 0`; LightGBM still scores safely without crashing or returning HTTP 500.

---

## 6. Latency Benchmark Results (`data/processed/api_summary.json`)

Measured via `src/api/benchmark_api.py` (5 warmup requests + 50 `/recommend` requests across 50 distinct users, `k = 20`, `explore = 0`):

| Metric | Measured Latency | Target | Status |
|---|---:|---:|---|
| **Average** | 87.73 ms | — | — |
| **p50 (Median)** | 82.27 ms | — | — |
| **p95** | **127.58 ms** | `< 200 ms` | **PASS** |
| **Max** | 189.98 ms | — | — |
