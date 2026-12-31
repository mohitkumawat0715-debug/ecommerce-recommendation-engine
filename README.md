# E-Commerce Product Recommendation Engine

**Status: Step 10 - Cold-start, fairness audit, extensions completed**

## Objective
An end-to-end, modular e-commerce recommendation engine that ingests user click/purchase logs and product catalog data, computes reusable features, generates multi-source candidates (content-based similar items & collaborative user-to-item), ranks them with regularized LightGBM LambdaMART + multi-signal rank-normalized blending, and serves low-latency (`< 200 ms` for top-20) recommendations with cold-start handling, session intent, optional MMR diversity, fairness auditing, batch caching, and a live React demo UI.

## Demo
![Live React Recommendation Dashboard](docs/images/dashboard.png)
*Live React dashboard (`http://localhost:5173`) serving real-time FastAPI + LightGBM V5 recommendations for `user_231`.*

![Online Serving Architecture](docs/images/architecture.png)
*Online serving flow from user request to top-20 ranked recommendations (`p95 128ms`, `Recall@100 60.8%`).*

## Use-Cases Covered
1. **Home Feed**: Personalized *"Recommended for you"* (`GET /recommend`, plus `landing_category` for cold users & optional `mmr_lambda`)
2. **Product Detail Page (PDP)**: *"Similar items"* (`GET /similar/{item_id}`) & Day-1 Cold Item matching (`POST /cold-item/similar`)
3. **Shopping Cart**: Cross-sell *"Frequently bought together / Complete your cart"* (`GET /cross-sell`)
4. **In-Session & Email**: Session-based recommendations (`GET /session-recommend`) & nightly batch cache (`src/serving/build_cache.py`)

## Run Locally (2 Terminals)

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```
**Terminal 2 — React Demo UI (`http://localhost:5173`):**
```bash
cd frontend
npm run dev
```

Useful URLs:
- Frontend UI: `http://localhost:5173`
- API Health: `http://127.0.0.1:8000/health`
- Example Recommendations: `http://127.0.0.1:8000/recommend?user_id=user_231&k=10`
- Swagger Docs: `http://127.0.0.1:8000/docs`

## Architecture Flow
```text
Ingest -> Feature Store -> Candidate Generation (Co-occurrence + TF-IDF FAISS + Popularity)
       -> Ranking Dataset -> ML Ranking (LightGBM LambdaMART + V5 Rank-Norm Blend)
       -> Post-Processing (Filters / Optional MMR / Exploration)
       -> FastAPI Serving Layer (p95: 127.58ms) + Batch Cache -> Vite + React UI
```

![End-to-End ML Pipeline](docs/images/pipeline.png)
*Eight-stage leak-free ML pipeline from chronological splitting to real-time FastAPI + React serving.*

![Two-Stage Recommendation Funnel](docs/images/two-stage.png)
*Two-stage funnel narrowing 300 catalog items to 100 multi-source candidates and 20 ranked recommendations.*

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/METRICS.md](docs/METRICS.md), [docs/DATA.md](docs/DATA.md), [docs/FEATURES.md](docs/FEATURES.md), [docs/CANDIDATES.md](docs/CANDIDATES.md), [docs/RANKING_DATA.md](docs/RANKING_DATA.md), [docs/RANKER.md](docs/RANKER.md), [docs/API.md](docs/API.md), [docs/UI.md](docs/UI.md), [docs/EVALUATION.md](docs/EVALUATION.md), and [docs/COLD_START_FAIRNESS.md](docs/COLD_START_FAIRNESS.md).

## Final Held-Out Test Evaluation (Frozen System, Primary GT: Purchase Only)
*Evaluated on `test.parquet` (**143 users, 171 purchase pairs**, excluding train+val purchases). All Step 9.1 fix decisions were made strictly on full-catalog held-out validation (zero test tuning):*

![Test NDCG@10 Honest Evaluation](docs/images/results.png)
*Held-out Test NDCG@10 comparing Popularity baseline (`0.109`), initial Model v1 (`0.087`), and Final Blended Model V5 (`0.148`).*

| System | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | Precision@10 | HitRate@10 | Coverage (Top-20) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A) Popularity baseline** | 0.2261 | 0.3252 | 0.1090 | 0.1349 | 0.0252 | 0.2517 | 8.33% |
| **B) Candidate score only** | 0.1981 | 0.3357 | 0.0997 | 0.1350 | 0.0252 | 0.2308 | **91.67%** |
| **C-old) Full system (before fix)** | 0.1597 | 0.2436 | 0.0867 | 0.1080 | 0.0196 | 0.1818 | 58.33% |
| **C-fixed) Full system (V5 Blend)** | **0.2611** | **0.3438** | **0.1482** | **0.1707** | **0.0322** | **0.2937** | 60.67% |

## Fairness & Exposure Audit Headline (`data/processed/fairness_summary.json`, 500 Users, Top-20)
- **Long-Tail Share** (outside global top-50 popular): **`51.96%`**
- **Item Exposure Gini**: **`0.6488`** | **Never-Recommended Items**: **`77/300` (`25.67%`)**
- **Category Exposure vs. Purchase Share**: Most over-exposed **Electronics** (`+3.20 pp`), most under-exposed **Fashion** (`-3.63 pp`)
- **Batch Cache** (`src/serving/build_cache.py`): Built 500 users in `48.40 s`; 100-user lookup `0.038 ms` vs `7,987.58 ms` live compute

## A/B Exploration Simulator (`[SIMULATION ONLY]` — Not Real User Data)
Synthetic multi-armed bandit simulation (`200 users x 500 rounds x 10 seeds`, `docs/images/ab_simulator.png`):
- `epsilon = 0.00`: Final CTR `0.1073 ± 0.0048` (`10,730.4` clicks)
- `epsilon = 0.05`: Final CTR `0.1644 ± 0.0064` (`16,439.1` clicks)
- `epsilon = 0.10`: Final CTR `0.1846 ± 0.0036` (`18,463.4` clicks)
- `epsilon = 0.20`: Final CTR **`0.1912 ± 0.0024`** (**`19,117.9`** clicks)

## Tech Stack
- **Language & Data**: Python, `pandas`, `numpy`, `Parquet` (`pyarrow`), `SQLite` (`SQLAlchemy`)
- **ML & Retrieval**: `scikit-learn`, `LightGBM`, `FAISS` (ANN)
- **Serving & Schemas**: `FastAPI`, `uvicorn`, `Pydantic`
- **Frontend**: React (`Vite`, plain CSS)
- **Evaluation & Testing**: `matplotlib`, `pytest` (`42 passed`)
