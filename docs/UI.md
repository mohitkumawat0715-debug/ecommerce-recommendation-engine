# Minimal React Demo UI Documentation (Step 8)

The frontend is a lightweight **Vite + React** single-page demo (`frontend/`) with plain CSS and zero extra UI libraries. Every recommendation, profile, similar-item list, and cross-sell suggestion is fetched live from the FastAPI backend.

---

## 1. Running Backend + Frontend (2 Terminals)

### Terminal 1 — Start FastAPI Backend (`http://127.0.0.1:8000`)
```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

### Terminal 2 — Start React Frontend (`http://localhost:5173`)
```bash
cd frontend
npm run dev
```

Then open **`http://localhost:5173`** in your browser.
*(API base URL is configured in `frontend/.env` as `VITE_API_URL=http://127.0.0.1:8000`, and FastAPI CORS explicitly allows `http://localhost:5173` and `http://127.0.0.1:5173`.)*

---

## 2. What Each Panel Shows

1. **Header & Health Indicator**: Displays project title, real offline/latency metrics (`NDCG@10 0.716 | Candidate Recall@100 60.8% | API p95 128ms | 32 tests passing`), and a live green/red dot from `GET /health`.
2. **Controls Bar**: Preset user selector (`user_231`, `user_143`, `user_017`, `user_327`, plus Cold User), custom `user_id` input, epsilon-greedy exploration slider (`0%`–`30%`), category filter dropdown, and **"Get Recommendations"** button.
3. **User Profile Strip**: Live `GET /users/{user_id}/profile` showing Top Category, Top Brand, Purchases, AOV, Recency, and live API latency (`"20 items from 200 candidates in XXms"`). Displays a `cold_start` badge for unknown visitors.
4. **Home Feed Recommendation Grid**: 4-column desktop / 2-column mobile grid of LightGBM-ranked items showing rank badge, category initial tile, brand, INR price, relative score bar, human-readable reason badge (with amber highlight for `Exploring for you`), retrieval sources, and **Similar** / **Add to Cart** actions.
5. **PDP Similar Items Panel**: Clicking **Similar** on any card calls `GET /similar/{item_id}?k=8` and displays 8 co-occurrence + FAISS ANN alternatives below the grid (seed item excluded), with a **Close** button.
6. **Cart & Cross-Sell Panel**: Clicking **Add to Cart** adds items to a removable Cart strip and calls `GET /cross-sell?item_ids=...&k=8` to display **"Frequently bought together"** items (excluding items already in the cart).

---

## 3. 5-Click Interview Demo Script

1. **Initial Load (`user_231`)**: Point out the green **API Online** dot, `user_231`'s Home profile, 20 LightGBM-ranked cards with relative score bars, latency (`<100ms`), and the 2 amber **"Exploring for you"** exploration slots at the bottom (`Explore 10%`).
2. **Toggle Exploration (`0%` vs `20%`)**: Slide **Explore** to `0%` and click **Get Recommendations** to show pure deterministic exploitation; slide to `20%` to show 4 exploration slots appear live.
3. **Switch to Cold User**: Select **"Cold user (new visitor)"** in the dropdown to demonstrate graceful cold-start handling (`cold_start` badge + `"Popular right now"` items, zero errors).
4. **PDP Similar Items**: Switch back to `user_231` (or `user_143`) and click **Similar** on any card to open the `"Similar to ..."` panel powered by FAISS TF-IDF ANN + co-occurrence.
5. **Cart Cross-Sell**: Click **Add to Cart** on 2 items to populate the Cart strip and trigger the **"Frequently bought together"** cross-sell panel (confirming cart items are excluded), then click **Clear Cart** to hide it.
