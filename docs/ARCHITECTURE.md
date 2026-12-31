# E-Commerce Product Recommendation Engine — Architecture

## 1. Problem Statement

Modern e-commerce catalogs contain thousands to millions of products, making it difficult for shoppers to discover relevant items through search or manual browsing alone. A static "best sellers" list fails to capture individual user preferences, real-time session intent, and catalog diversity.

The **E-Commerce Product Recommendation Engine** is an end-to-end, multi-stage recommendation system that:
1. Ingests raw user interaction logs (`view`, `click`, `add_to_cart`, `purchase`) and product catalog metadata.
2. Computes reusable offline and online features in a structured feature store.
3. Retrieves a compact candidate pool from multiple complementary sources (content-based + collaborative).
4. Ranks candidates using a Gradient Boosted Decision Tree model (LightGBM) to predict user engagement likelihood.
5. Applies business rules, diversity re-ranking, cold-start fallbacks, and exploration controls before serving real-time top-K recommendations via a low-latency REST API.

---

## 2. Target Use-Cases

| # | Use-Case | Placement | Goal | Primary Signal |
|---|---|---|---|---|
| 1 | **Home Feed** | Homepage ("Recommended for you") | Personalized discovery tailored to long-term & recent user tastes | User-to-item collaborative + content profile + LightGBM ranker |
| 2 | **Product Detail Page (PDP)** | Item page ("Similar items") | Help users compare alternatives when the current item isn't an exact fit | Item-to-item content similarity (title, description, category, brand, price) |
| 3 | **Shopping Cart** | Cart page ("Frequently bought together / Complete your cart") | Cross-sell complementary items to increase Average Order Value (AOV) | Co-purchase / co-cart item-to-item graph + category complementarity |
| 4 | **Re-Engagement Email** | Outbound email ("Because you viewed...") | Bring dormant or non-converting users back to high-intent items | Recent high-intent `view`/`add_to_cart` events without subsequent `purchase` |

---

## 3. End-to-End Architecture Flow

```mermaid
flowchart LR
    A["Raw Logs & Catalog<br/>(Events CSV/JSON, Catalog)"] --> B["Ingest Layer<br/>(src/ingest)<br/>Validation & Parquet"]
    B --> C["Feature Store<br/>(src/features)<br/>Parquet + SQLite"]
    C --> D1["Candidate Gen: Similar Items<br/>(src/candidates)<br/>Content + FAISS ANN"]
    C --> D2["Candidate Gen: User-to-Item<br/>(src/candidates)<br/>Collaborative + FAISS ANN"]
    D1 --> E["Candidate Merge & Deduplication<br/>(Top candidate_k)"]
    D2 --> E
    E --> F["ML Ranking Layer<br/>(src/ranking)<br/>LightGBM Ranker"]
    C -.->|"User / Item / Cross Features"| F
    F --> G["Post-Processing<br/>(src/postprocess)<br/>Filters, Diversity, Exploration"]
    G --> H["Serving API<br/>(src/api)<br/>FastAPI (<200ms)"]
    H --> I["Frontend UI<br/>(frontend/)<br/>React / Next.js"]
```

---

## 4. Module Responsibilities

| Module | Input | Output | Technology |
|---|---|---|---|
| **Ingest** (`src/ingest`) | Raw event logs (`user_id`, `item_id`, `event`, `ts`) and product catalog (`item_id`, `title`, `category`, `price`, `brand`, `description`) | Cleaned, deduplicated, schema-validated Parquet tables in `data/processed/` and catalog records in SQLite | Python, `pandas`, `pyarrow`, `pydantic`, `SQLite` |
| **Feature Store** (`src/features`) | Validated events & catalog Parquet files | Offline training feature tables (Parquet) and low-latency online lookup tables for user stats, item stats, and embeddings | Python, `pandas`, `scikit-learn` (TF-IDF/SVD), `Parquet`, `SQLite` |
| **Candidate Generation** (`src/candidates`) | User history, query `item_id`, item embeddings, and interaction matrix | Top `candidate_k` (e.g., 200) candidate `item_id`s with source tags (`similar_category`, `users_also_bought`, etc.) | Python, `scikit-learn`, `FAISS (ANN)`, `numpy` |
| **Ranking** (`src/ranking`) | Candidate pool + user, item, and user-item cross features | Ranked list of candidates with predicted relevance scores | Python, `LightGBM`, `scikit-learn`, `pandas` |
| **Post-Processing** (`src/postprocess`) | Ranked candidate list + request filters + user purchase history + config knobs | Final Top-K (e.g., 20) diverse, filtered, exploration-adjusted recommendations with explanation `reason`s | Python, `numpy` |
| **Serving API** (`src/api`) | HTTP `RecommendationRequest` JSON payload | HTTP `RecommendationResponse` JSON payload within `< 200 ms` | `FastAPI`, `uvicorn`, `pydantic`, `SQLite` |
| **Frontend UI** (`frontend/`) | JSON responses from FastAPI endpoints | Interactive storefront views (Home Feed, PDP, Cart, Email preview) | React (`Next.js`) |

---

## 5. Multi-Stage Pipeline Design

### 5.1 Candidate Generation (Two Complementary Sources)

Scoring the entire catalog with an ML model on every request is too slow. Instead, candidate generation rapidly narrows thousands of items down to a pool of `candidate_k` (configured in `config.yaml`, default `200`) using two independent retrievers:

1. **Source A — Similar Items (Content-Based Retrieval)**
   - **How it works**: Combines product `title`, `category`, `brand`, and `description` into dense vectors (e.g., TF-IDF + TruncatedSVD or normalized text/metadata embeddings) and indexes them in **FAISS** for Approximate Nearest Neighbor (ANN) cosine similarity search.
   - **Strengths**: Works immediately for newly added items (solves item cold-start) and directly powers **PDP ("Similar items")** and **Email ("Because you viewed...")**.
   - **Example reason tags**: `similar_category`, `because_you_viewed`.

2. **Source B — User-to-Item (Collaborative Filtering Retrieval)**
   - **How it works**: Builds a weighted user-item interaction matrix (e.g., `view=1`, `click=2`, `add_to_cart=4`, `purchase=8`) and learns latent user/item representations (e.g., SVD/ALS) plus item-item co-occurrence counts. User vectors query a **FAISS** item index to retrieve items favored by behaviorally similar users.
   - **Strengths**: Captures cross-category tastes and complementary products that text similarity alone misses; directly powers **Home Feed** and **Cart ("Frequently bought together")**.
   - **Example reason tags**: `users_also_bought`.

Candidates from both sources are unioned, deduplicated, and tagged with their retrieval source before entering the ranking stage.

---

### 5.2 Ranking Layer

- **Purpose**: Re-order the `~200` merged candidates from coarse retrieval into a precise, personalized ordering optimized for engagement (`click`, `add_to_cart`, `purchase`).
- **Model**: **LightGBM** (Gradient Boosted Decision Trees), chosen for its speed on tabular features, native handling of missing values and categorical features, and sub-millisecond inference per batch of candidates.
- **Feature Groups**:
  - **User features**: total events, recency, favorite categories, average price affinity.
  - **Item features**: popularity (7d/30d views, purchases), conversion rate, price, category, brand.
  - **User-Item cross features**: category affinity match, price ratio vs. user's historical average, retrieval similarity score from FAISS, time since last interaction with the item's brand/category.

---

### 5.3 Post-Processing Layer

Raw ML scores often over-concentrate on one category, repeat already-bought items, or ignore UI constraints. The post-processing layer applies deterministic business logic and re-ranking:

1. **Already-Purchased Filter**: Removes items the user has already purchased (configurable per use-case; enabled by default for Home Feed and Email, optional for consumables).
2. **Category Filter**: Restricts output to requested `category` (or excludes blocked categories) when specified in `RecommendationRequest` or `config.yaml`.
3. **Price Filter**: Enforces `min_price` and `max_price` bounds from the request or default config.
4. **Diversity Re-Ranking (MMR + Category Cap)**:
   - Applies **Maximal Marginal Relevance (MMR)** controlled by `diversity_lambda` in `config.yaml`:
     $$\text{MMR}(i) = \lambda \cdot \text{Score}(i) - (1 - \lambda) \cdot \max_{j \in S} \text{Sim}(i, j)$$
     where $S$ is the set of already-selected items.
   - Enforces a maximum number of items per category (`max_items_per_category`) so the feed does not show 10 near-identical products.

---

## 6. Cold-Start Strategy (Design Only)

### 6.1 New User Cold-Start (Zero or Very Few Interactions)
- **Trigger**: `user_id` is absent from the feature store or has fewer than `min_user_interactions` events.
- **Strategy**:
  1. **Fallback to Trending / Popular Items**: Serve time-decayed popular items (overall or within the requested category/price band) tagged with `reason="popular"`.
  2. **Session-Context Personalization**: As soon as the user generates even 1 `view` or `click` in the current session, blend in content-based similar items for that item (`reason="because_you_viewed"`).
  3. **Forced Exploration**: Allocate a slightly higher exploration rate for new users to rapidly learn their category and price preferences.

### 6.2 New Item Cold-Start (Zero Interaction History)
- **Trigger**: `item_id` exists in the product catalog (`SQLite`) but has zero collaborative interactions.
- **Strategy**:
  1. **Content-Based Indexing**: Immediately embed the item's `title`, `category`, `brand`, and `description` and add it to the content FAISS index so it is retrievable on PDPs and Home Feeds right away.
  2. **Category Priors for Ranking**: Impute missing item engagement features (CTR, purchase rate) using the parent category's smoothed average prior so LightGBM does not penalize the item unfairly.
  3. **Exploration Boost**: Surface new items via the exploration slot (`reason="exploration"`) to collect initial impressions and feedback.

---

## 7. Exploration Strategy (Design Only)

Pure exploitation (always serving the highest-scoring items) creates a **feedback loop**: popular items get more impressions and stay popular, while new or niche items never get discovered.

We design two configurable exploration mechanisms controlled from `config.yaml`:

1. **Epsilon-Greedy (Primary / Baseline)**
   - Controlled by `exploration_epsilon` (e.g., `0.10` = 10% of slots).
   - **Exploit ($1 - \epsilon$)**: Fill the top slots with the highest-ranked, diversity-adjusted items.
   - **Explore ($\epsilon$)**: Reserve a small number of lower-visibility slots (e.g., positions 5, 10, 15 in a top-20 list—never position 1) for under-exposed or new items from the candidate pool, tagged with `reason="exploration"`.
   - **When to use**: Simple, deterministic budget, easy to A/B test and explain.

2. **Thompson Sampling (Advanced Option)**
   - Models each item's click/conversion probability as a Beta distribution $\text{Beta}(\alpha_i, \beta_i)$ updated from observed clicks ($\alpha_i$) and non-clicks ($\beta_i$).
   - Samples a score $\tilde{p}_i \sim \text{Beta}(\alpha_i, \beta_i)$ for exploration candidates; items with high uncertainty (few impressions) naturally have wider variance and occasionally sample high enough to be shown.
   - **When to use**: When we want adaptive exploration that automatically shifts from explore to exploit as an item accumulates enough impressions.

---

## 8. Latency Target & Budget

- **Target**: End-to-end API response time **under 200 ms** (p95) for **top-20** recommendations.

| Stage | Target Budget | Optimization Strategy |
|---|---|---|
| Request validation & user/item lookup (SQLite) | `< 15 ms` | Indexed primary keys (`user_id`, `item_id`), connection pooling |
| Candidate Generation (FAISS ANN — 2 sources) | `< 35 ms` | In-memory FAISS index loaded at FastAPI startup |
| Feature assembly (user + item + cross features) | `< 30 ms` | Precomputed feature cache / vectorized NumPy & pandas ops |
| LightGBM batch scoring (~200 candidates) | `< 40 ms` | Single batched `predict()` call on preloaded model |
| Post-processing (filters, MMR diversity, exploration) | `< 25 ms` | Lightweight in-memory filtering and vectorized similarity |
| JSON serialization & network overhead | `< 15 ms` | Fast Pydantic v2 serialization |
| **Total Estimated Latency** | **`~160 ms`** | **40 ms headroom under the 200 ms SLA** |

---

## 9. Windows Environment & Fallback Notes

On Windows (especially with newer Python versions such as Python 3.13/3.14), prebuilt binary wheels for **`faiss-cpu`** or **`lightgbm`** may occasionally fail to install via `pip` without C++ build tools.

- **Recommended Setup**: Use a dedicated **Python 3.11 or 3.12** virtual environment where official Windows wheels for `faiss-cpu`, `lightgbm`, and `pyarrow` are readily available.
- **FAISS Fallback**: If `faiss-cpu` cannot be installed on a local Windows machine, the candidate retrieval interface in `src/candidates/` will be abstracted behind a clean vector-index wrapper that can fall back to `scikit-learn`'s `NearestNeighbors(metric="cosine")` (or exact NumPy dot-product search for catalogs under 100k items) with zero changes to downstream ranking or API code.
- **LightGBM Fallback**: If `lightgbm` fails to build/install on Windows, the ranking module in `src/ranking/` can fall back to `scikit-learn`'s `HistGradientBoostingClassifier` (which implements the same histogram-based GBDT algorithm) until a compatible environment is used.
