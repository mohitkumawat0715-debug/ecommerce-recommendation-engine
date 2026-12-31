# Candidate Generation (Co-occurrence + TF-IDF ANN + Popularity)

This document explains the **Step 4** multi-source candidate generation layer. Its job is to narrow the full product catalog down to `50–200` plausible candidate items per request, each tagged with its retrieval `source`, `source_score`, and human-readable `reason`.

> **Leakage Rule**: All candidate indices (`cooccurrence.parquet`, `tfidf_matrix.npz`, `fs_items.parquet`) are built strictly from `train.parquet` and `items.parquet`. `val.parquet` is used **only** at the end in `evaluate_candidates.py` to measure Candidate Recall@K.

---

## 1. The Three Candidate Sources (In Simple Words)

| Source | Module | How It Works | What It Is Best At |
|---|---|---|---|
| **A. Item-Item Co-occurrence** | `src/candidates/cooccurrence.py` | Counts how many distinct users interacted with both Item A and Item B in `train.parquet`, normalized with cosine similarity. | Capturing real shopping behavior and cross-product affinities (*"users who viewed/bought X also interacted with Y"*). |
| **B. TF-IDF + ANN (Content)** | `src/candidates/content_ann.py` | Turns each item's `title + category + brand + tags + desc_text` into an L2-normalized TF-IDF vector and finds nearest neighbors via cosine similarity. | Finding visually/functionally similar alternatives on PDPs and solving **new-item cold-start** (works even with zero clicks). |
| **C. Popular-Per-Category** | `src/candidates/popularity.py` | Ranks items by train `i_score` globally or within a user's `u_top_category`. | Solving **new-user cold-start** and ensuring candidate lists are always filled even for sparse users. |

---

## 2. Why Multiple Sources?

Relying on a single source has blind spots:
- **Co-occurrence alone** fails on brand-new or niche items with few interactions (item cold-start).
- **Content TF-IDF alone** misses complementary items that look different in text (e.g., a *Coffee Mug Set* frequently bought alongside a *Memory Foam Pillow* or *Electric Kettle* in Home).
- **Popularity alone** is not personalized and over-exposes head items.

Merging all three sources gives the downstream **ML Ranker (Step 5)** a high-recall, diverse pool where items confirmed by *both* behavior and text receive the strongest combined signal (`reason = "similar_and_bought_together"`).

---

## 3. Why Cosine Normalization in Co-occurrence?

Raw `co_count(a, b)` is heavily biased toward blockbusters: a super-popular item appears alongside almost everything simply because everyone clicks it.

We normalize with **cosine similarity**:
$$\text{sim}(a, b) = \frac{\text{co\_count}(a, b)}{\sqrt{\text{users}(a) \cdot \text{users}(b)}}$$

Dividing by $\sqrt{\text{users}(a) \cdot \text{users}(b)}$ penalizes universally popular items and rewards pairs that genuinely share a high proportion of their audience. We also enforce `co_count >= 2` (configured in `config.yaml`) to filter out noisy one-off coincidences.

---

## 4. ANN Engine: FAISS vs. scikit-learn Fallback

- **Active Engine**: **`faiss`** (`faiss-cpu 1.16.1`, `IndexFlatIP` on L2-normalized TF-IDF vectors). Inner product on L2-normalized vectors equals exact cosine similarity while supporting fast vector search.
- **Fallback Design**: `src/candidates/content_ann.py` wraps `import faiss` in a `try/except ImportError`. If run in an environment where `faiss-cpu` is unavailable, it transparently falls back to `sklearn.neighbors.NearestNeighbors(metric="cosine")` with the exact same `ann_similar(item_id, k)` interface.

---

## 5. What Candidate Recall@K Means

Candidate generation is the **recall stage** of a two-stage recommender:
$$\text{Recall@K} = \frac{\text{Hits in Top-}K\text{ Candidates}}{\text{Total Ground-Truth Validation Purchases}}$$

If a user's future purchase is missing from the candidate pool, the ML ranker in Step 5 can never rank it at the top. Therefore, candidate generation optimizes for high **Recall@50 / Recall@100** and strong **Catalog Coverage**, while precise top-20 ordering is deferred to the ranking layer.

### Step 4 Validation Results (`data/processed/candidate_summary.json`)
- **ANN Engine**: `faiss` (`IndexFlatIP`)
- **Co-occurrence**: `14,030` pairs (`46.77` avg neighbours/item)
- **TF-IDF**: vocabulary size `2,011`, matrix shape `(300, 2011)`
- **Validation Purchases Evaluated**: `186` user-item purchase pairs across `144` users
- **Candidate Recall@50**: `0.4839` (`90 / 186`)
- **Candidate Recall@100**: `0.6075` (`113 / 186`)
- **Catalog Coverage**: `100.00%` (`300 / 300` items)
