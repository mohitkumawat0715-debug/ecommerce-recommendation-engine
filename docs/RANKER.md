# ML Ranking Layer — LightGBM LambdaMART (Step 6)

This document explains how **Step 6** trains our Learning-to-Rank model (`LightGBM LambdaMART`) on `data/processed/rank_train.parquet` and validates it against two baselines on held-out users.

> **Test Set Protection**: `test.parquet` is **never** read or evaluated in Step 6. All validation numbers below come from held-out users inside the Step 5 validation window; final end-to-end test evaluation is reserved for the final evaluation step.

---

## 1. LambdaMART Explained (Simple Words)

- **Standard classification** (e.g., logistic regression or binary cross-entropy) treats every `(user, item)` row independently and penalizes errors at rank 1 and rank 50 equally.
- **LambdaMART (`objective="lambdarank"`)** is a Gradient Boosted Decision Tree model designed specifically for **ranking**. Instead of just predicting 0 or 1, it looks at all candidate items for a single user **together as a group** and directly adjusts gradients ("lambdas") to maximize **NDCG**—putting much higher weight on swapping a relevant item into positions 1–5 than shuffling items at the bottom of the list.

### Why Group by `user_id`?
Ranking only makes sense **within a user's candidate list**—we care whether Item A ranks above Item B for *User 231*, not whether User 231's score is higher than User 143's score. Passing `group = rows_per_user` tells LightGBM which rows compete against each other.

### Why Graded Relevance (`purchase = 2`, `cart = 1`, `negative = 0`)?
A completed `purchase` is a stronger positive outcome than an `add_to_cart` alone. Graded relevance lets LambdaMART learn to place likely purchases even higher than cart-only items, which is directly rewarded by **NDCG@5** and **NDCG@10**.

---

## 2. User-Level Validation Strategy

`rank_train.parquet` contains `1,655` rows across `228` users.
- We split **by user** (not by row) with fixed seed `42`:
  - **Train**: `182` users (`1,310` rows, ~80%)
  - **Held-out Validation**: `46` users (`345` rows, ~20%)
- Zero user overlap between train and validation guarantees we measure generalization to **unseen users**.
- Early stopping (`early_stopping_rounds = 50`, `max_rounds = 500`) selected **`best_iteration = 45`**.
- After evaluating on the 46 held-out users, the final production model (`data/processed/lgb_ranker.txt`) is retrained on **100% of `rank_train.parquet`** (`1,655` rows) for `45` rounds.

---

## 3. Baseline vs. LightGBM Validation Results

Evaluated on the **46 held-out users** (every user has at least 1 positive; graded relevance for NDCG, `label=1` for Precision and MAP):

| Model / Ranking Method | NDCG@5 | NDCG@10 | Precision@5 | Precision@10 | MAP |
|---|---:|---:|---:|---:|---:|
| **A) Popularity only** (`i_score` desc) | 0.5872 | 0.6386 | 0.2217 | 0.1391 | 0.5188 |
| **B) Candidate score only** (`cand_cooc + cand_ann` desc) | 0.6064 | 0.6440 | **0.2435** | 0.1435 | 0.5445 |
| **C) LightGBM LambdaMART** | **0.6791** | **0.7158** | 0.2391 | **0.1457** | **0.6154** |

### Honest Takeaway
- LightGBM LambdaMART **beats both baselines substantially** on our primary ranking objectives: **NDCG@5** (`+0.0727` over Candidate Score, `+0.0919` over Popularity), **NDCG@10** (`+0.0718` over Candidate Score), **MAP** (`+0.0709`), and **Precision@10**.
- On `Precision@5` (binary top-5 count ignoring rank order and purchase vs. cart grade), Candidate Score (`0.2435`) is slightly ahead of LightGBM (`0.2391`) by ~1 item across 46 users, while LightGBM places higher-grade purchases much closer to position 1 (driving the large NDCG@5 and MAP gains).

---

## 4. Top Features by Gain Importance

| Rank | Feature | Gain | What It Means for Ranking |
|---:|---|---:|---|
| 1 | `cand_cooc_score` | 1018.63 | Strongest behavioral signal—items frequently co-interacted with the user's top history. |
| 2 | `brand` | 914.34 | Captures brand-level conversion appeal and user-brand affinity. |
| 3 | `cand_ann_score` | 344.98 | Content similarity from TF-IDF + FAISS ANN matching the user's past items. |
| 4 | `i_conversion_rate` | 329.86 | Item's historical view-to-purchase efficiency in train. |
| 5 | `in_candidates_top100` | 290.45 | Binary confirmation that the item cleared the multi-source candidate pool. |
| 6 | `i_recency_days` | 281.04 | Freshly active items rank higher than stale catalog items. |
| 7 | `price_gap_to_aov` | 259.23 | Affordability fit relative to the user's typical spending level. |
| 8 | `i_cart_rate` | 252.91 | How often product views turn into shopping carts. |
| 9 | `u_avg_price_viewed` | 244.29 | User's browsing price tier. |
| 10 | `u_purchase_rate` | 226.04 | Baseline buying propensity of the user. |
