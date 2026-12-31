# Ranking Training Dataset (`rank_train.parquet`)

This document explains how **Step 5** constructs the pointwise labeled dataset that the ML ranker (Step 6) will train on.

---

## 1. Pointwise Labeling Formulation

In **pointwise ranking**, each training example is a single `(user_id, item_id)` pair with a binary target:
- `label = 1` (**Positive**): The user added the item to `cart` or `purchase`d it in the future validation window (`val.parquet`), and had **not** already purchased it in `train.parquet`. We also record `positive_type` (`purchase` vs. `cart`) so downstream training can optionally up-weight purchases.
- `label = 0` (**Negative**): An item the user did **not** interact with in `train.parquet` and did **not** cart/purchase in `val.parquet`.

At inference time, the model predicts $P(\text{label} = 1 \mid \text{user}, \text{item}, \text{candidate scores})$ for every candidate and sorts candidates by predicted probability.

---

## 2. Why Features from `train` and Positives from `val`? (Zero Leakage)

- **Past -> Future Causality**: In production, we only know a user's *past* behavior (`train` features + `train`-built candidate scores) when predicting what they will *cart or purchase next* (`val` labels).
- **No Self-Target Leakage**: If positives came from `train.parquet`, features like `u_purchases`, `i_score`, and `cand_cooc_score` would already contain the target event itself, causing massive overfitting.
- **Test Set Untouched**: `test.parquet` is completely untouched in Step 5 and reserved for one-shot honest final evaluation after the model is trained.

---

## 3. Why Hard Negatives and a 1:4 Positive-to-Negative Ratio?

If we only sampled random negatives from the catalog, a model could easily tell them apart just by matching category or popularity—and would fail at serving time when it must rank **200 plausible candidates** against each other.

Instead, we sample **4 negatives per positive** (`1:4` ratio, configured in `config.yaml`) using a **hard negative mix**:

| Negative Type | Count / Positive | Why Include It? |
|---|---:|---|
| **`candidate`** | **2** | Drawn from the user's own Step 4 top-100 candidates (excluding train interactions & val positives). These are the **hardest** negatives—forcing the ranker to learn fine-grained distinctions beyond raw similarity. |
| **`same_category`** | **1** | Unseen item from the same category as the positive item. Prevents the model from lazily relying only on `category_match`. |
| **`popular`** | **1** | Unseen item from global top-50 popular items. Prevents the model from over-predicting popular blockbusters for every user. |

The **1:4 ratio** balances two competing needs: enough negative variety to calibrate decision boundaries without overwhelming the positive class (20% positive prevalence is well-balanced for GBDT models without extreme class-imbalance tricks).

---

## 4. Dataset Summary (`data/processed/rank_dataset_summary.json`)

- **Total rows**: `1,655` (`331` positives, `1,324` negatives, exact `1:4.00` ratio)
- **Positives**: `157` `purchase` + `174` `cart` (`45` pairs already purchased in train excluded)
- **Negatives**: `662` `candidate` + `331` `same_category` + `331` `popular` (`0` fallbacks needed)
- **Coverage**: `228` unique users, `295` unique items, `40` features
- **Positives in Top-100 Candidates**: `69.49%`
- **Sanity Checks**:
  - Avg `cand_cooc_score + cand_ann_score`: **Positives `15.4438`** vs. **Negatives `8.5415`**
  - Avg `category_match`: **Positives `57.70%`** vs. **Negatives `37.08%`**
  - Missing/Invalid values: `0` NaNs, `0` infs

---

## 5. Feature List (40 Features)

| Group | Features | Count |
|---|---|---:|
| **Candidate Source Features** (from Step 4 `generator.py`) | `cand_cooc_score`, `cand_ann_score`, `cand_popularity_score`, `cand_source_count`, `in_candidates_top100` | 5 |
| **User Numeric Features** (from `fs_users.parquet`) | `u_events`, `u_views`, `u_carts`, `u_purchases`, `u_score`, `u_unique_items`, `u_unique_categories`, `u_recency_days`, `u_active_days`, `u_purchase_rate`, `u_cart_rate`, `u_aov`, `u_total_spent`, `u_avg_price_viewed` | 14 |
| **Item Numeric Features** (from `fs_items.parquet`) | `price`, `i_events`, `i_views`, `i_carts`, `i_purchases`, `i_score`, `i_unique_users`, `i_popularity_rank`, `i_conversion_rate`, `i_cart_rate`, `i_recency_days` | 11 |
| **Fresh User-Item Cross Features** | `category_match`, `brand_match`, `price_gap_to_aov`, `price_ratio_to_aov`, `price_bucket_match` | 5 |
| **Categorical Features** (raw, to be encoded in Step 6) | `category`, `brand`, `price_bucket`, `u_top_category`, `u_top_brand` | 5 |
| **Total** | | **40** |
