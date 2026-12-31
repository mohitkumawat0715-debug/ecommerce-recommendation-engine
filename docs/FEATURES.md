# Implicit Feedback & Feature Store Documentation

This document explains how raw interaction logs from **`data/processed/train.parquet`** are converted into implicit feedback signals and aggregated into three leak-free feature tables (`fs_users.parquet`, `fs_items.parquet`, `fs_user_item.parquet`).

> **Leakage Rule**: Every feature in Step 3 is computed **strictly from `train.parquet`**, using `reference_ts = max(train.ts)` (`2025-11-24 17:39:32`) for recency. Validation and test events are never touched.

> **Note on Text Embeddings**: Step 3 contains **pure behavioral and catalog aggregates only**. TF-IDF / text representations of `title`, `desc_text`, and `tags` will be built in **Step 4 (Candidate Generation)** to power content-based similar-item retrieval.

---

## 1. Implicit Feedback Explained (Simple Words)

In e-commerce, most users never leave star ratings. Instead, we observe **implicit feedback** — actions that naturally reflect increasing levels of buying intent:

| Event | Implicit Weight (`config.yaml`) | Why This Weight? |
|---|---:|---|
| `view` | **1** | Low-friction browsing signal; indicates curiosity or initial interest. |
| `cart` | **3** | Strong mid-funnel intent; the user actively shortlisted the item to buy. |
| `purchase` | **5** | Strongest confirmation of preference; the user actually spent money on the item. |

Assigning `purchase = 5` vs. `view = 1` ensures that one completed purchase carries more preference weight than casual browsing, allowing downstream models to distinguish high-intent buyers from window shoppers.

---

## 2. Feature Dictionary

| Feature | Table | Meaning | Why Ranking Needs It |
|---|---|---|---|
| `user_id` | `fs_users` | Unique user identifier | Join key for user-level lookup |
| `u_events` | `fs_users` | Total train interactions by the user | Separates power shoppers from light/cold-start users |
| `u_views` | `fs_users` | Total `view` events by the user | Measures browsing volume |
| `u_carts` | `fs_users` | Total `cart` events by the user | Captures mid-funnel shopping intensity |
| `u_purchases` | `fs_users` | Total `purchase` events by the user | Identifies proven buyers |
| `u_score` | `fs_users` | Sum of implicit weights (`1*view + 3*cart + 5*purchase`) | Single overall engagement strength metric for the user |
| `u_unique_items` | `fs_users` | Count of distinct items interacted with | Distinguishes broad explorers from repeat-item viewers |
| `u_unique_categories` | `fs_users` | Count of distinct categories interacted with | Helps ranker balance single-category focus vs. cross-category discovery |
| `u_last_ts` | `fs_users` | Timestamp of user's latest train event | Reference point for recency & leakage verification |
| `u_recency_days` | `fs_users` | Days since user's last event relative to `max(train.ts)` | Recently active users have fresher, higher-confidence intent |
| `u_active_days` | `fs_users` | Distinct calendar dates user was active | Captures habitual repeat visits vs. one-day bursts |
| `u_purchase_rate` | `fs_users` | `u_purchases / u_events` | Baseline conversion propensity of the user |
| `u_cart_rate` | `fs_users` | `u_carts / u_events` | Baseline add-to-cart propensity of the user |
| `u_aov` | `fs_users` | Average price of user's purchased items (`0` if none) | Captures user's spending power / price comfort zone |
| `u_total_spent` | `fs_users` | Total INR spent on purchased items (`0` if none) | Identifies high-LTV shoppers |
| `u_top_category` | `fs_users` | Category with highest `u_score` for the user | Primary taste profile for category affinity matching |
| `u_top_brand` | `fs_users` | Brand with highest `u_score` for the user | Brand loyalty signal |
| `u_avg_price_viewed` | `fs_users` | Mean price of items viewed by the user | Fallback price affinity for users with zero purchases |
| `item_id` | `fs_items` | Unique product identifier | Join key for item-level lookup |
| `category` | `fs_items` | Product category | Used for category matching, filtering, and diversity caps |
| `brand` | `fs_items` | Product brand | Used for brand affinity and filtering |
| `price` | `fs_items` | Product price in INR | Direct affordability signal for ranking and price filters |
| `price_bucket` | `fs_items` | `budget` (`<1000`), `mid` (`1000–5000`), `premium` (`5000–20000`), `luxury` (`>20000`) | Coarse price-tier feature for tree splits |
| `i_events` | `fs_items` | Total train interactions on this item | Raw item traffic volume |
| `i_views` | `fs_items` | Total `view` events on this item | Exposure / discovery volume |
| `i_carts` | `fs_items` | Total `cart` events on this item | Shortlist demand signal |
| `i_purchases` | `fs_items` | Total `purchase` events on this item | Proven sales track record |
| `i_score` | `fs_items` | Sum of implicit weights on this item | Weighted item popularity score |
| `i_unique_users` | `fs_items` | Distinct users who interacted with this item | Broad appeal vs. single-user repeat views |
| `i_popularity_rank` | `fs_items` | Rank by `i_score` descending (`1` = most popular) | Strong prior for ranking and cold-start popularity fallback |
| `i_conversion_rate` | `fs_items` | `i_purchases / i_views` (`0` if `i_views=0`) | Measures how effectively views turn into purchases |
| `i_cart_rate` | `fs_items` | `i_carts / i_views` (`0` if `i_views=0`) | Measures how compelling the product page is |
| `i_last_ts` | `fs_items` | Timestamp of item's latest train event (nullable if unseen) | Tracks freshness of item demand |
| `i_recency_days` | `fs_items` | Days since item's last event (`999.0` if unseen) | Distinguishes currently trending items from stale items |
| `user_id`, `item_id` | `fs_user_item` | Composite pair key | Identifies specific historical user-item relationship |
| `ui_events` | `fs_user_item` | Total interactions between this user and item | Captures repeat interest in a specific product |
| `ui_views` | `fs_user_item` | Number of times user viewed this item | Repeated views signal strong unresolved purchase intent |
| `ui_carts` | `fs_user_item` | Number of times user carted this item | Abandoned-cart signal (very high intent for Email/Home) |
| `ui_purchases` | `fs_user_item` | Number of times user purchased this item | Direct purchase history for this pair |
| `ui_score` | `fs_user_item` | Sum of implicit weights for this user-item pair | Pair-level affinity intensity |
| `ui_last_ts` | `fs_user_item` | Latest timestamp for this user-item pair | Used for recency and leakage verification |
| `ui_recency_days` | `fs_user_item` | Days since user last interacted with this item | Recent views/carts are much more actionable than old ones |
| `ui_has_purchased` | `fs_user_item` | Boolean (`True` if `ui_purchases > 0`) | Powers the post-processing already-purchased filter |
| `category_match` | `fs_user_item` | `1` if `item.category == u_top_category` else `0` | Explicit cross-feature measuring category alignment |
| `brand_match` | `fs_user_item` | `1` if `item.brand == u_top_brand` else `0` | Explicit cross-feature measuring brand loyalty match |
| `price_diff_ratio` | `fs_user_item` | `item.price / (u_aov if u_aov > 0 else u_avg_price_viewed)` | Measures whether the item fits the user's typical price range |
