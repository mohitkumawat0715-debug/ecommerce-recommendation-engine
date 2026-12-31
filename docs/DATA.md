# Data Contracts, Sample Dataset & Chronological Split

This document defines the exact data contracts, synthetic dataset properties, and leak-free time-based split implemented in **Step 2**.

---

## 1. Data Contracts

### 1.1 `data/raw/events.csv`
Stores chronological user-item interaction logs.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `user_id` | `string` | Non-null, non-empty (`user_001` .. `user_500`) | Unique user identifier |
| `item_id` | `string` | Non-null, must exist in `items.csv` | Referenced product identifier |
| `event` | `string` | Strictly one of `{view, cart, purchase}` | User funnel action |
| `ts` | `datetime` | Valid timestamp (`YYYY-MM-DD HH:MM:SS`), non-null | Event timestamp |

### 1.2 `data/raw/items.csv`
Stores the product catalog used for content features, business filters, and UI display.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `item_id` | `string` | Unique, non-null (`item_001` .. `item_300`) | Primary product identifier |
| `title` | `string` | Non-null, non-empty | Product display title |
| `category` | `string` | Non-null, non-empty (6 categories) | Product category (`Electronics`, `Fashion`, `Home`, `Beauty`, `Sports`, `Books`) |
| `brand` | `string` | Non-null, non-empty | Brand name |
| `price` | `float` | Strictly `> 0` | Unit price in INR |
| `desc_text` | `string` | 1-2 lines of descriptive text | Product description for content embeddings |
| `tags` | `string` | Pipe-separated (`|`) keywords | Structured tags for similarity and filtering |

---

## 2. Sample 5 Rows Explanation

### Sample `events.csv` (first 5 rows)
```csv
user_id,item_id,event,ts
user_286,item_153,view,2025-11-01 00:00:34
user_024,item_142,view,2025-11-01 00:00:52
user_077,item_002,view,2025-11-01 00:05:49
user_392,item_240,view,2025-11-01 00:08:10
user_039,item_114,view,2025-11-01 00:12:26
```
- **What this shows**: Events are ordered chronologically by `ts`. Each row captures a single storefront action (`view`, `cart`, or `purchase`) linking an active user (`user_001`–`user_500`) to a valid catalog item (`item_001`–`item_300`). Downstream funnel events (`cart`, `purchase`) follow initial views with realistic time gaps, and users frequently revisit items in their preferred categories.

### Sample `items.csv` (first 5 rows)
```csv
item_id,title,category,brand,price,desc_text,tags
item_001,Sony Ultra Wireless Earbuds Series 1,Electronics,Sony,14329.0,"Sony Ultra Wireless Earbuds engineered for crisp daily performance and reliable battery life. Ideal for work, travel, and entertainment with a 1-year India warranty.",electronics|sony|wireless|bluetooth|audio|earbuds
item_002,Samsung Prime Bluetooth Speaker Series 1,Electronics,Samsung,17249.0,"Samsung Prime Bluetooth Speaker engineered for crisp daily performance and reliable battery life. Ideal for work, travel, and entertainment with a 1-year India warranty.",electronics|samsung|bluetooth|portable|audio|bass
item_003,boAt Studio Smartwatch Series 1,Electronics,boAt,23709.0,"boAt Studio Smartwatch engineered for crisp daily performance and reliable battery life. Ideal for work, travel, and entertainment with a 1-year India warranty.",electronics|boat|wearable|fitness|smartwatch|amoled
item_004,OnePlus Max Power Bank 20000mAh Series 1,Electronics,OnePlus,17919.0,"OnePlus Max Power Bank 20000mAh engineered for crisp daily performance and reliable battery life. Ideal for work, travel, and entertainment with a 1-year India warranty.",electronics|oneplus|charging|portable|fast-charge|usb-c
item_005,JBL Edge Mechanical Keyboard Series 1,Electronics,JBL,25599.0,"JBL Edge Mechanical Keyboard engineered for crisp daily performance and reliable battery life. Ideal for work, travel, and entertainment with a 1-year India warranty.",electronics|jbl|gaming|rgb|keyboard|usb
```
- **What this shows**: Every item has a unique `item_id`, realistic Indian retail `price` in INR (`> 0`), category/brand metadata, a 2-sentence `desc_text`, and pipe-delimited `tags` (`|`) that will feed content-based retrieval in later steps.

---

## 3. Time-Based Split Logic

All 20,000 events are sorted strictly by `ts` and partitioned chronologically using the 80th percentile cutoff $D$ and the median of the remaining 20%:

```text
2025-11-01 00:00:34                  2025-11-24 17:39:32   2025-11-27 18:19:38   2025-11-30 22:19:25
|==========================================|=====================|=====================|
|              TRAIN (80%)                 |      VAL (10%)      |     TEST (10%)      |
|             16,000 events                |    2,000 events     |    2,000 events     |
|==========================================|=====================|=====================|
                                           ^                     ^
                                    D (80th pct)           D_val (mid of rest)
                                  max(train) < min(val)   max(val) < min(test)
```

Processed outputs are stored in `data/processed/` as Parquet (`train.parquet`, `val.parquet`, `test.parquet`, `items.parquet`) along with `split_summary.json`.

---

## 4. Why Time-Based Split (and NOT Random Split)

1. **Prevents Future-to-Past Leakage**: A random split could place a user's `purchase` on Day 25 into the training set and their earlier `view` on Day 10 into the test set, letting the model "cheat" by predicting past behavior from future outcomes.
2. **Preserves Feature Integrity**: Popularity counts, co-occurrence graphs, and user category affinities must only be computed from events strictly before the prediction timestamp.
3. **Mirrors Production Reality**: In production, a recommender always predicts *future* interactions from *past* history. Evaluating on a strictly future test window ensures offline metrics (`Recall@K`, `NDCG@K`) realistically reflect deployment performance.
