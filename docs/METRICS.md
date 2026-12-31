# Evaluation Metrics & Validation Strategy

Evaluating a recommendation engine requires two complementary layers of metrics:
1. **Offline Metrics** — computed on historical logged data before deployment to compare candidate generators and ranking models safely.
2. **Online / Business Metrics** — measured in production (or A/B tests) to confirm that offline improvements translate into real user engagement and revenue.

---

## 1. Offline Metrics

Let $U$ be the set of test users, $R_u = [i_1, i_2, \dots, i_K]$ be the ordered top-$K$ recommendations produced for user $u$, and $T_u$ be the set of ground-truth relevant items the user actually interacted with (e.g., clicked, added to cart, or purchased) in the future test window.

### 1.1 Recall@K
- **In simple words**: Out of all the items the user actually liked in the test period, what fraction did our recommender successfully include in its top $K$ list?
- **Formula**:
  $$\text{Recall@K} = \frac{1}{|U|} \sum_{u \in U} \frac{|R_u \cap T_u|}{|T_u|}$$
- **When we use it**: Primarily to evaluate **Candidate Generation** (e.g., `Recall@200`). If a relevant item is missing from the candidate pool, the ranker can never recover it.

### 1.2 Precision@K
- **In simple words**: Out of the $K$ items we recommended, what fraction were actually relevant to the user?
- **Formula**:
  $$\text{Precision@K} = \frac{1}{|U|} \sum_{u \in U} \frac{|R_u \cap T_u|}{K}$$
- **When we use it**: To measure the **signal-to-noise ratio** of the final displayed list (e.g., `Precision@10` or `Precision@20`). Unlike Recall@K, it penalizes cluttering the top-$K$ with irrelevant items, though it does not care about rank order within the top $K$.

### 1.3 Mean Average Precision (MAP@K)
- **In simple words**: Measures both how many relevant items we found and how close to the top of the list we ranked them, averaged across all users.
- **Formula**:
  $$\text{AP@K}(u) = \frac{1}{\min(|T_u|, K)} \sum_{k=1}^{K} \text{Precision@k}(u) \cdot \mathbb{I}(i_k \in T_u)$$
  $$\text{MAP@K} = \frac{1}{|U|} \sum_{u \in U} \text{AP@K}(u)$$
  where $\mathbb{I}(i_k \in T_u) = 1$ if the item at rank $k$ is relevant, and $0$ otherwise.
- **When we use it**: To evaluate **binary relevance ranking** (relevant vs. not relevant) when top-of-list placement matters (e.g., Home Feed or Email click prediction).

### 1.4 Normalized Discounted Cumulative Gain (NDCG@K)
- **In simple words**: Measures ranking quality with **graded relevance** (e.g., `purchase > add_to_cart > click > view`) and gives higher weight to relevant items placed at the very top of the list via logarithmic position discounting.
- **Formula**:
  $$\text{DCG@K}(u) = \sum_{k=1}^{K} \frac{2^{\text{rel}_k} - 1}{\log_2(k + 1)}$$
  $$\text{NDCG@K}(u) = \frac{\text{DCG@K}(u)}{\text{IDCG@K}(u)}, \quad \text{NDCG@K} = \frac{1}{|U|} \sum_{u \in U} \text{NDCG@K}(u)$$
  where $\text{rel}_k$ is the graded relevance score of the item at rank $k$, and $\text{IDCG@K}(u)$ is the ideal (maximum possible) DCG obtained by sorting the user's relevant items in descending order of relevance.
- **When we use it**: **Primary offline metric for the LightGBM Ranking Layer** (`NDCG@10`, `NDCG@20`), because e-commerce events have graded intent (`view < click < add_to_cart < purchase`) and users inspect top positions much more than lower positions.

### Summary Table of Offline Metrics

| Metric | Order-Sensitive? | Supports Graded Relevance? | Primary Stage |
|---|---|---|---|
| **Recall@K** | No | No | Candidate Generation (`K=100, 200`) |
| **Precision@K** | No | No | Final Top-K Quality (`K=10, 20`) |
| **MAP@K** | Yes | No (Binary) | Ranking Evaluation (`K=10, 20`) |
| **NDCG@K** | Yes | Yes (Graded) | **Primary Ranking Metric** (`K=10, 20`) |

---

## 2. Online / Business Metrics

Offline metrics measure how well a model predicts historical logs, but they cannot capture novelty, UI layout effects, or long-term revenue impact. In production, we track:

### 2.1 Click-Through Rate (CTR)
- **Definition**: Percentage of recommended item impressions that result in a user click.
- **Formula**:
  $$\text{CTR} = \frac{\text{Number of Clicks on Recommendations}}{\text{Number of Recommendation Impressions}} \times 100\%$$
- **What it tells us**: Immediate relevance and visual/title appeal of recommendations (especially for Home Feed and Email).

### 2.2 Add-to-Cart (ATC) Rate
- **Definition**: Percentage of recommendation impressions (or clicks) that lead to an `add_to_cart` event.
- **Formula**:
  $$\text{ATC Rate} = \frac{\text{Number of Add-to-Cart Events from Recommendations}}{\text{Number of Recommendation Impressions}} \times 100\%$$
- **What it tells us**: Stronger purchase intent than clicks; helps guard against "clickbait" items that get clicks but no real buying interest. Critical for **Cart Cross-Sell** and **PDP**.

### 2.3 Conversion Rate (CVR)
- **Definition**: Percentage of recommendation impressions (or sessions exposed to recommendations) that result in a completed `purchase`.
- **Formula**:
  $$\text{Conversion Rate} = \frac{\text{Number of Purchases Attributed to Recommendations}}{\text{Number of Recommendation Impressions}} \times 100\%$$
- **What it tells us**: Direct business impact and revenue contribution of the recommendation engine.

---

## 3. Time-Based Train / Validation / Test Split (Preventing Data Leakage)

### Why We Do NOT Use Random Splitting
In standard tabular ML, a random 80/20 split is common. In a recommender system, **random splitting causes severe data leakage**:
1. **Future-to-Past Leakage**: A user's `purchase` on Day 20 could end up in the training set while their `view` on Day 15 ends up in the test set. The model would be "predicting the past using the future," which is impossible in production.
2. **Temporal Feature Leakage**: Item popularity, co-occurrence graphs, and user category averages computed across randomly split data would include future trends, artificially inflating offline Recall@K and NDCG@K.
3. **Broken Session Continuity**: Real-world recommendations always predict *future* user actions from *past* history.

### Our Chronological Split Protocol
We sort all events strictly by timestamp `ts` and partition along time boundaries:

```text
|------------- Train (70% earliest) -------------|--- Val (15%) ---|--- Test (15% latest) ---|
t_min                                         t_val             t_test                    t_max
```

1. **Train Set ($t < t_{\text{val}}$)**: Used to build the candidate indices (FAISS), compute historical user/item features, and fit the LightGBM ranker.
2. **Validation Set ($t_{\text{val}} \le t < t_{\text{test}}$)**: Used for hyperparameter tuning (`candidate_k`, LightGBM depth/learning rate, `diversity_lambda`) and early stopping. Features for validation users are computed strictly using events with $t < t_{\text{val}}$.
3. **Test Set ($t \ge t_{\text{test}}$)**: Held-out future window used **once** for final offline reporting (`Recall@K`, `Precision@K`, `MAP@K`, `NDCG@K`). Features and indices for test evaluation use only events with $t < t_{\text{test}}$.
4. **Cold-Start Slice Reporting**: In addition to overall metrics, we will separately evaluate warm users/items vs. new users/items that appear for the first time in the test window to validate our cold-start strategy.
