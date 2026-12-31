"""Step 7: FastAPI Online Serving Service with Multi-Source Fusion & Post-Processing.

Run locally with:
    uvicorn src.api.app:app --host 127.0.0.1 --port 8000

All artifacts (catalog, feature store, co-occurrence, TF-IDF + FAISS, LightGBM model)
are loaded ONCE at startup via FastAPI lifespan. Missing artifacts fail loudly.
"""

from collections import defaultdict
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
from pydantic import BaseModel, Field
import yaml

from src.candidates.content_ann import _load_ann_state, ann_similar_text, get_ann_engine_info
from src.candidates.cooccurrence import _load_cooc_cache, cooccurrence_similar
from src.candidates.generator import score_user_candidates, similar_items
from src.postprocess.mmr import build_tfidf_sim_submatrix, mmr_rerank
from src.postprocess.postprocess import apply_postprocess
from src.ranking.features import build_features
from src.ranking.predict import load_ranker_artifacts, predict_scores
from src.ranking.scoring import compute_blended_scores

logger = logging.getLogger("recommender.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

CONFIG_PATH = Path("config.yaml")


class ServingState:
    """In-memory singleton holding all preloaded serving artifacts."""

    def __init__(self) -> None:
        self.loaded: bool = False
        self.cfg: Dict[str, Any] = {}
        self.items_df: pd.DataFrame = pd.DataFrame()
        self.fs_users: pd.DataFrame = pd.DataFrame()
        self.fs_items: pd.DataFrame = pd.DataFrame()
        self.fs_user_item: pd.DataFrame = pd.DataFrame()
        self.items_by_id: Dict[str, Dict[str, Any]] = {}
        self.users_by_id: Dict[str, Dict[str, Any]] = {}
        self.purchased_by_user: Dict[str, Set[str]] = {}
        self.interacted_by_user: Dict[str, Set[str]] = {}
        self.item_norm_pop: Dict[str, float] = {}
        self.popular_pool: List[Dict[str, Any]] = []
        self.valid_categories: List[str] = []
        self.ann_engine: str = "unknown"
        self.model_loaded: bool = False

    def load_all(self, config_path: Path = CONFIG_PATH) -> None:
        """Load every required artifact once at startup; fail loudly if any file is missing."""
        if not config_path.exists():
            raise FileNotFoundError(f"Missing required config file: {config_path}")

        with config_path.open("r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        paths = self.cfg["paths"]
        required_files = [
            "processed_items",
            "fs_users",
            "fs_items",
            "fs_user_item",
            "cooccurrence",
            "tfidf_matrix",
            "item_index",
            "lgb_ranker",
            "ranker_feature_list",
            "ranker_category_mappings",
        ]
        for key in required_files:
            p = Path(paths[key])
            if not p.exists():
                raise FileNotFoundError(f"Missing required serving artifact ({key}): {p}")

        self.items_df = pd.read_parquet(paths["processed_items"])
        self.fs_users = pd.read_parquet(paths["fs_users"])
        self.fs_items = pd.read_parquet(paths["fs_items"])
        self.fs_user_item = pd.read_parquet(
            paths["fs_user_item"], columns=["user_id", "item_id", "ui_has_purchased"]
        )

        # Warm up candidate & ranker caches once at startup
        _load_cooc_cache(config_path)
        _load_ann_state(config_path)
        self.ann_engine = get_ann_engine_info()["engine"]
        load_ranker_artifacts(config_path)
        self.model_loaded = True

        # Build fast O(1) lookup dictionaries
        self.items_by_id = {
            str(row.item_id): {
                "item_id": str(row.item_id),
                "title": str(row.title),
                "category": str(row.category),
                "brand": str(row.brand),
                "price": float(row.price),
                "desc_text": str(row.desc_text),
                "tags": str(row.tags),
            }
            for row in self.items_df.itertuples(index=False)
        }

        self.users_by_id = {
            str(row.user_id): {
                "user_id": str(row.user_id),
                "cold_start": False,
                "u_top_category": str(row.u_top_category),
                "u_top_brand": str(row.u_top_brand),
                "u_purchases": int(row.u_purchases),
                "u_aov": round(float(row.u_aov), 2),
                "u_recency_days": round(float(row.u_recency_days), 2),
                "u_events": int(row.u_events),
                "u_score": float(row.u_score),
            }
            for row in self.fs_users.itertuples(index=False)
        }

        purchased: Dict[str, Set[str]] = defaultdict(set)
        interacted: Dict[str, Set[str]] = defaultdict(set)
        for row in self.fs_user_item.itertuples(index=False):
            uid = str(row.user_id)
            iid = str(row.item_id)
            interacted[uid].add(iid)
            if bool(row.ui_has_purchased):
                purchased[uid].add(iid)
        self.purchased_by_user = dict(purchased)
        self.interacted_by_user = dict(interacted)

        max_i_score = float(self.fs_items["i_score"].max()) if len(self.fs_items) > 0 else 1.0
        self.item_norm_pop = {
            str(row.item_id): (float(row.i_score) / max_i_score if max_i_score > 0 else 0.0)
            for row in self.fs_items.itertuples(index=False)
        }

        # Pre-sorted global popular pool enriched with item metadata for exploration
        pop_sorted = self.fs_items.sort_values(["i_score", "item_id"], ascending=[False, True])
        self.popular_pool = [
            {
                "item_id": str(row.item_id),
                "title": self.items_by_id[str(row.item_id)]["title"],
                "category": str(row.category),
                "brand": str(row.brand),
                "price": float(row.price),
                "score": round(float(self.item_norm_pop[str(row.item_id)]), 4),
                "reason": "exploration",
                "sources": ["exploration"],
            }
            for row in pop_sorted.itertuples(index=False)
            if str(row.item_id) in self.items_by_id
        ]

        self.valid_categories = sorted(self.items_df["category"].astype(str).unique().tolist())

        self.loaded = True
        logger.info(
            "All artifacts loaded: items=%d, users=%d, ann_engine=%s, model_loaded=%s",
            len(self.items_by_id),
            len(self.users_by_id),
            self.ann_engine,
            self.model_loaded,
        )


state = ServingState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.load_all(CONFIG_PATH)
    yield


app = FastAPI(
    title="E-Commerce Product Recommendation Engine API",
    version="1.0.0",
    description="Real-time multi-source candidate fusion, LightGBM LambdaMART ranking, and post-processing.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, Any]:
    """Service health and loaded artifact summary."""
    return {
        "status": "ok" if state.loaded else "degraded",
        "model_loaded": state.model_loaded,
        "items_count": len(state.items_by_id),
        "users_count": len(state.users_by_id),
        "ann_engine": state.ann_engine,
    }


@app.get("/recommend")
def recommend(
    user_id: str = Query(..., min_length=1, description="Target user ID"),
    k: Optional[int] = Query(default=None, ge=1, le=100, description="Number of items to return"),
    explore: Optional[float] = Query(
        default=None, ge=0.0, le=0.5, description="Fraction of slots for exploration (0 to 0.5)"
    ),
    seed: int = Query(default=42, description="Random seed for reproducible exploration"),
    category: Optional[str] = Query(default=None, description="Optional category filter"),
    max_price: Optional[float] = Query(default=None, gt=0.0, description="Optional max INR price filter"),
    landing_category: Optional[str] = Query(
        default=None,
        description="Optional landing category intent for cold/new visitors (ignored for known users).",
    ),
    mmr_lambda: Optional[float] = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional MMR diversity trade-off (0..1); off by default.",
    ),
) -> Dict[str, Any]:
    """Home feed personalized recommendations: candidates -> shared features -> LightGBM -> postprocess."""
    t0 = perf_counter()

    cfg = state.cfg
    top_k = int(k) if k is not None else int(cfg["top_k"])
    candidate_k = int(cfg["candidate_k"])
    explore_eps = (
        float(explore)
        if explore is not None
        else float(cfg["exploration"]["exploration_epsilon"])
    )
    div_cfg = cfg["diversity"]
    price_thresholds = cfg["feature_store"]["price_buckets"]

    uid = str(user_id)
    cold_start = uid not in state.users_by_id

    # Part 1 (Step 10): Cold user with category intent (known user ignores landing_category)
    if cold_start and landing_category is not None:
        if landing_category not in state.valid_categories:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid landing_category '{landing_category}'. "
                    f"Valid categories: {state.valid_categories}"
                ),
            )
        cat_popular = [
            {
                "item_id": p["item_id"],
                "title": p["title"],
                "category": p["category"],
                "brand": p["brand"],
                "price": p["price"],
                "score": p["score"],
                "reason": "popular_in_category",
                "sources": ["popularity"],
            }
            for p in state.popular_pool
            if p["category"] == landing_category
            and (max_price is None or float(p["price"]) <= max_price)
        ][:top_k]
        for idx, it in enumerate(cat_popular, start=1):
            it["rank"] = idx
        latency_ms = round((perf_counter() - t0) * 1000.0, 2)
        return {
            "user_id": uid,
            "cold_start": True,
            "intent_category": landing_category,
            "k": len(cat_popular),
            "latency_ms": latency_ms,
            "candidate_count": len(cat_popular),
            "items": cat_popular,
        }

    # 1. Multi-source candidate generation (top candidate_k=200)
    top_cands, cand_lookup = score_user_candidates(
        user_id=uid, top_k=candidate_k, config_path=CONFIG_PATH
    )
    cand_item_ids = [c["item_id"] for c in top_cands]

    # 2. Shared feature building (exact same logic as Step 5, zero train/serve skew)
    feat_df = build_features(
        user_id=uid,
        item_ids=cand_item_ids,
        cand_lookup=cand_lookup,
        fs_users=state.fs_users,
        fs_items=state.fs_items,
        item_norm_pop=state.item_norm_pop,
        price_thresholds=price_thresholds,
    )

    # 3. LightGBM LambdaMART batch scoring + configured rank-norm blend (Step 9.1)
    lgb_scores = predict_scores(feat_df, config_path=CONFIG_PATH)
    blend_cfg = cfg.get("scoring", {}).get("blend_weights", {"lgb": 1.0, "candidate": 0.0, "popularity": 0.0})
    cand_scores = [float(c["source_score"]) for c in top_cands]
    pop_scores = [float(state.item_norm_pop.get(str(c["item_id"]), 0.0)) for c in top_cands]
    scores = compute_blended_scores(
        lgb_scores,
        cand_scores,
        pop_scores,
        w_lgb=float(blend_cfg["lgb"]),
        w_cand=float(blend_cfg["candidate"]),
        w_pop=float(blend_cfg["popularity"]),
    )

    ranked_list: List[Dict[str, Any]] = []
    for cand, score in zip(top_cands, scores):
        iid = str(cand["item_id"])
        meta = state.items_by_id.get(iid)
        if meta is None:
            continue
        ranked_list.append(
            {
                "item_id": iid,
                "title": meta["title"],
                "category": meta["category"],
                "brand": meta["brand"],
                "price": meta["price"],
                "score": round(float(score), 4),
                "reason": "popular_cold_start" if cold_start else str(cand["reason"]),
                "sources": list(cand["sources"]),
            }
        )

    ranked_list.sort(key=lambda r: (-r["score"], r["item_id"]))

    # Optional Part 4 (Step 10): MMR re-ranking over top-50 (OFF by default)
    if mmr_lambda is not None and len(ranked_list) > 1:
        top50 = ranked_list[:50]
        sim_mat = build_tfidf_sim_submatrix([x["item_id"] for x in top50], config_path=CONFIG_PATH)
        ranked_list = mmr_rerank(top50, sim_mat, k=len(top50), mmr_lambda=float(mmr_lambda)) + ranked_list[50:]

    # 4. Post-processing (already-purchased filter, optional filters, diversity caps, exploration)
    final_items, _pp_meta = apply_postprocess(
        ranked_items=ranked_list,
        k=top_k,
        purchased_items=state.purchased_by_user.get(uid, set()),
        interacted_items=state.interacted_by_user.get(uid, set()),
        popular_pool=state.popular_pool,
        explore=explore_eps,
        seed=seed,
        category_filter=category,
        max_price=max_price,
        max_per_category_ref=int(div_cfg["max_items_per_category"]),
        max_per_brand_ref=int(div_cfg["max_items_per_brand"]),
        reference_k=int(div_cfg["reference_k"]),
        apply_diversity=bool(div_cfg.get("enabled", True)),
    )

    latency_ms = round((perf_counter() - t0) * 1000.0, 2)
    return {
        "user_id": uid,
        "cold_start": cold_start,
        "k": len(final_items),
        "latency_ms": latency_ms,
        "candidate_count": len(top_cands),
        "items": final_items,
    }


class ColdItemRequest(BaseModel):
    """Payload for day-1 cold item content-only similarity lookup."""

    title: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    brand: str = Field(..., min_length=1)
    price: float = Field(..., gt=0.0)
    k: int = Field(default=8, ge=1, le=50)


@app.post("/cold-item/similar")
def cold_item_similar(req: ColdItemRequest) -> Dict[str, Any]:
    """Step 10 (Part 2): Day-1 content-only similar items for a brand-new product."""
    t0 = perf_counter()
    query_text = f"{req.title} {req.category} {req.brand}"
    matches = ann_similar_text(query_text, k=req.k, config_path=CONFIG_PATH)

    items_out = []
    for rank_idx, (iid, sim) in enumerate(matches, start=1):
        meta = state.items_by_id[iid]
        items_out.append(
            {
                "rank": rank_idx,
                "item_id": iid,
                "title": meta["title"],
                "category": meta["category"],
                "brand": meta["brand"],
                "price": meta["price"],
                "similarity": round(float(sim), 4),
                "reason": "cold_item_content_match",
                "sources": ["content_ann"],
            }
        )

    return {
        "input_item": req.model_dump(),
        "k": len(items_out),
        "latency_ms": round((perf_counter() - t0) * 1000.0, 2),
        "items": items_out,
        "suggested_exploration_slot": {
            "exploration_boost": True,
            "note": (
                "Inject into similar panels of top match with epsilon exploration "
                "until interactions build"
            ),
        },
    }


@app.get("/session-recommend")
def session_recommend(
    item_ids: str = Query(..., min_length=1, description="Comma-separated viewed item IDs (last = most recent)"),
    k: int = Query(default=10, ge=1, le=50, description="Number of session recommendations"),
) -> Dict[str, Any]:
    """Step 10 (Part 3): Recency-weighted session-based recommendations (last item = 1.0)."""
    t0 = perf_counter()
    raw_ids = [x.strip() for x in item_ids.split(",") if x.strip()]
    valid_ids: List[str] = []
    skipped_items: List[str] = []
    for iid in raw_ids:
        if iid in state.items_by_id:
            valid_ids.append(iid)
        else:
            skipped_items.append(iid)

    if not valid_ids:
        raise HTTPException(
            status_code=400,
            detail=f"No valid catalog items found in item_ids. Skipped unknown items: {skipped_items}",
        )

    # Recency weights from most recent (last) backward: 1.0, 0.7, 0.5, 0.3, 0.2, 0.1...
    recency_schedule = [1.0, 0.7, 0.5, 0.3, 0.2, 0.1]
    session_set = set(valid_ids)
    agg_scores: Dict[str, float] = defaultdict(float)
    agg_sources: Dict[str, Set[str]] = defaultdict(set)

    for rev_pos, iid in enumerate(reversed(valid_ids)):
        w = recency_schedule[rev_pos] if rev_pos < len(recency_schedule) else 0.1
        sims = similar_items(iid, k=50, config_path=CONFIG_PATH)
        for nbr in sims:
            cand_id = nbr["item_id"]
            if cand_id in session_set:
                continue
            agg_scores[cand_id] += w * float(nbr["source_score"])
            agg_sources[cand_id].update(nbr["sources"])

    ranked = sorted(agg_scores.items(), key=lambda x: (-x[1], x[0]))[:k]
    items_out = []
    for rank_idx, (iid, score) in enumerate(ranked, start=1):
        meta = state.items_by_id[iid]
        items_out.append(
            {
                "rank": rank_idx,
                "item_id": iid,
                "title": meta["title"],
                "category": meta["category"],
                "brand": meta["brand"],
                "price": meta["price"],
                "score": round(float(score), 4),
                "reason": "based_on_recent_views",
                "sources": sorted(agg_sources[iid]),
            }
        )

    return {
        "session_items": valid_ids,
        "skipped_items": skipped_items,
        "k": len(items_out),
        "latency_ms": round((perf_counter() - t0) * 1000.0, 2),
        "items": items_out,
    }


@app.get("/similar/{item_id}")
def get_similar(
    item_id: str,
    k: int = Query(default=20, ge=1, le=100, description="Number of similar items"),
) -> Dict[str, Any]:
    """PDP 'Similar items' using Step 4 merged co-occurrence + FAISS ANN scores."""
    t0 = perf_counter()
    if item_id not in state.items_by_id:
        raise HTTPException(status_code=404, detail=f"Item '{item_id}' not found in catalog.")

    sims = similar_items(item_id=item_id, k=k, config_path=CONFIG_PATH)
    items_out = []
    for rank_idx, rec in enumerate(sims, start=1):
        meta = state.items_by_id[rec["item_id"]]
        items_out.append(
            {
                "rank": rank_idx,
                "item_id": rec["item_id"],
                "title": meta["title"],
                "category": meta["category"],
                "brand": meta["brand"],
                "price": meta["price"],
                "score": round(float(rec["source_score"]), 4),
                "reason": rec["reason"],
                "sources": list(rec["sources"]),
            }
        )

    return {
        "seed_item_id": item_id,
        "k": len(items_out),
        "latency_ms": round((perf_counter() - t0) * 1000.0, 2),
        "items": items_out,
    }


@app.get("/cross-sell")
def cross_sell(
    item_ids: str = Query(..., min_length=1, description="Comma-separated cart item IDs"),
    k: int = Query(default=10, ge=1, le=50, description="Number of cross-sell items"),
) -> Dict[str, Any]:
    """Cart cross-sell: aggregate co-occurrence neighbours across cart items, excluding cart."""
    t0 = perf_counter()
    cart_ids = [x.strip() for x in item_ids.split(",") if x.strip()]
    cart_set = set(cart_ids)

    agg_scores: Dict[str, float] = defaultdict(float)
    for cid in cart_ids:
        for nbr_id, sim in cooccurrence_similar(cid, k=50, config_path=CONFIG_PATH):
            if nbr_id in cart_set:
                continue
            agg_scores[nbr_id] += float(sim)

    ranked = sorted(agg_scores.items(), key=lambda x: (-x[1], x[0]))[:k]
    items_out = []
    for rank_idx, (iid, score) in enumerate(ranked, start=1):
        meta = state.items_by_id.get(iid)
        if meta is None:
            continue
        items_out.append(
            {
                "rank": rank_idx,
                "item_id": iid,
                "title": meta["title"],
                "category": meta["category"],
                "brand": meta["brand"],
                "price": meta["price"],
                "score": round(float(score), 4),
                "reason": "frequently_bought_together",
                "sources": ["cooccurrence"],
            }
        )

    return {
        "cart_item_ids": cart_ids,
        "k": len(items_out),
        "latency_ms": round((perf_counter() - t0) * 1000.0, 2),
        "items": items_out,
    }


@app.get("/users/{user_id}/profile")
def user_profile(user_id: str) -> Dict[str, Any]:
    """Return user's train profile or a graceful cold_start response for unknown users."""
    profile = state.users_by_id.get(str(user_id))
    if profile is None:
        return {"user_id": str(user_id), "cold_start": True}
    return profile


@app.get("/items")
def list_items(
    category: Optional[str] = Query(default=None, description="Optional category filter"),
    limit: int = Query(default=20, ge=1, le=300, description="Max items to return"),
) -> Dict[str, Any]:
    """Catalog listing endpoint for UI browsing."""
    df = state.items_df
    if category is not None:
        df = df[df["category"] == category]
    subset = df.head(limit)
    items_out = [
        {
            "item_id": str(row.item_id),
            "title": str(row.title),
            "category": str(row.category),
            "brand": str(row.brand),
            "price": float(row.price),
            "desc_text": str(row.desc_text),
            "tags": str(row.tags),
        }
        for row in subset.itertuples(index=False)
    ]
    return {"category": category, "count": len(items_out), "items": items_out}
