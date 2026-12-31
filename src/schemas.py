"""Core data and API schemas for the E-Commerce Product Recommendation Engine.

All inter-module data contracts (ingest, feature store, candidates, ranking,
post-processing, and FastAPI endpoints) are defined here using Pydantic v2
so validation happens at system boundaries with clear error messages.
"""

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


class EventType(str, Enum):
    """Supported user-item interaction types ordered by purchase intent."""

    VIEW = "view"
    CART = "cart"
    PURCHASE = "purchase"


class UseCase(str, Enum):
    """Supported recommendation placement contexts."""

    HOME_FEED = "home_feed"
    PDP = "pdp"
    CART = "cart"
    EMAIL = "email"


class RecommendationReason(str, Enum):
    """Human-interpretable explanation tag attached to each recommended item."""

    SIMILAR_CATEGORY = "similar_category"
    USERS_ALSO_BOUGHT = "users_also_bought"
    BECAUSE_YOU_VIEWED = "because_you_viewed"
    POPULAR = "popular"
    EXPLORATION = "exploration"


class Event(BaseModel):
    """Single user interaction log record matching data/raw/events.csv."""

    user_id: str = Field(..., min_length=1, description="Unique identifier for the user.")
    item_id: str = Field(..., min_length=1, description="Unique identifier for the product.")
    event: EventType = Field(..., description="Interaction type: view, cart, or purchase.")
    ts: datetime = Field(..., description="Timestamp when the interaction occurred.")


class Product(BaseModel):
    """Product catalog metadata record matching data/raw/items.csv."""

    item_id: str = Field(..., min_length=1, description="Unique identifier for the product.")
    title: str = Field(..., min_length=1, description="Product display title.")
    category: str = Field(..., min_length=1, description="Primary product category.")
    brand: str = Field(..., min_length=1, description="Product brand name.")
    price: float = Field(..., gt=0.0, description="Product unit price in INR (must be > 0).")
    desc_text: str = Field(
        default="",
        description="1-2 line product description used for content-based embeddings.",
    )
    tags: str = Field(
        default="",
        description="Pipe-delimited ('|') product tags for content similarity and filtering.",
    )


class RecommendationRequest(BaseModel):
    """Incoming API request payload for fetching real-time recommendations."""

    use_case: UseCase = Field(
        default=UseCase.HOME_FEED,
        description="Target placement: home_feed, pdp, cart, or email.",
    )
    user_id: Optional[str] = Field(
        default=None,
        description="User ID for personalized placements (home_feed, email, cart). Optional for anonymous PDP.",
    )
    item_id: Optional[str] = Field(
        default=None,
        description="Anchor product ID required for PDP 'Similar items' recommendations.",
    )
    cart_item_ids: List[str] = Field(
        default_factory=list,
        description="Current item IDs in the user's cart for Cart cross-sell recommendations.",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description="Number of recommendations to return (falls back to config.yaml top_k if omitted).",
    )
    category: Optional[str] = Field(
        default=None,
        description="Optional category filter to restrict returned items.",
    )
    min_price: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Optional minimum price filter.",
    )
    max_price: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Optional maximum price filter.",
    )
    exclude_purchased: Optional[bool] = Field(
        default=None,
        description="Override whether to exclude items already purchased by the user.",
    )

    @model_validator(mode="after")
    def validate_price_range(self) -> "RecommendationRequest":
        """Ensure min_price does not exceed max_price when both are provided."""
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError("min_price must be less than or equal to max_price.")
        return self


class RecommendedItem(BaseModel):
    """Single ranked recommendation entry returned to the client."""

    item_id: str = Field(..., min_length=1, description="Recommended product ID.")
    score: float = Field(..., description="Final ranking/post-processing relevance score.")
    reason: RecommendationReason = Field(
        ...,
        description=(
            "Explanation tag for why this item was recommended "
            "(e.g., similar_category, users_also_bought, because_you_viewed, popular, exploration)."
        ),
    )


class RecommendationResponse(BaseModel):
    """Outgoing API response payload containing the ordered top-K recommendations."""

    use_case: UseCase = Field(..., description="Placement context fulfilled by this response.")
    user_id: Optional[str] = Field(default=None, description="User ID from the request, if provided.")
    recommendations: List[RecommendedItem] = Field(
        default_factory=list,
        description="Ordered list of recommended items, each containing item_id, score, and reason.",
    )
    latency_ms: float = Field(
        ...,
        ge=0.0,
        description="End-to-end server-side latency in milliseconds (target < 200ms).",
    )
