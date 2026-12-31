"""Realistic synthetic e-commerce dataset generator (Step 2).

Generates:
  - data/raw/items.csv  : 300 products across 6 categories with INR prices, descriptions, and pipe-separated tags
  - data/raw/events.csv : 20,000 user-item events (view, cart, purchase) over 30 days

Behavioral realism built in:
  1. Category preference: Each user has 1-2 preferred categories (~78% of interactions come from them).
  2. Conversion funnel : Approximate 70% view, 20% cart, 10% purchase split with realistic follow-up delays.
  3. Popularity bias   : Power-law (Zipf-like) popularity distribution so head items get more traffic.
  4. Repeat views      : Users can view the same item multiple times before carting/purchasing.
  5. Reproducibility   : Fixed random seed = 42.
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

RANDOM_SEED = 42
NUM_USERS = 500
NUM_ITEMS = 300
NUM_EVENTS = 20_000
NUM_DAYS = 30

# Fixed reference end date for reproducible 30-day window
WINDOW_START = datetime(2025, 11, 1, 0, 0, 0)
WINDOW_SECONDS = NUM_DAYS * 24 * 60 * 60

# Category templates for generating realistic Indian e-commerce catalog items
CATEGORY_SPECS: Dict[str, Dict] = {
    "Electronics": {
        "brands": ["Sony", "Samsung", "boAt", "OnePlus", "JBL", "Lenovo", "HP", "Mi", "Noise", "Canon"],
        "types": [
            ("Wireless Earbuds", ["wireless", "bluetooth", "audio", "earbuds"]),
            ("Bluetooth Speaker", ["bluetooth", "portable", "audio", "bass"]),
            ("Smartwatch", ["wearable", "fitness", "smartwatch", "amoled"]),
            ("Power Bank 20000mAh", ["charging", "portable", "fast-charge", "usb-c"]),
            ("Mechanical Keyboard", ["gaming", "rgb", "keyboard", "usb"]),
            ("Noise Cancelling Headphones", ["anc", "over-ear", "wireless", "audio"]),
            ("USB-C Hub", ["adapter", "laptop", "usb-c", "work-from-home"]),
            ("Gaming Mouse", ["gaming", "ergonomic", "optical", "rgb"]),
            ("Full HD Webcam", ["webcam", "streaming", "wfh", "1080p"]),
            ("Portable SSD 1TB", ["storage", "ssd", "fast", "usb-c"]),
        ],
        "adjectives": ["Pro", "Ultra", "Air", "Max", "Lite", "Prime", "Core", "Edge", "Plus", "Studio"],
        "price_range": (999, 49999),
        "desc_template": (
            "{brand} {adj} {ptype} engineered for crisp daily performance and reliable battery life. "
            "Ideal for work, travel, and entertainment with a 1-year India warranty."
        ),
    },
    "Fashion": {
        "brands": ["Levi's", "Nike", "Puma", "Allen Solly", "Fabindia", "Zara", "H&M", "Wrogn", "Biba", "Fossil"],
        "types": [
            ("Cotton Casual Shirt", ["cotton", "casual", "menswear", "breathable"]),
            ("Slim Fit Jeans", ["denim", "slim-fit", "everyday", "stretch"]),
            ("Running Sneakers", ["footwear", "running", "lightweight", "cushion"]),
            ("Printed Kurta", ["ethnic", "cotton", "festive", "comfortable"]),
            ("Fleece Hoodie", ["winterwear", "hoodie", "fleece", "streetwear"]),
            ("Chino Trousers", ["smart-casual", "office", "cotton", "tailored"]),
            ("Leather Wallet", ["accessories", "leather", "rfid", "gift"]),
            ("Polarized Sunglasses", ["eyewear", "uv-protection", "outdoor", "classic"]),
            ("Canvas Backpack", ["bag", "travel", "laptop-sleeve", "water-resistant"]),
            ("Polo T-Shirt", ["polo", "casual", "summer", "breathable"]),
        ],
        "adjectives": ["Classic", "Urban", "Essential", "Signature", "Heritage", "Comfort", "Active", "Modern", "Slim", "Craft"],
        "price_range": (499, 7999),
        "desc_template": (
            "{brand} {adj} {ptype} crafted with durable stitching and breathable fabric for all-day comfort. "
            "Easy to style across casual outings, office days, and weekend trips."
        ),
    },
    "Home": {
        "brands": ["Prestige", "Philips", "Milton", "Borosil", "IKEA", "Wipro", "Solimo", "Pigeon", "Cello", "Bajaj"],
        "types": [
            ("Electric Kettle 1.5L", ["kitchen", "appliance", "stainless-steel", "fast-boil"]),
            ("Non-Stick Fry Pan", ["cookware", "non-stick", "induction", "kitchen"]),
            ("Cotton Bedsheet Set", ["bedding", "cotton", "queen-size", "soft"]),
            ("Insulated Thermos Flask", ["bottle", "insulated", "steel", "travel"]),
            ("Smart LED Bulb 9W", ["lighting", "smart-home", "wifi", "energy-saving"]),
            ("Glass Storage Container Set", ["storage", "microwave-safe", "kitchen", "bpa-free"]),
            ("Air Fryer 4.2L", ["appliance", "healthy-cooking", "oil-free", "kitchen"]),
            ("Memory Foam Pillow", ["bedroom", "ergonomic", "sleep", "orthopedic"]),
            ("Ceramic Coffee Mug Set", ["dining", "ceramic", "gift", "dishwasher-safe"]),
            ("Table Desk Lamp", ["lighting", "study", "led", "adjustable"]),
        ],
        "adjectives": ["Chef", "Smart", "Pure", "Eco", "Deluxe", "Compact", "Royal", "Zen", "Prime", "Home"],
        "price_range": (399, 14999),
        "desc_template": (
            "{brand} {adj} {ptype} designed for modern Indian kitchens and living spaces. "
            "Built with long-lasting materials for effortless everyday convenience."
        ),
    },
    "Beauty": {
        "brands": ["Minimalist", "Lakme", "Mamaearth", "Plum", "Nivea", "L'Oreal", "Neutrogena", "Biotique", "Cetaphil", "Dot & Key"],
        "types": [
            ("Vitamin C Face Serum", ["skincare", "vitamin-c", "glow", "serum"]),
            ("SPF 50 Gel Sunscreen", ["sunscreen", "spf50", "no-white-cast", "daily-care"]),
            ("Niacinamide 10% Serum", ["skincare", "oil-control", "pores", "dermat-tested"]),
            ("Hydrating Face Cleanser", ["cleanser", "gentle", "sensitive-skin", "sulfate-free"]),
            ("Ceramide Moisturizer", ["moisturizer", "barrier-repair", "hydrating", "skincare"]),
            ("Keratin Repair Shampoo", ["haircare", "keratin", "anti-frizz", "paraben-free"]),
            ("Matte Liquid Lipstick", ["makeup", "matte", "long-stay", "transfer-proof"]),
            ("Aloe Vera Soothing Gel", ["natural", "soothing", "multipurpose", "skincare"]),
            ("Under Eye Recovery Cream", ["eye-care", "caffeine", "dark-circles", "hydrating"]),
            ("Micellar Cleansing Water", ["makeup-remover", "gentle", "no-rinse", "skincare"]),
        ],
        "adjectives": ["Radiant", "Pure", "hydra", "Clinical", "Botanical", "Velvet", "Daily", "Glow", "Fresh", "Silk"],
        "price_range": (249, 2499),
        "desc_template": (
            "{brand} {adj} {ptype} formulated for Indian weather and dermatologically tested for daily use. "
            "Lightweight, non-sticky finish that nourishes without clogging pores."
        ),
    },
    "Sports": {
        "brands": ["Decathlon", "Nivia", "Yonex", "Cosco", "Boldfit", "SG", "Strauss", "Vector X", "Reebok", "Adidas"],
        "types": [
            ("Anti-Slip Yoga Mat 6mm", ["yoga", "fitness", "non-slip", "home-workout"]),
            ("Adjustable Dumbbell Set", ["strength", "gym", "weights", "home-workout"]),
            ("Graphite Badminton Racket", ["badminton", "lightweight", "racquet", "indoor"]),
            ("Resistance Bands Set", ["mobility", "strength", "portable", "fitness"]),
            ("Football Size 5", ["football", "outdoor", "durable", "match-ball"]),
            ("Speed Skipping Rope", ["cardio", "hiit", "adjustable", "fitness"]),
            ("Gym Shaker Bottle 700ml", ["hydration", "protein", "bpa-free", "gym"]),
            ("English Willow Cricket Bat", ["cricket", "outdoor", "willow", "sports"]),
            ("Foam Roller", ["recovery", "massage", "post-workout", "fitness"]),
            ("Running Waist Pouch", ["running", "waterproof", "lightweight", "outdoor"]),
        ],
        "adjectives": ["Pro", "Aero", "Grip", "Endure", "Power", "Flex", "Turbo", "Max", "Core", "Lite"],
        "price_range": (299, 9999),
        "desc_template": (
            "{brand} {adj} {ptype} built to handle intense training sessions and outdoor durability. "
            "Ergonomic grip and reliable performance for beginners and regular athletes alike."
        ),
    },
    "Books": {
        "brands": ["Penguin", "HarperCollins", "Jaico", "Bloomsbury", "O'Reilly", "Rupa", "Westland", "Scholastic", "McGraw Hill", "Pearson"],
        "types": [
            ("Atomic Habits Guide", ["self-help", "productivity", "bestseller", "paperback"]),
            ("Python Data Science Handbook", ["programming", "python", "data-science", "technical"]),
            ("Indian History Chronicles", ["history", "non-fiction", "india", "hardcover"]),
            ("Designing Data Systems", ["engineering", "architecture", "distributed-systems", "technical"]),
            ("Personal Finance Playbook", ["finance", "investing", "money", "paperback"]),
            ("Modern Mystery Thriller", ["fiction", "thriller", "mystery", "page-turner"]),
            ("Mindful Living Essays", ["wellness", "philosophy", "mindfulness", "non-fiction"]),
            ("Startup Strategy Manual", ["business", "entrepreneurship", "management", "bestseller"]),
            ("Algorithms & Problem Solving", ["dsa", "computer-science", "coding", "technical"]),
            ("Classic Short Stories", ["literature", "fiction", "classics", "paperback"]),
        ],
        "adjectives": ["Revised", "Illustrated", "Complete", "Essential", "Collector's", "Modern", "Practical", "Compact", "New", "Master"],
        "price_range": (199, 1899),
        "desc_template": (
            "{brand} {adj} {ptype} packed with clear insights and memorable takeaways for avid readers. "
            "Printed on high-quality paper with a durable binding for your personal library."
        ),
    },
}


def generate_items(rng: np.random.Generator) -> pd.DataFrame:
    """Generate 300 realistic products evenly distributed across 6 categories."""
    categories = list(CATEGORY_SPECS.keys())
    items_per_cat = NUM_ITEMS // len(categories)  # 50 per category
    rows = []
    item_counter = 1

    for category in categories:
        spec = CATEGORY_SPECS[category]
        brands = spec["brands"]
        types = spec["types"]
        adjectives = spec["adjectives"]
        low_price, high_price = spec["price_range"]

        for idx in range(items_per_cat):
            item_id = f"item_{item_counter:03d}"
            brand = brands[idx % len(brands)]
            ptype, base_tags = types[(idx // len(brands) + idx) % len(types)]
            adj = adjectives[(idx * 3 + item_counter) % len(adjectives)].title()
            edition = (idx // 10) + 1

            title = f"{brand} {adj} {ptype} Series {edition}"
            # Skew prices slightly lower within range for realism, rounded to INR endings
            raw_price = low_price + (high_price - low_price) * (rng.beta(1.5, 3.0))
            price = float(max(low_price, int(round(raw_price / 10.0) * 10) - 1))

            desc_text = spec["desc_template"].format(brand=brand, adj=adj, ptype=ptype)
            tags = "|".join([category.lower(), brand.lower().replace(" ", "-")] + base_tags)

            rows.append(
                {
                    "item_id": item_id,
                    "title": title,
                    "category": category,
                    "brand": brand,
                    "price": price,
                    "desc_text": desc_text,
                    "tags": tags,
                }
            )
            item_counter += 1

    return pd.DataFrame(rows)


def generate_events(items_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Generate 20,000 realistic user interaction events over 30 days.

    Target funnel ratios: ~70% view, ~20% cart, ~10% purchase.
    Each user has 1-2 preferred categories, and item selection follows a
    power-law popularity distribution so head items receive more traffic.
    """
    users = [f"user_{i:03d}" for i in range(1, NUM_USERS + 1)]
    categories = list(CATEGORY_SPECS.keys())

    # Assign 1 or 2 preferred categories to each user
    user_pref_cats: Dict[str, List[str]] = {}
    for user in users:
        n_prefs = int(rng.choice([1, 2], p=[0.45, 0.55]))
        user_pref_cats[user] = list(rng.choice(categories, size=n_prefs, replace=False))

    # Build power-law popularity weights per category (Zipf-like bias)
    cat_items: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    all_item_ids = items_df["item_id"].to_numpy()
    global_ranks = np.arange(1, len(all_item_ids) + 1, dtype=float)
    rng.shuffle(global_ranks)
    global_weights = 1.0 / np.power(global_ranks, 0.85)
    global_probs = global_weights / global_weights.sum()

    for cat in categories:
        cat_ids = items_df.loc[items_df["category"] == cat, "item_id"].to_numpy()
        ranks = np.arange(1, len(cat_ids) + 1, dtype=float)
        rng.shuffle(ranks)
        weights = 1.0 / np.power(ranks, 0.90)
        probs = weights / weights.sum()
        cat_items[cat] = (cat_ids, probs)

    # User activity levels (some users are heavier shoppers than others)
    user_weights = rng.lognormal(mean=0.0, sigma=0.65, size=NUM_USERS)
    user_probs = user_weights / user_weights.sum()

    events: List[Dict] = []

    # Generate realistic user journeys (view -> optional repeat view -> optional cart -> optional purchase)
    # Tuned probabilities yield ~70% view, ~20% cart, ~10% purchase across 20,000 events.
    while len(events) < NUM_EVENTS:
        user_id = str(rng.choice(users, p=user_probs))

        # 78% chance user browses one of their preferred categories; 22% exploratory browsing
        if rng.random() < 0.78:
            chosen_cat = str(rng.choice(user_pref_cats[user_id]))
            cat_ids, probs = cat_items[chosen_cat]
            item_id = str(rng.choice(cat_ids, p=probs))
        else:
            item_id = str(rng.choice(all_item_ids, p=global_probs))

        # Base timestamp within the 30-day window (leave 2h buffer at end for follow-up cart/purchase)
        offset_sec = int(rng.integers(0, WINDOW_SECONDS - 7200))
        view_ts = WINDOW_START + timedelta(seconds=offset_sec)

        events.append({"user_id": user_id, "item_id": item_id, "event": "view", "ts": view_ts})
        if len(events) >= NUM_EVENTS:
            break

        # 22% chance user views the same item a second time shortly after
        last_ts = view_ts
        if rng.random() < 0.22 and len(events) < NUM_EVENTS:
            last_ts = last_ts + timedelta(seconds=int(rng.integers(30, 1800)))
            events.append({"user_id": user_id, "item_id": item_id, "event": "view", "ts": last_ts})

        # Funnel step: view -> cart (~35% of journeys lead to cart, yielding ~20% of all events)
        if rng.random() < 0.35 and len(events) < NUM_EVENTS:
            cart_ts = last_ts + timedelta(seconds=int(rng.integers(15, 1200)))
            events.append({"user_id": user_id, "item_id": item_id, "event": "cart", "ts": cart_ts})

            # Funnel step: cart -> purchase (~50% of carts convert, yielding ~10% of all events)
            if rng.random() < 0.50 and len(events) < NUM_EVENTS:
                purchase_ts = cart_ts + timedelta(seconds=int(rng.integers(30, 2400)))
                events.append(
                    {"user_id": user_id, "item_id": item_id, "event": "purchase", "ts": purchase_ts}
                )

    events_df = pd.DataFrame(events[:NUM_EVENTS])
    events_df = events_df.sort_values("ts").reset_index(drop=True)
    events_df["ts"] = events_df["ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return events_df


def main() -> None:
    """Generate and persist data/raw/items.csv and data/raw/events.csv."""
    rng = np.random.default_rng(RANDOM_SEED)

    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    items_df = generate_items(rng)
    events_df = generate_events(items_df, rng)

    items_path = raw_dir / "items.csv"
    events_path = raw_dir / "events.csv"

    items_df.to_csv(items_path, index=False)
    events_df.to_csv(events_path, index=False)

    counts = events_df["event"].value_counts()
    print(f"Generated {len(items_df)} items -> {items_path}")
    print(f"Generated {len(events_df)} events ({events_df['user_id'].nunique()} active users) -> {events_path}")
    print(f"Date range: {events_df['ts'].min()} to {events_df['ts'].max()}")
    for ev in ["view", "cart", "purchase"]:
        c = int(counts.get(ev, 0))
        print(f"  {ev:8s}: {c:6d} ({c / len(events_df) * 100:.2f}%)")


if __name__ == "__main__":
    main()
