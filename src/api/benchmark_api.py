"""Step 7: API Latency Benchmark using FastAPI TestClient.

Runs 5 warmup requests followed by 50 /recommend requests across different users
(with explore=0), computes avg/p50/p95/max latency_ms, and persists
data/processed/api_summary.json.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import yaml

from src.api.app import app


def _load_config(config_path: Path = Path("config.yaml")) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_benchmark(config_path: Path = Path("config.yaml")) -> Dict[str, Any]:
    """Benchmark /recommend latency and save data/processed/api_summary.json."""
    cfg = _load_config(config_path)
    users_df = pd.read_parquet(cfg["paths"]["fs_users"], columns=["user_id"])
    user_ids = users_df["user_id"].astype(str).tolist()

    latencies: List[float] = []
    with TestClient(app) as client:
        # Verify /health
        health_resp = client.get("/health")
        assert health_resp.status_code == 200

        # 5 warmup requests
        for uid in user_ids[:5]:
            r = client.get("/recommend", params={"user_id": uid, "k": 20, "explore": 0.0})
            assert r.status_code == 200

        # 50 measured /recommend requests across 50 distinct users
        for uid in user_ids[5:55]:
            r = client.get("/recommend", params={"user_id": uid, "k": 20, "explore": 0.0})
            assert r.status_code == 200
            latencies.append(float(r.json()["latency_ms"]))

        # Example top-5 response for user_231 (explore=0.1, k=20)
        ex_231 = client.get(
            "/recommend", params={"user_id": "user_231", "k": 20, "explore": 0.1, "seed": 42}
        ).json()
        ex_231_det1 = client.get(
            "/recommend", params={"user_id": "user_231", "k": 20, "explore": 0.0, "seed": 42}
        ).json()
        ex_231_det2 = client.get(
            "/recommend", params={"user_id": "user_231", "k": 20, "explore": 0.0, "seed": 42}
        ).json()
        ex_cold = client.get(
            "/recommend", params={"user_id": "user_cold_9999", "k": 10, "explore": 0.0}
        ).json()

    arr = np.asarray(latencies, dtype=float)
    latency_stats = {
        "requests": len(latencies),
        "avg_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "target_p95_ms": int(cfg["api"]["latency_target_ms"]),
        "meets_target": bool(float(np.percentile(arr, 95)) < float(cfg["api"]["latency_target_ms"])),
    }

    explore_count_20 = sum(1 for it in ex_231["items"] if it["reason"] == "exploration")
    deterministic_ok = [i["item_id"] for i in ex_231_det1["items"]] == [
        i["item_id"] for i in ex_231_det2["items"]
    ]

    summary = {
        "endpoints": [
            "GET /health",
            "GET /recommend",
            "GET /similar/{item_id}",
            "GET /cross-sell",
            "GET /users/{user_id}/profile",
            "GET /items",
        ],
        "health": health_resp.json(),
        "latency_ms": latency_stats,
        "explore_0_deterministic": deterministic_ok,
        "explore_0_1_exploration_items_in_top20": explore_count_20,
        "cold_user_example": {
            "user_id": ex_cold["user_id"],
            "cold_start": ex_cold["cold_start"],
            "k": ex_cold["k"],
            "first_reason": ex_cold["items"][0]["reason"] if ex_cold["items"] else None,
        },
        "example_user_231_top5": ex_231["items"][:5],
    }

    out_path = Path(cfg["paths"]["api_summary"])
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== API BENCHMARK SUMMARY (50 /recommend requests, explore=0) ===")
    print(
        f"Latency (ms): avg={latency_stats['avg_ms']} | p50={latency_stats['p50_ms']} "
        f"| p95={latency_stats['p95_ms']} | max={latency_stats['max_ms']} "
        f"(target < {latency_stats['target_p95_ms']}ms -> {'PASS' if latency_stats['meets_target'] else 'FAIL'})"
    )
    print(f"explore=0 deterministic: {deterministic_ok}")
    print(f"explore=0.1 exploration items in top-20: {explore_count_20}")
    print(f"Saved -> {out_path}\n")
    return summary


def main() -> None:
    run_benchmark()


if __name__ == "__main__":
    main()
