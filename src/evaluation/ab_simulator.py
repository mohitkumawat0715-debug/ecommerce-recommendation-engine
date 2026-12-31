"""Step 9 (Part B): A/B Exploration Simulator [SIMULATION ONLY].

IMPORTANT: This is a synthetic multi-armed bandit SIMULATION, NOT real user data
and NOT a real production A/B test. It illustrates the explore-vs-exploit
tradeoff of epsilon-greedy recommendation policies over time.

Setup:
  - 6 product categories
  - 200 simulated users x 500 rounds x 10 seeds per epsilon in {0.0, 0.05, 0.1, 0.2}
  - Each user's hidden category affinity is drawn from Dirichlet(alpha=0.5)
    and scaled to realistic CTR range [0.02, 0.25].
  - Each round: with probability epsilon explore a random category; otherwise
    exploit the category with highest empirical CTR observed so far.
  - Saves chart to docs/images/ab_simulator.png and JSON to
    data/processed/ab_simulator_summary.json.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EPSILONS = [0.0, 0.05, 0.1, 0.2]
NUM_CATEGORIES = 6
NUM_USERS = 200
NUM_ROUNDS = 500
NUM_SEEDS = 10
MIN_CTR = 0.02
MAX_CTR = 0.25
DIRICHLET_ALPHA = 0.5


def simulate_single_seed(
    epsilon: float,
    seed: int,
    n_users: int = NUM_USERS,
    n_rounds: int = NUM_ROUNDS,
    n_categories: int = NUM_CATEGORIES,
) -> Dict[str, Any]:
    """Run one reproducible simulation seed for a given epsilon."""
    rng = np.random.default_rng(seed)

    # Hidden per-user category affinities drawn from Dirichlet, scaled to [0.02, 0.25]
    raw_aff = rng.dirichlet(np.full(n_categories, DIRICHLET_ALPHA), size=n_users)
    max_aff = np.max(raw_aff, axis=1, keepdims=True)
    true_ctr = MIN_CTR + (MAX_CTR - MIN_CTR) * (raw_aff / np.where(max_aff > 0, max_aff, 1.0))

    impressions = np.zeros((n_users, n_categories), dtype=np.int32)
    clicks = np.zeros((n_users, n_categories), dtype=np.int32)
    user_idx = np.arange(n_users)

    # Random initial category per user on round 1 so greedy does not hard-bias category 0
    initial_cats = rng.integers(0, n_categories, size=n_users)

    cum_clicks = 0
    cum_ctr_curve = np.zeros(n_rounds, dtype=float)

    for r in range(n_rounds):
        if r == 0:
            chosen = initial_cats.copy()
        else:
            est_ctr = np.divide(
                clicks,
                impressions,
                out=np.zeros_like(clicks, dtype=float),
                where=impressions > 0,
            )
            # Greedy exploit: best empirical CTR so far (tiny tie-break noise only among equal values)
            best_cat = np.argmax(est_ctr, axis=1)
            if epsilon > 0.0:
                explore_mask = rng.random(n_users) < epsilon
                random_cats = rng.integers(0, n_categories, size=n_users)
                chosen = np.where(explore_mask, random_cats, best_cat)
            else:
                chosen = best_cat

        probs = true_ctr[user_idx, chosen]
        outcomes = (rng.random(n_users) < probs).astype(np.int32)

        impressions[user_idx, chosen] += 1
        clicks[user_idx, chosen] += outcomes

        cum_clicks += int(outcomes.sum())
        cum_ctr_curve[r] = cum_clicks / float((r + 1) * n_users)

    # Average % of categories tried per user (category coverage discovered)
    cats_discovered_pct = float(np.mean((impressions > 0).sum(axis=1) / n_categories) * 100.0)

    return {
        "final_ctr": float(cum_ctr_curve[-1]),
        "total_clicks": int(cum_clicks),
        "category_coverage_pct": cats_discovered_pct,
        "cum_ctr_curve": cum_ctr_curve,
    }


def run_ab_simulation(
    chart_path: Path = Path("docs/images/ab_simulator.png"),
    summary_path: Path = Path("data/processed/ab_simulator_summary.json"),
) -> Dict[str, Any]:
    """Run full 200 users x 500 rounds x 10 seeds simulation across all epsilons."""
    results_by_eps: List[Dict[str, Any]] = []
    curves: Dict[float, np.ndarray] = {}

    for eps in EPSILONS:
        final_ctrs = []
        total_clicks_list = []
        cov_list = []
        seed_curves = []

        for seed in range(NUM_SEEDS):
            res = simulate_single_seed(epsilon=eps, seed=seed)
            final_ctrs.append(res["final_ctr"])
            total_clicks_list.append(res["total_clicks"])
            cov_list.append(res["category_coverage_pct"])
            seed_curves.append(res["cum_ctr_curve"])

        mean_curve = np.mean(np.vstack(seed_curves), axis=0)
        curves[eps] = mean_curve

        results_by_eps.append(
            {
                "epsilon": eps,
                "final_ctr_mean": round(float(np.mean(final_ctrs)), 5),
                "final_ctr_std": round(float(np.std(final_ctrs)), 5),
                "total_clicks_mean": round(float(np.mean(total_clicks_list)), 1),
                "category_coverage_pct": round(float(np.mean(cov_list)), 2),
            }
        )

    # Identify winning epsilon by final_ctr_mean
    sorted_res = sorted(results_by_eps, key=lambda x: -x["final_ctr_mean"])
    winner = sorted_res[0]
    runner_up = sorted_res[1]
    greedy_row = next(r for r in results_by_eps if r["epsilon"] == 0.0)

    # Plot cumulative CTR vs rounds
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    rounds = np.arange(1, NUM_ROUNDS + 1)

    plt.figure(figsize=(8.5, 5.0), dpi=150)
    for eps in EPSILONS:
        label = f"epsilon = {eps:.2f}" + (" (pure exploit)" if eps == 0.0 else "")
        plt.plot(rounds, curves[eps] * 100.0, linewidth=2.0, label=label)

    plt.title(
        "A/B Exploration Simulator [SIMULATION] — Cumulative CTR vs Rounds\n"
        f"({NUM_USERS} simulated users x {NUM_ROUNDS} rounds x {NUM_SEEDS} seeds, Dirichlet affinities)",
        fontsize=11,
        fontweight="bold",
    )
    plt.xlabel("Round", fontsize=10)
    plt.ylabel("Cumulative CTR (%)", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.45)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(chart_path)
    plt.close()

    summary = {
        "disclaimer": (
            "SIMULATION ONLY — synthetic Dirichlet user affinities, NOT real user data "
            "and NOT a real production A/B test."
        ),
        "config": {
            "num_users": NUM_USERS,
            "num_rounds": NUM_ROUNDS,
            "num_seeds": NUM_SEEDS,
            "num_categories": NUM_CATEGORIES,
            "ctr_range": [MIN_CTR, MAX_CTR],
            "dirichlet_alpha": DIRICHLET_ALPHA,
        },
        "results": results_by_eps,
        "winner_epsilon": winner["epsilon"],
        "winner_vs_runner_up_ctr_diff": round(
            winner["final_ctr_mean"] - runner_up["final_ctr_mean"], 5
        ),
        "winner_vs_greedy_ctr_diff": round(
            winner["final_ctr_mean"] - greedy_row["final_ctr_mean"], 5
        ),
        "winner_vs_greedy_clicks_diff": round(
            winner["total_clicks_mean"] - greedy_row["total_clicks_mean"], 1
        ),
        "chart_path": str(chart_path),
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== A/B EXPLORATION SIMULATOR [SIMULATION ONLY] ===")
    for row in results_by_eps:
        print(
            f"  eps={row['epsilon']:<4.2f} | Final CTR={row['final_ctr_mean']:.4f} +/- {row['final_ctr_std']:.4f} "
            f"| Total Clicks={row['total_clicks_mean']:8.1f} | Cat Coverage={row['category_coverage_pct']:.2f}%"
        )
    print(
        f"Winner: epsilon={winner['epsilon']} (+{summary['winner_vs_greedy_ctr_diff']:.4f} CTR / "
        f"+{summary['winner_vs_greedy_clicks_diff']:.1f} clicks vs epsilon=0)"
    )
    print(f"Saved chart -> {chart_path} and summary -> {summary_path}\n")
    return summary


def main() -> None:
    run_ab_simulation()


if __name__ == "__main__":
    main()
