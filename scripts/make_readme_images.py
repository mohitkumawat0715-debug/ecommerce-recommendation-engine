"""Generate clean, publication-ready README diagrams and charts using matplotlib.

Creates 4 PNG images in docs/images/:
  1. architecture.png : End-to-end online serving architecture flow
  2. pipeline.png     : Offline-to-online ML pipeline stages
  3. results.png      : Honest Test NDCG@10 bar chart (exact measured numbers)
  4. two-stage.png    : Two-stage recommendation funnel (300 -> 100 -> 20)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

OUT_DIR = Path("docs/images")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean, restrained visual palette (white canvas, dark slate text, one blue accent)
BG = "#FFFFFF"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
ACCENT = "#1D4ED8"
ACCENT_SOFT = "#EFF6FF"
ACCENT_BORDER = "#93C5FD"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
MUTED_BAR = "#94A3B8"
FAIL_BAR = "#64748B"

plt.rcParams["font.family"] = "DejaVu Sans"


def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    highlight: bool = False,
    title_size: float = 12.5,
    sub_size: float = 10.0,
) -> None:
    face = ACCENT_SOFT if highlight else CARD_BG
    edge = ACCENT if highlight else CARD_BORDER
    lw = 2.2 if highlight else 1.5
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
    )
    ax.add_patch(box)
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx,
            y + h * 0.64,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=ACCENT if highlight else TEXT_DARK,
        )
        ax.text(
            cx,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=TEXT_MUTED,
        )
    else:
        ax.text(
            cx,
            y + h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=ACCENT if highlight else TEXT_DARK,
        )


def _draw_arrow(ax, x1: float, y1: float, x2: float, y2: float, label: str = "") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=ACCENT, lw=2.0),
    )
    if label:
        ax.text(
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0 + 0.045,
            label,
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=ACCENT,
        )


def _draw_row_connector(
    ax, x_from: float, y_from: float, x_to: float, y_to: float
) -> None:
    """Draw a clean orthogonal elbow arrow strictly in the white gap between two rows."""
    y_mid = (y_from + y_to) / 2.0
    ax.plot([x_from, x_from], [y_from, y_mid], color=ACCENT, lw=2.0, solid_capstyle="round")
    ax.plot([x_from, x_to], [y_mid, y_mid], color=ACCENT, lw=2.0, solid_capstyle="round")
    ax.annotate(
        "",
        xy=(x_to, y_to),
        xytext=(x_to, y_mid),
        arrowprops=dict(arrowstyle="-|>,head_width=0.38,head_length=0.6", color=ACCENT, lw=2.0),
    )


def make_architecture() -> None:
    """Image 1: architecture.png — 2-row left-to-right flow so every label is crisp & unclipped."""
    fig, ax = plt.subplots(figsize=(18, 9), dpi=100)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.92,
        "E-Commerce Recommendation Engine — Online Serving Architecture",
        ha="center",
        va="center",
        fontsize=20,
        fontweight="bold",
        color=TEXT_DARK,
    )
    ax.text(
        0.5,
        0.86,
        "End-to-end real-time retrieval, LightGBM LambdaMART ranking, score blending, and exploration",
        ha="center",
        va="center",
        fontsize=12.5,
        color=TEXT_MUTED,
    )

    # Row 1 (y = 0.54..0.74): User Request -> FastAPI /recommend -> Candidate Gen -> 100 Candidates
    r1_y, r1_h = 0.54, 0.21
    row1 = [
        (0.03, 0.16, "User Request", "user_id, k=20\nexplore=0.1", False),
        (0.24, 0.19, "FastAPI\n/recommend", "Preloaded artifacts\np95 128ms", True),
        (0.48, 0.26, "Candidate Generation", "Co-occurrence + FAISS ANN\n+ Popularity Fallback", True),
        (0.79, 0.18, "100 Candidates", "Recall@100: 60.8%\nMulti-source pool", False),
    ]
    for x, w, t, s, hi in row1:
        _draw_box(ax, x, r1_y, w, r1_h, t, s, highlight=hi, title_size=13, sub_size=10.5)

    for i in range(len(row1) - 1):
        x1 = row1[i][0] + row1[i][1] + 0.008
        x2 = row1[i + 1][0] - 0.008
        _draw_arrow(ax, x1, r1_y + r1_h / 2.0, x2, r1_y + r1_h / 2.0)

    # Clean orthogonal connector in the white gap between Row 1 and Row 2
    _draw_row_connector(ax, x_from=0.88, y_from=r1_y - 0.012, x_to=0.145, y_to=0.382)

    # Row 2 (y = 0.16..0.37): LightGBM Ranker -> Blend + Explore -> Top 20 -> React Dashboard
    r2_y, r2_h = 0.16, 0.21
    row2 = [
        (0.03, 0.23, "LightGBM LambdaMART\nRanker", "38 shared features\nNo train/serve skew", True),
        (0.31, 0.21, "Blend + Explore", "0.5 LGB + 0.3 Cand + 0.2 Pop\nEpsilon-greedy (0.1)", True),
        (0.57, 0.15, "Top 20", "Scored + explained\nreason & sources", False),
        (0.77, 0.20, "React Dashboard", "Home + PDP Similar\n+ Cart Cross-Sell", False),
    ]
    for x, w, t, s, hi in row2:
        _draw_box(ax, x, r2_y, w, r2_h, t, s, highlight=hi, title_size=13, sub_size=10.5)

    for i in range(len(row2) - 1):
        x1 = row2[i][0] + row2[i][1] + 0.008
        x2 = row2[i + 1][0] - 0.008
        _draw_arrow(ax, x1, r2_y + r2_h / 2.0, x2, r2_y + r2_h / 2.0)

    # Highlight badges at bottom
    ax.text(
        0.5,
        0.06,
        "Verified SLA & Quality:   API Latency p95 = 128ms   |   Candidate Recall@100 = 60.8%   |   Test NDCG@10 = 0.148",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=ACCENT,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=ACCENT_SOFT, edgecolor=ACCENT_BORDER, lw=1.2),
    )

    plt.tight_layout(pad=0.4)
    fig.savefig(OUT_DIR / "architecture.png", dpi=100, facecolor=BG)
    plt.close(fig)


def make_pipeline() -> None:
    """Image 2: pipeline.png — 8-stage offline-to-online ML pipeline in a clean 2x4 grid."""
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.92,
        "End-to-End ML Pipeline — Data to Online Serving",
        ha="center",
        va="center",
        fontsize=20,
        fontweight="bold",
        color=TEXT_DARK,
    )
    ax.text(
        0.5,
        0.86,
        "Leak-free chronological workflow from synthetic logs to FastAPI + React deployment",
        ha="center",
        va="center",
        fontsize=12.5,
        color=TEXT_MUTED,
    )

    top_stages = [
        ("1. Synthetic Data", "500 users, 300 items\n20,000 events (30 days)", False),
        ("2. Time Split", "Chronological 80 / 10 / 10\nTrain / Val / Test (no leak)", False),
        ("3. Feature Store", "Train-only aggregates\nUser, Item & Cross tables", True),
        ("4. Candidate Generation", "Co-occurrence + FAISS ANN\n+ Popularity fallback", True),
    ]
    bot_stages = [
        ("5. Hard Negative Sampling", "Val positives (1:4 mix)\n2 cand + 1 cat + 1 pop", False),
        ("6. LambdaMART Training", "LightGBM grouped by user\nGraded rel: buy=2, cart=1", True),
        ("7. Evaluation", "Held-out Test NDCG & Recall\n+ Fairness & A/B simulator", False),
        ("8. FastAPI + React Serving", "Preloaded <200ms API\nHome + PDP + Cart UI", True),
    ]

    w, h = 0.20, 0.22
    xs = [0.04, 0.28, 0.52, 0.76]
    y_top, y_bot = 0.55, 0.18

    for idx, (t, s, hi) in enumerate(top_stages):
        _draw_box(ax, xs[idx], y_top, w, h, t, s, highlight=hi, title_size=12.5, sub_size=10)
        if idx < 3:
            _draw_arrow(ax, xs[idx] + w + 0.008, y_top + h / 2.0, xs[idx + 1] - 0.008, y_top + h / 2.0)

    # Clean orthogonal connector in the white gap between Stage 4 and Stage 5
    _draw_row_connector(
        ax,
        x_from=xs[3] + w / 2.0,
        y_from=y_top - 0.012,
        x_to=xs[0] + w / 2.0,
        y_to=y_bot + h + 0.012,
    )

    for idx, (t, s, hi) in enumerate(bot_stages):
        _draw_box(ax, xs[idx], y_bot, w, h, t, s, highlight=hi, title_size=12.5, sub_size=10)
        if idx < 3:
            _draw_arrow(ax, xs[idx] + w + 0.008, y_bot + h / 2.0, xs[idx + 1] - 0.008, y_bot + h / 2.0)

    ax.text(
        0.5,
        0.06,
        "Strict Leakage Discipline: Features & candidates built on Train only; Test split opened once for final reporting.",
        ha="center",
        va="center",
        fontsize=11,
        color=TEXT_MUTED,
    )

    plt.tight_layout(pad=0.4)
    fig.savefig(OUT_DIR / "pipeline.png", dpi=100, facecolor=BG)
    plt.close(fig)


def make_results() -> None:
    """Image 3: results.png — Bar chart of Test NDCG@10 using exact measured numbers."""
    fig, ax = plt.subplots(figsize=(14, 8), dpi=115)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    labels = ["Popularity\nBaseline", "Model v1\n(Failed)", "Final Blended\nModel (V5)"]
    values = [0.109, 0.087, 0.148]
    colors = [MUTED_BAR, FAIL_BAR, ACCENT]

    bars = ax.bar(labels, values, width=0.48, color=colors, edgecolor="none", zorder=3)

    ax.set_title(
        "Test NDCG@10 - Honest Evaluation",
        fontsize=20,
        fontweight="bold",
        color=TEXT_DARK,
        pad=22,
    )
    ax.set_ylabel("Test NDCG@10 (Primary Purchase GT)", fontsize=13, fontweight="bold", color=TEXT_DARK)
    ax.set_ylim(0, 0.185)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(CARD_BORDER)
    ax.spines["bottom"].set_color(CARD_BORDER)
    ax.tick_params(axis="x", labelsize=13, colors=TEXT_DARK)
    ax.tick_params(axis="y", labelsize=11.5, colors=TEXT_MUTED)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.005,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=15,
            fontweight="bold",
            color=TEXT_DARK,
        )

    ax.text(
        0.5,
        -0.16,
        "Held-out future test.parquet (143 users, 171 purchase pairs). V5 selected strictly on full-catalog validation (+36% vs Popularity).",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=11,
        color=TEXT_MUTED,
    )

    plt.tight_layout()
    fig.savefig(OUT_DIR / "results.png", dpi=115, facecolor=BG)
    plt.close(fig)


def make_two_stage() -> None:
    """Image 4: two-stage.png — Funnel diagram: 300 Items -> 100 Candidates -> 20 Shown."""
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.92,
        "Two-Stage Recommendation Funnel",
        ha="center",
        va="center",
        fontsize=21,
        fontweight="bold",
        color=TEXT_DARK,
    )
    ax.text(
        0.5,
        0.86,
        "Fast coarse retrieval narrows the catalog before fine-grained LightGBM LambdaMART ranking",
        ha="center",
        va="center",
        fontsize=12.5,
        color=TEXT_MUTED,
    )

    # Three trapezoid funnel tiers
    tiers = [
        # (y_top, y_bot, half_w_top, half_w_bot, fill, edge, big_num, label, right_note)
        (
            0.76,
            0.57,
            0.34,
            0.26,
            "#F1F5F9",
            CARD_BORDER,
            "300 Items",
            "Full Product Catalog (6 Categories)",
            "Stage 1: Candidate Generation\nCo-occurrence + FAISS TF-IDF ANN + Popularity\nFast recall-focused filtering",
        ),
        (
            0.53,
            0.34,
            0.25,
            0.18,
            ACCENT_SOFT,
            ACCENT_BORDER,
            "100 Candidates",
            "Multi-Source Candidate Pool (Recall@100: 60.8%)",
            "Stage 2: ML Ranking & Blend\nLightGBM LambdaMART (38 features)\n0.5 LGB + 0.3 Candidate + 0.2 Popularity",
        ),
        (
            0.30,
            0.11,
            0.17,
            0.12,
            ACCENT,
            ACCENT,
            "20 Shown to User",
            "Final Top-20 Personalized Feed (p95: 128ms)",
            "Post-Processing\nAlready-purchased filter + optional MMR\n+ Epsilon-greedy exploration",
        ),
    ]

    cx = 0.36
    for idx, (yt, yb, wt, wb, fill, edge, big, sub, note) in enumerate(tiers):
        pts = [(cx - wt, yt), (cx + wt, yt), (cx + wb, yb), (cx - wb, yb)]
        poly = Polygon(pts, closed=True, facecolor=fill, edgecolor=edge, linewidth=2.0)
        ax.add_patch(poly)

        txt_color = "#FFFFFF" if idx == 2 else TEXT_DARK
        sub_color = "#DBEAFE" if idx == 2 else TEXT_MUTED

        ax.text(cx, (yt + yb) / 2.0 + 0.025, big, ha="center", va="center", fontsize=19, fontweight="bold", color=txt_color)
        ax.text(cx, (yt + yb) / 2.0 - 0.035, sub, ha="center", va="center", fontsize=11, color=sub_color)

        # Right-side explanation card
        _draw_box(ax, 0.72, yb + 0.01, 0.25, (yt - yb) - 0.02, note.split("\n")[0], "\n".join(note.split("\n")[1:]), highlight=(idx == 1), title_size=11.5, sub_size=9.5)

        if idx < 2:
            _draw_arrow(ax, cx, yb - 0.004, cx, tiers[idx + 1][0] + 0.006)

    plt.tight_layout(pad=0.4)
    fig.savefig(OUT_DIR / "two-stage.png", dpi=100, facecolor=BG)
    plt.close(fig)


def main() -> None:
    make_architecture()
    make_pipeline()
    make_results()
    make_two_stage()
    for fname in ["architecture.png", "pipeline.png", "results.png", "two-stage.png"]:
        p = OUT_DIR / fname
        print(f"Created {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
