from pathlib import Path
import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "master_eval_results.duckdb"
ASSETS_DIR = ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = ["base_zero_shot", "qlora_sft", "sft_targeted_grpo"]
MODEL_LABELS = {
    "base_zero_shot": "Base Zero-Shot",
    "qlora_grpo": "Cold-Start GRPO",
    "qlora_sft": "QLoRA SFT",
    "sft_then_grpo": "SFT -> GRPO\n(Base-Filtered)",
    "sft_targeted_grpo": "SFT-Targeted\nGRPO (G=6, 2ep)",
}
PALETTE = {
    "ex": "#0F766E",       # deep teal
    "valid": "#64748B",    # slate
    "exact": "#0F766E",
    "wrong_res": "#EAB308",
    "halluc": "#DC2626",
    "other": "#94A3B8",
    "base_bar": "#94A3B8",
    "sft_bar": "#0F766E",
}

BUCKET_CASE_SQL = """
    CASE
        WHEN ex_match = 1 THEN 'Exact Match'
        WHEN exec_ok = 1 THEN 'Valid SQL, Wrong Result'
        WHEN error = 'no_sql_extracted' THEN 'Other / Syntax / No SQL'
        WHEN LOWER(error) LIKE '%no such column%'
          OR LOWER(error) LIKE '%no such table%' THEN 'Schema Hallucination'
        ELSE 'Other / Syntax / No SQL'
    END
"""


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)


def load_summary_and_breakdown():
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        summary = con.execute("""
            SELECT
                run_name,
                COUNT(*) AS n,
                100.0 * AVG(exec_ok) AS valid_sql_pct,
                100.0 * AVG(ex_match) AS ex_acc_pct,
                MEDIAN(latency_ms) AS med_ms
            FROM eval_runs
            GROUP BY run_name
        """).fetchdf()

        breakdown = con.execute(f"""
            WITH tagged AS (
                SELECT run_name, {BUCKET_CASE_SQL} AS bucket
                FROM eval_runs
            )
            SELECT run_name, bucket, COUNT(*) AS cnt
            FROM tagged
            GROUP BY run_name, bucket
        """).fetchdf()
    finally:
        con.close()

    present = [m for m in MODEL_ORDER if m in set(summary["run_name"])]
    extra = [m for m in summary["run_name"] if m not in present]
    order = present + extra

    summary["order"] = summary["run_name"].map({m: i for i, m in enumerate(order)})
    summary = summary.sort_values("order").drop(columns=["order"]).reset_index(drop=True)
    return summary, breakdown, order


def plot_benchmark_overview(summary: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=200)
    fig.patch.set_facecolor("white")

    labels = [MODEL_LABELS.get(r, r) for r in summary["run_name"]]
    x = np.arange(len(labels))
    w = 0.36

    b_valid = ax1.bar(x - w / 2, summary["valid_sql_pct"], width=w, color=PALETTE["valid"], label="Valid SQL %", zorder=3)
    b_ex = ax1.bar(x + w / 2, summary["ex_acc_pct"], width=w, color=PALETTE["ex"], label="Execution Accuracy (EX) %", zorder=3)

    ax1.bar_label(b_valid, fmt="%.1f%%", padding=3, fontsize=8.5, fontweight="bold", color="#334155")
    ax1.bar_label(b_ex, fmt="%.1f%%", padding=3, fontsize=8.5, fontweight="bold", color="#0F766E")

    n_val = int(summary["n"].iloc[0])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Percentage (%)", fontsize=10)
    ax1.set_title(f"Full Spider Dev Accuracy (N = {n_val:,})", fontsize=11.5, fontweight="bold", pad=12)
    ax1.legend(frameon=False, loc="upper left", fontsize=9)
    style_axes(ax1)

    # Right panel: Accuracy vs Median Latency trajectory
    colors = ["#64748B", "#0284C7", "#0F766E"][: len(summary)]
    if len(summary) > len(colors):
        colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(summary)))

    ax2.scatter(summary["med_ms"], summary["ex_acc_pct"], s=170, c=colors, zorder=4, edgecolors="white", linewidths=1.8)
    for idx in range(len(summary) - 1):
        ax2.annotate(
            "",
            xy=(summary["med_ms"].iloc[idx + 1], summary["ex_acc_pct"].iloc[idx + 1]),
            xytext=(summary["med_ms"].iloc[idx], summary["ex_acc_pct"].iloc[idx]),
            arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.5, shrinkA=10, shrinkB=10),
            zorder=2,
        )

    for idx, row in summary.iterrows():
        offset = (-10, 12) if row["run_name"] == "base_zero_shot" else (12, -16 if idx == 1 else 10)
        ha = "right" if row["run_name"] == "base_zero_shot" else "left"
        ax2.annotate(
            f"{MODEL_LABELS.get(row['run_name'], row['run_name']).replace(chr(10), ' ')}\n"
            f"{row['ex_acc_pct']:.2f}% | {row['med_ms']:.0f} ms",
            xy=(row["med_ms"], row["ex_acc_pct"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.2,
            ha=ha,
            color="#1E293B",
            fontweight="bold" if idx == len(summary) - 1 else "normal",
        )

    if len(summary) >= 2:
        speedup = summary["med_ms"].iloc[0] / summary["med_ms"].iloc[-1]
        gain = summary["ex_acc_pct"].iloc[-1] - summary["ex_acc_pct"].iloc[0]
        ax2.text(
            0.97, 0.06,
            f"Overall: +{gain:.2f} pp EX  |  {speedup:.2f}x faster",
            transform=ax2.transAxes,
            ha="right", va="bottom",
            fontsize=8.5, fontweight="bold", color="#0F766E",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor="#99F6E4"),
        )

    ax2.set_xlabel("Median Inference Latency (ms / query, lower is better)", fontsize=9.8)
    ax2.set_ylabel("Execution Accuracy (EX) %", fontsize=10)
    ax2.set_title("Accuracy vs. Latency Frontier", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_xlim(left=0, right=summary["med_ms"].max() * 1.16)
    ax2.set_ylim(35, 72)
    ax2.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out = ASSETS_DIR / "benchmark_overview.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_failure_breakdown(breakdown: pd.DataFrame, order: list[str]):
    bucket_order = [
        "Exact Match",
        "Valid SQL, Wrong Result",
        "Schema Hallucination",
        "Other / Syntax / No SQL",
    ]
    bucket_colors = [PALETTE["exact"], PALETTE["wrong_res"], PALETTE["halluc"], PALETTE["other"]]

    pivot = (
        breakdown.pivot(index="run_name", columns="bucket", values="cnt")
        .reindex(index=order, columns=bucket_order, fill_value=0)
    )
    pct = pivot.div(pivot.sum(axis=1), axis=0) * 100.0

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 4.3), dpi=200, gridspec_kw={"width_ratios": [1.8, 1.0]}
    )
    fig.patch.set_facecolor("white")

    y = np.arange(len(order))
    left = np.zeros(len(order))
    labels = [MODEL_LABELS.get(r, r) for r in order]

    for bucket, color in zip(bucket_order, bucket_colors):
        vals = pct[bucket].values
        ax1.barh(y, vals, left=left, height=0.56, color=color, label=bucket, edgecolor="white", linewidth=0.8)
        for i, v in enumerate(vals):
            if v >= 6.0:
                txt_color = "#1E293B" if bucket == "Valid SQL, Wrong Result" else "white"
                ax1.text(
                    left[i] + v / 2, y[i], f"{v:.1f}%",
                    ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_color
                )
        left += vals

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of Spider Dev Queries (%)", fontsize=10)
    ax1.set_title("Outcome Distribution by Model", fontsize=11.5, fontweight="bold", pad=12)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Schema Hallucination absolute count drop
    halluc_counts = pivot["Schema Hallucination"].values
    x = np.arange(len(order))
    bars = ax2.bar(x, halluc_counts, width=0.52, color=["#FCA5A5", "#EF4444", "#B91C1C"][: len(order)], zorder=3)
    ax2.bar_label(bars, fmt="%d", padding=3, fontsize=9.5, fontweight="bold", color="#7F1D1D")
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS.get(r, r).replace(" (G=6, 2ep)", "") for r in order], fontsize=8.5)
    ax2.set_ylim(0, max(halluc_counts) * 1.22)
    ax2.set_ylabel("Failed Queries (count)", fontsize=10)
    ax2.set_title("Schema Hallucinations (Count)", fontsize=11.5, fontweight="bold", pad=12)
    style_axes(ax2)

    if len(halluc_counts) >= 2 and halluc_counts[0] > 0:
        rel_drop = 100.0 * (halluc_counts[0] - halluc_counts[-1]) / halluc_counts[0]
        ax2.text(
            0.96, 0.92, f"-{rel_drop:.1f}% relative\nvs. Base",
            transform=ax2.transAxes, ha="right", va="top",
            fontsize=8.3, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FECACA"),
        )

    plt.tight_layout()
    out = ASSETS_DIR / "failure_breakdown.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_pass4_shift():
    # Logged from Stage 1 (Base on train[:1200]) and Stage 3c (SFT on unseen train[1200:2700])
    buckets = ["0/4", "1/4", "2/4", "3/4", "4/4"]
    base_counts = np.array([416, 223, 206, 181, 174])
    sft_counts = np.array([413, 110, 154, 169, 654])

    base_pct = 100.0 * base_counts / base_counts.sum()
    sft_pct = 100.0 * sft_counts / sft_counts.sum()

    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=200)
    fig.patch.set_facecolor("white")

    x = np.arange(len(buckets))
    w = 0.37

    # Highlight Goldilocks RL band (1/4 to 3/4)
    ax.axvspan(0.5, 3.5, color="#CCFBF1", alpha=0.45, zorder=0, label="Active GRPO Zone (1/4 - 3/4)")

    b1 = ax.bar(x - w / 2, base_pct, width=w, color=PALETTE["base_bar"], label="Base (train[:1200], T=0.8, 448 tok)", zorder=3)
    b2 = ax.bar(x + w / 2, sft_pct, width=w, color=PALETTE["sft_bar"], label="Merged SFT (train[1200:2700], T=0.9, 256 tok)", zorder=3)

    ax.bar_label(b1, fmt="%.1f%%", padding=3, fontsize=8, color="#334155")
    ax.bar_label(b2, fmt="%.1f%%", padding=3, fontsize=8, fontweight="bold", color="#0F766E")

    ax.set_xticks(x)
    ax.set_xticklabels(buckets, fontsize=10, fontweight="bold")
    ax.set_xlabel("Pass@4 Exact-Match Hits per Training Prompt", fontsize=10)
    ax.set_ylabel("Share of Scanned Prompts (%)", fontsize=10)
    ax.set_ylim(0, 54)
    ax.set_title("Pass@4 Training Difficulty Shift: Base vs. QLoRA SFT", fontsize=11.8, fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="upper left", fontsize=8.4)
    style_axes(ax)

    ax.text(
        2.0, 49.5,
        "Kept for GRPO:\nBase 50.8% (610/1,200) -> SFT 28.9% (433/1,500)",
        ha="center", va="top", fontsize=8.3, color="#115E59", fontweight="bold",
    )

    plt.tight_layout()
    out = ASSETS_DIR / "pass4_shift.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    summary_df, breakdown_df, model_order = load_summary_and_breakdown()
    plot_benchmark_overview(summary_df)
    plot_failure_breakdown(breakdown_df, model_order)
    plot_pass4_shift()
