from pathlib import Path
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Text-to-SQL GRPO Benchmark Explorer",
    page_icon="🗄️",
    layout="wide",
)

DB_PATH = Path(__file__).resolve().parent / "data" / "master_eval_results.duckdb"
MODEL_ORDER = ["base_zero_shot", "qlora_sft", "sft_targeted_grpo"]
MODEL_LABELS = {
    "base_zero_shot": "Base Zero-Shot",
    "qlora_grpo": "Cold-Start GRPO",
    "qlora_sft": "QLoRA SFT",
    "sft_then_grpo": "SFT -> GRPO (Base-Filtered)",
    "sft_targeted_grpo": "SFT-Targeted GRPO",
}

DIAGNOSTIC_250 = pd.DataFrame([
    {"Run": "base_zero_shot", "Strict Format %": 0.0, "Valid SQL %": 64.8, "EX %": 43.6, "Schema Halluc. %": 33.6, "Valid, Wrong %": 21.2, "Med. Latency (ms)": 2624.0},
    {"Run": "qlora_grpo (Cold-Start)", "Strict Format %": 83.6, "Valid SQL %": 58.0, "EX %": 42.8, "Schema Halluc. %": 40.4, "Valid, Wrong %": 15.2, "Med. Latency (ms)": 3528.7},
    {"Run": "qlora_sft", "Strict Format %": 0.0, "Valid SQL %": 77.2, "EX %": 58.0, "Schema Halluc. %": None, "Valid, Wrong %": None, "Med. Latency (ms)": 934.3},
    {"Run": "sft_then_grpo (Base-Filtered, G=4)", "Strict Format %": 0.0, "Valid SQL %": 78.4, "EX %": 58.8, "Schema Halluc. %": 21.2, "Valid, Wrong %": 19.6, "Med. Latency (ms)": 916.8},
    {"Run": "sft_targeted_grpo (SFT-Filtered, G=6)", "Strict Format %": 0.0, "Valid SQL %": 80.0, "EX %": 58.8, "Schema Halluc. %": 18.8, "Valid, Wrong %": 21.2, "Med. Latency (ms)": 956.1},
])


def classify_bucket(row) -> str:
    if row["ex_match"] == 1:
        return "Exact Match"
    if row["exec_ok"] == 1:
        return "Valid SQL, Wrong Result"
    err = str(row["error"] or "").lower()
    if err == "no_sql_extracted":
        return "No SQL Extracted"
    if "no such column" in err or "no such table" in err:
        return "Schema Hallucination"
    if "syntax error" in err:
        return "SQL Syntax Error"
    return "Other SQL Error"


@st.cache_data(show_spinner=False)
def load_eval_data(db_path: str):
    con = duckdb.connect(db_path, read_only=True)
    try:
        df = con.execute("""
            SELECT
                run_name, db_id, question, gold_sql, pred_sql, raw_completion,
                format_ok, exec_ok, ex_match, latency_ms, error,
                ROW_NUMBER() OVER (
                    PARTITION BY run_name, db_id, question, gold_sql
                    ORDER BY rowid
                ) AS dup_rn
            FROM eval_runs
        """).fetchdf()
    finally:
        con.close()

    df["bucket"] = df.apply(classify_bucket, axis=1)
    present = [m for m in MODEL_ORDER if m in set(df["run_name"])]
    extra = [m for m in sorted(df["run_name"].unique()) if m not in present]
    order = present + extra

    # Build aligned wide table (one row per Spider dev question)
    key_cols = ["db_id", "question", "gold_sql", "dup_rn"]
    val_cols = ["pred_sql", "raw_completion", "format_ok", "exec_ok", "ex_match", "latency_ms", "error", "bucket"]
    wide = None
    for run in order:
        sub = df[df["run_name"] == run][key_cols + val_cols].copy()
        sub = sub.rename(columns={c: f"{run}__{c}" for c in val_cols})
        wide = sub if wide is None else wide.merge(sub, on=key_cols, how="inner")

    return df, wide, order


def render_outcome_chart(df: pd.DataFrame, order: list[str]):
    buckets = ["Exact Match", "Valid SQL, Wrong Result", "Schema Hallucination", "Other / Syntax / No SQL"]
    colors = ["#0F766E", "#EAB308", "#DC2626", "#94A3B8"]

    tmp = df.copy()
    tmp["plot_bucket"] = tmp["bucket"].where(
        tmp["bucket"].isin(["Exact Match", "Valid SQL, Wrong Result", "Schema Hallucination"]),
        "Other / Syntax / No SQL",
    )
    pivot = (
        tmp.groupby(["run_name", "plot_bucket"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=order, columns=buckets, fill_value=0)
    )
    pct = pivot.div(pivot.sum(axis=1), axis=0) * 100.0

    fig, ax = plt.subplots(figsize=(8.8, 3.2))
    y = np.arange(len(order))
    left = np.zeros(len(order))
    for bucket, color in zip(buckets, colors):
        vals = pct[bucket].values
        ax.barh(y, vals, left=left, height=0.56, color=color, label=bucket, edgecolor="white")
        for i, v in enumerate(vals):
            if v >= 6.0:
                tc = "#1E293B" if bucket == "Valid SQL, Wrong Result" else "white"
                ax.text(left[i] + v / 2, y[i], f"{v:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels([MODEL_LABELS.get(r, r) for r in order], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Queries (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def render_model_card(col, run_name: str, row: pd.Series):
    label = MODEL_LABELS.get(run_name, run_name)
    ex = int(row[f"{run_name}__ex_match"])
    exec_ok = int(row[f"{run_name}__exec_ok"])
    bucket = row[f"{run_name}__bucket"]
    latency = float(row[f"{run_name}__latency_ms"])
    pred_sql = str(row[f"{run_name}__pred_sql"] or "").strip()
    err = str(row[f"{run_name}__error"] or "").strip()
    raw = str(row[f"{run_name}__raw_completion"] or "").strip()

    with col:
        st.markdown(f"**{label}** · `{latency:.0f} ms`")
        if ex == 1:
            st.success(f"Exact Match")
        elif exec_ok == 1:
            st.warning(f"Valid SQL, Wrong Result")
        else:
            st.error(f"{bucket}")

        st.code(pred_sql if pred_sql else "-- (no SQL extracted)", language="sql")
        if err:
            st.caption(f"SQLite error: `{err}`")
        with st.expander("Raw completion"):
            st.text(raw if raw else "(empty)")


# --- Main UI ---
st.title("Text-to-SQL GRPO Post-Training Explorer")
st.caption(
    "Qwen2.5-Coder-1.5B-Instruct · 4-bit QLoRA · Sandboxed SQLite Execution Verifier · "
    "Full Spider Dev Benchmark backed by DuckDB"
)

if not DB_PATH.exists():
    st.error(
        f"Database not found at `{DB_PATH}`. Download `master_eval_results.duckdb` from your "
        "Kaggle `slm finetuning 5` Output tab and place it inside `data/`."
    )
    st.stop()

df, wide, order = load_eval_data(str(DB_PATH))

summary = (
    df.groupby("run_name", as_index=False)
    .agg(
        n=("ex_match", "count"),
        format_pct=("format_ok", lambda s: round(100.0 * s.mean(), 2)),
        valid_sql_pct=("exec_ok", lambda s: round(100.0 * s.mean(), 2)),
        ex_acc_pct=("ex_match", lambda s: round(100.0 * s.mean(), 2)),
        ex_count=("ex_match", "sum"),
        halluc_cnt=("bucket", lambda s: int((s == "Schema Hallucination").sum())),
        med_ms=("latency_ms", lambda s: round(float(s.median()), 1)),
    )
)
summary["halluc_pct"] = (100.0 * summary["halluc_cnt"] / summary["n"]).round(1)
summary["order"] = summary["run_name"].map({m: i for i, m in enumerate(order)})
summary = summary.sort_values("order").drop(columns=["order"]).reset_index(drop=True)

# Top KPI Strip
if {"base_zero_shot", "sft_targeted_grpo"}.issubset(set(summary["run_name"])):
    base_row = summary.loc[summary["run_name"] == "base_zero_shot"].iloc[0]
    win_row = summary.loc[summary["run_name"] == "sft_targeted_grpo"].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Best Execution Accuracy",
        f"{win_row['ex_acc_pct']:.2f}%",
        f"+{win_row['ex_acc_pct'] - base_row['ex_acc_pct']:.2f} pp vs Base",
    )
    c2.metric(
        "Best Valid SQL Rate",
        f"{win_row['valid_sql_pct']:.2f}%",
        f"+{win_row['valid_sql_pct'] - base_row['valid_sql_pct']:.2f} pp vs Base",
    )
    rel_halluc = 100.0 * (base_row["halluc_cnt"] - win_row["halluc_cnt"]) / max(base_row["halluc_cnt"], 1)
    c3.metric(
        "Schema Hallucinations",
        f"{win_row['halluc_pct']:.1f}% ({int(win_row['halluc_cnt'])})",
        f"-{rel_halluc:.1f}% relative vs Base",
    )
    speedup = base_row["med_ms"] / max(win_row["med_ms"], 1e-6)
    c4.metric(
        "Median Latency",
        f"{win_row['med_ms']:.0f} ms",
        f"{speedup:.2f}x faster vs Base",
    )

st.divider()

tab1, tab2, tab3 = st.tabs(["Overview & Ablations", "Per-Database Breakdown", "Query Diff Explorer"])

# --- Tab 1: Overview & Ablations ---
with tab1:
    st.subheader(f"Full Spider Dev Benchmark (N = {int(summary['n'].iloc[0]):,})")
    display_summary = summary.rename(columns={
        "run_name": "Model",
        "n": "N",
        "format_pct": "Strict Format %",
        "valid_sql_pct": "Valid SQL %",
        "ex_acc_pct": "EX %",
        "ex_count": "EX Matches",
        "halluc_cnt": "Hallucinations",
        "halluc_pct": "Halluc. %",
        "med_ms": "Med. Latency (ms)",
    })
    st.dataframe(display_summary, hide_index=True)

    if {"qlora_sft", "sft_targeted_grpo"}.issubset(set(order)):
        sft_ex = wide["qlora_sft__ex_match"]
        grpo_ex = wide["sft_targeted_grpo__ex_match"]
        sft_exec = wide["qlora_sft__exec_ok"]
        grpo_exec = wide["sft_targeted_grpo__exec_ok"]
        st.info(
            f"**Head-to-Head (`qlora_sft` → `sft_targeted_grpo`):** "
            f"Fixed **{int(((sft_ex == 0) & (grpo_ex == 1)).sum())}** EX misses, "
            f"broke **{int(((sft_ex == 1) & (grpo_ex == 0)).sum())}** "
            f"(net **+{int(grpo_ex.sum() - sft_ex.sum())} EX**); "
            f"fixed **{int(((sft_exec == 0) & (grpo_exec == 1)).sum())}** non-executable queries, "
            f"broke **{int(((sft_exec == 1) & (grpo_exec == 0)).sum())}** "
            f"(net **+{int(grpo_exec.sum() - sft_exec.sum())} Valid SQL**)."
        )

    st.subheader("Outcome Distribution")
    fig_out = render_outcome_chart(df, order)
    st.pyplot(fig_out)
    plt.close(fig_out)

    with st.expander("Diagnostic Ablation Slice (n = 250) — Why SFT Warm-Start Was Needed"):
        st.caption(
            "Recorded from the earlier 250-query Spider dev screening phase comparing cold-start GRPO "
            "and base-filtered SFT->GRPO. Dashed cells indicate buckets not logged separately during the SFT screen."
        )
        st.dataframe(DIAGNOSTIC_250, hide_index=True)

# --- Tab 2: Per-Database Breakdown ---
with tab2:
    st.subheader("Accuracy Across Spider Dev Databases")
    db_stats = (
        df.groupby(["db_id", "run_name"], as_index=False)
        .agg(
            n=("ex_match", "count"),
            ex_pct=("ex_match", lambda s: round(100.0 * s.mean(), 1)),
            valid_pct=("exec_ok", lambda s: round(100.0 * s.mean(), 1)),
            halluc=("bucket", lambda s: int((s == "Schema Hallucination").sum())),
        )
    )
    ex_piv = db_stats.pivot(index="db_id", columns="run_name", values="ex_pct").reindex(columns=order)
    ex_piv["N"] = db_stats.groupby("db_id")["n"].first()
    if {"qlora_sft", "sft_targeted_grpo"}.issubset(set(ex_piv.columns)):
        ex_piv["GRPO - SFT (pp)"] = (ex_piv["sft_targeted_grpo"] - ex_piv["qlora_sft"]).round(1)
        ex_piv = ex_piv.sort_values("GRPO - SFT (pp)", ascending=False)

    st.dataframe(ex_piv.reset_index().rename(columns={"db_id": "Database"}), hide_index=True)

    if {"qlora_sft", "sft_targeted_grpo"}.issubset(set(ex_piv.columns)):
        fig_db, ax = plt.subplots(figsize=(9.5, 4.6))
        deltas = ex_piv["GRPO - SFT (pp)"].sort_values()
        bar_colors = ["#0F766E" if v >= 0 else "#DC2626" for v in deltas.values]
        ax.barh(deltas.index, deltas.values, color=bar_colors)
        ax.axvline(0, color="#334155", linewidth=1)
        ax.set_xlabel("EX Accuracy Delta: SFT-Targeted GRPO minus QLoRA SFT (percentage points)")
        ax.set_title("Where GRPO Helped vs. Regressed by Database")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_db)
        plt.close(fig_db)

# --- Tab 3: Side-by-Side Query Diff Explorer ---
with tab3:
    st.subheader("Side-by-Side SQL Comparison")
    filter_options = ["All queries"]
    if {"qlora_sft", "sft_targeted_grpo"}.issubset(set(order)):
        filter_options += [
            "GRPO fixed EX (SFT wrong -> GRPO right)",
            "GRPO broke EX (SFT right -> GRPO wrong)",
            "GRPO fixed Valid SQL (Error -> Executable)",
        ]
    if "sft_targeted_grpo" in order:
        filter_options += [
            "GRPO Schema Hallucinations",
            "GRPO Valid SQL, Wrong Result",
        ]
    if {"base_zero_shot", "qlora_sft", "sft_targeted_grpo"}.issubset(set(order)):
        filter_options.append("Base wrong -> Both SFT & GRPO right")

    fc1, fc2, fc3 = st.columns([1.4, 1.0, 1.2])
    mode = fc1.selectbox("Outcome filter", filter_options)
    dbs = ["All"] + sorted(wide["db_id"].unique().tolist())
    sel_db = fc2.selectbox("Database", dbs)
    search = fc3.text_input("Search question or Gold SQL", placeholder="e.g. GROUP BY, singer, HAVING")

    filtered = wide.copy()
    if mode == "GRPO fixed EX (SFT wrong -> GRPO right)":
        filtered = filtered[(filtered["qlora_sft__ex_match"] == 0) & (filtered["sft_targeted_grpo__ex_match"] == 1)]
    elif mode == "GRPO broke EX (SFT right -> GRPO wrong)":
        filtered = filtered[(filtered["qlora_sft__ex_match"] == 1) & (filtered["sft_targeted_grpo__ex_match"] == 0)]
    elif mode == "GRPO fixed Valid SQL (Error -> Executable)":
        filtered = filtered[(filtered["qlora_sft__exec_ok"] == 0) & (filtered["sft_targeted_grpo__exec_ok"] == 1)]
    elif mode == "GRPO Schema Hallucinations":
        filtered = filtered[filtered["sft_targeted_grpo__bucket"] == "Schema Hallucination"]
    elif mode == "GRPO Valid SQL, Wrong Result":
        filtered = filtered[filtered["sft_targeted_grpo__bucket"] == "Valid SQL, Wrong Result"]
    elif mode == "Base wrong -> Both SFT & GRPO right":
        filtered = filtered[
            (filtered["base_zero_shot__ex_match"] == 0)
            & (filtered["qlora_sft__ex_match"] == 1)
            & (filtered["sft_targeted_grpo__ex_match"] == 1)
        ]

    if sel_db != "All":
        filtered = filtered[filtered["db_id"] == sel_db]

    if search.strip():
        q = search.strip()
        mask = (
            filtered["question"].str.contains(q, case=False, na=False, regex=False)
            | filtered["gold_sql"].str.contains(q, case=False, na=False, regex=False)
        )
        filtered = filtered[mask]

    filtered = filtered.reset_index(drop=True)
    st.caption(f"Showing **{len(filtered)}** matching queries.")

    if len(filtered) == 0:
        st.info("No queries match the current filters.")
    else:
        idx = st.selectbox(
            "Select a query to inspect",
            options=list(range(len(filtered))),
            format_func=lambda i: f"[{filtered.loc[i, 'db_id']}] {filtered.loc[i, 'question'][:95]}",
        )
        row = filtered.loc[idx]
        st.markdown(f"**Database:** `{row['db_id']}`")
        st.markdown(f"**Question:** {row['question']}")
        st.markdown("**Gold SQL:**")
        st.code(str(row["gold_sql"]), language="sql")

        cols = st.columns(len(order))
        for col, run in zip(cols, order):
            render_model_card(col, run, row)
