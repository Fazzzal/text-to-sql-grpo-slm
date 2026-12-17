# Text-to-SQL Post-Training with GRPO (`Qwen2.5-Coder-1.5B-Instruct`)

End-to-end reinforcement learning post-training pipeline for a **1.5B-parameter small language model** on the **Spider** Text-to-SQL benchmark using **4-bit QLoRA** and **Group Relative Policy Optimization (GRPO)** with a deterministic, sandboxed SQLite execution verifier—trained and evaluated entirely on a single **free-tier Kaggle T4 GPU (16 GB VRAM)**.

**Links:** [Live Benchmark Explorer (Streamlit)](https://text-to-sql-grpo-slm.streamlit.app) · [Winning LoRA Adapter (Hugging Face)](https://huggingface.co/Fazzzal/qwen2.5-coder-1.5b-spider-sft-targeted-grpo)

---

## Headline Results — Full Spider Dev Split ($N = 1,034$)

All three primary models were evaluated identically using greedy decoding (`do_sample=False`) against read-only SQLite execution on the complete Spider validation split (1,034 questions across 20 unseen databases).

| Model | Valid SQL % | Execution Accuracy (EX) | Schema Hallucinations | Valid SQL, Wrong Result | Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`base_zero_shot`** (`Qwen2.5-Coder-1.5B-Instruct`) | 70.89% | 42.94% (444/1034) | 26.5% (274) | 27.9% (289) | 2818.8 ms |
| **`qlora_sft`** (2 ep, 610 Goldilocks prompts) | 84.14% | 62.57% (647/1034) | 15.0% (155) | 21.6% (223) | 917.7 ms |
| **`sft_targeted_grpo`** (Merged SFT + GRPO, $G=6$, 2 ep) | **86.17%** | **63.73% (659/1034)** | **12.7% (131)** | 22.4% (232) | **889.3 ms** |

**Key deltas (`base_zero_shot` → `sft_targeted_grpo`):**
- **+20.79 pp** Execution Accuracy (`42.94%` → `63.73%`, +215 exact matches)
- **+15.28 pp** Valid SQL Execution Rate (`70.89%` → `86.17%`, +158 executable queries)
- **−52.2% relative** Schema Hallucinations (`274` → `131` queries; −24 further vs. SFT)
- **3.17× lower** median latency (`2818.8 ms` → `889.3 ms`)
- **Head-to-head (`qlora_sft` vs. `sft_targeted_grpo`):** GRPO fixed **36** EX misses and broke **24** (net **+12 EX**); fixed **43** non-executable queries and broke **22** (net **+21 Valid SQL**).

![Benchmark Overview](assets/benchmark_overview.png)

![Failure Breakdown](assets/failure_breakdown.png)

---

## Why SFT Warm-Starting Matters — Diagnostic Ablation ($n = 250$)

Before running the full 1,034-query benchmark, all training regimes were screened on a 250-query Spider dev slice to isolate **cold-start GRPO**, **SFT warm-starting**, and **SFT-targeted Pass@4 filtering**:

| Run ($n = 250$) | Strict Format % | Valid SQL % | EX % | Schema Hallucinations | Valid SQL, Wrong | Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_zero_shot` | 0.0% | 64.8% | 43.6% | 33.6% (84) | 21.2% (53) | 2624.0 ms |
| `qlora_grpo` (Cold-Start, $G=4$, 1 ep) | **83.6%** | 58.0% | 42.8% | 40.4% (101) | 15.2% (38) | 3528.7 ms |
| `qlora_sft` | 0.0% | 77.2% | 58.0% | — | — | 934.3 ms |
| `sft_then_grpo` (Base-filtered, $G=4$, 1 ep) | 0.0% | 78.4% | 58.8% | 21.2% (53) | 19.6% (49) | **916.8 ms** |
| `sft_targeted_grpo` (SFT-filtered, $G=6$, 2 ep) | 0.0% | **80.0%** | **58.8%** | **18.8% (47)** | 21.2% (53) | 956.1 ms |

*(Note: `qlora_grpo` and `sft_then_grpo` were retained as $n=250$ diagnostic ablations rather than scaled to $N=1,034$ to conserve T4 quota.)*

---

## Core Engineering Findings

1. **Evaluation rigor catches fake RL gains early:** An initial strict XML regex (`<reasoning>...</reasoning>...<sql>...</sql>`) scored `base_zero_shot` at `0.0%` EX because it skipped `<reasoning>` tags. Decoupling format compliance from SQL extraction exposed a second artifact: `max_new_tokens=320` truncated **30.4%** of base outputs mid-query (`26.0%` EX). Raising the budget to `448` tokens with a tighter system prompt reduced truncation to `0.9%` on full Spider dev (`42.94%` EX).
2. **Cold-start GRPO chases format over grounding at 1.5B scale:** Starting RL directly from `base_zero_shot` pushed strict `<reasoning>` format compliance from `0.0%` → `83.6%` and reduced `Valid SQL, Wrong Result` (`21.2%` → `15.2%`), yet schema hallucinations climbed from `33.6%` → `40.4%`, pulling EX down `-0.8 pp`. Without an SFT anchor or explicit hallucination penalty, the policy spent its gradient budget earning easy `+0.2` format rewards.
3. **Merging SFT LoRA preserves the right KL reference:** Passing an active `PeftModel` into TRL's `GRPOTrainer` disables the adapter when computing reference logprobs, which silently anchors KL back to the cold base model instead of the SFT policy. Merging `qlora_sft_adapter` into `fp16` base weights first, then reloading in 4-bit NF4 with a fresh LoRA adapter, keeps KL anchored directly to the SFT policy.
4. **SFT-targeted Pass@4 filtering reveals the direct-SQL ceiling:** Pass@4 difficulty filtering on fresh unseen training slices shifted `4/4` mastery from **14.5%** (Base) to **43.6%** (SFT), shrinking the active `1/4`–`3/4` RL zone from **50.8%** → **28.9%**. On full dev, `sft_targeted_grpo` drove conditional accuracy on executable queries to **73.96%** (vs. **74.37%** for SFT and **60.57%** for Base), indicating that the `+1.16 pp` EX gain came primarily from suppressing hallucinations rather than solving harder multi-hop joins—which likely require chain-of-thought scratchpad tokens at 1.5B scale.

![Pass@4 Shift](assets/pass4_shift.png)

---

## Pipeline & Training Configuration

All training stages use `Qwen/Qwen2.5-Coder-1.5B-Instruct` with 4-bit NF4 QLoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, all 7 linear layers: `q/k/v/o/gate/up/down_proj`), `paged_adamw_8bit`, cosine LR schedule, and `fp16` compute on a single T4 GPU.

| Stage | Dataset Slice (Spider Train, `seed=42`) | Key Hyperparameters | Verifiable Reward |
| :--- | :--- | :--- | :--- |
| **Base Pass@4 Filter** | `[:1200]` → 610 prompts (`1/4`–`3/4`) | `T=0.8`, `G=4`, `max_new_tokens=448` | Read-only SQLite EX match |
| **`qlora_sft`** | 610 Goldilocks prompts (direct `<sql>`) | 2 ep, eff. batch 8, `lr=2e-4` | Cross-entropy on completion only |
| **`qlora_grpo`** (Cold-Start) | 610 Base-filtered prompts | 1 ep (152 steps), `G=4`, `T=0.8`, `lr=5e-6`, `beta=0.04`, `max_len=448` | `+0.2` format, `+0.2` valid, `+1.0` EX, `-0.2` forbidden |
| **`sft_then_grpo`** | 610 Base-filtered prompts (merged SFT) | 1 ep (152 steps), `G=4`, `T=0.9`, `lr=2e-6`, `beta=0.02`, `max_len=256` | `+1.2` EX, `+0.2` valid, `0.0` other err, `-0.2` empty, `-0.3` hallucination, `-0.5` forbidden |
| **SFT Pass@4 Filter** | `[1200:2700]` (unseen) → 433 prompts | `T=0.9`, `G=4`, `max_new_tokens=256` | Read-only SQLite EX match |
| **`sft_targeted_grpo`** | 433 SFT-filtered prompts (merged SFT) | 2 ep (216 steps), `G=6`, `T=0.9`, `lr=5e-6`, `beta=0.02`, `max_len=256` | Same schema-penalized reward as `sft_then_grpo` |

### Sandboxed SQLite Verifier (`src/verifier.py`)
- Opens databases strictly in read-only URI mode (`file:{db_path}?mode=ro`)
- Blocks mutating/pragma keywords (`DROP`, `DELETE`, `INSERT`, `UPDATE`, `ALTER`, `ATTACH`, `DETACH`, `PRAGMA`)
- Attaches `conn.set_progress_handler` (abort cap: `50,000` VM callbacks × `1,000` ops) to stop runaway Cartesian joins
- Sorts result rows deterministically unless `ORDER BY` is present in the query

---

## Local Quickstart

```bash
git clone [https://github.com/Fazzzal/text-to-sql-grpo-slm.git](https://github.com/Fazzzal/text-to-sql-grpo-slm.git)
cd text-to-sql-grpo-slm
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Regenerate benchmark charts into assets/
python scripts/generate_charts.py

# 2. Launch the interactive DuckDB benchmark explorer
streamlit run app.py
```

---

## Limitations & Next Steps

- **Direct SQL vs. CoT reasoning:** Because Spider lacks gold reasoning traces, SFT trained direct `<sql>` outputs. Next iteration: rejection-sample valid `<reasoning>+<sql>` traces from Base/SFT to run **CoT-SFT → GRPO** and unlock multi-hop `JOIN` / `GROUP BY` / `HAVING` gains.
- **Reward shaping:** Add AST-level partial credit (table/column overlap) for queries currently returning `Valid SQL, Wrong Result` (`22.4%` of dev queries).
- **Harder benchmarks:** Evaluate zero-shot transfer on **BIRD** (noisier real-world schemas and larger databases).
- **Full-split ablations:** Run `qlora_grpo` and `sft_then_grpo` on all 1,034 queries for complete parity across all 5 runs.
