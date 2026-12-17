"""Programmatic verifiable reward functions for TRL GRPOTrainer."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .verifier import (
    FORBIDDEN_RE,
    STRICT_FORMAT_RE,
    execute_sql_safe,
    extract_sql,
    get_db_path,
    is_schema_hallucination,
)


def extract_completion_text(completion: Any) -> str:
    """Normalize TRL completion payloads (chat message list, dict, or str)."""
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict):
            return str(first.get("content", ""))
        return str(first)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def format_reward_func(
    completions: Sequence[Any],
    reward: float = 0.2,
    **kwargs: Any,
) -> list[float]:
    """Reward strict `<reasoning>...</reasoning><sql>...</sql>` formatting."""
    rewards: list[float] = []
    for comp in completions:
        text = extract_completion_text(comp)
        rewards.append(reward if STRICT_FORMAT_RE.search(text) else 0.0)
    return rewards


def make_sql_execution_reward_func(
    db_root: str | Path = "./spider_data",
    max_vm_ops: int = 50_000,
    valid_reward: float = 0.2,
    exact_match_bonus: float = 1.0,
    forbidden_penalty: float = -0.2,
) -> Callable[..., list[float]]:
    """Create the cold-start SQL execution reward used in `qlora_grpo`."""

    def sql_execution_reward_func(
        completions: Sequence[Any],
        db_id: Sequence[str],
        gold_sql: Sequence[str],
        **kwargs: Any,
    ) -> list[float]:
        rewards: list[float] = []
        for comp, d_id, g_sql in zip(completions, db_id, gold_sql):
            text = extract_completion_text(comp)
            pred_sql = extract_sql(text)
            if not pred_sql:
                rewards.append(0.0)
                continue
            if FORBIDDEN_RE.search(pred_sql):
                rewards.append(forbidden_penalty)
                continue

            db_path = get_db_path(d_id, db_root=db_root)
            try:
                pred_rows = execute_sql_safe(db_path, pred_sql, max_vm_ops=max_vm_ops)
                score = valid_reward
                gold_rows = execute_sql_safe(db_path, g_sql, max_vm_ops=max_vm_ops)
                if pred_rows == gold_rows:
                    score += exact_match_bonus
                rewards.append(score)
            except Exception:
                rewards.append(0.0)
        return rewards

    sql_execution_reward_func.__name__ = "sql_execution_reward_func"
    return sql_execution_reward_func


def make_sft_grpo_reward_func(
    db_root: str | Path = "./spider_data",
    max_vm_ops: int = 50_000,
    valid_reward: float = 0.2,
    exact_match_bonus: float = 1.0,
    empty_penalty: float = -0.2,
    hallucination_penalty: float = -0.3,
    forbidden_penalty: float = -0.5,
) -> Callable[..., list[float]]:
    """Create the schema-penalized reward used in `sft_then_grpo` and `sft_targeted_grpo`.

    Assigns explicit negative credit to missing table/column hallucinations so
    GRPO suppresses schema drift without requiring `<reasoning>` tags.
    """

    def sft_grpo_reward_func(
        completions: Sequence[Any],
        db_id: Sequence[str],
        gold_sql: Sequence[str],
        **kwargs: Any,
    ) -> list[float]:
        rewards: list[float] = []
        for comp, d_id, g_sql in zip(completions, db_id, gold_sql):
            text = extract_completion_text(comp)
            pred_sql = extract_sql(text)
            if not pred_sql:
                rewards.append(empty_penalty)
                continue
            if FORBIDDEN_RE.search(pred_sql):
                rewards.append(forbidden_penalty)
                continue

            db_path = get_db_path(d_id, db_root=db_root)
            try:
                pred_rows = execute_sql_safe(db_path, pred_sql, max_vm_ops=max_vm_ops)
                score = valid_reward
                gold_rows = execute_sql_safe(db_path, g_sql, max_vm_ops=max_vm_ops)
                if pred_rows == gold_rows:
                    score += exact_match_bonus
                rewards.append(score)
            except Exception as exc:
                if is_schema_hallucination(str(exc)):
                    rewards.append(hallucination_penalty)
                else:
                    rewards.append(0.0)
        return rewards

    sft_grpo_reward_func.__name__ = "sft_grpo_reward_func"
    return sft_grpo_reward_func


# Default callables expecting Spider DBs under ./spider_data
sql_execution_reward_func = make_sql_execution_reward_func()
sft_grpo_reward_func = make_sft_grpo_reward_func()
