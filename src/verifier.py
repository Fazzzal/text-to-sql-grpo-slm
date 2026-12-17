"""Read-only SQLite execution sandbox and decoupled Text-to-SQL grader."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are an expert SQLite developer. Given a database schema and a question, "
    "write 2-3 brief sentences of reasoning inside <reasoning>...</reasoning> "
    "and output ONLY the final SQLite query inside <sql>...</sql>. "
    "Use only tables and columns explicitly defined in the schema."
)

STRICT_FORMAT_RE = re.compile(
    r"<reasoning>(.*?)</reasoning>\s*<sql>(.*?)</sql>",
    re.DOTALL | re.IGNORECASE,
)
SQL_TAG_RE = re.compile(r"<sql>(.*?)</sql>", re.DOTALL | re.IGNORECASE)
MD_SQL_RE = re.compile(r"```sql\s*(.*?)```", re.DOTALL | re.IGNORECASE)
FORBIDDEN_RE = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|ATTACH|DETACH|PRAGMA)\b",
    re.IGNORECASE,
)


def get_db_path(db_id: str, db_root: str | Path = "./spider_data") -> str:
    """Resolve the local SQLite database path for a Spider db_id."""
    return str(Path(db_root) / "database" / db_id / f"{db_id}.sqlite")


def _open_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open an existing SQLite database strictly in read-only URI mode."""
    resolved = Path(db_path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"SQLite database not found: {resolved}")
    return sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)


def extract_ddl_schema(db_path: str | Path) -> str:
    """Extract CREATE TABLE DDL statements from a SQLite database."""
    conn = _open_readonly(db_path)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL;"
        ).fetchall()
        return "\n".join(row[0].strip() + ";" for row in rows)
    finally:
        conn.close()


def execute_sql_safe(
    db_path: str | Path,
    query: str,
    max_vm_ops: int = 50_000,
    ops_per_callback: int = 1_000,
) -> list[tuple[Any, ...]]:
    """Execute a read-only SQLite query with keyword checks and a VM op limit.

    `max_vm_ops` bounds the number of progress-handler callbacks; with the
    default `ops_per_callback=1_000`, queries exceeding roughly 50M SQLite
    bytecode instructions are interrupted to prevent runaway Cartesian joins.
    """
    if FORBIDDEN_RE.search(query):
        raise ValueError("Forbidden SQL keyword")

    conn = _open_readonly(db_path)
    callbacks = 0

    def _abort_handler() -> int:
        nonlocal callbacks
        callbacks += 1
        return 1 if callbacks > max_vm_ops else 0

    conn.set_progress_handler(_abort_handler, ops_per_callback)
    try:
        rows = conn.execute(query).fetchall()
        if "order by" not in query.lower():
            rows = sorted(rows, key=lambda r: [str(v) for v in r])
        return rows
    finally:
        conn.close()


def extract_sql(completion: str) -> str:
    """Extract SQL from <sql> tags first, falling back to fenced ```sql blocks."""
    match = SQL_TAG_RE.search(completion)
    if match:
        sql = match.group(1).strip()
    else:
        match = MD_SQL_RE.search(completion)
        sql = match.group(1).strip() if match else ""

    sql = sql.strip("`").strip()
    sql = re.sub(r"^sql(?=\s|$)", "", sql, count=1, flags=re.IGNORECASE).strip()
    return sql


def is_schema_hallucination(error_msg: str) -> bool:
    """Check whether a SQLite error reflects a missing table or column."""
    err = error_msg.lower()
    return "no such column" in err or "no such table" in err


def classify_error_bucket(ex_match: int, exec_ok: int, error: str | None) -> str:
    """Map grading output to the benchmark failure-analysis buckets."""
    if ex_match == 1:
        return "Exact Match"
    if exec_ok == 1:
        return "Valid SQL, Wrong Result"
    err = (error or "").lower()
    if err == "no_sql_extracted":
        return "No SQL Extracted"
    if is_schema_hallucination(err):
        return "Schema Hallucination"
    if "syntax error" in err:
        return "SQL Syntax Error"
    return "Other SQL Error"


def grade_prediction(
    completion: str,
    db_path: str | Path,
    gold_sql: str,
    max_vm_ops: int = 50_000,
) -> dict[str, Any]:
    """Grade one model completion against gold SQL using SQLite execution match.

    Format compliance (`format_ok`) is tracked separately from SQL extraction
    and execution accuracy (`ex_match`) so formatting misses do not mask
    valid generated queries.
    """
    format_ok = 1 if STRICT_FORMAT_RE.search(completion) else 0
    pred_sql = extract_sql(completion)
    if not pred_sql:
        return {
            "format_ok": format_ok,
            "exec_ok": 0,
            "ex_match": 0,
            "pred_sql": "",
            "error": "no_sql_extracted",
        }

    try:
        pred_rows = execute_sql_safe(db_path, pred_sql, max_vm_ops=max_vm_ops)
    except Exception as exc:
        return {
            "format_ok": format_ok,
            "exec_ok": 0,
            "ex_match": 0,
            "pred_sql": pred_sql,
            "error": str(exc)[:120],
        }

    try:
        gold_rows = execute_sql_safe(db_path, gold_sql, max_vm_ops=max_vm_ops)
        match = 1 if pred_rows == gold_rows else 0
    except Exception:
        match = 0

    return {
        "format_ok": format_ok,
        "exec_ok": 1,
        "ex_match": match,
        "pred_sql": pred_sql,
        "error": "",
    }
