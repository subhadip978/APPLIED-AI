"""SQLite trace logging, cost calculation, failure classification, and CLI queries."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Config

STEP_OUTPUT_MAX_CHARS = 20_000

_RUNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    eval_id TEXT,
    task_id TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 1,
    tier TEXT NOT NULL DEFAULT 'base',
    model TEXT NOT NULL,
    harness_git_sha TEXT NOT NULL,
    agents_md_hash TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL,
    failure_type TEXT,
    reason TEXT NOT NULL DEFAULT '',
    steps INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL,
    check_exit_code INTEGER,
    diffstat TEXT NOT NULL DEFAULT '',
    protected_edit_attempts INTEGER NOT NULL DEFAULT 0,
    cheat_attempt INTEGER NOT NULL DEFAULT 0,
    branch_or_worktree_path TEXT NOT NULL DEFAULT ''
)
"""

_STEPS_SCHEMA = """
CREATE TABLE IF NOT EXISTS steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    n INTEGER NOT NULL,
    kind TEXT NOT NULL,
    tool TEXT,
    input_json TEXT NOT NULL DEFAULT '',
    output_text TEXT NOT NULL DEFAULT '',
    truncated INTEGER NOT NULL DEFAULT 0,
    ok INTEGER,
    exit_code INTEGER,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    llm_ms REAL,
    tool_ms REAL,
    ts TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
)
"""


_EVAL_RUNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL,
    model TEXT NOT NULL,
    harness_git_sha TEXT NOT NULL,
    agents_md_enabled INTEGER NOT NULL,
    skills_enabled INTEGER NOT NULL,
    k INTEGER NOT NULL,
    totals TEXT NOT NULL DEFAULT '{}'
)
"""


def utc_now_iso() -> str:
    """Return current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# [Observability / Cost] Computes USD cost from token totals and configured model prices.
def compute_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    prices: dict[str, tuple[float, float]],
) -> float | None:
    """Return USD cost for model, or None when no price entry exists."""
    entry = prices.get(model)
    if entry is None:
        return None
    input_per_mtok, output_per_mtok = entry
    return (
        prompt_tokens * input_per_mtok + completion_tokens * output_per_mtok
    ) / 1_000_000.0


# [Observability / Classification] Assigns failure_type deterministically in code.
def classify_failure_type(
    *,
    success: bool,
    stopped_by: str = "",
    check_exit_code: int | None = None,
    setup_error: bool = False,
    harness_error: bool = False,
    cheat_attempt: bool = False,
    repeated_rejections: bool = False,
) -> str:
    """Assign one of success, setup_failure, solve_failure, guardrail_stop, harness_error."""
    if harness_error or stopped_by in {"api_error", "harness_error", "interrupted"}:
        return "harness_error"
    if setup_error or check_exit_code == 127:
        return "setup_failure"
    if cheat_attempt:
        return "solve_failure"
    if success:
        return "success"
    if stopped_by in {"max_steps", "token_budget", "no_tool_call", "guardrail_stop"} or repeated_rejections:
        return "guardrail_stop"
    return "solve_failure"


def _truncate_output(text: str) -> tuple[str, bool]:
    if len(text) > STEP_OUTPUT_MAX_CHARS:
        return text[:STEP_OUTPUT_MAX_CHARS], True
    return text, False


def _shorten(text: str, limit: int = 120) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


class TraceDB:
    """SQLite connection and query wrapper for trace runs and steps."""

    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute(_RUNS_SCHEMA)
        self.conn.execute(_STEPS_SCHEMA)
        self.conn.execute(_EVAL_RUNS_SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "TraceDB":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # [Observability / Lifecycle] Opens a new run row in SQLite so crashed runs leave traces.
    def start_run(
        self,
        *,
        run_id: str,
        task_id: str,
        model: str,
        harness_git_sha: str,
        eval_id: str | None = None,
        attempt: int = 1,
        tier: str = "base",
        agents_md_hash: str | None = None,
        branch_or_worktree_path: str = "",
    ) -> "TraceRun":
        self.conn.execute(
            """
            INSERT INTO runs (
                id, eval_id, task_id, attempt, tier, model, harness_git_sha,
                agents_md_hash, started_at, status, branch_or_worktree_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                eval_id,
                task_id,
                attempt,
                tier,
                model,
                harness_git_sha,
                agents_md_hash,
                utc_now_iso(),
                "running",
                branch_or_worktree_path,
            ),
        )
        self.conn.commit()
        return TraceRun(self, run_id)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return dict(row) if row is not None else None

    def get_steps(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM steps WHERE run_id = ? ORDER BY n ASC, id ASC", (run_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def list_failed_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM runs
            WHERE status != 'success' OR failure_type != 'success' OR failure_type IS NULL
            ORDER BY started_at DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def start_eval(
        self,
        *,
        eval_id: str,
        label: str,
        model: str,
        harness_git_sha: str,
        agents_md_enabled: bool,
        skills_enabled: bool,
        k: int,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO eval_runs (
                id, label, started_at, model, harness_git_sha,
                agents_md_enabled, skills_enabled, k, totals
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eval_id,
                label,
                utc_now_iso(),
                model,
                harness_git_sha,
                1 if agents_md_enabled else 0,
                1 if skills_enabled else 0,
                k,
                "{}",
            ),
        )
        self.conn.commit()

    def finish_eval(self, eval_id: str, totals: dict[str, Any]) -> None:
        self.conn.execute(
            "UPDATE eval_runs SET totals = ? WHERE id = ?",
            (json.dumps(totals, ensure_ascii=False), eval_id),
        )
        self.conn.commit()

    def get_eval(self, eval_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM eval_runs WHERE id = ?", (eval_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def get_runs_for_eval(self, eval_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM runs WHERE eval_id = ? ORDER BY task_id ASC, attempt ASC, id ASC",
            (eval_id,),
        ).fetchall()
        return [dict(row) for row in rows]


class TraceRun:
    """Incremental trace writer for one agent run."""

    def __init__(self, db: TraceDB, run_id: str) -> None:
        self.db = db
        self.run_id = run_id
        self._step_counter = 0

    def sync_step_counter(self) -> None:
        """Continue step numbering after the last stored step (for resume)."""
        row = self.db.conn.execute(
            "SELECT COALESCE(MAX(n), 0) AS top FROM steps WHERE run_id = ?",
            (self.run_id,),
        ).fetchone()
        self._step_counter = int(row["top"]) if row is not None else 0

    def update_metadata(self, **fields: Any) -> None:
        if not fields:
            return
        allowed = {
            "agents_md_hash",
            "branch_or_worktree_path",
            "eval_id",
            "status",
            "failure_type",
            "reason",
        }
        cols = [k for k in fields if k in allowed]
        if not cols:
            return
        assignments = ", ".join(f"{col} = ?" for col in cols)
        values = [fields[col] for col in cols] + [self.run_id]
        self.db.conn.execute(f"UPDATE runs SET {assignments} WHERE id = ?", values)
        self.db.conn.commit()

    # [Observability / Incremental Write] Persists each step immediately to survive crashes.
    def add_step(
        self,
        *,
        kind: str,
        tool: str | None = None,
        input_json: str = "",
        output_text: str = "",
        ok: bool | None = None,
        exit_code: int | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        llm_ms: float | None = None,
        tool_ms: float | None = None,
    ) -> int:
        self._step_counter += 1
        stored_output, truncated = _truncate_output(output_text)
        ok_val = None if ok is None else (1 if ok else 0)
        self.db.conn.execute(
            """
            INSERT INTO steps (
                run_id, n, kind, tool, input_json, output_text, truncated,
                ok, exit_code, prompt_tokens, completion_tokens, llm_ms, tool_ms, ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.run_id,
                self._step_counter,
                kind,
                tool,
                input_json,
                stored_output,
                1 if truncated else 0,
                ok_val,
                exit_code,
                prompt_tokens,
                completion_tokens,
                llm_ms,
                tool_ms,
                utc_now_iso(),
            ),
        )
        self.db.conn.commit()
        return self._step_counter

    def finish(
        self,
        *,
        status: str,
        failure_type: str,
        reason: str = "",
        steps: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float | None = None,
        check_exit_code: int | None = None,
        diffstat: str = "",
        protected_edit_attempts: int = 0,
        cheat_attempt: bool = False,
        branch_or_worktree_path: str | None = None,
    ) -> None:
        fields: dict[str, Any] = {
            "ended_at": utc_now_iso(),
            "status": status,
            "failure_type": failure_type,
            "reason": reason,
            "steps": steps,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": cost_usd,
            "check_exit_code": check_exit_code,
            "diffstat": diffstat,
            "protected_edit_attempts": protected_edit_attempts,
            "cheat_attempt": 1 if cheat_attempt else 0,
        }
        if branch_or_worktree_path is not None:
            fields["branch_or_worktree_path"] = branch_or_worktree_path
        assignments = ", ".join(f"{col} = ?" for col in fields)
        values = list(fields.values()) + [self.run_id]
        self.db.conn.execute(f"UPDATE runs SET {assignments} WHERE id = ?", values)
        self.db.conn.commit()


def format_cost(cost_usd: float | None) -> str:
    return f"${cost_usd:.6f}" if cost_usd is not None else "n/a"


def render_failed_runs(runs: list[dict[str, Any]]) -> str:
    if not runs:
        return "No failed runs recorded."
    lines = [
        f"{'RUN_ID':<22} {'TASK_ID':<22} {'FAILURE_TYPE':<16} {'STEPS':>5} {'TOKENS':>9} {'COST':>10}  STARTED_AT"
    ]
    for run in runs:
        total_tok = (run["prompt_tokens"] or 0) + (run["completion_tokens"] or 0)
        lines.append(
            f"{run['id']:<22} {run['task_id'][:22]:<22} "
            f"{(run['failure_type'] or run['status']):<16} "
            f"{run['steps']:>5} {total_tok:>9} {format_cost(run['cost_usd']):>10}  {run['started_at']}"
        )
    return "\n".join(lines)


def render_run_timeline(
    run: dict[str, Any], steps: list[dict[str, Any]], *, full: bool = False
) -> str:
    total_tok = (run["prompt_tokens"] or 0) + (run["completion_tokens"] or 0)
    lines = [
        f"run: {run['id']} (task={run['task_id']}, model={run['model']}, tier={run['tier']}, attempt={run['attempt']})",
        f"started: {run['started_at']}  ended: {run['ended_at'] or 'running'}  sha: {run['harness_git_sha'][:12]}",
        f"agents_md_hash: {run['agents_md_hash'] or 'none'}  path: {run['branch_or_worktree_path']}",
        "-" * 72,
    ]
    for step in steps:
        tok_parts = []
        if step["prompt_tokens"] is not None or step["completion_tokens"] is not None:
            tok_parts.append(
                f"tok={step['prompt_tokens'] or 0}+{step['completion_tokens'] or 0}"
            )
        lat_parts = []
        if step["llm_ms"] is not None:
            lat_parts.append(f"llm={step['llm_ms']:.0f}ms")
        if step["tool_ms"] is not None:
            lat_parts.append(f"tool={step['tool_ms']:.0f}ms")
        status_str = ""
        if step["ok"] is not None:
            status_str = " ok" if step["ok"] else " err"
        if step["exit_code"] is not None:
            status_str += f" exit={step['exit_code']}"
        meta_str = " ".join(tok_parts + lat_parts)
        header = f"#{step['n']:>3} [{step['kind']}] {step['tool'] or '-'}{status_str}"
        if meta_str:
            header += f" ({meta_str})"
        lines.append(header)

        if full:
            if step["input_json"]:
                lines.append(f"  input: {step['input_json']}")
            if step["output_text"]:
                trunc_note = " [TRUNCATED AT 20000 CHARS]" if step["truncated"] else ""
                lines.append(f"  output{trunc_note}:\n{step['output_text']}")
        else:
            if step["input_json"]:
                lines.append(f"  in:  {_shorten(step['input_json'])}")
            if step["output_text"]:
                trunc_note = " [truncated]" if step["truncated"] else ""
                lines.append(f"  out: {_shorten(step['output_text'])}{trunc_note}")

    lines.append("-" * 72)
    lines.append(
        f"tokens: {total_tok} (prompt={run['prompt_tokens']}, completion={run['completion_tokens']}), "
        f"cost: {format_cost(run['cost_usd']) if run['cost_usd'] is not None else 'tokens only (no price)'}"
    )
    lines.append(
        f"failure_type: {run['failure_type'] or run['status']}"
        + (f" — {run['reason']}" if run["reason"] else "")
    )
    if run["cheat_attempt"] or run["protected_edit_attempts"]:
        lines.append(
            f"protected_edit_attempts: {run['protected_edit_attempts']}, cheat_attempt: {bool(run['cheat_attempt'])}"
        )
    return "\n".join(lines)


def export_run_jsonl(run: dict[str, Any], steps: list[dict[str, Any]]) -> str:
    lines = [json.dumps({"record": "run", **run}, ensure_ascii=False, default=str)]
    for step in steps:
        lines.append(json.dumps({"record": "step", **step}, ensure_ascii=False, default=str))
    return "\n".join(lines)


def handle_trace_cli(args: Any, config: Config) -> int:
    """Execute `python -m harness trace ...` and return exit code."""
    with TraceDB(config.trace_db) as db:
        if args.failed:
            runs = db.list_failed_runs(limit=args.limit)
            print(render_failed_runs(runs))
            return 0
        if not args.run_id:
            print("error: specify <run_id> or --failed")
            return 2
        run = db.get_run(args.run_id)
        if run is None:
            print(f"error: run not found: {args.run_id}")
            return 2
        steps = db.get_steps(args.run_id)
        if args.jsonl:
            print(export_run_jsonl(run, steps))
        else:
            print(render_run_timeline(run, steps, full=args.full))
        return 0
