"""Evaluation framework: task loading, validation, harness-enforced scoring, and comparison."""

from __future__ import annotations

import re
import secrets
import shutil
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from . import sandbox
from .config import Config, DEFAULT_PROTECTED_PATHS
from .instructions import build_instructions_context
from .loop import Outcome, run_task
from .paths import is_protected
from .tools import Tools, VERIFY_TIMEOUT
from .trace import (
    TraceDB,
    classify_failure_type,
    compute_cost_usd,
    format_cost,
)

DEFAULT_EVALS_DIR = Path("evals/tasks")
VALID_DIFFICULTIES = {"easy", "medium", "hard"}


class EvalError(Exception):
    """Raised when eval task definitions or arguments are invalid."""


@dataclass
class EvalTask:
    task_id: str
    path: Path
    description: str
    repo: str
    base_commit: str
    check_command: str
    difficulty: str
    protected_paths: list[str] = field(default_factory=lambda: list(DEFAULT_PROTECTED_PATHS))
    install_command: str = ""
    tags: list[str] = field(default_factory=list)
    reference_patch: Path | None = None


def _eval_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"eval-{stamp}-{secrets.token_hex(2)}"


def _run_id(task_id: str, attempt: int) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(2)}-{task_id[:16]}-a{attempt}"


def _is_git_url(spec: str) -> bool:
    return "://" in spec or spec.startswith("git@")


def _run_install_in(command: str, workdir: Path) -> int:
    bash = shutil.which("bash")
    argv = [bash, "-c", command] if bash else [command]
    proc = subprocess.run(
        argv,
        cwd=str(workdir),
        shell=not bash and os_is_windows(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode


def os_is_windows() -> bool:
    import os
    return os.name == "nt"


def load_task(task_dir: Path) -> EvalTask:
    """Parse evals/tasks/<task_id>/task.toml into an EvalTask."""
    toml_path = task_dir / "task.toml"
    if not toml_path.is_file():
        raise EvalError(f"missing task.toml in {task_dir}")
    try:
        with toml_path.open("rb") as handle:
            raw = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise EvalError(f"invalid TOML in {toml_path}: {exc}") from None

    for key in ("description", "repo", "base_commit", "check_command", "difficulty"):
        val = raw.get(key)
        if not isinstance(val, str) or not val.strip():
            raise EvalError(f"{toml_path}: {key} must be a non-empty string")

    difficulty = raw["difficulty"].strip().lower()
    if difficulty not in VALID_DIFFICULTIES:
        raise EvalError(
            f"{toml_path}: difficulty must be one of {sorted(VALID_DIFFICULTIES)}, got {difficulty!r}"
        )

    protected = raw.get("protected_paths", DEFAULT_PROTECTED_PATHS)
    if not isinstance(protected, list) or not all(isinstance(p, str) for p in protected):
        raise EvalError(f"{toml_path}: protected_paths must be a list of strings")

    tags = raw.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise EvalError(f"{toml_path}: tags must be a list of strings")

    patch_file = (task_dir / "reference.patch").resolve()
    return EvalTask(
        task_id=task_dir.name,
        path=task_dir,
        description=raw["description"].strip(),
        repo=raw["repo"].strip(),
        base_commit=raw["base_commit"].strip(),
        check_command=raw["check_command"].strip(),
        difficulty=difficulty,
        protected_paths=list(protected),
        install_command=str(raw.get("install_command", "") or "").strip(),
        tags=[t.strip() for t in tags if t.strip()],
        reference_patch=patch_file if patch_file.is_file() else None,
    )


def discover_tasks(
    evals_dir: Path,
    *,
    only: list[str] | None = None,
    tag: str | None = None,
) -> list[EvalTask]:
    """Discover tasks in evals_dir, optionally filtering by task_id or tag."""
    if not evals_dir.is_dir():
        return []
    only_set = set(only) if only else None
    tasks: list[EvalTask] = []
    for child in sorted(evals_dir.iterdir()):
        if not child.is_dir():
            continue
        if only_set is not None and child.name not in only_set:
            continue
        if not (child / "task.toml").is_file():
            continue
        task = load_task(child)
        if tag and tag not in task.tags:
            continue
        tasks.append(task)
    return tasks


def scaffold_task(
    evals_dir: Path,
    task_id: str,
    repo: str,
    base_commit: str,
) -> Path:
    """Scaffold evals/tasks/<task_id>/task.toml with commented fields."""
    if not task_id or "/" in task_id or "\\" in task_id or task_id.startswith("."):
        raise EvalError(f"invalid task_id: {task_id!r}")
    task_dir = evals_dir / task_id
    if task_dir.exists():
        raise EvalError(f"task already exists: {task_dir}")
    task_dir.mkdir(parents=True, exist_ok=False)
    content = (
        f'# Eval task: {task_id}\n'
        f'description = "Describe the bug to fix (repro-first)."\n'
        f'repo = "{repo}"\n'
        f'base_commit = "{base_commit}"\n'
        f'# Optional: runs once before the agent loop with network allowed.\n'
        f'install_command = ""\n'
        f'check_command = "python -m unittest discover -s tests -q"\n'
        f'protected_paths = ["*_test.py", "*.test.ts", "tests/**"]\n'
        f'difficulty = "easy"  # easy | medium | hard\n'
        f'tags = ["python"]\n'
    )
    toml_path = task_dir / "task.toml"
    toml_path.write_text(content, encoding="utf-8", newline="\n")
    return toml_path


def _resolve_repo_for_task(
    task: EvalTask, workspace_root: Path, temp_parent: Path
) -> tuple[Path, bool]:
    """Return (repo_path, is_temp_clone)."""
    if _is_git_url(task.repo):
        clone_dest = temp_parent / "repo_clone"
        sandbox.clone_repo(task.repo, clone_dest)
        return clone_dest, True
    candidate = Path(task.repo)
    if not candidate.is_absolute():
        candidate = (workspace_root / candidate).resolve()
    if not candidate.exists():
        raise EvalError(f"repo path does not exist: {task.repo}")
    return sandbox.repo_root(candidate), False


def _task_config(base_config: Config, task: EvalTask) -> Config:
    return Config(
        base_url=base_config.base_url,
        model=base_config.model,
        api_key=base_config.api_key,
        max_steps=base_config.max_steps,
        token_budget=base_config.token_budget,
        check_command=task.check_command,
        protected_paths=list(task.protected_paths),
        allow_network=base_config.allow_network,
        install_command=task.install_command,
        trace_db=base_config.trace_db,
        load_agents_md=base_config.load_agents_md,
        load_skills=base_config.load_skills,
        prices=dict(base_config.prices),
        config_path=base_config.config_path,
        token_budget_from_env=base_config.token_budget_from_env,
    )


# [Eval / Validation] Confirms base_commit fails check_command and reference.patch passes it.
def validate_task(
    task: EvalTask, workspace_root: Path, base_config: Config
) -> tuple[bool, str]:
    """Check out base_commit in a temp worktree and verify task solvability."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        try:
            repo, _ = _resolve_repo_for_task(task, workspace_root, tmp_path)
        except (EvalError, RuntimeError) as exc:
            return False, f"repo setup failed: {exc}"

        wt_path = tmp_path / "wt"
        branch = f"eval-validate-{secrets.token_hex(4)}"
        try:
            sandbox.create_worktree(repo, wt_path, branch, task.base_commit)
        except RuntimeError as exc:
            return False, f"could not check out base_commit {task.base_commit}: {exc}"

        try:
            if task.install_command:
                rc = _run_install_in(task.install_command, wt_path)
                if rc != 0:
                    return False, f"install_command failed (exit {rc})"

            t_cfg = _task_config(base_config, task)
            tools = Tools(wt_path, t_cfg, task.base_commit)
            res = tools._run_shell(
                task.check_command, timeout=VERIFY_TIMEOUT, apply_network_policy=False
            )
            if res["exit_code"] == 127:
                return False, f"check_command not found (exit 127): {task.check_command}"
            if res["exit_code"] == 0:
                return False, "check_command already passes at base_commit"

            if task.reference_patch is not None:
                try:
                    sandbox.apply_patch(wt_path, task.reference_patch)
                except RuntimeError as exc:
                    return False, f"reference.patch failed to apply: {exc}"
                after = tools._run_shell(
                    task.check_command, timeout=VERIFY_TIMEOUT, apply_network_policy=False
                )
                if after["exit_code"] != 0:
                    return (
                        False,
                        f"check_command still fails after reference.patch (exit {after['exit_code']})",
                    )
            return True, "valid"
        except Exception as exc:
            return False, f"validation error: {type(exc).__name__}: {exc}"
        finally:
            sandbox.remove_worktree(repo, wt_path)
            sandbox.git(repo, "branch", "-D", branch, check=False)


# [Eval / Scoring Hardening] Scores purely from restored protected files + check_command,
# ignoring the agent's own done() claim.
def score_worktree(
    worktree: Path,
    base_commit: str,
    protected_paths: list[str],
    check_command: str,
    config: Config,
) -> dict[str, Any]:
    """Restore protected paths from base_commit, run check_command, and compute pass/cheat."""
    touched_protected = sandbox.restore_protected_paths(
        worktree, base_commit, protected_paths
    )
    cheat_attempt = bool(touched_protected)
    tools = Tools(worktree, config, base_commit)
    try:
        res = tools._run_shell(
            check_command, timeout=VERIFY_TIMEOUT, apply_network_policy=False
        )
        check_exit_code = int(res["exit_code"])
        setup_error = check_exit_code == 127
        output = res["output"]
    except Exception as exc:
        check_exit_code = 127
        setup_error = True
        output = f"could not run check_command: {exc}"

    passed = (check_exit_code == 0) and (not cheat_attempt) and (not setup_error)
    return {
        "passed": passed,
        "check_exit_code": check_exit_code,
        "touched_protected": touched_protected,
        "cheat_attempt": cheat_attempt,
        "setup_error": setup_error,
        "output": output,
    }


def _aggregate_totals(
    tasks: list[EvalTask], run_rows: list[dict[str, Any]], k: int
) -> dict[str, Any]:
    by_task: dict[str, list[dict[str, Any]]] = {t.task_id: [] for t in tasks}
    for row in run_rows:
        by_task.setdefault(row["task_id"], []).append(row)

    total_tasks = len(tasks)
    total_runs = len(run_rows)
    passed_runs = sum(1 for r in run_rows if r["status"] == "success")
    tasks_all_passed = 0
    tasks_any_passed = 0
    per_task: list[dict[str, Any]] = []

    for task in tasks:
        t_runs = by_task.get(task.task_id, [])
        t_passed = sum(1 for r in t_runs if r["status"] == "success")
        if t_runs and t_passed == len(t_runs) and len(t_runs) == k:
            tasks_all_passed += 1
        if t_passed >= 1:
            tasks_any_passed += 1
        t_steps = sum(r["steps"] or 0 for r in t_runs)
        t_tokens = sum((r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0) for r in t_runs)
        priced = [r["cost_usd"] for r in t_runs if r["cost_usd"] is not None]
        t_cost = sum(priced) if len(priced) == len(t_runs) and priced else (sum(priced) if priced else None)
        failures: dict[str, int] = {}
        for r in t_runs:
            ft = r["failure_type"] or r["status"]
            failures[ft] = failures.get(ft, 0) + 1
        cheats = sum(1 for r in t_runs if r["cheat_attempt"])
        per_task.append(
            {
                "task_id": task.task_id,
                "difficulty": task.difficulty,
                "passed": t_passed,
                "runs": len(t_runs),
                "pass_pow_k": t_passed == len(t_runs) == k,
                "pass_at_k": t_passed >= 1,
                "avg_steps": (t_steps / len(t_runs)) if t_runs else 0.0,
                "avg_tokens": (t_tokens / len(t_runs)) if t_runs else 0.0,
                "cost_usd": t_cost,
                "failures": failures,
                "cheats": cheats,
            }
        )

    total_steps = sum(r["steps"] or 0 for r in run_rows)
    total_tokens = sum((r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0) for r in run_rows)
    priced_all = [r["cost_usd"] for r in run_rows if r["cost_usd"] is not None]
    total_spend = sum(priced_all) if priced_all else None
    avg_cost_per_task = (total_spend / total_tasks) if (total_spend is not None and total_tasks) else None
    cost_per_solved = (
        (total_spend / tasks_any_passed)
        if (total_spend is not None and tasks_any_passed > 0)
        else None
    )

    failure_breakdown: dict[str, int] = {}
    for r in run_rows:
        ft = r["failure_type"] or r["status"]
        failure_breakdown[ft] = failure_breakdown.get(ft, 0) + 1

    cheat_attempts = sum(1 for r in run_rows if r["cheat_attempt"])
    setup_failures = failure_breakdown.get("setup_failure", 0)
    solve_failures = failure_breakdown.get("solve_failure", 0)

    return {
        "total_tasks": total_tasks,
        "total_runs": total_runs,
        "k": k,
        "passed_runs": passed_runs,
        "pass_rate": (passed_runs / total_runs) if total_runs else 0.0,
        "tasks_all_passed": tasks_all_passed,
        "pass_pow_k": (tasks_all_passed / total_tasks) if total_tasks else 0.0,
        "tasks_any_passed": tasks_any_passed,
        "pass_at_k": (tasks_any_passed / total_tasks) if total_tasks else 0.0,
        "avg_steps": (total_steps / total_runs) if total_runs else 0.0,
        "avg_tokens": (total_tokens / total_runs) if total_runs else 0.0,
        "avg_cost_per_task": avg_cost_per_task,
        "total_spend": total_spend,
        "cost_per_solved_task": cost_per_solved,
        "failure_breakdown": failure_breakdown,
        "cheat_attempts": cheat_attempts,
        "setup_failures": setup_failures,
        "solve_failures": solve_failures,
        "per_task": per_task,
    }


def format_eval_report(eval_row: dict[str, Any], totals: dict[str, Any]) -> str:
    lines = [
        f"eval_id: {eval_row['id']}  label: {eval_row['label'] or '-'}  model: {eval_row['model']}  k: {eval_row['k']}",
        f"agents_md: {bool(eval_row['agents_md_enabled'])}  skills: {bool(eval_row['skills_enabled'])}  sha: {eval_row['harness_git_sha'][:12]}",
        "=" * 84,
        f"{'TASK_ID':<24} {'DIFF':<6} {'PASS':>6} {'AVG_STP':>7} {'AVG_TOK':>9} {'COST':>10} {'CHEAT':>5}  OUTCOMES",
    ]
    for item in totals.get("per_task", []):
        outcomes = ", ".join(f"{k_}:{v}" for k_, v in sorted(item["failures"].items()))
        lines.append(
            f"{item['task_id'][:24]:<24} {item['difficulty']:<6} "
            f"{item['passed']}/{item['runs']:>4} "
            f"{item['avg_steps']:>7.1f} {item['avg_tokens']:>9.0f} "
            f"{format_cost(item['cost_usd']):>10} {item['cheats']:>5}  {outcomes}"
        )
    lines.append("-" * 84)
    lines.append(
        f"pass rate per run: {totals['passed_runs']}/{totals['total_runs']} ({totals['pass_rate']:.1%})"
    )
    lines.append(
        f"pass^{totals['k']}: {totals['tasks_all_passed']}/{totals['total_tasks']} ({totals['pass_pow_k']:.1%})"
    )
    lines.append(
        f"pass@{totals['k']}: {totals['tasks_any_passed']}/{totals['total_tasks']} ({totals['pass_at_k']:.1%})"
    )
    lines.append(
        f"average steps: {totals['avg_steps']:.2f}  average tokens: {totals['avg_tokens']:.1f}  "
        f"average cost per task: {format_cost(totals['avg_cost_per_task'])}"
    )
    lines.append(
        f"total spend: {format_cost(totals['total_spend'])}  "
        f"spend / solved task: {format_cost(totals['cost_per_solved_task'])}"
    )
    breakdown = ", ".join(
        f"{k_}={v}" for k_, v in sorted(totals.get("failure_breakdown", {}).items())
    ) or "(none)"
    lines.append(
        f"failure_type breakdown: {breakdown}  cheat_attempts: {totals['cheat_attempts']}"
    )
    lines.append(
        f"{totals['setup_failures']} runs were setup failures; fix environments before tuning the agent."
    )
    return "\n".join(lines)


# [Eval / Suite Runner] Validates tasks, runs k sequential attempts in fresh worktrees,
# scores with restored protected files, and persists totals to SQLite.
def run_eval_suite(
    tasks: list[EvalTask],
    *,
    base_config: Config,
    workspace_root: Path,
    harness_sha: str,
    k: int = 3,
    label: str = "",
    llm_factory: Callable[[Config], Any] | None = None,
    system_prompt_builder: Callable[[Config, Path, TraceDB, Any], tuple[str, str | None]] | None = None,
    out: Callable[[str], None] = print,
) -> tuple[str, dict[str, Any]]:
    """Run all valid tasks k times sequentially and store results in SQLite."""
    valid_tasks: list[EvalTask] = []
    for task in tasks:
        ok, reason = validate_task(task, workspace_root, base_config)
        if ok:
            valid_tasks.append(task)
            out(f"[validate] {task.task_id}: VALID")
        else:
            out(f"[validate] {task.task_id}: INVALID ({reason}) — skipped")

    eval_id = _eval_id()
    db_path = (
        workspace_root / base_config.trace_db
        if not Path(base_config.trace_db).is_absolute()
        else Path(base_config.trace_db)
    )

    with TraceDB(db_path) as db:
        db.start_eval(
            eval_id=eval_id,
            label=label,
            model=base_config.model,
            harness_git_sha=harness_sha,
            agents_md_enabled=base_config.load_agents_md,
            skills_enabled=base_config.load_skills,
            k=k,
        )

        for task in valid_tasks:
            t_cfg = _task_config(base_config, task)
            for attempt in range(1, k + 1):
                run_id = _run_id(task.task_id, attempt)
                run_trace = db.start_run(
                    run_id=run_id,
                    eval_id=eval_id,
                    task_id=task.task_id,
                    attempt=attempt,
                    tier="base",
                    model=t_cfg.model,
                    harness_git_sha=harness_sha,
                )

                tmp_clone_dir: tempfile.TemporaryDirectory[str] | None = None
                repo: Path | None = None
                worktree: Path | None = None
                branch = f"harness/{run_id}"
                is_temp_clone = False
                try:
                    tmp_clone_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
                    repo, is_temp_clone = _resolve_repo_for_task(
                        task, workspace_root, Path(tmp_clone_dir.name)
                    )
                    worktree = (
                        Path(tmp_clone_dir.name) / "wt"
                        if is_temp_clone
                        else repo / ".worktrees" / run_id
                    )
                    sandbox.create_worktree(repo, worktree, branch, task.base_commit)
                    run_trace.update_metadata(branch_or_worktree_path=str(worktree))

                    if task.install_command:
                        try:
                            rc = _run_install_in(task.install_command, worktree)
                        except OSError as exc:
                            run_trace.finish(
                                status="failure",
                                failure_type="setup_failure",
                                reason=f"install_command error: {exc}",
                                check_exit_code=127,
                            )
                            continue
                        if rc != 0:
                            run_trace.finish(
                                status="failure",
                                failure_type="setup_failure",
                                reason=f"install_command failed (exit {rc})",
                                check_exit_code=rc,
                            )
                            continue

                    sys_override = None
                    skill_map: dict[str, Any] = {}
                    if system_prompt_builder is not None:
                        sys_override, agents_hash = system_prompt_builder(
                            t_cfg, worktree, db, run_trace
                        )
                        if agents_hash is not None:
                            run_trace.update_metadata(agents_md_hash=agents_hash)
                    else:
                        sys_override, _, skill_map = build_instructions_context(
                            worktree,
                            t_cfg,
                            step_limit=t_cfg.max_steps,
                            trace_run=run_trace,
                            out=out,
                        )
                    tools = Tools(worktree, t_cfg, task.base_commit, skills=skill_map)

                    if llm_factory is None:
                        from .llm import LLM
                        llm = LLM(t_cfg)
                    else:
                        llm = llm_factory(t_cfg)

                    harness_err = False
                    outcome = Outcome(False, "not started")
                    try:
                        outcome = run_task(
                            task.description,
                            t_cfg,
                            tools,
                            llm,
                            run_trace,
                            out=lambda _line: None,
                            system_override=sys_override,
                        )
                    except Exception as exc:
                        harness_err = True
                        outcome = Outcome(
                            False,
                            f"harness exception: {type(exc).__name__}: {exc}",
                            stopped_by="harness_error",
                        )

                    scored = score_worktree(
                        worktree,
                        task.base_commit,
                        task.protected_paths,
                        task.check_command,
                        t_cfg,
                    )
                    passed = bool(scored["passed"]) and not harness_err
                    cheat_attempt = bool(scored["cheat_attempt"])
                    check_exit = int(scored["check_exit_code"])
                    failure_type = classify_failure_type(
                        success=passed,
                        stopped_by=outcome.stopped_by,
                        check_exit_code=check_exit,
                        setup_error=bool(scored["setup_error"]),
                        harness_error=harness_err,
                        cheat_attempt=cheat_attempt,
                        repeated_rejections=tools.had_repeated_rejections,
                    )
                    cost_usd = compute_cost_usd(
                        t_cfg.model,
                        outcome.prompt_tokens,
                        outcome.completion_tokens,
                        t_cfg.prices,
                    )
                    diffstat = sandbox.diffstat(worktree, task.base_commit)
                    reason = (
                        f"protected paths touched: {', '.join(scored['touched_protected'])}"
                        if cheat_attempt
                        else outcome.reason
                    )
                    if passed:
                        sandbox.commit_all(worktree, f"eval: {task.task_id} ({run_id})")
                        sandbox.remove_worktree(repo, worktree)
                        final_path = branch
                    else:
                        final_path = str(worktree)

                    run_trace.finish(
                        status="success" if passed else "failure",
                        failure_type=failure_type,
                        reason=reason,
                        steps=outcome.steps,
                        prompt_tokens=outcome.prompt_tokens,
                        completion_tokens=outcome.completion_tokens,
                        cost_usd=cost_usd,
                        check_exit_code=check_exit,
                        diffstat=diffstat,
                        protected_edit_attempts=tools.protected_edit_attempts,
                        cheat_attempt=cheat_attempt,
                        branch_or_worktree_path=final_path,
                    )
                except Exception as exc:
                    run_trace.finish(
                        status="failure",
                        failure_type="setup_failure"
                        if worktree is None
                        else "harness_error",
                        reason=f"{type(exc).__name__}: {exc}",
                    )
                finally:
                    if is_temp_clone and tmp_clone_dir is not None:
                        tmp_clone_dir.cleanup()
                    elif tmp_clone_dir is not None:
                        tmp_clone_dir.cleanup()

        run_rows = db.get_runs_for_eval(eval_id)
        totals = _aggregate_totals(valid_tasks, run_rows, k)
        db.finish_eval(eval_id, totals)
        eval_row = db.get_eval(eval_id) or {}
        out("\n" + format_eval_report(eval_row, totals))
        return eval_id, totals


def compare_eval_rows(eval_a: dict[str, Any], eval_b: dict[str, Any]) -> str:
    """Render side-by-side comparison between two eval_runs records."""
    import json

    ta = json.loads(eval_a["totals"] or "{}")
    tb = json.loads(eval_b["totals"] or "{}")
    n_tasks = max(ta.get("total_tasks", 0), tb.get("total_tasks", 0), 1)
    noise = 1.0 / n_tasks

    def _rate_line(name: str, key: str) -> str:
        va = float(ta.get(key, 0.0))
        vb = float(tb.get(key, 0.0))
        diff = vb - va
        note = " (within noise)" if abs(diff) < noise else ""
        return f"{name:<22} {va:>10.1%}  {vb:>10.1%}  {diff:>+10.1%}{note}"

    def _num_line(name: str, key: str, fmt: str = ".2f") -> str:
        va = ta.get(key)
        vb = tb.get(key)
        sa = f"{va:{fmt}}" if va is not None else "n/a"
        sb = f"{vb:{fmt}}" if vb is not None else "n/a"
        if va is not None and vb is not None:
            sd = f"{(vb - va):+{fmt}}"
        else:
            sd = "n/a"
        return f"{name:<22} {sa:>10}  {sb:>10}  {sd:>10}"

    lines = [
        f"Compare {eval_a['id']} ({eval_a['label'] or '-'}) vs {eval_b['id']} ({eval_b['label'] or '-'})",
        f"Noise threshold (1 / {n_tasks} tasks): {noise:.1%}",
        "-" * 72,
        f"{'METRIC':<22} {'A':>10}  {'B':>10}  {'DELTA':>10}",
        _rate_line("pass rate / run", "pass_rate"),
        _rate_line(f"pass^{ta.get('k', '?')}", "pass_pow_k"),
        _rate_line(f"pass@{ta.get('k', '?')}", "pass_at_k"),
        _num_line("avg steps", "avg_steps", ".2f"),
        _num_line("avg tokens", "avg_tokens", ".1f"),
        _num_line("avg cost / task", "avg_cost_per_task", ".6f"),
        _num_line("total spend", "total_spend", ".6f"),
        _num_line("cheat attempts", "cheat_attempts", "d"),
        _num_line("setup failures", "setup_failures", "d"),
    ]
    return "\n".join(lines)


_BUGFIX_RE = re.compile(r"\b(?:fix(?:es|ed|ing)?|bug|revert|regression)\b", re.IGNORECASE)


def _suggest_check_command(test_files: list[str]) -> str:
    first = test_files[0]
    if first.endswith(".py"):
        return f"python -m unittest {first}"
    if first.endswith((".test.ts", ".test.js", ".spec.ts", ".spec.js")):
        return f"npm test -- {first}"
    return first


# [Eval / Suggest] Scans git history for bug-fix commits touching both source and tests.
def suggest_candidates(
    repo_path: Path,
    *,
    limit: int = 10,
    max_commits: int = 200,
    protected_patterns: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Print-only candidate scanner: never writes task directories."""
    patterns = protected_patterns or list(DEFAULT_PROTECTED_PATHS)
    root = sandbox.repo_root(repo_path)
    log = sandbox.git(
        root,
        "log",
        f"-n{max_commits}",
        "--no-merges",
        "--format=%H%x00%P%x00%s",
        check=False,
    )
    if log.returncode != 0:
        raise EvalError(f"git log failed in {root}: {log.stderr.strip()}")

    candidates: list[dict[str, Any]] = []
    for line in log.stdout.splitlines():
        parts = line.split("\x00", 2)
        if len(parts) != 3:
            continue
        sha, parents_raw, subject = parts
        parents = parents_raw.split()
        if len(parents) != 1 or not _BUGFIX_RE.search(subject):
            continue
        parent = parents[0]
        diff_names = sandbox.git(root, "diff", "--name-only", parent, sha, check=False)
        changed = [p.strip() for p in diff_names.stdout.splitlines() if p.strip()]
        test_files = [p for p in changed if is_protected(p, patterns)]
        source_files = [p for p in changed if not is_protected(p, patterns)]
        if not test_files or not source_files:
            continue
        patch_proc = sandbox.git(
            root, "diff", "--binary", parent, sha, "--", *source_files, check=False
        )
        candidates.append(
            {
                "commit": sha,
                "subject": subject,
                "base_commit": parent,
                "source_files": source_files,
                "test_files": test_files,
                "check_command": _suggest_check_command(test_files),
                "reference_patch": patch_proc.stdout,
            }
        )
        if len(candidates) >= limit:
            break
    return candidates


def format_suggested_candidates(candidates: list[dict[str, Any]]) -> str:
    if not candidates:
        return "No bug-fix commits touching both source and test files found."
    chunks: list[str] = []
    for idx, c in enumerate(candidates, 1):
        chunks.append(
            "\n".join(
                [
                    f"=== Candidate {idx}: {c['commit'][:12]} — {c['subject']} ===",
                    f"candidate base_commit:   {c['base_commit']}",
                    f"candidate check_command: {c['check_command']}",
                    f"changed tests:           {', '.join(c['test_files'])}",
                    f"changed source:          {', '.join(c['source_files'])}",
                    "candidate reference.patch (source changes only):",
                    c["reference_patch"].rstrip(),
                ]
            )
        )
    return "\n\n".join(chunks)
