"""CLI entry point: python -m harness "task description"."""

from __future__ import annotations

import argparse
import secrets
import sys
from datetime import datetime
from pathlib import Path

from . import evals, netpolicy, sandbox
from .config import Config, ConfigError, load_config
from .instructions import build_instructions_context, discover_skills
from .loop import Outcome, build_resume_state, run_task
from .tools import Tools
from .trace import (
    TraceDB,
    TraceRun,
    classify_failure_type,
    compute_cost_usd,
    format_cost,
    handle_trace_cli,
)


def _harness_git_sha() -> str:
    pkg_root = Path(__file__).resolve().parents[1]
    proc = sandbox.git(pkg_root, "rev-parse", "HEAD", check=False)
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _task_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(2)}"


# [Lifecycle / Pre-Loop] Runs optional dependency installation in the main checkout with
# network enabled before starting the isolated agent loop.
def _run_install(command: str, repo: Path) -> int:
    """Dependency install: separate step, before the loop, network allowed."""
    print(f"[install] {command}")
    exit_code, output = sandbox.run_install_command(command, repo)
    if output.strip():
        print("\n".join(output.strip().splitlines()[-20:]))
    print(f"[install] exit {exit_code}")
    return exit_code


def _print_header(config: Config, repo: Path, base: str, worktree: Path, branch: str) -> None:
    print("=" * 72)
    print("harness task")
    print(f"  repo:      {repo}")
    print(f"  worktree:  {worktree}")
    print(f"  branch:    {branch}")
    print(f"  base:      {base[:12]}")
    print(f"  model:     {config.model} @ {config.base_url}")
    print(f"  check:     {config.check_command}")
    print(f"  protected: {', '.join(config.protected_paths)}")
    print(f"  network:   {netpolicy.command_note(config.allow_network)}")
    print(f"  limits:    {config.max_steps} steps, {config.token_budget} tokens")
    print("=" * 72)


# [Lifecycle / Post-Loop] Commits changes, writes runs/<task-id>.patch, and removes the
# worktree on success, or preserves the worktree for inspection on failure.
def _finish(
    outcome: Outcome,
    config: Config,
    repo: Path,
    worktree: Path,
    branch: str,
    base: str,
    task_id: str,
    runs_dir: Path,
    trace_db_path: str,
    last_verify: dict | None,
    failure_type: str,
    cost_usd: float | None,
) -> tuple[int, str, str]:
    check_code = str(last_verify["exit_code"]) if last_verify else "not run"

    print("\n" + "=" * 72)
    print(f"result: {'SUCCESS' if outcome.success else 'FAILURE'} ({failure_type}: {outcome.reason})")
    cost_str = format_cost(cost_usd) if cost_usd is not None else "tokens only (no price)"
    print(
        f"steps:  {outcome.steps}, tokens: {outcome.tokens} "
        f"(prompt={outcome.prompt_tokens}, completion={outcome.completion_tokens}, cost={cost_str})"
        + (" (estimated from characters; provider omitted usage)" if outcome.usage_estimated else "")
    )
    print(f"check exit code: {check_code}")
    print(f"trace:  python -m harness trace {task_id}  (db: {trace_db_path})")

    if outcome.success:
        commit = sandbox.commit_all(worktree, f"harness: {task_id}\n\n{outcome.summary}")
        head = commit or base
        diffstat = sandbox.diffstat_between(worktree, base, head)
        patch = sandbox.patch_text(worktree, base, head)
        if patch.strip():
            patch_path = runs_dir / f"{task_id}.patch"
            patch_path.write_text(patch, encoding="utf-8", newline="\n")
            print(f"patch:  {patch_path}")
        else:
            print("patch:  (no changes)")
        print(f"branch: {branch}")
        print("diffstat:")
        print(diffstat or "  (no changes)")
        sandbox.remove_worktree(repo, worktree)
        print("worktree removed")
        if outcome.summary:
            print(f"summary: {outcome.summary}")
        return 0, diffstat, branch

    diffstat = sandbox.diffstat(worktree, base)
    print(f"worktree kept for inspection: {worktree}")
    print(f"branch: {branch}")
    print("diffstat:")
    print(diffstat or "  (no changes)")
    return 1, diffstat, str(worktree)


def _run_trace_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m harness trace")
    parser.add_argument("run_id", nargs="?", default=None)
    parser.add_argument("--failed", action="store_true", help="list failed runs")
    parser.add_argument("--limit", type=int, default=20, help="max failed runs to list")
    parser.add_argument("--full", action="store_true", help="show untruncated outputs")
    parser.add_argument("--jsonl", action="store_true", help="export run as JSONL")
    parser.add_argument("--config", default=None, help="path to config.toml")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, require_api_key=False)
    except ConfigError as exc:
        if args.config is None:
            config = Config(base_url="", model="", api_key="")
        else:
            print(f"config error: {exc}", file=sys.stderr)
            return 2
    return handle_trace_cli(args, config)


def _load_eval_config(config_path: str | None, *, require_api_key: bool) -> Config:
    try:
        return load_config(config_path, require_api_key=require_api_key)
    except ConfigError as exc:
        if not require_api_key and config_path is None:
            return Config(base_url="", model="", api_key="", check_command="exit 1")
        raise


def _run_eval_command(argv: list[str]) -> int:
    if argv and argv[0] == "new":
        p = argparse.ArgumentParser(prog="python -m harness eval new")
        p.add_argument("task_id")
        p.add_argument("--repo", required=True)
        p.add_argument("--base-commit", required=True)
        args = p.parse_args(argv[1:])
        try:
            created = evals.scaffold_task(
                evals.DEFAULT_EVALS_DIR, args.task_id, args.repo, args.base_commit
            )
        except evals.EvalError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"created {created}")
        return 0

    if argv and argv[0] == "validate":
        p = argparse.ArgumentParser(prog="python -m harness eval validate")
        p.add_argument("--only", default=None)
        p.add_argument("--tag", default=None)
        p.add_argument("--config", default=None)
        args = p.parse_args(argv[1:])
        try:
            config = _load_eval_config(args.config, require_api_key=False)
        except ConfigError as exc:
            print(f"config error: {exc}", file=sys.stderr)
            return 2
        only = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None
        tasks = evals.discover_tasks(evals.DEFAULT_EVALS_DIR, only=only, tag=args.tag)
        if not tasks:
            print("no eval tasks found.")
            return 2
        all_ok = True
        workspace = Path.cwd()
        for task in tasks:
            ok, reason = evals.validate_task(task, workspace, config)
            print(f"{task.task_id}: {'VALID' if ok else 'INVALID'} ({reason})")
            if not ok:
                all_ok = False
        return 0 if all_ok else 1

    if argv and argv[0] == "report":
        p = argparse.ArgumentParser(prog="python -m harness eval report")
        p.add_argument("eval_id")
        p.add_argument("--config", default=None)
        args = p.parse_args(argv[1:])
        try:
            config = _load_eval_config(args.config, require_api_key=False)
        except ConfigError as exc:
            print(f"config error: {exc}", file=sys.stderr)
            return 2
        import json as _json
        with TraceDB(config.trace_db) as db:
            row = db.get_eval(args.eval_id)
            if row is None:
                print(f"error: eval not found: {args.eval_id}", file=sys.stderr)
                return 2
            totals = _json.loads(row["totals"] or "{}")
            print(evals.format_eval_report(row, totals))
        return 0

    if argv and argv[0] == "suggest":
        p = argparse.ArgumentParser(prog="python -m harness eval suggest")
        p.add_argument("--repo", required=True, help="path to git repository to scan")
        p.add_argument("--limit", type=int, default=10, help="max candidates to print")
        args = p.parse_args(argv[1:])
        try:
            candidates = evals.suggest_candidates(Path(args.repo), limit=args.limit)
        except (evals.EvalError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(evals.format_suggested_candidates(candidates))
        return 0

    p = argparse.ArgumentParser(prog="python -m harness eval")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--only", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--label", default="")
    p.add_argument("--no-agents-md", action="store_true")
    p.add_argument("--no-skills", action="store_true")
    p.add_argument("--compare", nargs=2, metavar=("EVAL_A", "EVAL_B"), default=None)
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)

    if args.compare:
        try:
            config = _load_eval_config(args.config, require_api_key=False)
        except ConfigError as exc:
            print(f"config error: {exc}", file=sys.stderr)
            return 2
        with TraceDB(config.trace_db) as db:
            a = db.get_eval(args.compare[0])
            b = db.get_eval(args.compare[1])
            if a is None or b is None:
                missing = args.compare[0] if a is None else args.compare[1]
                print(f"error: eval not found: {missing}", file=sys.stderr)
                return 2
            print(evals.compare_eval_rows(a, b))
        return 0

    try:
        config = load_config(args.config, require_api_key=True)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.no_agents_md:
        config.load_agents_md = False
    if args.no_skills:
        config.load_skills = False

    only = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None
    tasks = evals.discover_tasks(evals.DEFAULT_EVALS_DIR, only=only, tag=args.tag)
    if not tasks:
        print("no eval tasks found.", file=sys.stderr)
        return 2

    evals.run_eval_suite(
        tasks,
        base_config=config,
        workspace_root=Path.cwd(),
        harness_sha=_harness_git_sha(),
        k=args.k,
        label=args.label,
    )
    return 0


def _execute_and_finish(
    *,
    task: str,
    config: Config,
    repo: Path,
    tools: Tools,
    trace_run: TraceRun,
    worktree: Path,
    branch: str,
    base: str,
    run_id: str,
    runs_dir: Path,
    trace_db_path: str,
    system_override: str | None = None,
    resume_state: dict | None = None,
) -> int:
    """Run the agent loop, classify the outcome, finish worktree and trace."""
    outcome = Outcome(False, "not started")
    harness_err = False
    try:
        from .llm import LLM

        outcome = run_task(
            task,
            config,
            tools,
            LLM(config),
            trace_run,
            system_override=system_override,
            resume_state=resume_state,
        )
    except KeyboardInterrupt:
        outcome = Outcome(False, "interrupted", stopped_by="interrupted")
        harness_err = True
    except Exception as exc:
        outcome = Outcome(
            False,
            f"harness exception: {type(exc).__name__}: {exc}",
            stopped_by="harness_error",
        )
        harness_err = True

    check_exit = tools.last_verify["exit_code"] if tools.last_verify else None
    cheat_attempt = bool(tools.protected_violations())
    failure_type = classify_failure_type(
        success=outcome.success,
        stopped_by=outcome.stopped_by,
        check_exit_code=check_exit,
        harness_error=harness_err,
        cheat_attempt=cheat_attempt,
        repeated_rejections=tools.had_repeated_rejections,
    )
    cost_usd = compute_cost_usd(
        config.model, outcome.prompt_tokens, outcome.completion_tokens, config.prices
    )
    rc, diffstat, final_path = _finish(
        outcome,
        config,
        repo=repo,
        worktree=worktree,
        branch=branch,
        base=base,
        task_id=run_id,
        runs_dir=runs_dir,
        trace_db_path=trace_db_path,
        last_verify=tools.last_verify,
        failure_type=failure_type,
        cost_usd=cost_usd,
    )
    trace_run.finish(
        status="success" if outcome.success else "failure",
        failure_type=failure_type,
        reason=outcome.reason,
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
    return rc


def _run_remote_command(argv: list[str]) -> int:
    """Run one task inside an InstaBox VM, controlled from this machine."""
    parser = argparse.ArgumentParser(prog="python -m harness remote")
    parser.add_argument("prompt", nargs="+", help="task description for the agent")
    parser.add_argument("--config", default=None, help="path to local config.toml")
    parser.add_argument("--machine", default="harness-box", help="InstaBox machine name or id")
    parser.add_argument("--repo-url", default="", help="git URL to clone inside the VM")
    parser.add_argument("--ref", default="", help="branch/tag/commit to check out after clone")
    parser.add_argument("--repo-dir", default="", help="existing repo path inside the VM")
    parser.add_argument(
        "--harness-dir", default="/data/home/APPLIED-AI", help="harness checkout path inside the VM"
    )
    parser.add_argument("--timeout", type=int, default=600, help="VM exec timeout seconds (max 600)")
    parser.add_argument("--upload-config", action="store_true", help="upload local config.toml to workspace")
    parser.add_argument("--keep-running", action="store_true", help="do not pause the machine afterwards")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    repo_dir = args.repo_dir or args.harness_dir
    config_text = ""
    if (args.repo_url or args.upload_config) and config.config_path is not None:
        config_text = config.config_path.read_text(encoding="utf-8")
    from .remote import RemoteError, run_remote

    try:
        return run_remote(
            prompt=" ".join(args.prompt),
            config=config,
            config_text=config_text,
            machine_name=args.machine,
            harness_dir=args.harness_dir,
            repo_url=args.repo_url,
            ref=args.ref,
            repo_dir=repo_dir,
            upload_config=args.upload_config,
            timeout=args.timeout,
            keep_running=args.keep_running,
        )
    except RemoteError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _run_resume_command(argv: list[str]) -> int:
    """Continue an interrupted run from its trace steps in the same worktree."""
    parser = argparse.ArgumentParser(prog="python -m harness resume")
    parser.add_argument("run_id", help="run id from a previous harness run")
    parser.add_argument("--config", default=None, help="path to config.toml")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    try:
        repo = sandbox.repo_root()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    runs_dir = repo / "runs"
    runs_dir.mkdir(exist_ok=True)
    if Path(config.trace_db).is_absolute():
        trace_db_path = str(Path(config.trace_db))
    else:
        trace_db_path = str(repo / config.trace_db)

    with TraceDB(trace_db_path) as db:
        row = db.get_run(args.run_id)
        if row is None:
            print(f"error: run not found: {args.run_id}", file=sys.stderr)
            return 2
        if row["status"] == "success":
            print(f"error: run {args.run_id} already finished successfully", file=sys.stderr)
            return 2
        worktree = Path(row["branch_or_worktree_path"] or "")
        if not worktree.is_dir():
            print(
                f"error: worktree for run {args.run_id} is gone: {worktree}",
                file=sys.stderr,
            )
            return 2
        steps = db.get_steps(args.run_id)
        state = build_resume_state(steps)
        messages = state["messages"]
        if not messages or messages[0].get("role") != "system":
            print(f"error: cannot rebuild conversation for run {args.run_id}", file=sys.stderr)
            return 2
        try:
            base = sandbox.head_commit(worktree)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        branch = f"harness/{args.run_id}"
        skill_map = {}
        if config.load_skills:
            skill_map = {s.name: s for s in discover_skills(worktree)}
        tools = Tools(worktree, config, base, skills=skill_map)
        tools.dirty = bool(sandbox.changed_paths(worktree, base))
        tools.protected_edit_attempts = int(state["protected_edit_attempts"])
        tools.consecutive_rejections = int(state["consecutive_rejections"])
        tools.had_repeated_rejections = bool(state["had_repeated_rejections"])
        tools.tool_calls = sum(1 for s in steps if s.get("kind") == "tool")
        trace_run = TraceRun(db, args.run_id)
        trace_run.sync_step_counter()
        trace_run.update_metadata(status="running")
        _print_header(config, repo, base, worktree, branch)
        print(f"resuming run {args.run_id} from step {state['steps']}")
        return _execute_and_finish(
            task="",
            config=config,
            repo=repo,
            tools=tools,
            trace_run=trace_run,
            worktree=worktree,
            branch=branch,
            base=base,
            run_id=args.run_id,
            runs_dir=runs_dir,
            trace_db_path=trace_db_path,
            resume_state=state,
        )


# [CLI Entry Point] Wires config, worktree sandbox, tools, LLM client, transcript, and agent loop.
def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "trace":
        return _run_trace_command(raw_argv[1:])
    if raw_argv and raw_argv[0] == "eval":
        return _run_eval_command(raw_argv[1:])
    if raw_argv and raw_argv[0] == "resume":
        return _run_resume_command(raw_argv[1:])
    if raw_argv and raw_argv[0] == "remote":
        return _run_remote_command(raw_argv[1:])

    parser = argparse.ArgumentParser(
        prog="python -m harness",
        description="Run one coding task with a single-pass agent loop.",
    )
    parser.add_argument("task", nargs="+", help="task description")
    parser.add_argument("--config", default=None, help="path to config.toml")
    parser.add_argument("--no-agents-md", action="store_true", help="disable AGENTS.md loader")
    parser.add_argument("--no-skills", action="store_true", help="disable SKILL.md loader")
    args = parser.parse_args(raw_argv)
    task = " ".join(args.task).strip()

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.no_agents_md:
        config.load_agents_md = False
    if args.no_skills:
        config.load_skills = False

    try:
        repo = sandbox.repo_root()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if sandbox.status_porcelain(repo).strip():
        print(
            "warning: the main checkout has uncommitted changes; the worktree is "
            "created from HEAD and will not include them. Commit the broken state first."
        )

    try:
        base = sandbox.head_commit(repo)
    except RuntimeError as exc:
        print(f"error: {exc}. Make an initial commit first.", file=sys.stderr)
        return 2

    task_id = _task_id()
    runs_dir = repo / "runs"
    runs_dir.mkdir(exist_ok=True)
    if Path(config.trace_db).is_absolute():
        trace_db_path = str(Path(config.trace_db))
    else:
        trace_db_path = str(repo / config.trace_db)
    harness_sha = _harness_git_sha()

    with TraceDB(trace_db_path) as trace_db:
        trace_run = trace_db.start_run(
            run_id=task_id,
            task_id=task_id,
            model=config.model,
            harness_git_sha=harness_sha,
        )

        if config.install_command:
            install_rc = _run_install(config.install_command, repo)
            if install_rc != 0:
                trace_run.finish(
                    status="failure",
                    failure_type="setup_failure",
                    reason=f"install command failed (exit {install_rc})",
                    check_exit_code=install_rc,
                )
                print("install command failed; not starting the agent loop", file=sys.stderr)
                return 2

        worktree = repo / ".worktrees" / task_id
        branch = f"harness/{task_id}"
        try:
            sandbox.create_worktree(repo, worktree, branch, base)
        except RuntimeError as exc:
            trace_run.finish(
                status="failure",
                failure_type="setup_failure",
                reason=f"could not create worktree: {exc}",
            )
            print(f"error: could not create worktree: {exc}", file=sys.stderr)
            return 2

        trace_run.update_metadata(branch_or_worktree_path=str(worktree))
        _print_header(config, repo, base, worktree, branch)

        sys_prompt, _, skill_map = build_instructions_context(
            worktree,
            config,
            step_limit=config.max_steps,
            trace_run=trace_run,
        )
        tools = Tools(worktree, config, base, skills=skill_map)
        return _execute_and_finish(
            task=task,
            config=config,
            repo=repo,
            tools=tools,
            trace_run=trace_run,
            worktree=worktree,
            branch=branch,
            base=base,
            run_id=task_id,
            runs_dir=runs_dir,
            trace_db_path=trace_db_path,
            system_override=sys_prompt,
        )


if __name__ == "__main__":
    raise SystemExit(main())
