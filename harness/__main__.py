"""CLI entry point: python -m harness "task description"."""

from __future__ import annotations

import argparse
import os
import secrets
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from . import netpolicy, sandbox
from .config import Config, ConfigError, load_config
from .llm import LLM
from .loop import Outcome, run_task
from .tools import Tools
from .transcript import Transcript


def _task_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(2)}"


# [Lifecycle / Pre-Loop] Runs optional dependency installation in the main checkout with
# network enabled before starting the isolated agent loop.
def _run_install(command: str, repo: Path) -> int:
    """Dependency install: separate step, before the loop, network allowed."""
    bash = shutil.which("bash")
    if bash:
        argv: list[str] = [bash, "-c", command]
    else:
        argv = [command]
    print(f"[install] {command}")
    proc = subprocess.run(
        argv,
        cwd=str(repo),
        env=os.environ.copy(),
        shell=not bash and os.name == "nt",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = (proc.stdout or "") + (proc.stderr or "")
    if output.strip():
        print("\n".join(output.strip().splitlines()[-20:]))
    print(f"[install] exit {proc.returncode}")
    return proc.returncode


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
    transcript_path: Path,
    last_verify: dict | None,
) -> int:
    check_code = str(last_verify["exit_code"]) if last_verify else "not run"

    print("\n" + "=" * 72)
    print(f"result: {'SUCCESS' if outcome.success else 'FAILURE'} ({outcome.reason})")
    print(f"steps:  {outcome.steps}, tokens: {outcome.tokens}"
          + (" (estimated from characters; provider omitted usage)" if outcome.usage_estimated else ""))
    print(f"check exit code: {check_code}")
    print(f"transcript: {transcript_path}")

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
        return 0

    diffstat = sandbox.diffstat(worktree, base)
    print(f"worktree kept for inspection: {worktree}")
    print(f"branch: {branch}")
    print("diffstat:")
    print(diffstat or "  (no changes)")
    return 1


# [CLI Entry Point] Wires config, worktree sandbox, tools, LLM client, transcript, and agent loop.
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m harness",
        description="Run one coding task with a single-pass agent loop.",
    )
    parser.add_argument("task", nargs="+", help="task description")
    parser.add_argument("--config", default=None, help="path to config.toml")
    args = parser.parse_args(argv)
    task = " ".join(args.task).strip()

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

    if not sandbox.status_porcelain(repo).strip():
        pass
    else:
        print(
            "warning: the main checkout has uncommitted changes; the worktree is "
            "created from HEAD and will not include them. Commit the broken state first."
        )

    try:
        base = sandbox.head_commit(repo)
    except RuntimeError as exc:
        print(f"error: {exc}. Make an initial commit first.", file=sys.stderr)
        return 2

    if config.install_command:
        if _run_install(config.install_command, repo) != 0:
            print("install command failed; not starting the agent loop", file=sys.stderr)
            return 2

    task_id = _task_id()
    runs_dir = repo / "runs"
    runs_dir.mkdir(exist_ok=True)
    worktree = repo / ".worktrees" / task_id
    branch = f"harness/{task_id}"

    try:
        sandbox.create_worktree(repo, worktree, branch, base)
    except RuntimeError as exc:
        print(f"error: could not create worktree: {exc}", file=sys.stderr)
        return 2

    transcript_path = runs_dir / f"{task_id}.jsonl"
    _print_header(config, repo, base, worktree, branch)

    tools = Tools(worktree, config, base)
    outcome = Outcome(False, "not started")

    with Transcript(transcript_path) as transcript:
        transcript.event("task", task=task, task_id=task_id, base=base, branch=branch)
        try:
            outcome = run_task(task, config, tools, LLM(config), transcript)
        except KeyboardInterrupt:
            outcome = Outcome(False, "interrupted")
        transcript.event(
            "finish",
            success=outcome.success,
            reason=outcome.reason,
            steps=outcome.steps,
            tokens=outcome.tokens,
        )

    return _finish(
        outcome,
        config,
        repo,
        worktree,
        branch,
        base,
        task_id,
        runs_dir,
        transcript_path,
        tools.last_verify,
    )


if __name__ == "__main__":
    raise SystemExit(main())
