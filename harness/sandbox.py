"""Git worktree lifecycle: create, inspect, commit, patch, remove."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

_GIT_ENV = {
    **os.environ,
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_ASKPASS": "echo",
    "GCM_INTERACTIVE": "never",
}


def git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_GIT_ENV,
    )
    if check and proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"git {' '.join(args)} failed ({proc.returncode}): {detail}")
    return proc


def repo_root(start: Path | None = None) -> Path:
    proc = git(start or Path.cwd(), "rev-parse", "--show-toplevel", check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"not inside a git repository: {proc.stderr.strip()}")
    return Path(proc.stdout.strip()).resolve()


def head_commit(root: Path) -> str:
    return git(root, "rev-parse", "HEAD").stdout.strip()


def status_porcelain(root: Path) -> str:
    return git(root, "status", "--porcelain", check=False).stdout


# [Sandboxing / Diff Inspection] Lists all tracked and untracked changes relative to rev.
def changed_paths(root: Path, rev: str) -> list[str]:
    """Tracked changes vs rev plus untracked files (git itself excluded)."""
    names: list[str] = []
    diff = git(root, "diff", "--name-only", rev, check=False)
    names.extend(line.strip() for line in diff.stdout.splitlines() if line.strip())
    untracked = git(root, "ls-files", "--others", "--exclude-standard", check=False)
    names.extend(line.strip() for line in untracked.stdout.splitlines() if line.strip())
    return sorted(set(names))


def diffstat(root: Path, rev: str) -> str:
    return git(root, "diff", "--stat", rev, check=False).stdout.strip()


# [Sandboxing / Git Worktree] Isolates each task in .worktrees/<task-id> on a new branch
# from HEAD so the main checkout remains untouched.
def create_worktree(repo: Path, path: Path, branch: str, base: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    git(repo, "worktree", "add", "-b", branch, str(path), base)


# [Sandboxing / Cleanup] Removes the temporary task worktree directory after success.
def remove_worktree(repo: Path, path: Path) -> None:
    git(repo, "worktree", "remove", "--force", str(path), check=False)
    git(repo, "worktree", "prune", check=False)
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


# [Sandboxing / Commit] Stages and commits all worktree changes to the task branch on success.
def commit_all(root: Path, message: str) -> str | None:
    """Stage everything and commit; returns the new commit sha or None."""
    git(root, "add", "-A")
    if not status_porcelain(root).strip():
        return None
    git(
        root,
        "-c",
        "user.name=harness",
        "-c",
        "user.email=harness@localhost",
        "commit",
        "-m",
        message,
    )
    return git(root, "rev-parse", "HEAD").stdout.strip()


def patch_text(root: Path, base: str, head: str) -> str:
    return git(root, "diff", "--binary", base, head, check=False).stdout


def diffstat_between(root: Path, base: str, head: str) -> str:
    return git(root, "diff", "--stat", base, head, check=False).stdout.strip()
