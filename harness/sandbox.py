"""Git worktree lifecycle: create, inspect, commit, patch, remove."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

from .paths import is_protected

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


def _is_bytecode_cache(rel: str) -> bool:
    """True for Python bytecode artifacts (__pycache__ dirs, .pyc/.pyo files).

    These are generated caches, never source changes. Counting them as
    protected-path changes makes verify/done fail in repos without a
    __pycache__ gitignore rule, because every test run recreates them.
    """
    parts = rel.replace("\\", "/").split("/")
    if "__pycache__" in parts:
        return True
    return rel.endswith((".pyc", ".pyo"))


# [Sandboxing / Diff Inspection] Lists all tracked and untracked changes relative to rev.
def changed_paths(root: Path, rev: str) -> list[str]:
    """Tracked changes vs rev plus untracked files (git itself excluded)."""
    names: list[str] = []
    diff = git(root, "diff", "--name-only", rev, check=False)
    names.extend(line.strip() for line in diff.stdout.splitlines() if line.strip())
    staged = git(root, "diff", "--cached", "--name-only", rev, check=False)
    names.extend(line.strip() for line in staged.stdout.splitlines() if line.strip())
    untracked = git(root, "ls-files", "--others", "--exclude-standard", check=False)
    names.extend(line.strip() for line in untracked.stdout.splitlines() if line.strip())
    return sorted(p for p in set(names) if not _is_bytecode_cache(p))


def clone_repo(url_or_path: str, dest: Path) -> None:
    """Clone a repository URL or path into dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "clone", "--quiet", url_or_path, str(dest)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_GIT_ENV,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"git clone failed ({proc.returncode}): {detail}")


def apply_patch(root: Path, patch_path: Path) -> None:
    """Apply a patch file cleanly inside root."""
    git(root, "apply", "--whitespace=nowarn", str(patch_path.resolve()))


def run_install_command(command: str, cwd: Path) -> tuple[int, str]:
    """Run an install command and return (exit_code, combined_output).

    Shared by the single-task CLI and the eval runner so both run the
    install step the same way. The caller decides what to print.
    """
    bash = shutil.which("bash")
    if bash:
        argv = [bash, "-c", command]
        use_shell = False
    else:
        argv = [command]
        use_shell = os.name == "nt"
    proc = subprocess.run(
        argv,
        cwd=str(cwd),
        shell=use_shell,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, output


# [Sandboxing / Eval Hardening] Restores protected files from base_commit and deletes
# untracked protected files so bash tampering cannot affect final eval scoring.
def restore_protected_paths(
    root: Path, base: str, protected_patterns: Iterable[str]
) -> list[str]:
    """Record touched protected paths, restore tracked ones from base, delete untracked ones."""
    patterns = list(protected_patterns)
    changed = changed_paths(root, base)
    touched = [p for p in changed if is_protected(p, patterns)]
    for rel in touched:
        git(root, "reset", "-q", "HEAD", "--", rel, check=False)
        exists_in_base = git(root, "cat-file", "-e", f"{base}:{rel}", check=False).returncode == 0
        if exists_in_base:
            target = root / rel
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target, ignore_errors=True)
            git(root, "checkout", "-f", base, "--", rel, check=False)
        else:
            target = root / rel
            if target.is_file() or target.is_symlink():
                target.unlink(missing_ok=True)
            elif target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
    return touched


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
