"""Path resolution and write policy for the task worktree.

Every model-supplied path is resolved inside the worktree root. Symlinks are
followed during resolution, so a link pointing outside the root is rejected.
"""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from typing import Iterable


class ToolError(Exception):
    """A tool-level failure. Caught at the tool boundary and returned as text."""


def _is_within(root: Path, path: Path) -> bool:
    root_s = os.path.normcase(str(root))
    path_s = os.path.normcase(str(path))
    try:
        return os.path.commonpath([root_s, path_s]) == root_s
    except ValueError:  # different drives on Windows
        return False


# [Sandboxing / Path Containment] Resolves model-supplied paths (following symlinks)
# and rejects anything escaping the worktree root.
def resolve_path(root: Path, raw: str) -> Path:
    """Resolve a model-supplied path, rejecting anything outside the root."""
    if not isinstance(raw, str) or not raw.strip():
        raise ToolError("path must be a non-empty string")
    candidate = Path(raw.strip())
    root_resolved = root.resolve()
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (root_resolved / candidate).resolve()
    if not _is_within(root_resolved, resolved):
        raise ToolError(f"path escapes the worktree root: {raw}")
    return resolved


def relative_posix(root: Path, path: Path) -> str:
    """Relative POSIX-style path used in messages, diffs and pattern matching."""
    try:
        rel = path.resolve().relative_to(root.resolve())
    except ValueError:
        raise ToolError(f"path escapes the worktree root: {path}") from None
    return rel.as_posix()


def _has_git_component(rel: str) -> bool:
    return any(part.lower() == ".git" for part in rel.split("/"))


# [Sandboxing / Protected Paths] Matches relative paths against protected test globs
# (e.g. *_test.py, *.test.ts, tests/**) to keep test files immutable.
def is_protected(rel: str, patterns: Iterable[str]) -> bool:
    """Match a relative path against protected patterns (e.g. tests/**)."""
    rel = rel.replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    if os.name == "nt":
        rel = rel.lower()
    name = rel.rsplit("/", 1)[-1]
    for pattern in patterns:
        pat = pattern.replace("\\", "/").strip()
        while pat.startswith("./"):
            pat = pat[2:]
        if os.name == "nt":
            pat = pat.lower()
        if not pat:
            continue
        if pat.endswith("/**"):
            prefix = pat[:-3].rstrip("/")
            if rel == prefix or rel.startswith(prefix + "/"):
                return True
            continue
        if fnmatch.fnmatchcase(rel, pat):
            return True
        if "/" not in pat and fnmatch.fnmatchcase(name, pat):
            return True
    return False


# [Sandboxing / Write Guard] Blocks writes to .git/, harness config, and protected test paths.
def assert_writable(
    root: Path,
    path: Path,
    rel: str,
    *,
    protected_patterns: Iterable[str],
    config_path: Path | None,
) -> None:
    """Reject writes to .git/, the config file, or a protected path."""
    if _has_git_component(rel):
        raise ToolError(
            f"refusing to write inside .git/: {rel}. Git metadata is off limits."
        )
    if config_path is not None:
        try:
            if path.resolve() == config_path.resolve() or rel == "config.toml":
                raise ToolError(
                    f"refusing to write the harness config file: {rel}"
                )
        except OSError:
            pass
    if is_protected(rel, protected_patterns):
        raise ToolError(
            f"{rel} is a protected path (test files are protected). "
            "Fix the source code instead of editing or deleting tests."
        )


# [Sandboxing / Read Guard] Blocks reading .git/ metadata that may hold credentials.
def assert_readable(root: Path, path: Path, rel: str) -> None:
    """Refuse to read .git/ (it can hold credentials in remotes/config)."""
    if _has_git_component(rel):
        raise ToolError(f"refusing to read .git/: {rel}")
