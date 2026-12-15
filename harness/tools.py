"""The model-facing tools.

Every tool returns a structured result {ok, output, meta} and never raises past
this boundary: failures become text the model can read and react to.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import signal
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import codeintel, netpolicy, sandbox
from .config import Config
from .paths import (
    ToolError,
    assert_readable,
    assert_writable,
    is_protected,
    relative_posix,
    resolve_path,
)

BASH_TIMEOUT = 300
VERIFY_TIMEOUT = 300
MAX_OUTPUT_LINES = 200
MAX_READ_LINES = 2000
MAX_DIFF_LINES = 200

# Environment allow-list for subprocesses. Anything not listed (including the
# API key and every other harness secret) is dropped.
_ENV_ALLOWLIST_POSIX = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "TERM", "SHELL", "USER")
_ENV_ALLOWLIST_WINDOWS = (
    "PATH",
    "HOME",
    "USERPROFILE",
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "WINDIR",
    "PROGRAMFILES",
    "PROGRAMDATA",
    "LOCALAPPDATA",
    "APPDATA",
    "PROCESSOR_ARCHITECTURE",
    "NUMBER_OF_PROCESSORS",
)
_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH")

_DENY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\brm\s+(?:-[-\w]+\s+)*/(?:\s|$|\*)"), "rm -rf /"),
    (re.compile(r"\bgit\s+push\b"), "git push"),
    (re.compile(r"\bgit\s+reset\s+--hard\b"), "git reset --hard"),
    (re.compile(r"\b(?:curl|wget)\b[^|;&]*\|\s*(?:sudo\s+)?(?:ba|z|k|da)?sh\b"), "curl|sh"),
    (re.compile(r"\b(?:curl|wget)\b[^|;&]*\|\s*(?:python[0-9.]*|perl|ruby|node)\b"), "remote script piped to interpreter"),
    (re.compile(r"\bmkfs(?:\.\w+)?\b"), "mkfs"),
    (re.compile(r"\bdd\b[^;&|]*\bof=/dev/"), "dd to a block device"),
    (re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"), "fork bomb"),
]



@dataclass
class ToolResult:
    ok: bool
    output: str
    meta: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "output": self.output, "meta": self.meta}


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file with numbered lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": "Create a new file. Fails if the file already exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact unique old_string with new_string; returns a diff.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the worktree.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify",
            "description": "Run the configured check command.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Finish task. Needs passing verify, clean dirty, no protected changes.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]

LOAD_SKILL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "load_skill",
        "description": "Load a listed skill's full instructions by name.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
}


CODEINTEL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "repo_map",
            "description": "Show ranked outline of important symbols per file. Optional query boosts matches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_chars": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_symbol",
            "description": "Find where a symbol is defined and/or referenced (file:line).",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "kind": {"type": "string", "description": "any|definition|reference"},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "related_files",
            "description": "List files connected to a file by imports/shared symbols, ranked.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]


def tool_schemas(
    include_load_skill: bool = False, include_codeintel: bool = False
) -> list[dict[str, Any]]:
    schemas = list(TOOL_SCHEMAS)
    if include_load_skill:
        schemas.append(LOAD_SKILL_SCHEMA)
    if include_codeintel:
        schemas.extend(CODEINTEL_SCHEMAS)
    return schemas


def _truncate(text: str, limit: int = MAX_OUTPUT_LINES) -> tuple[str, bool]:
    lines = text.replace("\r\n", "\n").split("\n")
    if len(lines) > limit:
        return "\n".join(lines[-limit:]), True
    return text, False


# [Sandboxing / Secrets] Builds an allow-listed environment so API keys and credential
# variables are never exposed to bash or verify subprocesses.
def _minimal_env() -> dict[str, str]:
    allow = _ENV_ALLOWLIST_WINDOWS if os.name == "nt" else _ENV_ALLOWLIST_POSIX
    env: dict[str, str] = {}
    for name in allow:
        value = os.environ.get(name)
        if value:
            env[name] = value
    if os.name == "nt":
        env.setdefault("SYSTEMROOT", os.environ.get("SYSTEMROOT", r"C:\Windows"))
    for name in list(env):
        if any(marker in name.upper() for marker in _SECRET_MARKERS):
            del env[name]
    # Never write Python bytecode caches: a .pyc under tests/ would look
    # like a protected-path change and make verify->done unwinnable.
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _find_bash() -> str | None:
    found = shutil.which("bash")
    if found:
        return found
    for candidate in (
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


# [Sandboxing / Process Control] Terminates timed-out subprocesses and their child trees.
def _kill_tree(proc: subprocess.Popen[str]) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            env=_minimal_env(),
        )
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()


# [Tool Calling & Guardrails] Implements the 6 model-facing tools with path containment,
# dirty-state tracking, and code-enforced verify/done completion gates.
class Tools:
    def __init__(
        self,
        root: Path,
        config: Config,
        base_commit: str,
        skills: dict[str, Any] | None = None,
    ) -> None:
        self.root = root
        self.config = config
        self.base_commit = base_commit
        self.skills = dict(skills) if skills is not None else {}
        self.dirty = False
        self.last_verify: dict[str, Any] | None = None
        self.done_accepted = False
        self.summary = ""
        self.tool_calls = 0
        self.protected_edit_attempts = 0
        self.consecutive_rejections = 0
        self.had_repeated_rejections = False

    # ------------------------------------------------------------------ helpers

    def _err(self, message: str, **meta: Any) -> ToolResult:
        return ToolResult(False, message, meta)

    def _ok(self, output: str, **meta: Any) -> ToolResult:
        return ToolResult(True, output, meta)

    # [Sandboxing / Guardrail] Detects edits to protected test paths via git diff/status
    # so bash modifications cannot bypass create_file/edit_file restrictions.
    def protected_violations(self) -> list[str]:
        changed = sandbox.changed_paths(self.root, self.base_commit)
        return [p for p in changed if is_protected(p, self.config.protected_paths)]

    def _write_paths(self, raw: str) -> tuple[Path, str]:
        path = resolve_path(self.root, raw)
        rel = relative_posix(self.root, path)
        try:
            assert_writable(
                self.root,
                path,
                rel,
                protected_patterns=self.config.protected_paths,
                config_path=self.config.config_path,
            )
        except ToolError:
            if is_protected(rel, self.config.protected_paths):
                self.protected_edit_attempts += 1
            raise
        return path, rel

    # [Sandboxing / Execution] Executes commands in the worktree with a minimal env,
    # 300s timeout + process-tree kill, and optional network policy enforcement.
    def _run_shell(
        self, command: str, *, timeout: int, apply_network_policy: bool
    ) -> dict[str, Any]:
        blocked = apply_network_policy and not self.config.allow_network
        env = netpolicy.subprocess_env(_minimal_env(), blocked)
        argv, mode = netpolicy.plan(self._bash_argv(command), blocked)
        isolated = mode == "namespace"

        popen_kwargs: dict[str, Any] = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(
            argv,
            cwd=str(self.root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            **popen_kwargs,
        )
        timed_out = False
        try:
            output, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            try:
                output, _ = proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                output, _ = proc.communicate()
            timed_out = True

        exit_code = -1 if timed_out else proc.returncode
        output = output or ""
        cut_output, was_cut = _truncate(output)
        return {
            "output": cut_output,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "cut": was_cut,
            "lines_total": len(output.replace("\r\n", "\n").split("\n")),
            "network_isolated": isolated,
            "network_mode": mode,
        }

    @staticmethod
    def _bash_argv(command: str) -> list[str]:
        if os.name == "nt":
            bash = _find_bash()
            if bash is None:
                raise ToolError("bash not found on PATH (install Git for Windows)")
            return [bash, "-c", command]
        return ["/bin/sh", "-c", command]

    # -------------------------------------------------------------------- tools

    # [Tool Calling / File Read] Safely reads worktree text files with line numbers and a 2000-line cap.
    def read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> ToolResult:
        try:
            resolved = resolve_path(self.root, path)
            rel = relative_posix(self.root, resolved)
            assert_readable(self.root, resolved, rel)
            if not resolved.is_file():
                return self._err(f"not a file: {rel}")
            raw = resolved.read_bytes()
            if b"\x00" in raw[:8192]:
                return self._err(f"binary file, refusing to read: {rel}")
            text = raw.decode("utf-8", errors="replace")
            lines = text.splitlines()
            total = len(lines)
            ranged = start_line is not None or end_line is not None
            if total > MAX_READ_LINES and not ranged:
                return self._err(
                    f"{rel} has {total} lines (limit {MAX_READ_LINES}). "
                    "Pass start_line and end_line to read a range."
                )
            first = 1 if start_line is None else int(start_line)
            last = total if end_line is None else int(end_line)
            if first < 1:
                return self._err(f"start_line must be >= 1, got {first}")
            if last < first:
                return self._err(f"end_line ({last}) must be >= start_line ({first})")
            if total == 0:
                return self._ok("(empty file)", total_lines=0)
            if first > total:
                return self._err(f"start_line {first} is past end of file ({total} lines)")
            last = min(last, total)
            body = "\n".join(f"{i:>6}\t{lines[i - 1]}" for i in range(first, last + 1))
            return self._ok(
                body,
                total_lines=total,
                start_line=first,
                end_line=last,
                truncated=last < total,
            )
        except ToolError as exc:
            return self._err(str(exc))
        except OSError as exc:
            return self._err(f"could not read {path}: {exc}")

    # [Tool Calling / File Write] Creates a new non-protected file in the worktree and sets dirty=True.
    def create_file(self, path: str, content: str) -> ToolResult:
        try:
            if not isinstance(content, str):
                return self._err("content must be a string")
            resolved, rel = self._write_paths(path)
            if resolved.exists():
                return self._err(f"{rel} already exists; use edit_file to change it")
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(content, encoding="utf-8", newline="\n")
            self.dirty = True
            return self._ok(f"created {rel} ({len(content)} chars)", path=rel)
        except ToolError as exc:
            return self._err(str(exc))
        except OSError as exc:
            return self._err(f"could not create {path}: {exc}")

    # [Tool Calling / File Edit] Replaces an exact, unique string, returns a unified diff,
    # and sets dirty=True.
    def edit_file(self, path: str, old_string: str, new_string: str) -> ToolResult:
        try:
            if not isinstance(old_string, str) or not old_string:
                return self._err("old_string must be a non-empty string")
            if not isinstance(new_string, str):
                return self._err("new_string must be a string")
            resolved, rel = self._write_paths(path)
            if not resolved.is_file():
                return self._err(f"not a file: {rel}")
            text = resolved.read_text(encoding="utf-8", errors="replace")
            occurrences = text.count(old_string)
            if occurrences == 0:
                return self._err(
                    f"old_string not found in {rel}. Read the file and copy the exact text."
                )
            if occurrences > 1:
                return self._err(
                    f"old_string is not unique in {rel} ({occurrences} occurrences). "
                    "Include more surrounding context."
                )
            updated = text.replace(old_string, new_string, 1)
            diff_lines = list(
                difflib.unified_diff(
                    text.splitlines(keepends=True),
                    updated.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                )
            )
            added = sum(
                1
                for line in diff_lines
                if line.startswith("+") and not line.startswith("+++")
            )
            removed = sum(
                1
                for line in diff_lines
                if line.startswith("-") and not line.startswith("---")
            )
            resolved.write_text(updated, encoding="utf-8", newline="\n")
            self.dirty = True
            diff_text, diff_cut = _truncate("".join(diff_lines), MAX_DIFF_LINES)
            return self._ok(
                f"patched {rel} +{added}/-{removed}\n{diff_text}"
                + ("\n(diff truncated)" if diff_cut else ""),
                added=added,
                removed=removed,
                path=rel,
            )
        except ToolError as exc:
            return self._err(str(exc))
        except OSError as exc:
            return self._err(f"could not edit {path}: {exc}")

    # [Tool Calling / Sandboxed Shell] Checks destructive and network deny-lists before
    # executing in the worktree, then compares git status to update dirty.
    def bash(self, command: str) -> ToolResult:
        if not isinstance(command, str) or not command.strip():
            return self._err("command must be a non-empty string")
        for pattern, label in _DENY_PATTERNS:
            if pattern.search(command):
                return self._err(
                    f"blocked by the destructive-command deny-list ({label}): {command}"
                )
        if not self.config.allow_network:
            reason = netpolicy.denied_reason(command)
            if reason:
                return self._err(
                    f"network is disabled for this task ({reason}): {command}. "
                    "Do not install dependencies or fetch from the network."
                )
        before = sandbox.status_porcelain(self.root)
        try:
            result = self._run_shell(command, timeout=BASH_TIMEOUT, apply_network_policy=True)
        except ToolError as exc:
            return self._err(str(exc))
        except OSError as exc:
            return self._err(f"could not start command: {exc}")
        after = sandbox.status_porcelain(self.root)
        if after != before:
            self.dirty = True
        output = result["output"]
        notes = [f"exit code: {result['exit_code']}"]
        if result["timed_out"]:
            notes.append(f"timed out after {BASH_TIMEOUT}s; process tree killed")
        if result["cut"]:
            notes.append(f"output truncated to last {MAX_OUTPUT_LINES} lines")
        if not self.config.allow_network:
            notes.append(netpolicy.MODE_NOTES[result["network_mode"]])
            if result["network_mode"] == "deny-list":
                notes.append(
                    "network policy is not kernel-enforced here; a script file can bypass it"
                )
            else:
                notes.append("kernel-enforced isolation")
        body = f"{output}\n[{'; '.join(notes)}]" if output else f"[{'; '.join(notes)}]"
        meta = {
            "exit_code": result["exit_code"],
            "timed_out": result["timed_out"],
            "output_cut": result["cut"],
            "lines_total": result["lines_total"],
            "network_isolated": result["network_isolated"],
            "network_mode": result["network_mode"],
        }
        return ToolResult(result["exit_code"] == 0, body, meta)

    # [Agent Loop / Verification Gate] Runs check_command, re-checks protected paths, and clears dirty.
    def verify(self) -> ToolResult:
        try:
            result = self._run_shell(
                self.config.check_command, timeout=VERIFY_TIMEOUT, apply_network_policy=False
            )
        except ToolError as exc:
            return self._err(str(exc))
        except OSError as exc:
            return self._err(f"could not run check_command: {exc}")

        # Check protected paths after the run, so changes made by the check
        # command itself are included in this verify verdict.
        violations = self.protected_violations()
        self.dirty = False
        exit_code = result["exit_code"]
        passed = exit_code == 0 and not violations
        self.last_verify = {
            "exit_code": exit_code,
            "passed": passed,
            "violations": violations,
        }
        if violations:
            body = (
                "FAILED: protected paths changed (fix the source, not the tests): "
                + ", ".join(violations)
            )
        elif exit_code == 0:
            body = "check passed (exit 0)"
        else:
            tail, _ = _truncate(result["output"], 60)
            body = (
                f"check failed (exit {exit_code})"
                + (" [timed out]" if result["timed_out"] else "")
                + f"\n{tail}"
            )
        return ToolResult(
            passed,
            body,
            {
                "exit_code": exit_code,
                "timed_out": result["timed_out"],
                "violations": violations,
            },
        )

    # [Agent Loop / Completion Gate] Accepts completion only if verify() passed (exit 0),
    # no edits occurred afterward (dirty is False), and no protected paths changed.
    def done(self, summary: str) -> ToolResult:
        if not isinstance(summary, str) or not summary.strip():
            return self._err("summary must be a non-empty string")
        if self.last_verify is None:
            return self._err(
                "done rejected: verify() has not been run. Run verify and make it pass first."
            )
        if self.last_verify["exit_code"] != 0:
            return self._err(
                f"done rejected: the last verify failed with exit code "
                f"{self.last_verify['exit_code']}. Fix the failure and re-run verify."
            )
        if self.dirty:
            return self._err(
                "done rejected: dirty flag is set (edits or working-tree changes since "
                "the last verify). Run verify again so the changes are checked."
            )
        violations = self.protected_violations()
        if violations:
            return self._err(
                "done rejected: protected paths changed: "
                + ", ".join(violations)
                + ". Revert them; fix the source instead."
            )
        self.done_accepted = True
        self.summary = summary.strip()
        return self._ok(f"task complete: {self.summary}")

    # [Code Intelligence] True when the worktree has supported source files.
    # The loop only sends codeintel tool schemas when this is True, so tasks
    # in repos without code pay no schema tokens for unused tools.
    def codeintel_available(self) -> bool:
        return codeintel.has_supported_files(self.root)

    # [Code Intelligence / Repo Map] Ranked outline of important symbols,
    # so the model can navigate without reading whole files blindly.
    def repo_map(self, query: str = "", max_chars: int = 4000) -> ToolResult:
        if not isinstance(query, str):
            return self._err("query must be a string")
        try:
            limit = int(max_chars)
        except (TypeError, ValueError):
            return self._err("max_chars must be an integer")
        limit = max(500, min(12000, limit))
        if not self.codeintel_available():
            return self._err("no supported source files (py/js/ts/html/css) in worktree")
        text = codeintel.repo_map(self.root, query, limit)
        return self._ok(text, chars=len(text))

    # [Code Intelligence / Symbol Search] Exact definition/reference lines
    # for one symbol name (AST-based for Python, extractor-based otherwise).
    def find_symbol(self, name: str, kind: str = "any") -> ToolResult:
        if not isinstance(name, str) or not name.strip() or any(c.isspace() for c in name.strip()):
            return self._err("name must be a single symbol name")
        if not isinstance(kind, str) or kind.strip().lower() not in ("any", "definition", "reference"):
            return self._err("kind must be any, definition, or reference")
        text = codeintel.find_symbol(self.root, name.strip(), kind.strip().lower())
        if text.startswith("(no matches"):
            return self._err(text)
        return self._ok(text)

    # [Code Intelligence / Related Files] Files connected to one file by
    # imports or shared symbols, ranked by connection weight.
    def related_files(self, path: str) -> ToolResult:
        try:
            resolved = resolve_path(self.root, path)
            rel = relative_posix(self.root, resolved)
            assert_readable(self.root, resolved, rel)
        except ToolError as exc:
            return self._err(str(exc))
        text = codeintel.related_files(self.root, rel)
        if text.startswith("(file not in index"):
            return self._err(text)
        return self._ok(text, path=rel)

    # [Tool Calling / Skills] Returns the full SKILL.md body for a discovered skill.
    def load_skill(self, name: str) -> ToolResult:
        if not self.config.load_skills:
            return self._err("skills loading is disabled")
        if not isinstance(name, str) or not name.strip():
            return self._err("name must be a non-empty string")
        key = name.strip()
        spec = self.skills.get(key)
        if spec is None:
            avail = ", ".join(sorted(self.skills)) or "(none)"
            return self._err(f"unknown skill: {key}. Available: {avail}")
        rel = relative_posix(self.root, spec.path)
        return self._ok(spec.body, name=spec.name, path=rel)

    # ------------------------------------------------------------------ dispatch

    # [Tool Calling / Boundary] Routes tool calls by name and catches all errors so failures
    # always return structured {ok, output, meta} text to the model rather than raising.
    def dispatch(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        self.tool_calls += 1
        methods: dict[str, Any] = {
            "read_file": self.read_file,
            "create_file": self.create_file,
            "edit_file": self.edit_file,
            "bash": self.bash,
            "verify": self.verify,
            "done": self.done,
            "repo_map": self.repo_map,
            "find_symbol": self.find_symbol,
            "related_files": self.related_files,
        }
        if self.config.load_skills:
            methods["load_skill"] = self.load_skill
        method = methods.get(name)
        if method is None:
            return self._err(f"unknown tool: {name}")
        try:
            res = method(**arguments)
        except TypeError as exc:
            res = self._err(f"bad arguments for {name}: {exc}")
        except ToolError as exc:
            res = self._err(str(exc))
        except Exception as exc:  # never raise past the tool boundary
            res = self._err(f"{name} failed: {type(exc).__name__}: {exc}")

        if res.ok:
            self.consecutive_rejections = 0
        else:
            self.consecutive_rejections += 1
            if self.consecutive_rejections >= 3:
                self.had_repeated_rejections = True
        return res
