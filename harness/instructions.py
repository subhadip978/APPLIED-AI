"""Switchable AGENTS.md and SKILL.md instruction loaders."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .config import Config
from .prompts import system_prompt

AGENTS_MD_MAX_CHARS = 4_000
MAX_SKILLS_IN_PROMPT = 20


@dataclass
class SkillSpec:
    name: str
    description: str
    path: Path
    body: str


def _strip_quotes(value: str) -> str:
    val = value.strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        return val[1:-1]
    return val


def parse_skill_markdown(text: str) -> tuple[dict[str, str], str]:
    """Parse simple YAML front matter (--- ... ---) and return (metadata, body)."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text

    meta: dict[str, str] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        meta[key.strip().lower()] = _strip_quotes(value)
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return meta, body


# [Instructions / AGENTS.md] Reads AGENTS.md from worktree root, hashes it, and caps at 4000 chars.
def load_agents_md(
    worktree: Path, warn: Callable[[str], None] = print
) -> tuple[str | None, str | None]:
    """Return (content_for_prompt, sha256) or (None, None) if AGENTS.md is absent."""
    agents_file = worktree / "AGENTS.md"
    if not agents_file.is_file():
        return None, None
    raw = agents_file.read_text(encoding="utf-8", errors="replace")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    if len(raw) > AGENTS_MD_MAX_CHARS:
        warn(
            f"warning: AGENTS.md is {len(raw)} chars (limit {AGENTS_MD_MAX_CHARS}); truncating"
        )
        raw = raw[:AGENTS_MD_MAX_CHARS]
    return raw, digest


# [Instructions / Skills] Discovers skills/*/SKILL.md and .harness/skills/*/SKILL.md.
def discover_skills(worktree: Path) -> list[SkillSpec]:
    """Find skills with valid front matter (name + description), capped at MAX_SKILLS_IN_PROMPT."""
    roots = (worktree / "skills", worktree / ".harness" / "skills")
    seen: set[str] = set()
    found: list[SkillSpec] = []
    for base in roots:
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            skill_file = child / "SKILL.md"
            if not child.is_dir() or not skill_file.is_file():
                continue
            raw = skill_file.read_text(encoding="utf-8", errors="replace")
            meta, body = parse_skill_markdown(raw)
            name = meta.get("name", "").strip()
            desc = meta.get("description", "").strip()
            if not name or not desc or name in seen:
                continue
            seen.add(name)
            found.append(
                SkillSpec(name=name, description=desc, path=skill_file, body=body)
            )
            if len(found) >= MAX_SKILLS_IN_PROMPT:
                return found
    return found


# [Instructions / Prompt Assembly] Combines base system prompt with switchable AGENTS.md & skill index.
def build_instructions_context(
    worktree: Path,
    config: Config,
    *,
    step_limit: int,
    trace_run: Any = None,
    out: Callable[[str], None] = print,
) -> tuple[str, str | None, dict[str, SkillSpec]]:
    """Build system prompt + sha256 + skill map according to config toggles."""
    prompt = system_prompt(config, str(worktree), step_limit, config.token_budget)
    agents_hash: str | None = None

    if config.load_agents_md:
        agents_text, agents_hash = load_agents_md(worktree, warn=out)
        if agents_text is None:
            if trace_run is not None and hasattr(trace_run, "add_step"):
                trace_run.add_step(
                    kind="system", tool="instructions", output_text="no AGENTS.md"
                )
        else:
            if trace_run is not None and hasattr(trace_run, "update_metadata"):
                trace_run.update_metadata(agents_md_hash=agents_hash)
            prompt += f"\n\n## Repository Instructions (AGENTS.md)\n\n{agents_text}\n"

    skill_map: dict[str, SkillSpec] = {}
    if config.load_skills:
        skills = discover_skills(worktree)
        if skills:
            skill_map = {s.name: s for s in skills}
            listing = "\n".join(f"- {s.name}: {s.description}" for s in skills)
            prompt += (
                "\n\n## Available Skills\n"
                "Call load_skill(name) to read full instructions when relevant:\n"
                f"{listing}\n"
            )

    return prompt, agents_hash, skill_map
