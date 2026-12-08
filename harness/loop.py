"""The single-pass agent loop."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from . import sandbox
from .config import Config
from .errors import LLMError
from .prompts import system_prompt
from .tools import TOOL_SCHEMAS, ToolResult, Tools
from .transcript import Transcript

if TYPE_CHECKING:
    from .llm import LLM


@dataclass
class Outcome:
    success: bool
    reason: str
    steps: int = 0
    tokens: int = 0
    usage_estimated: bool = False
    summary: str = ""
    stopped_by: str = ""
    last_message: str = ""
    notes: list[str] = field(default_factory=list)


# [Agent Loop] Fallback token estimator when the LLM endpoint omits usage metrics.
def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    return len(json.dumps(messages, default=str)) // 4


def _one_line(result: ToolResult, limit: int = 200) -> str:
    first = (result.output or "").strip().splitlines()
    text = first[0] if first else ""
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return f"{'ok' if result.ok else 'err'}: {text}"


def _brief_args(arguments: dict[str, Any]) -> str:
    parts = []
    for key, value in arguments.items():
        rendered = value if isinstance(value, str) else json.dumps(value, default=str)
        rendered = " ".join(str(rendered).split())
        if len(rendered) > 60:
            rendered = rendered[:57] + "..."
        parts.append(f"{key}={rendered!r}")
    return ", ".join(parts)


# [Agent Loop] Core single-pass ReAct loop:
#   system prompt + task -> LLM.chat() -> sequential tool dispatch -> tool messages.
# Enforces max_steps and token_budget, nudges once on an empty turn, and exits
# successfully only when done() accepts after a passing verify().
def run_task(
    task: str,
    config: Config,
    tools: Tools,
    llm: LLM,
    transcript: Transcript,
    out: Callable[[str], None] = print,
    max_steps: int | None = None,
) -> Outcome:
    step_limit = max_steps or config.max_steps
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": system_prompt(
                config, str(tools.root), step_limit, config.token_budget
            ),
        },
        {"role": "user", "content": task},
    ]
    transcript.message(messages[0])
    transcript.message(messages[1])

    steps = 0
    tokens = 0
    estimated = False
    nudged = False
    last_message = ""

    while True:
        if steps >= step_limit:
            return _stop(
                "max_steps",
                f"step cap reached ({step_limit} steps)",
                steps,
                tokens,
                estimated,
                last_message,
                tools,
                out,
            )
        if tokens >= config.token_budget:
            return _stop(
                "token_budget",
                f"token budget reached ({tokens}/{config.token_budget})",
                steps,
                tokens,
                estimated,
                last_message,
                tools,
                out,
            )

        out(f"\n--- turn {steps + 1}/{step_limit} ---")
        try:
            message, usage = llm.chat(messages, TOOL_SCHEMAS)
        except LLMError as exc:
            return _stop(
                "api_error",
                f"API error: {exc}",
                steps,
                tokens,
                estimated,
                last_message,
                tools,
                out,
            )

        messages.append(message)
        transcript.message(message)
        steps += 1
        last_message = message.get("content") or ""
        if last_message.strip():
            out(f"assistant: {' '.join(last_message.split())[:300]}")

        if usage and usage.get("total_tokens"):
            tokens += int(usage["total_tokens"])
        else:
            estimated = True
            tokens += estimate_tokens(messages)
        suffix = " (estimated)" if estimated else ""
        out(f"tokens: {tokens}/{budget_text(config)}{suffix}")

        calls = message.get("tool_calls") or []
        if not calls:
            if not nudged:
                nudged = True
                nudge = {
                    "role": "user",
                    "content": (
                        "You replied without calling a tool. Call a tool now: "
                        "read_file, create_file, edit_file, bash or verify, "
                        "or done(summary=...) if the work is finished."
                    ),
                }
                messages.append(nudge)
                transcript.message(nudge)
                out("no tool call; nudging once")
                continue
            return _stop(
                "no_tool_call",
                "model returned no tool call after one nudge",
                steps,
                tokens,
                estimated,
                last_message,
                tools,
                out,
            )

        for call in calls:
            function = call.get("function") or {}
            name = function.get("name") or ""
            raw_args = function.get("arguments") or "{}"
            out(f"-> {name}({raw_args if len(raw_args) < 120 else raw_args[:117] + '...'})")

            try:
                arguments = json.loads(raw_args)
                if not isinstance(arguments, dict):
                    raise ValueError("arguments must be a JSON object")
            except (json.JSONDecodeError, ValueError) as exc:
                result = ToolResult(
                    False,
                    f"Malformed tool arguments (invalid JSON: {exc}). "
                    f"Re-send valid JSON for {name}. Received: {raw_args}",
                    {"parse_error": str(exc)},
                )
            else:
                out(f"   {_brief_args(arguments)}")
                result = tools.dispatch(name, arguments)

            result_dict = result.as_dict()
            transcript.tool(call, result_dict)
            out(f"   {_one_line(result)}")

            tool_message = {
                "role": "tool",
                "tool_call_id": call.get("id", ""),
                "content": json.dumps(result_dict, ensure_ascii=False),
            }
            messages.append(tool_message)
            transcript.message(tool_message)

            if tools.done_accepted:
                return Outcome(
                    True,
                    "done accepted",
                    steps=steps,
                    tokens=tokens,
                    usage_estimated=estimated,
                    summary=tools.summary,
                    stopped_by="done",
                    last_message=last_message,
                )


def budget_text(config: Config) -> str:
    return str(config.token_budget)


# [Agent Loop] Emits a structured status summary when a cap, API error, or stall stops the run.
def _stop(
    stopped_by: str,
    reason: str,
    steps: int,
    tokens: int,
    estimated: bool,
    last_message: str,
    tools: Tools,
    out: Callable[[str], None],
) -> Outcome:
    """Report what the run did and what is unfinished, then stop."""
    out("\n--- stopped ---")
    out(f"reason: {reason}")
    out(f"steps used: {steps}, tokens: {tokens}{' (estimated)' if estimated else ''}")
    changed = sandbox.changed_paths(tools.root, tools.base_commit)
    out(f"changed files: {', '.join(changed) if changed else '(none)'}")
    verify = tools.last_verify
    if verify is None:
        out("last verify: (not run)")
    else:
        out(
            f"last verify: exit {verify['exit_code']}"
            + (f", protected path changes: {', '.join(verify['violations'])}" if verify["violations"] else "")
        )
    unfinished = []
    if changed:
        unfinished.append("changes are unverified" if tools.dirty else "changes may need more work")
    if verify is None:
        unfinished.append("no verify run")
    elif verify["exit_code"] != 0:
        unfinished.append("check command still failing")
    if tools.dirty:
        unfinished.append("edits exist after the last verify")
    out(f"unfinished: {'; '.join(unfinished) if unfinished else 'nothing detected'}")
    if last_message.strip():
        out(f"last assistant message: {' '.join(last_message.split())[:500]}")
    return Outcome(
        False,
        reason,
        steps=steps,
        tokens=tokens,
        usage_estimated=estimated,
        stopped_by=stopped_by,
        last_message=last_message,
    )
