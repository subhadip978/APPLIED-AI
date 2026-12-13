"""The single-pass agent loop."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from . import sandbox
from .config import Config
from .errors import LLMError
from .prompts import system_prompt
from .tools import ToolResult, Tools, tool_schemas

if TYPE_CHECKING:
    from .llm import LLM


@dataclass
class Outcome:
    success: bool
    reason: str
    steps: int = 0
    tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usage_estimated: bool = False
    summary: str = ""
    stopped_by: str = ""
    last_message: str = ""
    notes: list[str] = field(default_factory=list)


# [Agent Loop] Fallback token estimator when the LLM endpoint omits usage metrics.
def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    return len(json.dumps(messages, default=str)) // 4


# History pruning (context editing): on long tasks the whole message list is
# re-sent every turn, so a big early tool output is paid for again on every
# later turn. When the estimated history passes PRUNE_TRIGGER_TOKENS, replace
# older large tool results with a short placeholder. The full original output
# stays in the trace; the model can re-run the tool if it needs it again.
PRUNE_TRIGGER_TOKENS = 50000
PRUNE_KEEP_RECENT = 6
PRUNE_MIN_CHARS = 1000


def _prune_old_tool_results(messages: list[dict[str, Any]]) -> int:
    """Replace old large tool results with placeholders. Returns count pruned."""
    if estimate_tokens(messages) < PRUNE_TRIGGER_TOKENS:
        return 0
    names: dict[str, str] = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if call.get("id") and function.get("name"):
                names[call["id"]] = function["name"]
    tool_indexes = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    if len(tool_indexes) <= PRUNE_KEEP_RECENT:
        return 0
    cutoff = tool_indexes[-PRUNE_KEEP_RECENT]
    pruned = 0
    for i in tool_indexes:
        if i >= cutoff:
            continue
        content = messages[i].get("content")
        if not isinstance(content, str):
            continue
        if len(content) < PRUNE_MIN_CHARS or content.startswith("[older "):
            continue
        name = names.get(messages[i].get("tool_call_id", ""), "tool")
        messages[i] = {
            **messages[i],
            "content": (
                f"[older {name} output cleared to save tokens; "
                "re-run the tool if you need it again]"
            ),
        }
        pruned += 1
    return pruned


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


def _trace_system(trace: Any, content: str) -> None:
    if hasattr(trace, "add_step"):
        trace.add_step(kind="system", output_text=content)
    elif trace is not None:
        trace.message({"role": "system", "content": content})


def _trace_user(trace: Any, content: str) -> None:
    if hasattr(trace, "add_step"):
        trace.add_step(kind="system", tool="user", output_text=content)
    elif trace is not None:
        trace.message({"role": "user", "content": content})


def _trace_assistant(
    trace: Any,
    message: dict[str, Any],
    prompt_tokens: int,
    completion_tokens: int,
    llm_ms: float,
) -> None:
    if hasattr(trace, "add_step"):
        calls = message.get("tool_calls") or []
        tool_names = ",".join((c.get("function") or {}).get("name", "") for c in calls) or None
        trace.add_step(
            kind="assistant",
            tool=tool_names,
            input_json=json.dumps(calls, ensure_ascii=False, default=str) if calls else "",
            output_text=message.get("content") or "",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            llm_ms=llm_ms,
        )
    elif trace is not None:
        trace.message(message)


def _trace_tool(
    trace: Any,
    call: dict[str, Any],
    name: str,
    raw_args: str,
    result: ToolResult,
    tool_ms: float,
) -> None:
    result_dict = result.as_dict()
    if hasattr(trace, "add_step"):
        exit_code = result.meta.get("exit_code")
        trace.add_step(
            kind="tool",
            tool=name,
            input_json=raw_args,
            output_text=result.output,
            ok=result.ok,
            exit_code=int(exit_code) if isinstance(exit_code, int) else None,
            tool_ms=tool_ms,
        )
    elif trace is not None:
        trace.tool(call, result_dict)
        trace.message(
            {
                "role": "tool",
                "tool_call_id": call.get("id", ""),
                "content": json.dumps(result_dict, ensure_ascii=False),
            }
        )


# [Agent Loop] Core single-pass ReAct loop:
#   system prompt + task -> LLM.chat() -> sequential tool dispatch -> tool messages.
# Enforces max_steps and token_budget, nudges once on an empty turn, and exits
# successfully only when done() accepts after a passing verify().
def run_task(
    task: str,
    config: Config,
    tools: Tools,
    llm: LLM,
    transcript: Any,
    out: Callable[[str], None] = print,
    max_steps: int | None = None,
    system_override: str | None = None,
) -> Outcome:
    step_limit = max_steps or config.max_steps
    sys_content = (
        system_override
        if system_override is not None
        else system_prompt(config, str(tools.root), step_limit, config.token_budget)
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": task},
    ]
    _trace_system(transcript, sys_content)
    _trace_user(transcript, task)

    steps = 0
    tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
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
                prompt_tokens,
                completion_tokens,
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
                prompt_tokens,
                completion_tokens,
                estimated,
                last_message,
                tools,
                out,
            )

        pruned = _prune_old_tool_results(messages)
        if pruned:
            out(f"pruned {pruned} old tool results to save tokens")

        out(f"\n--- turn {steps + 1}/{step_limit} ---")
        t0 = time.perf_counter()
        include_load_skill = config.load_skills and bool(tools.skills)
        schemas = tool_schemas(include_load_skill=include_load_skill)
        try:
            message, usage = llm.chat(messages, schemas)
        except LLMError as exc:
            return _stop(
                "api_error",
                f"API error: {exc}",
                steps,
                tokens,
                prompt_tokens,
                completion_tokens,
                estimated,
                last_message,
                tools,
                out,
            )
        llm_ms = (time.perf_counter() - t0) * 1000.0

        messages.append(message)
        steps += 1
        last_message = message.get("content") or ""
        if last_message.strip():
            out(f"assistant: {' '.join(last_message.split())[:300]}")

        if usage and usage.get("total_tokens"):
            step_prompt = int(usage.get("prompt_tokens") or 0)
            step_completion = int(usage.get("completion_tokens") or 0)
            step_total = int(usage["total_tokens"])
            prompt_tokens += step_prompt
            completion_tokens += step_completion
            tokens += step_total
        else:
            estimated = True
            step_prompt = estimate_tokens(messages[:-1])
            step_completion = estimate_tokens([message])
            prompt_tokens += step_prompt
            completion_tokens += step_completion
            tokens += estimate_tokens(messages)
        _trace_assistant(transcript, message, step_prompt, step_completion, llm_ms)

        suffix = " (estimated)" if estimated else ""
        out(f"tokens: {tokens}/{config.token_budget}{suffix}")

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
                _trace_user(transcript, nudge["content"])
                out("no tool call; nudging once")
                continue
            return _stop(
                "no_tool_call",
                "model returned no tool call after one nudge",
                steps,
                tokens,
                prompt_tokens,
                completion_tokens,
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

            t_tool = time.perf_counter()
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
            tool_ms = (time.perf_counter() - t_tool) * 1000.0

            result_dict = result.as_dict()
            _trace_tool(transcript, call, name, raw_args, result, tool_ms)
            out(f"   {_one_line(result)}")

            tool_message = {
                "role": "tool",
                "tool_call_id": call.get("id", ""),
                "content": json.dumps(result_dict, ensure_ascii=False),
            }
            messages.append(tool_message)

            if tools.done_accepted:
                return Outcome(
                    True,
                    "done accepted",
                    steps=steps,
                    tokens=tokens,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    usage_estimated=estimated,
                    summary=tools.summary,
                    stopped_by="done",
                    last_message=last_message,
                )


# [Agent Loop] Emits a structured status summary when a cap, API error, or stall stops the run.
def _stop(
    stopped_by: str,
    reason: str,
    steps: int,
    tokens: int,
    prompt_tokens: int,
    completion_tokens: int,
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
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        usage_estimated=estimated,
        stopped_by=stopped_by,
        last_message=last_message,
    )
