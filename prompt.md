# Prompt

<!-- Write your prompt here. -->
Set up a minimal agentic coding harness in this repo. This is week 1 of a
staged build: the goal is one reliable single-pass loop, nothing more.

Platform: [FILL IN: Linux / macOS / Windows (Git Bash)]. Make the bash tool,
path handling, and process killing work on this platform.
Stack: Python 3.11, fastapi,no frameworks (no LangChain/LlamaIndex). OpenAI-compatible
client with native tool calling, base_url / model / API key from env. Keep it
a small package (harness/) with a few short modules, not one big file.

Build exactly this:

1. tools/
   All tools return a structured result {ok, output, meta}. Never raise past
   the tool boundary; errors go back to the model as text.
   All paths are resolved inside the task's worktree root. Reject ".." escapes
   and symlinks that leave the root, and block writes to .git/ and the config
   file.
   - read_file(path, start_line, end_line): returns numbered lines. Refuses
     files over 2000 lines unless a range is given.
   - create_file(path, content): creates a new file. Fails if it already
     exists.
   - edit_file(path, old_string, new_string): applies a patch. Fails loudly if
     old_string is not found or not unique. Returns a unified diff plus +N/-N
     counts.
   - bash(command): runs in the worktree with a 300s timeout. On timeout, kill
     the whole process group. Returns the last 200 lines of combined output,
     the exit code, and whether output was cut. Runs with a minimal
     environment: the API key and other harness secrets must NOT be visible to
     the subprocess.
   - verify(): runs check_command from config. Returns pass/fail, the exit
     code, and the tail of the failure output.
   - done(summary): see the loop rules below.

2. The loop
   - Messages array. Max 25 steps per task. Token budget from env, using the
     "usage" field of each API response (if the provider omits it, estimate
     from character count and say so in the summary).
   - On hitting either cap, stop and report what it did and what is
     unfinished, rather than continuing.
   - If the model returns no tool call, nudge it once to call a tool or done,
     and count that turn as a step. If tool-call arguments are malformed
     JSON, return the parse error to the model as text. Handle multiple tool
     calls in one turn by executing them in order.
   - Dirty flag: any successful edit_file, create_file, or bash command that
     changes the git working tree sets it; any verify run clears it.
   - done is rejected unless ALL are true: the last verify exited 0, the dirty
     flag is clear, and `git diff --name-only` against the base commit
     contains no protected paths. The rejection message tells the model which
     condition failed.

3. Verifier, repro-first
   - check_command comes from config (test, tsc, build, whichever applies).
   - Protected paths (patterns configurable, defaults: *_test.py,
     *.test.ts, tests/**): edit_file and create_file reject them with an
     error telling the model to fix the source instead. This is enforced in
     code, not in the prompt.
   - Because bash can also write files, re-check protected paths by git diff
     at every verify and done call. If a protected path changed, fail with the
     file names.
   - Repro files go in .repro/ only (not a protected pattern). If the check
     command already fails before any change, that failure is the
     reproduction; do not invent a second one.
   - The system prompt instructs: before changing source, write a minimal
     failing reproduction (or confirm the existing failing check) and confirm
     it fails; then fix until verify passes.

4. Sandbox and safety
   - Each task runs in its own git worktree under .worktrees/, created from
     HEAD at start. (Uncommitted changes in the main checkout are not
     included, so commit the broken state first.)
   - On success: commit to branch harness/<task-id>, write the patch to
     runs/<task-id>.patch, then remove the worktree.
   - On failure: keep the worktree and print its path so I can inspect the
     diff.
   - Deny-list for destructive commands (rm -rf /, git push, git reset --hard,
     curl | sh) checked before execution.
   - Network: no network from bash unless allowed in config. A deny-list
     cannot enforce this (python urllib, pip, wget all bypass it). Implement
     real isolation if feasible on this platform (e.g. a container with
     --network none, or unshare -n on Linux). If not feasible, say so plainly
     in the summary instead of claiming it is blocked.
   - Dependency install is a separate step before the agent loop starts, with
     network allowed.

5. Run transcript
   - Write every message and tool result to runs/<task-id>.jsonl as plain
     JSON lines. No database, no schema, no analysis tooling. This exists
     only so I can see which step went wrong.

6. Repo files
   - AGENTS.md with: how to install deps, the check command, coding
     conventions, protected paths, and the repro-first rule in plain words.
   - config.example.toml with base_url, model, max_steps, token_budget,
     check_command, protected_paths, allow_network. (API key stays in env
     only, never in the config file.)

7. Entry point
   - `python -m harness "task description"` runs a task and streams each step
     to stdout: turn number, tool called, one-line result. On finish, print
     the final diffstat, the check exit code, and the branch or worktree path.

Definition of done: I run it on three small tasks in this repo that I already
know are broken, unattended. It fixes all three, with the check command
exiting 0 and `git diff --name-only` against the base commit showing no test
files touched. If it can't, the stdout stream and runs/<task-id>.jsonl tell me
which step went wrong.

Out of scope, do not add: tracing to a database, eval sets, best-of-N, a
planner or subagents, vector memory, web UI. If you think one is needed, say
so in the summary instead of building it.

End with:
- how to run it, and any env vars I need to set
- the smallest task you suggest I try first
- a list of every place where a rule is enforced only by the prompt or the
  deny-list rather than by code
