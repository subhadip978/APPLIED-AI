# AGENTS.md

Minimal agentic coding harness (`harness/`, Python 3.11+, stdlib + `openai` + `sqlite3`).

## Commands

- Install: `python -m pip install -r requirements.txt`
- Build: none (pure Python package)
- Check: `python -m unittest discover -s tests -q`
- Lint / syntax: `python -m compileall -q harness tests`
- Trace:
  - `python -m harness trace --failed [--limit N]`
  - `python -m harness trace <run_id> [--full | --jsonl]`
- Remote (agent runs inside an InstaBox VM, controlled from this machine):
  - `python -m harness remote "<task>" [--repo-url URL --ref REF | --repo-dir /path/in/vm] [--keep-running]`
  - Resume an interrupted run: `python -m harness resume <run_id>`
- Eval:
  - `python -m harness eval validate`
  - `python -m harness eval [--k 3] [--only id,...] [--tag t] [--label text] [--no-agents-md] [--no-skills]`
  - `python -m harness eval --compare <eval_id_a> <eval_id_b>`
  - `python -m harness eval report <eval_id>`

## Layout & Conventions

- Source lives in `harness/`; unit tests live in `tests/` (`unittest`).
- Small modules, stdlib first, type hints on public functions, no frameworks.
- Tools return `{ok, output, meta}` and never raise past the tool boundary.
- Keep `runs/` and `.worktrees/` out of source commits.

## Protected Paths

- `*_test.py`, `*.test.ts`, `tests/**` (configurable in `config.toml`).
- Never edit, create, move, or delete test files to make checks pass.
  `harness/paths.py` blocks file tool writes, `verify`/`done` re-check `git diff`,
  and eval scoring restores protected paths before running `check_command`.

## Repro-First Rule

1. Before editing source, run `verify()` (or a minimal repro under `.repro/`) and confirm it fails.
2. If the check command already fails, that failure is the reproduction—do not invent a second one.
3. Make the smallest source fix until `verify()` exits 0; do not refactor unrelated code.
