# AGENTS.md

This repo is a small agentic coding harness (`harness/`). Python 3.11+.

## Install

```
python -m pip install -r requirements.txt
```

## Check command

```
python -m unittest discover -s tests -q
```

Exit 0 means the check passes. The harness runs this exact command from
`config.toml` (`check_command`); there is no other definition of "done".

## Conventions

- Small modules, standard library first, type hints on public functions.
- No frameworks, no planner/subagent/vector-memory layers, no tracing database.
- Tools return `{ok, output, meta}` and never raise past the tool boundary.
- Errors are returned to the model as text, not swallowed and not re-raised.
- `runs/` and `.worktrees/` are harness working directories; keep them out of code.

## Protected paths

`*_test.py`, `*.test.ts`, `tests/**` (configurable in `config.toml`).

Do not edit, create, move or delete test files to make a check pass. The harness
enforces this in `harness/paths.py` for `create_file`/`edit_file`, and re-checks
`git diff` at every `verify` and `done`. Fix the source instead.

## Network policy

`allow_network = false` (the default) means bash cannot use the network. The
policy lives in `harness/netpolicy.py` and is applied per bash call, and the
result always names the layer that was used:

- `namespace` — Linux with `unshare(1)`: the child runs in an empty network
  namespace. Real isolation.
- `deny-list` — every other host, including Windows: the command text is matched
  against clients and package installers, and proxy variables point at a closed
  port. Policy only; `KNOWN_BYPASSES` in that module lists what still gets
  through, and the tool output says so explicitly.

Do not report a `deny-list` run as "sandboxed" or "isolated".

## Repro-first rule

Before changing source code:

1. Run the check command and confirm it fails, or write a minimal reproduction
   under `.repro/` and confirm that fails.
2. If the check already fails before any change, that failure is the
   reproduction — do not invent a second one.
3. Then make the smallest source change that turns the failure into a pass, and
   run `verify` again.

Keep changes minimal: no unrelated refactors, renames, reformatting, or new
dependencies unless the task requires them.
