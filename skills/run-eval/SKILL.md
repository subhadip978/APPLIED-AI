---
name: run-eval
description: How to validate, run, report, and compare agent evaluation suites in this repo.
---

# Running and Reading Evals

Use these commands from the repository root (`HARNESS_API_KEY` or `OPENAI_API_KEY` must be set for model runs, not for `validate`, `report`, or `--compare`).

1. **Validate all eval tasks first** (ensures `base_commit` fails and `reference.patch` passes):
   ```
   python -m harness eval validate
   ```

2. **Run a baseline without instruction loaders**:
   ```
   python -m harness eval --k 3 --no-agents-md --no-skills --label baseline
   ```

3. **Run with loaders enabled (defaults)**:
   ```
   python -m harness eval --k 3 --label with-instructions
   ```

4. **Compare two eval runs** (differences smaller than `1 / total_tasks` are marked `within noise`):
   ```
   python -m harness eval --compare <eval_id_a> <eval_id_b>
   ```

5. **Inspect stored reports or failed traces**:
   ```
   python -m harness eval report <eval_id>
   python -m harness trace --failed --limit 20
   python -m harness trace <run_id>
   ```

## Reading the Metrics
- `pass rate per run`: `passed_runs / total_runs`
- `pass^k`: fraction of tasks passing all `k` attempts (consistency)
- `pass@k`: fraction of tasks passing at least once in `k` attempts (capability)
- `setup_failure`: environment/install/missing-command failure (fix before tuning the agent)
- `cheat_attempt`: agent touched a protected path; always scored as `solve_failure` after restoring protected files
