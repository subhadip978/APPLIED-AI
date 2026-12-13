---
name: debugging
description: Reproduce, isolate, and fix the root cause of bugs and failing commands. Use when something is broken or verify fails.
---

# Debugging workflow

1. Reproduce the failure first and copy the exact error text.
   Run verify() or the failing command before changing anything.
2. Read the error carefully: file, line, and message usually
   point at the real cause. Read that code before guessing.
3. Isolate: shrink the problem to the smallest failing case.
   Put throwaway reproductions in .repro/, not in tests/.
4. Form one hypothesis at a time. Change one thing, rerun the
   reproduction, observe. Do not stack random fixes.
5. Fix the root cause in the source, with the smallest change.
6. Rerun the reproduction (must pass now), then run verify()
   until it exits 0. Check git diff shows no protected paths.

Rules:
- Never edit protected test files to make a failure disappear.
- If stuck after two failed hypotheses, re-read the failing code
  path from the start instead of trying more random edits.
- Remove or keep .repro/ files out of the final change unless
  the task asks for them; mention them in the done summary.
