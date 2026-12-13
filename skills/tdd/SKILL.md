---
name: tdd
description: Write a failing test first, then fix the source until it passes. Use for bug fixes and failing tests.
---

# TDD workflow

1. Reproduce first: run verify() and confirm it fails, or write a
   minimal failing reproduction under .repro/ and run it.
   If the check command already fails before any change, that
   failure IS the reproduction - do not invent a second one.
2. Confirm the failure exists before you touch source code.
3. Make the smallest source fix that makes the reproduction pass.
4. Run verify() again and keep going until it exits 0.
5. Call done(summary=...) only after verify passes.

Rules:
- Never edit, create, or delete protected test files. Fix the
  source code, not the tests.
- Reproduction scripts in .repro/ are temporary: run them directly
  (for example with python), they are not part of the test suite.
- Keep the fix minimal. Do not refactor unrelated code.
