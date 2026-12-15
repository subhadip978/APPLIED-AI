---
name: code-navigation
description: Navigate an unfamiliar codebase with repo_map, find_symbol, and related_files before reading whole files. Use when exploring a repo or tracing where code is defined/used.
---

# Code navigation workflow

Do not guess file paths or read whole files blindly. Use the
code-intelligence tools first:

1. Call repo_map(query="<key words from the task>") to see the
   important symbols per file without reading everything.
2. Call find_symbol(name="<symbol>", kind="definition") to find
   where something is defined, and kind="reference" to find
   every place it is used.
3. Call related_files(path="<file you will edit>") to see which
   files import it or share its symbols - those are the files
   your change may affect.
4. Only then read_file the specific ranges you need, and edit.

Rules:
- Symbol results are name-based approximations: same-name symbols
  in different modules can mix. Confirm by reading the definition
  line before editing.
- Never copy line numbers from read_file output into edit_file
  old_string - copy the exact file text only.
- Batch independent repo_map/find_symbol/related_files calls
  in the same turn when you need several of them.
