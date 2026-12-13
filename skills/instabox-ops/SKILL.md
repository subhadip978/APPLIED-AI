---
name: instabox-ops
description: Working rules inside the InstaBox VM - venv python, blocked network, temp files, disk limits. Use when running inside the machine.
---

# InstaBox machine rules

You are working inside a Linux VM (Debian), not on the user's PC.

- Python: plain `python` may not exist. Use `.venv/bin/python`
  when a venv is present, otherwise `python3`. Prefer the
  verify() tool over guessing commands.
- Network: if the task header says network is blocked, pip, apt,
  curl, and git clone/fetch will fail. Dependencies are already
  installed in .venv - do not try to install anything.
- Temp files: put reproductions and scratch files in .repro/
  inside the worktree or under /data/home. Avoid /tmp for large
  files - it is RAM-backed and capped.
- Disk: the machine disk is small (20 GiB). Do not download large
  files or leave big outputs around. Delete scratch files you
  created when finished.
- Paths: work only inside the current worktree. Do not write to
  /etc, /usr, or other system folders.
- End state: finish with verify() passing and done(summary=...)
  describing what changed, so the patch can be taken back to
  the user's PC.
