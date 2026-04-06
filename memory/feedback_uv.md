---
name: Use uv not pip
description: User prefers uv over pip for Python dependency management
type: feedback
---

Use `uv` instead of `pip` for all Python dependency and run commands.

**Why:** User preference — uv is their standard tool.

**How to apply:** Use `uv sync --extra dev` for installs, `uv run` prefix for running scripts/tests. Update any docs or instructions accordingly.
