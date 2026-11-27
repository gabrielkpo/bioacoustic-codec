"""What run records note about the code that produced them."""

from __future__ import annotations

import subprocess


def code_commit() -> str:
    """Commit of the working copy, or ``"unknown"`` outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 (git is looked up on PATH on purpose)
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
