"""Provenance records attached to every derived output."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .config import ROOT as PROJECT_ROOT  # noqa: E402

MANIFEST = PROJECT_ROOT / "results" / "validation" / "checksums" / "source_files.sha256"
LIBS = ("numpy", "scipy", "pandas", "matplotlib", "nibabel", "pydicom", "SimpleITK")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=PROJECT_ROOT, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _git_dirty() -> bool | None:
    try:
        out = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                             cwd=PROJECT_ROOT, timeout=10)
        return bool(out.stdout.strip()) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def record(script: str, parameters: dict | None = None) -> dict:
    manifest_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest() if MANIFEST.exists() else None
    return {
        "script": script,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "git_worktree_dirty": _git_dirty(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": {n: metadata.version(n) for n in LIBS},
        "source_manifest_sha256": manifest_hash,
        "parameters": parameters or {},
    }
