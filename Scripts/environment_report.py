"""Record the software environment used for this project.

Writes a JSON report to results/validation/environment/ and prints a summary.
Records: OS, Python, project libraries, dcm2niix, 3D Slicer (location/version
if discoverable), GPU (via nvidia-smi if present) and the git commit.

No medical data are read.

Usage (from the project root):
    uv run python Scripts/environment_report.py
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("MRI_EXPLORER_ROOT") or Path(__file__).resolve().parents[1])
OUT_DIR = PROJECT_ROOT / "results" / "validation" / "environment"
LIBRARIES = ("numpy", "scipy", "pandas", "matplotlib", "nibabel", "pydicom", "SimpleITK", "pytest")


def run(cmd: list[str], ok_codes: tuple[int, ...] = (0,)) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30, cwd=PROJECT_ROOT)
        if out.returncode not in ok_codes:
            return None
        return (out.stdout or out.stderr).strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def find_slicer() -> list[str]:
    candidates = []
    for base in (Path.home() / "AppData" / "Local" / "slicer.org", Path("C:/Program Files")):
        if base.is_dir():
            candidates += [str(p) for p in base.glob("Slicer*/Slicer.exe")]
    return candidates


def main() -> int:
    local = PROJECT_ROOT / "Tools" / "dcm2niix" / ("dcm2niix.exe" if os.name == "nt" else "dcm2niix")
    dcm2niix = str(local) if local.exists() else shutil.which("dcm2niix")
    # some dcm2niix versions exit with code 3 after printing their version
    dcm2niix_out = run([dcm2niix, "--version"], ok_codes=(0, 3)) if dcm2niix else None
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "python_executable": str(Path(sys.executable).relative_to(PROJECT_ROOT))
        if Path(sys.executable).is_relative_to(PROJECT_ROOT) else sys.executable,
        "libraries": {name: metadata.version(name) for name in LIBRARIES},
        "dcm2niix": dcm2niix_out.splitlines()[-1] if dcm2niix_out else None,
        "uv": run(["uv", "--version"]),
        "git": run(["git", "--version"]),
        "git_commit": run(["git", "rev-parse", "--short", "HEAD"]),
        "slicer_executables_found": find_slicer(),
        "gpu": run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
        if shutil.which("nvidia-smi") else None,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"environment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWritten: {out.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
