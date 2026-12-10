"""Project paths and dataset-specific configuration.

All dataset-specific values (series roles, coordinates, seed points, anatomical search windows, reference-subgroup
parameters) live in JSON files under ``config/``. These files describe *your* scan and are excluded from Git.
Annotated templates are in ``config/examples/``; copy one to ``config/<name>.json`` and fill it in.

A value that is required but still ``null`` stops the script with a message naming the key. Nothing is guessed:
the anatomical values must be determined on the images being analysed (see docs/workflow.md).

Paths:
  ROOT        project root (environment variable MRI_EXPLORER_ROOT, else the repository root)
  DICOM, NIFTI  source data folders (read-only by convention; never written by any script)
  RESULTS     all derived outputs (git-ignored)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("MRI_EXPLORER_ROOT") or Path(__file__).resolve().parents[2])
DICOM = ROOT / "DICOM"
NIFTI = ROOT / "NIfTI"
RESULTS = ROOT / "results"
CONFIG = ROOT / "config"


class ConfigError(SystemExit):
    pass


def load(name: str) -> dict:
    """Read config/<name>.json (for example 'project', 'phase1', 'phase2', 'phase3', 'phase4')."""
    p = CONFIG / f"{name}.json"
    if not p.exists():
        raise ConfigError(f"Missing configuration {p.relative_to(ROOT).as_posix()}. "
                          f"Copy config/examples/{name}.example.json and fill it in for the dataset.")
    return json.loads(p.read_text(encoding="utf-8"))


def require(cfg: dict, dotted_key: str):
    """Return cfg[a][b]... for 'a.b...'; stop with a clear message if the key is missing or null."""
    cur = cfg
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or cur.get(part) is None:
            raise ConfigError(f"Configuration value '{dotted_key}' is not set. It is dataset-specific and must be "
                              "determined on the images being analysed (see docs/workflow.md).")
        cur = cur[part]
    return cur


def project() -> dict:
    p = CONFIG / "project.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def dicom_series_dirs() -> list[Path]:
    """Folders under DICOM/ that directly contain files, optionally restricted by config/project.json:
    {"dicom_study_subdir": "path/inside/DICOM", "dicom_series_glob": "*"}."""
    pc = project()
    base = DICOM / (pc.get("dicom_study_subdir") or "")
    pattern = pc.get("dicom_series_glob") or "*"
    if pc.get("dicom_study_subdir") is not None or pattern != "*":
        cands = [d for d in base.glob(pattern) if d.is_dir()]
    else:
        cands = [d for d in base.rglob("*") if d.is_dir()]
    return sorted(d for d in cands if any(f.is_file() for f in d.iterdir()))


def find_nifti(series_number: int) -> Path:
    """NIfTI file whose dcm2niix JSON sidecar has the given SeriesNumber."""
    for js in NIFTI.glob("*.json"):
        if json.loads(js.read_text(encoding="utf-8")).get("SeriesNumber") == series_number:
            return js.with_name(js.name[: -len(".json")] + ".nii.gz")
    raise FileNotFoundError(f"No NIfTI with SeriesNumber {series_number} in {NIFTI}")


def find_dicom_series(series_number: int) -> Path:
    """DICOM folder whose first readable file has the given SeriesNumber (header only)."""
    import pydicom
    for d in dicom_series_dirs():
        for f in sorted(d.iterdir()):
            if f.is_file():
                try:
                    ds = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=["SeriesNumber"])
                except Exception:
                    break
                if int(getattr(ds, "SeriesNumber", -1)) == series_number:
                    return d
                break
    raise FileNotFoundError(f"No DICOM folder with SeriesNumber {series_number} under {DICOM}")
