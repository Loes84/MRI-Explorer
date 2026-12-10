"""Create and verify SHA-256 checksums of the original (source) datasets.

Source datasets are DICOM/ and NIfTI/ under the project root. They are never
modified; this script only reads them.

Usage (from the project root):
    python Scripts/source_integrity.py create   # writes the manifest (refuses to overwrite)
    python Scripts/source_integrity.py verify   # re-hashes and compares to the manifest
    python Scripts/source_integrity.py readonly-status

The manifest uses the GNU `sha256sum` format ("<hash>  <relative path>") so it
can also be checked independently with `sha256sum -c` from the project root.

Standard library only, so it runs even without the project environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("MRI_EXPLORER_ROOT") or Path(__file__).resolve().parents[1])
SOURCE_DIRS = ("DICOM", "NIfTI")
MANIFEST = PROJECT_ROOT / "results" / "validation" / "checksums" / "source_files.sha256"
CHUNK = 1024 * 1024


def iter_source_files() -> list[Path]:
    files: list[Path] = []
    for name in SOURCE_DIRS:
        base = PROJECT_ROOT / name
        if not base.is_dir():
            raise SystemExit(f"Source directory missing: {base}")
        files.extend(p for p in base.rglob("*") if p.is_file())
    return sorted(files, key=lambda p: p.relative_to(PROJECT_ROOT).as_posix())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def create() -> int:
    if MANIFEST.exists():
        print(f"Manifest already exists, refusing to overwrite: {rel(MANIFEST)}")
        return 1
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    files = iter_source_files()
    lines = [f"{sha256(p)}  {rel(p)}" for p in files]
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    total = sum(p.stat().st_size for p in files)
    print(f"Created {rel(MANIFEST)}: {len(files)} files, {total / 1e6:.1f} MB, "
          f"{datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    return 0


def verify(record: Path | None = None) -> int:
    if not MANIFEST.exists():
        print("No manifest found; run 'create' first.")
        return 1
    expected: dict[str, str] = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, path = line.split("  ", 1)
            expected[path] = digest
    current = {rel(p): p for p in iter_source_files()}
    missing = sorted(set(expected) - set(current))
    extra = sorted(set(current) - set(expected))
    changed = sorted(p for p in set(expected) & set(current) if sha256(current[p]) != expected[p])
    for label, items in (("MISSING", missing), ("UNEXPECTED", extra), ("CHANGED", changed)):
        for item in items:
            print(f"{label}: {item}")
    ok = not (missing or extra or changed)
    detail = (f"{len(expected)} files in manifest, {len(current)} on disk, {len(changed)} changed, "
              f"{len(missing)} missing, {len(extra)} unexpected")
    print(f"{'OK' if ok else 'FAILED'}: {detail}")
    if record is not None:
        n_ro = sum(1 for p in current.values() if not os.stat(p).st_mode & stat.S_IWRITE)
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({
            "status": "PASS" if ok else "FAIL", "detail": detail,
            "readonly": f"{n_ro}/{len(current)} source files read-only",
            "verified_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "changed": changed, "missing": missing, "unexpected": extra}, indent=1), encoding="utf-8")
        print(f"Recorded: {rel(record)}")
    return 0 if ok else 2


def readonly_status() -> int:
    files = iter_source_files()
    writable = [rel(p) for p in files if os.stat(p).st_mode & stat.S_IWRITE]
    for item in writable:
        print(f"WRITABLE: {item}")
    print(f"{len(files) - len(writable)}/{len(files)} source files are read-only")
    return 0 if not writable else 3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("create", "verify", "readonly-status"))
    parser.add_argument("--record", type=Path, help="verify only: write the result as JSON to this path "
                        "(must be outside DICOM/ and NIfTI/)")
    args = parser.parse_args()
    if args.command == "verify":
        record = None
        if args.record:  # relative paths are taken relative to the project root (MRI_EXPLORER_ROOT)
            record = (args.record if args.record.is_absolute() else PROJECT_ROOT / args.record).resolve()
        if record and record.is_relative_to(PROJECT_ROOT.resolve()) and \
                record.relative_to(PROJECT_ROOT.resolve()).parts[:1] in [(d,) for d in SOURCE_DIRS]:
            raise SystemExit("Refusing to write inside a source directory.")
        return verify(record)
    return {"create": create, "readonly-status": readonly_status}[args.command]()


if __name__ == "__main__":
    sys.exit(main())
