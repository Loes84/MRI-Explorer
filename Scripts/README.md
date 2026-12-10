# Scripts

Run the scripts from the repository root with the project environment: `uv run python Scripts/<script>.py`. Scripts marked *(Slicer)* run inside 3D Slicer (see [../launchers/README.md](../launchers/README.md)). All dataset-specific settings come from `config/<phase>.json` (copy from `config/examples/`). All outputs go to `results/`.

The full workflow, including automated versus manual steps and validated versus experimental methods, is in [../docs/workflow.md](../docs/workflow.md).

## Shared code and tests

| Path | Content |
|---|---|
| `mriai/config.py` | Paths (`MRI_EXPLORER_ROOT`), config loading, `require()` for dataset-specific values, series lookup through the dcm2niix sidecars |
| `mriai/geometry.py` | Pure geometry helpers (DICOM LPS ↔ NIfTI RAS, affines, stack geometry); unit-tested |
| `mriai/dicom_io.py` | DICOM header reading with an allowlist of non-identifying tags; UIDs are hashed |
| `mriai/provenance.py` | Provenance record (inputs manifest hash, script, git commit, library versions, parameters) |
| `tests/` | `uv run pytest`. Synthetic data only |

## Phase 0: environment and integrity

| Script | Purpose |
|---|---|
| `environment_report.py` | Records OS, Python, libraries, dcm2niix, Slicer and GPU → `results/validation/environment/` |
| `source_integrity.py create / verify / readonly-status` | SHA-256 manifest of `DICOM/` and `NIfTI/` (never overwritten) and re-verification |

## Phase 1: technical validation (`config/phase1.json`)

```
uv run python Scripts/phase1_validate.py
uv run python Scripts/phase1_figures.py
uv run python Scripts/source_integrity.py verify --record results/validation/phase1_integrity.json
uv run python Scripts/phase1_report.py
```

| Script | Purpose |
|---|---|
| `phase1_validate.py` | Inventory, stack geometry, voxel-wise DICOM ↔ NIfTI equivalence, readers, sidecar, resolution, contrast, MPR detection, optional Slicer-transform check |
| `phase1_figures.py` | Orthogonal views, montages, coverage, geometry, resolution and histogram figures |
| `phase1_report.py` | Self-contained HTML report and Markdown summary of the technical validation |

## Phase 2: cranial nerve / skull base (`config/phase2.json`)

| Script | Purpose |
|---|---|
| `phase2_alignment_check.py` | Visual inter-series alignment figures (no registration) |
| `phase2_symmetry.py` | Mid-sagittal plane per series by self-registration to the mirror image |
| `phase2_bilateral.py`, `phase2_bilateral_views.py` | Matched right / mirrored-left plane sampling and figures |
| `phase2_asymmetry.py` | Exploratory voxel-wise left–right asymmetry screen in the configured search boxes |
| `phase2_candidate_views.py` | Multi-series matched views at configured points |
| `phase2_focal_measure.py` | Half-maximum size of a focal bright structure in native slices, with QC figure |
| `phase2_cisternal_nerve.py` | Experimental cisternal-nerve tracking (unreliable on the development data; kept for documentation) |
| `phase2_dicom_locator.py` | Nearest DICOM image/row/column for a scanner coordinate |
| `phase2_slicer_scene.py` *(Slicer)* | Exploration scene: three layouts, mirrored views, crosshair navigation |
| `phase2_poi_review.py` *(Slicer)* | Review scene for one point of interest with a mirrored contralateral side |

## Phase 3: orbit (`config/phase3.json`; experimental, semi-automatic)

Run in this order: `phase3_frame.py` → `phase3_globe.py` → `phase3_muscles.py` → `phase3_register.py` → `phase3_measure.py` → `phase3_outputs.py`. Use `phase3_qc.py <series> <f>` after `phase3_muscles.py`, and repeat with adjusted seeds and windows until the contours are anatomically correct.

| Script | Purpose |
|---|---|
| `phase3_frame.py` | Head-aligned frame H and 0.5 mm analysis grid (cached resampled copies; originals untouched) |
| `phase3_globe.py` | Globe sphere fit; orbital apex limit |
| `phase3_muscles.py` | Extraocular muscle tracking from seeds at thresholds f = 0.4 / 0.5 / 0.6 |
| `phase3_register.py` | Rigid per-orbit registration of other series to the muscle series |
| `phase3_measure.py` | Optic nerve, fat compartments, cavity, thickness profiles, globe position, apex crowding, T2 signal ratio, distances to points of interest |
| `phase3_outputs.py` | Bilateral tables, NIfTI label map + Slicer colour table, figures |
| `phase3_qc.py` | Coronal / axial / sagittal QC contour figures |
| `phase3_slicer_scene.py` *(Slicer)* | Orbit segmentation scene |

## Phase 4: brain (`config/phase4.json`)

SynthSeg runs in its own environment (see its README). The scripts expect `results/brain/synthseg/s<series>/` (robust: `seg.nii.gz`, `volumes.csv`, `qc.csv`, optionally `resampled.nii.gz`) and `s<series>_fast/` (fast mode: `volumes.csv`, `seg.nii.gz`).

| Script | Purpose |
|---|---|
| `phase4_prepare.py` | Optional head crop without resampling (memory); identical voxel values checked |
| `phase4_synthseg_qc.py` | Official SynthSeg QC network evaluated separately (run with the SynthSeg environment) |
| `phase4_qc_figures.py` | Segmentation overlays in three planes per series |
| `phase4_volumes.py` | Aggregates, bilateral tables, % ICV, same-session consistency |
| `phase4_reference_comparison.py` | Robust vs fast mode; descriptive reference-sample comparison; asymmetry context (ENIGMA); automated Evans index |
| `phase4_reference_table.py` | Reference table with brief textbook functions, confidence and asymmetry rules |
| `phase4_flair_review.py` | Matched-plane FLAIR / T2 / 3D T1 pages and FLAIR attention-aid crops |
| `phase4_structural_overview.py` | Overview sheets of the primary 3D T1 |
| `phase4_poi_dossier.py` | Dossier for one point: coordinates, nearest DICOM instances, labels, native crops |
| `phase4_slicer_atlas.py` *(Slicer)* | Brain atlas: selectable structures, reference table, points of interest |

## Rules

- Scripts never write to `DICOM/` or `NIfTI/`.
- No dataset-specific values (identifiers, coordinates, seeds, findings, dates) in code. They belong in `config/`, which is git-ignored.
- Only allowlisted, non-identifying DICOM tags are written to outputs.
- Every derived output carries a provenance record.
