# Workflow

This page lists, phase by phase:

- the scripts, in run order;
- what is **automated**;
- what needs **individual adaptation** (values that must be set on the images being analysed);
- what needs **specialist expertise**.

It also marks each method as a validated third-party method or an experimental method developed in this project.

Run all commands from the repository root: `uv run python Scripts/<script>.py`. Outputs go to `results/` (git-ignored).

Legend:

- **A** = automated
- **I** = individual adaptation required
- **S** = specialist expertise needed for interpretation
- **Exp.** = experimental (project method, not validated beyond visual checks on one dataset)

---

## Phase 0: environment and source protection

| Step | Script | A/I/S | Notes |
|---|---|---|---|
| Record the environment | `environment_report.py` | A | OS, Python, libraries, dcm2niix, Slicer, GPU |
| Create the checksum manifest | `source_integrity.py create` | A | Run once, after conversion |
| Verify integrity | `source_integrity.py verify` | A | Before every phase |
| Make the source read-only | your OS | I | e.g. `attrib +R /S DICOM\* NIfTI\*` on Windows |

## Phase 1: technical validation

Config: `config/phase1.json` (from `config/examples/phase1.example.json`).

| Step | Script | A/I/S | Notes |
|---|---|---|---|
| Inventory, stack geometry, voxel-wise DICOM ↔ NIfTI comparison, orientation, resolution, contrast, MPR detection | `phase1_validate.py` | A | Deterministic checks. Geometry helpers are unit-tested |
| QC figures (views, montages, coverage, geometry, histograms) | `phase1_figures.py` | A + I | Choose the coverage planes and series in the config |
| Report (HTML + Markdown) | `phase1_report.py` | A + I | Coverage, suitability, limitations, questions and manual tasks are **your judgements** written in the config |
| Optional: Slicer acquisition-transform check | manual in Slicer | I | Record the observation in `slicer_observation` |

Typical individual inputs: which series are original or derived (MPR), pre/post-contrast pairs, coverage descriptions, the suitability of each series for each objective.

## Phase 2: cranial-nerve and skull-base exploration (Exp.)

Config: `config/phase2.json`.

| Step | Script | A/I/S | Notes |
|---|---|---|---|
| Inter-series alignment check (no registration) | `phase2_alignment_check.py` | A + I | You choose the series pairs and check points |
| Mid-sagittal plane per series (self-registration to the mirror image) | `phase2_symmetry.py` | A | **Exp.** Check the plane visually |
| Matched right / mirrored-left planes | `phase2_bilateral.py`, `phase2_bilateral_views.py` | A + I | Display and measurement helper |
| Voxel-wise left–right asymmetry screen | `phase2_asymmetry.py` | A + I | **Exp.** You define the search boxes. Clusters are prompts for review, not findings |
| Multi-series views at points of interest | `phase2_candidate_views.py` | A + I | Points from the config |
| Half-maximum size of a focal bright structure | `phase2_focal_measure.py` | A + I | **Exp.** |
| Cisternal nerve tracking | `phase2_cisternal_nerve.py` | I | **Exp.; failed on the development data.** Kept for documentation |
| Nearest DICOM image for a coordinate | `phase2_dicom_locator.py` | A | Helps communication with radiologists |
| Slicer exploration scene | `phase2_slicer_scene.py` (inside Slicer) | I + S | Visualisation only |
| Slicer review of one point of interest | `phase2_poi_review.py` (inside Slicer) | I + S | Visualisation for specialist review |

Start with an **assessability matrix** (structure × series: reliably / partially / not reliably assessable). Do not measure structures that cannot be identified reliably. Small nerve branches usually cannot be assessed on routine clinical sequences. Interpretation of any asymmetry or focal signal needs a radiologist.

## Phase 3: orbit (Exp., semi-automatic)

Config: `config/phase3.json`. **Every anatomical value is null in the example and must be set by you.**

| Step | Script | A/I/S | Notes |
|---|---|---|---|
| Head-aligned frame H and 0.5 mm grid | `phase3_frame.py` | A | Uses the mid-sagittal plane from phase 2 (`phase2_symmetry.py`) |
| Globe sphere fit; orbital apex limit | `phase3_globe.py` | A + I | Needs `globe_seed_lat_y_z` and `apex_search` |
| Extraocular muscle tracking (f = 0.4 / 0.5 / 0.6) | `phase3_muscles.py` | A + I | **Exp.** Needs one seed per muscle and side, and `tracking_limits`. Muscles that touch are merged into groups |
| Per-orbit rigid registration of other series | `phase3_register.py` | A + I | Needs `registration_roi`, `orbit_centre_lat_y_z`. Fixed random seed, so reruns are identical. Check the registration visually |
| Optic nerve, fat compartments, cavity, thickness, globe position, crowding, T2 signal ratio | `phase3_measure.py` | A + I | **Exp.** Needs the windows and seeds in the config. Literature concepts (interzygomatic line, apical crowding) applied to MRI without validation |
| Tables, NIfTI label map, figures | `phase3_outputs.py` | A | |
| QC contour figures | `phase3_qc.py <series> <f>` | A | **Inspect every slice.** Do not report numbers from unreliable segmentations |
| Slicer scene | `phase3_slicer_scene.py` (inside Slicer) | I + S | |

Expect to iterate: run, inspect the QC figures, adjust seeds and windows, rerun. Fat-suppressed post-contrast 3D T1 worked best for muscle tracking on the development data. Other protocols may differ. Whether extraocular muscles are enlarged or inflamed is a **clinical** question for an ophthalmologist or radiologist.

## Phase 4: brain volumetry and structural review

Config: `config/phase4.json`. SynthSeg is installed separately in its own environment (see the SynthSeg README). The scripts expect the code in `Tools/SynthSeg` and output folders `results/brain/synthseg/s<series>/` (robust) and `s<series>_fast/` (fast mode).

| Step | Script / command | A/I/S | Notes |
|---|---|---|---|
| Optional crop without resampling (memory) | `phase4_prepare.py <series> i0 i1 j0 j1 k0 k1` | I | Choose the box on the image. Voxel values unchanged |
| SynthSeg 2.0 robust + parcellation | `SynthSeg_predict.py --i <in> --o seg.nii.gz --robust --parc --vol volumes.csv [--resample resampled.nii.gz] --cpu` | A | **Validated third-party method.** Check compatibility with the sequence used |
| SynthSeg QC scores (low-memory) | `phase4_synthseg_qc.py <seg> <out.csv>` (SynthSeg environment) | A | Project workaround with the official QC weights. Small documented difference from the official run |
| Overlay QC figures | `phase4_qc_figures.py` | A + S | **Inspect.** Needs `FreeSurferColorLUT.txt` |
| Volumes, % ICV, asymmetry, consistency | `phase4_volumes.py` | A | Primary vs secondary series as a consistency check |
| SynthSeg fast mode (mode sensitivity) | same command with `--fast --vol` | A | |
| Descriptive reference comparison, Evans index | `phase4_reference_comparison.py` | A + I | You provide the reference table and subgroup. Descriptive only. Evans index **Exp.** |
| Reference table with confidence rules | `phase4_reference_table.py` | A | Confidence rules are project conventions |
| FLAIR/T2 review pages, attention-aid clusters | `phase4_flair_review.py` | A + S | Attention aid **Exp.**, not a lesion detector. Review by a radiologist is needed for any interpretation |
| Overview sheets of the primary 3D T1 | `phase4_structural_overview.py` | A + S | |
| Dossier for one point of interest | `phase4_poi_dossier.py <candidate>` or `--ras x y z` | A + S | Coordinates and nearest DICOM instances, for discussion with a radiologist |
| Slicer brain atlas | `phase4_slicer_atlas.py` (inside Slicer) | I | Visualisation |

## Phase 5: integration and reporting

There is no automatic report generator for the integrated report, because its content is personal. Use the templates in [templates/](../templates/):

- `INTEGRATED_REPORT_TEMPLATE.md`: a structured summary of all phases with the classification of every result.
- `SPECIALIST_SUMMARY_TEMPLATE.md`: a short, neutral summary of questions for a specialist.

Keep reports private. They contain medical information.

## Summary of dataset-specific inputs

| Input | Where | Why it cannot be generic |
|---|---|---|
| Series roles (which series is the 3D T1, FLAIR, etc.) | all configs | Protocols differ |
| Original vs derived series, coverage, suitability | `phase1.json` | Dataset-specific judgements |
| Check points, search boxes, points of interest (scanner RAS) | `phase2.json`, `phase3.json`, `phase4.json` | Depend on head position and anatomy |
| Muscle seeds, tracking limits, apex/rim/fat/optic-nerve windows, registration ROI | `phase3.json` | Depend on anatomy, field of view and image contrast |
| Intensity thresholds (e.g. `rim_search.marrow_threshold`) | `phase3.json` | Scanner- and sequence-specific |
| Crop box for SynthSeg | `phase4_prepare.py` arguments | Field of view |
| Reference table, sex and age band | `phase4.json` | Personal; read locally only |
