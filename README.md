# MRI-Explorer

An open-source framework for AI-assisted exploratory MRI research, quantitative anatomical analysis and interactive 3D visualization.

> **Research and education only.** MRI-Explorer is not a medical device. It cannot diagnose or exclude any condition, and its outputs may be wrong. Read [DISCLAIMER.md](DISCLAIMER.md) before use.

## Purpose

MRI-Explorer is a reproducible workflow for exploratory research on an individual clinical MRI examination with open tools. It covers three research areas:

1. **Cranial nerve pathway and skull base:** which parts of the trigeminal pathway (brainstem, cisternal segment, Meckel's cave, cavernous sinus, superior orbital fissure, orbital apex, orbit) can be assessed on the available sequences; matched bilateral views; an exploratory left–right asymmetry screen.
2. **Orbital anatomy:** quantitative analysis of the extraocular muscles, orbital fat, optic nerve-sheath complex and globe position, with left–right comparison and a baseline for later examinations.
3. **Brain anatomy and quantitative brain-health indicators:** volumetry and parcellation with SynthSeg, asymmetry, same-session consistency, descriptive reference context and a structured visual review.

These are supported by technical validation of the data before any analysis, interactive 3D Slicer scenes and templates for structured research reporting.

The methodology was developed and technically tested on real clinical MRI data from one examination (see [Testing and validation status](#testing-and-validation-status)). It is published so that others can **inspect, reproduce, adapt and extend the methodology**, and as an educational example of transparent, responsible AI-assisted research. It is not a turnkey product: several steps need dataset-specific input, visual checking and, for any clinical question, specialist expertise.

## Scientific and technical approach

- **Validate before measuring.** DICOM → NIfTI conversion is checked voxel by voxel. Orientation, left–right, geometry, acquired versus displayed resolution, coverage and derived reconstructions (MPRs) are documented before any analysis.
- **Original intensities, documented resampling.** Source files are never modified. All resampling, cropping and registration is explicit and recorded with provenance (inputs checksum, script, git commit, library versions, parameters).
- **Pretrained models only, where they fit.** Validated third-party models (SynthSeg) are used where the data are compatible. Where no suitable model exists, conventional or semi-automatic image processing is used, and the gap is stated as a limitation. No model is trained or fine-tuned.
- **Every result is classified:** *measurement*, *observation*, *hypothesis*, *clinical finding* (only by a qualified professional) or *limitation*.
- **Uncertainty is shown.** Threshold sensitivity (for example f = 0.4/0.5/0.6), same-session consistency between series, SynthSeg robust versus fast mode, and explicit confidence rules.

## Workflow

| Phase | Topic | Main scripts | Automation |
|---|---|---|---|
| 0 | Environment and source integrity | `source_integrity.py`, `environment_report.py` | Automated |
| 1 | Technical validation of all series | `phase1_validate.py`, `phase1_figures.py`, `phase1_report.py` | Automated measurements; coverage and suitability judgements written by you in the config |
| 2 | Cranial-nerve / skull-base exploration | `phase2_*` | Semi-automatic; points, regions and interpretation are manual |
| 3 | Orbit: extraocular muscles, fat, optic nerve, globe position | `phase3_*` | Semi-automatic; seed points and search windows are manual; **experimental** |
| 4 | Brain volumetry and structural review | `phase4_*` + SynthSeg | Segmentation automated (third-party); review, QC and interpretation manual |
| 5 | Integration and reporting | [templates/](templates/) | Manual, using templates |

The step-by-step workflow, including what is automated, what needs individual adaptation and what needs specialist expertise, is in [docs/workflow.md](docs/workflow.md). Script details and the run order are in [Scripts/README.md](Scripts/README.md).

## Supported methods: validated versus experimental

| Method | Status |
|---|---|
| dcm2niix conversion, nibabel / pydicom / SimpleITK I/O | Established third-party tools |
| DICOM ↔ NIfTI voxel-wise and geometric equivalence checks | Project code; deterministic; geometry helpers unit-tested |
| SynthSeg 2.0 robust segmentation and DK parcellation, volumes, QC scores | **Validated third-party method** (Billot et al. 2023). Its validity for a given sequence still needs checking |
| SynthSeg QC evaluated in a separate low-memory process | Project workaround using the official QC weights. Differs slightly from the official run (documented in the script) |
| Volumetry tables, % ICV, asymmetry index, same-session consistency, confidence rules | Project arithmetic on SynthSeg outputs; rules are project conventions |
| Descriptive comparison with a reference sample (IXI SynthSeg fast-mode table) and ENIGMA asymmetry means | Descriptive context only; community table not peer-reviewed; no z-scores or centiles |
| Evans index (automated approximation) | **Experimental** |
| FLAIR "attention aid" clusters | **Experimental**; not a lesion detector |
| Mid-sagittal symmetry plane by self-registration; left–right asymmetry screen | **Experimental** |
| Orbit pipeline (muscle tracking, fat compartments, optic nerve, globe position, crowding, T2 signal ratio) | **Experimental**, semi-automatic. Literature concepts (interzygomatic line, apical crowding index) implemented on MRI without validation |
| Cisternal nerve tracking | **Experimental; did not give reliable results** on the development data. Kept for documentation |
| 3D Slicer scenes | Visualisation only |

## Installation and hardware

Requirements:

- Python 3.12
- [uv](https://github.com/astral-sh/uv)
- [dcm2niix](https://github.com/rordenlab/dcm2niix), for the DICOM → NIfTI conversion
- [3D Slicer](https://www.slicer.org) (optional), for the interactive scenes
- [SynthSeg](https://github.com/BBillot/SynthSeg) (optional), for phase 4. It needs its own Python environment; follow its README.

```
git clone https://github.com/Loes84/MRI-Explorer.git
cd MRI-Explorer
uv sync
uv run pytest            # synthetic tests only; no medical data needed
```

Development and testing were done on a Windows 11 laptop: 6-core CPU, 16 GB RAM, CPU only. Everything runs on CPU.

- SynthSeg robust mode with parcellation needs a lot of memory. On 16 GB RAM, crop the head first without resampling (`phase4_prepare.py`) and compute the QC scores separately (`phase4_synthseg_qc.py`).
- Phase 3 works on a 0.5 mm grid and needs a few GB of RAM.
- The scripts are plain Python and should also run on Linux or macOS. Only the `.bat` launchers are Windows-specific. Other platforms were not tested.

## Applying the framework to a dataset

1. **Use data lawfully and keep it private.** Work only with data you are authorised to use. Keep everything local.
2. **Arrange the folders:**
   ```
   MRI-Explorer/
     DICOM/      the original DICOM export (never modified)
     NIfTI/      dcm2niix output (.nii.gz + .json sidecars)
     config/     dataset-specific configuration (git-ignored)
     results/    all outputs (git-ignored)
   ```
3. **Convert:** `dcm2niix -z y -b y -f %s_%d -o NIfTI DICOM/<study folder>`. The scripts find series through the `SeriesNumber` in the JSON sidecars. If you keep the data outside the repository, set the environment variable `MRI_EXPLORER_ROOT` to the folder that contains `DICOM/`, `NIfTI/`, `config/` and `results/`.
4. **Protect the source:** `uv run python Scripts/source_integrity.py create`, and make `DICOM/` and `NIfTI/` read-only.
5. **Configure:** copy the files you need from `config/examples/` to `config/` (for example `config/phase3.json`). Every value that depends on the individual anatomy or field of view is `null` in the examples. Set it by inspecting the images. A script stops with a clear message if a required value is missing.
6. **Run phase by phase**, check every figure, and record decisions in a research log ([templates/](templates/)).

Dataset-specific inputs are listed in [docs/workflow.md](docs/workflow.md). They include seed points, search windows, points of interest, series roles and reference subgroups. None of them can be transferred between datasets.

## Getting started with an AI research assistant

If you have little programming experience, an AI coding assistant such as [Claude Code](https://claude.com/claude-code) can help you install the tools, understand the scripts and plan the work. This is **optional**: every step can be done without an assistant. An assistant does not replace medical expertise, and any clinical interpretation needs a qualified professional.

1. Install Python 3.12, uv and the assistant. Clone this repository and open a terminal in its folder.
2. Do **not** put medical data in the folder yet. Start the assistant with a first prompt such as:

   ```
   Read CLAUDE.md, README.md and docs/workflow.md. Do not open, list or read any medical
   data (DICOM/, NIfTI/, config/, results/) until I explicitly approve it.
   1. Check which tools are installed (Python, uv, dcm2niix, and optionally 3D Slicer and
      SynthSeg). Tell me what is missing, but do not install anything yet.
   2. Explain the workflow phase by phase in plain language: what is automated, what I must
      decide myself, and what needs a specialist.
   3. Help me draft a research plan from templates/RESEARCH_PLAN.md: objectives, the MRI
      sequences each objective needs, and what probably cannot be assessed.
   4. Explain which steps run only on my computer and which would send data to you.
   ```

3. Review the plan before any analysis. Then decide deliberately whether the assistant may access medical files at all. Running the scripts yourself is local; letting a cloud-based assistant read files, images or outputs sends their content to its provider (see [CLAUDE.md](CLAUDE.md), section 9).

## Claude Code as an optional assistant

This project was developed with [Claude Code](https://claude.com/claude-code) as a programming and research assistant. Its use is optional: every script runs without it. If you use an AI assistant:

- Use [CLAUDE.md](CLAUDE.md), which contains generic project rules for an AI assistant: privacy, medical boundaries, evidence standards and the classification of findings. Adapt it to your project.
- Understand what data the assistant can see. Images and metadata that you show it, or that it reads with tools, are processed by the provider under its terms. Decide what you are comfortable with, and never upload data you are not authorised to share.
- Verify everything. Check references, numbers and code yourself. An assistant can be wrong.

## Launching the 3D Slicer visualisations

Some scripts run **inside** 3D Slicer:

- `phase2_slicer_scene.py`
- `phase2_poi_review.py`
- `phase3_slicer_scene.py`
- `phase4_slicer_atlas.py`

On Windows, set the environment variable `SLICER_EXE` to your `Slicer.exe` and run, for example:

```
launchers\open_slicer_scene.bat phase4_slicer_atlas
```

On other platforms, or manually: `Slicer --python-script Scripts/phase4_slicer_atlas.py`. Set `MRI_EXPLORER_ROOT` to the data folder (by default the repository folder); the launcher keeps it if it is already set. The scenes only load data for display and never save anything. See [launchers/README.md](launchers/README.md).

## Testing and validation status

| Level | What was done | What it shows |
|---|---|---|
| Unit tests (`uv run pytest`) | Synthetic data only: geometry conversions, sphere fit, mirroring, configuration checks, reference-position rules | The tested helper functions behave as specified |
| End-to-end regression on real data | Before release, the generalised scripts were run on the real development examination, with all dataset-specific settings in local configuration files. Their outputs were compared with those of the original research code | **Technical reproduction** (see below) |
| Clinical validation | **None** | — |

Regression results:

- **Reproduced:**
  - Phase 1 (technical validation) and phase 2 (symmetry planes, asymmetry screen, focal measurements, DICOM locator, figures) gave identical numerical results.
  - Phase 4 (volumetry tables, consistency, reference context, Evans index, FLAIR review, point dossier, low-memory SynthSeg QC) also gave identical numerical results.
  - Phase 3 (orbit) gave identical muscle labels and identical measurements when the same registration transforms were used.
- **Fixed during regression:** the per-orbit rigid registration in `phase3_register.py` used SimpleITK's default wall-clock random seed for metric sampling, so repeated runs differed slightly. It now uses a fixed seed and repeated runs are identical. Compared with the earlier unseeded run, registration-dependent quantities differed by up to about 0.3 % for volumes and up to about 3 % for derived fractions and ratios. This is a useful indication of their sensitivity to registration.
- **Ran successfully, compared visually:** the 3D Slicer scenes (load, display, screenshots), and figures whose slice positions are now derived from the configuration instead of fixed values.
- **Not re-run:** SynthSeg itself (third-party). Its existing outputs were used as input.
- **Untested:** other examinations, scanners, field strengths and protocols, and operating systems other than Windows.

Technical reproduction means that the published code does what the original research code did, on the data it was developed with. It does **not** show that the measurements are accurate, that the methods generalise, or that any output has clinical meaning.

## Limitations

- **Developed on one examination.** All experimental methods were tuned and checked visually on a single dataset. They have not been validated on other people, scanners, field strengths or protocols.
- **Sequence dependence.** The pipeline assumes certain inputs:
  - phase 3: 3D isotropic T1 (fat-suppressed and non-fat-suppressed)
  - phase 2: a heavily T2-weighted 3D slab
  - phase 4: 2D FLAIR/T2 plus a 3D T1

  Other protocols need adaptation, and some analyses will be impossible.
- **No ground truth.** Repeated runs and threshold variants measure robustness, not accuracy.
- **Healthy-trained models.** SynthSeg and the evaluated orbit models were trained mainly on non-pathological anatomy. Generalisation to pathology is not established.
- **Reference comparisons are descriptive.** They are not normative modelling, and there is no site calibration.
- **Thick 2D slices and interpolated displays.** Interpolated voxel sizes are not acquired resolution. Small structures, such as cranial nerve branches, often cannot be reliably assessed.
- **No clinical validity** of any kind (see [DISCLAIMER.md](DISCLAIMER.md)).

## Privacy

- MRI data are sensitive personal health data. Process them locally.
- This repository contains **no** medical images, results or personal data. The `.gitignore` is deny-by-default as an extra safeguard, but it does not replace checking every commit yourself (`git status`, `git diff --cached`).
- Never commit `DICOM/`, `NIfTI/`, `results/`, `config/*.json` (dataset-specific configuration), screenshots or reports.
- Before publishing derived work, remember that images, coordinates, measurements, scanner/protocol details, dates and even the choice of research question can reveal information about a person.
- `mriai/dicom_io.py` copies only an allowlist of non-identifying DICOM tags into outputs, and hashes UIDs.

## References

Methods and anatomy references are in [docs/references.md](docs/references.md). The model evaluation is in [docs/model_evaluation.md](docs/model_evaluation.md). Third-party licences are in [THIRD_PARTY.md](THIRD_PARTY.md).

## Licence

MIT ([LICENSE](LICENSE)). Third-party tools, models and data keep their own licences and are not redistributed.
