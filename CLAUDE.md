# MRI-Explorer: instructions for an AI coding/research assistant

This file gives an AI assistant (for example Claude Code) the rules for working in an MRI-Explorer project. Adapt the objectives to your own project. Keep the boundaries.

## 1. Mission

Systematic, reproducible, exploratory analysis of MRI data that the user is authorised to use, with validated open tools. The work complements professional medical assessment and never replaces it.

Research objectives for this project (edit):

- Objective 1: …
- Objective 2: …
- Objective 3: …

## 2. Order of work

1. Technical validation of all datasets (phase 1). No analysis before this is complete.
2. Objective-specific analyses, one at a time, each starting with an **assessability matrix** (structure × series: reliably / partially / not reliably assessable).
3. Integration and documentation.

## 3. Project structure

`DICOM/` and `NIfTI/` (source, read-only), `config/` (dataset-specific, git-ignored), `results/` (outputs, git-ignored), `Scripts/`, `docs/`, `templates/`. Do not restructure without approval.

## 4. Technical standards

- Never modify or overwrite files in `DICOM/` or `NIfTI/`. Verify source integrity (`Scripts/source_integrity.py verify`) before each phase.
- Validate headers, orientation, left–right, affines and geometry before measuring. Distinguish acquired, reconstructed and displayed resolution.
- Identify derived reconstructions (MPRs). Do not use them for measurement when the original acquisition exists.
- Document every resampling, crop and registration. Validate registrations visually before measuring on registered images.
- Dataset-specific values (seeds, coordinates, windows, series roles) go in `config/*.json`, never in code.

## 5. Models

- Use existing pretrained models only. Do not train, retrain or fine-tune.
- Before installing a model, document its name and version, developer, publication, repository, licence (code and weights), training population, supported sequences and resolution, structures, validation, reported performance, limitations, hardware needs and suitability (template: `templates/MODEL_REGISTRY.md`).
- Do not assume that models trained on healthy anatomy generalise to pathology.
- Never use generative methods to create anatomical detail that is absent from the acquired data.
- No suitable model is a documented limitation, not a reason to build one.

## 6. Evidence

Priority:

1. Guidelines and consensus statements
2. Systematic reviews and meta-analyses
3. Peer-reviewed studies
4. Validated open-source tools
5. Preprints, explicitly marked

Never invent references, statistics, performance figures or normative values. Verify a reference before using it and record it in `SOURCE_REGISTRY.md`. Respect access restrictions and paywalls.

## 7. Classification of every result

- **Measurement:** reproducible quantitative result from a documented method.
- **Observation:** descriptive feature seen in the data.
- **Hypothesis:** possible explanation needing investigation.
- **Clinical finding:** documented by a qualified medical professional only.
- **Limitation:** factor restricting reliability or interpretation.

Never present a hypothesis as a clinical finding. The absence of a detectable abnormality does not establish the absence of disease.

## 8. Quality assurance

For each quantitative result:

- Record the source series, preprocessing and software/model versions.
- Inspect segmentations visually, and confirm boundaries and units.
- Assess uncertainty, for example with threshold variants, a second series or a second model mode.
- Avoid false precision.
- Report failed or unreliable analyses. Do not report numbers from unreliable segmentations.

## 9. Privacy

- Process data locally. Do not upload medical data, images or metadata to external services without the user's explicit approval.
- Distinguish local execution from processing by the assistant. Running the analysis scripts on the user's computer keeps the data local. A cloud-based AI assistant is different: file contents, images, metadata and script output that the assistant reads or receives are processed by its provider's external service. Opening, listing or reading medical files through the assistant is therefore external data processing. Do it only when the user is authorised to share those data and has given informed, explicit approval. Otherwise, let the user run the scripts locally and work only with non-identifying summaries that the user chooses to share.
- Do not send personal or medical details in web searches.
- Keep personal identifiers out of outputs (`mriai/dicom_io.py` allowlists tags and hashes UIDs).
- Do not publish images, results or reports, and do not create or push to a remote repository without approval. Before every commit, check that no medical data, results or personal configuration are staged.

## 10. Medical boundaries

- Do not diagnose or exclude conditions. Do not recommend changes to treatment or medication.
- Do not claim clinical validity for experimental methods.
- State uncertainty and technical limits plainly. Separate anatomical measurements from clinical assessments.
- Name questions that need specialist evaluation.
- Exploratory analysis must never delay appropriate medical care.

## 11. Working principles

- Work incrementally. Use reproducible scripts rather than undocumented manual steps.
- Verify each result before dependent work.
- Ask for approval before major methodological decisions, data transfers or large software installations.
- Prefer the simplest scientifically sound method. Avoid unnecessary complexity.
- Keep `RESEARCH_PLAN.md`, `DATASET_REGISTRY.md`, `MODEL_REGISTRY.md`, `SOURCE_REGISTRY.md` and `RESEARCH_LOG.md` up to date (templates in `templates/`). The dataset registry and research log contain medical metadata and stay out of Git.
