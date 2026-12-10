# Model evaluation

Before using any specialised model, MRI-Explorer documents its source, licence, training data, supported inputs, validation and limitations (template: [templates/MODEL_REGISTRY.md](../templates/MODEL_REGISTRY.md)). Only pretrained models are used: there is no training or fine-tuning. The table summarises the evaluation made during development (December 2026). Re-check availability and licences before use.

| Candidate | Domain | Findings | Decision in MRI-Explorer |
|---|---|---|---|
| **SynthSeg 2.0 / SynthSeg+ (robust)** | Brain segmentation, DK parcellation, ICV, QC | GitHub BBillot/SynthSeg, Apache-2.0. Contrast- and resolution-agnostic by design (synthetic training). Needs a separate TensorFlow environment (the development setup used Python 3.8 and CPU TensorFlow). Robust mode with parcellation needs a lot of RAM: crop without resampling and compute QC in a separate process on 16 GB machines | **Adopted** for phase 4. Check the 3D T1 contrast, coverage and QC scores |
| SynthSeg PyTorch port (DIPY, development version) | Brain segmentation | Same weights; no parcellation, QC, robust mode or ICV at the time of evaluation; unreleased | Fallback only |
| FastSurfer | Brain segmentation, surfaces | Apache-2.0; Docker or WSL recommended on Windows; surface stream needs a FreeSurfer licence; trained on MPRAGE-type T1 | Not used |
| FreeSurfer 7.x (recon-all, recon-all-clinical, SAMSEG, WMH-SynthSeg) | Surfaces, thickness, lesions | Linux/macOS (WSL on Windows); licence registration required | Optional extension (for example cortical thickness) |
| LST-AI | MS lesion segmentation (T1 + FLAIR) | MS-specific; expects a suitable FLAIR | Not used |
| **A-eye** | Orbit (T1w: lens, globe, optic nerve, four recti, intra- and extraconal fat) | Peer-reviewed (PLOS ONE 2026); weights public on Zenodo (nnU-Net v1); trained on healthy volunteers at 1.5 T; **weights licensed for academic non-commercial use only** | Evaluated, not used. Optional, if your use complies with the licence |
| **TOM500 nnU-Net** (MIC-DKFZ) | Orbit (coronal 2D T2 TSE, not fat-suppressed: SR + levator, LR, MR, IR, SO, optic nerve, orbital fat, lacrimal gland, eyeball) | Hugging Face model card; nnU-Net v2; trained on thyroid-eye-disease patients from a single centre at 3 T; internal cross-validation only | Evaluated, not used. Requires matching coronal T2 TSE input |
| SEVB-Net; cisternal trigeminal 3D U-Net; MRA-based trigeminal/vessel model; CNTSeg-v2 | Trigeminal nerve | No public weights, availability not established, or wrong modality (MRA, diffusion) | Not usable. Trigeminal structures are examined semi-manually in 3D Slicer |
| Other orbital models (TED-specific STIR models, TED-Net, CMAST) | Orbit | No public weights found (CMAST: code only) | Not usable |

Notes:

- A model trained on healthy anatomy cannot be assumed to work on pathological anatomy, such as enlarged extraocular muscles. A model trained on one sequence cannot be assumed to work on another.
- No validated, publicly available model for cranial-nerve segmentation on routine clinical MRI was found. This is recorded as a research limitation, not as a reason to train one.
- The semi-automatic orbit pipeline in `Scripts/phase3_*` exists because no suitable model matched the development data. It is **experimental** (see [workflow.md](workflow.md)).
