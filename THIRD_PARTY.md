# Third-party software, models and data

MRI-Explorer redistributes **no** third-party code, model weights, look-up tables or datasets. Install or download each item yourself from its official source and comply with its licence. Licence information was checked in December 2026. Licences can change, so check the official source before use.

## Python dependencies (installed by `uv sync`)

| Package | Licence (from package metadata) | Source |
|---|---|---|
| numpy | BSD-3-Clause (bundled parts: 0BSD, MIT, Zlib, CC0-1.0) | https://numpy.org |
| scipy | BSD-3-Clause | https://scipy.org |
| pandas | BSD-3-Clause | https://pandas.pydata.org |
| matplotlib | Matplotlib licence (PSF-based) | https://matplotlib.org |
| nibabel | MIT | https://nipy.org/nibabel |
| pydicom | MIT | https://pydicom.github.io |
| SimpleITK | Apache-2.0 | https://simpleitk.org |
| pytest | MIT | https://pytest.org |

Transitive dependencies (pillow, contourpy, fonttools, kiwisolver, packaging, python-dateutil and others) use permissive licences: MIT, BSD, Apache-2.0, MIT-CMU or PSF-2.0. See `uv.lock` for the exact set.

## External tools (not included; install separately)

| Tool | Used for | Licence | Official source |
|---|---|---|---|
| dcm2niix | DICOM → NIfTI conversion (before using this repository) | BSD-style; see its licence file | https://github.com/rordenlab/dcm2niix |
| 3D Slicer | Interactive visualisation (`*_slicer_*.py` scripts run inside Slicer) | Slicer licence (BSD-style) | https://www.slicer.org |
| uv | Python environment management | Apache-2.0 / MIT | https://github.com/astral-sh/uv |

## Models (not included; download yourself)

| Model | Used for | Licence | Official source | Notes |
|---|---|---|---|---|
| SynthSeg 2.0 / SynthSeg+ (robust) | Brain segmentation, DK parcellation, ICV, QC (phase 4) | Code: Apache-2.0 | https://github.com/BBillot/SynthSeg | Get the weights through the links in the SynthSeg README. If those links are unavailable, use the SynthSeg model files distributed with FreeSurfer (FreeSurfer licence terms apply). Weights are **not** redistributed here. |
| A-eye (orbit, T1w) | Evaluated, not used | Weights: academic non-commercial only | https://github.com/Medical-Image-Analysis-Laboratory/a-eye | See [docs/model_evaluation.md](docs/model_evaluation.md) |
| TOM500 nnU-Net (orbit, coronal T2) | Evaluated, not used | As stated on the model card | https://huggingface.co/MIC-DKFZ/nnUNet_tom500 | See [docs/model_evaluation.md](docs/model_evaluation.md) |

## Look-up tables and reference data (not included; download yourself)

| Item | Used for | Licence | Official source |
|---|---|---|---|
| `FreeSurferColorLUT.txt` | Label names and colours (phase 4 QC figures, dossier, Slicer atlas). Place it in `results/brain/atlas/`. | Part of FreeSurfer (FreeSurfer licence) | https://github.com/freesurfer/freesurfer |
| IXI-derived SynthSeg 2.0 fast-mode volume table (optional) | Descriptive reference-sample context (`phase4_reference_comparison.py`) | Community-derived table from IXI data. IXI data are CC BY-SA 3.0. The table is **not peer-reviewed**. | IXI: https://brain-development.org/ixi-dataset/ · table: neurodesk/neurocontainers repository, `recipes/synthseg/` (https://github.com/neurodesk/neurocontainers) |

The ENIGMA subcortical asymmetry means coded in `phase4_reference_comparison.py` are published summary values cited from Guadalupe et al. 2017 (see [docs/references.md](docs/references.md)). They are reproduced as literature values with attribution. No ENIGMA data are included.

## Licence of this repository

The code and documentation of MRI-Explorer are released under the MIT licence ([LICENSE](LICENSE)). The MIT licence is compatible with the permissive licences of the dependencies listed above. Because the third-party items are not redistributed, their licence terms apply to you directly when you download them.
