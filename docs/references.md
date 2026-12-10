# References

The references used for the methods and the anatomical context of MRI-Explorer. Each one was checked against the publisher, PubMed Central, Europe PMC, arXiv/bioRxiv or the official repository page (December 2026). Unless noted, the check covered the existence of the reference and the specific claim it supports, not necessarily the full text. Preprints and community resources are marked.

Evidence levels:

1. Guideline / consensus statement
2. Systematic review / meta-analysis
3. Peer-reviewed publication
4. Validated open-source tool
5. Preprint, community resource or experimental method

## Tools and methods

| Reference | Identifier | Level | Used for |
|---|---|---|---|
| dcm2niix (Rorden lab) | https://github.com/rordenlab/dcm2niix | 4 | DICOM → NIfTI conversion |
| Billot B, et al. SynthSeg: segmentation of brain MRI scans of any contrast and resolution without retraining. *Med Image Anal* 2023 | arXiv 2107.09559; PMC10154424 | 3 | Contrast-agnostic brain segmentation (phase 4) |
| Billot B, et al. Robust machine learning segmentation for large-scale analysis of heterogeneous clinical brain MRI datasets (SynthSeg+). *PNAS* 2023 | arXiv 2209.02032; PMC9992854 | 3 | Robust mode, automated QC, posterior-based volumes |
| SynthSeg repository (README, licence) | https://github.com/BBillot/SynthSeg | 4 | Installation, options (Apache-2.0) |
| FreeSurfer (SynthSeg documentation; FreeSurferColorLUT) | https://surfer.nmr.mgh.harvard.edu/fswiki · https://github.com/freesurfer/freesurfer | 4 | Label names/colours; tool options |
| IXI dataset | https://brain-development.org/ixi-dataset/ | dataset (CC BY-SA 3.0) | Source population of the optional reference table |
| SynthSeg fast-mode volumes of IXI (neurodesk/neurocontainers, `recipes/synthseg/`) | https://github.com/neurodesk/neurocontainers | 5 (community, not peer-reviewed) | Optional descriptive reference sample |

## Brain volumetry context

| Reference | Identifier | Level | Used for |
|---|---|---|---|
| Guadalupe T, et al. Human subcortical brain asymmetries in 15,847 people. *Brain Imaging Behav* 2017;11(5) | 10.1007/s11682-016-9629-z; PMC5540813 | 3 | Population mean subcortical asymmetry indices (Table 2), coded in `phase4_reference_comparison.py` |
| Kong XZ, et al. Mapping cortical brain asymmetry in 17,141 healthy individuals (ENIGMA). *PNAS* 2018;115(22):E5154-63 | 10.1073/pnas.1718418115; PMC5984496 | 3 | Cortical asymmetry context (abstract checked) |
| Kong XZ, Postema MC, Guadalupe T, et al. Mapping brain asymmetry in health and disease through the ENIGMA consortium. *Hum Brain Mapp* 2022;43(1):167-181 | 10.1002/hbm.25033; PMC8675409 | 2 | Direction of typical subcortical asymmetries |
| Bethlehem RAI, et al. Brain charts for the human lifespan. *Nature* 2022 | 10.1038/s41586-022-04554-y | 3 | Normative modelling context; need for site calibration |
| Rutherford S, et al. Charting brain growth and aging at high spatial precision. *eLife* 2022 | https://elifesciences.org/articles/72904 | 3 | Regional normative models (FreeSurfer-based) |
| Ruigrok AN, et al. A meta-analysis of sex differences in human brain structure. *Neurosci Biobehav Rev* 2014;39:34-50 | 10.1016/j.neubiorev.2013.12.004; PMC3969295 | 2 | Sex differences in global volumes |
| Vågberg M, Granåsen G, Svenningsson A. Brain parenchymal fraction in healthy adults: a systematic review. *PLoS One* 2017;12(1):e0170018 | 10.1371/journal.pone.0170018; PMC5240949 | 2 | Method dependence of brain fractions |
| Brix MK, Westman E, Simmons A, et al. The Evans' Index revisited. *Eur J Radiol* 2017;95:28-32 | 10.1016/j.ejrad.2017.07.013 | 3 | Evans index definition and age dependence (abstract checked) |

## Orbit

| Reference | Identifier | Level | Used for |
|---|---|---|---|
| Rana K, et al. Normal extraocular muscle dimensions on 3 T MRI. *Int Ophthalmol* 2022 | 10.1007/s10792-022-02407-1 | 3 | Indicative muscle diameter context (abstract checked) |
| Schmidt P, et al. Globe position measured from the interzygomatic line on MRI (SHIP). *PLoS ONE* 2019 | 10.1371/journal.pone.0211817 | 3 | Globe position method (abstract checked) |
| Barrett L, et al. Optic nerve dysfunction in thyroid eye disease: CT muscular index. *Radiology* 1988 | 10.1148/radiology.167.2.3357962 | 3 | Apex crowding concept (CT; thresholds not transferable to MRI) |
| Gonçalves AC, et al. Apical crowding index (CT). *AJNR* 2012 | 10.3174/ajnr.a3029 | 3 | Area-based crowding at fixed distances behind the interzygomatic line (CT; cut-offs not transferable) |
| EOM signal-intensity ratio methods (review) | 10.3389/fendo.2022.991588 | 2 | T2 signal ratio relative to temporalis (concept) |
| TOM500 dataset, *Scientific Data* 2025 | 10.1038/s41597-025-04427-9 | 3 (dataset) | Orbit model evaluation |
| A-eye, *PLOS ONE* 2026; weights on Zenodo | 10.1371/journal.pone.0352257; 10.5281/zenodo.21242699 | 3 / 4 | Orbit model evaluation |

## Trigeminal pathway and skull base (anatomy and imaging context)

| Reference | Identifier | Level | Used for |
|---|---|---|---|
| Pictorial review of Meckel's cave. *Insights into Imaging* | 10.1007/s13244-018-0604-7 | 3 (review) | Anatomy of Meckel's cave and ganglion |
| Meckel's cave imaging review | PMC6108963 | 3 (review) | Appearance of the cave and ganglion |
| Imaging spectrum of cavernous sinus lesions. *RadioGraphics* 2019 | 10.1148/rg.2019180122 | 3 (review) | Normal nerves are often not visible in the cavernous sinus |
| Imaging the trigeminal nerve (review, 2010) | PubMed 20227216 | 3 (review) | Imaging approach along the pathway |
| Trigeminal neuropathy imaging review. *RadioGraphics* 1995 | 10.1148/radiographics.15.4.7569130 | 3 (review) | Segments of the pathway |
| Radiopaedia: trigeminal nerve; cavernous sinus; facial nerve | radiopaedia.org | educational | Navigation aid only |

## Model surveys (no usable public model found)

| Reference | Identifier | Level | Notes |
|---|---|---|---|
| Zhang et al., SEVB-Net. *Front Neurosci* 2023 | 10.3389/fnins.2023.1265032 | 3 | Trigeminal segmentation; no public weights found |
| Cisternal trigeminal segmentation 3D U-Net. *Int J Biomed Imaging* 2025 | PMC11847612 | 3 | Availability not established |
| CNTSeg-v2 | arXiv 2505.02385 | 5 (preprint) | Diffusion MRI only |
