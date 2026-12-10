# Medical disclaimer

MRI-Explorer is software for **exploratory research and education**.

- It is **not a medical device** and **not a clinically validated diagnostic tool**.
- It **cannot diagnose or exclude** any disease or condition. A normal-looking result does not mean that disease is absent.
- It **does not replace assessment** by a qualified medical professional (for example a radiologist, neurologist or ophthalmologist). Do not delay or change medical care because of anything this software produces.
- It **may produce inaccurate segmentations, measurements, visualisations or interpretations**. Several methods in this repository are experimental. They were developed and checked visually on a single dataset and have not been validated on other people, scanners or protocols (see [docs/workflow.md](docs/workflow.md)).
- Third-party models such as SynthSeg were validated by their authors on their own data. That validation does not automatically carry over to other scans, sequences or anatomy, and especially not to pathological anatomy.
- Comparisons with reference samples are descriptive. They are not normative percentiles, z-scores or clinical cut-offs.

Treat every output as a research **measurement**, **observation** or **hypothesis**, never as a clinical finding. Only qualified professionals can make clinical findings.

The software is provided "as is", without warranty of any kind (see [LICENSE](LICENSE)). You are responsible for how you use it and for protecting any medical data you process with it.
