"""Phase 4: anatomical reference table (name, brief function, volume, % ICV, asymmetry, confidence).

Inputs: results/brain/results/{bilateral_structures,cortical_parcels,aggregates,qc_scores}.csv and
asymmetry_reference.csv (fast-mode asymmetries, reference-sample and ENIGMA context; from phase4_reference_comparison.py)
Output: results/brain/results/reference_table.csv (also loaded by the Slicer atlas)
Functions are brief, general textbook descriptions of typical roles; they are not inferences about the
individual. Confidence rules are defined below and documented in the report.
Usage: uv run python Scripts/phase4_reference_table.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mriai import config as C  # noqa: E402

RES = C.ROOT / "results" / "brain" / "results"

FUNC = {
    "cerebral white matter": "Myelinated fibre connections between cortical areas and deeper structures",
    "cerebral cortex": "Outer grey-matter layer; perception, movement, language and higher-order processing",
    "lateral ventricle": "CSF-filled cavity in each hemisphere",
    "inferior lateral ventricle": "Temporal horn of the lateral ventricle, adjacent to the hippocampus",
    "cerebellum white matter": "Fibre connections of the cerebellum",
    "cerebellum cortex": "Coordination, motor learning, timing; also contributes to non-motor functions",
    "thalamus": "Relay and integration hub between cortex and subcortical/sensory pathways",
    "caudate": "Basal ganglia nucleus; action selection, learning, goal-directed behaviour",
    "putamen": "Basal ganglia nucleus; motor control and habit learning",
    "pallidum": "Basal ganglia output/relay nucleus regulating movement",
    "hippocampus": "Medial temporal structure involved in forming episodic memories and spatial navigation",
    "amygdala": "Medial temporal nuclei involved in emotional processing and salience",
    "accumbens area": "Ventral striatum; reward and motivation",
    "ventral DC": "Composite label: hypothalamus, mammillary bodies, substantia nigra, red nucleus and tracts",
    "brain-stem": "Midbrain, pons and medulla; cranial-nerve nuclei, vital autonomic centres, long tracts",
}
CTX_FUNC = {
    "bankssts": "Banks of the superior temporal sulcus; auditory/language and social perception",
    "caudalanteriorcingulate": "Cingulate cortex; performance monitoring and motor control",
    "caudalmiddlefrontal": "Dorsolateral frontal; attention, eye movements, working memory",
    "cuneus": "Medial occipital; early visual processing",
    "entorhinal": "Medial temporal gateway to the hippocampus; memory",
    "fusiform": "Ventral temporal-occipital; object and face recognition",
    "inferiorparietal": "Parietal association cortex; attention, spatial and language processing",
    "inferiortemporal": "Ventral temporal; visual object recognition",
    "isthmuscingulate": "Posterior cingulate isthmus; memory and spatial orientation",
    "lateraloccipital": "Lateral occipital; visual object processing",
    "lateralorbitofrontal": "Orbitofrontal; valuation and decision-making",
    "lingual": "Medial occipital; visual processing",
    "medialorbitofrontal": "Ventromedial frontal; valuation and emotion regulation",
    "middletemporal": "Lateral temporal; language, semantic and motion processing",
    "parahippocampal": "Medial temporal; scene and contextual memory",
    "paracentral": "Medial sensorimotor cortex (leg/foot)",
    "parsopercularis": "Inferior frontal gyrus; speech production (left), inhibitory control",
    "parsorbitalis": "Inferior frontal gyrus, orbital part; semantic processing",
    "parstriangularis": "Inferior frontal gyrus; language processing",
    "pericalcarine": "Primary visual cortex surrounding the calcarine sulcus",
    "postcentral": "Primary somatosensory cortex",
    "posteriorcingulate": "Posterior cingulate; default-mode network, memory",
    "precentral": "Primary motor cortex",
    "precuneus": "Medial parietal; self-referential processing, visuospatial imagery",
    "rostralanteriorcingulate": "Anterior cingulate; emotion and autonomic regulation",
    "rostralmiddlefrontal": "Dorsolateral prefrontal; working memory and executive control",
    "superiorfrontal": "Superior frontal gyrus; executive and motor planning functions",
    "superiorparietal": "Superior parietal; visuospatial attention and sensorimotor integration",
    "superiortemporal": "Superior temporal gyrus; auditory and speech perception",
    "supramarginal": "Inferior parietal; phonological and somatosensory integration",
    "frontalpole": "Frontal pole; higher-order planning (small region)",
    "temporalpole": "Temporal pole; semantic and social processing",
    "transversetemporal": "Heschl's gyrus; primary auditory cortex",
    "insula": "Insular cortex; interoception, taste, salience",
}
# SynthSeg QC class used for each structure ("-" = no dedicated QC class)
QC_CLASS = {"cerebral white matter": "general white matter", "cerebral cortex": "general grey matter",
            "lateral ventricle": "general csf", "inferior lateral ventricle": "general csf",
            "cerebellum white matter": "cerebellum", "cerebellum cortex": "cerebellum", "thalamus": "thalamus",
            "putamen": "putamen+pallidum", "pallidum": "putamen+pallidum", "hippocampus": "hippocampus+amygdala",
            "amygdala": "hippocampus+amygdala", "brain-stem": "brainstem"}


def rd(name):
    return list(csv.DictReader(open(RES / name)))


def confidence(qc, cons, small, composite):
    """High: dedicated QC >= 0.80 and primary-secondary total within 5 %, not small/composite.
    Low: primary-secondary total differs > 10 % (structures) or > 15 % (cortical parcels: applied by caller via cons).
    Otherwise moderate."""
    if abs(cons) > 10:
        return "low"
    if qc is not None and qc >= 0.80 and abs(cons) <= 5 and not small and not composite:
        return "high"
    return "moderate"


def asym_note(a10, a12):
    """Asymmetry is called 'consistent' only if primary and secondary agree in direction and its magnitude exceeds the
    primary-secondary difference in the asymmetry index itself. Below 2 % in both series: approximately symmetric."""
    if abs(a10) < 2 and abs(a12) < 2:
        return "approximately symmetric (<2 %)"
    if (a10 > 0) != (a12 > 0) or abs(a10) <= abs(a10 - a12):
        return "not distinguishable from method variability"
    return "L > R" if a10 > 0 else "R > L"


POP_DIR = {"thalamus": "L > R", "putamen": "L > R", "pallidum": "L > R", "hippocampus": "R > L",
           "amygdala": "R > L", "accumbens area": "R > L", "caudate": "R > L"}  # ENIGMA (Guadalupe 2017)


def mode_check(note, f10, f12):
    """A direction is kept only if SynthSeg fast mode (primary and secondary) agrees."""
    if note not in ("L > R", "R > L"):
        return note
    want = 1 if note == "L > R" else -1
    if all((x > 0) == (want > 0) for x in (f10, f12)):
        return note
    return "direction depends on SynthSeg mode: not interpretable"


def main():
    asr = {r["structure"]: r for r in rd("asymmetry_reference.csv")}
    qc = {k: float(v) for k, v in rd("qc_scores.csv")[0].items() if k != "series"}
    out = []
    for r in rd("bilateral_structures.csv"):
        n = r["structure"]
        q = qc.get(QC_CLASS.get(n, ""), None)
        small = "small" in r["flags"]
        comp = "composite" in r["flags"]
        a10, a12 = float(r["sym_pct"]), float(r["q_sym_pct"])
        ar = asr.get(n)
        note = asym_note(a10, a12)
        ctx = ""
        if ar:
            note = mode_check(note, float(ar["p_fast_sym_pct"]), float(ar["q_fast_sym_pct"]))
            ctx = (f"fast mode primary/secondary {float(ar['p_fast_sym_pct']):+.0f}/{float(ar['q_fast_sym_pct']):+.0f} %; "
                   f"reference age/sex subgroup central 90 % {float(ar['ref_sub_p5']):+.0f} to {float(ar['ref_sub_p95']):+.0f} %")
            if n in POP_DIR:
                ctx += f"; ENIGMA population mean {POP_DIR[n]}"
        out.append(dict(group="tissue/ventricle" if n in ("cerebral white matter", "lateral ventricle",
                                                          "inferior lateral ventricle", "cerebral cortex")
                        else ("cerebellum" if "cerebellum" in n else "subcortical"),
                        structure=n, function=FUNC[n],
                        left_cm3=f"{float(r['left']):.2f}", right_cm3=f"{float(r['right']):.2f}",
                        total_cm3=f"{float(r['total']):.2f}", pct_icv=f"{float(r['pct_icv']):.2f}",
                        sym_pct_L_minus_R=f"{a10:+.1f}", q_sym_pct=f"{a12:+.1f}",
                        asymmetry=note, asymmetry_context=ctx,
                        qc_score=f"{q:.2f}" if q is not None else "-",
                        p_vs_q_pct=f"{float(r['p_vs_q_total_pct']):+.1f}",
                        confidence=confidence(q, float(r["p_vs_q_total_pct"]), small, comp),
                        notes=r["flags"]))
    agg = {r["measure"]: r for r in rd("aggregates.csv")}
    bs = agg["Brainstem"]
    p = int(C.require(C.load("phase4"), "series.primary"))
    out.append(dict(group="subcortical", structure="brain-stem", function=FUNC["brain-stem"], left_cm3="",
                    right_cm3="", total_cm3=bs[f"s{p}_cm3"], pct_icv=bs["p_pct_icv"], sym_pct_L_minus_R="",
                    q_sym_pct="", asymmetry="midline", asymmetry_context="", qc_score=f"{qc['brainstem']:.2f}",
                    p_vs_q_pct=bs["p_vs_q_pct"], confidence="moderate",
                    notes="inferior extent depends on field of view / crop: check that the lower brainstem is covered"))
    for r in rd("cortical_parcels.csv"):
        a10, a12 = float(r["sym_pct"]), float(r["q_sym_pct"])
        cons = float(r["p_vs_q_total_pct"])
        conf = "low" if abs(cons) > 15 else ("moderate")
        out.append(dict(group="cortical (DK)", structure=r["region"], function=CTX_FUNC[r["region"]],
                        left_cm3=f"{float(r['left']):.2f}", right_cm3=f"{float(r['right']):.2f}",
                        total_cm3=f"{float(r['total']):.2f}", pct_icv=f"{float(r['pct_icv']):.3f}",
                        sym_pct_L_minus_R=f"{a10:+.1f}", q_sym_pct=f"{a12:+.1f}", asymmetry=asym_note(a10, a12),
                        asymmetry_context="robust mode only (no fast-mode parcellation); volume asymmetry, not "
                                          "thickness or surface area",
                        qc_score=f"{qc['general grey matter']:.2f}", p_vs_q_pct=f"{cons:+.1f}",
                        confidence=conf, notes=r["flags"]))
    with open(RES / "reference_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    from collections import Counter
    print(Counter(o["confidence"] for o in out), Counter(o["asymmetry"] for o in out))


if __name__ == "__main__":
    main()
