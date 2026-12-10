"""Phase 4: SynthSeg 2.0 volumetry tables, aggregates, asymmetry and same-session consistency.

Reads results/brain/synthseg/s{series}/volumes.csv and qc.csv for the series in config/phase4.json, writes tables
to results/brain/results/. Roles (config "series"):
  primary           the measurement series (ideally an isotropic 3D T1)
  secondary         a second same-session 3D series used as a consistency check (required by this script)
  consistency_only  further series (e.g. thick-slice 2D FLAIR / T2) reported for consistency only, never as primary
Column prefixes: p_ = primary, q_ = secondary, s<N>_ = consistency-only series N.

Volumes are SynthSeg soft (posterior-summed) volumes in mm^3, reported here in cm^3 (mL).
Usage: uv run python Scripts/phase4_volumes.py
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mriai import config as C  # noqa: E402

ROOT = C.ROOT
SEG = ROOT / "results" / "brain" / "synthseg"
OUT = ROOT / "results" / "brain" / "results"


def series_roles():
    cfg = C.load("phase4")
    p, q = int(C.require(cfg, "series.primary")), int(C.require(cfg, "series.secondary"))
    extra = [int(s) for s in (cfg["series"].get("consistency_only") or [])]
    return p, q, extra

# Bilateral structures (SynthSeg names without the side prefix)
BILATERAL = ["cerebral white matter", "cerebral cortex", "lateral ventricle", "inferior lateral ventricle",
             "cerebellum white matter", "cerebellum cortex", "thalamus", "caudate", "putamen", "pallidum",
             "hippocampus", "amygdala", "accumbens area", "ventral DC"]
SUBCORT_GM = ["thalamus", "caudate", "putamen", "pallidum", "hippocampus", "amygdala", "accumbens area", "ventral DC"]
SMALL = {"inferior lateral ventricle", "accumbens area", "pallidum"}  # small / low-contrast: lower confidence
COMPOSITE = {"ventral DC"}  # composite region of several small nuclei and tracts


def read(s):
    rows = [r for r in csv.reader(open(SEG / f"s{s}" / "volumes.csv")) if r]
    vol = {k: float(v) / 1000.0 for k, v in zip(rows[0][1:], rows[1][1:])}  # cm^3
    qrows = [r for r in csv.reader(open(SEG / f"s{s}" / "qc.csv")) if r]
    qc = {k: float(v) for k, v in zip(qrows[0][1:], qrows[1][1:])}
    return vol, qc


def lr(v, name):
    return v[f"left {name}"], v[f"right {name}"]


def aggregates(v):
    a = {}
    a["Intracranial volume (ICV, model-estimated)"] = v["total intracranial"]
    a["Cerebral cortex (GM)"] = sum(lr(v, "cerebral cortex"))
    a["Subcortical GM (incl. ventral DC)"] = sum(sum(lr(v, n)) for n in SUBCORT_GM)
    a["Cerebellar cortex"] = sum(lr(v, "cerebellum cortex"))
    a["Total GM"] = a["Cerebral cortex (GM)"] + a["Subcortical GM (incl. ventral DC)"] + a["Cerebellar cortex"]
    a["Cerebral WM"] = sum(lr(v, "cerebral white matter"))
    a["Cerebellar WM"] = sum(lr(v, "cerebellum white matter"))
    a["Total WM (cerebral + cerebellar)"] = a["Cerebral WM"] + a["Cerebellar WM"]
    a["Brainstem"] = v["brain-stem"]
    a["Brain excl. brainstem (GM + WM)"] = a["Total GM"] + a["Total WM (cerebral + cerebellar)"]
    a["Total brain volume (GM + WM + brainstem)"] = a["Brain excl. brainstem (GM + WM)"] + a["Brainstem"]
    a["Ventricles (lateral, inf. lateral, 3rd, 4th)"] = (sum(lr(v, "lateral ventricle")) + sum(lr(v, "inferior lateral ventricle"))
                                                         + v["3rd ventricle"] + v["4th ventricle"])
    a["Extraventricular CSF (SynthSeg 'csf' label)"] = v["csf"]
    return a


def sym_pct(l, r):
    return 200.0 * (l - r) / (l + r)


def pct_diff(a, b):
    return 200.0 * (a - b) / (a + b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PRIMARY, SECONDARY, EXTRA = series_roles()
    SERIES = [PRIMARY, SECONDARY] + EXTRA
    V, Q, A = {}, {}, {}
    for s in SERIES:
        V[s], Q[s] = read(s)
        A[s] = aggregates(V[s])

    p, q = PRIMARY, SECONDARY
    icv = A[p]["Intracranial volume (ICV, model-estimated)"]

    # --- aggregates table (all series) ---
    with open(OUT / "aggregates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["measure"] + [f"s{s}_cm3" for s in SERIES] + ["p_pct_icv", "p_vs_q_pct"])
        for k in A[p]:
            w.writerow([k] + [f"{A[s][k]:.1f}" for s in SERIES]
                       + [f"{100 * A[p][k] / icv:.2f}", f"{pct_diff(A[p][k], A[q][k]):+.1f}"])

    # --- bilateral subcortical / tissue table ---
    bil = []
    for n in BILATERAL:
        l, r = lr(V[p], n)
        l2, r2 = lr(V[q], n)
        flags = []
        if n in SMALL:
            flags.append("small structure")
        if n in COMPOSITE:
            flags.append("composite region")
        cons = pct_diff(l + r, l2 + r2)
        if abs(cons) > 10:
            flags.append("primary-secondary total differs >10%")
        a10, a12 = sym_pct(l, r), sym_pct(l2, r2)
        if (a10 > 0) != (a12 > 0):
            flags.append("asymmetry direction differs between primary and secondary")
        row = dict(structure=n, left=l, right=r, total=l + r, pct_icv=100 * (l + r) / icv,
                   abs_diff=l - r, sym_pct=a10, rel_pct_larger=100 * (max(l, r) / min(l, r) - 1),
                   larger="L" if l > r else "R", q_left=l2, q_right=r2, q_sym_pct=a12, p_vs_q_total_pct=cons)
        row.update({f"s{s}_sym_pct": sym_pct(*lr(V[s], n)) for s in EXTRA})
        row["flags"] = "; ".join(flags)
        bil.append(row)
    # brainstem is midline (aggregates table). Check visually that the primary series covers the whole brainstem.
    write_dicts(OUT / "bilateral_structures.csv", bil)

    # --- cortical parcellation (DK, 34 per hemisphere) ---
    regions = sorted({k[7:] for k in V[p] if k.startswith("ctx-lh-")})
    ctx = []
    for rg in regions:
        l, r = V[p][f"ctx-lh-{rg}"], V[p][f"ctx-rh-{rg}"]
        l2, r2 = V[q][f"ctx-lh-{rg}"], V[q][f"ctx-rh-{rg}"]
        a10, a12 = sym_pct(l, r), sym_pct(l2, r2)
        flags = []
        cons = pct_diff(l + r, l2 + r2)
        if abs(cons) > 15:
            flags.append("primary-secondary total differs >15%")
        if (a10 > 0) != (a12 > 0):
            flags.append("asymmetry direction differs between primary and secondary")
        if (l + r) < 3.0:
            flags.append("small region (<3 cm3)")
        ctx.append(dict(region=rg, left=l, right=r, total=l + r, pct_icv=100 * (l + r) / icv, abs_diff=l - r,
                        sym_pct=a10, rel_pct_larger=100 * (max(l, r) / min(l, r) - 1), larger="L" if l > r else "R",
                        q_left=l2, q_right=r2, q_sym_pct=a12, p_vs_q_total_pct=cons, flags="; ".join(flags)))
    write_dicts(OUT / "cortical_parcels.csv", ctx)

    # --- QC ---
    with open(OUT / "qc_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        names = list(Q[p])
        w.writerow(["series"] + names)
        for s in SERIES:
            w.writerow([s] + [f"{Q[s][n]:.3f}" for n in names])

    # --- consistency summary (primary vs other series) for all non-parcel labels ---
    base = [k for k in V[p] if not k.startswith("ctx-")]
    cons = []
    for k in base:
        row = {"label": k, "p": V[p][k], "q": V[q][k], **{f"s{s}": V[s][k] for s in EXTRA},
               "p_vs_q_pct": pct_diff(V[p][k], V[q][k])}
        row.update({f"p_vs_s{s}_pct": pct_diff(V[p][k], V[s][k]) for s in EXTRA})
        cons.append(row)
    write_dicts(OUT / "consistency_labels.csv", cons)
    import statistics as st
    summ = dict(
        primary=PRIMARY, secondary=SECONDARY,
        median_abs_pct_p_q_subcortical=st.median(abs(c["p_vs_q_total_pct"]) for c in bil),
        median_abs_pct_p_q_cortical=st.median(abs(c["p_vs_q_total_pct"]) for c in ctx),
        median_abs_asym_diff_p_q_cortical=st.median(abs(c["sym_pct"] - c["q_sym_pct"]) for c in ctx),
        median_abs_asym_diff_p_q_subcortical=st.median(abs(c["sym_pct"] - c["q_sym_pct"]) for c in bil),
        n_ctx_direction_disagree=sum("direction" in c["flags"] for c in ctx),
        icv={s: A[s]["Intracranial volume (ICV, model-estimated)"] for s in SERIES},
    )
    (OUT / "consistency_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


def write_dicts(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
