"""Phase 4 refinement: descriptive literature / reference-sample context for the volumetry.

1. Mode sensitivity: SynthSeg 2.0 robust (--robust --parc) vs fast (--fast, no parc) on the primary and secondary
   series (SynthSeg output folders s{P}, s{Q}, s{P}_fast, s{Q}_fast; roles from config/phase4.json).
2. Approximately method-matched descriptive comparison with a reference table of SynthSeg 2.0 fast-mode volumes
   (config "reference.csv"; e.g. the IXI community table, which you download yourself - see THIRD_PARTY.md):
   same sex, age band [age + band[0], age + band[1]] years. Age and sex come from config "reference" or, if
   "read_age_sex_from_dicom" is true, from the local DICOM header of the primary series (never transmitted).
   Expected reference columns: sex (female/male), age, exclude (empty = include), SynthSeg volume labels in mm3.
   Reported: subgroup mean, SD, 5th-95th and 25th-75th empirical percentiles of absolute and % ICV values,
   and a coarse position category of the own fast-mode value. No z-scores or individual percentiles.
3. Asymmetry: own symmetric % (L-R)/mean for robust/fast x primary/secondary next to the subgroup distribution
   and the ENIGMA mean AI (Guadalupe et al. 2017, Table 2; AI=(L-R)/(L+R), converted x200 to symmetric %).
4. Evans index (automated approximation on the robust segmentations).
Output: results/brain/results/reference_comparison.csv, asymmetry_reference.csv, mode_sensitivity.csv,
        evans_index.json; figures reference_ranges.png, asymmetry_reference.png
Usage: uv run python Scripts/phase4_reference_comparison.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mriai import config as C  # noqa: E402

ROOT = C.ROOT
BH = ROOT / "results" / "brain"
RES, FIG = BH / "results", BH / "figures"
RES.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)


def dicom_age_sex(series):
    """Age (years) and sex from the local DICOM header of a series (only if enabled in config)."""
    import pydicom
    folder = C.find_dicom_series(series)
    f = next(p for p in sorted(folder.iterdir()) if p.is_file())
    d = pydicom.dcmread(str(f), stop_before_pixels=True)
    return int(str(d.PatientAge).rstrip("Y")), {"F": "female", "M": "male"}[str(d.PatientSex)]


def subgroup(cfg):
    """(sex, age_lo, age_hi) of the reference subgroup."""
    ref = cfg.get("reference") or {}
    if ref.get("read_age_sex_from_dicom"):
        age, sex = dicom_age_sex(int(C.require(cfg, "series.primary")))
    else:
        age, sex = int(C.require(cfg, "reference.age")), C.require(cfg, "reference.sex")
    band = ref.get("age_band") or [-7, 8]
    return sex, age + band[0], age + band[1]

C_FAST, C_ROB, C_REF = "#257de0", "#f47230", "#9aa0a6"

bi = lambda s: [f"left {s}", f"right {s}"]  # noqa: E731
SUBC = ["thalamus", "caudate", "putamen", "pallidum", "hippocampus", "amygdala", "accumbens area", "ventral DC"]
GM = bi("cerebral cortex") + bi("cerebellum cortex") + sum((bi(s) for s in SUBC), [])
WM = bi("cerebral white matter") + bi("cerebellum white matter")
MEASURES = {
    "Intracranial volume (model-estimated)": ["total intracranial"],
    "Total brain volume": GM + WM + ["brain-stem"],
    "Total grey matter": GM,
    "Total white matter": WM,
    "Cerebral cortex": bi("cerebral cortex"),
    "Cerebral white matter": bi("cerebral white matter"),
    "Hippocampus (L+R)": bi("hippocampus"),
    "Amygdala (L+R)": bi("amygdala"),
    "Thalamus (L+R)": bi("thalamus"),
    "Basal ganglia (caudate+putamen+pallidum)": bi("caudate") + bi("putamen") + bi("pallidum"),
    "Cerebellum (cortex+WM)": bi("cerebellum cortex") + bi("cerebellum white matter"),
    "Brainstem": ["brain-stem"],
    "Lateral ventricles (incl. inferior horns)": bi("lateral ventricle") + bi("inferior lateral ventricle"),
    "All ventricles": bi("lateral ventricle") + bi("inferior lateral ventricle") + ["3rd ventricle", "4th ventricle"],
}
ASYM = ["cerebral white matter", "cerebral cortex", "lateral ventricle", "inferior lateral ventricle",
        "cerebellum white matter", "cerebellum cortex", "thalamus", "caudate", "putamen", "pallidum",
        "hippocampus", "amygdala", "accumbens area", "ventral DC"]
# Guadalupe et al. 2017, Table 2: mean AI (within-dataset variance); AI = (L-R)/(L+R)
ENIGMA = {"accumbens area": (-0.0072, 0.0061), "amygdala": (-0.0205, 0.0027), "caudate": (-0.0095, 0.0006),
          "pallidum": (0.0180, 0.0027), "hippocampus": (-0.0066, 0.0008), "putamen": (0.0194, 0.0008),
          "thalamus": (0.0211, 0.0009)}


def read_vol(folder):
    rows = [r for r in csv.reader(open(BH / "synthseg" / folder / "volumes.csv")) if r]
    return {k: float(v) for k, v in zip(rows[0][1:], rows[1][1:])}  # mm3


def tot(v, cols):
    return sum(v[c] for c in cols)


def sym(v, s):
    L, R = v[f"left {s}"], v[f"right {s}"]
    return 200 * (L - R) / (L + R)


def position(x, p5, p25, p75, p95):
    if p25 <= x <= p75:
        return "within the middle half"
    if p5 <= x <= p95:
        return "within the central 90 %" + (" (upper part)" if x > p75 else " (lower part)")
    return "above the central 90 %" if x > p95 else "below the central 90 %"


def evans(seg_img):
    """Max outer-to-outer frontal-horn width / max inner skull (ICV-mask) width, both measured left-right in
    1 mm axial slabs of scanner space. Frontal horns = lateral-ventricle voxels anterior to the anterior edge of
    the thalami. The 'inner skull' is approximated by the outer edge of the SynthSeg label mask (model-estimated)."""
    seg = np.asanyarray(seg_img.dataobj).astype(int)
    ijk = np.argwhere(seg > 0)
    w = nib.affines.apply_affine(seg_img.affine, ijk)
    lab = seg[tuple(ijk.T)]
    lv = np.isin(lab, [4, 43])
    thal_front = w[np.isin(lab, [10, 49]), 1].max()
    df = pd.DataFrame(dict(x=w[:, 0], y=np.round(w[:, 1]).astype(int), z=np.round(w[:, 2]).astype(int), lab=lab))
    fh = df[lv & (w[:, 1] > thal_front)].groupby(["z", "y"]).agg(xmin=("x", "min"), xmax=("x", "max"),
                                                                  lmin=("lab", "min"), lmax=("lab", "max"))
    fh = fh[(fh.lmin == 4) & (fh.lmax == 43)]  # both horns present in the row
    fh_w = fh.xmax - fh.xmin + 1.0
    sk = df.groupby(["z", "y"]).x.agg(["min", "max"])
    sk_w = sk["max"] - sk["min"] + 1.0
    return dict(frontal_horn_width_mm=round(float(fh_w.max()), 1), at_z_y_mm=[int(v) for v in fh_w.idxmax()],
                inner_skull_width_mm=round(float(sk_w.max()), 1), skull_at_z_y_mm=[int(v) for v in sk_w.idxmax()],
                evans_index=round(float(fh_w.max() / sk_w.max()), 3))


def main():
    cfg = C.load("phase4")
    P, Q = int(C.require(cfg, "series.primary")), int(C.require(cfg, "series.secondary"))
    SEX, AGE_LO, AGE_HI = subgroup(cfg)
    SEXW = {"female": "women", "male": "men"}.get(SEX, SEX)
    own = {k: read_vol(f) for k, f in (("p", f"s{P}"), ("q", f"s{Q}"), ("p_fast", f"s{P}_fast"), ("q_fast", f"s{Q}_fast"))}
    d = pd.read_csv(ROOT / C.require(cfg, "reference.csv"))
    if "exclude" in d:
        d = d[d.exclude.isna()]
    ref = d[(d.sex == SEX) & (d.age >= AGE_LO) & (d.age <= AGE_HI)]
    n = len(ref)

    # 1. mode sensitivity
    ms = []
    for k in own["p"]:
        if k in own["p_fast"]:
            ms.append(dict(label=k, **{f"{s}_cm3": round(own[s][k] / 1000, 2) for s in own},
                           p_fast_vs_robust_pct=round(100 * (own["p_fast"][k] / own["p"][k] - 1), 1),
                           q_fast_vs_robust_pct=round(100 * (own["q_fast"][k] / own["q"][k] - 1), 1)))
    pd.DataFrame(ms).to_csv(RES / "mode_sensitivity.csv", index=False)

    # 2. volumes vs reference age/sex subgroup
    rows = []
    for name, cols in MEASURES.items():
        rv = tot(ref, cols) / 1000
        rp = 100 * tot(ref, cols) / ref["total intracranial"]
        r = dict(measure=name, ref_n=n, ref_mean_cm3=round(rv.mean(), 1), ref_sd_cm3=round(rv.std(), 1),
                 ref_p5_cm3=round(np.percentile(rv, 5), 1), ref_p95_cm3=round(np.percentile(rv, 95), 1))
        p5, p25, p75, p95 = np.percentile(rp, [5, 25, 75, 95])
        r.update(ref_mean_pct_icv=round(rp.mean(), 2), ref_sd_pct_icv=round(rp.std(), 2),
                 ref_p5_pct_icv=round(p5, 2), ref_p25_pct_icv=round(p25, 2), ref_p75_pct_icv=round(p75, 2),
                 ref_p95_pct_icv=round(p95, 2))
        for s in ("p", "p_fast", "q_fast"):
            r[f"{s}_cm3"] = round(tot(own[s], cols) / 1000, 1)
            r[f"{s}_pct_icv"] = round(100 * tot(own[s], cols) / own[s]["total intracranial"], 2)
        if name.startswith("Intracranial"):
            a5, a25, a75, a95 = np.percentile(rv, [5, 25, 75, 95])
            r["position_fast_p"] = position(r["p_fast_cm3"], a5, a25, a75, a95) + " (absolute)"
            r["position_fast_q"] = position(r["q_fast_cm3"], a5, a25, a75, a95) + " (absolute)"
        else:
            r["position_fast_p"] = position(r["p_fast_pct_icv"], p5, p25, p75, p95)
            r["position_fast_q"] = position(r["q_fast_pct_icv"], p5, p25, p75, p95)
        r["_ref_pct"] = rp.values if not name.startswith("Intracranial") else rv.values
        rows.append(r)
    pd.DataFrame([{k: v for k, v in r.items() if k != "_ref_pct"} for r in rows]).to_csv(
        RES / "reference_comparison.csv", index=False)

    # 3. asymmetry
    arows = []
    for s in ASYM:
        ra = 200 * (ref[f"left {s}"] - ref[f"right {s}"]) / (ref[f"left {s}"] + ref[f"right {s}"])
        r = dict(structure=s, **{f"{k}_sym_pct": round(sym(own[k], s), 1) for k in own},
                 ref_sub_mean=round(ra.mean(), 1), ref_sub_sd=round(ra.std(), 1),
                 ref_sub_p5=round(np.percentile(ra, 5), 1), ref_sub_p95=round(np.percentile(ra, 95), 1),
                 ref_sub_share_at_least_as_far_same_side=None)
        signs = [np.sign(r[f"{k}_sym_pct"]) for k in own]
        r["direction_stable_across_4_runs"] = bool(len(set(signs)) == 1)
        if r["direction_stable_across_4_runs"]:
            m = min(abs(r[f"{k}_sym_pct"]) for k in own) * signs[0]
            r["ref_sub_share_at_least_as_far_same_side"] = round(float(np.mean(ra >= m) if m > 0 else np.mean(ra <= m)), 2)
        if s in ENIGMA:
            mu, var = ENIGMA[s]
            r["enigma_mean_sym_pct"] = round(200 * mu, 1)
            r["enigma_within_sd_sym_pct"] = round(200 * np.sqrt(var), 1)
        r["_ref"] = ra.values
        arows.append(r)
    pd.DataFrame([{k: v for k, v in r.items() if k != "_ref"} for r in arows]).to_csv(
        RES / "asymmetry_reference.csv", index=False)

    # 4. Evans index
    ev = {k: evans(nib.load(str(BH / "synthseg" / f"s{sn}" / "seg.nii.gz"))) for k, sn in (("primary", P), ("secondary", Q))}
    (RES / "evans_index.json").write_text(json.dumps(ev, indent=2))
    print(json.dumps(ev, indent=2))

    # Figure: volumes (% ICV) small multiples
    plot_rows = [r for r in rows]
    fig, axs = plt.subplots(len(plot_rows), 1, figsize=(7.2, 0.62 * len(plot_rows) + 1.2), sharex=False)
    rng = np.random.default_rng(0)
    for ax, r in zip(axs, plot_rows):
        vals = r["_ref_pct"]
        icv = r["measure"].startswith("Intracranial")
        p5, p25, p75, p95 = np.percentile(vals, [5, 25, 75, 95])
        ax.hlines(0, p5, p95, color=C_REF, lw=2)
        ax.hlines(0, p25, p75, color="#5f6368", lw=5)
        ax.scatter(vals, rng.uniform(-0.28, 0.28, len(vals)), s=6, color=C_REF, alpha=0.45, lw=0)
        f10 = r["p_fast_cm3"] if icv else r["p_fast_pct_icv"]
        rb = r["p_cm3"] if icv else r["p_pct_icv"]
        ax.scatter([f10], [0], s=60, color=C_FAST, zorder=3, edgecolor="white", lw=1)
        ax.scatter([rb], [0], s=60, facecolor="white", edgecolor=C_ROB, lw=1.8, zorder=3)
        ax.set_yticks([])
        ax.set_ylim(-0.5, 0.5)
        lo, hi = min(vals.min(), f10, rb), max(vals.max(), f10, rb)
        pad = 0.06 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.text(0, 1.02, r["measure"] + (" (cm³)" if icv else " (% of ICV)"), transform=ax.transAxes, fontsize=8)
        ax.tick_params(labelsize=7)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=C_REF, ms=4, label=f"Reference {SEXW} {AGE_LO}-{AGE_HI} y, n={n} (SynthSeg fast)"),
         Line2D([], [], color="#5f6368", lw=5, label="Reference middle half"),
         Line2D([], [], color=C_REF, lw=2, label="Reference central 90 %"),
         Line2D([], [], marker="o", ls="", color=C_FAST, ms=7, label="Own primary, fast mode (method-matched)"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=C_ROB, mew=1.8, ms=7, label="Own primary, robust mode (primary)")]
    fig.legend(handles=h, loc="upper center", ncol=2, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / (0.62 * len(plot_rows) + 1.2)), h_pad=1.1)
    fig.savefig(FIG / "reference_ranges.png", dpi=110)
    plt.close(fig)

    # Figure: asymmetry
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(arows) + 1.4))
    for i, r in enumerate(arows):
        y = len(arows) - 1 - i
        ra = r["_ref"]
        ax.hlines(y, *np.percentile(ra, [5, 95]), color=C_REF, lw=2)
        ax.hlines(y, *np.percentile(ra, [25, 75]), color="#5f6368", lw=5)
        ax.scatter([r["p_fast_sym_pct"], r["q_fast_sym_pct"]], [y + 0.18] * 2, s=34, color=C_FAST, zorder=3,
                   edgecolor="white", lw=0.8)
        ax.scatter([r["p_sym_pct"], r["q_sym_pct"]], [y - 0.18] * 2, s=34, facecolor="white", edgecolor=C_ROB,
                   lw=1.5, zorder=3)
        if "enigma_mean_sym_pct" in r:
            ax.scatter([r["enigma_mean_sym_pct"]], [y], marker="|", s=160, color="#202124", zorder=4)
    ax.axvline(0, color="#dadce0", lw=1, zorder=0)
    ax.set_yticks(range(len(arows)))
    ax.set_yticklabels([r["structure"] for r in arows][::-1], fontsize=8)
    ax.set_xlabel("Symmetric asymmetry (L−R)/mean, %   (positive = left larger)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    h = [Line2D([], [], color="#5f6368", lw=5, label=f"Reference {SEXW} {AGE_LO}-{AGE_HI}: middle half"),
         Line2D([], [], color=C_REF, lw=2, label="Reference: central 90 %"),
         Line2D([], [], marker="|", ls="", color="#202124", ms=10, label="ENIGMA population mean (FreeSurfer)"),
         Line2D([], [], marker="o", ls="", color=C_FAST, ms=6, label="Own primary & secondary, fast mode"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=C_ROB, mew=1.5, ms=6, label="Own primary & secondary, robust mode")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "asymmetry_reference.png", dpi=110)
    plt.close(fig)

    for r in rows:
        print(f"{r['measure']:42s} fast {r['p_fast_pct_icv']:6.2f} robust {r['p_pct_icv']:6.2f} | ref {r['ref_mean_pct_icv']:6.2f}±{r['ref_sd_pct_icv']:.2f} [{r['ref_p5_pct_icv']}-{r['ref_p95_pct_icv']}] -> {r['position_fast_p']} / secondary {r['position_fast_q']}")
    for r in arows:
        print({k: v for k, v in r.items() if k != "_ref"})


if __name__ == "__main__":
    main()
