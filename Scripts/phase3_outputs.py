"""Phase 3 outputs: bilateral comparison tables, profiles, sensitivity, NIfTI segmentations and QC figures.

Inputs: work/muscles/lab_s{muscle}_{side}_f{f}.npy (phase3_muscles.py), work/orbit_masks_{side}.npz and
results/phase3_results.json (phase3_measure.py). Nothing is re-segmented here.
Outputs:
  results/orbit/results/bilateral_table.csv, sensitivity.json
  results/orbit/segmentations/phase3_orbit_labels.nii.gz (+ .ctbl colour table, label list JSON)
  results/orbit/figures/*.png
Percentage difference = (L - R) / mean(L, R) x 100 (symmetric; sign: + = left larger).
Label codes: 1..n single muscles (config order), 10 optic nerve-sheath complex, 11 intraconal fat, 12 extraconal fat,
13+ merged muscle groups (whatever groups the tracking produced on either side); left side = code + LEFT_OFFSET.
"""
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
import phase3_frame as F  # noqa: E402
import phase3_measure as Me  # noqa: E402
import phase3_muscles as M  # noqa: E402
import phase3_register as Rg  # noqa: E402

S = F.STEP
GO = F.ROOT / "results" / "orbit"
RES, FIG, SEG = GO / "results", GO / "figures", GO / "segmentations"
DEFAULT_COLORS = {"ON": [1.0, 1.0, 0.6], "fat_intraconal": [0.55, 0.8, 0.95], "fat_extraconal": [0.85, 0.7, 0.45],
                  "merged": [0.7, 0.45, 0.85], "poi": [1.0, 0.5, 0.0]}
COL = {**DEFAULT_COLORS, **(M.CFG.get("colors") or {})}
SIDE_COL = {"R": "#1f6fd1", "L": "#d9480f"}          # chart colours for right / left (fixed in all charts)
LEFT_OFFSET = 40
FIXED = {10: "optic nerve-sheath complex", 11: "intraconal fat", 12: "extraconal fat"}
R = Y_LO = Y_HI = None
LABELS, LCOL, GROUP_CODE, MUSCLE_CODES = {}, {}, {}, []


def init():
    """Load phase-3 results and build label codes (called from __main__, so the module imports without data)."""
    global R, Y_LO, Y_HI, MUSCLE_CODES
    R = json.loads((RES / "phase3_results.json").read_text(encoding="utf-8"))
    Y_LO, Y_HI = R["ranges"]["matched_range_y"]
    groups = set()
    for side in "RL":
        _, names, _ = Me.load_labels(side)
        groups |= {n for c, n in names.items() if c >= 10}
    labels, colors, gc = build_labels(M.NAMES, groups, COL)
    LABELS.update(labels); LCOL.update(colors); GROUP_CODE.update(gc)
    MUSCLE_CODES[:] = [c for c in LABELS if c < 10 or c >= 13]


def build_labels(muscle_names, groups, col):
    """Codes and names: single muscles 1..n (n <= 9), fixed codes 10-12, merged groups from 13 (sorted)."""
    if len(muscle_names) > 9:
        raise ValueError("at most 9 individually tracked muscles are supported (codes 1-9)")
    labels = {i + 1: n for i, n in enumerate(muscle_names)}
    labels.update(FIXED)
    group_code = {g: 13 + k for k, g in enumerate(sorted(groups))}
    if group_code and max(group_code.values()) >= LEFT_OFFSET:
        raise ValueError("too many merged groups for the label scheme")
    labels.update({c: f"{g} merged" for g, c in group_code.items()})
    colors = {i + 1: col.get(n, [0.6, 0.6, 0.6]) for i, n in enumerate(muscle_names)}
    colors.update({10: col["ON"], 11: col["fat_intraconal"], 12: col["fat_extraconal"]})
    colors.update({c: col["merged"] for c in group_code.values()})
    return labels, colors, group_code


def pdiff(l, r):
    return round(100 * (l - r) / ((l + r) / 2), 1) if (l + r) else None


def side_labels(side, f=0.5):
    """Unified label array (codes as LABELS) in side view."""
    lab, names, _ = Me.load_labels(side, f)
    out = np.zeros(lab.shape, np.uint8)
    for c, n in names.items():
        out[lab == c] = c if c < 10 else GROUP_CODE[n]
    if f == 0.5:
        m = np.load(F.WORK / f"orbit_masks_{side}.npz")
        for code, k in ((10, "on"), (11, "fat_intra"), (12, "fat_extra")):
            out[(out == 0) & m[k]] = code
    return out


def composites(u, sl=slice(None)):
    v = lambda codes: float(np.isin(u[:, sl, :], codes).sum() * S ** 3)  # noqa: E731
    out = {"Total muscle": v(MUSCLE_CODES)}
    out.update({f"{n} (separately tracked part)": v([c]) for c, n in LABELS.items() if c < 10})
    out.update({LABELS[c]: v([c]) for c in sorted(GROUP_CODE.values())})
    return out


# ------------------------------------------------------------------------------------------------ tables
def tables():
    rows = []
    sens = {}
    U = {(s, f): side_labels(s, f) for s in "RL" for f in (0.4, 0.5, 0.6)}
    sl = slice(Me.jy(Y_LO), Me.jy(Y_HI) + 1)
    for scope, ss in (("full analysed range", slice(None)), (f"matched range y' {Y_LO}-{Y_HI}", sl)):
        c = {(s, f): composites(U[(s, f)], ss) for s in "RL" for f in (0.4, 0.5, 0.6)}
        for k in c[("R", 0.5)]:
            r, l = c[("R", 0.5)][k], c[("L", 0.5)][k]
            rows.append({"group": "Muscle volume (mm3)", "scope": scope, "structure": k, "R": round(r), "L": round(l),
                         "R_range_f0.4-0.6": f"{c[('R', 0.6)][k]:.0f}-{c[('R', 0.4)][k]:.0f}",
                         "L_range_f0.4-0.6": f"{c[('L', 0.6)][k]:.0f}-{c[('L', 0.4)][k]:.0f}",
                         "L-R": round(l - r), "pct_diff": pdiff(l, r)})
    for s in "RL":
        sens[s] = {}
        for f in (0.4, 0.6):
            lab, names, _ = Me.load_labels(s, f)
            sens[s][f] = {}
            for code, n in names.items():
                if code < 10:
                    pp = Me.perpendicular_profile(lab, code)
                    if len(pp) and pp.valid.any():
                        sens[s][f][n] = float(pp[pp.valid].thickness_mm.max())
    for n in M.NAMES:
        rr, ll = R["sides"]["R"]["shape"].get(n, {}), R["sides"]["L"]["shape"].get(n, {})
        for key, lab_ in (("max_thickness_perp_mm", "Max thickness, perpendicular (mm)"),
                          ("max_coronal_short_diam_mm", "Max short-axis diameter, coronal (mm)"),
                          ("max_csa_perp_mm2", "Max CSA, perpendicular (mm2)")):
            if key in rr and key in ll:
                row = {"group": lab_, "scope": "individually separated part", "structure": n,
                       "R": round(rr[key], 1), "L": round(ll[key], 1), "L-R": round(ll[key] - rr[key], 1),
                       "pct_diff": pdiff(ll[key], rr[key])}
                if key == "max_thickness_perp_mm":
                    row["R_range_f0.4-0.6"] = "-".join(f"{sens['R'][f].get(n, np.nan):.1f}" for f in (0.6, 0.4))
                    row["L_range_f0.4-0.6"] = "-".join(f"{sens['L'][f].get(n, np.nan):.1f}" for f in (0.6, 0.4))
                    row["y_R"], row["y_L"] = rr.get("y_max_thickness"), ll.get("y_max_thickness")
                rows.append(row)
    for k, lab_ in (("fat_intraconal_mm3", "Intraconal fat (mm3)"), ("fat_extraconal_mm3", "Extraconal fat (mm3)"),
                    ("cavity_mm3", "Orbital soft-tissue cavity, analysed range (mm3)"),
                    ("on_volume_mm3", "Optic nerve-sheath complex, tracked segment (mm3)")):
        r, l = R["sides"]["R"][k], R["sides"]["L"][k]
        rows.append({"group": lab_, "scope": "own analysed range", "structure": lab_.split(" (")[0], "R": round(r),
                     "L": round(l), "L-R": round(l - r), "pct_diff": pdiff(l, r)})
    for k, lab_ in (("fat_intra", "Intraconal fat (mm3)"), ("fat_extra", "Extraconal fat (mm3)"),
                    ("cavity", "Orbital soft-tissue cavity (mm3)"), ("on", "Optic nerve-sheath complex (mm3)")):
        mm = {s: np.load(F.WORK / f"orbit_masks_{s}.npz")[k][:, sl, :].sum() * S ** 3 for s in "RL"}
        rows.append({"group": lab_, "scope": f"matched range y' {Y_LO}-{Y_HI}", "structure": lab_.split(" (")[0],
                     "R": round(float(mm["R"])), "L": round(float(mm["L"])), "L-R": round(float(mm["L"] - mm["R"])),
                     "pct_diff": pdiff(float(mm["L"]), float(mm["R"]))})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "bilateral_table.csv", index=False)
    (RES / "sensitivity.json").write_text(json.dumps({"max_thickness_perp_mm_by_f": sens}, indent=1))
    return df, U


# ------------------------------------------------------------------------------------------------ NIfTI
def export(U):
    SEG.mkdir(parents=True, exist_ok=True)
    xs, ys, zs = F.grid()
    full = np.zeros((len(xs), len(ys), len(zs)), np.uint8)
    i0 = int(round(-F.X[0] / S))
    uR, uL = U[("R", 0.5)], U[("L", 0.5)]
    n = uR.shape[0]
    full[i0:i0 + n] = np.where(uR > 0, uR, 0)
    left = np.where(uL > 0, uL + LEFT_OFFSET, 0).astype(np.uint8)
    full[i0 - n + 1:i0 + 1] = np.maximum(full[i0 - n + 1:i0 + 1], left[::-1])
    img = nib.Nifti1Image(full, F.H_affine()); img.header.set_xyzt_units("mm")
    nib.save(img, str(SEG / "phase3_orbit_labels.nii.gz"))
    lines, table = ["# 3D Slicer colour table: index name R G B A"], {}
    for code, nm in LABELS.items():
        for side, off in (("R", 0), ("L", LEFT_OFFSET)):
            c = [int(255 * x) for x in LCOL[code]]
            lines.append(f"{code + off} {side}_{nm.replace(' ', '_')} {c[0]} {c[1]} {c[2]} 255")
            table[code + off] = f"{side} {nm}"
    (SEG / "phase3_orbit_labels.ctbl").write_text("\n".join(lines) + "\n")
    oc = F.req("orbit_centre_lat_y_z")
    (SEG / "phase3_orbit_labels.json").write_text(json.dumps({
        "labels": table, "colors": {k: LCOL[k] for k in LABELS}, "grid": "frame H 0.5 mm (Scripts/phase3_frame.py)",
        "series": F.cfg().get("series"),
        "orbit_centres_ras": {"R": F.to_ras([oc[0], oc[1], oc[2]]).round(1).tolist(),
                              "L": F.to_ras([-oc[0], oc[1], oc[2]]).round(1).tolist()},
        "points_of_interest": F.cfg().get("points_of_interest") or []}, indent=1))
    return sorted(set(np.unique(full).tolist()) - {0})


# ------------------------------------------------------------------------------------------------ figures
def overlay(ax, u2d, extent, codes=None, lw=0.9):
    for code in (codes or LABELS):
        for off in (0, LEFT_OFFSET):
            m = u2d == code + off
            if m.any():
                ax.contour(m.T.astype(float), [0.5], colors=[LCOL[code]], linewidths=lw, extent=extent, origin="lower")


def full_labels():
    return np.asanyarray(nib.load(str(SEG / "phase3_orbit_labels.nii.gz")).dataobj)


def both_sides_volume(sn):
    """Full-grid image; for the non-FS T1 each half comes from its own per-orbit registration to the muscle series."""
    if sn != F.series("t1"):
        return F.resample(sn)
    vR, vL = Rg.resample_registered(sn, "R"), Rg.resample_registered(sn, "L")
    i0 = int(round(-F.X[0] / S))
    out = vL.copy(); out[i0:] = vR[i0:]
    return out


def window_hi(v, pct=99.5):
    return np.percentile(v[:, Me.jy(Y_LO):Me.jy(Y_HI) + 1, :], pct)


def coronal_series(sn, ys, name, codes=None, title=""):
    v = both_sides_volume(sn); lab = full_labels()
    ext = (F.X[0] - S / 2, F.X[1] + S / 2, F.Z[0] - S / 2, F.Z[1] + S / 2)
    nc = 3; nr = int(np.ceil(len(ys) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(5.2 * nc, 2.9 * nr), squeeze=False)
    hi = window_hi(v)
    for ax, y in zip(axs.ravel(), ys):
        j = Me.jy(y)
        ax.imshow(v[:, j, :].T, origin="lower", cmap="gray", vmin=0, vmax=hi, extent=ext)
        overlay(ax, lab[:, j, :], ext, codes)
        ax.set_xlim(M.LAT_LIM[1] + 2, -M.LAT_LIM[1] - 2); ax.set_ylim(*M.Z_LIM); ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.02, 0.97, "R", color="w", fontsize=9, va="top", transform=ax.transAxes)
        ax.text(0.98, 0.97, "L", color="w", fontsize=9, va="top", ha="right", transform=ax.transAxes)
        ax.set_title(f"y' = {y:.1f} mm (apex R {R['ranges']['apex_y']['R']}, L {R['ranges']['apex_y']['L']})", fontsize=8)
    for ax in axs.ravel()[len(ys):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=10); fig.tight_layout()
    fig.savefig(FIG / name, dpi=110); plt.close(fig)


def legend_fig():
    rows = (len(LABELS) - 1) // 6 + 1
    fig, ax = plt.subplots(figsize=(10, 0.4 + 0.5 * rows))
    for i, (code, nm) in enumerate(LABELS.items()):
        ax.add_patch(plt.Rectangle((i % 6 * 1.7, -(i // 6) * 0.5), 0.25, 0.3, color=LCOL[code]))
        ax.text(i % 6 * 1.7 + 0.32, -(i // 6) * 0.5 + 0.15, nm, va="center", fontsize=7.5)
    ax.set_xlim(0, 10.2); ax.set_ylim(-0.5 * rows + 0.3, 0.4); ax.axis("off")
    fig.savefig(FIG / "legend.png", dpi=110, bbox_inches="tight"); plt.close(fig)


def axial_sagittal():
    """Axial planes through and 6 mm below the configured orbit centre; sagittal planes 8 mm medial and 4 mm lateral."""
    lab = full_labels()
    oc = F.req("orbit_centre_lat_y_z")
    s_mu, s_t1 = F.series("muscle"), F.series("t1")
    vm, vt = F.resample(s_mu), both_sides_volume(s_t1)
    codes = MUSCLE_CODES + [10]
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.5))
    exa = (F.X[0] - S / 2, F.X[1] + S / 2, F.Y[0] - S / 2, F.Y[1] + S / 2)
    for c, (v, z, nm) in enumerate(((vm, oc[2], f"S{s_mu}"), (vm, oc[2] - 6, f"S{s_mu}"), (vt, oc[2], f"S{s_t1} reg."))):
        k = int(round((z - F.Z[0]) / S)); ax = axs[0, c]
        ax.imshow(v[:, :, k].T, origin="lower", cmap="gray", vmin=0, vmax=window_hi(v), extent=exa)
        overlay(ax, lab[:, :, k], exa, codes)
        ax.set_xlim(M.LAT_LIM[1] + 2, -M.LAT_LIM[1] - 2); ax.set_ylim(Y_LO - 5, oc[1] + 30)  # include the globe (orbit centre + 30 mm)
        ax.set_title(f"{nm} axial z' = {z:.0f} (patient right at left)", fontsize=9)
    exs = (F.Y[0] - S / 2, F.Y[1] + S / 2, F.Z[0] - S / 2, F.Z[1] + S / 2)
    for c, (side, lat) in enumerate((("R", oc[0] - 8), ("L", oc[0] - 8), ("R", oc[0] + 4))):
        i = int(round((({"R": 1, "L": -1}[side] * lat) - F.X[0]) / S)); ax = axs[1, c]
        ax.imshow(vm[i].T, origin="lower", cmap="gray", vmin=0, vmax=window_hi(vm), extent=exs)
        overlay(ax, lab[i], exs, codes)
        ax.set_xlim(Y_LO - 5, oc[1] + 30); ax.set_ylim(*M.Z_LIM)
        ax.set_title(f"S{s_mu} sagittal, {side} orbit, {lat:.0f} mm from midline (anterior = right)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "axial_sagittal.png", dpi=100); plt.close(fig)


def profile_charts():
    prof = pd.read_csv(RES / "slice_profiles.csv")
    panels = [("Total muscle", "muscle_total")] + [(n, f"area_{n}") for n in M.NAMES] + \
             [("Optic nerve-sheath complex", "on"), ("Muscle / cavity area fraction", "muscle_fraction")]
    nc = 4; nr = int(np.ceil(len(panels) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.4 * nc, 3.6 * nr), squeeze=False)
    for ax, (title, col) in zip(axs.ravel(), panels):
        for side in "RL":
            p = prof[prof.side == side].sort_values("y")
            if col in p:
                ax.plot(p.y, p[col], color=SIDE_COL[side], lw=2, label={"R": "Right", "L": "Left"}[side])
        ax.axvspan(Y_LO, Y_HI, color="0.93", zorder=0)
        ax.set_title(title + (" (separately tracked part)" if title in M.NAMES else ""), fontsize=10)
        ax.set_xlabel("y' (mm, posterior → anterior)")
        ax.set_ylabel("fraction" if "fraction" in title else "area (mm²)")
        ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    for ax in axs.ravel()[len(panels):]:
        ax.axis("off")
    axs[0, 0].legend(frameon=False)
    fig.suptitle("Coronal cross-sectional area profiles (muscle-series labels; grey band = matched range). "
                 "Merged groups count towards 'Total muscle' only.", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "csa_profiles.png", dpi=100); plt.close(fig)

    fig, axs = plt.subplots(1, len(M.NAMES), figsize=(3.8 * len(M.NAMES), 3.8), sharey=True, squeeze=False)
    for ax, n in zip(axs[0], M.NAMES):
        for side in "RL":
            f = RES / f"perp_{side}_{n}.csv"
            if f.exists() and f.stat().st_size > 5:
                p = pd.read_csv(f)
                if len(p):
                    ax.plot(p.y, p.thickness_mm.where(p.valid), color=SIDE_COL[side], lw=2, label={"R": "Right", "L": "Left"}[side])
                    ax.plot(p.y, p.thickness_mm.where(~p.valid), color=SIDE_COL[side], lw=1, ls=":", alpha=0.7)
        ax.set_title(n); ax.set_xlabel("y' (mm)"); ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].set_ylabel("perpendicular thickness (mm)"); axs[0, 0].legend(frameon=False)
    fig.suptitle("Antero-posterior thickness profiles of the individually separated muscle parts (dotted = section touches another "
                 "label, not used)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "thickness_profiles.png", dpi=100); plt.close(fig)


def poi_figures():
    """One context figure per configured point of interest (8 mm box) with segmentation contours."""
    pois = F.cfg().get("points_of_interest") or []
    if not pois:
        return
    lab = full_labels()
    s_mu, s_t1 = F.series("muscle"), F.series("t1")
    vols = ((F.resample(s_mu), f"S{s_mu}"), (both_sides_volume(s_t1), f"S{s_t1} (registered)"))
    codes = MUSCLE_CODES + [10]
    for n_poi, poi in enumerate(pois, 1):
        o = F.to_frame(poi["ras"])
        j = Me.jy(o[1]); k = int(round((o[2] - F.Z[0]) / S)); i = int(round((o[0] - F.X[0]) / S))
        fig, axs = plt.subplots(2, 3, figsize=(15, 9.5))
        for r, (v, nm) in enumerate(vols):
            hi = window_hi(v)
            planes = [(v[:, j, :], lab[:, j, :], (F.X[0], F.X[1], F.Z[0], F.Z[1]), (o[0], o[2]), True, "coronal"),
                      (v[:, :, k], lab[:, :, k], (F.X[0], F.X[1], F.Y[0], F.Y[1]), (o[0], o[1]), True, "axial"),
                      (v[i], lab[i], (F.Y[0], F.Y[1], F.Z[0], F.Z[1]), (o[1], o[2]), False, "sagittal")]
            for c, (img, lb, ext, pt, flip, pn) in enumerate(planes):
                ax = axs[r, c]
                ax.imshow(img.T, origin="lower", cmap="gray", vmin=0, vmax=hi, extent=ext)
                overlay(ax, lb, ext, codes, lw=0.8)
                ax.add_patch(plt.Rectangle((pt[0] - 4, pt[1] - 4), 8, 8, fill=False, ec=COL["poi"], lw=1.5))
                ax.set_xlim(*((pt[0] + 25, pt[0] - 25) if flip else (pt[0] - 25, pt[0] + 25)))
                ax.set_ylim(pt[1] - 20, pt[1] + 20)
                ax.set_title(f"{nm}, {pn} through {poi['label']}", fontsize=9)
        fig.suptitle(f"{poi['label']} (8 mm box) with phase-3 segmentation contours; coronal/axial: patient right at left",
                     fontsize=10)
        fig.tight_layout(); fig.savefig(FIG / f"poi_{n_poi}_context.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    init()
    for d in (FIG, SEG):
        d.mkdir(parents=True, exist_ok=True)
    df, U = tables()
    print(df.to_string())
    print("labels present:", export(U))
    legend_fig()
    ys = [float(y) for y in np.round(np.linspace(Y_LO, Y_HI, 9), 1)]
    s_mu, s_t1 = F.series("muscle"), F.series("t1")
    coronal_series(s_mu, ys, "coronal_muscle_series.png", codes=MUSCLE_CODES + [10],
                   title=f"Series {s_mu} (muscle series): muscle and optic nerve contours")
    coronal_series(s_t1, ys, "coronal_t1.png",
                   title=f"Series {s_t1} (T1, registered per orbit to the muscle series): all contours incl. fat compartments")
    if (F.cfg().get("series") or {}).get("t2_coronal") is not None:
        s_t2 = F.series("t2_coronal")
        coronal_series(s_t2, ys[::2], "coronal_t2.png", codes=MUSCLE_CODES + [10],
                       title=f"Series {s_t2} (coronal T2) resampled to frame H, not registered: muscle and optic nerve contours")
    axial_sagittal(); profile_charts(); poi_figures()
