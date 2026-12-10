"""Phase 2, step A: visual alignment check between MRI series (no registration).

For each pair (moving, reference) in the config, the moving series is shown in its own native voxel planes
(no interpolation of the moving image). The reference series is sampled at the same world positions
(trilinear, display only, nothing saved as a volume). Contours of the reference are drawn on the moving image,
so a misalignment appears as a systematic offset between contours and the underlying anatomy.

Config (git-ignored, dataset-specific): config/phase2.json, key "alignment":
  {"pairs": [{"moving": 6, "reference": 10}, ...],
   "points": [{"label": "...", "ras": [x, y, z], "fov_mm": 80}, ...]}   # optional; default = moving centre
Output: results/trigeminal/alignment/*.png + alignment_provenance.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter, map_coordinates  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mriai import config as C, provenance  # noqa: E402

ROOT = C.ROOT
NIFTI = ROOT / "NIfTI"
OUT = ROOT / "results" / "trigeminal" / "alignment"
CFG = json.loads((ROOT / "config" / "phase2.json").read_text(encoding="utf-8"))["alignment"]
CONTOUR_COLOR = "#f47230"  # reference palette, categorical slot 2
AXIS_NAMES = {0: ("R", "L"), 1: ("A", "P"), 2: ("S", "I")}  # (+, -) in RAS


def find_nifti(series_number: int) -> Path:
    for js in NIFTI.glob("*.json"):
        if json.loads(js.read_text(encoding="utf-8")).get("SeriesNumber") == series_number:
            return js.with_name(js.name[: -len(".json")] + ".nii.gz")
    raise FileNotFoundError(f"series {series_number}")


def load(sn: int):
    img = nib.load(find_nifti(sn))
    return np.asarray(img.dataobj, dtype=np.float32), img.affine


def window(v: np.ndarray) -> tuple[float, float]:
    v = v[np.isfinite(v) & (v > 0)]
    return (0.0, 1.0) if v.size == 0 else (float(np.percentile(v, 0.5)), float(np.percentile(v, 99.5)))


def native_plane(data, aff, ref, ref_aff, point, slice_axis, fov_mm):
    """Native slice of `data` through `point` plus the reference sampled at the same world positions."""
    idx = np.linalg.solve(aff, np.append(point, 1.0))[:3]
    k = int(np.clip(round(idx[slice_axis]), 0, data.shape[slice_axis] - 1))
    u, v = [a for a in range(3) if a != slice_axis]
    sp = np.linalg.norm(aff[:3, :3], axis=0)
    rng = []
    for a in (u, v):
        if fov_mm:
            h = fov_mm / 2 / sp[a]
            lo, hi = int(max(0, np.floor(idx[a] - h))), int(min(data.shape[a], np.ceil(idx[a] + h)))
        else:
            lo, hi = 0, data.shape[a]
        rng.append(np.arange(lo, hi))
    gu, gv = np.meshgrid(rng[0], rng[1], indexing="ij")
    vox = np.zeros((4, gu.size))
    vox[u], vox[v], vox[slice_axis], vox[3] = gu.ravel(), gv.ravel(), k, 1
    mov2d = data[tuple(vox[a].astype(int).reshape(gu.shape) for a in range(3))]
    world = aff @ vox
    ridx = np.linalg.solve(ref_aff, world)[:3]
    ref2d = map_coordinates(ref, ridx, order=1, cval=np.nan, prefilter=False).reshape(gu.shape)
    return mov2d, ref2d, (aff[:3, u], aff[:3, v]), (sp[u], sp[v]), k


def orient(img2d, du, dv):
    """Return (array rows=vertical, cols=horizontal, labels, swapped) in radiological display:
    patient right on screen left; superior/anterior up; anterior on the left in sagittal planes."""
    au, av = int(np.argmax(np.abs(du))), int(np.argmax(np.abs(dv)))
    # horizontal axis: x if present, else y
    if av == 0 or (au != 0 and av == 1 and au == 2):
        img2d, du, dv, au, av = img2d.T, dv, du, av, au
        swapped = True
    else:
        swapped = False
    arr = img2d.T  # rows = v (vertical), cols = u (horizontal)
    if dv[av] > 0:  # want top = + (S or A)
        arr = arr[::-1, :]
    if du[au] > 0:  # want screen-right = - (L or P)
        arr = arr[:, ::-1]
    h, vt = AXIS_NAMES[au], AXIS_NAMES[av]
    labels = dict(left=h[0], right=h[1], top=vt[0], bottom=vt[1])
    return arr, labels, swapped


def label(ax, lab):
    kw = dict(color="#ffd400", fontsize=8, fontweight="bold", transform=ax.transAxes)
    ax.text(0.01, 0.5, lab["left"], ha="left", va="center", **kw)
    ax.text(0.99, 0.5, lab["right"], ha="right", va="center", **kw)
    ax.text(0.5, 0.99, lab["top"], ha="center", va="top", **kw)
    ax.text(0.5, 0.01, lab["bottom"], ha="center", va="bottom", **kw)


def figure(pair, point, vols):
    m, r = pair["moving"], pair["reference"]
    (md, ma), (rd, ra) = vols[m], vols[r]
    sp = np.linalg.norm(ma[:3, :3], axis=0)
    axes = [int(np.argmax(sp))] if sp.max() >= 2.0 else [0, 1, 2]  # 2D stacks (thick slices): native slices only
    p = np.asarray(point["ras"], float) if point.get("ras") else (ma @ np.append((np.array(md.shape) - 1) / 2, 1))[:3]
    mw, rw = window(md), window(rd)
    fig, axs = plt.subplots(len(axes), 3, figsize=(13, 4.3 * len(axes)), squeeze=False)
    for row, a in enumerate(axes):
        mov2d, ref2d, (du, dv), (su, sv), k = native_plane(md, ma, rd, ra, p, a, point.get("fov_mm"))
        mo, lab, sw = orient(mov2d, du, dv)
        ro, _, _ = orient(ref2d, du, dv)
        aspect = (su / sv) if sw else (sv / su)
        finite = ro[np.isfinite(ro)]
        levels = sorted(set(np.percentile(finite[finite > 0], [30, 70]))) if finite.size and (finite > 0).any() else []
        for col, (img, w, title) in enumerate([(mo, mw, f"Series {m} (native slice {k})"),
                                               (mo, mw, f"Series {m} + series {r} contours"),
                                               (ro, rw, f"Series {r} sampled at same positions")]):
            ax = axs[row, col]
            ax.imshow(img, cmap="gray", vmin=w[0], vmax=w[1], aspect=aspect, interpolation="nearest")
            if col == 1 and levels:
                smooth = gaussian_filter(np.nan_to_num(ro, nan=0.0), 1.5)  # contour display only
                ax.contour(smooth, levels=levels, colors=CONTOUR_COLOR, linewidths=0.5)
            ax.set_title(title, fontsize=9)
            ax.set_xticks([]), ax.set_yticks([])
            label(ax, lab)
    fig.suptitle(f"Alignment check, series {m} vs {r}: {point.get('label', 'centre of moving series')} "
                 f"(RAS {p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f} mm). Display only; no registration.", fontsize=10)
    fig.tight_layout()
    return fig


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    series = sorted({s for pr in CFG["pairs"] for s in (pr["moving"], pr["reference"])})
    vols = {s: load(s) for s in series}
    written = []
    for pr in CFG["pairs"]:
        pts = [pt for pt in CFG.get("points", []) if pr["moving"] in pt.get("series", [pr["moving"]])] or [{}]
        for i, pt in enumerate(pts):
            name = f"align_s{pr['moving']}_vs_s{pr['reference']}_{i:02d}.png"
            fig = figure(pr, pt, vols)
            fig.savefig(OUT / name, dpi=110)
            plt.close(fig)
            written.append(name)
            print("wrote", name)
    prov = provenance.record("phase2_alignment_check.py", {"config": CFG, "outputs": written,
                                                           "sampling": "reference trilinear, display only"})
    (OUT / "alignment_provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
