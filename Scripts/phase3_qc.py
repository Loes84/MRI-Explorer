"""Phase 3 QC figures: segmentation contours on the original-intensity image (frame H, 0.5 mm) in coronal, axial and
sagittal-oblique planes, both sides with identical layout (left mirrored). Usage:
  uv run python Scripts/phase3_qc.py <series> <f> [coronal|axial|sagittal]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3_frame as F  # noqa: E402
import phase3_muscles as M  # noqa: E402

OUT = F.ROOT / "results" / "orbit" / "qc"
S = F.STEP


COLORS = M.CFG.get("colors") or {}


def code_colors(groups):
    cols = {i + 1: COLORS.get(n, [0.6, 0.6, 0.6]) for i, n in enumerate(M.NAMES)}
    for g in range(len(groups)):
        cols[10 + g] = COLORS.get("merged", [0.7, 0.45, 0.85])
    return cols


def y_view():
    """Displayed y' range: the tracking window plus margins, so that the globe stays visible."""
    return M.Y_LIM[0] - 2, M.Y_LIM[1] + 8


def default_ys():
    return list(np.arange(M.Y_LIM[0], M.Y_LIM[1] + 0.1, (M.Y_LIM[1] - M.Y_LIM[0]) / 17))


def default_zs():
    z = F.req("orbit_centre_lat_y_z")[2]
    return tuple(round(z + d) for d in (-12, -6, 0, 6, 12))


def default_lats():
    """Five sagittal planes from 16 mm medial to 4 mm lateral of the configured orbit centre."""
    lat = F.req("orbit_centre_lat_y_z")[0]
    return tuple(np.round(np.linspace(lat - 16, lat + 4, 5)).tolist())


def load(sn, side, f, prefix="lab"):
    lab = np.load(F.WORK / "muscles" / f"{prefix}_s{sn}_{side}_f{f}.npy")
    meta = json.loads((F.WORK / "muscles" / f"summary_s{sn}.json").read_text())[f"{side}_f{f}"]
    return lab, meta["groups"]


def contours(ax, lab2d, cols, extent):
    for code, c in cols.items():
        m = lab2d == code
        if m.any():
            ax.contour(m.T.astype(float), levels=[0.5], colors=[c], linewidths=1.0, extent=extent, origin="lower")


def coronal(sn, f, img_sn=None, ys=None, name=None):
    img_sn = img_sn or sn
    v = F.resample(img_sn)
    ys = ys or default_ys()
    fig, axs = plt.subplots(4, (len(ys) + 1) // 2, figsize=(2.6 * ((len(ys) + 1) // 2), 11))
    hi = np.percentile(v[v > 0], 99.5)
    ext = (0, F.X[1] + S, F.Z[0], F.Z[1] + S)
    for r, side in enumerate(("R", "L")):
        A = M.side_view(v, side)
        lab, groups = load(sn, side, f)
        cols = code_colors(groups)
        for c, y in enumerate(ys):
            ax = axs[2 * r + c // ((len(ys) + 1) // 2), c % ((len(ys) + 1) // 2)]
            j = int(round((y - F.Y[0]) / S))
            ax.imshow(A[:, j, :].T, origin="lower", cmap="gray", vmin=0, vmax=hi, extent=ext)
            contours(ax, lab[:, j, :], cols, ext)
            ax.set_xlim(M.LAT_LIM[1], M.LAT_LIM[0]); ax.set_ylim(*M.Z_LIM); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{side} y'={y:.0f}", fontsize=8)
    fig.suptitle(f"Series {img_sn} coronal, segmentation from series {sn}, f={f}. Lateral at left for both sides "
                 f"(left orbit mirrored). Colours per muscle as in config; merged groups share one colour", fontsize=9)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / (name or f"cor_seg{sn}_img{img_sn}_f{f}.png")
    fig.savefig(p, dpi=75); plt.close(fig)
    return p


def axial(sn, f, img_sn=None, zs=None, name=None):
    img_sn = img_sn or sn
    zs = zs or default_zs()
    v = F.resample(img_sn)
    hi = np.percentile(v[v > 0], 99.5)
    fig, axs = plt.subplots(2, len(zs), figsize=(3.4 * len(zs), 7.4))
    ext = (0, F.X[1] + S, F.Y[0], F.Y[1] + S)
    for r, side in enumerate(("R", "L")):
        A = M.side_view(v, side)
        lab, groups = load(sn, side, f)
        cols = code_colors(groups)
        for c, z in enumerate(zs):
            k = int(round((z - F.Z[0]) / S))
            ax = axs[r, c]
            ax.imshow(A[:, :, k].T, origin="lower", cmap="gray", vmin=0, vmax=hi, extent=ext)
            contours(ax, lab[:, :, k], cols, ext)
            ax.set_xlim(M.LAT_LIM[1], M.LAT_LIM[0]); ax.set_ylim(*y_view()); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{side} axial z'={z}", fontsize=8)
    fig.suptitle(f"Series {img_sn} axial (anterior up, lateral at left), seg series {sn}, f={f}", fontsize=9)
    fig.tight_layout()
    p = OUT / (name or f"ax_seg{sn}_img{img_sn}_f{f}.png")
    fig.savefig(p, dpi=75); plt.close(fig)
    return p


def sagittal(sn, f, img_sn=None, lats=None, name=None):
    img_sn = img_sn or sn
    lats = lats or default_lats()
    v = F.resample(img_sn)
    hi = np.percentile(v[v > 0], 99.5)
    fig, axs = plt.subplots(2, len(lats), figsize=(3.6 * len(lats), 6.4))
    ext = (F.Y[0], F.Y[1] + S, F.Z[0], F.Z[1] + S)
    for r, side in enumerate(("R", "L")):
        A = M.side_view(v, side)
        lab, groups = load(sn, side, f)
        cols = code_colors(groups)
        for c, la in enumerate(lats):
            i = int(round(la / S))
            ax = axs[r, c]
            ax.imshow(A[i].T, origin="lower", cmap="gray", vmin=0, vmax=hi, extent=ext)
            for code, col in cols.items():
                m = lab[i] == code
                if m.any():
                    ax.contour(m.T.astype(float), levels=[0.5], colors=[col], linewidths=1.0, extent=ext, origin="lower")
            ax.set_xlim(*y_view()); ax.set_ylim(*M.Z_LIM); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{side} sagittal lat={la} mm", fontsize=8)
    fig.suptitle(f"Series {img_sn} sagittal (anterior right), seg series {sn}, f={f}", fontsize=9)
    fig.tight_layout()
    p = OUT / (name or f"sag_seg{sn}_img{img_sn}_f{f}.png")
    fig.savefig(p, dpi=75); plt.close(fig)
    return p


if __name__ == "__main__":
    sn, f = int(sys.argv[1]), float(sys.argv[2])
    which = sys.argv[3:] or ["coronal", "axial", "sagittal"]
    for w in which:
        print(globals()[w](sn, f))
