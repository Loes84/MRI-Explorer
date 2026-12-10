"""Phase 2: matched bilateral figure at a point: rows = axial / coronal / sagittal planes of the symmetric frame,
columns = RIGHT and LEFT-mirrored. Patient right lateral is on screen left in both columns (left is mirrored into the
same orientation). Display sampling only (trilinear). Usage from other scripts: bilateral_figure(...)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_bilateral as b  # noqa: E402
import phase2_cisternal_nerve as cn  # noqa: E402

PLANES = {"axial": ("lat", "ant"), "coronal": ("lat", "sup"), "sagittal": ("ant", "sup")}


def frame_vectors(sn):
    _, _, u, w, v = cn.symmetric_frame(sn)
    return {"lat": u, "ant": w, "sup": v}


def bilateral_figure(sn, p_right, out, size=40, step=0.15, title="", planes=("axial", "coronal", "sagittal"),
                     window=None, marker=True):
    d, _ = b.vol(sn)
    vmin, vmax = window or (0, float(np.percentile(d[d > 0], 99.5)))
    fv = frame_vectors(sn)
    fig, axs = plt.subplots(len(planes), 2, figsize=(9, 4.4 * len(planes)), squeeze=False)
    for r, pl in enumerate(planes):
        h, vv = PLANES[pl]
        u = -fv[h] if h == "lat" else (-fv[h] if pl == "sagittal" else fv[h])  # lat: lateral to screen left
        v = fv[vv]
        if pl == "sagittal":
            u = -fv["ant"]  # anterior on screen left
        for c, side in enumerate("RL"):
            img, ext, _ = b.sample(sn, p_right, u, v, (size, size), step, side)
            ax = axs[r, c]
            ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, extent=ext, interpolation="bilinear")
            if marker:
                ax.plot([0], [0], marker="+", color="#f47230", ms=14, mew=1.2)
            ax.set_title(f"{'RIGHT' if side == 'R' else 'LEFT (mirrored)'} | S{sn} {pl}", fontsize=9)
            ax.set_xticks(np.arange(-size // 2, size // 2 + 1, 5)); ax.set_yticks(np.arange(-size // 2, size // 2 + 1, 5))
            ax.tick_params(labelsize=6); ax.grid(alpha=0.15)
            lab = {"axial": ("lateral", "anterior"), "coronal": ("lateral", "superior"), "sagittal": ("anterior", "superior")}[pl]
            ax.set_xlabel(f"mm (← {lab[0]})", fontsize=7); ax.set_ylabel(f"mm (↑ {lab[1]})", fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=80)
    plt.close(fig)
