"""Phase 2: multi-series matched bilateral views at candidate locations (from the asymmetry screen).
Rows = series; columns = right axial, left-mirrored axial, right coronal, left-mirrored coronal (symmetric frame).
The orange '+' marks the candidate point (right) and its mirror counterpart (left). Display sampling only."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_bilateral as b  # noqa: E402
from phase2_bilateral_views import frame_vectors  # noqa: E402

OUT = b.INV / "candidates"


def candidate_figure(name, p, series, size=40, step=0.15, title=""):
    fig, axs = plt.subplots(len(series), 4, figsize=(16, 4.1 * len(series)), squeeze=False)
    for r, sn in enumerate(series):
        d, _ = b.vol(sn)
        vmax = float(np.percentile(d[d > 0], 99.5))
        fv = frame_vectors(sn)
        for c, (pl, side) in enumerate([("axial", "R"), ("axial", "L"), ("coronal", "R"), ("coronal", "L")]):
            u = -fv["lat"]
            v = fv["ant"] if pl == "axial" else fv["sup"]
            img, ext, _ = b.sample(sn, p, u, v, (size, size), step, side)
            ax = axs[r, c]
            ax.imshow(img, cmap="gray", vmin=0, vmax=vmax, extent=ext, interpolation="bilinear")
            ax.plot([0], [0], marker="+", color="#f47230", ms=16, mew=1.3)
            ax.set_title(f"S{sn} {pl} {'RIGHT' if side == 'R' else 'LEFT (mirrored)'}", fontsize=9)
            ax.set_xticks(np.arange(-size // 2, size // 2 + 1, 5)); ax.set_yticks(np.arange(-size // 2, size // 2 + 1, 5))
            ax.tick_params(labelsize=6); ax.grid(alpha=0.12)
    fig.suptitle(f"{name}: {title}  point RAS {np.round(p, 1).tolist()} (right); x-axis: lateral to screen left; "
                 f"axial: anterior up; coronal: superior up", fontsize=9)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=62)
    plt.close(fig)


if __name__ == "__main__":
    cfg = json.loads((b.ROOT / "config" / "phase2.json").read_text(encoding="utf-8"))["candidates"]
    only = sys.argv[1:]
    for name, c in ((k, v) for k, v in cfg.items() if not k.startswith("_")):
        if not only or name in only:
            candidate_figure(name, np.array(c["ras"], float), c["series"], c.get("size", 40), title=c.get("title", ""))
            print("wrote", name)
