"""Phase 2: half-maximum measurement of a focal bright structure in native slices (no resampling).

Peak = maximum of the lightly smoothed image (sigma 0.5 mm in-plane) within `search_mm` of the given point.
Background = median of the native slice in an annulus 6-10 mm around the peak.
Region = connected pixels above background + f*(peak - background) in each native slice (f = 0.4/0.5/0.6),
restricted to 8 mm from the peak. Leak flag: region reaches the 8 mm limit (measurement then unreliable).
Reports per slice: area, equivalent diameter, max in-plane extent (Feret), and through-slice extent
(number of slices x slice spacing; coarse). Writes JSON + QC figure with contours.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_bilateral as b  # noqa: E402


def measure(sn, point, search_mm=3.0, fs=(0.4, 0.5, 0.6)):
    data, aff = b.vol(sn)
    sp = np.linalg.norm(aff[:3, :3], axis=0)
    sax = int(np.argmax(sp)) if sp.max() >= 2 else 2  # slice axis: thick axis for 2D stacks, else third axis
    inpl = [a for a in range(3) if a != sax]
    sm = ndimage.gaussian_filter(data, [0.5 / sp[a] if a != sax else 0 for a in range(3)])
    c = np.linalg.solve(aff, np.append(point, 1))[:3]
    r = np.ceil(search_mm / sp).astype(int)
    lo = np.maximum(np.round(c).astype(int) - r, 0); hi = np.minimum(np.round(c).astype(int) + r + 1, data.shape)
    sub = sm[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    pk = np.array(np.unravel_index(np.argmax(sub), sub.shape)) + lo
    peak_world = (aff @ np.append(pk, 1))[:3]
    res = {"series": sn, "peak_ras": peak_world.round(1).tolist(), "slice_axis": sax,
           "slice_spacing_mm": round(float(sp[sax]), 2), "pixel_mm": [round(float(sp[a]), 3) for a in inpl], "by_f": {}}
    pk_val = float(sm[tuple(pk)])
    qc = {}
    for f in fs:
        rows = []
        for dk in range(-6, 7):
            k = pk[sax] + dk
            if not 0 <= k < data.shape[sax]:
                continue
            sl = np.take(sm, k, axis=sax)
            ci, cj = pk[inpl[0]], pk[inpl[1]]
            ii, jj = np.meshgrid(np.arange(sl.shape[0]) * sp[inpl[0]], np.arange(sl.shape[1]) * sp[inpl[1]], indexing="ij")
            dist = np.hypot(ii - ci * sp[inpl[0]], jj - cj * sp[inpl[1]])
            bg = float(np.median(sl[(dist >= 6) & (dist <= 10)]))
            thr = bg + f * (pk_val - bg)
            lab, _ = ndimage.label((sl > thr) & (dist <= 8))
            # component containing (or nearest to) the peak column
            cand = lab[(dist <= 1.5)]
            cand = cand[cand > 0]
            if cand.size == 0:
                continue
            reg = lab == np.bincount(cand).argmax()
            leak = bool(reg[dist >= 7.6].any())
            pts = np.c_[ii[reg], jj[reg]]
            fer = float(pdist(pts).max()) if len(pts) > 1 else 0.0
            area = float(reg.sum() * sp[inpl[0]] * sp[inpl[1]])
            rows.append({"slice_offset": dk, "area_mm2": round(area, 1), "eq_diam_mm": round(2 * np.sqrt(area / np.pi), 1),
                         "feret_mm": round(fer, 1), "leak": leak, "bg": round(bg, 1), "thr": round(thr, 1)})
            if f == 0.5:
                qc[dk] = (sl, reg)
        ok = [r for r in rows if not r["leak"]]
        res["by_f"][str(f)] = {"slices": rows, "n_slices": len(ok),
                               "through_slice_extent_mm": round(len(ok) * float(sp[sax]), 1),
                               "max_area_mm2": max([r["area_mm2"] for r in ok], default=None),
                               "max_feret_mm": max([r["feret_mm"] for r in ok], default=None),
                               "any_leak": any(r["leak"] for r in rows)}
    return res, qc, pk, inpl, sp


def qc_figure(sn, qc, pk, inpl, sp, out, half=10):
    ks = sorted(qc)
    fig, axs = plt.subplots(1, len(ks), figsize=(2.6 * len(ks), 2.8), squeeze=False)
    for ax, k in zip(axs[0], ks):
        sl, reg = qc[k]
        ci, cj = pk[inpl[0]], pk[inpl[1]]
        hi_, hj = int(half / sp[inpl[0]]), int(half / sp[inpl[1]])
        a0, a1, b0, b1 = max(ci - hi_, 0), ci + hi_, max(cj - hj, 0), cj + hj
        ax.imshow(sl[a0:a1, b0:b1].T, cmap="gray", origin="lower", aspect=sp[inpl[1]] / sp[inpl[0]])
        ax.contour(reg[a0:a1, b0:b1].T.astype(float), levels=[0.5], colors="#f47230", linewidths=0.8, origin="lower")
        ax.set_title(f"S{sn} slice {k:+d}", fontsize=8); ax.axis("off")
    fig.suptitle(f"Series {sn}: half-maximum region (f=0.5) in native slices (orientation = voxel axes, not radiological)", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=80); plt.close(fig)


if __name__ == "__main__":
    name = sys.argv[1]; point = np.array([float(x) for x in sys.argv[2].split(",")])
    (b.INV / "candidates").mkdir(parents=True, exist_ok=True)
    out = {}
    for sn in [int(s) for s in sys.argv[3].split(",")]:
        res, qc, pk, inpl, sp = measure(sn, point)
        qc_figure(sn, qc, pk, inpl, sp, b.INV / "candidates" / f"{name}_measure_s{sn:02d}.png")
        out[sn] = res
        f5 = res["by_f"]["0.5"]
        print(f"S{sn} peak {res['peak_ras']} slices {f5['n_slices']}x{res['slice_spacing_mm']} -> {f5['through_slice_extent_mm']} mm; "
              f"max area {f5['max_area_mm2']} mm2; max Feret {f5['max_feret_mm']} mm; leak {f5['any_leak']}; "
              + "; ".join(f"f{f}: area {v['max_area_mm2']} feret {v['max_feret_mm']} n {v['n_slices']} leak {v['any_leak']}" for f, v in res["by_f"].items()))
    (b.INV / "candidates" / f"{name}_measure.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
