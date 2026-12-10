"""Phase 2: voxel-wise left-right asymmetry screen within one series (no inter-series registration).

For each voxel x: M(x) = I(S(x)), where S is the reflection about the estimated midsagittal plane
(phase2_symmetry.py). Both images are smoothed (Gaussian, sigma_mm). Large-scale intensity differences between the
two sides (coil sensitivity) are removed by dividing out the ratio of heavily smoothed images (sigma 15 mm).
Asymmetry index AI = (I - M') / mean(I, M'); z = AI / (1.4826 * MAD of AI within the head).
Clusters with |z| >= z_thr and volume >= min_mm3 on the RIGHT half are listed per anatomical search box
(boxes are coarse spatial search regions, not anatomical labels). Because AI is antisymmetric, a right-side cluster
with z > 0 means "right brighter than its mirrored left counterpart"; z < 0 means "right darker".
Output: results/trigeminal/investigation/asym_sXX.json (+ provenance). No volume is saved.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_bilateral as b  # noqa: E402
from mriai import provenance  # noqa: E402

INV = b.INV
CFG = json.loads((b.ROOT / "config" / "phase2.json").read_text(encoding="utf-8"))["asymmetry"]


def world_grid(aff, shape):
    ii, jj, kk = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    return (aff @ np.stack([ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)]))[:3].T


def screen(sn, sigma_mm, z_thr, min_mm3):
    data, aff = b.vol(sn)
    sp = np.linalg.norm(aff[:3, :3], axis=0)
    n, off = b.plane_of(sn)
    W = world_grid(aff, data.shape)
    Wm = b.reflect_points(W, n, off)
    ijk = np.linalg.solve(aff, np.c_[Wm, np.ones(len(Wm))].T)[:3]
    M = ndimage.map_coordinates(data, ijk, order=1, cval=0.0, prefilter=False).reshape(data.shape)
    sig = [sigma_mm / s for s in sp]
    Is, Ms = ndimage.gaussian_filter(data, sig), ndimage.gaussian_filter(M, sig)
    big = [15 / s for s in sp]
    head = Is > 0.1 * np.percentile(Is, 99)
    head &= Ms > 0.1 * np.percentile(Is, 99)
    bias = ndimage.gaussian_filter(np.where(head, Is, 0), big) / np.maximum(ndimage.gaussian_filter(np.where(head, Ms, 0), big), 1e-6)
    Mc = Ms * bias
    ai = np.where(head, (Is - Mc) / np.maximum((Is + Mc) / 2, 1e-6), 0)
    mad = np.median(np.abs(ai[head] - np.median(ai[head])))
    z = ai / (1.4826 * mad)
    lat = (W @ n - off).reshape(data.shape)  # signed distance from midsagittal plane (+ = right)
    vox_mm3 = float(np.prod(sp))
    out = []
    for name, box in CFG["boxes"].items():
        a0, a1 = box["lat"]; y0, y1 = box["y"]; z0, z1 = box["z"]
        inbox = (lat >= a0) & (lat <= a1) & (W[:, 1].reshape(data.shape) >= y0) & (W[:, 1].reshape(data.shape) <= y1) \
            & (W[:, 2].reshape(data.shape) >= z0) & (W[:, 2].reshape(data.shape) <= z1) & head
        for sign in (1, -1):
            lab, nl = ndimage.label(inbox & (sign * z >= z_thr))
            if nl == 0:
                continue
            idx = np.arange(1, nl + 1)
            vols = ndimage.sum(np.ones_like(z), lab, idx) * vox_mm3
            for i in idx[vols >= min_mm3]:
                m = lab == i
                pk = np.argmax(np.where(m, sign * z, -np.inf))
                pk_ijk = np.unravel_index(pk, z.shape)
                pw = W[np.ravel_multi_index(pk_ijk, z.shape)]
                out.append({"box": name, "sign": "right brighter" if sign > 0 else "right darker",
                            "volume_mm3": round(float(m.sum() * vox_mm3), 1), "peak_z": round(float(z[pk_ijk]), 1),
                            "peak_ai": round(float(ai[pk_ijk]), 2), "peak_ras": pw.round(1).tolist(),
                            "lateral_mm": round(float(lat[pk_ijk]), 1),
                            "mirror_ras": b.reflect_points(pw, n, off).round(1).tolist()})
    out.sort(key=lambda r: -abs(r["peak_z"]) * r["volume_mm3"] ** 0.5)
    return out, float(1.4826 * mad)


if __name__ == "__main__":
    series = [int(s) for s in sys.argv[1:]] or CFG["series"]
    for sn in series:
        p = CFG["params"][str(sn)]
        cl, noise = screen(sn, p["sigma_mm"], p["z_thr"], p["min_mm3"])
        res = {"series": sn, "params": p, "ai_robust_sd": round(noise, 4), "n_clusters": len(cl), "clusters": cl,
               "provenance": provenance.record("phase2_asymmetry.py", {"series": sn, **p, "boxes": CFG["boxes"]})}
        (INV / f"asym_s{sn:02d}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"series {sn}: AI robust SD {noise:.3f}; {len(cl)} clusters")
        for c in cl[:12]:
            print("  ", c["box"], c["sign"], c["volume_mm3"], "mm3 z", c["peak_z"], "at", c["peak_ras"], "lat", c["lateral_mm"])
