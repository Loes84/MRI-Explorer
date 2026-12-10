"""EXPERIMENTAL - did not give reliable results on the development dataset (tracking/delineation failed
for the cisternal trigeminal nerve); kept because phase2_bilateral_views.py uses symmetric_frame() and as a
starting point. Do not report its measurements without visual verification.

Phase 2: semi-automated tracking and cross-section measurement of a dark tubular structure in bright CSF
(intended: cisternal trigeminal nerve on heavily T2-weighted 3D series). Run per side from a seed point.

Method (conventional image processing, no model):
1. Tracking: consecutive planes perpendicular to an initial direction (1 mm apart). In each plane the image is
   sampled (trilinear, 0.1 mm grid), smoothed (Gaussian sigma 0.4 mm), and the centre is moved to the darkest point
   within `search_mm` of the prediction. A point counts as "enclosed by CSF" when, along >= 75 % of 16 radial rays,
   the intensity rises above the local half-maximum within 4 mm. Tracking stops after 2 non-enclosed planes.
2. Direction: principal axis of the enclosed centre points.
3. Measurement: planes perpendicular to that axis every 0.5 mm. Local half-maximum threshold
   T = Imin + f * (Icsf - Imin), with Imin = smoothed minimum at the centre and Icsf = 90th percentile within 4 mm;
   the connected dark region containing the centre (limited to 3.5 mm radius) gives the cross-sectional area,
   equivalent diameter and max/min extent. f in {0.4, 0.5, 0.6} gives the threshold sensitivity.
Seeds, directions and results live in results/trigeminal/ (git-ignored).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_bilateral as b  # noqa: E402

STEP = 0.1


def perp_basis(d):
    d = d / np.linalg.norm(d)
    a = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(a, d); u /= np.linalg.norm(u)
    v = np.cross(d, u)
    return u, v


def plane(sn, p, d, half=6.0):
    u, v = perp_basis(d)
    img, ext, pts = b.sample(sn, p, u, v, (2 * half, 2 * half), STEP, "R")
    return ndimage.gaussian_filter(np.nan_to_num(img), 0.4 / STEP), img, u, v, pts


def enclosed(sm, ci, cj, thr):
    n_ok = 0
    for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        r = np.arange(1, int(4 / STEP))
        ii = np.clip((ci - r * np.sin(ang)).astype(int), 0, sm.shape[0] - 1)
        jj = np.clip((cj + r * np.cos(ang)).astype(int), 0, sm.shape[1] - 1)
        n_ok += bool((sm[ii, jj] > thr).any())
    return n_ok / 16


def local_min(sm, pts, search_mm):
    c = np.array(sm.shape) // 2
    yy, xx = np.ogrid[:sm.shape[0], :sm.shape[1]]
    mask = (yy - c[0]) ** 2 + (xx - c[1]) ** 2 <= (search_mm / STEP) ** 2
    idx = np.unravel_index(np.argmin(np.where(mask, sm, np.inf)), sm.shape)
    return idx, pts[idx]


def half_max(sm, ci, cj, f):
    yy, xx = np.ogrid[:sm.shape[0], :sm.shape[1]]
    disk4 = (yy - ci) ** 2 + (xx - cj) ** 2 <= (4 / STEP) ** 2
    icsf = np.percentile(sm[disk4], 90)
    imin = sm[ci, cj]
    return imin + f * (icsf - imin), icsf, imin


def track(sn, seed, direction, max_steps=25, search_mm=1.5):
    d0 = np.asarray(direction, float) / np.linalg.norm(direction)
    out = []
    for sgn in (1, -1):
        p = np.asarray(seed, float); misses = 0
        for k in range(max_steps):
            sm, _, u, v, pts = plane(sn, p, d0)
            (ci, cj), q = local_min(sm, pts, search_mm)
            thr, _, _ = half_max(sm, ci, cj, 0.5)
            frac = enclosed(sm, ci, cj, thr)
            if k > 0 or sgn == 1:
                out.append({"t": sgn * k, "point": q.tolist(), "enclosed": frac})
            misses = misses + 1 if frac < 0.75 else 0
            if misses >= 2:
                break
            p = q + sgn * d0 * 1.0
    out.sort(key=lambda r: r["t"])
    return out


def measure(sn, pts_enclosed, fs=(0.4, 0.5, 0.6)):
    P = np.array(pts_enclosed)
    c = P.mean(0); _, _, vt = np.linalg.svd(P - c); d = vt[0]
    ts = (P - c) @ d
    res = []
    for t in np.arange(ts.min(), ts.max() + 1e-6, 0.5):
        p = c + t * d
        sm, raw, u, v, pts = plane(sn, p, d)
        (ci, cj), q = local_min(sm, pts, 1.0)
        row = {"t_mm": round(float(t), 2), "centre": q.round(2).tolist()}
        for f in fs:
            thr, icsf, imin = half_max(sm, ci, cj, f)
            lab, _ = ndimage.label(sm < thr)
            reg = lab == lab[ci, cj]
            yy, xx = np.ogrid[:sm.shape[0], :sm.shape[1]]
            reg &= (yy - ci) ** 2 + (xx - cj) ** 2 <= (3.5 / STEP) ** 2
            area = reg.sum() * STEP ** 2
            iy, ix = np.nonzero(reg)
            coords = np.c_[iy, ix] * STEP
            if len(coords) > 3:
                ev = np.linalg.eigvalsh(np.cov(coords.T))
                ext = 4 * np.sqrt(np.maximum(ev, 0))  # ~full width for an ellipse
            else:
                ext = [np.nan, np.nan]
            touches = bool(((yy - ci) ** 2 + (xx - cj) ** 2 >= (3.3 / STEP) ** 2)[reg].any()) if reg.any() else False
            row[f"f{f}"] = {"area_mm2": round(float(area), 2), "eq_diam_mm": round(float(2 * np.sqrt(area / np.pi)), 2),
                            "minor_mm": round(float(ext[0]), 2), "major_mm": round(float(ext[1]), 2),
                            "leaks_to_radius_limit": touches, "contrast": round(float((icsf - imin) / max(icsf, 1e-6)), 3)}
        res.append(row)
    return {"axis_centre": c.round(2).tolist(), "axis_dir": d.round(4).tolist(), "planes": res}


# ---------------------------------------------------------------------------------------------------------------
# 3D "enclosed dark structure" analysis (preferred method; identical processing for right and mirrored left)
# ---------------------------------------------------------------------------------------------------------------
def symmetric_frame(sn):
    n, off = b.plane_of(sn)
    u = n / np.linalg.norm(n)                     # lateral (towards patient right)
    v = np.array([0, 0, 1.0]); v = v - (v @ u) * u; v /= np.linalg.norm(v)  # superior
    w = np.cross(v, u)                             # anterior (right-handed: u x w = v)
    return n, off, u, w, v


def block(sn, side, lat, ant, sup, zc, step=0.2):
    """Sample a block in the symmetric frame. lat/ant/sup = (min, max) in mm; lateral measured from the midsagittal
    plane (positive = towards the examined side; the left block is the mirror image of the right block)."""
    n, off, u, w, v = symmetric_frame(sn)
    o = np.array([0.0, 0.0, zc]); o = o - ((o @ n) - off) * n
    a = np.arange(lat[0], lat[1] + 1e-6, step); y = np.arange(ant[0], ant[1] + 1e-6, step); z = np.arange(sup[0], sup[1] + 1e-6, step)
    A_, Y_, Z_ = np.meshgrid(a, y, z, indexing="ij")
    pts = o + A_[..., None] * u + Y_[..., None] * w + Z_[..., None] * v
    if side == "L":
        pts = b.reflect_points(pts, n, off)
    data, aff = b.vol(sn)
    ijk = np.linalg.solve(aff, np.concatenate([pts.reshape(-1, 3).T, np.ones((1, A_.size))]))[:3]
    img = ndimage.map_coordinates(data, ijk, order=1, cval=0.0, prefilter=False).reshape(A_.shape)
    return img, (a, y, z), pts


def enclosed_dark(img, thr, axis=1):
    """2D holes in the CSF mask (img > thr) in each plane perpendicular to `axis`, stacked to 3D."""
    csf = img > thr
    holes = np.zeros_like(csf)
    for k in range(img.shape[axis]):
        sl = [slice(None)] * 3; sl[axis] = k
        c = csf[tuple(sl)]
        holes[tuple(sl)] = ndimage.binary_fill_holes(c) & ~c
    return holes


def tube_stats(mask, step):
    pts = np.argwhere(mask) * step
    if len(pts) < 10:
        return None
    c = pts.mean(0); _, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    t = (pts - c) @ vt[0]
    length = t.max() - t.min() + step
    vol = mask.sum() * step ** 3
    return {"volume_mm3": round(float(vol), 2), "length_mm": round(float(length), 2),
            "mean_csa_mm2": round(float(vol / length), 2), "axis": vt[0].round(3).tolist(),
            "centroid_block_mm": c.round(2).tolist()}
