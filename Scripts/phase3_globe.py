"""Phase 3: globe sphere fit (frame H, per side, left mirrored).

Rays from an approximate centre in directions covering the posterior and equatorial globe (angle to the anterior
axis >= 50 deg, i.e. lens/cornea excluded). Along each ray (0.1 mm steps) the inner globe boundary is the first
crossing of half-maximum between the vitreous level (median within 5 mm of the centre) and the maximum along the ray
within 16 mm. Least-squares sphere fit; rays with residual > 3 x MAD are rejected; centre is re-estimated twice.
Fat-suppressed post-contrast T1 (series.muscle): boundary = vitreous / enhancing choroid-sclera ("inner" radius).
Non-FS T1 (series.t1): vitreous / orbital fat or muscle - reported separately as a cross-check of the centre.
Starting centre and apex search window: config/phase3.json (globe_seed_lat_y_z, apex_search).
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3_frame as F  # noqa: E402

S = F.STEP


def fibonacci_dirs(n=600):
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n); th = np.pi * (1 + 5 ** 0.5) * k
    return np.c_[np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)]


def sphere_fit(P):
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    r = np.sqrt(c[3] + (c[:3] ** 2).sum())
    return c[:3], r


def fit(sn, side, c0=None, sigma=0.5, vol=None):
    """sn: series number (frame-H resampling) or, if vol is given, a frame-H array (e.g. a registered series).
    c0: approximate globe centre (lat, y', z') in frame H; default config globe_seed_lat_y_z (set on the images being analysed)."""
    c0 = F.req("globe_seed_lat_y_z") if c0 is None else c0
    v = nd.gaussian_filter(F.resample(sn) if vol is None else vol, sigma / S)
    A = F.side_view(v, side)
    origin = np.array([0.0, F.Y[0], F.Z[0]])
    c = np.array(c0, float)
    D = fibonacci_dirs()
    D = D[D[:, 1] <= np.cos(np.radians(50))]          # exclude the anterior cap (lens, cornea, lids)
    t = np.arange(0, 16, 0.1)
    for it in range(3):
        pts = c[None, None] + D[:, None] * t[None, :, None]
        ijk = ((pts - origin) / S).reshape(-1, 3).T
        prof = nd.map_coordinates(A, ijk, order=1).reshape(len(D), len(t))
        vit = np.median(prof[:, t < 5])
        P = []
        for d, p in zip(D, prof):
            mx = p.max()
            half = vit + 0.5 * (mx - vit)
            above = np.nonzero((p > half) & (t > 6))[0]
            if len(above):
                P.append(c + d * t[above[0]])
        P = np.array(P)
        for _ in range(2):
            cc, r = sphere_fit(P)
            res = np.linalg.norm(P - cc, axis=1) - r
            mad = np.median(np.abs(res - np.median(res)))
            P = P[np.abs(res - np.median(res)) <= 3 * 1.4826 * mad + 1e-6]
        c = cc
    res = np.linalg.norm(P - c, axis=1) - r
    return {"centre_lat_y_z": c.round(2).tolist(), "radius_mm": round(float(r), 2), "n_points": int(len(P)),
            "rms_residual_mm": round(float(np.sqrt((res ** 2).mean())), 2)}


def apex_y(side, sn=None, min_area=12.0):
    """Posterior orbital limit: most posterior coronal plane from which the largest orbital-fat cross-section
    (non-FS T1, half-maximum between muscle and fat levels) stays >= min_area mm2, tracked backwards from
    apex_search.y_start. Window (frame H, mm): config apex_search {lat, z, level_y, y_start, y_stop}."""
    sn = F.series("t1") if sn is None else sn
    w = F.req("apex_search")
    v = nd.gaussian_filter(F.resample(sn), 0.5 / S)
    A = F.side_view(v, side)
    i0, i1 = int(w["lat"][0] / S), int(w["lat"][1] / S); k0, k1 = int((w["z"][0] - F.Z[0]) / S), int((w["z"][1] - F.Z[0]) / S)
    box = A[i0:i1, int((w["level_y"][0] - F.Y[0]) / S):int((w["level_y"][1] - F.Y[0]) / S), k0:k1]
    musc = np.percentile(box, 30); fat = np.percentile(box, 95)
    t = musc + 0.5 * (fat - musc)
    ys = np.arange(w["y_start"], w["y_stop"] - 0.01, -0.5)   # track the orbital fat component backwards from mid-orbit
    area, prev = [], None
    for y in ys:
        lab, n = nd.label(A[i0:i1, int(round((y - F.Y[0]) / S)), k0:k1] > t)
        if n == 0:
            area.append(0.0); prev = None; continue
        if prev is None:
            sizes = nd.sum(np.ones_like(lab), lab, range(1, n + 1)); c = int(np.argmax(sizes)) + 1
        else:
            ov = np.bincount(lab[nd.binary_dilation(prev, iterations=2)].ravel(), minlength=n + 1); ov[0] = 0
            c = int(ov.argmax()) if ov.max() else 0
        prev = (lab == c) if c else None
        area.append(float(prev.sum() * S * S) if c else 0.0)
    area = np.array(area)
    for q in range(len(ys)):
        if area[q] < min_area:
            y_apex = float(ys[q - 1]) if q else float(ys[0])
            return y_apex, {"threshold": round(float(t), 1), "areas": dict(zip(ys.round(1).tolist(), area.round(1).tolist()))}
    return float(ys[-1]), {}


if __name__ == "__main__":
    for side in ("R", "L"):
        print("apex", side, apex_y(side)[0])
    for sn in (F.series("muscle"), F.series("t1")):
        for side in ("R", "L"):
            print(sn, side, fit(sn, side))
