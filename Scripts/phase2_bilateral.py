"""Phase 2: matched right / mirrored-left plane sampling (display and measurement helper).

A plane is defined by a centre p (RAS mm), in-plane unit vectors u (screen right) and v (screen up), a size and a
sampling step. The left-side counterpart is sampled at S(points), where S is the reflection about the estimated
midsagittal plane (phase2_symmetry.py), so the left side appears mirrored into the right side's orientation.
Sampling: trilinear (order 1) from the original voxels, for display/measurement only; nothing is saved as a volume.
"""
import json
import sys
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mriai import config as C  # noqa: E402

ROOT = C.ROOT
INV = ROOT / "results" / "trigeminal" / "investigation"
_cache = {}


find_nifti = C.find_nifti


def vol(sn):
    if sn not in _cache:
        im = nib.load(find_nifti(sn))
        _cache[sn] = (np.asarray(im.dataobj, np.float32), im.affine)
    return _cache[sn]


def plane_of(sn):
    """Reflection about the midsagittal plane estimated for series sn (phase2_symmetry.py); falls back to the
    configured reference series (config/phase2.json symmetry.reference_series)."""
    p = INV / f"symmetry_s{sn:02d}.json"
    if not p.exists():
        ref = C.require(C.load("phase2"), "symmetry.reference_series")
        p = INV / f"symmetry_s{int(ref):02d}.json"
    d = json.loads(p.read_text())
    return np.array(d["normal_ras"]), d["offset_mm"]


def reflect_points(pts, n, off):
    return pts - 2 * ((pts @ n) - off)[..., None] * n


def reflect_vec(v, n):
    return v - 2 * (v @ n) * n


def sample(sn, p, u, v, size=(40, 40), step=0.2, side="R", order=1):
    data, aff = vol(sn)
    u, v = np.asarray(u, float) / np.linalg.norm(u), np.asarray(v, float) / np.linalg.norm(v)
    nu, nv = int(round(size[0] / step)), int(round(size[1] / step))
    a = (np.arange(nu) - (nu - 1) / 2) * step
    b = (np.arange(nv) - (nv - 1) / 2) * step
    B, Aa = np.meshgrid(b[::-1], a, indexing="ij")  # rows: +v at top
    pts = np.asarray(p, float) + Aa[..., None] * u + B[..., None] * v
    if side == "L":
        n, off = plane_of(sn)
        pts = reflect_points(pts, n, off)
    ijk = np.linalg.solve(aff, np.concatenate([pts.reshape(-1, 3).T, np.ones((1, pts[..., 0].size))]))[:3]
    img = map_coordinates(data, ijk, order=order, cval=np.nan, prefilter=False).reshape(nv, nu)
    extent = (a[0] - step / 2, a[-1] + step / 2, b[0] - step / 2, b[-1] + step / 2)
    return img, extent, pts


def mirror_point(sn, p):
    n, off = plane_of(sn)
    return reflect_points(np.asarray(p, float), n, off)
