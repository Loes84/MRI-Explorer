"""Phase 3: head-aligned orbital frame and resampling (analysis copies only; originals untouched).

Frame H (from the midsagittal plane of the muscle-segmentation series, config/phase3.json series.muscle;
phase2_symmetry.py must have been run for that series):
  x' = lateral, + = patient RIGHT (plane normal), y' = anterior, z' = superior (scanner z projected onto the plane).
  Origin: projection of scanner (0, 0, 0) onto the midsagittal plane. Mirroring left<->right is x' -> -x'.
Each series is resampled onto one common grid (default 0.5 mm, trilinear, no prefilter -> no overshoot).
The resampled arrays are interpolated: 0.5 mm grid spacing is NOT acquired resolution.
Cache: results/orbit/work/ (git-ignored, derived data).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_bilateral as b  # noqa: E402
from mriai import config as C  # noqa: E402

ROOT = b.ROOT
WORK = ROOT / "results" / "orbit" / "work"
STEP = 0.5
# Analysis grid in frame H (mm): a generous box around both orbits (apex to cornea, floor to roof, plus margin)
# for a typically positioned adult head. Check that both orbits lie inside it for each dataset.
X = (-62.0, 62.0)
Y = (0.0, 100.0)
Z = (-62.0, 18.0)


_CFG = {}


def cfg():
    """config/phase3.json (dataset-specific; see config/examples/phase3.example.json)."""
    if not _CFG:
        _CFG.update(C.load("phase3"))
    return _CFG


def series(role):
    """Series number for a role: muscle (fat-suppressed post-contrast 3D T1), t1 (non-fat-suppressed 3D T1),
    t2_coronal (coronal T2, optional), t2_axial (axial T2, optional)."""
    return int(C.require(cfg(), f"series.{role}"))


def req(key):
    return C.require(cfg(), key)


def frame():
    n, off = b.plane_of(series("muscle"))
    ex = n / np.linalg.norm(n)
    ez = np.array([0, 0, 1.0]); ez = ez - (ez @ ex) * ex; ez /= np.linalg.norm(ez)
    ey = np.cross(ez, ex)                     # right-handed: ex x ey = ez
    o = off * ex                              # projection of scanner origin onto the plane
    R = np.c_[ex, ey, ez]                     # columns: frame axes in RAS
    return R, o


def to_ras(pts):
    R, o = frame()
    return np.asarray(pts, float) @ R.T + o


def to_frame(ras):
    R, o = frame()
    return (np.asarray(ras, float) - o) @ R


def grid(step=STEP):
    xs = np.arange(X[0], X[1] + 1e-6, step); ys = np.arange(Y[0], Y[1] + 1e-6, step); zs = np.arange(Z[0], Z[1] + 1e-6, step)
    return xs, ys, zs


def resample(sn, step=STEP, order=1):
    f = WORK / f"s{sn:02d}_H{step}.npy"
    if f.exists():
        return np.load(f)
    data, aff = b.vol(sn)
    xs, ys, zs = grid(step)
    out = np.zeros((len(xs), len(ys), len(zs)), np.float32)
    R, o = frame()
    Ainv = np.linalg.inv(aff)
    for k, z in enumerate(zs):  # slab-wise to save memory
        Xg, Yg = np.meshgrid(xs, ys, indexing="ij")
        P = np.stack([Xg, Yg, np.full_like(Xg, z)], -1).reshape(-1, 3) @ R.T + o
        ijk = (Ainv @ np.c_[P, np.ones(len(P))].T)[:3]
        out[:, :, k] = ndimage.map_coordinates(data, ijk, order=order, cval=0.0, prefilter=False).reshape(Xg.shape)
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(f, out)
    return out


def side_view(v, side, step=STEP):
    """Array indexed [lat, y, z] with lat = 0..62 mm for both sides (left orbit mirrored x' -> -x')."""
    i0 = int(round(-X[0] / step))
    return v[i0:] if side == "R" else v[i0::-1]


def H_affine(step=STEP):
    """4x4 voxel(i,j,k of the H grid) -> RAS, for saving segmentations as NIfTI."""
    R, o = frame()
    A = np.eye(4)
    A[:3, :3] = R * step
    A[:3, 3] = R @ np.array([X[0], Y[0], Z[0]]) + o
    return A


if __name__ == "__main__":
    for role in ("t1", "t2_coronal", "muscle"):
        if (cfg().get("series") or {}).get(role) is not None:
            v = resample(series(role))
            print(role, v.shape, float(np.percentile(v[v > 0], 99)))
    print("frame axes (RAS columns):\n", np.round(frame()[0], 4), "origin", np.round(frame()[1], 2))
    for p in cfg().get("points_of_interest") or []:
        print(p["label"], "in frame H:", np.round(to_frame(p["ras"]), 1))
