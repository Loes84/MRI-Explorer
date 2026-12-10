"""Pure geometry functions for DICOM / NIfTI spatial validation.

Conventions
-----------
* DICOM patient coordinates are LPS (x → patient Left, y → Posterior, z → Superior).
* NIfTI world coordinates (sform/qform) are RAS (x → Right, y → Anterior, z → Superior).
  RAS = diag(-1, -1, 1) · LPS.
* DICOM ImageOrientationPatient (IOP): first triple = direction of increasing
  *column* index (along a row); second triple = direction of increasing *row* index.
* DICOM PixelSpacing = [spacing between rows, spacing between columns].
* A DICOM voxel is addressed here as (c, r, k): column, row, slice — the order used
  by dcm2niix / 3D Slicer before any axis permutation.

All functions are deterministic and free of I/O so they can be tested with
synthetic data (Scripts/tests/test_geometry.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


# ----------------------------------------------------------------------------
# Basic DICOM geometry
# ----------------------------------------------------------------------------

def iop_vectors(iop) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (row_dir, col_dir, normal) direction vectors (LPS) from IOP.

    row_dir and col_dir are returned as stored (DICOM DS rounding can leave their norms
    ~1e-5 from 1); the normal is normalised to unit length so that angles and projections
    along it are not biased by that rounding.
    """
    iop = np.asarray(iop, dtype=float)
    row_dir, col_dir = iop[:3], iop[3:]
    normal = np.cross(row_dir, col_dir)
    normal = normal / np.linalg.norm(normal)
    return row_dir, col_dir, normal


def iop_orthonormality_error(iop) -> dict:
    """Deviation of IOP from an orthonormal pair (DICOM DS rounding is ~1e-6)."""
    row_dir, col_dir, _ = iop_vectors(iop)
    return {
        "row_norm_error": abs(float(np.linalg.norm(row_dir)) - 1.0),
        "col_norm_error": abs(float(np.linalg.norm(col_dir)) - 1.0),
        "dot_product": float(np.dot(row_dir, col_dir)),
    }


def slice_affine_lps(ipp, iop, pixel_spacing) -> np.ndarray:
    """4x4 mapping (c, r, 0, 1) → LPS mm for a single DICOM slice."""
    row_dir, col_dir, normal = iop_vectors(iop)
    dr, dc = float(pixel_spacing[0]), float(pixel_spacing[1])
    a = np.eye(4)
    a[:3, 0] = row_dir * dc
    a[:3, 1] = col_dir * dr
    a[:3, 2] = normal  # unit; slice offset is carried by the IPP of each slice
    a[:3, 3] = np.asarray(ipp, dtype=float)
    return a


def slice_voxel_world_lps(ipp, iop, pixel_spacing, cols: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """World LPS coordinates (N×3) of voxel centres (cols[i], rows[i]) in one slice."""
    row_dir, col_dir, _ = iop_vectors(iop)
    dr, dc = float(pixel_spacing[0]), float(pixel_spacing[1])
    return (np.asarray(ipp, float)[None, :]
            + np.asarray(cols, float)[:, None] * (row_dir * dc)[None, :]
            + np.asarray(rows, float)[:, None] * (col_dir * dr)[None, :])


def stack_affine_lps(ipps: np.ndarray, iop, pixel_spacing) -> np.ndarray:
    """4x4 (c, r, k) → LPS affine for a sorted slice stack, using first and last IPP.

    The slice axis is (IPP_last − IPP_first)/(n − 1). This is *not* forced to be
    orthogonal to the image plane, so a linear shear (tilt) is represented exactly.
    """
    ipps = np.asarray(ipps, dtype=float)
    a = slice_affine_lps(ipps[0], iop, pixel_spacing)
    if len(ipps) > 1:
        a[:3, 2] = (ipps[-1] - ipps[0]) / (len(ipps) - 1)
    else:
        a[:3, 2] = iop_vectors(iop)[2]
    return a


# ----------------------------------------------------------------------------
# Slice-stack regularity
# ----------------------------------------------------------------------------

@dataclass
class StackGeometry:
    order: np.ndarray               # indices that sort input slices along the normal
    positions_along_normal: np.ndarray
    spacings: np.ndarray            # successive distances along the normal (mm)
    inplane_offsets: np.ndarray     # (n×2) in-plane offset of each IPP vs the first, (row_dir, col_dir) mm
    linear_residuals: np.ndarray    # (n×3) IPP deviation from best straight line through IPPs (mm)
    stacking_vector: np.ndarray     # mean step between slices (LPS mm)
    tilt_deg: float                 # angle between stacking vector and image-plane normal

    def summary(self) -> dict:
        sp = self.spacings
        shear_per_slice = (np.linalg.norm(self.inplane_offsets[-1]) / max(len(sp), 1)) if len(sp) else 0.0
        return {
            "n_slices": int(len(self.order)),
            "spacing_mean_mm": float(sp.mean()) if len(sp) else None,
            "spacing_min_mm": float(sp.min()) if len(sp) else None,
            "spacing_max_mm": float(sp.max()) if len(sp) else None,
            "spacing_range_mm": float(sp.max() - sp.min()) if len(sp) else None,
            "inplane_drift_total_mm": float(np.linalg.norm(self.inplane_offsets[-1])) if len(sp) else 0.0,
            "inplane_drift_per_slice_mm": float(shear_per_slice),
            "inplane_offset_row_dir_last_mm": float(self.inplane_offsets[-1, 0]),
            "inplane_offset_col_dir_last_mm": float(self.inplane_offsets[-1, 1]),
            "nonlinearity_max_mm": float(np.linalg.norm(self.linear_residuals, axis=1).max()),
            "tilt_deg": float(self.tilt_deg),
        }


def analyse_stack(ipps, iop) -> StackGeometry:
    """Characterise a slice stack: ordering, spacing, in-plane drift (shear) and nonlinearity."""
    ipps = np.asarray(ipps, dtype=float)
    row_dir, col_dir, normal = iop_vectors(iop)
    pos = ipps @ normal
    order = np.argsort(pos, kind="stable")
    p_sorted = ipps[order]
    pos_sorted = pos[order]
    spacings = np.diff(pos_sorted)
    rel = p_sorted - p_sorted[0]
    inplane = np.stack([rel @ row_dir, rel @ col_dir], axis=1)
    if len(p_sorted) > 1:
        idx = np.arange(len(p_sorted), dtype=float)
        design = np.stack([np.ones_like(idx), idx], axis=1)
        coef, *_ = np.linalg.lstsq(design, p_sorted, rcond=None)
        residuals = p_sorted - design @ coef
        step = coef[1]
        cosang = abs(float(np.dot(step, normal) / np.linalg.norm(step)))
        tilt = float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
    else:
        residuals = np.zeros_like(p_sorted)
        step = normal
        tilt = 0.0
    return StackGeometry(order, pos_sorted, spacings, inplane, residuals, step, tilt)


# ----------------------------------------------------------------------------
# Comparison helpers
# ----------------------------------------------------------------------------

def apply_affine(affine: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    return pts @ affine[:3, :3].T + affine[:3, 3]


def world_to_index(affine: np.ndarray, world: np.ndarray) -> np.ndarray:
    return apply_affine(np.linalg.inv(affine), world)


def distance_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """Max / mean / RMS Euclidean distance (mm) between paired point sets."""
    d = np.linalg.norm(np.asarray(a, float) - np.asarray(b, float), axis=-1).ravel()
    return {"n_points": int(d.size), "max_mm": float(d.max()), "mean_mm": float(d.mean()),
            "rms_mm": float(np.sqrt(np.mean(d ** 2)))}


class RunningDistance:
    """Accumulate distance statistics over many chunks without storing all points."""

    def __init__(self) -> None:
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.max = 0.0

    def add(self, d: np.ndarray) -> None:
        d = np.asarray(d, float).ravel()
        if d.size:
            self.n += d.size
            self.sum += float(d.sum())
            self.sumsq += float((d ** 2).sum())
            self.max = max(self.max, float(d.max()))

    def result(self) -> dict:
        if not self.n:
            return {"n_points": 0, "max_mm": None, "mean_mm": None, "rms_mm": None}
        return {"n_points": self.n, "max_mm": self.max, "mean_mm": self.sum / self.n,
                "rms_mm": float(np.sqrt(self.sumsq / self.n))}


def volume_corners(shape) -> np.ndarray:
    """The 8 corner voxel-centre indices of a 3D grid."""
    s = [0, 1]
    return np.array([[i * (shape[0] - 1), j * (shape[1] - 1), k * (shape[2] - 1)]
                     for i in s for j in s for k in s], dtype=float)


def corner_deviation(aff_a: np.ndarray, aff_b: np.ndarray, shape) -> dict:
    """Distance stats between two affines evaluated at the same voxel-grid corners."""
    c = volume_corners(shape)
    return distance_stats(apply_affine(aff_a, c), apply_affine(aff_b, c))


def axis_permutation(affine_a: np.ndarray, affine_b: np.ndarray) -> list[tuple[int, int]]:
    """For each axis of A, the axis of B and sign (+1/−1) it best corresponds to."""
    ua = affine_a[:3, :3] / np.linalg.norm(affine_a[:3, :3], axis=0)
    ub = affine_b[:3, :3] / np.linalg.norm(affine_b[:3, :3], axis=0)
    dots = ua.T @ ub
    out = []
    for i in range(3):
        j = int(np.argmax(np.abs(dots[i])))
        out.append((j, int(np.sign(dots[i, j]))))
    return out


def orthogonality_deg(affine: np.ndarray) -> dict:
    """Angles between the three voxel axes (90° for an orthogonal grid)."""
    m = affine[:3, :3]
    u = m / np.linalg.norm(m, axis=0)
    ang = lambda a, b: float(np.degrees(np.arccos(np.clip(np.dot(u[:, a], u[:, b]), -1, 1))))
    return {"ij": ang(0, 1), "ik": ang(0, 2), "jk": ang(1, 2)}


def voxel_sizes(affine: np.ndarray) -> np.ndarray:
    return np.linalg.norm(affine[:3, :3], axis=0)


def orientation_codes(affine_ras: np.ndarray) -> str:
    """Closest anatomical axis code per voxel axis for an RAS affine, e.g. 'LAS'."""
    labels = (("L", "R"), ("P", "A"), ("I", "S"))
    m = affine_ras[:3, :3]
    out = ""
    for j in range(3):
        v = m[:, j]
        i = int(np.argmax(np.abs(v)))
        out += labels[i][1] if v[i] > 0 else labels[i][0]
    return out


# ----------------------------------------------------------------------------
# Tolerances
# ----------------------------------------------------------------------------

# Justification (documented in the report):
# * NIfTI stores the sform in float32: relative precision ~6e-8; at |coordinates| ≤ 300 mm
#   this is ≤ ~2e-5 mm per element, accumulating to ≤ ~1e-3 mm over a 1000-voxel axis.
# * DICOM DS strings (≤16 chars) for IPP/IOP give ~1e-5–1e-6 relative precision; an IOP
#   rounding error of 1e-6 over a 250 mm FOV is ~2.5e-4 mm.
# EXACT: below this, two geometries are treated as identical (numerical precision only).
TOL_EXACT_MM = 0.01
# ACCEPTABLE (fraction of the smallest voxel dimension): sub-voxel differences that cannot
# change which voxel a structure falls in, e.g. regularisation of tiny slice-position jitter.
TOL_ACCEPT_FRACTION_OF_VOXEL = 0.1


def classify_deviation(max_mm: float | None, min_voxel_mm: float) -> str:
    if max_mm is None:
        return "INCONCLUSIVE"
    if max_mm <= TOL_EXACT_MM:
        return "PASS (exact)"
    if max_mm <= TOL_ACCEPT_FRACTION_OF_VOXEL * min_voxel_mm:
        return "PASS (sub-voxel)"
    return "FAIL"
