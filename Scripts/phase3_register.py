"""Phase 3: rigid registration per orbit of other series (config registered_series; default t1 and t2_coronal) to
the muscle-segmentation series (series.muscle).

Reason: position differences of about 1 mm between acquisitions matter for 4 mm muscles when masks from one
series are combined with another. Registration is used only to transfer masks / sample
intensities; no measurement is taken from a resampled moving image without this transform being validated.
Method: SimpleITK Euler3D, Mattes mutual information (multi-modal), metric restricted to a box around one orbit
(config registration_roi, frame H mm), 3-level pyramid, linear interpolation, identity initialisation (images
share one scanner frame), rotation centre = config orbit_centre_lat_y_z. Output: transform parameters (LPS physical
space, fixed = muscle series) to results/orbit/work/reg_s{m}_to_ref_{side}.tfm and a summary JSON.
Validation: (1) magnitude of the transform; (2) globe-centre fits before/after; (3) visual overlays (qc).
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_bilateral as b  # noqa: E402
import phase3_frame as F  # noqa: E402

LPS = np.diag([-1.0, -1.0, 1.0])
SEED = 42  # metric-sampling seed (SimpleITK default is the wall clock, which makes results vary between runs)


def roi_mask(fixed, side):
    sg = 1 if side == "R" else -1
    arr = np.zeros(sitk.GetArrayFromImage(fixed).shape, np.uint8)          # z, y, x
    idx = np.argwhere(np.ones(arr.shape, bool)) if False else None
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in arr.shape], indexing="ij")
    pts = np.c_[xx.ravel(), yy.ravel(), zz.ravel()].astype(float)
    D = np.array(fixed.GetDirection()).reshape(3, 3); sp = np.array(fixed.GetSpacing()); o = np.array(fixed.GetOrigin())
    lps = (pts * sp) @ D.T + o
    H = F.to_frame(lps @ LPS)
    w = F.req("registration_roi")
    m = ((sg * H[:, 0] > w["lat"][0]) & (sg * H[:, 0] < w["lat"][1]) & (H[:, 1] > w["y"][0]) & (H[:, 1] < w["y"][1])
         & (H[:, 2] > w["z"][0]) & (H[:, 2] < w["z"][1]))
    arr.ravel()[:] = m
    mk = sitk.GetImageFromArray(arr); mk.CopyInformation(fixed)
    return mk


def register(moving_sn, side):
    fixed = sitk.Cast(sitk.ReadImage(str(b.find_nifti(F.series("muscle")))), sitk.sitkFloat32)
    moving = sitk.Cast(sitk.ReadImage(str(b.find_nifti(moving_sn))), sitk.sitkFloat32)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=48)
    reg.SetMetricFixedMask(roi_mask(fixed, side))
    reg.SetMetricSamplingStrategy(reg.REGULAR); reg.SetMetricSamplingPercentage(0.5, SEED)  # fixed seed: reproducible runs
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=0.5, minStep=1e-4, numberOfIterations=300,
                                                 relaxationFactor=0.6)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([2, 1, 1]); reg.SetSmoothingSigmasPerLevel([1.0, 0.5, 0.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    tx0 = sitk.Euler3DTransform()
    oc = F.req("orbit_centre_lat_y_z")
    c = np.array(F.to_ras([oc[0] if side == "R" else -oc[0], oc[1], oc[2]])) @ LPS
    tx0.SetCenter(c.tolist())
    reg.SetInitialTransform(tx0, inPlace=False)
    tx = reg.Execute(fixed, moving)
    e = sitk.Euler3DTransform(tx.GetNthTransform(0) if hasattr(tx, "GetNthTransform") else tx)
    sitk.WriteTransform(e, str(F.WORK / f"reg_s{moving_sn}_to_ref_{side}.tfm"))
    p = np.array(e.GetParameters())
    return {"rotation_deg": np.degrees(p[:3]).round(2).tolist(), "translation_lps_mm": p[3:].round(2).tolist(),
            "metric": round(reg.GetMetricValue(), 4), "stop": reg.GetOptimizerStopConditionDescription()[:80]}


def load_tx(moving_sn, side):
    f = F.WORK / f"reg_s{moving_sn}_to_ref_{side}.tfm"
    return sitk.ReadTransform(str(f)) if f.exists() else None


def map_ras(points_ras, moving_sn, side):
    """Fixed (muscle series) RAS points -> corresponding RAS points in the moving series."""
    tx = load_tx(moving_sn, side)
    P = np.asarray(points_ras, float).reshape(-1, 3) @ LPS
    Q = np.array([tx.TransformPoint(p.tolist()) for p in P]) if len(P) < 5000 else _bulk(tx, P)
    return (Q @ LPS).reshape(np.shape(points_ras))


def _bulk(tx, P):
    e = sitk.Euler3DTransform(tx)
    Rm = np.array(e.GetMatrix()).reshape(3, 3); c = np.array(e.GetCenter()); t = np.array(e.GetTranslation())
    return (P - c) @ Rm.T + c + t


def ras_affine(moving_sn, side):
    """4x4 RAS->RAS matrix: fixed (muscle series) RAS point -> moving-series RAS point (rigid, from the .tfm)."""
    e = sitk.Euler3DTransform(load_tx(moving_sn, side))
    Rm = np.array(e.GetMatrix()).reshape(3, 3); c = np.array(e.GetCenter()); t = np.array(e.GetTranslation())
    A = np.eye(4)
    A[:3, :3] = LPS @ Rm @ LPS
    A[:3, 3] = LPS @ (c + t - Rm @ c)
    return A


def resample_registered(sn, side, step=F.STEP):
    """Series sn resampled onto the frame-H grid through the per-orbit rigid transform to the muscle series (trilinear).
    Same grid and cache folder as phase3_frame.resample; full-grid array (use F.side_view for the orbit)."""
    f = F.WORK / f"s{sn:02d}_H{step}_regref_{side}.npy"
    if f.exists():
        return np.load(f)
    from scipy import ndimage
    data, aff = b.vol(sn)
    T = np.linalg.inv(aff) @ ras_affine(sn, side)
    xs, ys, zs = F.grid(step)
    R, o = F.frame()
    out = np.zeros((len(xs), len(ys), len(zs)), np.float32)
    for k, z in enumerate(zs):
        Xg, Yg = np.meshgrid(xs, ys, indexing="ij")
        P = np.stack([Xg, Yg, np.full_like(Xg, z)], -1).reshape(-1, 3) @ R.T + o
        ijk = (T @ np.c_[P, np.ones(len(P))].T)[:3]
        out[:, :, k] = ndimage.map_coordinates(data, ijk, order=1, cval=0.0, prefilter=False).reshape(Xg.shape)
    np.save(f, out)
    return out


if __name__ == "__main__":
    out = {}
    F.WORK.mkdir(parents=True, exist_ok=True)
    reg = F.cfg().get("registered_series") or [F.series("t1")] + ([F.series("t2_coronal")] if (F.cfg().get("series") or {}).get("t2_coronal") else [])
    for m in reg:
        for side in ("R", "L"):
            out[f"s{m}_{side}"] = register(m, side)
            print(m, side, out[f"s{m}_{side}"])
    (F.WORK / "registration_summary.json").write_text(json.dumps(out, indent=1))
