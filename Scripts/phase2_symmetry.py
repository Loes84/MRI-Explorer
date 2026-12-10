"""Phase 2: estimate the left-right symmetry operator S (world RAS -> world RAS) of a volume.

S maps each point to its anatomical mirror counterpart: S = F o T, where F reflects x -> -x and T is the rigid
transform that best aligns the volume with its own reflection (SimpleITK, Mattes mutual information).
S is used only to place matched right/left sampling planes and ROIs; no volume is saved.
Output: results/trigeminal/investigation/symmetry_sXX.json (4x4 RAS matrix + registration metrics).
"""
import json, sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mriai import config as C  # noqa: E402

ROOT = C.ROOT
OUT = ROOT / "results" / "trigeminal" / "investigation"
LPS = np.diag([-1.0, -1.0, 1.0])


find_nifti = C.find_nifti


def estimate(sn, shrink):
    img = sitk.Cast(sitk.ReadImage(str(find_nifti(sn))), sitk.sitkFloat32)
    if shrink > 1:
        img = sitk.Shrink(sitk.SmoothingRecursiveGaussian(img, 0.5 * shrink * min(img.GetSpacing())), [shrink] * 3)
    # reflection about x = 0 (identical in LPS and RAS)
    refl = sitk.AffineTransform(3); refl.SetMatrix([-1, 0, 0, 0, 1, 0, 0, 0, 1])
    flipped = sitk.Resample(img, img, refl, sitk.sitkLinear, 0.0)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(50)
    reg.SetMetricSamplingStrategy(reg.RANDOM); reg.SetMetricSamplingPercentage(0.2, seed=1)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 300)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([2, 1]); reg.SetSmoothingSigmasPerLevel([1, 0])
    init = sitk.CenteredTransformInitializer(img, flipped, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.MOMENTS)
    reg.SetInitialTransform(init, inPlace=False)
    T = reg.Execute(img, flipped)
    # T maps fixed (orig) physical points to moving (flipped) points; flipped(y) = orig(F y)
    A = sitk.AffineTransform(3)
    tt = T.GetNthTransform(0) if hasattr(T, "GetNthTransform") else T
    M = np.array(tt.GetMatrix()).reshape(3, 3); c = np.array(tt.GetCenter()); t = np.array(tt.GetTranslation())
    # y = M (x - c) + c + t  (LPS)
    Tl = np.eye(4); Tl[:3, :3] = M; Tl[:3, 3] = -M @ c + c + t
    Fl = np.diag([-1.0, 1, 1, 1])
    S_lps = Fl @ Tl
    P = np.eye(4); P[:3, :3] = LPS
    S_ras = P @ S_lps @ P
    return S_ras, reg.GetMetricValue(), reg.GetOptimizerStopConditionDescription()


def describe(S):
    # midsagittal plane = fixed points of S; normal = eigenvector of S[:3,:3] with eigenvalue -1
    w, v = np.linalg.eig(S[:3, :3]); n = np.real(v[:, np.argmin(np.real(w))]); n /= np.linalg.norm(n)
    n = n if n[0] > 0 else -n
    # point on plane: midpoint of p and S(p) for p = origin
    p0 = 0.5 * (np.zeros(3) + S[:3, 3])
    yaw = np.degrees(np.arctan2(n[1], n[0])); roll = np.degrees(np.arctan2(n[2], n[0]))
    inv = np.linalg.norm(S @ S - np.eye(4))
    return {"normal_ras": n.round(4).tolist(), "offset_mm": round(float(n @ p0), 2), "yaw_deg": round(float(yaw), 2),
            "roll_deg": round(float(roll), 2), "involution_error": round(float(inv), 4)}


if __name__ == "__main__":
    res = {}
    cfg = C.load("phase2").get("symmetry") or {}
    # config/phase2.json "symmetry": {"series": [...], "shrink": {"<series>": 2}, "reference_series": n}
    todo = [(int(a), 1) for a in sys.argv[1:]] or [(int(s), int((cfg.get("shrink") or {}).get(str(s), 1)))
                                                    for s in C.require({"symmetry": cfg}, "symmetry.series")]
    OUT.mkdir(parents=True, exist_ok=True)
    for sn, shrink in todo:
        S, metric, stop = estimate(sn, shrink)
        d = describe(S)
        res[sn] = d
        (OUT / f"symmetry_s{sn:02d}.json").write_text(json.dumps({"S_ras": S.round(6).tolist(), "metric": metric, **d}, indent=1))
        print(sn, d, round(metric, 4))
