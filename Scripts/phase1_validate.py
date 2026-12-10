"""Phase 1 — technical validation of the MRI datasets.

Read-only with respect to DICOM/ and NIfTI/. Writes JSON results to
results/validation/ (excluded from Git). No registration, segmentation or
clinical interpretation is performed.

Checks per series
  1. DICOM inventory (allowlisted tags, no identifiers; UIDs hashed)
  2. Slice-stack geometry (ordering, spacing regularity, in-plane drift/shear, nonlinearity)
  3. NIfTI header (sform/qform, codes, orthogonality, permutation vs DICOM)
  4. Reader agreement (nibabel sform, nibabel qform, SimpleITK NIfTI, SimpleITK DICOM series)
  5. Voxel-wise DICOM↔NIfTI correspondence: every DICOM voxel centre is mapped to the NIfTI
     grid; spatial deviation (mm) and intensity equality are recorded, plus bijectivity.
  6. JSON sidecar ↔ DICOM consistency
  7. Resolution: acquired sampling vs reconstructed matrix vs displayed voxel spacing
  8. Intensity storage (dtype, range, clipping)
Cross-series
  9. Derived MPRs vs parent acquisition (resampling-based comparison, not exact)
 10. Contrast-administration evidence; pre/post comparability
 11. Field-of-view extents in scanner coordinates (for coverage figures)
 12. Optional: investigation of a 3D Slicer acquisition-transform observation for one series
     (config/phase1.json "slicer_observation"; omit the key to skip)

Usage:  uv run python Scripts/phase1_validate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mriai import config as C, dicom_io, geometry as g, provenance  # noqa: E402

ROOT = C.ROOT
NIFTI_ROOT = C.NIFTI
OUT = ROOT / "results" / "validation"
SERIES_OUT = OUT / "series"

# Dataset-specific settings and assessments live outside Git (they are medical metadata).
CONFIG_PATH = C.CONFIG / "phase1.json"


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        raise SystemExit(f"Missing dataset configuration: {CONFIG_PATH.relative_to(ROOT).as_posix()}")
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
SIDECAR_FIELDS = (
    "SeriesNumber", "SeriesDescription", "ImageType", "MRAcquisitionType", "PulseSequenceType",
    "RepetitionTime", "EchoTime", "InversionTime", "FlipAngle", "EchoTrainLength", "SliceThickness",
    "SpacingBetweenSlices", "BaseResolution", "PhaseResolution", "PercentPhaseFOV", "PhaseOversampling",
    "AcquisitionMatrixPE", "ReconMatrixPE", "Interpolation2D", "DeepLearning", "DeepLearningDetails",
    "CompressedSensingFactor", "ParallelReductionFactorInPlane", "ParallelReductionFactorOutOfPlane",
    "VariableFlipAngleFlag", "NonlinearGradientCorrection", "ScanOptions", "SequenceVariant",
    "PixelBandwidth", "RawImage", "AcquisitionTime", "ConversionSoftwareVersion", "SoftwareVersions",
)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def find_nifti(series_number: int) -> tuple[Path, Path] | None:
    for js in NIFTI_ROOT.glob("*.json"):
        if json.loads(js.read_text(encoding="utf-8")).get("SeriesNumber") == series_number:
            return js.with_name(js.name[: -len(".json")] + ".nii.gz"), js
    return None


def sitk_affine_ras(img: sitk.Image) -> np.ndarray:
    d = np.array(img.GetDirection()).reshape(3, 3)
    a = np.eye(4)
    a[:3, :3] = d @ np.diag(img.GetSpacing())
    a[:3, 3] = img.GetOrigin()
    return g.LPS_TO_RAS @ a


# ----------------------------------------------------------------------------
# Resolution
# ----------------------------------------------------------------------------

def resolution(ser: dicom_io.DicomSeries, sidecar: dict, stack: dict) -> dict:
    ps = [float(x) for x in ser.first.PixelSpacing]
    rows, cols = int(ser.first.Rows), int(ser.first.Columns)
    fov_r, fov_c = rows * ps[0], cols * ps[1]
    am = [int(x) for x in (getattr(ser.first, "AcquisitionMatrix", None) or [0, 0, 0, 0])]
    freq = max(am[0], am[1]) or None
    phase = max(am[2], am[3]) or None
    thick = float(ser.first.SliceThickness) if hasattr(ser.first, "SliceThickness") else None
    spacing = stack.get("spacing_mean_mm")
    out = {
        "displayed_voxel_spacing_mm": [ps[1], ps[0], spacing],  # along columns, along rows, between slices
        "reconstructed_matrix": [cols, rows],
        "reconstructed_fov_mm": [round(fov_c, 2), round(fov_r, 2)],
        "acquisition_matrix_freq_phase": [freq, phase] if freq else None,
        "slice_thickness_mm": thick,
        "slice_spacing_mm": spacing,
        "slice_gap_mm": round(spacing - thick, 3) if (spacing and thick) else None,
        "mr_acquisition_type": ser.tag("MRAcquisitionType"),
        "vendor_interpolation_2d": sidecar.get("Interpolation2D"),
        "deep_learning_reconstruction": sidecar.get("DeepLearning", False),
        "deep_learning_details": sidecar.get("DeepLearningDetails"),
        "compressed_sensing_factor": sidecar.get("CompressedSensingFactor"),
        "parallel_imaging_factor_inplane": sidecar.get("ParallelReductionFactorInPlane"),
        "phase_resolution_fraction": sidecar.get("PhaseResolution"),
        "derived_resampled": "RESAMPLED" in (ser.tag("ImageType") or []),
    }
    if freq and phase:
        # Assumes a square reconstructed FOV (same FOV on both in-plane axes); verify for each dataset.
        pct_phase_fov = float(getattr(ser.first, "PercentPhaseFieldOfView", 100) or 100) / 100.0
        fov = fov_c
        out["acquired_sampling_mm_freq"] = round(fov / freq, 3)
        out["acquired_sampling_mm_phase"] = round(fov * pct_phase_fov / phase, 3)
        out["inplane_interpolation_factor_freq"] = round(cols / freq, 2)
        out["inplane_interpolation_factor_phase"] = round(rows / phase, 2)
        out["acquired_voxel_mm_nominal"] = [out["acquired_sampling_mm_freq"], out["acquired_sampling_mm_phase"], thick]
    else:
        out["acquired_sampling_mm_freq"] = out["acquired_sampling_mm_phase"] = None
        out["acquired_voxel_mm_nominal"] = None
        out["note"] = "Derived/resampled series: acquisition matrix not present; inherits parent acquisition."
    out["effective_resolution"] = (
        "Not determinable from metadata. Nominal acquired sampling is an upper bound on detail; effective "
        "resolution is further affected by k-space filtering, partial Fourier/phase resolution, echo-train "
        "T2 blurring, parallel imaging / compressed-sensing regularisation, vendor interpolation and any "
        "deep-learning reconstruction."
    )
    return out


# ----------------------------------------------------------------------------
# Voxel-wise DICOM ↔ NIfTI comparison
# ----------------------------------------------------------------------------

def voxelwise_compare(ser: dicom_io.DicomSeries, st: g.StackGeometry, nimg) -> dict:
    sform = nimg.get_sform()
    qform = nimg.get_qform()
    vol = np.asarray(nimg.dataobj.get_unscaled())
    hits = np.zeros(vol.shape, dtype=np.uint8)
    iop = ser.iops()[0]
    ps = [float(x) for x in ser.first.PixelSpacing]
    ipps = ser.ipps()
    rows, cols = int(ser.first.Rows), int(ser.first.Columns)
    rr, cc = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    rr, cc = rr.ravel(), cc.ravel()
    d_sform, d_qform = g.RunningDistance(), g.RunningDistance()
    max_index_residual = 0.0
    outside = 0
    n_equal = 0
    n_total = 0
    max_abs_diff = 0
    slice_dev_max = []
    pix_min, pix_max = None, None
    for k in st.order:
        px = dicom_io.read_pixels(ser.files[k])
        vals = px[rr, cc]
        pix_min = int(vals.min()) if pix_min is None else min(pix_min, int(vals.min()))
        pix_max = int(vals.max()) if pix_max is None else max(pix_max, int(vals.max()))
        w = g.slice_voxel_world_lps(ipps[k], iop, ps, cc, rr) * np.array([-1.0, -1.0, 1.0])
        fidx = g.world_to_index(sform, w)
        nearest = np.rint(fidx).astype(np.int64)
        max_index_residual = max(max_index_residual, float(np.abs(fidx - nearest).max()))
        inside = np.all((nearest >= 0) & (nearest < np.array(vol.shape)), axis=1)
        outside += int((~inside).sum())
        nearest_in = nearest[inside]
        d = np.linalg.norm(g.apply_affine(sform, nearest_in) - w[inside], axis=1)
        d_sform.add(d)
        slice_dev_max.append(float(d.max()) if d.size else None)
        d_qform.add(np.linalg.norm(g.apply_affine(qform, nearest_in) - w[inside], axis=1))
        tgt = vol[tuple(nearest_in.T)]
        src = vals[inside].astype(np.int64)
        eq = tgt.astype(np.int64) == src
        n_equal += int(eq.sum())
        n_total += int(eq.size)
        if eq.size:
            max_abs_diff = max(max_abs_diff, int(np.abs(tgt.astype(np.int64) - src).max()))
        np.add.at(hits, tuple(nearest_in.T), 1)
    min_vox = float(min(g.voxel_sizes(sform)))
    res_s, res_q = d_sform.result(), d_qform.result()
    bijective = bool(hits.min() == 1 and hits.max() == 1 and outside == 0)
    return {
        "method": ("Each DICOM voxel centre (from its own slice IPP/IOP/PixelSpacing, LPS→RAS) is mapped "
                   "through the inverse NIfTI sform to the nearest NIfTI voxel; distance between the DICOM "
                   "centre and that voxel's sform/qform centre is recorded, and stored values compared."),
        "n_dicom_voxels": int(rows * cols * len(st.order)),
        "nifti_shape": list(vol.shape),
        "max_fractional_index_residual_voxels": max_index_residual,
        "voxels_outside_nifti_grid": outside,
        "bijective_one_to_one": bijective,
        "nifti_voxels_hit_zero_times": int((hits == 0).sum()),
        "nifti_voxels_hit_multiple_times": int((hits > 1).sum()),
        "spatial_deviation_sform": res_s,
        "spatial_deviation_qform": res_q,
        "per_slice_max_deviation_sform_mm": slice_dev_max,
        "status_sform": g.classify_deviation(res_s["max_mm"], min_vox),
        "status_qform": g.classify_deviation(res_q["max_mm"], min_vox),
        "intensity_identical_fraction": n_equal / n_total if n_total else None,
        "intensity_max_abs_difference": max_abs_diff,
        "intensity_status": "PASS (identical)" if n_total and n_equal == n_total else "FAIL",
        "dicom_stored_value_range": [pix_min, pix_max],
        "nifti_value_range": [int(vol.min()), int(vol.max())],
        "nifti_dtype": str(vol.dtype),
        "correspondence_type": "exact (no resampling)" if bijective and max_index_residual < 1e-2 else "not exact",
    }


# ----------------------------------------------------------------------------
# Per-series validation
# ----------------------------------------------------------------------------

def validate_series(folder: Path) -> dict:
    ser = dicom_io.read_series(folder)
    rec = {"dicom_folder": folder.relative_to(C.DICOM).as_posix(), "n_files": len(ser.files), "sop_class": ser.sop_class,
           "transfer_syntax": ser.transfer_syntax, "uids": ser.uid_summary()}
    if not ser.is_image:
        rec["kind"] = "non-image"
        rec["series_number"] = ser.tag("SeriesNumber")
        rec["modality"] = ser.tag("Modality")
        rec["sr_description"] = dicom_io.sr_document_title(ser.first)
        rec["note"] = "Content not read (may contain clinical annotations); only document title/flags recorded."
        return rec

    rec["kind"] = "image"
    sn = int(ser.tag("SeriesNumber"))
    rec["series_number"] = sn
    rec["dicom_tags"] = ser.series_tags()
    rec["tags_varying_across_files"] = ser.varying_tags()
    iops = ser.iops()
    rec["iop_max_variation"] = float(np.abs(iops - iops[0]).max())
    rec["iop_orthonormality"] = g.iop_orthonormality_error(iops[0])

    st = g.analyse_stack(ser.ipps(), iops[0])
    stack = st.summary()
    inst = ser.instance_numbers()[st.order]
    stack["instance_number_order"] = ("ascending" if np.all(np.diff(inst) > 0) else
                                      "descending" if np.all(np.diff(inst) < 0) else "non-monotonic")
    stack["duplicate_positions"] = int((st.spacings < 1e-3).sum())
    stack["spacing_per_slice_mm"] = st.spacings.tolist()
    stack["inplane_offsets_mm"] = st.inplane_offsets.tolist()
    rec["stack_geometry"] = stack

    ps = [float(x) for x in ser.first.PixelSpacing]
    dicom_aff_ras = g.LPS_TO_RAS @ g.stack_affine_lps(ser.ipps()[st.order], iops[0], ps)
    rec["dicom_stack_affine_ras"] = dicom_aff_ras.tolist()
    rec["dicom_orthogonality_deg"] = g.orthogonality_deg(dicom_aff_ras)
    rec["dicom_orientation_code"] = g.orientation_codes(dicom_aff_ras)
    dicom_shape = (int(ser.first.Columns), int(ser.first.Rows), len(ser.files))

    found = find_nifti(sn)
    if not found:
        rec["nifti"] = None
        return rec
    nii_path, js_path = found
    nimg = nib.load(nii_path)
    sidecar = json.loads(js_path.read_text(encoding="utf-8"))
    sform, qform = nimg.get_sform(), nimg.get_qform()
    hdr = nimg.header
    rec["nifti"] = {
        "file": nii_path.name,
        "shape": list(nimg.shape),
        "datatype": str(hdr.get_data_dtype()),
        # nibabel moves scl_slope/inter from the header object into the data proxy on load,
        # so the effective scaling is read from the proxy.
        "scl_slope": float(nimg.dataobj.slope),
        "scl_inter": float(nimg.dataobj.inter),
        "sform_code": int(hdr["sform_code"]),
        "qform_code": int(hdr["qform_code"]),
        "sform": sform.tolist(),
        "qform": qform.tolist(),
        "voxel_sizes_sform": g.voxel_sizes(sform).tolist(),
        "orientation_code_sform": g.orientation_codes(sform),
        "sform_orthogonality_deg": g.orthogonality_deg(sform),
        "sform_vs_qform_corner_deviation": g.corner_deviation(sform, qform, nimg.shape),
        "axis_mapping_dicom_crk_to_nifti": [
            {"dicom_axis": "crk"[i], "nifti_axis": "ijk"[j], "sign": s}
            for i, (j, s) in enumerate(g.axis_permutation(dicom_aff_ras, sform))
        ],
    }

    # Reader agreement (corner deviations in mm)
    sitk_nii = sitk.ReadImage(str(nii_path))
    sitk_nii_aff = sitk_affine_ras(sitk_nii)
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(ser.files[k]) for k in st.order])
    sitk_dcm = reader.Execute()
    sitk_dcm_aff = sitk_affine_ras(sitk_dcm)
    rec["reader_agreement"] = {
        "nibabel_sform_vs_qform": g.corner_deviation(sform, qform, nimg.shape),
        "nibabel_sform_vs_simpleitk_nifti": g.corner_deviation(sform, sitk_nii_aff, nimg.shape),
        "dicom_stack_model_vs_simpleitk_dicom_series": g.corner_deviation(dicom_aff_ras, sitk_dcm_aff, dicom_shape),
        "simpleitk_dicom_series_size": list(sitk_dcm.GetSize()),
        "orientation_codes": {
            "dicom_stack (c,r,k)": g.orientation_codes(dicom_aff_ras),
            "nibabel_sform": g.orientation_codes(sform),
            "nibabel_qform": g.orientation_codes(qform),
            "simpleitk_nifti": g.orientation_codes(sitk_nii_aff),
            "simpleitk_dicom (c,r,k)": g.orientation_codes(sitk_dcm_aff),
        },
        "note": ("SimpleITK/ITK represents the volume with an orthonormal direction matrix; any slice-position "
                 "shear is therefore not representable in its model, and the NIfTI qform likewise cannot "
                 "encode shear. Corner deviations quantify what such orthogonal models discard."),
    }
    del sitk_dcm

    rec["voxelwise"] = voxelwise_compare(ser, st, nimg)

    # How dcm2niix modelled the slice axis (explains residual deviations)
    slice_ax = [m["nifti_axis"] for m in rec["nifti"]["axis_mapping_dicom_crk_to_nifti"] if m["dicom_axis"] == "k"][0]
    sv = sform[:3, "ijk".index(slice_ax)]
    _, _, normal = g.iop_vectors(iops[0])
    normal_ras = normal * np.array([-1.0, -1.0, 1.0])
    ipp_sorted = ser.ipps()[st.order]
    stacking = (ipp_sorted[-1] - ipp_sorted[0]) * np.array([-1.0, -1.0, 1.0])
    ang = lambda a, b: float(np.degrees(np.arccos(np.clip(abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
    inst = ser.instance_numbers()
    by_instance = np.argsort(inst)
    i1, i2 = int(by_instance[0]), int(by_instance[min(1, len(inst) - 1)])
    step = float(np.linalg.norm(sv))
    mean_sp = float(st.spacings.mean()) if len(st.spacings) else None
    rec["dcm2niix_slice_model"] = {
        "sform_slice_step_mm": step,
        "angle_sform_slice_axis_vs_iop_normal_deg": ang(sv, normal_ras),
        "angle_sform_slice_axis_vs_ipp_stacking_deg": ang(sv, stacking) if len(st.spacings) else None,
        "mean_ipp_spacing_mm": mean_sp,
        "spacing_instances_1_2_mm": float(np.linalg.norm(ser.ipps()[i2] - ser.ipps()[i1])) if len(inst) > 1 else None,
        "step_minus_mean_spacing_mm": (step - mean_sp) if mean_sp else None,
        "predicted_max_accumulated_error_mm": abs(step - mean_sp) * (len(st.spacings)) if mean_sp else None,
        "interpretation": ("The NIfTI slice axis is the (orthogonal) IOP normal; its step length is compared with "
                           "the mean IPP spacing. A small step difference accumulates linearly across the stack and "
                           "accounts for the residual DICOM↔NIfTI deviation when it matches the voxelwise maximum."),
    }

    # Sidecar ↔ DICOM consistency
    sc = {k: sidecar.get(k) for k in SIDECAR_FIELDS if k in sidecar}
    checks = []
    def cmp(name, dicom_val, side_val, scale=1.0, tol=1e-6):
        if dicom_val is None or side_val is None:
            checks.append({"field": name, "dicom": dicom_val, "sidecar": side_val, "status": "N/A"})
            return
        try:
            ok = abs(float(dicom_val) * scale - float(side_val)) <= tol
        except (TypeError, ValueError):
            ok = str(dicom_val).strip() == str(side_val).strip()
        checks.append({"field": name, "dicom": dicom_val, "sidecar": side_val, "status": "PASS" if ok else "MISMATCH"})
    t = rec["dicom_tags"]
    cmp("SeriesNumber", t["SeriesNumber"], sidecar.get("SeriesNumber"))
    cmp("SeriesDescription", t["SeriesDescription"], sidecar.get("SeriesDescription"))
    cmp("RepetitionTime (ms→s)", t["RepetitionTime"], sidecar.get("RepetitionTime"), 1e-3)
    cmp("EchoTime (ms→s)", t["EchoTime"], sidecar.get("EchoTime"), 1e-3)
    cmp("InversionTime (ms→s)", t["InversionTime"], sidecar.get("InversionTime"), 1e-3)
    cmp("FlipAngle", t["FlipAngle"], sidecar.get("FlipAngle"))
    cmp("SliceThickness", t["SliceThickness"], sidecar.get("SliceThickness"))
    cmp("EchoTrainLength", t["EchoTrainLength"], sidecar.get("EchoTrainLength"))
    cmp("PixelBandwidth", t["PixelBandwidth"], sidecar.get("PixelBandwidth"))
    dicom_it = [x for x in (t["ImageType"] or [])]
    side_it = sidecar.get("ImageType") or []
    checks.append({"field": "ImageType", "dicom": dicom_it, "sidecar": side_it,
                   "status": "PASS" if all(x in side_it for x in dicom_it) else "MISMATCH",
                   "note": "dcm2niix may append e.g. MAGNITUDE"})
    rec["sidecar_fields"] = sc
    rec["sidecar_consistency"] = checks
    rec["resolution"] = resolution(ser, sidecar, stack)

    # Storage / clipping
    vw = rec["voxelwise"]
    bits = int(ser.first.BitsStored)
    rec["intensity_storage"] = {
        "bits_stored": bits,
        "max_representable": 2 ** bits - 1,
        "dicom_max": vw["dicom_stored_value_range"][1],
        "fraction_of_range_used": vw["dicom_stored_value_range"][1] / (2 ** bits - 1),
        "nifti_dtype_can_hold_range": bool(np.iinfo(np.dtype(vw["nifti_dtype"])).max >= 2 ** bits - 1)
        if np.issubdtype(np.dtype(vw["nifti_dtype"]), np.integer) else True,
        "rescale_slope_intercept": [t["RescaleSlope"], t["RescaleIntercept"]],
    }

    # FOV extents (RAS) for coverage
    corners = g.apply_affine(sform, g.volume_corners(nimg.shape))
    rec["fov_ras_bounds_mm"] = {"min": corners.min(0).tolist(), "max": corners.max(0).tolist()}
    return rec


# ----------------------------------------------------------------------------
# Cross-series analyses
# ----------------------------------------------------------------------------

def mpr_vs_parent(child_sn: int, parent_sn: int, step: int = 3) -> dict:
    c_path, _ = find_nifti(child_sn)
    p_path, _ = find_nifti(parent_sn)
    c_img, p_img = nib.load(c_path), nib.load(p_path)
    c = np.asarray(c_img.dataobj, dtype=np.float32)[::step, ::step, ::step]
    sub = np.diag([step, step, step, 1.0])
    c_aff = c_img.get_sform() @ sub
    ii = np.stack(np.meshgrid(*[np.arange(n) for n in c.shape], indexing="ij"), -1).reshape(-1, 3)
    w = g.apply_affine(c_aff, ii)
    pidx = g.world_to_index(p_img.get_sform(), w)
    p = np.asarray(p_img.dataobj, dtype=np.float32)
    inside = np.all((pidx >= 0) & (pidx <= np.array(p.shape) - 1), axis=1)
    sampled = ndimage.map_coordinates(p, pidx[inside].T, order=1, mode="nearest")
    cv = c.reshape(-1)[inside]
    fg = (cv > np.percentile(cv, 50)) | (sampled > np.percentile(sampled, 50))
    r = float(np.corrcoef(cv[fg], sampled[fg])[0, 1]) if fg.sum() > 10 else None
    ratio = float(np.median(cv[fg]) / np.median(sampled[fg])) if fg.sum() else None
    rel = np.abs(cv[fg] - sampled[fg] * (ratio or 1)) / (np.abs(sampled[fg] * (ratio or 1)) + 1e-6)
    status = ("CONSISTENT (resampled derivative)" if r is not None and r > 0.9 else
              "INCONCLUSIVE" if r is None else "INCONSISTENT")
    return {
        "child_series": child_sn, "parent_series": parent_sn,
        "method": (f"Exact voxel comparison impossible: the MPR is a scanner-side resampling onto a different "
                   f"grid. Alternative: every {step}rd MPR voxel centre is mapped to the parent grid via both "
                   "sforms (same scanner coordinate frame, no registration) and the parent is sampled with "
                   "trilinear interpolation. Agreement is summarised by Pearson r in voxels above the median "
                   "intensity of either image."),
        "fraction_of_mpr_inside_parent_fov": float(inside.mean()),
        "n_compared": int(fg.sum()),
        "pearson_r": r,
        "median_intensity_ratio_child_over_parent": ratio,
        "median_relative_difference_after_scaling": float(np.median(rel)) if rel.size else None,
        "status": status,
        "interpretation_note": ("Differences are expected from two interpolations (scanner + trilinear) and "
                                "are not conversion errors. Agreement shows the MPR is a resampled view of "
                                "the parent; it does not make the MPR suitable for measurement."),
    }


def contrast_evidence(records: list[dict], pre_keywords: list[str]) -> dict:
    rows = []
    first_agent_time = None
    for r in sorted([x for x in records if x["kind"] == "image"], key=lambda x: x["series_number"]):
        t = r["dicom_tags"]
        agent = (t.get("ContrastBolusAgent") or "").strip()
        acq = t.get("AcquisitionTime") or t.get("SeriesTime")
        if agent and (first_agent_time is None or (acq and acq < first_agent_time)):
            first_agent_time = acq
        rows.append({"series": r["series_number"], "description": t.get("SeriesDescription"),
                     "contrast_agent_tag": agent or None, "acquisition_or_series_time": acq,
                     "contrast_start_time_tag": t.get("ContrastBolusStartTime"),
                     "derived": r["resolution"]["derived_resampled"]})
    for row in rows:
        desc = (row["description"] or "").lower().replace("_", " ")
        tagged = bool(row["contrast_agent_tag"])
        before_first = first_agent_time and row["acquisition_or_series_time"] and \
            row["acquisition_or_series_time"] < first_agent_time
        if tagged:
            status = "Post-contrast (DICOM ContrastBolusAgent present)"
        elif any(k in desc for k in pre_keywords) and before_first:
            status = "Pre-contrast (protocol name states pre-contrast, no agent tag, acquired before first tagged series)"
        elif before_first:
            status = ("Probably pre-contrast (no agent tag; acquired before first tagged series). "
                      "Injection time not recorded — not verifiable from metadata alone.")
        else:
            status = "Indeterminate"
        row["status"] = status
    return {"series": rows, "first_tagged_series_time": first_agent_time,
            "limitation": ("If ContrastBolusStartTime is empty (common), the injection time is unknown. "
                           "The agent tag is operator/console-populated; its absence is supporting, not "
                           "conclusive, evidence of pre-contrast status.")}


def pre_post_comparability(by_sn: dict, pairs_cfg: list[dict]) -> list[dict]:
    fields = [
        ("Sequence", lambda r: r["sidecar_fields"].get("PulseSequenceType")),
        ("2D/3D", lambda r: r["dicom_tags"]["MRAcquisitionType"]),
        ("Sequence name", lambda r: r["dicom_tags"]["SequenceName"]),
        ("TR (ms)", lambda r: r["dicom_tags"]["RepetitionTime"]),
        ("TE (ms)", lambda r: r["dicom_tags"]["EchoTime"]),
        ("Flip angle (°)", lambda r: r["dicom_tags"]["FlipAngle"]),
        ("Echo train length", lambda r: r["dicom_tags"]["EchoTrainLength"]),
        ("Scan options (fat suppression etc.)", lambda r: r["dicom_tags"]["ScanOptions"]),
        ("Orientation", lambda r: r["dicom_orientation_code"]),
        ("Displayed voxel (mm)", lambda r: [round(x, 3) for x in r["resolution"]["displayed_voxel_spacing_mm"]]),
        ("Acquired voxel nominal (mm)", lambda r: r["resolution"]["acquired_voxel_mm_nominal"]),
        ("Slices", lambda r: r["stack_geometry"]["n_slices"]),
        ("Deep-learning recon", lambda r: r["resolution"]["deep_learning_reconstruction"]),
        ("Compressed sensing", lambda r: r["resolution"]["compressed_sensing_factor"]),
        ("Vendor 2D interpolation", lambda r: r["resolution"]["vendor_interpolation_2d"]),
        ("ImageType", lambda r: r["dicom_tags"]["ImageType"]),
    ]
    out = []
    for pc in pairs_cfg:
        pre, post, label = pc["pre"], pc["post"], pc["label"]
        if pre not in by_sn or post not in by_sn:
            continue
        rows, n_diff = [], 0
        for name, fn in fields:
            a, b = fn(by_sn[pre]), fn(by_sn[post])
            same = a == b
            n_diff += 0 if same else 1
            rows.append({"parameter": name, "pre": a, "post": b, "identical": same})
        # The verdict is a reviewed judgement stored in the dataset configuration; the parameter
        # table computed here is the evidence it rests on.
        out.append({"pre_series": pre, "post_series": post, "label": label, "parameters": rows,
                    "n_differences": n_diff, "verdict": pc["verdict"]})
    return out


def frame_of_reference(records: list[dict]) -> dict:
    fors = {}
    for r in records:
        if r["kind"] == "image":
            for h in r["uids"]["FrameOfReferenceUID_hash"]:
                fors.setdefault(h, []).append(r["series_number"])
    return {"frame_of_reference_groups": fors, "single_frame_of_reference": len(fors) == 1,
            "note": ("A shared Frame of Reference means all series are expressed in the same scanner "
                     "coordinate system. It does NOT guarantee anatomical alignment: patient motion between "
                     "series is not captured by the headers.")}


def slicer_investigation(srec: dict, observation: dict) -> dict:
    st = srec["stack_geometry"]
    off = np.array(st["inplane_offsets_mm"])
    spacing = srec["resolution"]["displayed_voxel_spacing_mm"]
    # Bounding-box extents in the orthogonal (row, col, normal) frame of slice 1, as used when a
    # regularised volume is built with an orthonormal direction matrix.
    ext_row = (srec["dicom_tags"]["Columns"] - 1) * spacing[0] + (off[:, 0].max() - off[:, 0].min())
    ext_col = (srec["dicom_tags"]["Rows"] - 1) * spacing[1] + (off[:, 1].max() - off[:, 1].min())
    n_row_ceil = int(np.ceil(ext_row / spacing[0] - 1e-12)) + 1
    n_col_ceil = int(np.ceil(ext_col / spacing[1] - 1e-12)) + 1
    vw = srec["voxelwise"]
    sn = srec["series_number"]
    dicom_dims = [srec["dicom_tags"]["Columns"], srec["dicom_tags"]["Rows"], st["n_slices"]]
    nifti_dims = srec["nifti"]["shape"]
    hardened = observation.get("after_hardening_dims")
    grown = [i for i, (a, b) in enumerate(zip(dicom_dims, hardened or dicom_dims)) if b > a]
    offset_axis = 0 if (off[:, 0].max() - off[:, 0].min()) >= (off[:, 1].max() - off[:, 1].min()) else 1
    axis_names = ["image-row direction (columns axis)", "image-column direction (rows axis)", "slice axis"]
    irregularity = max(st["inplane_drift_total_mm"], st["nonlinearity_max_mm"], st["spacing_range_mm"])
    matches = bool(grown) and grown == [offset_axis] and \
        [n_row_ceil, n_col_ceil][offset_axis] == (hardened or dicom_dims)[offset_axis]
    dims = lambda d: "×".join(str(x) for x in d)
    explanation = (
        "If a regularised volume is resampled onto an orthogonal grid that must fully contain the displaced "
        "slices, any non-zero in-plane offset — however small — makes the required extent exceed (N−1)·spacing, "
        f"and a ceiling operation adds one voxel along that axis. The largest in-plane offsets of series {sn} lie "
        f"along the {axis_names[offset_axis]}; the hardened Slicer volume grew along "
        f"{', '.join(axis_names[i] for i in grown) or 'no axis'}; the bounding-box model predicts "
        f"{[n_row_ceil, n_col_ceil][offset_axis]} voxels on that axis "
        f"({'consistent' if matches else 'NOT consistent'} with the observation).")
    conclusion = (
        "Both results are internally consistent and neither is shown to be incorrect. The DICOM slice positions "
        f"of series {sn} deviate from a perfectly regular, orthogonal stack by at most {irregularity * 1000:.2f} µm, "
        "at the level of the 0.0001 mm IPP quantisation plus IOP rounding. dcm2niix stores the native "
        f"{dims(dicom_dims)} samples losslessly (axis-permuted to {dims(nifti_dims)}) with an affine that reproduces "
        f"every DICOM voxel position to within {vw['spatial_deviation_sform']['max_mm']:.4f} mm. A Slicer "
        "acquisition transform built from these positions can only encode displacements of this size; hardening "
        "it resamples (interpolates) the data onto a new grid whose bounding box rounds up by one voxel along the "
        f"axis carrying the offset ({dims(hardened) if hardened else 'n/a'} observed). "
        + ("This is best explained by bounding-box rounding during resampling, not by geometric information lost by "
           "dcm2niix. " if matches else "The observed growth does not match the model; further investigation needed. ")
        + "This explanation is a Hypothesis consistent with the measurements; Slicer's internal tolerance and "
        "resampling rule were not inspected in its source code, and the transform's displacement values should be "
        "confirmed manually in Slicer.")
    return {
        "observation_reported_by_user": {**observation, "dcm2niix_dims": nifti_dims},
        "model_matches_observation": matches,
        "dicom_measurements": {
            "spacing_min_max_mm": [st["spacing_min_mm"], st["spacing_max_mm"]],
            "spacing_range_mm": st["spacing_range_mm"],
            "inplane_drift_total_mm": st["inplane_drift_total_mm"],
            "inplane_offset_row_dir_last_mm": st["inplane_offset_row_dir_last_mm"],
            "inplane_offset_col_dir_last_mm": st["inplane_offset_col_dir_last_mm"],
            "inplane_offset_range_row_dir_mm": float(off[:, 0].max() - off[:, 0].min()),
            "inplane_offset_range_col_dir_mm": float(off[:, 1].max() - off[:, 1].min()),
            "nonlinearity_max_mm": st["nonlinearity_max_mm"],
            "tilt_deg": st["tilt_deg"],
            "ipp_decimal_precision_note": "IPP values are stored with 4 decimals (0.0001 mm quantisation).",
        },
        "bounding_box_model": {
            "extent_along_row_dir_mm": ext_row,
            "extent_along_col_dir_mm": ext_col,
            "voxels_needed_row_dir_ceil": n_row_ceil,
            "voxels_needed_col_dir_ceil": n_col_ceil,
            "explanation": explanation,
        },
        "dcm2niix_result": {
            "slice_model": srec["dcm2niix_slice_model"],
            "nifti_shape": srec["nifti"]["shape"],
            "axis_mapping": srec["nifti"]["axis_mapping_dicom_crk_to_nifti"],
            "voxelwise_status": vw["status_sform"],
            "max_deviation_mm": vw["spatial_deviation_sform"]["max_mm"],
            "rms_deviation_mm": vw["spatial_deviation_sform"]["rms_mm"],
            "intensity_status": vw["intensity_status"],
            "bijective": vw["bijective_one_to_one"],
        },
        "conclusion": conclusion,
        "consequence": ("The hardened Slicer clone is an interpolated derivative and should not be used for "
                        "measurement in preference to the native grid. The dcm2niix NIfTI retains the native "
                        "samples."),
        "manual_confirmation_needed": [
            "In Slicer, inspect the acquisition transform's displacement magnitudes (Transforms module): expected ≤ ~0.001 mm.",
            "Check the Slicer log/DICOM import warning for the regularisation tolerance that triggered the transform.",
            "Compare the hardened clone's origin and spacing with the original; confirm the extra column lies at the volume edge.",
        ],
    }


def main() -> int:
    cfg = load_config()
    mpr_parents = {int(k): int(v) for k, v in cfg.get("mpr_parents", {}).items()}
    so = cfg.get("slicer_observation")
    slicer_sn = int(so["series"]) if so else None
    SERIES_OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for folder in C.dicom_series_dirs():
        print(f"Validating {folder.name} ...", flush=True)
        rec = validate_series(folder)
        records.append(rec)
        name = f"series_{rec['series_number']:02d}" if rec["kind"] == "image" else f"{folder.name}_nonimage"
        (SERIES_OUT / f"{name}.json").write_text(json.dumps(to_jsonable(rec), indent=1), encoding="utf-8")
        if rec["kind"] == "image":
            vw = rec["voxelwise"]
            print(f"  series {rec['series_number']}: geometry {vw['status_sform']} "
                  f"(max {vw['spatial_deviation_sform']['max_mm']:.2e} mm), intensities {vw['intensity_status']}, "
                  f"bijective={vw['bijective_one_to_one']}", flush=True)

    by_sn = {r["series_number"]: r for r in records if r["kind"] == "image"}
    print("Cross-series checks ...", flush=True)
    summary = {
        "provenance": provenance.record("Scripts/phase1_validate.py", {
            "TOL_EXACT_MM": g.TOL_EXACT_MM, "TOL_ACCEPT_FRACTION_OF_VOXEL": g.TOL_ACCEPT_FRACTION_OF_VOXEL}),
        "folder_to_series": {r["dicom_folder"]: r["series_number"] for r in records},
        "series": {str(k): {kk: v[kk] for kk in ("dicom_folder", "n_files", "transfer_syntax", "sop_class")}
                   for k, v in by_sn.items()},
        "non_image_objects": [r for r in records if r["kind"] != "image"],
        "mpr_vs_parent": [mpr_vs_parent(c, p) for c, p in mpr_parents.items() if c in by_sn and p in by_sn],
        "contrast": contrast_evidence(records, cfg.get("pre_contrast_name_keywords", [])),
        "pre_post_comparability": pre_post_comparability(by_sn, cfg.get("pre_post_pairs", [])),
        "frame_of_reference": frame_of_reference(records),
        "slicer_investigation": (slicer_investigation(by_sn[slicer_sn], so) if slicer_sn in by_sn else None),
    }
    (OUT / "phase1_summary.json").write_text(json.dumps(to_jsonable(summary), indent=1), encoding="utf-8")
    print(f"Written {OUT.relative_to(ROOT).as_posix()}/phase1_summary.json and {len(records)} series files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
