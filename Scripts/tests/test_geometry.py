"""Synthetic tests for Scripts/mriai/geometry.py. No medical data are used."""

import nibabel as nib
import numpy as np
import pytest

from mriai import geometry as g

# An oblique sagittal-like orientation (row ≈ +y, col ≈ −z), similar in form to a sagittal acquisition.
_theta = np.radians(5.0)
ROW = np.array([0.0, np.cos(_theta), -np.sin(_theta)])
COL = np.array([np.sin(_theta) * 0.1, -np.sin(_theta), -np.cos(_theta)])
COL = COL - ROW * np.dot(COL, ROW)
COL /= np.linalg.norm(COL)
IOP = np.concatenate([ROW, COL])
PS = (0.9765625, 0.9765625)


def make_stack(n=20, spacing=1.0, shear=(0.0, 0.0), jitter=None, origin=(-80.0, -120.0, 100.0)):
    _, _, normal = g.iop_vectors(IOP)
    ipps = []
    for k in range(n):
        p = np.array(origin) + k * spacing * normal + k * shear[0] * ROW + k * shear[1] * COL
        if jitter is not None:
            p = p + jitter[k]
        ipps.append(p)
    return np.array(ipps)


def test_lps_ras_conversion():
    p_lps = np.array([10.0, -20.0, 30.0, 1.0])
    p_ras = g.LPS_TO_RAS @ p_lps
    assert np.allclose(p_ras[:3], [-10.0, 20.0, 30.0])


def test_iop_orthonormal_and_normal():
    err = g.iop_orthonormality_error(IOP)
    assert err["row_norm_error"] < 1e-12 and abs(err["dot_product"]) < 1e-12
    _, _, n = g.iop_vectors(IOP)
    assert abs(np.linalg.norm(n) - 1) < 1e-12


def test_slice_voxel_world_matches_affine():
    ipp = np.array([1.0, 2.0, 3.0])
    a = g.slice_affine_lps(ipp, IOP, PS)
    cols, rows = np.array([0, 5, 255]), np.array([0, 7, 100])
    w1 = g.slice_voxel_world_lps(ipp, IOP, PS, cols, rows)
    w2 = g.apply_affine(a, np.stack([cols, rows, np.zeros(3)], 1))
    assert np.allclose(w1, w2)
    # column index moves along IOP row direction scaled by PixelSpacing[1]
    assert np.allclose(w1[1] - w1[0], 5 * ROW * PS[1] + 7 * COL * PS[0])


def test_regular_stack_has_no_shear_or_tilt():
    s = g.analyse_stack(make_stack(), IOP).summary()
    assert abs(s["spacing_mean_mm"] - 1.0) < 1e-9
    assert s["spacing_range_mm"] < 1e-9
    assert s["inplane_drift_total_mm"] < 1e-9
    assert s["tilt_deg"] < 1e-6
    assert s["nonlinearity_max_mm"] < 1e-9


def test_rounded_iop_does_not_create_spurious_tilt():
    """IOP stored with ~6 significant digits must not appear as a tilted stack."""
    iop_rounded = np.round(IOP, 4)
    _, _, n = g.iop_vectors(iop_rounded)
    ipps = np.array([k * 1.0 * n for k in range(50)])
    s = g.analyse_stack(ipps, iop_rounded).summary()
    assert s["tilt_deg"] < 1e-6


def test_sheared_stack_detected():
    s = g.analyse_stack(make_stack(n=11, shear=(0.05, 0.0)), IOP).summary()
    assert abs(s["inplane_drift_total_mm"] - 0.5) < 1e-9
    assert abs(s["inplane_offset_row_dir_last_mm"] - 0.5) < 1e-9
    assert abs(s["tilt_deg"] - np.degrees(np.arctan(0.05))) < 1e-6
    assert s["nonlinearity_max_mm"] < 1e-9  # linear shear


def test_stack_affine_represents_linear_shear_exactly():
    ipps = make_stack(n=11, shear=(0.05, -0.02))
    a = g.stack_affine_lps(ipps, IOP, PS)
    k = np.arange(11)
    pred = g.apply_affine(a, np.stack([np.zeros(11), np.zeros(11), k], 1))
    assert np.allclose(pred, ipps)
    assert g.orthogonality_deg(a)["ik"] != pytest.approx(90.0, abs=1e-3)


def test_nonlinear_jitter_and_irregular_spacing_detected():
    jit = np.zeros((10, 3))
    jit[4] = 0.2 * ROW
    s = g.analyse_stack(make_stack(n=10, jitter=jit), IOP).summary()
    assert s["nonlinearity_max_mm"] > 0.1
    ipps = make_stack(n=10)
    ipps[5:] += 0.5 * g.iop_vectors(IOP)[2]  # gap
    s2 = g.analyse_stack(ipps, IOP).summary()
    assert abs(s2["spacing_max_mm"] - 1.5) < 1e-9 and abs(s2["spacing_range_mm"] - 0.5) < 1e-9


def test_unsorted_input_is_sorted_along_normal():
    ipps = make_stack(n=6)
    shuffled = ipps[[3, 0, 5, 1, 4, 2]]
    st = g.analyse_stack(shuffled, IOP)
    assert np.allclose(shuffled[st.order], ipps)


@pytest.mark.parametrize("perm,flips", [((0, 1, 2), (1, 1, 1)), ((2, 0, 1), (1, 1, 1)),
                                        ((2, 1, 0), (-1, 1, -1)), ((1, 2, 0), (1, -1, 1))])
def test_permuted_flipped_nifti_voxels_map_back_exactly(tmp_path, perm, flips):
    """A NIfTI written with permuted/flipped axes must give the same world coordinate
    and intensity for every DICOM voxel (lossless reordering)."""
    nc, nr, nk = 6, 5, 4
    rng = np.random.default_rng(0)
    data_crk = rng.integers(0, 4096, size=(nc, nr, nk)).astype(np.int16)
    ipps = make_stack(n=nk, spacing=1.2, shear=(0.03, 0.0))
    aff_ras = g.LPS_TO_RAS @ g.stack_affine_lps(ipps, IOP, PS)

    # Reorder data and affine consistently
    arr = np.transpose(data_crk, perm)
    m = np.zeros((4, 4))
    m[3, 3] = 1
    for new_ax, old_ax in enumerate(perm):
        m[old_ax, new_ax] = 1.0
    aff = aff_ras @ m
    for ax, f in enumerate(flips):
        if f < 0:
            arr = np.flip(arr, axis=ax)
            flip = np.eye(4)
            flip[ax, ax] = -1
            flip[ax, 3] = arr.shape[ax] - 1
            aff = aff @ flip
    img = nib.Nifti1Image(np.ascontiguousarray(arr), aff)
    img.set_sform(aff, code=1)
    path = tmp_path / "synthetic.nii.gz"
    nib.save(img, path)

    back = nib.load(path)
    vol = np.asarray(back.dataobj)
    sform = back.get_sform()
    stats = g.RunningDistance()
    for k in range(nk):
        cc, rr = np.meshgrid(np.arange(nc), np.arange(nr), indexing="ij")
        w = g.slice_voxel_world_lps(ipps[k], IOP, PS, cc.ravel(), rr.ravel())
        w_ras = w * np.array([-1, -1, 1])
        idx = g.world_to_index(sform, w_ras)
        nearest = np.rint(idx).astype(int)
        stats.add(np.linalg.norm(g.apply_affine(sform, nearest) - w_ras, axis=1))
        assert np.array_equal(vol[tuple(nearest.T)], data_crk[cc.ravel(), rr.ravel(), k])
    r = stats.result()
    assert r["max_mm"] < 1e-3  # float32 sform precision
    assert g.classify_deviation(r["max_mm"], 0.97) == "PASS (exact)"


def test_corner_deviation_and_classification():
    a = np.diag([1.0, 1.0, 1.0, 1.0])
    b = a.copy()
    b[0, 3] = 0.05
    d = g.corner_deviation(a, b, (10, 10, 10))
    assert abs(d["max_mm"] - 0.05) < 1e-12 and abs(d["rms_mm"] - 0.05) < 1e-12
    assert g.classify_deviation(0.005, 1.0) == "PASS (exact)"
    assert g.classify_deviation(0.05, 1.0) == "PASS (sub-voxel)"
    assert g.classify_deviation(0.5, 1.0) == "FAIL"
    assert g.classify_deviation(None, 1.0) == "INCONCLUSIVE"


def test_orientation_codes_and_permutation():
    assert g.orientation_codes(np.diag([1, 1, 1, 1.0])) == "RAS"
    assert g.orientation_codes(np.diag([-1, 1, 1, 1.0])) == "LAS"
    a = np.eye(4)
    b = np.eye(4)[:, [2, 0, 1, 3]]
    assert g.axis_permutation(a, b)[0] == (1, 1)


def test_running_distance_equals_batch():
    rng = np.random.default_rng(1)
    d = rng.random(1000)
    rd = g.RunningDistance()
    rd.add(d[:300])
    rd.add(d[300:])
    r = rd.result()
    assert abs(r["max_mm"] - d.max()) < 1e-12
    assert abs(r["mean_mm"] - d.mean()) < 1e-12
    assert abs(r["rms_mm"] - np.sqrt((d ** 2).mean())) < 1e-12
