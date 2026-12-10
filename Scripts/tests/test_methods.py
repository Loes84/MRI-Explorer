"""Tests of pure method functions on synthetic data only (no medical data, no configuration needed)."""

import nibabel as nib
import numpy as np
import pytest

from mriai import config as C


def test_require_returns_nested_value():
    assert C.require({"a": {"b": [1, 2]}}, "a.b") == [1, 2]


@pytest.mark.parametrize("cfg", [{}, {"a": None}, {"a": {"b": None}}, {"a": 3}])
def test_require_stops_on_missing_or_null(cfg):
    with pytest.raises(C.ConfigError):
        C.require(cfg, "a.b")


def test_sphere_fit_recovers_centre_and_radius():
    from phase3_globe import fibonacci_dirs, sphere_fit
    c0, r0 = np.array([12.0, -3.0, 40.0]), 11.5
    P = c0 + r0 * fibonacci_dirs(300)
    c, r = sphere_fit(P)
    assert np.allclose(c, c0, atol=1e-6) and r == pytest.approx(r0, abs=1e-6)


def test_reflect_points_is_an_involution_and_fixes_the_plane():
    from phase2_bilateral import reflect_points
    n = np.array([1.0, 0.2, -0.1]); n /= np.linalg.norm(n); off = 2.5
    pts = np.random.default_rng(0).normal(size=(50, 3)) * 30
    assert np.allclose(reflect_points(reflect_points(pts, n, off), n, off), pts)
    on_plane = pts - ((pts @ n) - off)[:, None] * n
    assert np.allclose(reflect_points(on_plane, n, off), on_plane)


def test_describe_recovers_a_known_midsagittal_plane():
    from phase2_symmetry import describe
    n = np.array([1.0, 0.05, 0.0]); n /= np.linalg.norm(n); off = 1.8
    S = np.eye(4)
    S[:3, :3] = np.eye(3) - 2 * np.outer(n, n)
    S[:3, 3] = 2 * off * n
    d = describe(S)
    assert np.allclose(d["normal_ras"], n, atol=1e-4)
    assert d["offset_mm"] == pytest.approx(off, abs=0.01)
    assert d["involution_error"] < 1e-6


def test_position_categories():
    from phase4_reference_comparison import position
    q = (1.0, 2.0, 3.0, 4.0)  # p5, p25, p75, p95
    assert position(2.5, *q) == "within the middle half"
    assert position(3.5, *q) == "within the central 90 % (upper part)"
    assert position(1.5, *q) == "within the central 90 % (lower part)"
    assert position(5.0, *q) == "above the central 90 %"
    assert position(0.5, *q) == "below the central 90 %"


def test_evans_index_on_synthetic_labels():
    from phase4_reference_comparison import evans
    seg = np.zeros((160, 100, 6), np.int16)
    seg[10:150, 10:90, :] = 2                 # 'brain' mask, 140 mm wide
    seg[70:79, 40:51, :] = 10; seg[82:91, 40:51, :] = 49   # thalami, anterior edge y = 50
    seg[60:80, 55:66, :] = 4; seg[80:100, 55:66, :] = 43   # frontal horns, outer width 40 mm
    ev = evans(nib.Nifti1Image(seg, np.eye(4)))
    assert ev["frontal_horn_width_mm"] == pytest.approx(40.0)
    assert ev["inner_skull_width_mm"] == pytest.approx(140.0)
    assert ev["evans_index"] == pytest.approx(40 / 140, abs=1e-3)
