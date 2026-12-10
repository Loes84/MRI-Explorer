"""Phase 4: documentation dossier for one point of interest in the brain (e.g. a FLAIR attention-aid cluster).

The point is either a candidate number from phase4_flair_review.candidates() (re-derived with the same threshold and
ordering) or an explicit scanner RAS coordinate. Documents:
  - scanner coordinates (NIfTI RAS+ and DICOM LPS, mm),
  - the nearest original DICOM slices (series, folder, instance number, distance from the slice plane),
  - SynthSeg labels of the primary series at and around the point, distance to ventricle and cortex,
  - local FLAIR / T2 contrast relative to surrounding tissue (descriptive),
  - native-resolution crops of the 2D series (three adjacent native slices each) and the 3D T1 series sampled in
    the FLAIR plane (single 1 mm plane plus slab mean), and sagittal / coronal reformats through the point.
Series roles: config/phase4.json "flair_review" (flair, t2, t1_3d) and optional "poi_dossier" (t1_2d, t1_post_3d).
Requires FreeSurferColorLUT.txt in results/brain/atlas/ (download it yourself; see THIRD_PARTY.md).
Display only (radiological orientation); nothing is written to source folders.
Output: results/brain/results/poi_<tag>.json, results/brain/figures/poi_<tag>_*.png
Usage: uv run python Scripts/phase4_poi_dossier.py <candidate number>
       uv run python Scripts/phase4_poi_dossier.py --ras <x> <y> <z> [--tag name]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pydicom  # noqa: E402
from scipy import ndimage as nd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mriai import config as C  # noqa: E402

ROOT = C.ROOT
BH = ROOT / "results" / "brain"
FIG = BH / "figures"
HALF_MM = 20.0


def roles():
    cfg = C.load("phase4")
    r = {k: int(C.require(cfg, f"flair_review.{k}")) for k in ("flair", "t2", "t1_3d")}
    extra = cfg.get("poi_dossier") or {}
    r.update({k: int(extra[k]) for k in ("t1_2d", "t1_post_3d") if extra.get(k) is not None})
    r["primary"] = int(C.require(cfg, "series.primary"))
    return r


def load(s):
    i = nib.load(str(C.find_nifti(s)))
    return i, np.asanyarray(i.dataobj).astype(np.float32)


def sample(img, data, world, order=1):
    ijk = nib.affines.apply_affine(np.linalg.inv(img.affine), world.reshape(-1, 3)).T
    return nd.map_coordinates(data, ijk, order=order, mode="constant", cval=0).reshape(world.shape[:-1])


def win(a, lo=1, hi=99.5):
    v = a[a > 0]
    if v.size == 0:
        return a
    lo_, hi_ = np.percentile(v, [lo, hi])
    return np.clip((a - lo_) / (hi_ - lo_ + 1e-9), 0, 1)


def candidate_centroid(cand, flair_sn, zthr=4.0, min_vox=3, n_show=12):
    """Same procedure as phase4_flair_review.candidates(); returns the RAS centroid of candidate `cand` (1-based)."""
    s = nib.load(str(BH / f"synthseg/s{flair_sn}/seg.nii.gz"))
    r = nib.load(str(BH / f"synthseg/s{flair_sn}/resampled.nii.gz"))
    seg = np.asanyarray(s.dataobj)
    im = np.asanyarray(r.dataobj).astype(np.float32)
    wme = nd.binary_erosion(np.isin(seg, [2, 41]), iterations=2)
    v = im[wme]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    lab, n = nd.label(wme & (im > med + zthr * mad))
    sizes = nd.sum(np.ones_like(lab), lab, range(1, n + 1))
    keep = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] >= min_vox][:n_show]
    L = keep[cand - 1]
    m = lab == L
    c_w = nib.affines.apply_affine(s.affine, np.array(nd.center_of_mass(m)))
    peak = (im[m].max() - med) / mad
    extent = np.ptp(nib.affines.apply_affine(s.affine, np.argwhere(m)), axis=0)
    return c_w, dict(cluster_voxels_1mm=int(m.sum()), cluster_extent_mm_xyz=[round(float(x), 1) for x in extent],
                     peak_flair_wm_mad_units=round(float(peak), 1))


def dicom_slices(p_ras, s, n=3):
    p_lps = p_ras * np.array([-1, -1, 1])
    folder = C.find_dicom_series(s)
    rows = []
    for f in sorted(p for p in folder.iterdir() if p.is_file()):
        d = pydicom.dcmread(str(f), stop_before_pixels=True)
        ipp = np.array(d.ImagePositionPatient, float)
        iop = np.array(d.ImageOrientationPatient, float)
        nrm = np.cross(iop[:3], iop[3:])
        dist = float(np.dot(p_lps - ipp, nrm))
        rows.append(dict(series=int(d.SeriesNumber), dicom_folder=str(folder.relative_to(C.DICOM)), file=f.name,
                         instance=int(d.InstanceNumber), slice_thickness_mm=float(d.SliceThickness),
                         signed_distance_from_slice_plane_mm=round(dist, 2)))
    rows.sort(key=lambda r: abs(r["signed_distance_from_slice_plane_mm"]))
    return rows[:n]


def lut_names():
    lut = BH / "atlas" / "FreeSurferColorLUT.txt"
    if not lut.exists():
        raise SystemExit(f"Missing {lut}: download FreeSurferColorLUT.txt from the official FreeSurfer distribution.")
    names = {}
    for line in lut.read_text().splitlines():
        t = line.split()
        if len(t) >= 2 and t[0].isdigit():
            names[int(t[0])] = t[1]
    return names


def seg_context(p_ras, primary_sn):
    s = nib.load(str(BH / f"synthseg/s{primary_sn}/seg.nii.gz"))
    seg = np.asanyarray(s.dataobj).astype(int)
    names = lut_names()
    ijk = np.round(nib.affines.apply_affine(np.linalg.inv(s.affine), p_ras)).astype(int)
    at = names.get(int(seg[tuple(ijk)]), "?")
    r = 4  # voxels (~4 mm) neighbourhood
    sub = seg[ijk[0] - r:ijk[0] + r + 1, ijk[1] - r:ijk[1] + r + 1, ijk[2] - r:ijk[2] + r + 1]
    u, c = np.unique(sub, return_counts=True)
    neigh = {names.get(int(k), str(k)): int(v) for k, v in sorted(zip(u, c), key=lambda x: -x[1])}
    zooms = np.array(s.header.get_zooms()[:3])

    def dist_to(labels):
        mask = np.isin(seg, labels)
        if not mask.any():
            return None
        dt = nd.distance_transform_edt(~mask, sampling=zooms)
        return round(float(dt[tuple(ijk)]), 1)

    ctx = [k for k in np.unique(seg) if 1000 <= k < 3000]
    nearest = None
    if ctx:
        _, ind = nd.distance_transform_edt(~np.isin(seg, ctx), sampling=zooms, return_indices=True)
        nearest = names.get(int(seg[tuple(ind[:, ijk[0], ijk[1], ijk[2]])]), "?")
    return dict(label_at_point=at, labels_within_4mm_voxel_counts=neigh,
                dist_to_lateral_ventricle_mm=dist_to([4, 5, 43, 44]), dist_to_any_cortex_mm=dist_to(ctx + [3, 42]),
                nearest_cortical_parcel=nearest)


def local_contrast(img, data, p_ras):
    """Point value vs. ring 4-8 mm in-plane (same slice) for 2D series: (value - ring median)/ring MAD."""
    ijk = nib.affines.apply_affine(np.linalg.inv(img.affine), p_ras)
    k = int(round(ijk[2]))
    z = np.array(img.header.get_zooms()[:2])
    ii, jj = np.meshgrid(np.arange(data.shape[0]), np.arange(data.shape[1]), indexing="ij")
    d = np.hypot((ii - ijk[0]) * z[0], (jj - ijk[1]) * z[1])
    sl = data[..., k]
    core = sl[d <= 1.0]
    ring = sl[(d >= 4) & (d <= 8)]
    med = np.median(ring)
    mad = 1.4826 * np.median(np.abs(ring - med))
    return round(float((core.mean() - med) / mad), 1)


def parse(argv):
    if argv[:1] == ["--ras"]:
        c = np.array([float(x) for x in argv[1:4]])
        tag = argv[argv.index("--tag") + 1] if "--tag" in argv else "point"
        return c, tag, None
    if not argv:
        raise SystemExit(__doc__)
    return None, f"cand{int(argv[0])}", int(argv[0])


def main():
    c, tag, cand = parse(sys.argv[1:])
    rl = roles()
    info = {}
    if cand is not None:
        c, info = candidate_centroid(cand, rl["flair"])
    two_d = [s for s in (rl["flair"], rl["t2"], rl.get("t1_2d")) if s is not None]
    three_d = [s for s in (rl["t1_3d"], rl.get("t1_post_3d")) if s is not None]
    imgs = {s: load(s) for s in two_d + three_d}
    i5 = imgs[rl["flair"]][0]
    out = dict(
        point=tag, candidate=cand,
        coordinate_convention="NIfTI scanner RAS+ (x: +right, y: +anterior, z: +superior), mm; DICOM patient LPS = (-x, -y, z)",
        ras_mm=[round(float(v), 1) for v in c], lps_mm=[round(float(v), 1) for v in c * [-1, -1, 1]], **info,
        dicom_nearest_slices={str(s): dicom_slices(c, s) for s in two_d},
        dicom_nearest_3d={str(s): dicom_slices(c, s, 1) for s in three_d},
        synthseg_primary=seg_context(c, rl["primary"]),
        local_contrast_point_vs_4to8mm_ring_mad_units={f"S{s}": local_contrast(*imgs[s], c) for s in two_d},
    )
    (BH / "results").mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    (BH / f"results/poi_{tag}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    # Figure 1: native 2D series, three adjacent slices each, 40 mm crop in each series' own slice plane
    fig, ax = plt.subplots(len(two_d), 3, figsize=(9.6, 3.4 * len(two_d)), squeeze=False)
    for r, s in enumerate(two_d):
        img, data = imgs[s]
        ijk = nib.affines.apply_affine(np.linalg.inv(img.affine), c)
        px = float(img.header.get_zooms()[0])
        h = int(round(HALF_MM / px))
        i0, j0, k0 = (int(round(v)) for v in ijk)
        for col, dk in enumerate((-1, 0, 1)):
            k = k0 + dk
            ax[r, col].axis("off")
            if not 0 <= k < data.shape[2]:
                continue
            a = data[max(i0 - h, 0):i0 + h, max(j0 - h, 0):j0 + h, k]
            ax[r, col].imshow(win(a).T[::-1], cmap="gray", interpolation="nearest")
            if dk == 0:
                ax[r, col].add_patch(plt.Circle((h, h), 3.0 / px, fill=False, color="yellow", lw=0.8, alpha=0.8))
            dist = (ijk[2] - k) * float(img.header.get_zooms()[2])
            p_k = nib.affines.apply_affine(img.affine, [ijk[0], ijk[1], k])
            inst = dicom_slices(p_k, s, 1)[0]["instance"]
            ax[r, col].set_title(f"S{s} slice {k} (DICOM instance {inst})\npoint {dist:+.1f} mm from this plane", fontsize=8)
    fig.suptitle(f"{tag}, RAS ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f}) mm: native slices, 40 mm field, radiological display\n"
                 f"rows: series {', '.join(map(str, two_d))}; circle = 6 mm diameter around the point", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / f"poi_{tag}_native_2d.png", dpi=110)
    plt.close(fig)

    # Figure 2: 3D T1 series at 0.5 mm display sampling in the FLAIR plane, plus orthogonal planes of the first one
    slab = i5.affine[:3, 2] / np.linalg.norm(i5.affine[:3, 2])
    th = float(i5.header.get_zooms()[2]); nsl = max(1, int(round(th)))
    offs = [(-(nsl - 1) / 2 + m) for m in range(nsl)]
    e1 = i5.affine[:3, 0] / np.linalg.norm(i5.affine[:3, 0])
    e2 = i5.affine[:3, 1] / np.linalg.norm(i5.affine[:3, 1])
    g = np.arange(-HALF_MM, HALF_MM, 0.5)
    A, B = np.meshgrid(g, g, indexing="ij")
    plane = c + A[..., None] * e1 + B[..., None] * e2
    panels = []
    for s in three_d:
        img, data = imgs[s]
        panels.append((sample(img, data, plane), f"S{s} 1 mm plane (FLAIR orientation)"))
        panels.append((np.mean([sample(img, data, plane + o * slab) for o in offs], axis=0),
                       f"S{s} {nsl} mm slab mean (= FLAIR slice)"))
    img, data = imgs[three_d[0]]
    sag = c + A[..., None] * np.array([0, 1.0, 0]) + B[..., None] * np.array([0, 0, 1.0])
    cor = c - A[..., None] * np.array([1.0, 0, 0]) + B[..., None] * np.array([0, 0, 1.0])
    panels.append((sample(img, data, sag).T[::-1].T, f"S{three_d[0]} sagittal through point"))
    panels.append((sample(img, data, cor), f"S{three_d[0]} coronal through point (radiological)"))
    nr = int(np.ceil(len(panels) / 3))
    fig, ax = plt.subplots(nr, 3, figsize=(9.6, 3.4 * nr), squeeze=False)
    for a_ in ax.ravel():
        a_.axis("off")
    for a_, (im, t) in zip(ax.ravel(), panels):
        a_.imshow(win(im).T[::-1], cmap="gray", interpolation="nearest")
        a_.add_patch(plt.Circle((len(g) / 2, len(g) / 2), 6, fill=False, color="yellow", lw=0.8, alpha=0.8))
        a_.set_title(t, fontsize=8)
    fig.suptitle(f"{tag} in the 3D T1 series (0.5 mm display sampling, trilinear). Sagittal: anterior at left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / f"poi_{tag}_3d_t1.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
