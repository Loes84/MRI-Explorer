"""Phase 4: figures for the structured exploratory FLAIR/T2 review (2D axial FLAIR and T2, with a 3D T1 for context).

Series roles from config/phase4.json "flair_review": flair (2D axial FLAIR), t2 (2D axial T2), t1_3d (isotropic 3D T1).
For every native FLAIR slice, the same plane is shown in:
  FLAIR (native slice) | T2 (sampled at the FLAIR slice plane) | 3D T1 (mean over a slab of the FLAIR slice thickness).
Sampling uses the scanner affines only (same session, no registration; alignment checked visually).
Display only; no intensities are modified on disk. Radiological display (patient right on image left).
Output: results/brain/figures/flair_review_p{n}.png (6 slices per page) and flair_review_slices.csv
Usage: uv run python Scripts/phase4_flair_review.py
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as nd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mriai import config as C  # noqa: E402

ROOT = C.ROOT
FIG = ROOT / "results" / "brain" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
STEP = 2  # display in-plane sub-sampling of the FLAIR (e.g. 0.46 mm -> 0.92 mm display pixels)


def roles():
    cfg = C.load("phase4")
    return tuple(int(C.require(cfg, f"flair_review.{r}")) for r in ("flair", "t2", "t1_3d"))


def load_three():
    imgs = [nib.load(str(C.find_nifti(s))) for s in roles()]
    return imgs, [np.asanyarray(i.dataobj).astype(np.float32) for i in imgs]


def slab_offsets(i5):
    """Offsets (mm) along the FLAIR slice normal covering its slice thickness in 1 mm steps."""
    th = float(i5.header.get_zooms()[2])
    n = max(1, int(round(th)))
    return [(-(n - 1) / 2 + m) for m in range(n)]


def sample(img, data, world):
    """Trilinear sample of `data` at world (RAS mm) points, shape (...,3)."""
    ijk = nib.affines.apply_affine(np.linalg.inv(img.affine), world.reshape(-1, 3)).T
    return nd.map_coordinates(data, ijk, order=1, mode="constant", cval=0).reshape(world.shape[:-1])


def win(a, lo=1, hi=99.5):
    v = a[a > 0]
    if v.size == 0:
        return a
    l, h = np.percentile(v, [lo, hi])
    return np.clip((a - l) / (h - l + 1e-9), 0, 1)


def main():
    (i5, i9, i10), (d5, d9, d10) = load_three()
    offs = slab_offsets(i5)
    nx, ny, nz = d5.shape
    ii, jj = np.meshgrid(np.arange(0, nx, STEP), np.arange(0, ny, STEP), indexing="ij")
    slab_dir = i5.affine[:3, 2] / np.linalg.norm(i5.affine[:3, 2])
    rows = []
    pages = [list(range(k, min(k + 6, nz))) for k in range(0, nz, 6)]
    for pn, ks in enumerate(pages, 1):
        fig, ax = plt.subplots(len(ks), 3, figsize=(10.5, 3.6 * len(ks)))
        ax = np.atleast_2d(ax)
        for r, k in enumerate(ks):
            vox = np.stack([ii, jj, np.full_like(ii, k)], -1).astype(float)
            world = nib.affines.apply_affine(i5.affine, vox.reshape(-1, 3)).reshape(vox.shape)
            a = d5[::STEP, ::STEP, k]
            b = sample(i9, d9, world)
            c = np.mean([sample(i10, d10, world + o * slab_dir) for o in offs], axis=0)
            z = float(world[..., 2].mean())
            rows.append(dict(flair_slice=k, centre_z_mm=round(z, 1), page=pn))
            for col, (im, t) in enumerate([(a, "FLAIR"), (b, "T2"), (c, f"3D T1 ({len(offs)} mm slab mean)")]):
                # LAS array: i increases to patient left -> show i on the x axis left-to-right = patient right at
                # image left (radiological). Anterior at top: flip j.
                ax[r, col].imshow(win(im).T[::-1], cmap="gray", interpolation="nearest")
                ax[r, col].set_title(f"{t} | slice {k} | z={z:.0f} mm", fontsize=8)
                ax[r, col].axis("off")
        fig.suptitle("Exploratory FLAIR/T2 review: matched planes (radiological display: patient right on image left)",
                     fontsize=9, y=0.999)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(FIG / f"flair_review_p{pn}.png", dpi=90)
        plt.close(fig)
        print("page", pn, ks)
    with open(FIG / "flair_review_slices.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)



def candidates(n_show=12, zthr=4.0, min_vox=3):
    """Attention aid, not a lesion detector: FLAIR voxels > median + zthr*MAD inside eroded cerebral WM
    (SynthSeg labels 2/41 of the FLAIR run, eroded 2 voxels), clusters >= min_vox on the 1 mm SynthSeg grid. The
    largest n_show clusters are shown as 40 mm crops on the native FLAIR slice with T2 and 3D T1 at the same plane.
    Requires the SynthSeg run on the FLAIR with --resample (results/brain/synthseg/s{flair}/resampled.nii.gz)."""
    sf = roles()[0]
    s = nib.load(str(ROOT / f"results/brain/synthseg/s{sf}/seg.nii.gz"))
    r = nib.load(str(ROOT / f"results/brain/synthseg/s{sf}/resampled.nii.gz"))
    seg = np.asanyarray(s.dataobj)
    im = np.asanyarray(r.dataobj).astype(np.float32)
    wme = nd.binary_erosion(np.isin(seg, [2, 41]), iterations=2)
    v = im[wme]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    lab, n = nd.label(wme & (im > med + zthr * mad))
    sizes = nd.sum(np.ones_like(lab), lab, range(1, n + 1))
    keep = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] >= min_vox][:n_show]
    (i5, i9, i10), (d5, d9, d10) = load_three()
    offs = slab_offsets(i5)
    slab_dir = i5.affine[:3, 2] / np.linalg.norm(i5.affine[:3, 2])
    half = int(round(20 / float(i5.header.get_zooms()[0])))
    spacing = float(np.linalg.norm(i5.affine[:3, 2]))
    fig, ax = plt.subplots(len(keep), 3, figsize=(7.5, 2.6 * len(keep)))
    rows = []
    for r_, L in enumerate(keep):
        c_vox = np.array(nd.center_of_mass(lab == L))
        c_w = nib.affines.apply_affine(s.affine, c_vox)
        c5 = nib.affines.apply_affine(np.linalg.inv(i5.affine), c_w)
        k = int(round(c5[2]))
        k = min(max(k, 0), d5.shape[2] - 1)
        i0, j0 = int(round(c5[0])), int(round(c5[1]))
        ii, jj = np.meshgrid(np.arange(i0 - half, i0 + half), np.arange(j0 - half, j0 + half), indexing="ij")
        vox = np.stack([ii, jj, np.full_like(ii, k)], -1).astype(float)
        world = nib.affines.apply_affine(i5.affine, vox.reshape(-1, 3)).reshape(vox.shape)
        a = sample(i5, d5, world)
        b = sample(i9, d9, world)
        c = np.mean([sample(i10, d10, world + o * slab_dir) for o in offs], axis=0)
        side = "R" if c_w[0] > 0 else "L"
        rows.append(dict(cand=r_ + 1, voxels_1mm=int(sizes[L - 1]), x_mm=round(c_w[0]), y_mm=round(c_w[1]),
                         z_mm=round(c_w[2]), side=side, flair_slice=k, dist_from_slice_centre_mm=round(abs(c5[2] - k) * spacing, 1)))
        for col, (img, t) in enumerate([(a, "FLAIR"), (b, "T2"), (c, "T1 slab")]):
            ax[r_, col].imshow(win(img).T[::-1], cmap="gray", interpolation="nearest")
            ax[r_, col].plot([half], [half], "+", color="yellow", ms=10, mew=0.8, alpha=0.6)
            ax[r_, col].set_title(f"#{r_ + 1} {t} | {side} x={c_w[0]:.0f} y={c_w[1]:.0f} z={c_w[2]:.0f}", fontsize=7)
            ax[r_, col].axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "flair_review_candidates.png", dpi=100)
    plt.close(fig)
    with open(FIG / "flair_review_candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(dict(wm_median=float(med), wm_mad=float(mad), clusters=int(n), shown=len(keep)))
    for r_ in rows:
        print(r_)


if __name__ == "__main__":
    main()
    candidates()
