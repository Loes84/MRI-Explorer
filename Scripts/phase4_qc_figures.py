"""Phase 4: visual QC of SynthSeg segmentations (overlays in three planes) and coverage checks.

The segmentation grid (SynthSeg output) is used as the display grid; the ORIGINAL series is sampled at each
segmentation voxel centre (trilinear, display only). Colours: FreeSurferColorLUT.txt, which you download yourself
from the official FreeSurfer distribution into results/brain/atlas/ (FreeSurfer licence; not redistributed here).
Usage: uv run python Scripts/phase4_qc_figures.py [series ...]   (default: all series in config/phase4.json)
Outputs: results/brain/figures/qc_s{sn}_{plane}.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as nd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_bilateral as b  # noqa: E402

BH = b.ROOT / "results" / "brain"
FIG = BH / "figures"


def lut():
    out = {}
    lut = BH / "atlas" / "FreeSurferColorLUT.txt"
    if not lut.exists():
        raise SystemExit(f"Missing {lut}: download FreeSurferColorLUT.txt from the official FreeSurfer distribution "
                         "(see THIRD_PARTY.md).")
    for line in lut.read_text().splitlines():
        p = line.split()
        if len(p) >= 5 and p[0].isdigit():
            out[int(p[0])] = (p[1], np.array([int(p[2]), int(p[3]), int(p[4])]) / 255.0)
    return out


def load(sn):
    seg_im = nib.load(str(BH / "synthseg" / f"s{sn}" / "seg.nii.gz"))
    seg = np.asanyarray(seg_im.dataobj).astype(int)
    src = nib.load(str(b.find_nifti(sn)))
    data = np.asanyarray(src.dataobj).astype(np.float32)
    ii, jj, kk = np.meshgrid(*[np.arange(s) for s in seg.shape], indexing="ij")
    M = np.linalg.inv(src.affine) @ seg_im.affine
    ijk = (M @ np.c_[ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)].T)[:3]
    img = nd.map_coordinates(data, ijk, order=1, cval=0).reshape(seg.shape)
    return seg, img, seg_im.affine


def rgb_overlay(seg2d, L):
    out = np.zeros(seg2d.shape + (4,))
    for v in np.unique(seg2d):
        if v == 0 or v not in L:
            continue
        out[seg2d == v, :3] = L[v][1]; out[seg2d == v, 3] = 0.45
    return out


def figure(sn, title):
    L = lut()
    seg, img, aff = load(sn)
    codes = nib.aff2axcodes(aff)
    # reorient display to RAS-like indexing for consistent plotting
    ornt = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt(codes), nib.orientations.axcodes2ornt(("R", "A", "S")))
    seg = nib.orientations.apply_orientation(seg, ornt); img = nib.orientations.apply_orientation(img, ornt)
    brain = (seg > 0) & (seg != 24)
    ext = [np.nonzero(brain.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
    hi = np.percentile(img[brain], 99.5)
    for plane, ax in (("axial", 2), ("coronal", 1), ("sagittal", 0)):
        pos = np.linspace(ext[ax].min() + 0.15 * np.ptp(ext[ax]), ext[ax].max() - 0.12 * np.ptp(ext[ax]), 4).astype(int)
        fig, axs = plt.subplots(2, 4, figsize=(18, 9.2))
        for c, p in enumerate(pos):
            sl = [slice(None)] * 3; sl[ax] = p
            im2, sg2 = img[tuple(sl)].T, seg[tuple(sl)].T
            for r in range(2):
                a = axs[r, c]
                a.imshow(im2, origin="lower", cmap="gray", vmin=0, vmax=hi)
                if r == 1:
                    a.imshow(rgb_overlay(sg2, L), origin="lower")
                a.set_xticks([]); a.set_yticks([])
                if plane != "sagittal":
                    a.invert_xaxis()           # radiological convention: patient right on image left
            axs[0, c].set_title(f"{plane} slice {p}", fontsize=9)
        fig.suptitle(f"{title}: {plane} (top: original image sampled on the segmentation grid; bottom: SynthSeg overlay)"
                     + ("; patient right at image left" if plane != "sagittal" else "; anterior at right"), fontsize=10)
        fig.tight_layout(); FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / f"qc_s{sn}_{plane}.png", dpi=80); plt.close(fig)


if __name__ == "__main__":
    from mriai import config as C
    cfg = C.load("phase4")
    roles = {int(C.require(cfg, "series.primary")): "primary", int(C.require(cfg, "series.secondary")): "secondary"}
    roles.update({int(s): "consistency only" for s in (cfg["series"].get("consistency_only") or [])})
    for sn in [int(x) for x in sys.argv[1:]] or list(roles):
        figure(sn, f"Series {sn} ({roles.get(sn, 'other')})"); print("done", sn)
