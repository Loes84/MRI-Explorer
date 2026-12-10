"""Phase 4: overview images of the primary 3D T1 series for the exploratory structural review.

Planes are sampled from the native volume in scanner RAS (trilinear, 1 mm; display only), positioned relative to the
centre of mass of the SynthSeg label mask of the primary series:
  axial (12 levels, centre -55 to +66 mm), coronal (8 levels, centre +6 to -29 mm: temporal lobes / hippocampi),
  sagittal (centre and +-8, +-25 mm). Levels are approximate and depend on head position and brain size.
Radiological display for axial/coronal (patient right on image left). Nothing written to source folders.
Output: results/brain/figures/overview_{axial,coronal,sagittal}.png
Usage: uv run python Scripts/phase4_structural_overview.py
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
from mriai import config as C  # noqa: E402

ROOT = C.ROOT
FIG = ROOT / "results" / "brain" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
PRIMARY = int(C.require(C.load("phase4"), "series.primary"))
img = nib.load(str(C.find_nifti(PRIMARY)))
data = np.asanyarray(img.dataobj).astype(np.float32)
lo, hi = np.percentile(data[data > 0], [1, 99.5])
seg = nib.load(str(ROOT / f"results/brain/synthseg/s{PRIMARY}/seg.nii.gz"))
centre = nib.affines.apply_affine(seg.affine, np.array(nd.center_of_mass(np.asanyarray(seg.dataobj) > 0)))


def plane(origin, u, v, half=(90, 110)):
    a, b = np.arange(-half[0], half[0] + 1.0), np.arange(-half[1], half[1] + 1.0)
    A, B = np.meshgrid(a, b, indexing="ij")
    w = origin + A[..., None] * u + B[..., None] * v
    ijk = nib.affines.apply_affine(np.linalg.inv(img.affine), w.reshape(-1, 3)).T
    s = nd.map_coordinates(data, ijk, order=1, cval=0).reshape(A.shape)
    return np.clip((s - lo) / (hi - lo), 0, 1)


def sheet(name, origins, u, v, half, titles, ncol=4):
    nrow = int(np.ceil(len(origins) / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.6 * nrow * half[1] / half[0]))
    for a_, o, t in zip(ax.ravel(), origins, titles):
        a_.imshow(plane(o, u, v, half).T[::-1], cmap="gray", interpolation="bilinear")
        a_.set_title(t, fontsize=8)
    for a_ in ax.ravel():
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / f"overview_{name}.png", dpi=100)
    plt.close(fig)


R, A, S = np.eye(3)
zs = np.arange(-55, 67, 11)
sheet("axial", [np.array([centre[0], centre[1], centre[2] + z]) for z in zs], -R, A, (80, 100),
      [f"axial {z:+d} mm from centre" for z in zs])
ys = np.arange(6, -30, -5)
sheet("coronal", [np.array([centre[0], centre[1] + y, centre[2]]) for y in ys], -R, S, (80, 80),
      [f"coronal {y:+d} mm from centre" for y in ys])
xs = [-25, -8, 0, 8, 25]
sheet("sagittal", [np.array([centre[0] + x, centre[1], centre[2]]) for x in xs], -A, S, (100, 85),
      [f"sagittal x = {x:+d} mm from centre ({'R' if x > 0 else 'L' if x < 0 else 'mid'})" for x in xs], ncol=5)
print("centre", np.round(centre, 1))
