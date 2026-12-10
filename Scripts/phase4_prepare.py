"""Phase 4: crop series (no resampling) to a brain-containing box so SynthSeg fits in available RAM.

Voxel values and voxel grid are unchanged; only the array is sub-indexed and the affine origin shifted accordingly.
Box (voxel indices of the original NIfTI, half-open): choose it yourself from the mid-sagittal image (vertex to below
the foramen magnum; frontal pole to occiput, with a margin) and check it visually before running SynthSeg.
Cropping is optional; skip it if SynthSeg fits in memory with the full volume.
Usage: uv run python Scripts/phase4_prepare.py <series> i0 i1 j0 j1 k0 k1
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_bilateral as b  # noqa: E402

OUT = b.ROOT / "results" / "brain" / "synthseg" / "input"


def crop(sn, box):
    im = nib.load(str(b.find_nifti(sn)))
    i0, i1, j0, j1, k0, k1 = box
    sub = np.asanyarray(im.dataobj)[i0:i1, j0:j1, k0:k1]
    aff = im.affine.copy(); aff[:3, 3] = (im.affine @ np.array([i0, j0, k0, 1.0]))[:3]
    out = nib.Nifti1Image(sub, aff, im.header); out.set_qform(aff, int(im.header["qform_code"])); out.set_sform(aff, int(im.header["sform_code"]))
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"s{sn:02d}_crop.nii.gz"
    nib.save(out, str(f))
    print(f, sub.shape, sub.dtype, "identical values:", bool(np.array_equal(sub, np.asanyarray(nib.load(str(f)).dataobj))))


if __name__ == "__main__":
    crop(int(sys.argv[1]), [int(x) for x in sys.argv[2:8]])
