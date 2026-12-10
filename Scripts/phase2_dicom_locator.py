"""Phase 2: for a scanner-coordinate point (RAS mm), report per DICOM series the image (InstanceNumber) whose slice
plane is nearest, the distance to that plane and the in-plane pixel (row, column). For specialist navigation in a
DICOM viewer. Reads geometry tags only (identifier-free)."""
import json
import sys
from pathlib import Path

import numpy as np
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mriai import config as C  # noqa: E402


def locate(ras, series_dirs):
    lps = np.array([-ras[0], -ras[1], ras[2]])
    out = {}
    for d in series_dirs:
        best = None
        for f in sorted(Path(d).iterdir()):
            try:
                ds = pydicom.dcmread(f, stop_before_pixels=True,
                                     specific_tags=["SeriesNumber", "InstanceNumber", "ImagePositionPatient",
                                                    "ImageOrientationPatient", "PixelSpacing"])
            except Exception:
                continue
            if "ImagePositionPatient" not in ds:
                continue
            ipp = np.array(ds.ImagePositionPatient, float); iop = np.array(ds.ImageOrientationPatient, float)
            r, c = iop[:3], iop[3:]; n = np.cross(r, c); n /= np.linalg.norm(n)
            dist = float((lps - ipp) @ n)
            if best is None or abs(dist) < abs(best["distance_mm"]):
                ps = [float(x) for x in ds.PixelSpacing]
                best = {"series": int(ds.SeriesNumber), "instance": int(ds.InstanceNumber), "distance_mm": round(dist, 2),
                        "row": int(round(float((lps - ipp) @ c) / ps[0])), "col": int(round(float((lps - ipp) @ r) / ps[1]))}
        if best:
            out[best["series"]] = best
    return out


if __name__ == "__main__":
    # usage: phase2_dicom_locator.py x,y,z [out.json]   (scanner RAS mm)
    ras = [float(x) for x in sys.argv[1].split(",")]
    dirs = C.dicom_series_dirs()
    res = locate(ras, dirs)
    print("RAS", ras, "-> DICOM LPS", [-ras[0], -ras[1], ras[2]])
    for sn in sorted(res):
        print(" ", res[sn])
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps({"ras": ras, "lps": [-ras[0], -ras[1], ras[2]], "series": res}, indent=1))
