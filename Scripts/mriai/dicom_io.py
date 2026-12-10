"""Read-only DICOM access with an identifier-free tag allowlist.

* Headers are read with pydicom (stop_before_pixels=True).
* Pixel data are decoded with SimpleITK/GDCM, which handles common compressed transfer
  syntaxes (e.g. JPEG Lossless) without an extra pydicom decoder plugin.
* Only allowlisted, non-identifying tags are ever copied into outputs. UIDs are
  replaced by short salted hashes so that equality can be reported without the UID.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

# Tags copied verbatim into outputs (none identify the patient, institution or device).
SERIES_TAGS = (
    "Modality", "SeriesNumber", "SeriesDescription", "ProtocolName", "ImageType",
    "MRAcquisitionType", "ScanningSequence", "SequenceVariant", "ScanOptions", "SequenceName",
    "RepetitionTime", "EchoTime", "InversionTime", "FlipAngle", "EchoTrainLength", "NumberOfAverages",
    "PixelBandwidth", "MagneticFieldStrength", "ReceiveCoilName", "PatientPosition",
    "Rows", "Columns", "PixelSpacing", "SliceThickness", "SpacingBetweenSlices",
    "AcquisitionMatrix", "PercentSampling", "PercentPhaseFieldOfView", "InPlanePhaseEncodingDirection",
    "BitsAllocated", "BitsStored", "HighBit", "PixelRepresentation", "RescaleSlope", "RescaleIntercept",
    "ContrastBolusAgent", "ContrastBolusRoute", "ContrastBolusVolume", "ContrastBolusStartTime",
    "AcquisitionTime", "SeriesTime", "ContentTime",
)


def _jsonable(v):
    if v is None:
        return None
    if isinstance(v, (pydicom.multival.MultiValue, list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (pydicom.valuerep.DSfloat, pydicom.valuerep.DSdecimal, float)):
        return float(v)
    if isinstance(v, (pydicom.valuerep.IS, int)):
        return int(v)
    return str(v)


def short_hash(value: str, salt: str = "mri_explorer") -> str:
    return hashlib.sha256((salt + str(value)).encode()).hexdigest()[:10]


@dataclass
class DicomSeries:
    folder: Path
    files: list[Path]
    headers: list = field(repr=False)
    sop_class: str
    transfer_syntax: str

    @property
    def first(self):
        return self.headers[0]

    @property
    def is_image(self) -> bool:
        return hasattr(self.first, "PixelSpacing") and hasattr(self.first, "ImagePositionPatient")

    def tag(self, name):
        return _jsonable(getattr(self.first, name, None))

    def series_tags(self) -> dict:
        return {t: self.tag(t) for t in SERIES_TAGS}

    def varying_tags(self) -> dict:
        """Allowlisted tags whose value differs between files of the series."""
        out = {}
        for t in SERIES_TAGS:
            vals = {repr(_jsonable(getattr(h, t, None))) for h in self.headers}
            if len(vals) > 1:
                out[t] = len(vals)
        return out

    def ipps(self) -> np.ndarray:
        return np.array([[float(x) for x in h.ImagePositionPatient] for h in self.headers])

    def iops(self) -> np.ndarray:
        return np.array([[float(x) for x in h.ImageOrientationPatient] for h in self.headers])

    def instance_numbers(self) -> np.ndarray:
        return np.array([int(getattr(h, "InstanceNumber", -1)) for h in self.headers])

    def uid_summary(self) -> dict:
        def hashes(tag):
            return sorted({short_hash(getattr(h, tag, "")) for h in self.headers})
        return {"SeriesInstanceUID_hash": hashes("SeriesInstanceUID"),
                "FrameOfReferenceUID_hash": hashes("FrameOfReferenceUID"),
                "StudyInstanceUID_hash": hashes("StudyInstanceUID")}


def read_series(folder: Path) -> DicomSeries:
    files = sorted(p for p in folder.iterdir() if p.is_file())
    headers = [pydicom.dcmread(p, stop_before_pixels=True) for p in files]
    first = headers[0]
    return DicomSeries(folder, files, headers, first.SOPClassUID.name, first.file_meta.TransferSyntaxUID.name)


def read_pixels(path: Path) -> np.ndarray:
    """Decode one single-frame DICOM image to a (rows, cols) array, as stored (no rescale needed when slope=1, intercept=0)."""
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected single-frame image, got {arr.shape}")
        arr = arr[0]
    return arr


def sr_document_title(ds) -> dict:
    """Non-content description of a Structured Report: document title and template only."""
    title = None
    seq = getattr(ds, "ConceptNameCodeSequence", None)
    if seq:
        title = str(getattr(seq[0], "CodeMeaning", None))
    tmpl = None
    tseq = getattr(ds, "ContentTemplateSequence", None)
    if tseq:
        tmpl = str(getattr(tseq[0], "TemplateIdentifier", None))
    return {"document_title": title, "template_identifier": tmpl,
            "completion_flag": str(getattr(ds, "CompletionFlag", None)),
            "verification_flag": str(getattr(ds, "VerificationFlag", None))}
