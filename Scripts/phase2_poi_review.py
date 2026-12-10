"""Phase 2: 3D Slicer scene for specialist review of one point of interest (run INSIDE 3D Slicer).

Loads original NIfTI volumes read-only, adds an orange open 8 mm box outline with a label (the structure inside stays
visible), and creates three layouts reachable from a toolbar ("POI review") without Python:
  View 1  Multiplanar overview: volume roles "t2hr" (top) and "t1post" (bottom), axial / coronal / sagittal, linked.
  View 2  Regional detail: axial and coronal of three volumes each, wider field of view.
  View 3  Bilateral comparison: each row shows the examined side and the OTHER side mirrored about the estimated
          midsagittal plane (reflection transform on a second, display-only instance of the same file; nothing is
          resampled or saved). Both columns share zoom, slice position and window/level.
Orientation letters (R/L/A/P/S/I) are drawn at the view edges; in mirrored views they state that the image is mirrored.

Config (dataset-specific, git-ignored): config/phase2.json -> "poi_review": label, ras (scanner RAS mm), volumes
(role -> {series, name}), mirrored_roles, fov_mm per view, midsagittal_planes per series (from phase2_symmetry.py).
The point itself must come from a manual review; nothing here detects or characterises a structure.
Flags for unattended verification: P2_SCREENS=1 (screenshots to results/trigeminal/slicer/), P2_EXIT=1.
"""

import json
import os
from pathlib import Path

import numpy as np
import qt
import slicer
import vtk

ROOT = Path(os.environ.get("MRI_EXPLORER_ROOT") or (Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()))
CFG = json.loads((ROOT / "config" / "phase2.json").read_text(encoding="utf-8"))["poi_review"]
OUT = ROOT / "results" / "trigeminal" / "slicer"
P = np.array(CFG["ras"], float)
IDS = {"view1": 701, "view2": 702, "view3": 703}
ROLES = CFG["volumes"]  # role -> {"series": n, "name": "display name"}; roles: t2hr, t1, t2cor, t1post
MIRRORED = CFG.get("mirrored_roles", ["t2hr", "t2cor", "t1post"])
ORANGE = (0.957, 0.447, 0.188)

# (view name, orientation, label, group, volume key, mirrored?)
VIEWS = {
    "view1": [[("POIv1_t2a", "Axial", "T2 hr ax", 1, "t2hr", False), ("POIv1_t2c", "Coronal", "T2 hr cor", 2, "t2hr", False),
               ("POIv1_t2s", "Sagittal", "T2 hr sag", 3, "t2hr", False)],
              [("POIv1_t1pa", "Axial", "T1 post ax", 1, "t1post", False), ("POIv1_t1pc", "Coronal", "T1 post cor", 2, "t1post", False),
               ("POIv1_t1ps", "Sagittal", "T1 post sag", 3, "t1post", False)]],
    "view2": [[("POIv2_t1a", "Axial", "T1 ax", 4, "t1", False), ("POIv2_t1pa", "Axial", "T1 post ax", 4, "t1post", False),
               ("POIv2_t2a", "Axial", "T2 hr ax", 4, "t2hr", False)],
              [("POIv2_t1c", "Coronal", "T1 cor", 5, "t1", False), ("POIv2_t1pc", "Coronal", "T1 post cor", 5, "t1post", False),
               ("POIv2_t2cc", "Coronal", "T2 cor", 5, "t2cor", False)]],
    "view3": [[("POIv3_t2a_S", "Axial", "T2 hr ax SIDE", 6, "t2hr", False), ("POIv3_t2a_M", "Axial", "T2 hr ax OTHER SIDE mirrored", 6, "t2hr", True)],
              [("POIv3_t2c_S", "Coronal", "T2 cor SIDE", 7, "t2cor", False), ("POIv3_t2c_M", "Coronal", "T2 cor OTHER SIDE mirrored", 7, "t2cor", True)],
              [("POIv3_t1pc_S", "Coronal", "T1 post cor SIDE", 8, "t1post", False), ("POIv3_t1pc_M", "Coronal", "T1 post cor OTHER SIDE mirrored", 8, "t1post", True)]],
}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def find_nifti(sn):
    for js in (ROOT / "NIfTI").glob("*.json"):
        if json.loads(js.read_text(encoding="utf-8")).get("SeriesNumber") == sn:
            return js.with_name(js.name[: -len(".json")] + ".nii.gz")
    raise FileNotFoundError(sn)


def window(node, region_mm=60):
    """Window/level from voxels within region_mm of the point (local contrast), 1st-99.5th percentile."""
    arr = slicer.util.arrayFromVolume(node)  # k, j, i
    m = vtk.vtkMatrix4x4(); node.GetRASToIJKMatrix(m)
    ijk = np.array(m.MultiplyPoint(list(P) + [1.0])[:3])
    sp = np.array(node.GetSpacing())
    r = np.ceil(region_mm / 2 / sp).astype(int)
    lo = np.maximum(np.round(ijk).astype(int) - r, 0)
    hi = np.minimum(np.round(ijk).astype(int) + r + 1, np.array(arr.shape[::-1]))
    sub = arr[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    v = sub[sub > 0]
    return (float(np.percentile(v, 1)), float(np.percentile(v, 99.5))) if v.size else (0.0, 1.0)


def reflection_transform(sn):
    pl = CFG["midsagittal_planes"][str(sn)]  # copy normal_ras / offset_mm from symmetry_sXX.json
    n = np.array(pl["normal_ras"], float); n /= np.linalg.norm(n)
    M = np.eye(4); M[:3, :3] -= 2 * np.outer(n, n); M[:3, 3] = 2 * pl["offset_mm"] * n
    t = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", f"Mirror about midsagittal plane (S{sn})")
    t.SetMatrixTransformToParent(slicer.util.vtkMatrixFromArray(M))
    return t


def load():
    vols, mirrored = {}, {}
    for role, spec in ROLES.items():
        sn = int(spec["series"])
        path = str(find_nifti(sn))
        node = slicer.util.loadVolume(path, {"name": spec["name"], "show": False})
        lo, hi = window(node)
        d = node.GetDisplayNode(); d.SetAutoWindowLevel(False); d.SetWindowLevelMinMax(lo, hi)
        vols[role] = node
        if role in MIRRORED:
            mnode = slicer.util.loadVolume(path, {"name": spec["name"] + " (other side mirrored, display only)", "show": False})
            mnode.SetAndObserveTransformNodeID(reflection_transform(sn).GetID())
            md = mnode.GetDisplayNode(); md.SetAutoWindowLevel(False); md.SetWindowLevelMinMax(lo, hi)  # identical W/L
            mirrored[role] = mnode
    return vols, mirrored


def marker():
    """Open 8 mm box outline around the point, labelled; nothing is drawn over the structure itself."""
    roi = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsROINode", CFG["label"])
    roi.SetCenter(list(P)); roi.SetSize(8.0, 8.0, 8.0); roi.SetLocked(True)
    rd = roi.GetDisplayNode()
    rd.SetSelectedColor(ORANGE); rd.SetColor(ORANGE); rd.SetActiveColor(ORANGE)
    rd.SetFillOpacity(0.0); rd.SetFillVisibility(False); rd.SetOutlineOpacity(1.0)
    rd.SetHandlesInteractive(False); rd.SetPropertiesLabelVisibility(True); rd.SetTextScale(2.5)
    rd.SetUseGlyphScale(True); rd.SetGlyphScale(0.0); rd.SetPointLabelsVisibility(False)  # no centre glyph over the structure
    rd.SetPropertiesLabelVisibility(False)
    # text-only label just outside the box (screen-right in axial/coronal = patient-left direction, -x)
    lab = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", CFG["label"] + " (label)")
    lab.AddControlPoint([P[0] - 5.0, P[1], P[2]], CFG["label"]); lab.SetLocked(True)
    ld = lab.GetDisplayNode()
    ld.SetSelectedColor(ORANGE); ld.SetColor(ORANGE); ld.SetActiveColor(ORANGE)
    ld.SetUseGlyphScale(True); ld.SetGlyphScale(0.0); ld.SetTextScale(2.5); ld.SetPropertiesLabelVisibility(False)
    ld.SetPointLabelsVisibility(True); ld.SetSliceProjection(False)  # label only in axial/coronal; sagittal shows the box only
    return roi


def layout_xml(rows):
    out = '<layout type="vertical" split="true">'
    for r, row in enumerate(rows):
        out += '<item><layout type="horizontal" split="true">'
        for c, (name, ori, label, group, *_rest) in enumerate(row):
            out += (f'<item><view class="vtkMRMLSliceNode" singletontag="{name}">'
                    f'<property name="orientation" action="default">{ori}</property>'
                    f'<property name="viewlabel" action="default">{label}</property>'
                    f'<property name="viewcolor" action="default">{COLORS[(r * 3 + c) % 6]}</property>'
                    f'<property name="viewgroup" action="default">{group}</property></view></item>')
        out += "</layout></item>"
    return out + "</layout>"


LETTERS = {0: ("L", "R"), 1: ("P", "A"), 2: ("I", "S")}  # (negative, positive) RAS directions


def orientation_text(slice_node, mirrored):
    m = slice_node.GetSliceToRAS()
    right = np.array([m.GetElement(i, 0) for i in range(3)]); up = np.array([m.GetElement(i, 1) for i in range(3)])

    def lab(v):
        a = int(np.argmax(np.abs(v)))
        return LETTERS[a][1] if v[a] > 0 else LETTERS[a][0]
    txt = {"right": lab(right), "left": lab(-right), "top": lab(up), "bottom": lab(-up)}
    if mirrored:  # image content is the left side reflected: lateral directions are swapped in meaning
        swap = {"R": "L", "L": "R"}
        txt = {k: swap.get(v, v) + "*" if v in swap else v for k, v in txt.items()}
    return txt


def annotate(name, mirrored):
    w = slicer.app.layoutManager().sliceWidget(name)
    t = orientation_text(w.mrmlSliceNode(), mirrored)
    ca = w.sliceView().cornerAnnotation()
    ca.SetText(6, t["left"]); ca.SetText(5, t["right"]); ca.SetText(7, t["top"]); ca.SetText(4, t["bottom"])
    ca.GetTextProperty().SetColor(1.0, 0.83, 0.0)
    if mirrored:
        ca.SetText(1, "Other side, mirrored about midsagittal plane (* = mirrored)")
    w.sliceView().scheduleRender()


def build(vols, mirrored):
    lm = slicer.app.layoutManager()
    ln = lm.layoutLogic().GetLayoutNode()
    for key, rows in VIEWS.items():
        xml = layout_xml(rows)
        (ln.SetLayoutDescription if ln.IsLayoutDescription(IDS[key]) else ln.AddLayoutDescription)(IDS[key], xml)
        ln.SetViewArrangement(IDS[key]); slicer.app.processEvents()
        for row in rows:
            for name, _o, _l, _g, sn, mir in row:
                w = lm.sliceWidget(name)
                comp = w.sliceLogic().GetSliceCompositeNode()
                comp.SetLinkedControl(False)
                comp.SetBackgroundVolumeID((mirrored if mir else vols)[sn].GetID())
                comp.SetForegroundVolumeID(None); comp.SetLabelVolumeID(None)
        for row in rows:
            for v in row:
                lm.sliceWidget(v[0]).sliceLogic().GetSliceCompositeNode().SetLinkedControl(True)


def show(key):
    lm = slicer.app.layoutManager()
    lm.setLayout(IDS[key]); slicer.app.processEvents()
    slicer.modules.markups.logic().JumpSlicesToLocation(*P, True)
    slicer.util.getNode("Crosshair").SetCrosshairRAS(list(P))
    fov = CFG["fov_mm"][key]
    for row in VIEWS[key]:
        for name, *_r, mir in row:
            node = lm.sliceWidget(name).mrmlSliceNode()
            dims = node.GetDimensions()
            node.SetFieldOfView(fov, fov * dims[1] / max(dims[0], 1), node.GetFieldOfView()[2])
    slicer.app.processEvents()
    for row in VIEWS[key]:
        for name, *_r, mir in row:
            annotate(name, mir)


def toggle_marker():
    on = not slicer.util.getNode(CFG["label"]).GetDisplayNode().GetVisibility()
    for name in (CFG["label"], CFG["label"] + " (label)"):
        slicer.util.getNode(name).GetDisplayNode().SetVisibility(on)


def toolbar():
    mw = slicer.util.mainWindow()
    for tb in mw.findChildren(qt.QToolBar):
        if tb.windowTitle == "POI review":
            mw.removeToolBar(tb)
    tb = qt.QToolBar("POI review"); tb.setObjectName("POIReviewToolbar")
    for text, fn in [("View 1: Multiplanar", lambda: show("view1")), ("View 2: Regional detail", lambda: show("view2")),
                     ("View 3: Left-right comparison", lambda: show("view3")), ("Re-centre on point", lambda: show(_current[0])),
                     ("Show/hide marker", toggle_marker)]:
        a = tb.addAction(text)
        a.connect("triggered()", fn)
    mw.addToolBarBreak(); mw.addToolBar(tb)
    return tb


_current = ["view1"]
_show = show


def show(key):  # noqa: F811  (records the current view for "Re-centre")
    _current[0] = key
    _show(key)


def screenshot(path):
    lm = slicer.app.layoutManager()
    for name in lm.sliceViewNames():
        lm.sliceWidget(name).sliceView().forceRender()
    slicer.app.processEvents()
    qt.QWidget.grab(lm.viewport()).save(str(path))


def main():
    slicer.mrmlScene.Clear(0)
    vols, mirrored = load()
    marker()
    ch = slicer.util.getNode("Crosshair")
    ch.SetCrosshairMode(slicer.vtkMRMLCrosshairNode.NoCrosshair)  # keep the centre clear; Shift+move still links views
    ch.SetCrosshairBehavior(slicer.vtkMRMLCrosshairNode.OffsetJumpSlice)
    build(vols, mirrored)
    toolbar()
    if os.environ.get("P2_SCREENS") == "1":
        for key in ("view1", "view2", "view3"):
            show(key); screenshot(OUT / f"poi_{key}.png")
        # numeric check: intensity at the point (right) and at the mirrored location
        res = []
        for role in MIRRORED:
            for node in (vols[role], mirrored[role]):
                tr = vtk.vtkGeneralTransform(); slicer.vtkMRMLTransformNode.GetTransformBetweenNodes(None, node.GetParentTransformNode(), tr)
                p = tr.TransformPoint(list(P))
                m = vtk.vtkMatrix4x4(); node.GetRASToIJKMatrix(m)
                ijk = np.round(m.MultiplyPoint(list(p) + [1.0])[:3]).astype(int)
                arr = slicer.util.arrayFromVolume(node)
                res.append(f"{node.GetName()}: sample point RAS {np.round(p, 1).tolist()} value {arr[ijk[2], ijk[1], ijk[0]]}")
        (OUT / "poi_verification.txt").write_text("\n".join(res), encoding="utf-8")
    show("view2")
    print("Point-of-interest review scene ready: use the 'POI review' toolbar.")
    if os.environ.get("P2_EXIT") == "1":
        slicer.util.exit(0)


main()
