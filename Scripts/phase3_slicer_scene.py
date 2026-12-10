"""Phase 3: interactive 3D Slicer scene for the orbital segmentation (run INSIDE 3D Slicer).

Loads the original NIfTI volumes of the configured series roles (muscle series, T1, optional coronal T2; taken from
results/orbit/segmentations/phase3_orbit_labels.json) for display only, and the phase-3 label map
(phase3_orbit_labels.nii.gz, frame-H grid in muscle-series space) as a segmentation with one separately selectable segment per structure and side (Data / Segmentations module: eye icons).
Colours: identical for left and right of the same structure (colour table phase3_orbit_labels.ctbl).
Toolbar "Orbit phase 3":
  Background <role>              switch the background volume in all slice views
  Muscles only / + fat           show only muscles and optic nerve, or also intraconal / extraconal fat
  Centre right / left orbit      jump all views to the configured orbit centre
  POI <label>                    jump to a configured point of interest (orange 8 mm box)
  Bilateral coronal              coronal views of both orbits side by side (true orientation, patient right at screen left)
Note: the other series are displayed in their own scanner geometry (not registered); contours were derived on the
muscle series, so small offsets on those backgrounds are expected (check the phase-3 registration QC). Nothing is saved.
Set MRI_EXPLORER_ROOT if the script is not run from the repository's Scripts folder.
Flags for unattended verification: P3_SCREENS=1 (screenshots to results/orbit/slicer/), P3_EXIT=1.
"""
import json
import os
from pathlib import Path

import ctk
import numpy as np
import qt
import slicer
import vtk

ROOT = Path(os.environ.get("MRI_EXPLORER_ROOT")
            or (Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()))
GO = ROOT / "results" / "orbit"
SEGDIR = GO / "segmentations"
META = json.loads((SEGDIR / "phase3_orbit_labels.json").read_text(encoding="utf-8"))
OUT = GO / "slicer"
ROLE_NAMES = {"muscle": "muscle series", "t1": "T1", "t2_coronal": "coronal T2"}
SERIES = {r: int(sn) for r, sn in (META.get("series") or {}).items() if r in ROLE_NAMES and sn is not None}
POIS = META.get("points_of_interest") or []
FAT = ("intraconal fat", "extraconal fat")
ORANGE = (1.0, 0.5, 0.0)
LAYOUT_BILAT = 731


def find_nifti(sn):
    for js in (ROOT / "NIfTI").glob("*.json"):
        if json.loads(js.read_text(encoding="utf-8")).get("SeriesNumber") == sn:
            return js.with_name(js.name[: -len(".json")] + ".nii.gz")
    raise FileNotFoundError(sn)


def window(node, centres, region_mm=70):
    arr = slicer.util.arrayFromVolume(node)
    m = vtk.vtkMatrix4x4(); node.GetRASToIJKMatrix(m)
    sp = np.array(node.GetSpacing()); vals = []
    for c in centres:
        ijk = np.round(m.MultiplyPoint(list(c) + [1.0])[:3]).astype(int)
        r = np.ceil(region_mm / 2 / sp).astype(int)
        lo = np.maximum(ijk - r, 0); hi = np.minimum(ijk + r + 1, np.array(arr.shape[::-1]))
        sub = arr[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
        vals.append(sub[sub > 0].ravel())
    v = np.concatenate(vals)
    return float(np.percentile(v, 1)), float(np.percentile(v, 99.5))


def load_volumes():
    centres = list(META["orbit_centres_ras"].values())
    vols = {}
    for role, sn in SERIES.items():
        node = slicer.util.loadVolume(str(find_nifti(sn)), {"name": f"S{sn} {ROLE_NAMES[role]}", "show": False})
        lo, hi = window(node, centres)
        d = node.GetDisplayNode(); d.SetAutoWindowLevel(False); d.SetWindowLevelMinMax(lo, hi)
        vols[role] = node
    return vols


def load_segmentation():
    color = slicer.util.loadColorTable(str(SEGDIR / "phase3_orbit_labels.ctbl"))
    lab = slicer.util.loadLabelVolume(str(SEGDIR / "phase3_orbit_labels.nii.gz"),
                                      {"name": "phase3 labels", "colorNodeID": color.GetID(), "show": False})
    seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "Orbit segmentation (phase 3)")
    seg.CreateDefaultDisplayNodes()
    slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(lab, seg)
    slicer.mrmlScene.RemoveNode(lab)
    segm = seg.GetSegmentation()
    for i in range(segm.GetNumberOfSegments()):
        s = segm.GetNthSegment(i)
        s.SetName(s.GetName().replace("_", " "))
    seg.CreateClosedSurfaceRepresentation()
    d = seg.GetDisplayNode()
    d.SetOpacity2DFill(0.0); d.SetOpacity2DOutline(1.0); d.SetSliceIntersectionThickness(2)
    d.SetOpacity3D(0.85)
    return seg


def set_fat(seg, visible):
    d = seg.GetDisplayNode(); segm = seg.GetSegmentation()
    for i in range(segm.GetNumberOfSegments()):
        sid = segm.GetNthSegmentID(i); nm = segm.GetNthSegment(i).GetName()
        if any(f in nm for f in FAT):
            d.SetSegmentVisibility(sid, visible)


def marker(name, p):
    roi = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsROINode", name)
    roi.SetCenter(p); roi.SetSize(8.0, 8.0, 8.0); roi.SetLocked(True)
    rd = roi.GetDisplayNode()
    for f in (rd.SetSelectedColor, rd.SetColor, rd.SetActiveColor):
        f(ORANGE)
    rd.SetFillOpacity(0.0); rd.SetFillVisibility(False); rd.SetHandlesInteractive(False)
    rd.SetUseGlyphScale(True); rd.SetGlyphScale(0.0); rd.SetPointLabelsVisibility(False); rd.SetPropertiesLabelVisibility(False)
    lab = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", f"{name} (label)")
    lab.AddControlPoint([p[0] - 5.0, p[1], p[2]], name); lab.SetLocked(True)
    ld = lab.GetDisplayNode()
    for f in (ld.SetSelectedColor, ld.SetColor, ld.SetActiveColor):
        f(ORANGE)
    ld.SetUseGlyphScale(True); ld.SetGlyphScale(0.0); ld.SetTextScale(2.5); ld.SetPropertiesLabelVisibility(False)
    ld.SetSliceProjection(False)


def set_background(vols, role):
    for name in slicer.app.layoutManager().sliceViewNames():
        comp = slicer.app.layoutManager().sliceWidget(name).sliceLogic().GetSliceCompositeNode()
        comp.SetBackgroundVolumeID(vols[role].GetID())


def centre(p, fov=70.0):
    lm = slicer.app.layoutManager()
    slicer.modules.markups.logic().JumpSlicesToLocation(*p, True)
    for name in lm.sliceViewNames():
        node = lm.sliceWidget(name).mrmlSliceNode()
        dims = node.GetDimensions()
        node.SetFieldOfView(fov, fov * dims[1] / max(dims[0], 1), node.GetFieldOfView()[2])
    slicer.app.processEvents()


def four_up(vols):
    slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    slicer.app.processEvents()
    set_background(vols, _bg[0])
    centre(META["orbit_centres_ras"]["R"])
    v3 = slicer.app.layoutManager().threeDWidget(0).threeDView()
    v3.lookFromAxis(ctk.ctkAxesWidget.Anterior); v3.resetFocalPoint()


def bilateral(vols):
    ln = slicer.app.layoutManager().layoutLogic().GetLayoutNode()
    xml = ('<layout type="vertical" split="true"><item><view class="vtkMRMLSliceNode" singletontag="Bilat_cor">'
           '<property name="orientation" action="default">Coronal</property>'
           '<property name="viewlabel" action="default">C</property>'
           '<property name="viewcolor" action="default">#f2a600</property></view></item>'
           '<item><layout type="horizontal" split="true">'
           '<item><view class="vtkMRMLSliceNode" singletontag="Bilat_ax"><property name="orientation" action="default">Axial</property>'
           '<property name="viewlabel" action="default">A</property><property name="viewcolor" action="default">#257de0</property></view></item>'
           '<item><view class="vtkMRMLViewNode" singletontag="1"><property name="viewlabel" action="default">1</property></view></item>'
           '</layout></item></layout>')
    (ln.SetLayoutDescription if ln.IsLayoutDescription(LAYOUT_BILAT) else ln.AddLayoutDescription)(LAYOUT_BILAT, xml)
    slicer.app.layoutManager().setLayout(LAYOUT_BILAT); slicer.app.processEvents()
    set_background(vols, _bg[0])
    c = np.mean([META["orbit_centres_ras"]["R"], META["orbit_centres_ras"]["L"]], axis=0)
    centre(c.tolist(), fov=110.0)


_bg = ["muscle"]


def toolbar(vols, seg):
    mw = slicer.util.mainWindow()
    for tb in mw.findChildren(qt.QToolBar):
        if tb.windowTitle == "Orbit phase 3":
            mw.removeToolBar(tb)
    tb = qt.QToolBar("Orbit phase 3"); tb.setObjectName("OrbitPhase3Toolbar")

    def bg(role):
        _bg[0] = role; set_background(vols, role)
    actions = [(f"Background {ROLE_NAMES[r]}", (lambda r=r: bg(r))) for r in vols]
    actions += [("Muscles only", lambda: set_fat(seg, False)), ("+ fat", lambda: set_fat(seg, True)),
                ("Four-up", lambda: four_up(vols)), ("Bilateral coronal", lambda: bilateral(vols)),
                ("Centre right orbit", lambda: centre(META["orbit_centres_ras"]["R"])),
                ("Centre left orbit", lambda: centre(META["orbit_centres_ras"]["L"]))]
    actions += [(f"POI {p['label']}", (lambda p=p: centre(p["ras"], fov=50.0))) for p in POIS]
    for text, fn in actions:
        a = tb.addAction(text); a.connect("triggered()", fn)
    mw.addToolBarBreak(); mw.addToolBar(tb)


def screenshot(path):
    lm = slicer.app.layoutManager()
    for name in lm.sliceViewNames():
        lm.sliceWidget(name).sliceView().forceRender()
    slicer.app.processEvents()
    qt.QWidget.grab(lm.viewport()).save(str(path))


def main():
    slicer.mrmlScene.Clear(0)
    vols = load_volumes()
    seg = load_segmentation()
    set_fat(seg, False)
    for p in POIS:
        marker(p["label"], p["ras"])
    slicer.util.getNode("Crosshair").SetCrosshairMode(slicer.vtkMRMLCrosshairNode.NoCrosshair)
    toolbar(vols, seg)
    if os.environ.get("P3_SCREENS") == "1":
        OUT.mkdir(parents=True, exist_ok=True)
        bilateral(vols); screenshot(OUT / "scene_bilateral.png")
        four_up(vols); screenshot(OUT / "scene_fourup.png")
        segm = seg.GetSegmentation()
        (OUT / "scene_segments.txt").write_text("\n".join(segm.GetNthSegment(i).GetName()
                                                          for i in range(segm.GetNumberOfSegments())), encoding="utf-8")
    bilateral(vols)
    print("Phase 3 orbit scene ready: use the 'Orbit phase 3' toolbar; segments in the Data or Segmentations module.")
    if os.environ.get("P3_EXIT") == "1":
        slicer.util.exit(0)


main()
