"""Phase 4: individual brain atlas in 3D Slicer (run INSIDE 3D Slicer; display only, nothing is saved).

Loads the series named in config/phase4.json (primary, secondary, consistency_only, flair_review roles) as background
volumes and the SynthSeg 2.0 robust + DK-parcellation label map of the primary series
(results/brain/synthseg/s{primary}/seg.nii.gz; same world coordinates as the original series) as a segmentation: one
individually selectable segment per structure (Data / Segmentations module: eye icons), FreeSurferColorLUT colours.
Requires results/brain/atlas/FreeSurferColorLUT.txt (download it yourself; see THIRD_PARTY.md) and
results/brain/results/reference_table.csv (phase4_reference_table.py).
Toolbar "Brain atlas":
  All | Cortex | Subcortical | Cerebellum+brainstem | Ventricles   structure groups
  Both | Left | Right                                              hemisphere filter (applied to the current group)
  Opaque | Transparent                                            3D opacity
  Bg S<n> ...                                                     background volume in the slice views
  3D + planes | Reference table                                   layouts
  Go to <label>                                                   jump all slice views to a point of interest
                                                                  (config "points_of_interest" and any
                                                                  results/brain/results/poi_*.json dossiers)
Set MRI_EXPLORER_ROOT if the script is not run from the repository's Scripts folder.
Flags for unattended verification: P4_SCREENS=1 (screenshots to results/brain/slicer/), P4_EXIT=1.
"""
import json
import os
from pathlib import Path

import ctk
import qt
import slicer

ROOT = Path(os.environ.get("MRI_EXPLORER_ROOT")
            or (Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()))
BH = ROOT / "results" / "brain"
CFG = json.loads((ROOT / "config" / "phase4.json").read_text(encoding="utf-8"))
PRIMARY = int(CFG["series"]["primary"])
SEG = BH / "synthseg" / f"s{PRIMARY}" / "seg.nii.gz"
LUT = BH / "atlas" / "FreeSurferColorLUT.txt"
CTBL = BH / "atlas" / "synthseg_atlas.ctbl"
TABLE = BH / "results" / "reference_table.csv"
OUT = BH / "slicer"


def series_names():
    """Series number -> display name, primary first."""
    s, fr = CFG["series"], CFG.get("flair_review") or {}
    out = {PRIMARY: f"S{PRIMARY} primary"}
    if s.get("secondary") is not None:
        out.setdefault(int(s["secondary"]), f"S{s['secondary']} secondary")
    for k in s.get("consistency_only") or []:
        out.setdefault(int(k), f"S{k}")
    for role in ("flair", "t2", "t1_3d"):
        if fr.get(role) is not None:
            out.setdefault(int(fr[role]), f"S{fr[role]} {role}")
    return out


def find_nifti(sn):
    for js in (ROOT / "NIfTI").rglob("*.json"):
        if json.loads(js.read_text(encoding="utf-8")).get("SeriesNumber") == sn:
            return js.with_name(js.name[: -len(".json")] + ".nii.gz")
    raise FileNotFoundError(f"no NIfTI with SeriesNumber {sn}")


def points_of_interest():
    pts = [(p["label"], p["ras"]) for p in CFG.get("points_of_interest") or []]
    for f in sorted((BH / "results").glob("poi_*.json")):
        pts.append((f.stem, json.loads(f.read_text())["ras_mm"]))
    return pts


SUBCORT = {10, 11, 12, 13, 17, 18, 26, 28, 49, 50, 51, 52, 53, 54, 58, 60}
CEREB_BS = {7, 8, 46, 47, 16}
VENTR = {4, 5, 14, 15, 43, 44, 24}
WM = {2, 41}
LEFT = {2, 4, 5, 7, 8, 10, 11, 12, 13, 17, 18, 26, 28}
RIGHT = {41, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60}
GROUPS = {"All": lambda L: L not in VENTR and L != 24, "Cortex": lambda L: L >= 1000,
          "Subcortical": lambda L: L in SUBCORT, "Cerebellum+brainstem": lambda L: L in CEREB_BS,
          "Ventricles": lambda L: L in VENTR - {24}}
STATE = {"group": "Subcortical", "side": "Both"}


def side_ok(L, side):
    if side == "Both":
        return True
    if side == "Left":
        return L in LEFT or 1000 <= L < 2000
    return L in RIGHT or L >= 2000


def write_ctbl(labels):
    """Colour table restricted to the labels present (names and colours from FreeSurferColorLUT)."""
    lut = {}
    for line in LUT.read_text().splitlines():
        p = line.split()
        if len(p) >= 6 and p[0].isdigit():
            lut[int(p[0])] = p[1:5]
    lines = ["0 background 0 0 0 0"]
    for L in sorted(labels):
        nm, r, g, b = lut[L]
        lines.append(f"{L} {nm} {r} {g} {b} 255")
    CTBL.write_text("\n".join(lines) + "\n")
    return {lut[L][0]: L for L in labels}


def load_segmentation():
    lab = slicer.util.loadLabelVolume(str(SEG), {"name": "atlas labels tmp", "show": False})
    import numpy as np
    labels = [int(v) for v in np.unique(slicer.util.arrayFromVolume(lab)) if v > 0]
    name2label = write_ctbl(labels)
    slicer.mrmlScene.RemoveNode(lab)
    color = slicer.util.loadColorTable(str(CTBL))
    lab = slicer.util.loadLabelVolume(str(SEG), {"name": "atlas labels", "colorNodeID": color.GetID(), "show": False})
    seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"SynthSeg S{PRIMARY} atlas")
    seg.CreateDefaultDisplayNodes()
    slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(lab, seg)
    slicer.mrmlScene.RemoveNode(lab)
    seg.CreateClosedSurfaceRepresentation()
    d = seg.GetDisplayNode()
    d.SetOpacity2DFill(0.35)
    d.SetOpacity2DOutline(0.9)
    d.SetOpacity3D(1.0)
    segm = seg.GetSegmentation()
    sid2label = {}
    for i in range(segm.GetNumberOfSegments()):
        s = segm.GetNthSegment(i)
        sid2label[segm.GetNthSegmentID(i)] = name2label.get(s.GetName(), -1)
    return seg, sid2label


def apply(seg, sid2label):
    d = seg.GetDisplayNode()
    f = GROUPS[STATE["group"]]
    for sid, L in sid2label.items():
        d.SetSegmentVisibility(sid, bool(f(L) and side_ok(L, STATE["side"])))


def set_opacity(seg, val):
    seg.GetDisplayNode().SetOpacity3D(val)


def set_background(vols, sn):
    lm = slicer.app.layoutManager()
    for name in lm.sliceViewNames():
        lm.sliceWidget(name).sliceLogic().GetSliceCompositeNode().SetBackgroundVolumeID(vols[sn].GetID())


def layout_3d_planes(vols):
    slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    slicer.app.processEvents()
    set_background(vols, PRIMARY)
    slicer.util.resetSliceViews()
    frame_3d()


def add_poi(label, ras):
    """Markup at a point of interest (scanner RAS = Slicer RAS for NIfTI input)."""
    m = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", label)
    m.AddControlPoint(ras[0], ras[1], ras[2], label)
    m.SetLocked(True)
    d = m.GetDisplayNode()
    d.SetSelectedColor(1.0, 0.85, 0.0)
    d.SetGlyphScale(2.5)
    d.SetTextScale(2.5)
    return m


def goto(ras):
    slicer.modules.markups.logic().JumpSlicesToLocation(ras[0], ras[1], ras[2], True)


def frame_3d(axis=None, zoom=2.3):
    """Hide the 3D bounding box, look from `axis` and zoom onto the (brain-sized) segmentation."""
    v3 = slicer.app.layoutManager().threeDWidget(0).threeDView()
    vn = v3.mrmlViewNode()
    vn.SetBoxVisible(False)
    vn.SetAxisLabelsVisible(False)
    if axis is not None:
        v3.lookFromAxis(axis)
    v3.resetFocalPoint()
    v3.resetCamera()
    v3.renderWindow().GetRenderers().GetFirstRenderer().GetActiveCamera().Zoom(zoom)
    v3.forceRender()


def layout_table(table):
    slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpTableView)
    slicer.app.processEvents()
    slicer.app.applicationLogic().GetSelectionNode().SetActiveTableID(table.GetID())
    slicer.app.applicationLogic().PropagateTableSelection()


def toolbar(vols, seg, sid2label, table, pois):
    mw = slicer.util.mainWindow()
    for tb in mw.findChildren(qt.QToolBar):
        if tb.windowTitle == "Brain atlas":
            mw.removeToolBar(tb)
    tb = qt.QToolBar("Brain atlas")
    tb.setObjectName("BrainAtlasPhase4Toolbar")

    def grp(g):
        STATE["group"] = g
        apply(seg, sid2label)

    def sd(s):
        STATE["side"] = s
        apply(seg, sid2label)
    acts = [(g, (lambda g=g: grp(g))) for g in GROUPS] + [None] + \
           [(s, (lambda s=s: sd(s))) for s in ("Both", "Left", "Right")] + [None] + \
           [("Opaque", lambda: set_opacity(seg, 1.0)), ("Transparent", lambda: set_opacity(seg, 0.35))] + [None] + \
           [(f"Bg S{sn}", (lambda sn=sn: set_background(vols, sn))) for sn in vols] + [None] + \
           [("3D + planes", lambda: layout_3d_planes(vols)), ("Reference table", lambda: layout_table(table))] + \
           ([None] if pois else []) + [(f"Go to {lb}", (lambda r=r: goto(r))) for lb, r in pois]
    for a in acts:
        if a is None:
            tb.addSeparator()
            continue
        act = tb.addAction(a[0])
        act.connect("triggered()", a[1])
    mw.addToolBarBreak()
    mw.addToolBar(tb)


def screenshot(path, view_axis=None):
    lm = slicer.app.layoutManager()
    if view_axis is not None:
        frame_3d(view_axis, 1.45 if STATE["group"] in ("Cortex", "All") else 2.3)
    for name in lm.sliceViewNames():
        lm.sliceWidget(name).sliceView().forceRender()
    lm.threeDWidget(0).threeDView().forceRender()
    slicer.app.processEvents()
    qt.QWidget.grab(lm.viewport()).save(str(path))


def main():
    slicer.mrmlScene.Clear(0)
    vols = {sn: slicer.util.loadVolume(str(find_nifti(sn)), {"name": nm, "show": False})
            for sn, nm in series_names().items()}
    seg, sid2label = load_segmentation()
    table = slicer.util.loadTable(str(TABLE))
    table.SetName("Brain atlas reference table")
    pois = points_of_interest()
    for lb, r in pois:
        add_poi(lb, r)
    toolbar(vols, seg, sid2label, table, pois)
    apply(seg, sid2label)
    layout_3d_planes(vols)
    if os.environ.get("P4_SCREENS") == "1":
        OUT.mkdir(parents=True, exist_ok=True)
        screenshot(OUT / "atlas_subcortical.png", ctk.ctkAxesWidget.Anterior)
        STATE["group"] = "Cortex"
        apply(seg, sid2label)
        screenshot(OUT / "atlas_cortex_left_lateral.png", ctk.ctkAxesWidget.Left)
        STATE["side"] = "Right"
        apply(seg, sid2label)
        screenshot(OUT / "atlas_cortex_right_medial.png", ctk.ctkAxesWidget.Left)
        STATE["side"] = "Both"
        apply(seg, sid2label)
        screenshot(OUT / "atlas_cortex_superior.png", ctk.ctkAxesWidget.Superior)
        STATE.update(group="Subcortical", side="Both")
        apply(seg, sid2label)
        segm = seg.GetSegmentation()
        (OUT / "atlas_segments.txt").write_text("\n".join(segm.GetNthSegment(i).GetName()
                                                          for i in range(segm.GetNumberOfSegments())), encoding="utf-8")
        layout_table(table)
        screenshot(OUT / "atlas_table.png")
        layout_3d_planes(vols)
        for n, (lb, r) in enumerate(pois, 1):
            goto(r)
            screenshot(OUT / f"atlas_poi_{n}.png")
        layout_3d_planes(vols)
    print("Phase 4 brain atlas ready: use the 'Brain atlas' toolbar; individual structures in the Segmentations module.")
    if os.environ.get("P4_EXIT") == "1":
        slicer.util.exit(0)


main()
