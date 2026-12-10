"""Phase 2, step B: reusable 3D Slicer scene for guided anatomical exploration (run INSIDE 3D Slicer).

Loads the original NIfTI volumes read-only (no copies, no resampling, no registration), sets window/level,
creates three layouts and enables Shift+mouse crosshair navigation. The script itself is the scene: Slicer does
not store custom layout definitions in a saved .mrml, so a saved scene file would reopen with empty views.

Open with launchers/open_slicer_scene.bat phase2_slicer_scene  (or: Slicer --python-script <repo>/Scripts/phase2_slicer_scene.py).
Set MRI_EXPLORER_ROOT if the data live outside the repository.

Environment flags (unattended verification only): P2_SCREENS=1 (screenshot of each layout to
results/trigeminal/slicer/), P2_EXIT=1 (quit Slicer afterwards).
Dataset-specific settings: config/phase2.json (git-ignored).

Layouts (menu View > Layout, or the helper functions below from the Python console):
  601 trigeminalLayout()  rows: high-res T2 slab / post-contrast T1; columns: axial, coronal, sagittal.
                          Views rotated to the acquisition planes of the T2 slab.
  602 orbitLayout()       top: coronal T1 pre / T1 post / coronal T2 FS (native planes); bottom: axial.
  603 mirrorLayout()      parasagittal right vs mirrored left (T2 slab and T1 post); left follows right.
                          mirrorTo(mm) moves the right views mm lateral of the midline point;
                          setMidlineFromCrosshair() redefines the midline point.
"""

import json
import os
from pathlib import Path

import numpy as np
import qt
import slicer
import vtk

ROOT = Path(os.environ.get("MRI_EXPLORER_ROOT") or (Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()))
CFG = json.loads((ROOT / "config" / "phase2.json").read_text(encoding="utf-8"))["scene"]
OUT = ROOT / "results" / "trigeminal" / "slicer"
IDS = {"trigeminal": 601, "orbit": 602, "mirror": 603}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def find_nifti(series_number):
    for js in (ROOT / "NIfTI").glob("*.json"):
        if json.loads(js.read_text(encoding="utf-8")).get("SeriesNumber") == series_number:
            return js.with_name(js.name[: -len(".json")] + ".nii.gz")
    raise FileNotFoundError(series_number)


def load_volumes():
    vols = {}
    for role, spec in CFG["volumes"].items():
        node = slicer.util.loadVolume(str(find_nifti(spec["series"])), {"name": spec["name"], "show": False})
        arr = slicer.util.arrayFromVolume(node)
        v = arr[arr > 0]
        lo, hi = np.percentile(v, [0.5, 99.5]) if v.size else (0, 1)
        disp = node.GetDisplayNode()
        disp.SetAutoWindowLevel(False)
        disp.SetWindowLevelMinMax(float(lo), float(hi))
        disp.SetInterpolate(True)  # display interpolation only; stored voxels unchanged
        vols[role] = node
    return vols


def view_xml(name, orientation, label, group, color):
    return (f'<item><view class="vtkMRMLSliceNode" singletontag="{name}">'
            f'<property name="orientation" action="default">{orientation}</property>'
            f'<property name="viewlabel" action="default">{label}</property>'
            f'<property name="viewcolor" action="default">{color}</property>'
            f'<property name="viewgroup" action="default">{group}</property></view></item>')


def grid_xml(rows):
    """rows: list of lists of (name, orientation, label, group)."""
    out = '<layout type="vertical" split="true">'
    for r, row in enumerate(rows):
        out += '<item><layout type="horizontal" split="true">'
        out += "".join(view_xml(*v, COLORS[(r * 3 + c) % len(COLORS)]) for c, v in enumerate(row))
        out += "</layout></item>"
    return out + "</layout>"


# view name -> (volume role, plane-reference role or None for RAS planes)
VIEWS = {
    "trigeminal": [[("P2_T2_ax", "Axial", "T2a", 1, "t2hr", "t2hr"), ("P2_T2_cor", "Coronal", "T2c", 2, "t2hr", "t2hr"),
                    ("P2_T2_sag", "Sagittal", "T2s", 3, "t2hr", "t2hr")],
                   [("P2_T1p_ax", "Axial", "T1+a", 1, "t1post", "t2hr"), ("P2_T1p_cor", "Coronal", "T1+c", 2, "t1post", "t2hr"),
                    ("P2_T1p_sag", "Sagittal", "T1+s", 3, "t1post", "t2hr")]],
    "orbit": [[("P2_O_T1_cor", "Coronal", "T1c", 4, "t1", "t2cor"), ("P2_O_T1p_cor", "Coronal", "T1+c", 4, "t1post", "t2cor"),
               ("P2_O_T2_cor", "Coronal", "T2FSc", 4, "t2cor", "t2cor")],
              [("P2_O_T1_ax", "Axial", "T1a", 5, "t1", "t1"), ("P2_O_T1p_ax", "Axial", "T1+a", 5, "t1post", "t1"),
               ("P2_O_T2_ax", "Axial", "T2a", 5, "t2hr", "t1")]],
    "mirror": [[("P2_M_T2_R", "Sagittal", "T2 R", 6, "t2hr", "t2hr"), ("P2_M_T2_L", "Sagittal", "T2 L(mirror)", 7, "t2hr", "t2hr")],
               [("P2_M_T1p_R", "Sagittal", "T1+ R", 6, "t1post", "t2hr"), ("P2_M_T1p_L", "Sagittal", "T1+ L(mirror)", 7, "t1post", "t2hr")]],
}


def build_layouts(vols):
    lm = slicer.app.layoutManager()
    layout_node = lm.layoutLogic().GetLayoutNode()
    for key, rows in VIEWS.items():
        xml = grid_xml([[v[:4] for v in row] for row in rows])
        if layout_node.IsLayoutDescription(IDS[key]):
            layout_node.SetLayoutDescription(IDS[key], xml)
        else:
            layout_node.AddLayoutDescription(IDS[key], xml)
        layout_node.SetViewArrangement(IDS[key])
        slicer.app.processEvents()
        for row in rows:
            for name, _o, _l, _g, vol_role, plane_role in row:
                w = lm.sliceWidget(name)
                comp = w.sliceLogic().GetSliceCompositeNode()
                comp.SetLinkedControl(False)
                comp.SetBackgroundVolumeID(vols[vol_role].GetID())
                comp.SetForegroundVolumeID(None)
                comp.SetLabelVolumeID(None)
                if plane_role:
                    w.mrmlSliceNode().RotateToVolumePlane(vols[plane_role])
                w.sliceLogic().FitSliceToAll()
        for row in rows:  # link views of the same orientation (same view group) only after assignment
            for v in row:
                lm.sliceWidget(v[0]).sliceLogic().GetSliceCompositeNode().SetLinkedControl(True)


def setup_crosshair():
    ch = slicer.util.getNode("Crosshair")
    ch.SetCrosshairMode(slicer.vtkMRMLCrosshairNode.ShowSmallBasic)
    ch.SetCrosshairBehavior(slicer.vtkMRMLCrosshairNode.OffsetJumpSlice)


_MIRROR = {"x0": np.array(CFG["midline_point_ras"], float), "tag": None}


def _mirror_update(caller=None, event=None):
    lm = slicer.app.layoutManager()
    pairs = [("P2_M_T2_R", "P2_M_T2_L"), ("P2_M_T1p_R", "P2_M_T1p_L")]
    for r, l in pairs:
        wr, wl = lm.sliceWidget(r), lm.sliceWidget(l)
        if wr is None or wl is None:
            return
        n = np.array([wr.mrmlSliceNode().GetSliceToRAS().GetElement(i, 2) for i in range(3)])
        m = float(n @ _MIRROR["x0"])  # offset of the (approximate) midline plane along the slice normal
        target = 2 * m - wr.sliceLogic().GetSliceOffset()
        if abs(wl.sliceLogic().GetSliceOffset() - target) > 1e-3:
            wl.sliceLogic().SetSliceOffset(target)


def setMidlineFromCrosshair():
    """Use the current crosshair position (Shift+mouse) as the midline point for the mirror layout."""
    p = [0.0, 0.0, 0.0]
    slicer.util.getNode("Crosshair").GetCursorPositionRAS(p)
    _MIRROR["x0"] = np.array(p)
    _mirror_update()
    print("Mirror midline point set to RAS", [round(c, 1) for c in p])


def setup_mirror():
    node = slicer.app.layoutManager().sliceWidget("P2_M_T2_R").mrmlSliceNode()
    _MIRROR["tag"] = node.AddObserver(vtk.vtkCommand.ModifiedEvent, _mirror_update)
    node1 = slicer.app.layoutManager().sliceWidget("P2_M_T1p_R").mrmlSliceNode()
    node1.AddObserver(vtk.vtkCommand.ModifiedEvent, _mirror_update)


def jump(ras):
    ras = [float(c) for c in ras]
    slicer.modules.markups.logic().JumpSlicesToLocation(*ras, True)
    slicer.util.getNode("Crosshair").SetCrosshairRAS(ras)


def mirrorTo(lateral_mm):
    """Mirror layout: put the RIGHT-side views `lateral_mm` to the right of the midline point; left views follow."""
    lm = slicer.app.layoutManager()
    p = _MIRROR["x0"] + np.array([float(lateral_mm), 0.0, 0.0])  # RAS: +x = patient right
    for name in ("P2_M_T2_R", "P2_M_T1p_R"):
        w = lm.sliceWidget(name)
        if w is None:
            return
        n = np.array([w.mrmlSliceNode().GetSliceToRAS().GetElement(i, 2) for i in range(3)])
        w.sliceLogic().SetSliceOffset(float(n @ p))
    _mirror_update()


def trigeminalLayout():
    show("trigeminal")


def orbitLayout():
    show("orbit")


def mirrorLayout():
    show("mirror")


def set_fov(key, fov_mm):
    """Same in-plane field of view (mm) in every view of a layout, centred on the current crosshair point."""
    lm = slicer.app.layoutManager()
    for row in VIEWS[key]:
        for v in row:
            node = lm.sliceWidget(v[0]).mrmlSliceNode()
            dims = node.GetDimensions()
            node.SetFieldOfView(fov_mm, fov_mm * dims[1] / max(dims[0], 1), node.GetFieldOfView()[2])


def show(key):
    """Switch to a layout, centre all views on the start point and apply the configured field of view."""
    slicer.app.layoutManager().setLayout(IDS[key])
    slicer.app.processEvents()
    jump(CFG["start_point_ras"])
    set_fov(key, CFG["fov_mm"][key])
    if key == "mirror":
        mirrorTo(CFG["mirror_start_lateral_mm"])
    slicer.app.processEvents()


def screenshot(path):
    lm = slicer.app.layoutManager()
    for name in lm.sliceViewNames():
        lm.sliceWidget(name).sliceView().forceRender()
    slicer.app.processEvents()
    qt.QWidget.grab(slicer.app.layoutManager().viewport()).save(str(path))


def main():
    slicer.mrmlScene.Clear(0)
    vols = load_volumes()
    build_layouts(vols)
    setup_crosshair()
    setup_mirror()
    jump(CFG["start_point_ras"])
    OUT.mkdir(parents=True, exist_ok=True)
    if os.environ.get("P2_SCREENS") == "1":
        for key in ("trigeminal", "orbit", "mirror"):
            show(key)
            screenshot(OUT / f"screen_{key}.png")
    trigeminalLayout()
    print("Phase 2 scene ready. Layout functions: trigeminalLayout(), orbitLayout(), mirrorLayout(); "
          "setMidlineFromCrosshair(). Shift+mouse moves all views to the same point.")
    if os.environ.get("P2_EXIT") == "1":
        slicer.util.exit(0)


main()
