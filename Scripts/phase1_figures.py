"""Phase 1 — technical QC figures (local only; excluded from Git).

Figures are for technical quality control and coverage review. They are not
diagnostic images and carry no interpretation.

Display conventions
* Orthogonal views use nibabel's closest-canonical reorientation, which only
  permutes/flips axes (no interpolation). Axial and coronal views are shown in
  radiological convention (patient Right on screen left); every panel is labelled.
* Native-plane montages show DICOM pixel data exactly as stored (scanner display
  orientation), in instance order.

Usage:  uv run python Scripts/phase1_figures.py   (after phase1_validate.py)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mriai import config as C, dicom_io, geometry as g  # noqa: E402

ROOT = C.ROOT
VAL = ROOT / "results" / "validation"
FIG = VAL / "figures"

# Reference palette (dataviz skill, light mode), categorical slots in fixed order.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CFG = C.load("phase1")  # dataset-specific, outside Git
ORIGINALS = CFG["original_series"]
OVERLAY_SERIES = CFG["coverage_overlay_series"]
BASE_SERIES = CFG["coverage_base_series"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 10, "figure.dpi": 110,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load_records() -> dict[int, dict]:
    recs = {}
    for p in (VAL / "series").glob("series_*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        recs[r["series_number"]] = r
    return recs


def window(arr: np.ndarray) -> tuple[float, float]:
    v = arr[arr > 0]
    if v.size == 0:
        return 0.0, 1.0
    return float(np.percentile(v, 0.5)), float(np.percentile(v, 99.5))


def label_panel(ax, left, right, top, bottom):
    kw = dict(color="#ffd400", fontsize=9, fontweight="bold", transform=ax.transAxes)
    ax.text(0.01, 0.5, left, ha="left", va="center", **kw)
    ax.text(0.99, 0.5, right, ha="right", va="center", **kw)
    ax.text(0.5, 0.99, top, ha="center", va="top", **kw)
    ax.text(0.5, 0.01, bottom, ha="center", va="bottom", **kw)


def canonical(img):
    c = nib.as_closest_canonical(img)
    return np.asarray(c.dataobj, dtype=np.float32), c.affine


def planes(data, aff, centre_idx):
    """Return [(title, 2D array for imshow, aspect, labels)] in radiological display."""
    vx = g.voxel_sizes(aff)
    x, y, z = centre_idx
    axial = data[::-1, :, z].T          # rows: A→ (origin lower), cols: R..L (radiological)
    coronal = data[::-1, y, :].T
    sagittal = data[x, ::-1, :].T       # cols: A..P (anterior on screen left)
    return [
        ("Axial", axial, vx[1] / vx[0], ("R", "L", "A", "P")),
        ("Coronal", coronal, vx[2] / vx[0], ("R", "L", "S", "I")),
        ("Sagittal", sagittal, vx[2] / vx[1], ("A", "P", "S", "I")),
    ]


def fig_orthogonal(sn: int, rec: dict):
    img = nib.load(ROOT / "NIfTI" / rec["nifti"]["file"])
    data, aff = canonical(img)
    lo, hi = window(data)
    centre = [s // 2 for s in data.shape]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0))
    for ax, (title, arr, aspect, lab) in zip(axes, planes(data, aff, centre)):
        ax.imshow(arr, cmap="gray", vmin=lo, vmax=hi, origin="lower", aspect=aspect, interpolation="nearest")
        ax.set_title(f"{title} (central plane)")
        ax.set_xticks([]), ax.set_yticks([])
        label_panel(ax, *lab)
    desc = rec["dicom_tags"]["SeriesDescription"]
    fig.suptitle(f"Series {sn} — {desc}\nTechnical QC view · native voxels, axis reordering only, no interpolation · "
                 f"window {lo:.0f}–{hi:.0f}", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / f"qc_series_{sn:02d}.png")
    plt.close(fig)


def fig_montage(sn: int, rec: dict, max_tiles: int = 20):
    ser = dicom_io.read_series(C.DICOM / rec["dicom_folder"])
    order = np.argsort(ser.instance_numbers())
    pick = order[np.linspace(0, len(order) - 1, min(max_tiles, len(order))).round().astype(int)]
    tiles = [dicom_io.read_pixels(ser.files[i]).astype(np.float32) for i in pick]
    lo, hi = window(np.stack(tiles))
    ncol = 5
    nrow = int(np.ceil(len(tiles) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.3 * nrow))
    inst = ser.instance_numbers()
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, t, i in zip(np.ravel(axes), tiles, pick):
        step = max(1, t.shape[0] // 256)
        ax.imshow(t[::step, ::step], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(f"instance {inst[i]}", fontsize=7, color=INK2)
    fig.suptitle(f"Series {sn} — native acquisition plane, {len(tiles)} of {len(order)} images "
                 f"(evenly sampled; scanner display orientation; stored values)", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / f"montage_series_{sn:02d}.png")
    plt.close(fig)


def fov_mask(base_aff, plane_idx_grid, other_aff, other_shape):
    w = g.apply_affine(base_aff, plane_idx_grid.reshape(-1, 3))
    idx = g.world_to_index(other_aff, w)
    inside = np.all((idx >= -0.5) & (idx <= np.array(other_shape) - 0.5), axis=1)
    return inside.reshape(plane_idx_grid.shape[:2])


def fig_coverage(recs: dict):
    base_img = nib.load(ROOT / "NIfTI" / recs[BASE_SERIES]["nifti"]["file"])
    data, aff = canonical(base_img)
    inv = np.linalg.inv(aff)
    lo, hi = window(data)
    others = {sn: nib.load(ROOT / "NIfTI" / recs[sn]["nifti"]["file"]) for sn in OVERLAY_SERIES}

    def centre_in_base(sn):
        r = recs[sn]["fov_ras_bounds_mm"]
        c = (np.array(r["min"]) + np.array(r["max"])) / 2
        return np.rint(g.apply_affine(inv, c[None])[0]).astype(int).clip(0, np.array(data.shape) - 1)

    mid = [s // 2 for s in data.shape]
    axis_of = {"sag": 0, "cor": 1, "ax": 2}
    panels = []
    for title, kind, ref in CFG["coverage_planes"]:  # ref = series whose FOV centre sets the plane, or None
        pos = mid[axis_of[kind]] if ref is None else centre_in_base(int(ref))[axis_of[kind]]
        panels.append((title, kind, int(pos)))
    fig, axes = plt.subplots(2, 2, figsize=(11, 10.5))
    for ax, (title, kind, pos) in zip(np.ravel(axes), panels):
        nx, ny, nz = data.shape
        if kind == "ax":
            ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
            grid = np.stack([ii, jj, np.full_like(ii, pos)], -1)
            img2d, aspect, lab = data[:, :, pos], 1.0, ("R", "L", "A", "P")
        elif kind == "cor":
            ii, kk = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
            grid = np.stack([ii, np.full_like(ii, pos), kk], -1)
            img2d, aspect, lab = data[:, pos, :], 1.0, ("R", "L", "S", "I")
        else:
            jj, kk = np.meshgrid(np.arange(ny), np.arange(nz), indexing="ij")
            grid = np.stack([np.full_like(jj, pos), jj, kk], -1)
            img2d, aspect, lab = data[pos, :, :], 1.0, ("P", "A", "S", "I")
        # radiological flip for ax/cor (first axis = R index); sagittal shown with anterior on right
        disp = img2d[::-1].T if kind in ("ax", "cor") else img2d.T
        ax.imshow(disp, cmap="gray", vmin=lo, vmax=hi, origin="lower", aspect=aspect, interpolation="nearest")
        handles = []
        for ci, sn in enumerate(OVERLAY_SERIES):
            o = others[sn]
            m = fov_mask(aff, grid.astype(float), o.get_sform(), o.shape).astype(float)
            m = m[::-1].T if kind in ("ax", "cor") else m.T
            col = SERIES_COLORS[ci]
            if m.any():
                ax.contour(m, levels=[0.5], colors=[col], linewidths=2.0, origin="lower")
            hidden = CFG.get("coverage_hidden_note", {}).get(str(sn))
            note = f" ({hidden})" if hidden else ""
            handles.append(plt.Line2D([], [], color=col, lw=2,
                                      label=f"{sn}: {recs[sn]['dicom_tags']['SeriesDescription']}"
                                            + note + ("" if m.any() else " (not in plane)")))
        ax.set_title(title)
        ax.set_xticks([]), ax.set_yticks([])
        label_panel(ax, *lab)
        ax.legend(handles=handles, loc="lower left", fontsize=6.5, frameon=True, framealpha=0.85)
    fig.suptitle(f"Field-of-view coverage of each series, drawn on series {BASE_SERIES} in shared scanner coordinates\n"
                 "Header geometry only — no registration; assumes no patient motion between series. "
                 "Coverage ≠ visibility of small structures.", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "coverage.png")
    plt.close(fig)


def fig_geometry(recs: dict):
    hl_sn = CFG["highlight_deviation_series"]
    labelled = {hl_sn, *CFG["spacing_plot_series"]}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for sn in sorted(recs):
        d = np.array(recs[sn]["voxelwise"]["per_slice_max_deviation_sform_mm"], dtype=float)
        x = np.linspace(0, 1, len(d))
        hl = sn == hl_sn
        ax.plot(x, d, color=SERIES_COLORS[0] if hl else "#b0b0b0", lw=2 if hl else 1.2, zorder=3 if hl else 2)
        if sn in labelled:
            ax.annotate(f"series {sn}", (x[0], d[0]), xytext=(4, 6), textcoords="offset points", fontsize=7,
                        color=INK if hl else INK2, va="bottom")
    ax.axhline(g.TOL_EXACT_MM, color=INK2, lw=1, ls="--")
    ax.text(1.0, g.TOL_EXACT_MM, " exact-match tolerance 0.01 mm", va="bottom", ha="right", fontsize=7, color=INK2)
    hl_vox = float(min(recs[hl_sn]["nifti"]["voxel_sizes_sform"]))
    sub_tol = g.TOL_ACCEPT_FRACTION_OF_VOXEL * hl_vox
    ax.axhline(sub_tol, color=INK2, lw=1, ls=":")
    ax.text(1.0, sub_tol, f" sub-voxel tolerance for series {hl_sn} (10% of {hl_vox:.2f} mm voxel)", va="bottom",
            ha="right", fontsize=7, color=INK2)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_ylim(0, 0.2)
    ax.set_xlabel("Position in slice stack (0 = first, 1 = last slice, spatial order)")
    ax.set_ylabel("Max DICOM→NIfTI deviation per slice (mm)")
    ax.set_title(f"DICOM-to-NIfTI spatial deviation per slice — series {hl_sn} highlighted, all others grey")
    ax.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "geometry_deviation.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, sn in zip(axes, CFG["spacing_plot_series"]):
        sp = np.array(recs[sn]["stack_geometry"]["spacing_per_slice_mm"])
        step = recs[sn]["dcm2niix_slice_model"]["sform_slice_step_mm"]
        ax.plot(np.arange(len(sp)), (sp - sp.mean()) * 1000, color=SERIES_COLORS[0], lw=1.2)
        ax.axhline((step - sp.mean()) * 1000, color=SERIES_COLORS[1], lw=2, ls="--")
        ax.text(len(sp) - 1, (step - sp.mean()) * 1000, "dcm2niix slice step", color=INK2, fontsize=7,
                ha="right", va="bottom")
        ax.axhline(0, color=BASE, lw=0.8)
        ax.set_title(f"Series {sn}: slice spacing minus mean")
        ax.set_xlabel("Slice gap index (spatial order)")
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_ylabel("Deviation (µm)")
    fig.tight_layout()
    fig.savefig(FIG / "slice_spacing.png")
    plt.close(fig)


def fig_resolution(recs: dict):
    sns = [sn for sn in ORIGINALS if sn in recs]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    y = np.arange(len(sns))
    ax = axes[0]
    disp = [recs[s]["resolution"]["displayed_voxel_spacing_mm"][0] for s in sns]
    afreq = [recs[s]["resolution"]["acquired_sampling_mm_freq"] for s in sns]
    aph = [recs[s]["resolution"]["acquired_sampling_mm_phase"] for s in sns]
    for vals, col, lab in ((disp, SERIES_COLORS[0], "Displayed pixel spacing"),
                           (afreq, SERIES_COLORS[1], "Acquired sampling, frequency"),
                           (aph, SERIES_COLORS[2], "Acquired sampling, phase")):
        ax.scatter(vals, y, s=60, color=col, label=lab, zorder=3, edgecolor="white", linewidth=1.5)
    for i in y:
        ax.plot([disp[i], max(afreq[i], aph[i])], [i, i], color=BASE, lw=1, zorder=1)
    ax.set_yticks(y, [f"{s}" for s in sns])
    ax.set_ylabel("Series")
    ax.set_xlabel("mm")
    ax.set_title("In-plane: displayed vs nominal acquired", pad=26)
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    ax.set_xlim(0, 1.2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax = axes[1]
    th = [recs[s]["resolution"]["slice_thickness_mm"] for s in sns]
    spc = [recs[s]["resolution"]["slice_spacing_mm"] for s in sns]
    ax.scatter(th, y, s=60, color=SERIES_COLORS[0], label="Slice thickness", zorder=3, edgecolor="white", linewidth=1.5)
    ax.scatter(spc, y, s=60, color=SERIES_COLORS[1], label="Slice spacing (centre-to-centre)", zorder=3,
               edgecolor="white", linewidth=1.5)
    for i in y:
        ax.plot([th[i], spc[i]], [i, i], color=BASE, lw=1, zorder=1)
    ax.set_yticks(y, [f"{s}" for s in sns])
    ax.set_xlabel("mm")
    ax.set_title("Through-plane: thickness vs spacing (gap = difference)", pad=26)
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.set_xlim(0, 5.6)
    ax.grid(axis="x", color=GRID, lw=0.6)
    fig.text(0.01, 0.01, "Where two markers coincide (e.g. frequency = phase sampling, or thickness = spacing) only the "
             "top marker is visible; exact values are in the resolution table.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "resolution.png")
    plt.close(fig)


def fig_histograms(recs: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, sn in zip(axes, CFG["histogram_series"]):
        d = np.asarray(nib.load(ROOT / "NIfTI" / recs[sn]["nifti"]["file"]).dataobj).ravel()
        d = d[d > np.percentile(d, 5)]
        ax.hist(d, bins=200, color=SERIES_COLORS[0], log=True)
        ax.set_title(f"Series {sn}: stored-intensity histogram (voxels above 5th percentile)")
        ax.set_xlabel("Stored value (arbitrary units, not calibrated)")
        ax.set_ylabel("Voxel count (log)")
        ax.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "histograms_t1.png")
    plt.close(fig)


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    recs = load_records()
    for sn, rec in sorted(recs.items()):
        print(f"figures for series {sn}", flush=True)
        fig_orthogonal(sn, rec)
        fig_montage(sn, rec)
    print("coverage / geometry / resolution / histograms", flush=True)
    fig_coverage(recs)
    fig_geometry(recs)
    fig_resolution(recs)
    fig_histograms(recs)
    print(f"Figures written to {FIG.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
