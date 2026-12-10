"""Phase 3: orbital measurements from the muscle segmentation (phase3_muscles.py) plus conventional segmentation of
optic nerve, orbital fat and orbital cavity, globe position, T2 signal ratio and distances from configured
points of interest.

All work in frame H (phase3_frame.py), 0.5 mm grid, left orbit mirrored so both sides use identical code.
Sources (config/phase3.json series roles): muscles = series.muscle (FS post-contrast 3D T1); optic nerve, fat,
cavity, globe, rims = series.t1 (3D T1, no FS); T2 signal = series.t2_coronal (coronal T2 FS, native voxels);
posterior cornea cross-check = series.t2_axial (axial T2). All search windows below are dataset-specific config
values (frame H, mm) that must be set and checked on the images being analysed; they are not anatomical constants.
Definitions (documented in the report):
- Analysed range: orbital apex (posterior end of orbital fat, phase3_globe.apex_y) to 5 mm behind the globe
  equator (muscle-series globe centre - 5 mm). Matched range for bilateral comparison: intersection of both sides.
- Cavity (per coronal slice): fill-holes(closing(orbital fat U muscles U optic nerve)), globe excluded, limited to
  5 mm outside the convex hull of muscles + optic nerve + globe (excludes fat continuous through the fissures).
- Muscle cone (per slice): convex hull of rectus-muscle labels (all labels except SO-only); intraconal fat = fat
  inside the hull; extraconal fat = cavity fat outside the hull.
- Thickness: minimum Feret width of the muscle section in planes perpendicular to the muscle centre line
  (primary) and in coronal planes (comparison with coronal literature values).
Outputs: results/orbit/results/ (JSON, CSV), results/orbit/work/ (masks).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath
from scipy import ndimage as nd
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_bilateral as b  # noqa: E402
import phase3_frame as F  # noqa: E402
import phase3_globe as G  # noqa: E402
import phase3_muscles as M  # noqa: E402
import phase3_register as Rg  # noqa: E402

S = F.STEP
RES = F.ROOT / "results" / "orbit" / "results"
ORIG = np.array([0.0, F.Y[0], F.Z[0]])           # (lat, y, z) of index (0,0,0) in side view
NAMES = M.NAMES
RECTI = {"SMG", "LR", "MR", "IR"}
ON_APEX_EXCL = 6.0      # mm anterior to the apex limit where optic nerve tracking starts
EXTRA_MM = 5.0          # max extraconal extent beyond the muscle/optic-nerve/globe hull (see fat_and_cavity)


def jy(y):
    return int(round((y - F.Y[0]) / S))


def yj(j):
    return F.Y[0] + j * S


def to_idx(p):
    return np.round((np.asarray(p, float) - ORIG) / S).astype(int)


def load_labels(side, f=0.5):
    sn = F.series("muscle")
    lab = np.load(F.WORK / "muscles" / f"lab_s{sn}_{side}_f{f}.npy")
    meta = json.loads((F.WORK / "muscles" / f"summary_s{sn}.json").read_text())[f"{side}_f0.5"]
    names = {i + 1: n for i, n in enumerate(NAMES)}
    for g, members in enumerate(meta["groups"]):
        names[10 + g] = "+".join(members)
    return lab, names, meta


def levels_t1(A):
    """Muscle-like (30th percentile) and fat (95th percentile) levels of the non-FS T1 in config tissue_level_box."""
    w = F.req("tissue_level_box")
    i0, i1 = int(w["lat"][0] / S), int(w["lat"][1] / S)
    box = A[i0:i1, jy(w["y"][0]):jy(w["y"][1]), int((w["z"][0] - F.Z[0]) / S):int((w["z"][1] - F.Z[0]) / S)]
    return float(np.percentile(box, 30)), float(np.percentile(box, 95)), 10.0  # muscle-ish, fat, bone/air


# --------------------------------------------------------------------------------------------------- optic nerve
def track_on(A, lab, y_post, y_ant, seed_y=None):
    """Optic nerve-sheath complex on the registered non-FS T1: per coronal slice, the dark (< half-maximum between muscle
    and fat level) component inside the convex hull of the muscle labels, excluding muscle (+0.5 mm), opened with a
    1 mm disk (detaches small vessels). Seed: component (3-30 mm2) nearest the hull centre at seed_y; tracked by
    overlap in both directions; stops when lost, at an area jump (> 1.5x + 2 mm2) or a centroid jump > 1.5 mm."""
    seed_y = F.req("optic_nerve_seed_y") if seed_y is None else seed_y
    musc, fat, _ = levels_t1(A)
    t = musc + 0.5 * (fat - musc)
    mus = nd.binary_dilation(lab > 0, iterations=1)
    on = np.zeros(A.shape, bool); log = {"threshold": round(t, 1)}

    def cands(j):
        m = (A[:, j, :] < t) & ~mus[:, j, :] & hull_mask(lab[:, j, :] > 0)
        return nd.label(nd.binary_opening(m, M.DISK))
    j0 = jy(seed_y)
    lb, n = cands(j0)
    ci, ck = nd.center_of_mass(hull_mask(lab[:, j0, :] > 0))
    best, bd = 0, 1e9
    for c in range(1, n + 1):
        if 3 <= (lb == c).sum() * S * S <= 30:
            cc = nd.center_of_mass(lb == c); d = np.hypot(cc[0] - ci, cc[1] - ck)
            if d < bd:
                best, bd = c, d
    if not best:
        return on, {"failed": "no seed"}
    seed = lb == best; on[:, j0, :] = seed
    for d, jend in ((-1, jy(y_post)), (+1, jy(y_ant))):
        prev = seed
        for j in range(j0 + d, jend + d, d):
            lb, n = cands(j)
            ov = np.bincount(lb[nd.binary_dilation(prev)].ravel(), minlength=n + 1); ov[0] = 0
            key = "end_" + ("post" if d < 0 else "ant")
            if ov.max() == 0:
                log[key] = f"lost at y'={yj(j):.1f}"; break
            cur = lb == ov.argmax()
            shift = np.linalg.norm(np.array(nd.center_of_mass(cur)) - np.array(nd.center_of_mass(prev))) * S
            if cur.sum() > 1.5 * prev.sum() + 8 or shift > 1.5:
                log[key] = f"jump at y'={yj(j):.1f}"; break
            on[:, j, :] = cur; prev = cur
    return on, log


# --------------------------------------------------------------------------------------------- fat and cavity
def fat_and_cavity(A, muscle_any, on, globe_c, globe_r, y0, y1):
    musc, fat, bone = levels_t1(A)
    t_fat = musc + 0.5 * (fat - musc)
    fatm = np.zeros(A.shape, bool); cav = np.zeros(A.shape, bool)
    jm = jy(F.req("fat_start_y"))   # mid-orbit coronal plane where fat tracking starts
    lat = np.arange(A.shape[0]) * S; zz = F.Z[0] + np.arange(A.shape[2]) * S
    LL, ZZ = np.meshgrid(lat, zz, indexing="ij")
    for d, jend in ((-1, jy(y0)), (+1, jy(y1))):
        prev = None
        for j in range(jm, jend + d, d):
            lab, n = nd.label((A[:, j, :] > t_fat) & M.roi2d(A.shape))
            if n == 0:
                break
            if prev is None:
                sizes = nd.sum(np.ones_like(lab), lab, range(1, n + 1)); cur = lab == (np.argmax(sizes) + 1)
            else:
                ov = np.bincount(lab[nd.binary_dilation(prev, iterations=2)].ravel(), minlength=n + 1); ov[0] = 0
                if ov.max() == 0:
                    break
                cur = np.isin(lab, np.nonzero(ov > 0.2 * ov.max())[0])
            prev = cur
            y = yj(j)
            gl = np.zeros_like(cur)
            dy = y - globe_c[1]
            if abs(dy) < globe_r:
                rr = np.sqrt(globe_r ** 2 - dy ** 2)
                gl = (LL - globe_c[0]) ** 2 + (ZZ - globe_c[2]) ** 2 <= rr ** 2
            soft = cur | muscle_any[:, j, :] | on[:, j, :]
            # extraconal limit: within 5 mm of the convex hull of muscles + optic nerve + globe section; removes fat
            # continuous through the inferior orbital fissure (infratemporal / temporal fat) - definitional choice
            core = hull_mask(muscle_any[:, j, :] | on[:, j, :] | gl)
            near = nd.distance_transform_edt(~core) * S <= EXTRA_MM
            c2 = nd.binary_fill_holes(nd.binary_closing((soft & near) | gl, M.DISK, iterations=2)) & ~gl & near
            cav[:, j, :] = c2
            fatm[:, j, :] = cur & c2 & ~muscle_any[:, j, :] & ~on[:, j, :]
    return fatm, cav, t_fat


def hull_mask(mask2d):
    pts = np.argwhere(mask2d)
    if len(pts) < 4:
        return np.zeros_like(mask2d)
    try:
        h = ConvexHull(pts)
    except Exception:
        return np.zeros_like(mask2d)
    poly = MPath(pts[h.vertices])
    gi, gk = np.mgrid[0:mask2d.shape[0], 0:mask2d.shape[1]]
    return poly.contains_points(np.c_[gi.ravel(), gk.ravel()], radius=0.5).reshape(mask2d.shape) | mask2d


# --------------------------------------------------------------------------------------------- shape measures
def feret(mask2d, step):
    pts = np.argwhere(mask2d) * step
    if len(pts) < 3:
        return np.nan, np.nan
    th = np.radians(np.arange(0, 180, 2))
    proj = pts @ np.c_[np.cos(th), np.sin(th)].T
    w = proj.max(0) - proj.min(0) + step
    return float(w.min()), float(w.max())


def perpendicular_profile(lab, code, step=1.0):
    """Sections perpendicular to the smoothed centre line of one label. Returns DataFrame (y', area, thickness,
    width, valid). A section is invalid if > 5 % of its pixels belong to another label (merged/adjacent)."""
    js = np.nonzero((lab == code).any(axis=(0, 2)))[0]
    if len(js) < 6:
        return pd.DataFrame()
    cent = np.array([nd.center_of_mass(lab[:, j, :] == code) for j in js]) * S
    ys = yj(js)
    pl = np.polyfit(ys, cent[:, 0], 2); pz = np.polyfit(ys, cent[:, 1] + F.Z[0], 2)
    rows = []
    for y in np.arange(ys.min() + 1, ys.max() - 0.99, step):
        c = np.array([np.polyval(pl, y), y, np.polyval(pz, y)])
        t = np.array([np.polyval(np.polyder(pl), y), 1.0, np.polyval(np.polyder(pz), y)]); t /= np.linalg.norm(t)
        a = np.array([0, 0, 1.0]) if abs(t[2]) < 0.9 else np.array([1.0, 0, 0])
        u = np.cross(a, t); u /= np.linalg.norm(u); v = np.cross(t, u)
        g = np.arange(-10, 10.001, 0.1)
        U, V = np.meshgrid(g, g, indexing="ij")
        P = c + U[..., None] * u + V[..., None] * v
        ijk = ((P - ORIG) / S).reshape(-1, 3).T
        sec = nd.map_coordinates((lab == code).astype(np.float32), ijk, order=1).reshape(U.shape) > 0.5
        oth = nd.map_coordinates(((lab > 0) & (lab != code)).astype(np.float32), ijk, order=1).reshape(U.shape) > 0.5
        lb, n = nd.label(sec)
        if n == 0:
            continue
        ctr = lb[len(g) // 2, len(g) // 2]
        if ctr == 0:
            sizes = nd.sum(np.ones_like(lb), lb, range(1, n + 1)); ctr = int(np.argmax(sizes)) + 1
        sec = lb == ctr
        thk, wid = feret(sec, 0.1)
        contact = (nd.binary_dilation(sec, iterations=3) & oth).sum() / max(sec.sum(), 1)
        rows.append({"y": round(float(y), 1), "area_mm2": round(float(sec.sum() * 0.01), 2), "thickness_mm": round(thk, 2),
                     "width_mm": round(wid, 2), "tilt_deg": round(float(np.degrees(np.arccos(abs(t[1])))), 1),
                     "valid": bool(contact < 0.05)})
    return pd.DataFrame(rows)


def coronal_profile(lab, code):
    rows = []
    for j in np.nonzero((lab == code).any(axis=(0, 2)))[0]:
        m = lab[:, j, :] == code
        lb, n = nd.label(m)
        sizes = nd.sum(np.ones_like(lb), lb, range(1, n + 1)); m = lb == (np.argmax(sizes) + 1)
        thk, wid = feret(m, S)
        rows.append({"y": round(float(yj(j)), 1), "area_mm2": round(float(m.sum() * S * S), 2),
                     "diam_min_mm": round(thk, 2), "diam_max_mm": round(wid, 2)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- landmarks
def rim_point(A, z):
    """Anterior-most point of the lateral orbital rim (zygomatic process) in the axial plane z: dark cortex
    surrounding the bright marrow core; returns (lat, y) of the anterior cortical surface (half-maximum)."""
    w = F.req("rim_search")   # {lat, y, marrow_threshold, min_lat, expected_lat_y}; intensity threshold is scanner-specific
    k = int(round((z - F.Z[0]) / S))
    sl = A[:, :, k]
    i0, i1 = int(w["lat"][0] / S), int(w["lat"][1] / S); j0, j1 = jy(w["y"][0]), jy(w["y"][1])
    box = sl[i0:i1, j0:j1]
    lab, n = nd.label(box > w["marrow_threshold"])
    # marrow core of the zygomatic process: small bright component lateral of min_lat, nearest to the expected
    # rim position; large components (orbital/lid fat) are excluded
    best_c, best_d = 0, 1e9
    for c in range(1, n + 1):
        pts = np.argwhere(lab == c)
        a = len(pts) * S * S
        cl, cy = (i0 + pts[:, 0].mean()) * S, yj(j0 + pts[:, 1].mean())
        if 0.5 <= a <= 20 and cl >= w["min_lat"]:
            dd = np.hypot(cl - w["expected_lat_y"][0], cy - w["expected_lat_y"][1])
            if dd < best_d:
                best_c, best_d = c, dd
    if not best_c:
        return None
    marrow = lab == best_c
    ii = np.nonzero(marrow.any(1))[0]
    best = None
    for i in ii:
        col = box[i]
        jm = np.nonzero(marrow[i])[0].max()
        seg = col[jm:]
        if len(seg) < 4:
            continue
        kmin = int(np.argmin(seg[:12])); dmin = seg[kmin]
        after = seg[kmin:]
        soft = np.percentile(after[:12], 75)
        half = dmin + 0.5 * (soft - dmin)
        up = np.nonzero(after > half)[0]
        if len(up) == 0:
            continue
        k1 = up[0]
        yy = yj(j0 + jm + kmin + k1 - 1) + S * (half - after[k1 - 1]) / max(after[k1] - after[k1 - 1], 1e-6)
        if best is None or yy > best[1]:
            best = ((i0 + i) * S, yy)
    return best


def posterior_cornea(A, c, kind):
    """Posterior corneal surface along y' near the globe axis: T1 (aqueous dark -> cornea grey, rising edge)
    or T2 (aqueous bright -> cornea dark, falling edge). Max over +-2 mm around the centre axis = apex."""
    best = -np.inf
    for dl in np.arange(-2, 2.01, 0.5):
        for dz in np.arange(-2, 2.01, 0.5):
            t = np.arange(6, 20, 0.1)
            P = np.c_[np.full_like(t, c[0] + dl), c[1] + t, np.full_like(t, c[2] + dz)]
            p = nd.map_coordinates(A, ((P - ORIG) / S).T, order=1)
            if kind == "T1":
                k = int(np.argmin(p[:int(8 / 0.1)])) ; mn = p[k]; mx = p[k:k + 40].max()
                half = mn + 0.5 * (mx - mn); up = np.nonzero(p[k:] > half)[0]
            else:
                k = int(np.argmax(p[:int(8 / 0.1)])); mx = p[k]; mn = p[k:k + 30].min()
                half = mn + 0.5 * (mx - mn); up = np.nonzero(p[k:] < half)[0]
            if len(up):
                best = max(best, c[1] + t[k + up[0]])
    return float(best)


# ------------------------------------------------------------------------------------------------- T2 signal
def temporalis_roi(At1):
    """Temporalis reference ROI (frame-H side view): voxels in config temporalis_box (lateral to the orbit, deep
    temporalis) whose registered non-FS T1 intensity lies within +-20 % of the box median soft-tissue level
    (excludes fat, marrow, bone, vessels), eroded by 1 mm, largest component."""
    w = F.req("temporalis_box")
    box = np.zeros(At1.shape, bool)
    box[int(w["lat"][0] / S):int(w["lat"][1] / S), jy(w["y"][0]):jy(w["y"][1]),
        int((w["z"][0] - F.Z[0]) / S):int((w["z"][1] - F.Z[0]) / S)] = True
    vals = At1[box]
    musc, fat, _ = levels_t1(At1)
    ref = np.median(vals[(vals > 0.5 * musc) & (vals < musc + 0.5 * (fat - musc))])
    m = box & (At1 > 0.8 * ref) & (At1 < 1.2 * ref)
    m = nd.binary_erosion(m, iterations=2)
    lb, n = nd.label(m)
    sizes = nd.sum(np.ones_like(lb), lb, range(1, n + 1))
    return lb == (np.argmax(sizes) + 1)


def s11_sir(labs, At1s):
    """Mean coronal-T2 signal in eroded (1 mm) label cores / median in the ipsilateral temporalis ROI, sampled at
    native T2 voxel centres (no resampling, no registration: check the alignment visually; in the development
    dataset the T2 -> muscle-series registration was implausible)."""
    data, aff = b.vol(F.series("t2_coronal"))
    R, o = F.frame()
    ii, jj, kk = np.meshgrid(*[np.arange(s) for s in data.shape], indexing="ij")
    W = (aff @ np.c_[ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)].T)[:3].T
    H = (W - o) @ R
    sel = (np.abs(H[:, 0]) < 62) & (H[:, 1] > 20) & (H[:, 1] < 70) & (H[:, 2] > -45) & (H[:, 2] < 15)
    H = H[sel]; val = data.ravel()[sel]
    out = {}
    for side, sg in (("R", 1), ("L", -1)):
        lab, names = labs[side]
        P = np.c_[sg * H[:, 0], H[:, 1], H[:, 2]]
        idx = to_idx(P)
        ok = (idx >= 0).all(1) & (idx < np.array(lab.shape)).all(1)

        def pick(mask):
            m = np.zeros(len(P), bool); m[ok] = mask[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
            return m
        tm = pick(temporalis_roi(At1s[side]))
        tval = val[tm]
        tref = float(np.median(tval))         # median: robust to vessel / fat partial-volume tail in the ROI
        res = {"temporalis": {"median": round(tref, 1), "mean": round(float(tval.mean()), 1),
                              "cv": round(float(tval.std() / tval.mean()), 3), "n_voxels": int(tval.size)}}

        def entry(m):
            return {"mean": round(float(val[m].mean()), 1), "sd": round(float(val[m].std()), 1), "n_voxels": int(m.sum()),
                    "SIR_temporalis": round(float(val[m].mean() / tref), 2)}
        for code, nm in names.items():
            core = nd.binary_erosion(lab == code, iterations=2)
            m = pick(core)
            if m.sum() >= 10:
                res[nm] = entry(m)
        m = pick(nd.binary_erosion(labs[side + "_fat"], iterations=2))
        res["orbital_fat"] = entry(m)
        m = pick(labs[side + "_on"])
        if m.sum() >= 10:
            res["optic_nerve"] = entry(m)
        out[side] = res
    return out


# -------------------------------------------------------------------------------------------------------- main
def main():
    RES.mkdir(parents=True, exist_ok=True)
    s_t1, s_mu = F.series("t1"), F.series("muscle")
    has_t2ax = (F.cfg().get("series") or {}).get("t2_axial") is not None
    has_t2cor = (F.cfg().get("series") or {}).get("t2_coronal") is not None
    vt1 = nd.gaussian_filter(F.resample(s_t1), 0.5 / S)
    v9 = F.resample(F.series("t2_axial")) if has_t2ax else None
    # non-FS T1 rigidly registered to the muscle series per orbit (phase3_register.py): used wherever T1 masks are
    # combined with the muscle labels; the unregistered T1 only for self-contained T1 landmarks
    vt1r = {s: nd.gaussian_filter(Rg.resample_registered(s_t1, s), 0.5 / S) for s in "RL"}
    out = {"definitions": __doc__}
    labs, masks, profiles = {}, {}, []
    gl_t1 = {s: G.fit(s_t1, s) for s in "RL"}
    gl_mu = {s: G.fit(s_mu, s) for s in "RL"}
    apex = {s: G.apex_y(s)[0] for s in "RL"}
    ant = {s: gl_mu[s]["centre_lat_y_z"][1] - M.ANT_OFFSET for s in "RL"}
    y_lo, y_hi = max(apex.values()), min(ant.values())
    out["ranges"] = {"apex_y": apex, "anterior_limit_y": {k: round(v, 1) for k, v in ant.items()},
                     "matched_range_y": [y_lo, round(y_hi, 1)]}
    out["globe"] = {"t1_series": gl_t1, "muscle_series": gl_mu}
    sideres = {}
    for side in "RL":
        lab, names, meta = load_labels(side)
        At1 = F.side_view(vt1r[side], side)
        muscle_any = lab > 0
        g10r = G.fit(s_t1, side, vol=Rg.resample_registered(s_t1, side))      # globe in muscle-series space
        gc = np.array(g10r["centre_lat_y_z"]); gr = g10r["radius_mm"]
        # posterior 6 mm of the orbit (annulus / apex): optic nerve not reliably separable at 1 mm -> excluded
        on, onlog = track_on(At1, lab, apex[side] + ON_APEX_EXCL, gc[1] - gr)
        fatm, cav, t_fat = fat_and_cavity(At1, muscle_any, on, gc, gr, apex[side], ant[side])
        intra = np.zeros_like(fatm); cone = np.zeros_like(fatm)
        recti_codes = [c for c, n in names.items() if set(n.split("+")) & RECTI]
        for j in range(jy(apex[side]), jy(ant[side]) + 1):
            h = hull_mask(np.isin(lab[:, j, :], recti_codes))
            cone[:, j, :] = h
            intra[:, j, :] = fatm[:, j, :] & h
        extra = fatm & ~cone
        labs[side] = (lab, names); labs[side + "_fat"] = fatm; labs[side + "_on"] = on
        masks[side] = {"on": on, "fat_intra": intra, "fat_extra": extra, "cavity": cav, "cone": cone}
        np.savez_compressed(F.WORK / f"orbit_masks_{side}.npz", on=on, fat_intra=intra, fat_extra=extra, cavity=cav)
        # per-slice profile
        for j in range(jy(apex[side]), jy(ant[side]) + 1):
            row = {"side": side, "y": round(yj(j), 1)}
            for c, n in names.items():
                row["area_" + n] = round(float((lab[:, j, :] == c).sum() * S * S), 2)
            row["muscle_total"] = round(float(muscle_any[:, j, :].sum() * S * S), 2)
            row["on"] = round(float(on[:, j, :].sum() * S * S), 2)
            row["fat_intra"] = round(float(intra[:, j, :].sum() * S * S), 2)
            row["fat_extra"] = round(float(extra[:, j, :].sum() * S * S), 2)
            row["cavity"] = round(float(cav[:, j, :].sum() * S * S), 2)
            row["muscle_fraction"] = round(row["muscle_total"] / row["cavity"], 3) if row["cavity"] > 0 else None
            # optic nerve clearance: minimum distance ON boundary -> nearest muscle voxel (in-plane)
            if on[:, j, :].any() and muscle_any[:, j, :].any():
                dm = nd.distance_transform_edt(~muscle_any[:, j, :]) * S
                row["on_clearance_mm"] = round(float(dm[on[:, j, :]].min()), 2)
            profiles.append(row)
        # volumes
        vol = {}
        for f in (0.4, 0.5, 0.6):
            lf, _, _ = load_labels(side, f)
            vol[f] = {n: round(float((lf == c).sum() * S ** 3), 1) for c, n in names.items()}
            vol[f]["TOTAL"] = round(float((lf > 0).sum() * S ** 3), 1)
            sl = slice(jy(y_lo), jy(y_hi) + 1)
            vol[f]["TOTAL_matched_range"] = round(float((lf[:, sl, :] > 0).sum() * S ** 3), 1)
        sideres[side] = {"volumes_mm3": vol, "names": names, "on_tracking": onlog, "fat_threshold": round(t_fat, 1),
                         "on_volume_mm3": round(float(on.sum() * S ** 3), 1),
                         "fat_intraconal_mm3": round(float(intra.sum() * S ** 3), 1),
                         "fat_extraconal_mm3": round(float(extra.sum() * S ** 3), 1),
                         "cavity_mm3": round(float(cav.sum() * S ** 3), 1)}
        # muscle shape profiles (individual labels only)
        shape = {}
        for c, n in names.items():
            if c >= 10:
                continue
            pp = perpendicular_profile(lab, c)
            cp = coronal_profile(lab, c)
            pp.to_csv(RES / f"perp_{side}_{n}.csv", index=False); cp.to_csv(RES / f"coronal_{side}_{n}.csv", index=False)
            d = {"y_range": [float(cp.y.min()), float(cp.y.max())] if len(cp) else None}
            if len(pp) and pp.valid.any():
                v = pp[pp.valid]
                k = v.thickness_mm.idxmax()
                d.update({"max_thickness_perp_mm": float(v.loc[k, "thickness_mm"]), "y_max_thickness": float(v.loc[k, "y"]),
                          "max_csa_perp_mm2": float(v.area_mm2.max()), "y_max_csa": float(v.loc[v.area_mm2.idxmax(), "y"]),
                          "n_valid_sections": int(pp.valid.sum()), "n_sections": int(len(pp)),
                          "mean_tilt_deg": float(v.tilt_deg.mean())})
            if len(cp):
                k = cp.diam_min_mm.idxmax()
                d.update({"max_coronal_short_diam_mm": float(cp.loc[k, "diam_min_mm"]), "y_max_coronal_diam": float(cp.loc[k, "y"])})
            shape[n] = d
        sideres[side]["shape"] = shape
    out["sides"] = sideres
    prof = pd.DataFrame(profiles); prof.to_csv(RES / "slice_profiles.csv", index=False)

    # ---------------------------------------------------------------- proptosis (T1 in frame H, axial)
    zc = float(np.mean([gl_t1[s]["centre_lat_y_z"][2] for s in "RL"]))
    rims = {}
    for side in "RL":
        rims[side] = [rim_point(F.side_view(vt1, side), z) for z in (zc - 1, zc, zc + 1)]
    rim = {s: (float(np.mean([r[0] for r in rims[s]])), float(np.mean([r[1] for r in rims[s]]))) for s in "RL"}
    # interzygomatic line in the axial plane (x' = +lat right, -lat left); distance = perpendicular, + = anterior
    pR = np.array([rim["R"][0], rim["R"][1]]); pL = np.array([-rim["L"][0], rim["L"][1]])
    dvec = (pR - pL) / np.linalg.norm(pR - pL); nvec = np.array([-dvec[1], dvec[0]])
    if nvec[1] < 0:
        nvec = -nvec

    def dist(xp, y):
        return float((np.array([xp, y]) - pL) @ nvec)
    prop = {"axial_level_z": round(zc, 1), "rim_points": {s: [round(rim[s][0], 2), round(rim[s][1], 2)] for s in "RL"},
            "rim_repeat_y": {s: [round(r[1], 2) for r in rims[s]] for s in "RL"}}
    for side, sg in (("R", 1), ("L", -1)):
        c = np.array(gl_t1[side]["centre_lat_y_z"]); r = gl_t1[side]["radius_mm"]
        pc_t1 = posterior_cornea(F.side_view(vt1, side), c, "T1")
        pc9 = posterior_cornea(F.side_view(v9, side), c, "T2") if has_t2ax else None
        prop[side] = {"posterior_cornea_t1_mm": round(dist(sg * c[0], pc_t1), 1),
                      "posterior_cornea_t2_mm": round(dist(sg * c[0], pc9), 1) if pc9 is not None else None,
                      "globe_centre_mm": round(dist(sg * c[0], c[1]), 1),
                      "posterior_globe_pole_mm": round(dist(sg * c[0], c[1] - r), 1),
                      "axial_length_proxy_mm": round(float(pc_t1 - (c[1] - r)), 1)}
    out["proptosis"] = prop

    # ---------------------------------------------------------------- crowding indices
    crowd = {}
    y_iz = float(np.mean([rim["R"][1], rim["L"][1]]))
    for side in "RL":
        lab, names = labs[side]
        cav = masks[side]["cavity"]
        d = {}
        for dmm in (12, 18, 24):
            y = y_iz - dmm
            j = jy(y)
            if cav[:, j, :].sum() == 0:
                continue
            d[f"area_CI_{dmm}mm"] = round(float((lab[:, j, :] > 0).sum() / cav[:, j, :].sum()), 3)
        ypp = gl_t1[side]["centre_lat_y_z"][1] - gl_t1[side]["radius_mm"]
        ymid = 0.5 * (apex[side] + ypp)
        j = jy(ymid)
        cv = cav[:, j, :]
        if cv.any():
            ci, ck = [int(round(x)) for x in nd.center_of_mass(cv)]
            row = cv[:, ck]; col = cv[ci, :]
            mrow = (lab[:, j, ck] > 0) & row; mcol = (lab[ci, j, :] > 0) & col
            d["barrett_type_level_y"] = round(ymid, 1)
            d["barrett_type_horizontal"] = round(float(mrow.sum() / row.sum()), 3)
            d["barrett_type_vertical"] = round(float(mcol.sum() / col.sum()), 3)
            d["area_fraction_at_barrett_level"] = round(float((lab[:, j, :] > 0).sum() / cv.sum()), 3)
        y5 = apex[side] + 0.2 * (ypp - apex[side])
        j = jy(y5)
        if cav[:, j, :].any():
            d["apex_fifth_level_y"] = round(y5, 1)
            d["area_fraction_apex_fifth"] = round(float((lab[:, j, :] > 0).sum() / cav[:, j, :].sum()), 3)
        crowd[side] = d
    out["crowding"] = crowd
    out["interzygomatic_y"] = round(y_iz, 2)

    # ---------------------------------------------------------------- T2 signal ratio
    out["t2_sir"] = s11_sir(labs, {k: F.side_view(vt1r[k], k) for k in "RL"}) if has_t2cor else None

    # ---------------------------------------------------------------- optic nerve morphology
    onres = {}
    for side in "RL":
        on = masks[side]["on"]; cav = masks[side]["cavity"]
        rows = []
        for j in np.nonzero(on.any(axis=(0, 2)))[0]:
            m = on[:, j, :]
            c = np.array(nd.center_of_mass(m)) * S
            cc = np.array(nd.center_of_mass(cav[:, j, :])) * S if cav[:, j, :].any() else c * np.nan
            rows.append([yj(j), m.sum() * S * S, c[0], c[1] + F.Z[0], cc[0], cc[1] + F.Z[0]])
        r = np.array(rows)
        if len(r) > 4:
            pts = np.c_[r[:, 2], r[:, 0], r[:, 3]]
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
            chord = np.linalg.norm(pts[-1] - pts[0])
            mid = (r[:, 0] > r[:, 0].min() + 3) & (r[:, 0] < r[:, 0].max() - 3)
            wy = F.req("optic_nerve_diameter_y")   # y' window (mm) for the nerve-sheath diameter
            cm = (r[:, 0] >= wy[0]) & (r[:, 0] <= wy[1])
            onres[side] = {"y_range": [float(r[:, 0].min()), float(r[:, 0].max())], "diameter_window_y": list(wy),
                           "equiv_diam_window_mm": round(float(2 * np.sqrt(r[cm, 1].mean() / np.pi)), 2),
                           "min_feret_diam_window_mm": round(float(np.mean([feret(on[:, j, :], S)[0] for j in
                                                                           range(jy(wy[0]), jy(wy[1]) + 1) if on[:, j, :].any()])), 2),
                           "mean_coronal_area_mid_mm2": round(float(r[mid, 1].mean()), 1),
                           "equiv_diam_mid_mm": round(float(2 * np.sqrt(r[mid, 1].mean() / np.pi)), 2),
                           "path_over_chord": round(float(seg / chord), 3),
                           "mean_offset_from_cavity_centre_lat_mm": round(float(np.nanmean(r[:, 2] - r[:, 4])), 1),
                           "mean_offset_from_cavity_centre_z_mm": round(float(np.nanmean(r[:, 3] - r[:, 5])), 1)}
            pd.DataFrame(r, columns=["y", "area", "lat", "z", "cav_lat", "cav_z"]).to_csv(RES / f"on_{side}.csv", index=False)
    out["optic_nerve"] = onres

    # ---------------------------------------------------------------- points of interest (optional, from config)
    # Distances from each configured point (centre, not boundary) to the nearest voxel of every label on its side.
    pois = {}
    for poi in F.cfg().get("points_of_interest") or []:
        f = F.to_frame(poi["ras"]); side = "R" if f[0] >= 0 else "L"
        p = np.array([abs(f[0]), f[1], f[2]])
        lab, names = labs[side]
        rel = {"side": side, "frame_lat_y_z": p.round(1).tolist()}
        pi = to_idx(p)
        for c, n in names.items():
            m = lab == c
            if m.any():
                pts = np.argwhere(m) * S + ORIG
                rel["dist_to_" + n] = round(float(np.linalg.norm(pts - p, axis=1).min()), 1)
        for k in ("on", "cavity"):
            pts = np.argwhere(masks[side][k]) * S + ORIG
            if len(pts):
                rel["dist_to_" + k] = round(float(np.linalg.norm(pts - p, axis=1).min()), 1)
        inside = bool((pi >= 0).all() and (pi < np.array(lab.shape)).all())
        rel["inside_cavity_mask"] = bool(masks[side]["cavity"][tuple(pi)]) if inside else False
        rel["inside_muscle_cone_hull"] = bool(masks[side]["cone"][tuple(pi)]) if inside else False
        cv = masks[side]["cavity"][:, jy(apex[side]) + 1, :]
        if cv.any():
            ap = np.array(nd.center_of_mass(cv)) * S
            rel["dist_to_apex_centre"] = round(float(np.linalg.norm(p - np.array([ap[0], apex[side], ap[1] + F.Z[0]]))), 1)
        rel["y_relative_to_apex_mm"] = round(float(p[1] - apex[side]), 1)
        pois[poi["label"]] = rel
    out["points_of_interest"] = pois

    # ---------------------------------------------------------------- cross-series QC (T1 inside muscle-series labels)
    qc = {}
    for side in "RL":
        lab, names = labs[side]
        At1 = F.side_view(vt1r[side], side)
        musc, fat, bone = levels_t1(At1)
        t = musc + 0.5 * (fat - musc)
        qc[side] = {n: round(float((At1[lab == c] < t).mean()), 3) for c, n in names.items() if (lab == c).sum() > 50}
    out["qc_t1_within_muscle_labels"] = qc
    (RES / "phase3_results.json").write_text(json.dumps(out, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item()), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "definitions"}, indent=1, default=str)[:9000])


if __name__ == "__main__":
    main()
