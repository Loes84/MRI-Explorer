"""Phase 3: semi-automatic extraocular muscle segmentation by coronal slice tracking (conventional method, no model).

Image: one series (config series.muscle; designed for fat-suppressed post-contrast 3D T1: enhancing muscle bright,
suppressed fat dark),
resampled into the head frame H (phase3_frame.py, 0.5 mm grid, trilinear) and smoothed (Gaussian sigma 0.5 mm).
The left orbit is mirrored (x' -> -x'), so both sides are processed with identical code and parameters.

1. Seeds: one point per muscle and side on a mid-orbit coronal slice (config/phase3.json muscles.<name>.seed.R/L,
   frame-H [y', lat, z']; set by the user on the images - this step is manual).
2. Pass 1: side threshold T = fat + f * (core - fat), core = median of the seeds' 3x3x3 maxima, fat = median of the
   orbit region below the 30th percentile... (see levels()). Tracking (below) gives preliminary masks.
3. Pass 2 (local half-maximum): per muscle, core_m = 90th percentile inside its pass-1 mask, fat_m = median of a
   1.5-3 mm shell outside all pass-1 masks; T_m = fat_m + f * (core_m - fat_m). Voxel-wise threshold map = T of
   the nearest muscle. Tracking is repeated on the map.
4. Tracking: from the seed slice anteriorly and posteriorly in 0.5 mm steps; in each slice the 2D connected
   components of (image > threshold) overlapping the previous slice's mask are followed. A component reached by
   two or more muscles is a MERGED group (e.g. {MR, IR}): from there on it is followed as one entity and not
   split. A track stops when nothing overlaps, when the area jumps > JUMP x previous (leak into an adjacent bright
   structure, e.g. choroid/globe wall anteriorly or cavernous sinus posteriorly), or at the y' limits.
Result: label volume per side and f. Codes: 1..5 single muscles (order of config), 10+g merged group g.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3_frame as F  # noqa: E402
import phase3_globe as G  # noqa: E402

CFG = F.cfg()
NAMES = list(F.req("muscles"))
JUMP = 1.8
# tracking window in frame H (mm), dataset-specific: config tracking_limits {y, z, lat}
Y_LIM = tuple(F.req("tracking_limits.y"))
Z_LIM = tuple(F.req("tracking_limits.z"))
LAT_LIM = tuple(F.req("tracking_limits.lat"))
S = F.STEP
I0 = int(round(-F.X[0] / S))          # index of x' = 0


side_view = F.side_view


def from_side(a, side, shape):
    out = np.zeros(shape, a.dtype)
    if side == "R":
        out[I0:] = a
    else:
        out[I0::-1] = a
    return out


def idx(lat, y, z):
    return int(round(lat / S)), int(round((y - F.Y[0]) / S)), int(round((z - F.Z[0]) / S))


def roi2d(shape):
    r = np.zeros(shape[0:1] + shape[2:3], bool)
    i0, _, k0 = idx(LAT_LIM[0], 0, Z_LIM[0]); i1, _, k1 = idx(LAT_LIM[1], 0, Z_LIM[1])
    r[i0:i1, k0:k1] = True
    return r


DISK = np.array([[0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 1, 1, 1, 0]], bool)  # r = 1 mm
MAX_CONSTRAINED = 0          # a sudden area jump ends the track (no constrained continuation)


def slice_labels(A, thr, j, roi):
    """2D components of the thresholded slice, defined on 1 mm-opened cores (thin bridges do not connect
    structures); rim voxels within 1 mm of a core are added to that core, other voxels stay unlabelled."""
    t = thr if np.isscalar(thr) else thr[:, j, :]
    full = (A[:, j, :] > t) & roi
    core = nd.binary_opening(full, DISK)
    lab, n = nd.label(core)
    if n:
        d, ind = nd.distance_transform_edt(~core, return_indices=True)
        rim = full & ~core & (d <= 2)
        lab[rim] = lab[ind[0][rim], ind[1][rim]]
    return lab, n, full


def track_all(A, thr, seeds, y_max, y_min=None):
    """Simultaneous slice tracking of all muscles. thr: scalar or array like A. Returns label volume, merged
    groups, per-muscle log (stop reasons, constrained slices)."""
    roi = roi2d(A.shape)
    lab3 = np.zeros(A.shape, np.int16)
    groups = []
    log = {m: {"constrained_y": []} for m in seeds}
    j_lim = {+1: idx(0, min(Y_LIM[1], y_max), 0)[1], -1: idx(0, max(Y_LIM[0], y_min or Y_LIM[0]), 0)[1]}
    start = {}
    for m, (y, la, z) in seeds.items():
        i, j, k = idx(la, y, z)
        start.setdefault(j, []).append((m, i, k))
    for direction in (+1, -1):
        active = {}                   # entity (frozenset of names) -> previous mask
        ncon = {}
        rng = range(min(start), j_lim[+1] + 1) if direction == +1 else range(max(start), j_lim[-1] - 1, -1)
        for j in rng:
            yv = F.Y[0] + j * S
            lab, n, full = slice_labels(A, thr, j, roi)
            for (m, i, k) in start.get(j, []):
                if any(m in e for e in active):
                    continue
                c = lab[i, k]
                if c == 0 and n:
                    d, ind = nd.distance_transform_edt(lab == 0, return_indices=True)
                    if d[i, k] * S <= 2.0:
                        c = lab[ind[0][i, k], ind[1][i, k]]
                if c:
                    active[frozenset([m])] = lab == c
                    ncon[frozenset([m])] = 0
                    log[m]["seed_area_mm2"] = round(float((lab == c).sum() * S * S), 1)
            if not active:
                continue
            claims = {}
            for e, prev in list(active.items()):
                ov = np.bincount(lab[nd.binary_dilation(prev)].ravel(), minlength=n + 1); ov[0] = 0
                if ov.max() == 0:
                    # thin section removed by the opening: fall back to the unopened mask, limited to the
                    # previous section dilated by 1 mm (flagged as constrained)
                    fb = full & nd.binary_dilation(prev, DISK)
                    fl, fn = nd.label(fb)
                    if fn and (fl[nd.binary_dilation(prev)] > 0).any():
                        keep = np.isin(fl, np.unique(fl[nd.binary_dilation(prev)])[1:])
                        n += 1; lab[keep & (lab == 0)] = n
                        ov = np.bincount(lab[nd.binary_dilation(prev)].ravel(), minlength=n + 1); ov[0] = 0
                if ov.max() == 0:
                    for m in e:
                        log[m][f"end_{'ant' if direction > 0 else 'post'}"] = f"no overlap at y'={yv:.1f}"
                    del active[e]
                    continue
                claims.setdefault(int(ov.argmax()), []).append(e)
            pieces = []               # (entity, mask, constrained?)
            for c, ents in claims.items():
                cur = lab == c
                prev_area = sum(active[e].sum() for e in ents)
                if cur.sum() > JUMP * prev_area and cur.sum() * S * S > 12:
                    # sudden growth: adjacent bright structure joined -> constrain each entity to its previous
                    # mask dilated by 1 mm (no free leakage), flagged as lower confidence
                    for e in ents:
                        pieces.append((e, cur & nd.binary_dilation(active[e], DISK), True))
                else:
                    pieces.append((frozenset().union(*ents), cur, False))
            # constrained pieces that touch each other form one entity
            merged = True
            while merged:
                merged = False
                for a in range(len(pieces)):
                    for b in range(a + 1, len(pieces)):
                        if (nd.binary_dilation(pieces[a][1]) & pieces[b][1]).any() and (pieces[a][2] or pieces[b][2])                                 and (pieces[a][1] & pieces[b][1]).any():
                            pieces[a] = (pieces[a][0] | pieces[b][0], pieces[a][1] | pieces[b][1], True)
                            del pieces[b]; merged = True; break
                    if merged:
                        break
            new_active, new_ncon = {}, {}
            for ent, cur, con in pieces:
                k_con = (max(ncon.get(e, 0) for e in active if e <= ent) + 1) if con else 0
                if k_con > MAX_CONSTRAINED or cur.sum() == 0:
                    for m in ent:
                        log[m][f"end_{'ant' if direction > 0 else 'post'}"] = f"leak/stop at y'={yv:.1f}"
                    continue
                if con:
                    for m in ent:
                        log[m]["constrained_y"].append(round(yv, 1))
                new_active[ent] = cur; new_ncon[ent] = k_con
                if len(ent) == 1:
                    code = NAMES.index(next(iter(ent))) + 1
                else:
                    if ent not in groups:
                        groups.append(ent)
                    code = 10 + groups.index(ent)
                lab3[:, j, :][cur & (lab3[:, j, :] == 0)] = code
            active, ncon = new_active, new_ncon
        for e in active:
            for m in e:
                log[m].setdefault(f"end_{'ant' if direction > 0 else 'post'}", f"range limit y'={F.Y[0] + j * S:.1f}")
    return lab3, [sorted(g) for g in groups], log


def levels(A, seeds):
    cores = []
    for m, (y, la, z) in seeds.items():
        i, j, k = idx(la, y, z)
        cores.append(A[max(i - 2, 0):i + 3, j - 2:j + 3, max(k - 2, 0):k + 3].max())
    core = float(np.median(cores))
    fy = F.req("fat_level_y")                      # y' range (mm) of the box used for the fat reference level
    i0, j0, k0 = idx(LAT_LIM[0], fy[0], Z_LIM[0]); i1, j1, k1 = idx(LAT_LIM[1], fy[1], Z_LIM[1])
    box = A[i0:i1, j0:j1, k0:k1]
    fat = float(np.median(box[box < np.percentile(box, 40)]))
    return core, fat


def local_threshold_map(A, lab3, groups, f):
    """Per-muscle half-maximum thresholds, spread to all voxels by nearest muscle."""
    member = {}
    for code in np.unique(lab3)[1:]:
        member[code] = [NAMES[code - 1]] if code < 10 else groups[code - 10]
    any_m = lab3 > 0
    shell = nd.binary_dilation(any_m, iterations=int(3 / S)) & ~nd.binary_dilation(any_m, iterations=int(1.5 / S))
    _, ind = nd.distance_transform_edt(~any_m, return_indices=True)
    nearest = lab3[ind[0], ind[1], ind[2]]
    T = np.zeros(A.shape, np.float32)
    info = {}
    for code, ms in member.items():
        m = lab3 == code
        core = float(np.percentile(A[m], 90))
        near = shell & (nearest == code)
        fat = float(np.median(A[near])) if near.sum() > 50 else float(np.median(A[shell]))
        t = fat + f * (core - fat)
        T[nearest == code] = t
        info["+".join(ms)] = {"core": round(core, 1), "fat": round(fat, 1), "threshold": round(t, 1)}
    return T, info


ANT_OFFSET = 5.0   # anterior analysis limit = globe centre (equator plane) - 5 mm: excludes the inferior oblique
                   # crossing and the tendons (not resolvable at 1 mm)


def segment(sn, side, f):
    v = nd.gaussian_filter(F.resample(sn), 0.5 / S)
    A = side_view(v, side)
    y_max = G.fit(sn, side)["centre_lat_y_z"][1] - ANT_OFFSET
    y_min = G.apex_y(side)[0]                      # posterior limit: orbital apex (end of orbital fat)
    seeds = {m: d["seed"][side] for m, d in CFG["muscles"].items()}
    core, fat = levels(A, seeds)
    t1 = fat + f * (core - fat)
    lab1, groups1, _ = track_all(A, t1, seeds, y_max, y_min)
    T, info = local_threshold_map(A, lab1, groups1, f)
    lab2, groups2, log = track_all(A, T, seeds, y_max, y_min)
    return lab2, groups2, {"anterior_limit_y": round(y_max, 1), "posterior_limit_y": y_min, "pass1_threshold": round(t1, 1), "core": round(core, 1), "fat": round(fat, 1),
                           "local_thresholds": info, "tracking": log}


def boundary_variant(sn, side, lab05, groups, f, max_mm=1.5):
    """Threshold-sensitivity variant: same topology as f=0.5, boundaries re-thresholded at fraction f.
    Voxels above the f-threshold within max_mm of a label are assigned to the nearest label."""
    v = nd.gaussian_filter(F.resample(sn), 0.5 / S)
    A = side_view(v, side)
    T, info = local_threshold_map(A, lab05, groups, f)
    any_m = lab05 > 0
    d, ind = nd.distance_transform_edt(~any_m, return_indices=True)
    near = d * S <= max_mm
    near[:, :int(lab05.any(axis=(0, 2)).argmax()), :] = False          # stay within the analysed y' range
    jl = lab05.shape[1] - int(lab05.any(axis=(0, 2))[::-1].argmax())
    near[:, jl:, :] = False
    lab = np.where((A > T) & near, lab05[ind[0], ind[1], ind[2]], 0).astype(np.int16)
    return lab, info


def volumes(lab, groups):
    out = {}
    for code in np.unique(lab)[1:]:
        key = NAMES[code - 1] if code < 10 else "+".join(groups[code - 10])
        out[key] = round(float((lab == code).sum() * S ** 3), 1)
    return out


if __name__ == "__main__":
    sn = F.series("muscle")
    out = F.WORK / "muscles"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for side in ("R", "L"):
        lab, groups, meta = segment(sn, side, 0.5)
        np.save(out / f"lab_s{sn}_{side}_f0.5.npy", lab)
        meta["groups"] = groups; meta["volumes_mm3"] = volumes(lab, groups)
        summary[f"{side}_f0.5"] = meta
        print(side, 0.5, "limits", meta["posterior_limit_y"], meta["anterior_limit_y"], "groups", groups, meta["volumes_mm3"])
        for mname, lg in meta["tracking"].items():
            print("    ", mname, {k: (v if k != "constrained_y" else len(v)) for k, v in lg.items()})
        for f in (0.4, 0.6):
            labf, info = boundary_variant(sn, side, lab, groups, f)
            np.save(out / f"lab_s{sn}_{side}_f{f}.npy", labf)
            summary[f"{side}_f{f}"] = {"groups": groups, "volumes_mm3": volumes(labf, groups), "local_thresholds": info}
            print(side, f, summary[f"{side}_f{f}"]["volumes_mm3"])
    (out / f"summary_s{sn}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
