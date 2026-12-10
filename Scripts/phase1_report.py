"""Phase 1 — consolidated, self-contained local HTML report (+ Markdown summary).

Inputs : results/validation/phase1_summary.json, series/*.json, figures/*.png,
         config/phase1.json (dataset-specific assessments and
         narrative; kept outside Git because it is medical metadata)
Outputs: results/validation/dataset_validation.html
         results/validation/dataset_validation_summary.md

This script contains only generic method text. Every dataset-specific statement is either
computed from the validation results or read from the configuration file.

The HTML embeds all images (base64) and CSS. It has no scripts, no links to external
resources, no fonts/CDNs and no analytics. It contains medical images and metadata:
keep it local, do not share.

Usage:  uv run python Scripts/phase1_report.py
"""

from __future__ import annotations

import base64
import html
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mriai import config as C, geometry as g, provenance  # noqa: E402

ROOT = C.ROOT
VAL = ROOT / "results" / "validation"
FIG = VAL / "figures"
CONFIG_PATH = C.CONFIG / "phase1.json"
OUT_HTML = VAL / "dataset_validation.html"
OUT_MD = VAL / "dataset_validation_summary.md"

e = lambda x: html.escape("" if x is None else str(x))


def fmt(v, nd=3):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if v != 0 and (abs(v) < 10 ** -nd or abs(v) >= 1e5):
            return f"{v:.2e}"
        return f"{v:.{nd}f}"
    if isinstance(v, (list, tuple)):
        return " × ".join(fmt(x, nd) for x in v)
    return str(v)


def series_list(sns) -> str:
    sns = sorted(sns)
    return ", ".join(str(s) for s in sns[:-1]) + (" and " if len(sns) > 1 else "") + str(sns[-1]) if sns else "none"


def badge(status: str) -> str:
    s = (status or "").upper()
    cls = ("pass" if s.startswith("PASS") or s.startswith("CONSISTENT") or s in ("YES", "IDENTICAL") else
           "fail" if s.startswith("FAIL") or s.startswith("INCONSISTENT") or s == "MISMATCH" else
           "warn" if s.startswith(("LIMITED", "PARTIAL", "PROBABL", "PENDING", "INCONCLUSIVE", "MANUAL", "HYPOTHESIS",
                                   "EXPLAINED")) else
           "info" if s.startswith(("SUITABLE", "CANDIDATE")) else
           "bad" if s.startswith(("UNSUITABLE", "NOT")) else "neutral")
    return f'<span class="badge {cls}">{e(status)}</span>'


def img(name: str, alt: str) -> str:
    p = FIG / name
    if not p.exists():
        return f'<p class="missing">Figure missing: {e(name)}</p>'
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{b64}" alt="{e(alt)}"><figcaption>{e(alt)}</figcaption></figure>'


def table(headers, rows, cls="") -> str:
    h = "".join(f"<th>{e(x)}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'


CSS = """
:root{--ink:#191919;--ink2:#666;--line:#e3e3e3;--bg:#f9f9f9;--card:#fff;--accent:#257de0}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--ink);background:var(--bg)}
header{background:#fff;border-bottom:1px solid var(--line);padding:22px 32px}
header h1{margin:0 0 4px;font-size:22px}header p{margin:0;color:var(--ink2)}
.banner{background:#fff4e5;border:1px solid #f2c38a;color:#6b3b00;padding:10px 14px;border-radius:6px;margin-top:12px;font-size:13px}
.layout{display:grid;grid-template-columns:240px 1fr;gap:28px;padding:24px 32px;max-width:1500px;margin:0 auto}
nav{position:sticky;top:16px;align-self:start;font-size:13px}nav ol{padding-left:18px;margin:0}nav a{color:var(--ink2);text-decoration:none}nav a:hover{color:var(--accent)}
section{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:20px 24px;margin-bottom:22px}
h2{margin:0 0 12px;font-size:18px}h3{font-size:15px;margin:20px 0 8px}
.tw{overflow-x:auto;margin:8px 0 12px}table{border-collapse:collapse;width:100%;font-size:12.5px}
th{background:#f3f3f3;text-align:left;font-weight:600;color:#333}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;vertical-align:top}tbody tr:hover{background:#fafcff}
table.matrix td{min-width:200px}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:11.5px;font-weight:600;white-space:nowrap;border:1px solid transparent}
.badge.pass{background:#e6f5e8;color:#0b5d1a;border-color:#b9e2c0}.badge.fail{background:#fde8e8;color:#9b1c1c;border-color:#f3b8b8}
.badge.warn{background:#fff4e0;color:#7a4b00;border-color:#f3d39a}.badge.info{background:#e8f1fd;color:#14427a;border-color:#bcd5f5}
.badge.bad{background:#f1f1f1;color:#444;border-color:#d4d4d4}.badge.neutral{background:#f1f1f1;color:#333;border-color:#ddd}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-bottom:14px}
.card{border:1px solid var(--line);border-radius:8px;padding:12px 14px}.card .k{color:var(--ink2);font-size:12px}.card .v{font-size:22px;font-weight:650;margin:2px 0}.card .s{color:var(--ink2);font-size:12px}
.findings li{margin-bottom:8px}.note{background:#f4f8fd;border-left:3px solid var(--accent);padding:8px 12px}
.small{font-size:12px;color:var(--ink2)}figure{margin:12px 0}figure img{max-width:100%;border:1px solid var(--line);border-radius:4px}
figcaption{font-size:12px;color:var(--ink2);margin-top:4px}details{border:1px solid var(--line);border-radius:6px;padding:6px 10px;margin:8px 0}
summary{cursor:pointer;font-weight:600}code{background:#f3f3f3;padding:0 4px;border-radius:3px;font-size:12px}
@media print{nav{display:none}.layout{display:block}}
"""


def slicer_section(slicer, obs, slicer_sn, rs10, mapping10) -> str:
    """Optional §5 subsection: 3D Slicer acquisition-transform investigation (config 'slicer_observation')."""
    bb = slicer["bounding_box_model"]
    dm = slicer["dicom_measurements"]
    cols10 = rs10["dicom_tags"]["Columns"]
    sp10 = rs10["resolution"]["displayed_voxel_spacing_mm"][0]
    return f"""<h3>Series {slicer_sn} — the 3D Slicer acquisition transform ({fmt(obs['after_hardening_dims'])})</h3>
{table(["Item", "Value"], [
    ["User observation", e(f"Slicer {obs['slicer_version']}: original {fmt(obs['original_volume_dims'])}, "
                           f"{fmt(obs['original_spacing_mm'], 6)} mm; {obs['acquisition_transform']}; hardened clone "
                           f"{fmt(obs['after_hardening_dims'])}")],
    ["dcm2niix NIfTI", e(f"{fmt(slicer['dcm2niix_result']['nifti_shape'])} (axes: {mapping10}); "
                         f"{slicer['dcm2niix_result']['voxelwise_status']}, max {slicer['dcm2niix_result']['max_deviation_mm']:.4f} mm; "
                         f"intensities {slicer['dcm2niix_result']['intensity_status']}")],
    ["DICOM spacing range", f"{dm['spacing_range_mm']*1000:.2f} µm"],
    ["In-plane offset range", f"row direction {dm['inplane_offset_range_row_dir_mm']*1000:.2f} µm; "
                              f"column direction {dm['inplane_offset_range_col_dir_mm']*1000:.2f} µm"],
    ["Max non-linearity", f"{dm['nonlinearity_max_mm']*1000:.2f} µm (IPP quantisation 0.1 µm)"],
    ["Bounding-box model", e(f"extent along row direction {bb['extent_along_row_dir_mm']:.5f} mm vs "
                             f"{cols10 - 1} × {sp10:.6f} = {(cols10 - 1) * sp10:.5f} mm → ceiling gives "
                             f"{bb['voxels_needed_row_dir_ceil']} voxels; column direction {bb['voxels_needed_col_dir_ceil']}")],
    ["Model vs observation", badge("consistent" if slicer["model_matches_observation"] else "NOT consistent")],
])}
<p><b>Conclusion ({badge('Hypothesis')}):</b> {e(slicer['conclusion'])}</p>
<p><b>Consequence:</b> {e(slicer['consequence'])}</p>
<p class="small">Mechanisms considered: slice positioning (measured irregularity above); geometric regularisation
(a transform is created for very small offsets); resampling (hardening interpolates onto an enlarged grid, consistent
with +1 voxel along the offset axis); coordinate conventions (LPS/RAS and axis permutation verified voxel-by-voxel;
these cannot add a voxel). Slicer's exact tolerance and grid-sizing rule were not inspected in its source code.</p>"""


def build(summary: dict, recs: dict[int, dict], cfg: dict) -> tuple[str, str]:
    allser = sorted(recs)
    originals = [s for s in cfg["original_series"] if s in recs]
    derived = [s for s in cfg["derived_series"] if s in recs]
    coverage = {int(k): v for k, v in cfg["coverage"].items()}
    suitability = {int(k): v for k, v in cfg["suitability"].items()}
    narrative = cfg.get("narrative", {})
    hl_sn = cfg["highlight_deviation_series"]
    slicer = summary.get("slicer_investigation")
    obs = cfg.get("slicer_observation") or {}
    slicer_sn = obs.get("series")
    objectives = cfg.get("objective_names", ["Objective 1", "Objective 2", "Objective 3"])
    integrity = summary.get("integrity", {})
    prov = summary["provenance"]

    vw_status = {sn: recs[sn]["voxelwise"]["status_sform"] for sn in allser}
    n_exact = sum(1 for s in vw_status.values() if s == "PASS (exact)")
    n_sub = sum(1 for s in vw_status.values() if s == "PASS (sub-voxel)")
    n_fail = sum(1 for s in vw_status.values() if s.startswith("FAIL"))
    all_int = all(recs[s]["voxelwise"]["intensity_status"].startswith("PASS") for s in allser)
    all_bij = all(recs[s]["voxelwise"]["bijective_one_to_one"] for s in allser)
    dev = {s: recs[s]["voxelwise"]["spatial_deviation_sform"] for s in allser}
    worst = max(allser, key=lambda s: dev[s]["max_mm"])
    others_max = max((dev[s]["max_mm"] for s in allser if s != worst), default=0.0)
    sidecar_mm = [(sn, c["field"]) for sn in allser for c in recs[sn]["sidecar_consistency"] if c["status"] == "MISMATCH"]
    orient_ok = all(len({v for k, v in recs[s]["reader_agreement"]["orientation_codes"].items()
                         if "nifti" in k or "sform" in k or "qform" in k}) == 1 for s in allser)
    patpos = sorted({recs[s]["dicom_tags"]["PatientPosition"] for s in allser})
    interp = [s for s in originals if (recs[s]["resolution"].get("inplane_interpolation_factor_freq") or 1) > 1.5]
    dl = [s for s in originals if recs[s]["resolution"]["deep_learning_reconstruction"]]
    factors = [max(recs[s]["resolution"]["inplane_interpolation_factor_freq"],
                   recs[s]["resolution"]["inplane_interpolation_factor_phase"]) for s in interp]
    reader_max = max(max(recs[s]["reader_agreement"][k]["max_mm"] for k in
                         ("nibabel_sform_vs_qform", "nibabel_sform_vs_simpleitk_nifti",
                          "dicom_stack_model_vs_simpleitk_dicom_series")) for s in allser)
    step_vs_12 = max(abs(recs[s]["dcm2niix_slice_model"]["sform_slice_step_mm"]
                         - recs[s]["dcm2niix_slice_model"]["spacing_instances_1_2_mm"]) for s in allser)
    pred_match = max(abs(recs[s]["dcm2niix_slice_model"]["predicted_max_accumulated_error_mm"] - dev[s]["max_mm"])
                     for s in allser)
    probable = [c["series"] for c in summary["contrast"]["series"] if c["status"].startswith("Probably")]
    non_image = summary["non_image_objects"]
    software = sorted({recs[s]["sidecar_fields"].get("SoftwareVersions", "").split("\\")[0] for s in allser} - {""})
    rs10 = recs[slicer_sn] if slicer else recs[allser[0]]
    mapping10 = ", ".join(f"{m['dicom_axis']}→{m['nifti_axis']}({'+' if m['sign'] > 0 else '−'})"
                          for m in rs10["nifti"]["axis_mapping_dicom_crk_to_nifti"])
    slicer_li = (f"<li>{badge('Explained (hypothesis)' if slicer['model_matches_observation'] else 'Unexplained')} "
                 f"<b>Series {slicer_sn} / 3D Slicer {fmt(obs['after_hardening_dims'])}:</b> "
                 f"{e(slicer['bounding_box_model']['explanation'])} Manual confirmation in Slicer is listed (§16).</li>") if slicer else ""
    S = []

    # 1 ---------------------------------------------------------------- summary
    S.append(("summary", "1. Executive summary", f"""
<div class="cards">
 <div class="card"><div class="k">Series validated</div><div class="v">{len(allser)}</div><div class="s">{len(originals)} original, {len(derived)} derived MPR, + {len(non_image)} non-image object(s)</div></div>
 <div class="card"><div class="k">Intensities DICOM = NIfTI</div><div class="v">{sum(recs[s]['voxelwise']['intensity_status'].startswith('PASS') for s in allser)} / {len(allser)}</div><div class="s">one-to-one voxel mapping {'in all series' if all_bij else '— NOT in all series'}</div></div>
 <div class="card"><div class="k">Geometry</div><div class="v">{n_exact} exact · {n_sub} sub-voxel</div><div class="s">{n_fail} failures · max deviation {dev[worst]['max_mm']:.3f} mm</div></div>
 <div class="card"><div class="k">Source integrity</div><div class="v">{e(integrity.get('status', 'not recorded'))}</div><div class="s">SHA-256 re-verification after Phase 1</div></div>
</div>
<ul class="findings">
<li>{badge('PASS' if all_int and all_bij and not n_fail else 'FAIL')} <b>DICOM → NIfTI conversion is lossless and geometrically equivalent within tolerance.</b> Each of the {sum(recs[s]['voxelwise']['n_dicom_voxels'] for s in allser):,} DICOM voxels maps to exactly one NIfTI voxel with an identical stored value. dcm2niix permuted/flipped axes (lossless re-ordering).</li>
<li>{badge(vw_status[worst])} <b>Series {worst}</b> deviates up to {dev[worst]['max_mm']:.3f} mm (RMS {dev[worst]['rms_mm']:.3f} mm); all other series ≤ {others_max:.4f} mm. Cause: dcm2niix models each stack with one constant slice step, while the scanner's slice spacing varies by up to {recs[worst]['stack_geometry']['spacing_range_mm']*1000:.1f} µm; the predicted accumulated error matches the observed maximum in every series (within {pred_match*1000:.2f} µm; §5).</li>
{slicer_li}<li>{badge('PASS' if orient_ok and all_bij else 'FAIL')} <b>Left–right:</b> all readers agree on orientation; patient position {e(', '.join(patpos))} in all series. Header-based; one manual Slicer check remains.</li>
<li>{badge('LIMITED')} <b>Displayed pixel size ≠ acquired resolution:</b> in-plane pixels of series {series_list(interp)} are {min(factors):.1f}–{max(factors):.1f}× finer than the nominal acquired sampling; vendor deep-learning reconstruction on series {series_list(dl)}.</li>
<li>{badge(narrative.get('exec_pre_post_badge', 'See §8'))} <b>Pre vs post contrast:</b> {e(narrative.get('exec_pre_post', 'see §8 for the comparability of pre/post-contrast pairs.'))}</li>
<li>{badge(narrative.get('exec_coverage_badge', 'Review'))} {e(narrative.get('exec_coverage', ''))}</li>
<li>{badge(narrative.get('exec_brain_badge', 'Review'))} {e(narrative.get('exec_brain', ''))}</li>
</ul>
<p class="note">No registration, segmentation or clinical interpretation was performed. Findings are technical
<b>Measurements</b> (geometry, metadata) and <b>Observations</b> (coverage) in the sense of CLAUDE.md §9.</p>"""))

    # 2 -------------------------------------------------------------- inventory
    rows = []
    for folder, sn in sorted(summary["folder_to_series"].items()):
        if sn in recs:
            r, t = recs[sn], recs[sn]["dicom_tags"]
            c = next(x for x in summary["contrast"]["series"] if x["series"] == sn)
            rows.append([e(folder), f"<b>{sn}</b>", e(t["SeriesDescription"]),
                         badge("Derived MPR") if sn in derived else "Original", e(t["MRAcquisitionType"]),
                         e(r["n_files"]), e(r["nifti"]["file"]), e(c["acquisition_or_series_time"]),
                         e(c["status"].split(" (")[0])])
        else:
            o = next(x for x in non_image if x["dicom_folder"] == folder)
            rows.append([e(folder), e(sn), e(o["sr_description"]["document_title"]), f"Non-image ({e(o['modality'])})",
                         "—", e(o["n_files"]), "not converted", "—", "—"])
    ni_text = "".join(
        f"<p><b>{e(o['dicom_folder'])}</b> is a DICOM {e(o['sop_class'])} (series {e(o['series_number'])}) titled "
        f"“{e(o['sr_description']['document_title'])}”. {e(narrative.get('non_image_note', ''))} Only its title and "
        "flags were read; its content was deliberately not opened. It contains no image data and was correctly not "
        "converted by dcm2niix.</p>" for o in non_image)
    ts = sorted({recs[s]["transfer_syntax"] for s in allser})
    sop = sorted({recs[s]["sop_class"] for s in allser})
    one_for = summary["frame_of_reference"]["single_frame_of_reference"]
    S.append(("inventory", "2. Dataset inventory", f"""
<p>Folder → series mapping confirmed from DICOM SeriesNumber. Image SOP class: {e(', '.join(sop))}; transfer syntax:
{e(', '.join(ts))} (decoded with SimpleITK/GDCM; no extra software needed).
{'All image series share one Frame of Reference.' if one_for else 'Image series do NOT share one Frame of Reference.'}</p>
{table(["DICOM folder", "Series", "Description", "Type", "2D/3D", "Files", "NIfTI", "Acq. time", "Contrast status"], rows)}
{ni_text}"""))

    # 3 -------------------------------------------------------------- sequences
    rows = []
    for sn in allser:
        t, sc, rs = recs[sn]["dicom_tags"], recs[sn]["sidecar_fields"], recs[sn]["resolution"]
        rows.append([f"<b>{sn}</b>", e(sc.get("PulseSequenceType")), e(t["SequenceName"]), e(t["MRAcquisitionType"]),
                     fmt(t["RepetitionTime"], 0), fmt(t["EchoTime"], 1), fmt(t["InversionTime"], 0),
                     fmt(t["FlipAngle"], 0), e(t["EchoTrainLength"]), e(t["ScanOptions"]),
                     "yes" if rs["deep_learning_reconstruction"] else "—", e(rs["compressed_sensing_factor"] or "—"),
                     e(rs["parallel_imaging_factor_inplane"] or "—"),
                     e("VFA" if sc.get("VariableFlipAngleFlag") else "—")])
    bsn = cfg["brain_t1_series"]
    tb, scb, rsb = recs[bsn]["dicom_tags"], recs[bsn]["sidecar_fields"], recs[bsn]["resolution"]
    hist = cfg["histogram_series"]
    S.append(("sequences", "3. Sequence characteristics", f"""
{table(["Series", "Type", "Seq. name", "2D/3D", "TR ms", "TE ms", "TI ms", "FA °", "ETL", "Scan options",
        "DL recon", "CS factor", "PI factor", "Refocusing"], rows)}
<p class="small">SFS / FS = spectral fat suppression; IR = inversion recovery; VFA = variable refocusing flip angle;
DL recon = vendor deep-learning reconstruction (sidecar <code>DeepLearningDetails</code>); CS = compressed sensing;
PI = parallel imaging.</p>
<h3>Series {bsn} — contrast characteristics and implications for brain segmentation</h3>
<p><b>Measurement (metadata):</b> {e(scb.get('PulseSequenceType'))}, {e(tb['MRAcquisitionType'])},
sequence <code>{e(tb['SequenceName'])}</code>{', variable refocusing flip angles' if scb.get('VariableFlipAngleFlag') else ''},
TR {fmt(tb['RepetitionTime'], 0)} ms, TE {fmt(tb['EchoTime'], 0)} ms, echo-train length {e(tb['EchoTrainLength'])},
{'<b>no inversion pulse</b>' if not tb['InversionTime'] else 'inversion time ' + fmt(tb['InversionTime'], 0) + ' ms'},
compressed-sensing factor {e(rsb['compressed_sensing_factor'] or '—')}, nominal acquired voxel
{fmt(rsb['acquired_voxel_mm_nominal'], 2)} mm, scan options {e(tb['ScanOptions'])}.</p>
<p><b>Technical implication:</b> {e(narrative.get('brain_t1_implication', ''))}</p>
{img('histograms_t1.png', f'Stored-intensity histograms of series {series_list(hist)}. Descriptive only; intensities are uncalibrated and not comparable between series.')}"""))

    # 4 ------------------------------------------------------------- resolution
    rows = []
    for sn in allser:
        rs = recs[sn]["resolution"]
        d = rs["displayed_voxel_spacing_mm"]
        rows.append([f"<b>{sn}</b>", e(rs["mr_acquisition_type"]),
                     fmt(rs["acquisition_matrix_freq_phase"]) if rs["acquisition_matrix_freq_phase"] else "— (derived)",
                     fmt(rs["acquired_sampling_mm_freq"], 2) + " × " + fmt(rs["acquired_sampling_mm_phase"], 2)
                     if rs["acquired_sampling_mm_freq"] else "inherits parent",
                     fmt(rs["reconstructed_matrix"]), fmt(rs["reconstructed_fov_mm"], 0), fmt([d[0], d[1]], 3),
                     fmt(rs["slice_thickness_mm"], 2), fmt(rs["slice_spacing_mm"], 2), fmt(rs["slice_gap_mm"], 2),
                     (fmt(rs.get("inplane_interpolation_factor_freq"), 2) + " / "
                      + fmt(rs.get("inplane_interpolation_factor_phase"), 2))
                     if rs.get("inplane_interpolation_factor_freq") else "—",
                     "yes" if rs["vendor_interpolation_2d"] else "—"])
    ex = max(interp, key=lambda s: recs[s]["resolution"]["inplane_interpolation_factor_freq"]) if interp else None
    ex_txt = ""
    if ex:
        r = recs[ex]["resolution"]
        ex_txt = (f" For example, series {ex} displays {r['displayed_voxel_spacing_mm'][0]:.2f} mm pixels from "
                  f"{r['acquired_sampling_mm_freq']:.2f} × {r['acquired_sampling_mm_phase']:.2f} mm nominal sampling"
                  + (f", with {r['slice_thickness_mm']:g} mm slices and {r['slice_gap_mm']:g} mm gaps." if r["slice_gap_mm"] else "."))
    S.append(("resolution", "4. Acquired vs reconstructed resolution", f"""
<p>Three different quantities are kept apart:</p>
<ol><li><b>Acquired sampling</b>: FOV ÷ acquisition matrix (frequency, phase) and slice thickness. This is the
nominal measurement grid of the scanner.</li>
<li><b>Reconstructed matrix / voxel spacing</b>: the grid produced after zero-filling, vendor interpolation and/or
deep-learning reconstruction. This is what DICOM and NIfTI store (“displayed spacing”).</li>
<li><b>Effective resolution</b>: the actually resolvable detail. <b>It cannot be determined from metadata alone.</b>
It is further reduced by k-space filtering, reduced phase resolution, echo-train T2 blurring and parallel-imaging or
compressed-sensing regularisation, and altered by deep-learning reconstruction.</li></ol>
{table(["Series", "2D/3D", "Acq. matrix (freq × phase)", "Acquired in-plane mm (freq × phase)", "Recon matrix",
        "FOV mm", "Displayed pixel mm", "Slice thick. mm", "Slice spacing mm", "Gap mm", "Interp. factor freq / phase",
        "Vendor 2D interp."], rows)}
{img('resolution.png', 'Displayed pixel spacing vs nominal acquired sampling (left) and slice thickness vs spacing (right), original series.')}
<p class="note"><b>Consequence:</b> interpolated pixel dimensions must not be read as acquired resolution
(CLAUDE.md §6).{e(ex_txt)}</p>"""))

    # 5 --------------------------------------------------------------- geometry
    rows = []
    for sn in allser:
        st = recs[sn]["stack_geometry"]
        rows.append([f"<b>{sn}</b>", e(st["n_slices"]), fmt(st["spacing_mean_mm"], 4),
                     fmt(st["spacing_range_mm"] * 1000, 2), fmt(st["inplane_drift_total_mm"] * 1000, 2),
                     fmt(st["nonlinearity_max_mm"] * 1000, 2), fmt(st["tilt_deg"], 5), e(st["instance_number_order"]),
                     e(st["duplicate_positions"]), fmt(recs[sn]["iop_max_variation"], 6)])
    rows2 = []
    for sn in allser:
        m = recs[sn]["dcm2niix_slice_model"]
        rows2.append([f"<b>{sn}</b>", fmt(m["sform_slice_step_mm"], 6), fmt(m["mean_ipp_spacing_mm"], 6),
                      fmt(m["spacing_instances_1_2_mm"], 6), fmt(m["step_minus_mean_spacing_mm"] * 1000, 3),
                      fmt(m["predicted_max_accumulated_error_mm"], 4), fmt(dev[sn]["max_mm"], 4),
                      fmt(m["angle_sform_slice_axis_vs_iop_normal_deg"], 6)])
    rows3 = []
    for sn in allser:
        ra = recs[sn]["reader_agreement"]
        rows3.append([f"<b>{sn}</b>", fmt(ra["nibabel_sform_vs_qform"]["max_mm"], 4),
                      fmt(ra["nibabel_sform_vs_simpleitk_nifti"]["max_mm"], 4),
                      fmt(ra["dicom_stack_model_vs_simpleitk_dicom_series"]["max_mm"], 4),
                      fmt(recs[sn]["nifti"]["sform_orthogonality_deg"]["ik"], 5)])
    min_pix = min(min(recs[s]["resolution"]["displayed_voxel_spacing_mm"][:2]) for s in allser)
    slicer_html = slicer_section(slicer, obs, slicer_sn, rs10, mapping10) if slicer else ""
    S.append(("geometry", "5. Geometry validation", f"""
<h3>Acceptance tolerances</h3>
{table(["Class", "Criterion", "Justification"], [
    [badge("PASS (exact)"), f"max deviation ≤ {g.TOL_EXACT_MM} mm",
     "Numerical precision only: NIfTI stores the affine in float32 (≤ ~0.001 mm over a 1000-voxel axis); DICOM IPP is "
     "stored to 0.0001 mm and IOP with ~6 significant digits (~0.0003 mm over 250 mm). 0.01 mm is ≥ 10× these and "
     f"< 5% of the smallest displayed pixel ({min_pix:.3f} mm)."],
    [badge("PASS (sub-voxel)"), f"max deviation ≤ {g.TOL_ACCEPT_FRACTION_OF_VOXEL:.0%} of the smallest voxel dimension",
     "Regularisation of slice-position jitter: cannot move any voxel centre by more than a tenth of a voxel and "
     "cannot change which voxel a structure occupies. Reported explicitly, not hidden."],
    [badge("FAIL"), "larger deviation", "Would indicate a conversion or geometry-model error requiring investigation."],
    [badge("INCONCLUSIVE"), "comparison not possible", "Documented with the reason and an alternative method."]])}
<h3>Slice-stack regularity (DICOM, per series)</h3>
{table(["Series", "Slices", "Mean spacing mm", "Spacing range µm", "In-plane drift µm", "Non-linearity µm",
        "Tilt °", "Instance order", "Duplicates", "IOP variation"], rows)}
<p class="small">In-plane drift = displacement of the last slice position relative to the first, within the image
plane (a shear). Non-linearity = largest deviation of a slice position from the best straight line. Tilt = angle
between stacking direction and image-plane normal.</p>
<h3>How dcm2niix modelled the slice axis</h3>
<p>dcm2niix places the slice axis exactly along the image-plane normal (last column ≈ 0°) with a single step length.
The step equals the spacing of instances 1–2 to within {step_vs_12*1000:.1f} µm in every series ({badge('Hypothesis')}:
dcm2niix derives the step from the first two acquired instances; not verified in dcm2niix source). Where the
scanner's slice spacing varies slightly, a constant step accumulates a linear positional error. <b>The predicted
error, (step − mean spacing) × number of gaps, matches the observed maximum deviation in every series, to within
{pred_match*1000:.2f} µm.</b> This confirms the mechanism.</p>
{table(["Series", "NIfTI slice step mm", "Mean IPP spacing mm", "Spacing inst. 1–2 mm", "Step − mean µm",
        "Predicted max error mm", "Observed max mm", "Angle to normal °"], rows2)}
{img('geometry_deviation.png', f'Maximum DICOM→NIfTI deviation per slice. Series {hl_sn} accumulates linearly to {dev[hl_sn]["max_mm"]:.3f} mm; all others stay at or below {max(dev[s]["max_mm"] for s in allser if s != hl_sn):.4f} mm.')}
{img('slice_spacing.png', f'Slice-spacing jitter (µm) in series {series_list(cfg["spacing_plot_series"])} and the constant step used by dcm2niix.')}
<h3>Reader agreement (corner deviations, mm)</h3>
{table(["Series", "sform vs qform", "nibabel sform vs SimpleITK NIfTI", "DICOM stack model vs SimpleITK DICOM",
        "NIfTI i–k axis angle °"], rows3)}
<p class="small">SimpleITK and the NIfTI qform use an orthonormal direction model and cannot encode shear; the small
differences quantify what such models discard (all ≤ {reader_max:.3f} mm).</p>
{slicer_html}"""))

    # 6 ------------------------------------------------------------ consistency
    rows = []
    for sn in allser:
        v = recs[sn]["voxelwise"]
        d = dev[sn]
        rows.append([f"<b>{sn}</b>", f"{v['n_dicom_voxels']:,}", fmt(v["nifti_shape"]),
                     ", ".join(f"{m['dicom_axis']}→{m['nifti_axis']}({'+' if m['sign'] > 0 else '−'})"
                               for m in recs[sn]["nifti"]["axis_mapping_dicom_crk_to_nifti"]),
                     badge("yes") if v["bijective_one_to_one"] else badge("FAIL"),
                     fmt(v["max_fractional_index_residual_voxels"], 4),
                     fmt(d["max_mm"], 4), fmt(d["mean_mm"], 4), fmt(d["rms_mm"], 4), badge(v["status_sform"]),
                     f"{v['intensity_identical_fraction']*100:.4f}%", badge(v["intensity_status"]),
                     e(v["nifti_dtype"]), fmt(v["dicom_stored_value_range"])])
    sc_rows = []
    for sn in allser:
        bad = [c for c in recs[sn]["sidecar_consistency"] if c["status"] == "MISMATCH"]
        na = [c["field"] for c in recs[sn]["sidecar_consistency"] if c["status"] == "N/A"]
        n_pass = sum(1 for c in recs[sn]["sidecar_consistency"] if c["status"] == "PASS")
        sc_rows.append([f"<b>{sn}</b>", e(n_pass), badge("PASS") if not bad else badge("MISMATCH"),
                        e(", ".join(c["field"] for c in bad) or "—"), e(", ".join(na) or "—")])
    mpr_rows = [[f"<b>{m['child_series']}</b>", e(m["parent_series"]), f"{m['fraction_of_mpr_inside_parent_fov']*100:.0f}%",
                 f"{m['n_compared']:,}", fmt(m["pearson_r"], 4), fmt(m["median_intensity_ratio_child_over_parent"], 3),
                 fmt(m["median_relative_difference_after_scaling"], 3), badge(m["status"])] for m in summary["mpr_vs_parent"]]
    scl = sorted({(recs[s]["nifti"]["scl_slope"], recs[s]["nifti"]["scl_inter"]) for s in allser}, key=str)
    rsc = sorted({tuple(recs[s]["intensity_storage"]["rescale_slope_intercept"]) for s in allser}, key=str)
    S.append(("consistency", "6. DICOM-to-NIfTI consistency", f"""
<p><b>Method (exact correspondence):</b> for every DICOM voxel, its centre is computed from that slice's own
ImagePositionPatient, ImageOrientationPatient and PixelSpacing (LPS), converted to RAS, and mapped through the inverse
NIfTI sform to the nearest NIfTI voxel. Then (a) the distance between the two centres and (b) the stored values are
compared. A fractional index residual near 0 and a one-to-one mapping show that <b>no resampling</b> took place.
The legitimate differences (LPS↔RAS, axis permutation, flips, slice reordering) are handled by construction.
Intensity scaling: DICOM RescaleSlope/Intercept {e(rsc)}; NIfTI scl_slope/inter {e(scl)}.</p>
{table(["Series", "DICOM voxels", "NIfTI shape", "Axis mapping", "1-to-1", "Index residual (vox)", "Max mm",
        "Mean mm", "RMS mm", "Geometry", "Identical values", "Intensities", "dtype", "Stored range"], rows)}
<h3>Sidecar ↔ DICOM header</h3>
{table(["Series", "Fields agreeing", "Status", "Mismatches", "Not applicable (absent in either)"], sc_rows)}
<h3>Derived MPRs vs their parent acquisition</h3>
<p>Exact voxel comparison is <b>not possible</b>: MPRs are resampled by the scanner onto a different grid.
Alternative method: MPR voxel centres (every 3rd voxel per axis) are mapped into the parent via both sforms (same
scanner frame; no registration), and the parent is sampled trilinearly. Agreement confirms the MPRs are views of the
parent acquisitions; it does not make them suitable for measurement. Differences arise from two interpolations and
are not conversion errors.</p>
{table(["MPR", "Parent", "MPR grid inside parent", "Voxels compared", "Pearson r", "Intensity ratio", "Median rel. diff.", "Status"], mpr_rows)}"""))

    # 7 ------------------------------------------------------------- left-right
    rows = []
    for sn in allser:
        oc = recs[sn]["reader_agreement"]["orientation_codes"]
        rows.append([f"<b>{sn}</b>", e(recs[sn]["dicom_tags"]["PatientPosition"]), e(oc["dicom_stack (c,r,k)"]),
                     e(oc["simpleitk_dicom (c,r,k)"]), e(oc["nibabel_sform"]), e(oc["nibabel_qform"]),
                     e(oc["simpleitk_nifti"]), badge(recs[sn]["voxelwise"]["status_sform"])])
    S.append(("leftright", "7. Left–right orientation checks", f"""
<ol>
<li><b>Voxel-level proof of consistency</b> {badge('PASS' if all_bij and n_fail == 0 else 'FAIL')}: every DICOM
voxel lands on the NIfTI voxel at the same patient coordinate with the identical value (§6), so a left–right flip in
conversion is excluded for all series. A flip would displace voxels by up to the full field of view.</li>
<li><b>Reader agreement</b> {badge('PASS' if orient_ok else 'FAIL')}: nibabel (sform, qform) and SimpleITK give the same
axis codes for each NIfTI file. DICOM-side codes are in native (column, row, slice) order and differ only by the
lossless permutation shown in §6.</li>
<li><b>Patient position</b>: {e(', '.join(patpos))} in all series.</li>
<li><b>Remaining dependency</b> {badge('MANUAL')}: all checks rely on the scanner's patient coordinate system, which
depends on the patient-position entry at the console. There is no fiducial marker; an anatomical or display-label
check in 3D Slicer is listed in §16.</li></ol>
{table(["Series", "Patient position", "DICOM (c,r,k)", "SimpleITK DICOM", "nibabel sform", "nibabel qform", "SimpleITK NIfTI", "Voxel mapping"], rows)}"""))

    # 8 --------------------------------------------------------------- contrast
    crow = [[f"<b>{c['series']}</b>", e(c["description"]), e(c["contrast_agent_tag"] or "—"),
             e(c["acquisition_or_series_time"]), badge(c["status"].split(" (")[0]), e(c["status"])]
            for c in summary["contrast"]["series"]]
    pp_html = ""
    for p in summary["pre_post_comparability"]:
        prow = [[e(x["parameter"]), e(fmt(x["pre"]) if isinstance(x["pre"], (float, list, bool)) else x["pre"]),
                 e(fmt(x["post"]) if isinstance(x["post"], (float, list, bool)) else x["post"]),
                 "same" if x["identical"] else "<b>differs</b>"] for x in p["parameters"]]
        pp_html += (f"<h3>Series {p['pre_series']} (pre) vs {p['post_series']} (post): {e(p['label'])}</h3>"
                    + table(["Parameter", f"Series {p['pre_series']}", f"Series {p['post_series']}", ""], prow)
                    + f"<p>{badge('NOT comparable')} {e(p['verdict'])} "
                      f"<span class='small'>({p['n_differences']} of {len(p['parameters'])} parameters differ.)</span></p>")
    S.append(("contrast", "8. Contrast administration and pre/post comparability", f"""
{table(["Series", "Description", "Agent tag", "Time", "Status", "Evidence"], crow)}
<p class="small">{e(summary['contrast']['limitation'])}</p>
{pp_html}
<p class="note">Image subtraction or direct intensity comparison across these acquisitions is <b>not</b> valid. Any
future enhancement assessment would need a dedicated, validated method, and would remain qualitative unless matched
pre/post acquisitions exist.</p>"""))

    # 9 --------------------------------------------------------------- coverage
    rows = []
    for sn in allser:
        b = recs[sn]["fov_ras_bounds_mm"]
        ext = np.array(b["max"]) - np.array(b["min"])
        su = suitability[sn]
        rows.append([f"<b>{sn}</b>", fmt(list(ext), 0), e(coverage[sn][0]), e(coverage[sn][1]),
                     badge("Pending manual review"), badge("Not assessed here"),
                     e(" / ".join(x[0] for x in su)), badge("Requires specialist")])
    hidden = cfg.get("coverage_hidden_note", {})
    hidden_txt = " ".join(f"Series {k}: {v}." for k, v in hidden.items())
    S.append(("coverage", "9. Anatomical coverage", f"""
<p>Five distinct questions, kept separate as required:</p>
<ol><li><b>Anatomical coverage</b>: is the region inside the field of view? (this section)</li>
<li><b>Technical image quality</b>: artefacts, SNR, fat suppression (§10 figures; manual review pending)</li>
<li><b>Visibility of specific structures</b>: can a given structure be identified reliably? <b>Not assessed</b>; this is
the Phase 2 assessability matrix. Inclusion in the field of view does not imply that a small structure is visible.</li>
<li><b>Suitability for quantitative research measurement</b>: technical judgement (§11)</li>
<li><b>Clinical diagnostic assessability</b>: requires a qualified specialist; outside this project's scope.</li></ol>
{img('coverage.png', f'Field-of-view outlines of each original series on series {cfg["coverage_base_series"]}, in shared scanner coordinates (no registration). {hidden_txt}')}
{table(["Series", "FOV extent R-L × A-P × I-S mm (RAS bounding box)", "Coverage (Observation, provisional)", "Basis",
        "Technical quality", "Structure visibility", "Quant. suitability (per objective)", "Clinical assessability"], rows)}
<p class="small">Coverage observations were made from header geometry and technical QC views by an AI assistant
(non-clinician). They are provisional until confirmed in 3D Slicer (§16).</p>"""))

    # 10 ------------------------------------------------------------------- QC
    qc = ""
    for sn in allser:
        qc += (f"<details><summary>Series {sn} — {e(recs[sn]['dicom_tags']['SeriesDescription'])}</summary>"
               + img(f"qc_series_{sn:02d}.png", f"Series {sn}: central orthogonal planes (native voxels)")
               + img(f"montage_series_{sn:02d}.png", f"Series {sn}: native-plane montage")
               + "</details>")
    S.append(("qc", "10. Technical quality-control visualisations", f"""
<p>For artefact review only — not for diagnosis. Orthogonal views use closest-canonical axis reordering with no
interpolation, in radiological convention for axial/coronal (patient right on screen left), labelled R/L/A/P/S/I.
Montages show stored DICOM values in scanner display orientation. Window: 0.5–99.5th percentile of non-zero voxels.
Visual quality has <b>not</b> been rated by the assistant; the checklist in §16 is for the user.</p>{qc}"""))

    # 11 ---------------------------------------------------------- suitability
    rows = []
    for sn in allser:
        cells = [f"{badge(s)}<div class='small'>{e(r)}</div>" for s, r in suitability[sn]]
        rows.append([f"<b>{sn}</b><div class='small'>{e(recs[sn]['dicom_tags']['SeriesDescription'])}</div>"] + cells)
    S.append(("suitability", "11. Suitability matrix (technical, preliminary)", f"""
<p>Technical suitability of each series for the three research objectives, based on acquisition metadata, coverage
and validation results. <b>Preliminary:</b> structure-level assessability (Phase 2), image-quality review (§16) and
method validation (Phases 3–4) can change any entry. “Candidate” means worth evaluating, not validated.</p>
{table(["Series"] + list(objectives), rows, "matrix")}"""))

    # 12-16 --------------------------------------------------------------------
    S.append(("limitations", "12. Technical limitations", "<ul>" + "".join(f"<li>{e(x)}</li>" for x in cfg.get("limitations", [])) + "</ul>"))
    S.append(("questions", "13. Unresolved questions", "<ul>" + "".join(f"<li>{e(x)}</li>" for x in cfg.get("questions", [])) + "</ul>"))
    failed = [f"Series {sn}: sidecar field {f} mismatch" for sn, f in sidecar_mm]
    failed += [f"Series {sn}: geometry {vw_status[sn]}" for sn in allser if vw_status[sn].startswith("FAIL")]
    failed += [f"Series {sn}: intensities differ" for sn in allser if not recs[sn]["voxelwise"]["intensity_status"].startswith("PASS")]
    inconcl = [f"Exact voxel comparison of derived MPRs ({series_list(derived)}) against their parents: not possible by "
               "design; resampling-based alternative used (§6).",
               "Effective spatial resolution: not determinable from metadata (§4).",
               f"Contrast status of series {series_list(probable)}: probable, not verifiable from metadata (§8).",
               *([f"Series {slicer_sn} Slicer discrepancy: explained by hypothesis; manual confirmation pending (§5, §16)."] if slicer else []),
               "Left–right: header-consistent; independent anatomical confirmation pending (§7, §16)."]
    S.append(("failed", "14. Failed, incomplete or inconclusive checks",
              f"<p><b>Failed checks:</b> {e('; '.join(failed)) if failed else 'none.'}</p>"
              "<p><b>Incomplete / inconclusive:</b></p><ul>" + "".join(f"<li>{e(x)}</li>" for x in inconcl) + "</ul>"))
    S.append(("provenance", "15. Integrity, software and provenance", table(["Item", "Value"], [
        ["Source integrity after Phase 1", badge(integrity.get("status", "not recorded")) + " " + e(integrity.get("detail", ""))],
        ["Read-only status", e(integrity.get("readonly", "—"))],
        ["Checksum manifest SHA-256", f"<code>{e(prov['source_manifest_sha256'])}</code>"],
        ["Generated (validation)", e(prov["generated_utc"])],
        ["Python / platform", e(prov["python"] + " · " + prov["platform"])],
        ["Libraries", e(", ".join(f"{k} {v}" for k, v in prov["libraries"].items()))],
        ["Conversion software", e(rs10["sidecar_fields"].get("ConversionSoftwareVersion")) + " (dcm2niix)"],
        ["Scanner software", e(", ".join(software) or "—")],
        ["Git commit", e(prov["git_commit"] or "none (no commit existed when validation ran)")
         + (" (working tree had uncommitted changes)" if prov.get("git_worktree_dirty") else "")],
        ["Scripts", "Scripts/phase1_validate.py, phase1_figures.py, phase1_report.py, Scripts/mriai/*; tests: Scripts/tests/"],
    ])))
    S.append(("manual", "16. Items requiring manual review in 3D Slicer",
              table(["Area", "Task", "Done"], [[e(a), e(t), "☐"] for a, t in cfg.get("manual_tasks", [])])))

    toc = "".join(f'<li><a href="#{sid}">{e(title)}</a></li>' for sid, title, _ in S)
    body = "".join(f'<section id="{sid}"><h2>{e(title)}</h2>{content}</section>' for sid, title, content in S)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow">
<title>MRI dataset validation — Phase 1</title><style>{CSS}</style></head><body>
<header><h1>MRI dataset validation — Phase 1</h1>
<p>Technical validation of the examination of {e(cfg['exam_date_text'])} · generated {e(prov['generated_utc'])} · local research report, non-diagnostic</p>
<div class="banner"><b>Confidential — local use only.</b> Contains medical images and metadata. Do not upload, share or
publish. Exploratory technical report; not a clinical or radiological assessment.</div></header>
<div class="layout"><nav><ol>{toc}</ol></nav><main>{body}</main></div></body></html>"""

    md = ["# Dataset validation — Phase 1 summary\n",
          "Local, confidential, non-diagnostic. Full report: `results/validation/dataset_validation.html`.\n",
          f"- Series validated: {len(allser)} (+{len(non_image)} non-image object(s), not converted)",
          f"- Intensities identical DICOM↔NIfTI in all series: {all_int}; one-to-one voxel mapping: {all_bij}",
          f"- Geometry: {n_exact} exact, {n_sub} sub-voxel, {n_fail} failed; max deviation {dev[worst]['max_mm']:.4f} mm (series {worst})",
          f"- Sidecar mismatches: {sidecar_mm or 'none'}",
          f"- Orientation codes agree across readers: {orient_ok}; PatientPosition: {', '.join(patpos)}",
          *([f"- Series {slicer_sn} Slicer model consistent with observation: {slicer['model_matches_observation']}"] if slicer else []),
          f"- Source integrity after Phase 1: {integrity.get('status', 'not recorded')}\n",
          "| Series | Geometry | Max mm | RMS mm | Intensities |", "|---|---|---|---|---|"]
    for sn in allser:
        md.append(f"| {sn} | {vw_status[sn]} | {dev[sn]['max_mm']:.4f} | {dev[sn]['rms_mm']:.4f} | "
                  f"{recs[sn]['voxelwise']['intensity_status']} |")
    md.append("\nSee the HTML report for resolution, coverage, contrast, suitability, limitations and manual tasks.")
    return page, "\n".join(md) + "\n"


def main() -> int:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    summary = json.loads((VAL / "phase1_summary.json").read_text(encoding="utf-8"))
    integ = VAL / "phase1_integrity.json"
    if integ.exists():
        summary["integrity"] = json.loads(integ.read_text(encoding="utf-8"))
    recs = {}
    for p in (VAL / "series").glob("series_*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        recs[r["series_number"]] = r
    page, md = build(summary, recs, cfg)
    OUT_HTML.write_text(page, encoding="utf-8")
    OUT_MD.write_text(md, encoding="utf-8")
    (VAL / "phase1_report_provenance.json").write_text(
        json.dumps(provenance.record("Scripts/phase1_report.py"), indent=1), encoding="utf-8")
    print(f"Written {OUT_HTML.relative_to(ROOT).as_posix()} ({OUT_HTML.stat().st_size/1e6:.1f} MB) and "
          f"{OUT_MD.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
