#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Offline Playback & Verification Tool for NYIT HFAN Lab 3D Lung CT Eye-Tracking Experiment.

Reconstructs exact on-screen CT slices (Window/Level, zoom, pan, plane), UI buttons,
guess markers, ground-truth nodules, mouse cursor, and dual-source EyeLink gaze
(1000 Hz EDF/ASC trail + CSV-polled gaze crosshair) from:
  - <stem>_trials.csv
  - <stem>_telemetry.csv
  - <stem>.edf  (optional, via eyelinkio) or <stem>.asc (optional, via edf2asc)

Modes:
  1. Interactive scrubbing player (default)
  2. Offline MP4 video export (--export / --export-dir)
"""

import argparse
import glob
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

try:
    import eyelinkio
except ImportError:
    eyelinkio = None


# -----------------------------------------------------------------------------
# CONSTANTS MATCHING scroll_wheel_test.py
# -----------------------------------------------------------------------------

PRESETS = [
    ("Lung", 1600, -600),
    ("Mediastinum", 500, 50),
    ("Soft Tissue", 350, 50),
    ("Liver", 160, 60),
    ("Bone", 2000, 500),
    ("Brain", 70, 30),
    ("Subdural", 200, 75),
    ("Stroke", 30, 30),
]

AXIS = {"axial": 2, "coronal": 1, "sagittal": 0}
BTN_W, BTN_H, BTN_GAP = 160, 34, 8
EYELINK_MISSING_THRESHOLD = -30000.0  # EyeLink MISSING_DATA is -32768.0


# -----------------------------------------------------------------------------
# COORDINATE & COLOR HELPERS
# -----------------------------------------------------------------------------

def psychopy_to_cv(px, py, win_w, win_h):
    """Convert PsychoPy 'pix' (center origin, +Y up) -> OpenCV (top-left origin, +Y down)."""
    return float(px) + win_w / 2.0, win_h / 2.0 - float(py)


def psychopy_rgb_to_bgr(rgb):
    """Convert PsychoPy [-1, 1] RGB to OpenCV [0, 255] BGR tuple."""
    r, g, b = [int(np.clip((c + 1.0) * 127.5, 0, 255)) for c in rgb]
    return (b, g, r)


def is_valid_gaze(gx, gy):
    """Return True if gaze coordinates are finite and not EyeLink MISSING_DATA."""
    if gx is None or gy is None:
        return False
    try:
        fx, fy = float(gx), float(gy)
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(fx) and np.isfinite(fy)):
        return False
    if fx <= EYELINK_MISSING_THRESHOLD or fy <= EYELINK_MISSING_THRESHOLD or fx >= 1e5 or fy >= 1e5:
        return False
    return True


def safe_bool(val, default=False):
    if pd.isna(val):
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes")


def safe_float(val, default=None):
    if pd.isna(val):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def safe_int(val, default=None):
    if pd.isna(val):
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


# -----------------------------------------------------------------------------
# DICOM VOLUME & LIDC XML LOADING (MATCHES LIVE EXPERIMENT)
# -----------------------------------------------------------------------------

def find_series_files(root_dir, patient_id, target_series_uid=None):
    """Locate the exact CT DICOM series for a patient_id and optional SeriesInstanceUID."""
    patient_dir = os.path.join(root_dir, str(patient_id))
    if not os.path.isdir(patient_dir):
        raise FileNotFoundError(f"Patient directory not found: {patient_dir}")

    cand_dcm = glob.glob(os.path.join(patient_dir, "**", "*.dcm"), recursive=True)
    if not cand_dcm:
        raise FileNotFoundError(f"No .dcm files found under {patient_dir}")

    series_map = defaultdict(list)
    for fp in cand_dcm:
        try:
            h = pydicom.dcmread(fp, stop_before_pixels=True)
            if getattr(h, "Modality", "") == "CT" and hasattr(h, "ImagePositionPatient"):
                series_map[str(h.SeriesInstanceUID).strip()].append(fp)
        except Exception:
            continue

    if not series_map:
        raise RuntimeError(f"No valid 3D CT series found in {patient_dir}")

    if target_series_uid and str(target_series_uid).strip() in series_map:
        return series_map[str(target_series_uid).strip()], patient_dir

    # Fallback: largest CT series (matches live script selection)
    return max(series_map.values(), key=len), patient_dir


def build_volume(paths):
    """Load and sort DICOM slices into a 3D Hounsfield Unit numpy volume."""
    dss = [pydicom.dcmread(p) for p in paths]
    dss.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    vol = np.stack(
        [
            d.pixel_array.astype(np.float32) * float(d.get("RescaleSlope", 1))
            + float(d.get("RescaleIntercept", 0))
            for d in dss
        ]
    )
    zs = np.array([float(d.ImagePositionPatient[2]) for d in dss])
    z_sp = float(np.median(np.abs(np.diff(zs)))) if len(zs) > 1 else float(dss[0].get("SliceThickness", 1))
    row_sp, col_sp = [float(v) for v in dss[0].PixelSpacing]
    origin = np.array(dss[0].ImagePositionPatient, dtype=float)
    sop_to_z = {str(d.SOPInstanceUID).strip(): idx for idx, d in enumerate(dss)}
    return vol, dict(x=col_sp, y=row_sp, z=z_sp), origin, dss[0], sop_to_z


def rasterize_polygon_2d(pts):
    if not pts:
        return {}, {}
    if len(pts) == 1:
        x0, y0 = pts[0]
        return {y0: (x0, x0)}, {x0: (y0, y0)}

    edge_pixels = []
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        steps = max(abs(x2 - x1), abs(y2 - y1), 1)
        xs = np.rint(np.linspace(x1, x2, steps + 1)).astype(int)
        ys = np.rint(np.linspace(y1, y2, steps + 1)).astype(int)
        edge_pixels.extend(zip(xs.tolist(), ys.tolist()))

    row_xs = defaultdict(list)
    for px, py in edge_pixels:
        row_xs[py].append(px)

    row_spans = {}
    col_ys = defaultdict(list)
    for py, xs_list in row_xs.items():
        xmin_row, xmax_row = min(xs_list), max(xs_list)
        row_spans[py] = (xmin_row, xmax_row)
        for fill_x in range(xmin_row, xmax_row + 1):
            col_ys[fill_x].append(py)

    col_spans = {px: (min(ys_list), max(ys_list)) for px, ys_list in col_ys.items()}
    return row_spans, col_spans


def find_xml_files(patient_dir, root_dir, xml_dir, series_uid, sop_to_z):
    xml_files = glob.glob(os.path.join(patient_dir, "**", "*.xml"), recursive=True)
    if xml_files:
        return xml_files

    search_roots = [r for r in (xml_dir, root_dir) if r and os.path.exists(r)]
    all_xmls = []
    for s_root in search_roots:
        all_xmls.extend(glob.glob(os.path.join(s_root, "**", "*.xml"), recursive=True))

    sample_sop = next(iter(sop_to_z.keys()), "")
    for xp in all_xmls:
        try:
            with open(xp, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
                if (series_uid and series_uid in content) or (sample_sop and sample_sop in content):
                    return [xp]
        except Exception:
            continue
    return []


def parse_lidc_xml(xml_paths, sop_map, include_small_locus=False, min_readers=2):
    """Exact consensus nodule parser matching scroll_wheel_test.py."""
    raw_annotations = []
    for xml_path in xml_paths:
        try:
            root = ET.parse(xml_path).getroot()
        except Exception:
            continue

        def local_tag(elem):
            return elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag

        sessions = [el for el in root.iter() if local_tag(el) == "readingSession"]
        for session_idx, session in enumerate(sessions):
            for nod in [el for el in session if local_tag(el) == "unblindedReadNodule"]:
                nod_id = "Unknown"
                has_characteristics = False
                for child in nod:
                    ctag = local_tag(child)
                    if ctag == "noduleID" and child.text:
                        nod_id = child.text.strip()
                    elif ctag == "characteristics":
                        has_characteristics = True

                slices_dict = defaultdict(list)
                has_polygon_contour = False
                for roi in [el for el in nod if local_tag(el) == "roi"]:
                    inclusion = True
                    sop_uid = None
                    for child in roi:
                        ctag = local_tag(child)
                        if ctag == "imageSOP_UID" and child.text:
                            sop_uid = child.text.strip()
                        elif ctag == "inclusion" and child.text:
                            inclusion = child.text.strip().upper() != "FALSE"
                    if not inclusion or not sop_uid or sop_uid not in sop_map:
                        continue

                    z_idx = sop_map[sop_uid]
                    coords = []
                    for child in roi:
                        if local_tag(child) not in ("edgeMap", "locus"):
                            continue
                        x_val, y_val = None, None
                        for sub in child:
                            if local_tag(sub) == "xCoord" and sub.text:
                                x_val = int(sub.text.strip())
                            elif local_tag(sub) == "yCoord" and sub.text:
                                y_val = int(sub.text.strip())
                        if x_val is not None and y_val is not None:
                            coords.append((x_val, y_val))

                    if len(coords) >= 3:
                        has_polygon_contour = True
                        slices_dict[z_idx].extend(coords)
                    elif coords and include_small_locus:
                        slices_dict[z_idx].extend(coords)

                if not slices_dict:
                    continue
                is_large = has_polygon_contour and (has_characteristics or len(slices_dict) >= 2)
                if (not is_large or len(slices_dict) < 2) and not include_small_locus:
                    continue

                zy_spans = {}
                all_x, all_y, all_z = [], [], []
                for z_k, pts in slices_dict.items():
                    row_spans, _ = rasterize_polygon_2d(pts)
                    for py, (rx0, rx1) in row_spans.items():
                        zy_spans[(z_k, py)] = (rx0, rx1)
                        all_x.extend([rx0, rx1])
                        all_y.append(py)
                        all_z.append(z_k)

                if not zy_spans:
                    continue

                raw_annotations.append(
                    {
                        "reader": session_idx + 1,
                        "id": nod_id,
                        "bbox": {
                            "x_min": min(all_x),
                            "x_max": max(all_x),
                            "y_min": min(all_y),
                            "y_max": max(all_y),
                            "z_min": min(all_z),
                            "z_max": max(all_z),
                        },
                        "zy_spans": zy_spans,
                    }
                )

    clusters = []
    for ann in raw_annotations:
        b1 = ann["bbox"]
        placed = False
        for clust in clusters:
            b2 = clust["bbox"]
            if (
                b1["x_min"] <= b2["x_max"] + 5
                and b2["x_min"] <= b1["x_max"] + 5
                and b1["y_min"] <= b2["y_max"] + 5
                and b2["y_min"] <= b1["y_max"] + 5
                and b1["z_min"] <= b2["z_max"] + 1
                and b2["z_min"] <= b1["z_max"] + 1
            ):
                clust["members"].append(ann)
                for k_min, k_max in (("x_min", "x_max"), ("y_min", "y_max"), ("z_min", "z_max")):
                    b2[k_min] = min(b2[k_min], b1[k_min])
                    b2[k_max] = max(b2[k_max], b1[k_max])
                placed = True
                break
        if not placed:
            clusters.append({"bbox": dict(b1), "members": [ann]})

    nodules = []
    for c_idx, clust in enumerate(clusters):
        members = clust["members"]
        distinct_readers = {m["reader"] for m in members}
        if len(distinct_readers) < min_readers:
            continue
        voxel_votes = defaultdict(int)
        for m in members:
            reader_voxels = set()
            for (z_k, py), (rx0, rx1) in m["zy_spans"].items():
                for px in range(rx0, rx1 + 1):
                    reader_voxels.add((px, py, z_k))
            for vox_key in reader_voxels:
                voxel_votes[vox_key] += 1

        consensus_voxels = [v for v, count in voxel_votes.items() if count >= min_readers]
        if not consensus_voxels:
            continue

        axial_pts = defaultdict(list)
        zy_to_xs = defaultdict(list)
        zx_to_ys = defaultdict(list)
        all_x, all_y, all_z = [], [], []
        for px, py, pz in consensus_voxels:
            axial_pts[pz].append((px, py))
            zy_to_xs[(pz, py)].append(px)
            zx_to_ys[(pz, px)].append(py)
            all_x.append(px)
            all_y.append(py)
            all_z.append(pz)

        axial_bounds = {}
        for pz, pts in axial_pts.items():
            xs_p = [p[0] for p in pts]
            ys_p = [p[1] for p in pts]
            if (max(xs_p) - min(xs_p)) >= 2 and (max(ys_p) - min(ys_p)) >= 2:
                axial_bounds[pz] = (min(xs_p), max(xs_p), min(ys_p), max(ys_p))
        if not axial_bounds:
            continue

        coronal_z_spans = defaultdict(dict)
        sagittal_z_spans = defaultdict(dict)
        for (pz, py), xs_list in zy_to_xs.items():
            if pz in axial_bounds and (max(xs_list) - min(xs_list)) >= 2:
                coronal_z_spans[py][pz] = (min(xs_list), max(xs_list))
        for (pz, px), ys_list in zx_to_ys.items():
            if pz in axial_bounds and (max(ys_list) - min(ys_list)) >= 2:
                sagittal_z_spans[px][pz] = (min(ys_list), max(ys_list))

        coronal_bounds = {
            py: (
                min(s[0] for s in z_map.values()),
                max(s[1] for s in z_map.values()),
                min(z_map.keys()),
                max(z_map.keys()),
            )
            for py, z_map in coronal_z_spans.items()
        }
        sagittal_bounds = {
            px: (
                min(s[0] for s in z_map.values()),
                max(s[1] for s in z_map.values()),
                min(z_map.keys()),
                max(z_map.keys()),
            )
            for px, z_map in sagittal_z_spans.items()
        }

        reader_labels = ",".join(f"R{m['reader']}:{m['id']}" for m in members)
        nodules.append(
            {
                "id": f"Nodule_{c_idx + 1}[{reader_labels}]",
                "bbox": {
                    "x_min": min(all_x),
                    "x_max": max(all_x),
                    "y_min": min(all_y),
                    "y_max": max(all_y),
                    "z_min": min(all_z),
                    "z_max": max(all_z),
                },
                "axial_bounds": axial_bounds,
                "coronal_bounds": coronal_bounds,
                "sagittal_bounds": sagittal_bounds,
            }
        )
    return nodules


def nodules_from_trial_json(gt_json_str):
    """Fallback nodule bounds built from gt_nodules_json in _trials.csv if XML is unavailable."""
    if not gt_json_str or pd.isna(gt_json_str):
        return []
    try:
        items = json.loads(gt_json_str)
    except Exception:
        return []

    nodules = []
    for item in items:
        bb = item.get("bbox_vox")
        if not bb:
            continue
        x0, x1 = int(bb["x_min"]), int(bb["x_max"])
        y0, y1 = int(bb["y_min"]), int(bb["y_max"])
        z0, z1 = int(bb["z_min"]), int(bb["z_max"])
        nodules.append(
            {
                "id": item.get("id", "Nodule"),
                "bbox": bb,
                "axial_bounds": {z: (x0, x1, y0, y1) for z in range(z0, z1 + 1)},
                "coronal_bounds": {y: (x0, x1, z0, z1) for y in range(y0, y1 + 1)},
                "sagittal_bounds": {x: (y0, y1, z0, z1) for x in range(x0, x1 + 1)},
            }
        )
    return nodules


# -----------------------------------------------------------------------------
# EYELINK EDF / ASC PARSER & TIMESTAMP ALIGNMENT
# -----------------------------------------------------------------------------

class EyeLinkSessionData:
    """Stores 1000 Hz EyeLink samples (binocular or monocular) and per-trial sync anchors."""

    def __init__(self):
        self.timestamps = np.array([], dtype=np.float64)
        self.left_x = np.array([], dtype=np.float64)
        self.left_y = np.array([], dtype=np.float64)
        self.right_x = np.array([], dtype=np.float64)
        self.right_y = np.array([], dtype=np.float64)
        self.gaze_x = np.array([], dtype=np.float64)
        self.gaze_y = np.array([], dtype=np.float64)
        self.units_per_sec = 1000.0
        self.trial_anchors = {}
        self.eye_config = "UNKNOWN"
        self.source_label = "None"

    @property
    def loaded(self):
        return len(self.timestamps) > 0

    def _trial_time_scale(self, trial_idx):
        anc = self.trial_anchors[trial_idx]
        scale = self.units_per_sec
        if anc.get("edf_end") is not None and anc.get("csv_end") is not None:
            dt_csv = anc["csv_end"] - anc["csv_sync"]
            if dt_csv > 0.1:
                scale = (anc["edf_end"] - anc["edf_sync"]) / dt_csv
        return anc["edf_sync"], anc["csv_sync"], scale

    def map_global_to_edf_time(self, trial_idx, t_global):
        edf_sync, csv_sync, scale = self._trial_time_scale(trial_idx)
        return edf_sync + (t_global - csv_sync) * scale

    def get_eye_samples_in_window(self, trial_idx, t_global_start, t_global_end):
        """Return dict with 1000 Hz (x, y) arrays for 'left' and 'right' eyes in [t_start, t_end]."""
        empty = (np.array([]), np.array([]))
        if not self.loaded or trial_idx not in self.trial_anchors:
            return {"left": empty, "right": empty}

        t0_edf = self.map_global_to_edf_time(trial_idx, t_global_start)
        t1_edf = self.map_global_to_edf_time(trial_idx, t_global_end)
        i0 = int(np.searchsorted(self.timestamps, t0_edf, side="left"))
        i1 = int(np.searchsorted(self.timestamps, t1_edf, side="right"))
        if i1 <= i0:
            return {"left": empty, "right": empty}

        return {
            "left": (self.left_x[i0:i1], self.left_y[i0:i1]) if len(self.left_x) else empty,
            "right": (self.right_x[i0:i1], self.right_y[i0:i1]) if len(self.right_x) else empty,
        }

    def get_samples_in_window(self, trial_idx, t_global_start, t_global_end):
        """Backwards-compatible single-stream lookup."""
        if not self.loaded or trial_idx not in self.trial_anchors:
            return np.array([]), np.array([])
        t0_edf = self.map_global_to_edf_time(trial_idx, t_global_start)
        t1_edf = self.map_global_to_edf_time(trial_idx, t_global_end)
        i0 = int(np.searchsorted(self.timestamps, t0_edf, side="left"))
        i1 = int(np.searchsorted(self.timestamps, t1_edf, side="right"))
        if i1 <= i0:
            return np.array([]), np.array([])
        return self.gaze_x[i0:i1], self.gaze_y[i0:i1]

def _extract_trial_anchors_from_messages(messages):
    """
    Parse (timestamp, msg_text) pairs to build per-trial SYNCTIME / TRIAL_END anchors.
    Matches messages sent by scroll_wheel_test.py:
      TRIALID <int>
      SYNCTIME global_sec=<float>
      TRIAL_END global_sec=<float>
    """
    anchors = {}
    current_trial = None

    re_trial = re.compile(r"TRIALID\s+(\d+)")
    re_sync = re.compile(r"SYNCTIME\s+global_sec=([-+]?\d*\.?\d+)")
    re_end = re.compile(r"TRIAL_END\s+global_sec=([-+]?\d*\.?\d+)")

    for t_val, raw_msg in messages:
        msg = raw_msg.decode("utf-8", errors="ignore") if isinstance(raw_msg, bytes) else str(raw_msg)
        msg = msg.strip()

        m_tr = re_trial.search(msg)
        if m_tr:
            current_trial = int(m_tr.group(1))
            continue

        if current_trial is None:
            continue

        m_sync = re_sync.search(msg)
        if m_sync:
            anchors[current_trial] = {
                "edf_sync": float(t_val),
                "csv_sync": float(m_sync.group(1)),
                "edf_end": None,
                "csv_end": None,
            }
            continue

        m_end = re_end.search(msg)
        if m_end and current_trial in anchors:
            anchors[current_trial]["edf_end"] = float(t_val)
            anchors[current_trial]["csv_end"] = float(m_end.group(1))

    return anchors


def load_eyelink_asc(asc_path):
    """Parse an edf2asc-converted .asc file, preserving left and right eyes."""
    data = EyeLinkSessionData()
    times, lxs, lys, rxs, rys, messages = [], [], [], [], [], []
    is_bino = False
    mono_eye = "RIGHT"

    def _parse_val(tok):
        if tok == ".":
            return np.nan
        v = float(tok)
        return np.nan if (v <= EYELINK_MISSING_THRESHOLD or v >= 1e5) else v

    with open(asc_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("SAMPLES"):
                has_l, has_r = "LEFT" in line, "RIGHT" in line
                is_bino = has_l and has_r
                if not is_bino:
                    mono_eye = "LEFT" if has_l else "RIGHT"
            elif line.startswith("MSG"):
                parts = line.split(None, 2)
                if len(parts) >= 3:
                    try:
                        messages.append((float(parts[1]), parts[2]))
                    except ValueError:
                        pass
            elif line[0].isdigit():
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        t_ms = float(parts[0])
                        if is_bino and len(parts) >= 6:
                            lx, ly = _parse_val(parts[1]), _parse_val(parts[2])
                            rx, ry = _parse_val(parts[4]), _parse_val(parts[5])
                        else:
                            x0, y0 = _parse_val(parts[1]), _parse_val(parts[2])
                            if mono_eye == "LEFT":
                                lx, ly, rx, ry = x0, y0, np.nan, np.nan
                            else:
                                lx, ly, rx, ry = np.nan, np.nan, x0, y0
                        times.append(t_ms)
                        lxs.append(lx)
                        lys.append(ly)
                        rxs.append(rx)
                        rys.append(ry)
                    except ValueError:
                        continue

    if times:
        data.timestamps = np.asarray(times, dtype=np.float64)
        data.left_x = np.asarray(lxs, dtype=np.float64)
        data.left_y = np.asarray(lys, dtype=np.float64)
        data.right_x = np.asarray(rxs, dtype=np.float64)
        data.right_y = np.asarray(rys, dtype=np.float64)
        data.gaze_x = np.where(np.isfinite(data.right_x), data.right_x, data.left_x)
        data.gaze_y = np.where(np.isfinite(data.right_y), data.right_y, data.left_y)
        data.eye_config = "BINOCULAR" if is_bino else mono_eye
        data.units_per_sec = 1000.0
        data.trial_anchors = _extract_trial_anchors_from_messages(messages)
        data.source_label = f"ASC ({os.path.basename(asc_path)})"
    return data


def load_eyelink_edf(edf_path):
    """Parse binary .edf via eyelinkio, preserving both left and right eye streams."""
    data = EyeLinkSessionData()
    if eyelinkio is None:
        print("[WARN] eyelinkio not installed; skipping .edf (pass an .asc file or `pip install eyelinkio`).")
        return data

    edf = eyelinkio.read_edf(str(edf_path))
    info = edf["info"]
    fields = list(info.get("sample_fields") or info.get("ch_names") or [])
    samples = np.asarray(edf["samples"])

    if samples.ndim == 2 and len(fields) > 0:
        if samples.shape[0] != len(fields) and samples.shape[1] == len(fields):
            samples = samples.T

    if "times" in edf and edf["times"] is not None:
        ts = np.asarray(edf["times"], dtype=np.float64)
    elif "times" in fields:
        ts = np.asarray(samples[fields.index("times")], dtype=np.float64)
    elif "time" in fields:
        ts = np.asarray(samples[fields.index("time")], dtype=np.float64)
    else:
        sfreq = float(info.get("sfreq", 1000.0))
        ts = np.arange(samples.shape[1], dtype=np.float64) / sfreq

    if len(ts) > 2:
        med_dt = float(np.median(np.diff(ts[: min(2000, len(ts))])))
        data.units_per_sec = 1.0 if med_dt < 0.05 else 1000.0

    field_map = {str(f).lower(): idx for idx, f in enumerate(fields)}

    def _get_pair(candidates):
        for xk, yk in candidates:
            if xk in field_map and yk in field_map:
                x_arr = np.asarray(samples[field_map[xk]], dtype=np.float64).copy()
                y_arr = np.asarray(samples[field_map[yk]], dtype=np.float64).copy()
                bad = (
                    (~np.isfinite(x_arr))
                    | (~np.isfinite(y_arr))
                    | (x_arr <= EYELINK_MISSING_THRESHOLD)
                    | (y_arr <= EYELINK_MISSING_THRESHOLD)
                    | (x_arr >= 1e5)
                    | (y_arr >= 1e5)
                )
                x_arr[bad] = np.nan
                y_arr[bad] = np.nan
                return x_arr, y_arr
        return None, None

    rx, ry = _get_pair([("xpos_right", "ypos_right"), ("gx_right", "gy_right"), ("x_right", "y_right")])
    lx, ly = _get_pair([("xpos_left", "ypos_left"), ("gx_left", "gy_left"), ("x_left", "y_left")])
    mx, my = _get_pair([("xpos", "ypos"), ("gx", "gy"), ("x", "y")])

    eye_cfg = str(info.get("eye", "UNKNOWN")).upper()
    if rx is None and lx is None and mx is not None:
        if "LEFT" in eye_cfg:
            lx, ly = mx, my
        else:
            rx, ry = mx, my

    if rx is None and lx is None:
        print(f"[WARN] Could not find gaze channels in EDF. Available fields: {fields}")
        return data

    nan_arr = np.full(len(ts), np.nan, dtype=np.float64)
    data.left_x = lx if lx is not None else nan_arr.copy()
    data.left_y = ly if ly is not None else nan_arr.copy()
    data.right_x = rx if rx is not None else nan_arr.copy()
    data.right_y = ry if ry is not None else nan_arr.copy()

    if rx is not None:
        gx, gy = rx.copy(), ry.copy()
        if lx is not None:
            bad = ~np.isfinite(gx)
            gx[bad] = lx[bad]
            gy[bad] = ly[bad]
    else:
        gx, gy = lx.copy(), ly.copy()

    messages = []
    discrete = edf.get("discrete", {})
    raw_msgs = discrete.get("messages", [])
    if len(raw_msgs) > 0:
        if hasattr(raw_msgs, "dtype") and raw_msgs.dtype.names:
            names = list(raw_msgs.dtype.names)
            t_col = next((c for c in ("stime", "time", "t") if c in names), names[0])
            m_col = next((c for c in ("msg", "message", "text") if c in names), names[1])
            for row in raw_msgs:
                messages.append((float(row[t_col]), row[m_col]))
        else:
            for item in raw_msgs:
                if len(item) >= 2:
                    messages.append((float(item[0]), item[1]))

    data.timestamps = ts
    data.gaze_x = gx
    data.gaze_y = gy
    data.eye_config = eye_cfg
    data.trial_anchors = _extract_trial_anchors_from_messages(messages)
    data.source_label = f"EDF ({os.path.basename(edf_path)})"
    print(f"[INFO] EDF fields={fields} | eye={eye_cfg} | units_per_sec={data.units_per_sec}")
    return data


def load_eyelink_file(path):
    if not path or not os.path.exists(path):
        return EyeLinkSessionData()
    ext = Path(path).suffix.lower()
    if ext == ".asc":
        return load_eyelink_asc(path)
    if ext == ".edf":
        return load_eyelink_edf(path)
    print(f"[WARN] Unrecognized EyeLink file extension: {path}")
    return EyeLinkSessionData()


# -----------------------------------------------------------------------------
# FRAME RECONSTRUCTION RENDERER
# -----------------------------------------------------------------------------

class TrialReplayer:
    """Deterministically renders every frame of a single trial onto an OpenCV canvas."""

    def __init__(self, trial_row, telemetry_df, root_dir, xml_dir, eyelink_data):
        self.trial_row = trial_row
        self.df = telemetry_df.reset_index(drop=True)
        self.eyelink = eyelink_data

        self.trial_idx = int(trial_row["trial_idx"])
        self.patient_id = str(trial_row["patient_id"])
        self.series_uid = str(trial_row.get("series_uid", "")).strip()
        self.win_w = safe_int(trial_row.get("win_width_px"), 1024)
        self.win_h = safe_int(trial_row.get("win_height_px"), 768)
        self.fps = safe_float(trial_row.get("measured_fps"), 60.0) or 60.0
        self.invert = safe_bool(trial_row.get("photometric_invert"), False)

        # Load DICOM volume
        series_files, patient_dir = find_series_files(root_dir, self.patient_id, self.series_uid)
        self.vol, self.spacing, self.origin, self.ds0, self.sop_to_z = build_volume(series_files)
        self.Z, self.Y, self.X = self.vol.shape

        # Load ground-truth nodules (prefer exact XML contours; fall back to CSV JSON bbox)
        xml_files = find_xml_files(patient_dir, root_dir, xml_dir, self.series_uid, self.sop_to_z)
        if xml_files:
            self.nodules = parse_lidc_xml(xml_files, self.sop_to_z)
            self.nodule_source = "XML"
        else:
            self.nodules = nodules_from_trial_json(trial_row.get("gt_nodules_json"))
            self.nodule_source = "CSV JSON bbox"

        # Precompute static UI button geometry in PsychoPy pixel coords
        btn_x = self.win_w / 2.0 - BTN_W / 2.0 - 15.0
        btn_y0 = self.win_h / 2.0 - 40.0
        self.preset_buttons = []
        entries = [(f"{i + 1}  {name}", name) for i, (name, _, _) in enumerate(PRESETS)]
        entries.append(("0  File default", "File default"))
        for i, (label, name) in enumerate(entries):
            self.preset_buttons.append((label, name, btn_x, btn_y0 - i * (BTN_H + BTN_GAP)))

        action_y0 = 30.0
        self.action_buttons = [
            ("Confirm Guess", "confirm_guess", btn_x, action_y0),
            ("No Nodule", "no_nodule", btn_x, action_y0 - (BTN_H + BTN_GAP + 4)),
        ]
    def _draw_gaze_trail(self, canvas, gx_arr, gy_arr, trail_bgr_scale, circle_bgr, tag=None):
        """Draw a fading 1000 Hz gaze trail + circle. Returns ((x, y), count) or None."""
        valid_pts = [
            (int(round(x)), int(round(y)))
            for x, y in zip(gx_arr, gy_arr)
            if is_valid_gaze(x, y)
        ]
        if not valid_pts:
            return None
        n_pts = len(valid_pts)
        step = max(1, n_pts // 60)
        sampled = valid_pts[::step]
        if sampled[-1] != valid_pts[-1]:
            sampled.append(valid_pts[-1])
        for k in range(1, len(sampled)):
            alpha = k / float(len(sampled))
            col = tuple(int(c * alpha) for c in trail_bgr_scale)
            cv2.line(canvas, sampled[k - 1], sampled[k], col, 2, cv2.LINE_AA)
        latest = valid_pts[-1]
        cv2.circle(canvas, latest, 9, circle_bgr, 2, cv2.LINE_AA)
        cv2.circle(canvas, latest, 2, circle_bgr, -1, cv2.LINE_AA)
        if tag:
            cv2.putText(
                canvas, tag, (latest[0] + 11, latest[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, circle_bgr, 1, cv2.LINE_AA
            )
        return latest, n_pts
    

    def _get_ct_slice_cv(self, plane, cx, cy, cz):
        """
        Return 2D HU array oriented for OpenCV (row 0 = top of screen).
        Inverse of PsychoPy flip logic:
          - axial: unflipped (y=0 anterior at top)
          - coronal / sagittal: flipud (z=0 inferior at bottom)
        """
        cx = int(np.clip(cx, 0, self.X - 1))
        cy = int(np.clip(cy, 0, self.Y - 1))
        cz = int(np.clip(cz, 0, self.Z - 1))
        if plane == "axial":
            return self.vol[cz, :, :]
        if plane == "coronal":
            return np.flipud(self.vol[:, cy, :])
        return np.flipud(self.vol[:, :, cx])

    def _voxel_to_cv(self, vx, vy, vz, plane, cursor, img_pos, img_size):
        """Map a 3D voxel to OpenCV canvas (x, y) if it intersects the active slice."""
        cx_v, cy_v, cz_v = cursor
        if plane == "axial":
            if int(round(vz)) != cz_v:
                return None
            u = (vx + 0.5) / self.X
            v = 1.0 - (vy + 0.5) / self.Y
        elif plane == "coronal":
            if int(round(vy)) != cy_v:
                return None
            u = (vx + 0.5) / self.X
            v = (vz + 0.5) / self.Z
        else:  # sagittal
            if int(round(vx)) != cx_v:
                return None
            u = (vy + 0.5) / self.Y
            v = (vz + 0.5) / self.Z

        px = (u - 0.5) * img_size[0] + img_pos[0]
        py = (v - 0.5) * img_size[1] + img_pos[1]
        return psychopy_to_cv(px, py, self.win_w, self.win_h)

    def render_frame(
        self,
        idx,
        force_truth_overlay=False,
        show_edf_gaze=True,
        show_csv_gaze=True,
        show_debug_hud=True,
        edf_trail_sec=0.15,
        eye_mode="both",
    ):
        """Render frame `idx` from telemetry_df into a BGR uint8 OpenCV image."""
        row = self.df.iloc[idx]
        canvas = np.zeros((self.win_h, self.win_w, 3), dtype=np.uint8)

        phase = str(row["phase"])
        plane = str(row["plane"])
        cx_v = safe_int(row["cursor_x"], self.X // 2)
        cy_v = safe_int(row["cursor_y"], self.Y // 2)
        cz_v = safe_int(row["cursor_z"], self.Z // 2)
        cursor = (cx_v, cy_v, cz_v)

        wl_w = max(1.0, safe_float(row["wl_width"], 1600.0))
        wl_c = safe_float(row["wl_center"], -600.0)
        wl_preset = str(row.get("wl_preset", ""))
        zoom = safe_float(row["zoom"], 1.0)
        img_pos = (safe_float(row["img_pos_px_x"], 0.0), safe_float(row["img_pos_px_y"], 0.0))
        img_size = (safe_float(row["img_width_px"], 512.0), safe_float(row["img_height_px"], 512.0))
        show_truth_live = safe_bool(row.get("show_truth"), False)

        # 1. Render CT slice with exact Window/Level + affine zoom/pan placement
        raw_slice = self._get_ct_slice_cv(plane, cx_v, cy_v, cz_v)
        low, high = wl_c - wl_w / 2.0, wl_c + wl_w / 2.0
        norm = (np.clip(raw_slice, low, high) - low) / (high - low)
        if self.invert:
            norm = 1.0 - norm
        gray_u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
        slice_bgr = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)

        src_h, src_w = raw_slice.shape
        cv_cx, cv_cy = psychopy_to_cv(img_pos[0], img_pos[1], self.win_w, self.win_h)
        scale_x = img_size[0] / float(src_w)
        scale_y = img_size[1] / float(src_h)
        tx = cv_cx - img_size[0] / 2.0
        ty = cv_cy - img_size[1] / 2.0
        affine_m = np.array([[scale_x, 0.0, tx], [0.0, scale_y, ty]], dtype=np.float32)

        cv2.warpAffine(
            slice_bgr,
            affine_m,
            (self.win_w, self.win_h),
            dst=canvas,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        # 2. Ground-truth nodule overlays
        # Solid purple if participant actually had 't' ON; dashed/thin yellow if forced in replay
        if show_truth_live or force_truth_overlay:
            box_color = psychopy_rgb_to_bgr([0.5, 0.0, 1.0]) if show_truth_live else (0, 220, 220)
            thickness = 2 if show_truth_live else 1
            for nod in self.nodules:
                if plane == "axial" and cz_v in nod["axial_bounds"]:
                    x0, x1, y0, y1 = nod["axial_bounds"][cz_v]
                    p1 = self._voxel_to_cv(x0 - 4, y0 - 4, cz_v, plane, cursor, img_pos, img_size)
                    p2 = self._voxel_to_cv(x1 + 4, y1 + 4, cz_v, plane, cursor, img_pos, img_size)
                elif plane == "coronal" and cy_v in nod["coronal_bounds"]:
                    x0, x1, z0, z1 = nod["coronal_bounds"][cy_v]
                    p1 = self._voxel_to_cv(x0 - 4, cy_v, z0, plane, cursor, img_pos, img_size)
                    p2 = self._voxel_to_cv(x1 + 4, cy_v, z1, plane, cursor, img_pos, img_size)
                elif plane == "sagittal" and cx_v in nod["sagittal_bounds"]:
                    y0, y1, z0, z1 = nod["sagittal_bounds"][cx_v]
                    p1 = self._voxel_to_cv(cx_v, y0 - 4, z0, plane, cursor, img_pos, img_size)
                    p2 = self._voxel_to_cv(cx_v, y1 + 4, z1, plane, cursor, img_pos, img_size)
                else:
                    continue

                if p1 is not None and p2 is not None:
                    rx0, ry0 = int(round(min(p1[0], p2[0]))), int(round(min(p1[1], p2[1])))
                    rx1, ry1 = int(round(max(p1[0], p2[0]))), int(round(max(p1[1], p2[1])))
                    cv2.rectangle(canvas, (rx0, ry0), (rx1, ry1), box_color, thickness, cv2.LINE_AA)

        # 3. Participant guess marker (purple ring + center dot)
        guess_active = safe_bool(row.get("guess_active"), False)
        if guess_active:
            gx_v = safe_int(row.get("guess_vx"))
            gy_v = safe_int(row.get("guess_vy"))
            gz_v = safe_int(row.get("guess_vz"))
            if gx_v is not None and gy_v is not None and gz_v is not None:
                gp = self._voxel_to_cv(gx_v, gy_v, gz_v, plane, cursor, img_pos, img_size)
                if gp is not None:
                    g_col = psychopy_rgb_to_bgr([0.5, 0.0, 1.0])
                    ring_r = max(8, int(round(12 * zoom)))
                    center_pt = (int(round(gp[0])), int(round(gp[1])))
                    cv2.circle(canvas, center_pt, ring_r, g_col, 2, cv2.LINE_AA)
                    cv2.circle(canvas, center_pt, 3, g_col, -1, cv2.LINE_AA)

        # 4. Right-side UI buttons (matches live phase visibility)
        if phase == "search":
            for label, name, bx, by in self.preset_buttons:
                active = name == wl_preset
                fill = psychopy_rgb_to_bgr([-0.1, 0.2, 0.6] if active else [-0.6, -0.6, -0.6])
                self._draw_button(canvas, bx, by, BTN_W, BTN_H, label, fill, (255, 255, 255))
        else:
            for label, action_name, bx, by in self.action_buttons:
                if action_name == "confirm_guess":
                    if guess_active:
                        fill = psychopy_rgb_to_bgr([-0.2, 0.5, -0.2])
                        txt_c = (255, 255, 255)
                    else:
                        fill = psychopy_rgb_to_bgr([-0.75, -0.75, -0.75])
                        txt_c = psychopy_rgb_to_bgr([-0.3, -0.3, -0.3])
                else:
                    fill = psychopy_rgb_to_bgr([0.5, -0.2, -0.2])
                    txt_c = (255, 255, 255)
                self._draw_button(canvas, bx, by, BTN_W, BTN_H + 4, label, fill, txt_c)

        # 5. Top-left live displayInfo text
        plane_total = {"axial": self.Z, "coronal": self.Y, "sagittal": self.X}[plane]
        active_slice_1 = cursor[AXIS[plane]] + 1
        info_lines = [
            f"{plane[0].upper()} {active_slice_1}/{plane_total}",
            "[SEARCH] Press SPACE to decide" if phase == "search" else "[DECISION] Click image to mark",
        ]
        if guess_active and safe_int(row.get("guess_vx")) is not None:
            info_lines.append(
                f"Guess: Voxel ({safe_int(row['guess_vx'])}, {safe_int(row['guess_vy'])}, Slice {safe_int(row['guess_vz']) + 1})"
            )
        txt_col = psychopy_rgb_to_bgr([-0.2, -0.2, -0.2])
        for li, line in enumerate(info_lines):
            cv2.putText(canvas, line, (18, 28 + li * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, txt_col, 1, cv2.LINE_AA)

        # 6. Mouse cursor (visible during decision phase or when logged in search)
        m_px_x = safe_float(row.get("mouse_px_x"))
        m_px_y = safe_float(row.get("mouse_px_y"))
        if m_px_x is not None and m_px_y is not None:
            mx, my = psychopy_to_cv(m_px_x, m_px_y, self.win_w, self.win_h)
            mx_i, my_i = int(round(mx)), int(round(my))
            # Draw simple white arrow cursor with black outline
            arrow = np.array(
                [[mx_i, my_i], [mx_i, my_i + 18], [mx_i + 5, my_i + 14], [mx_i + 12, my_i + 14]],
                dtype=np.int32,
            )
            cv2.fillPoly(canvas, [arrow], (255, 255, 255))
            cv2.polylines(canvas, [arrow], True, (0, 0, 0), 1, cv2.LINE_AA)

        # 7. EyeLink 1000 Hz EDF/ASC Gaze Trail(s)
        # Left = Blue/Cyan ('L'), Right = Green ('R'), Avg = Yellow ('AVG')
        edf_status = "EDF: N/A"
        t_global = safe_float(row.get("global_time_sec"), 0.0)
        if show_edf_gaze and self.eyelink.loaded:
            if self.trial_idx in self.eyelink.trial_anchors:
                eye_win = self.eyelink.get_eye_samples_in_window(
                    self.trial_idx, t_global - edf_trail_sec, t_global
                )
                lx_a, ly_a = eye_win["left"]
                rx_a, ry_a = eye_win["right"]
                parts = []

                if eye_mode in ("both", "left"):
                    res_l = self._draw_gaze_trail(
                        canvas, lx_a, ly_a, (255, 160, 0), (255, 200, 50),
                        tag="L" if eye_mode == "both" else None,
                    )
                    parts.append(f"L:{res_l[0]}" if res_l else "L:MISS")

                if eye_mode in ("both", "right"):
                    res_r = self._draw_gaze_trail(
                        canvas, rx_a, ry_a, (80, 255, 80), (0, 255, 100),
                        tag="R" if eye_mode == "both" else None,
                    )
                    parts.append(f"R:{res_r[0]}" if res_r else "R:MISS")

                if eye_mode == "avg":
                    if len(lx_a) == len(rx_a) and len(lx_a) > 0:
                        both_ok = np.isfinite(lx_a) & np.isfinite(rx_a)
                        ax = np.where(both_ok, 0.5 * (lx_a + rx_a), np.where(np.isfinite(rx_a), rx_a, lx_a))
                        ay = np.where(both_ok, 0.5 * (ly_a + ry_a), np.where(np.isfinite(ry_a), ry_a, ly_a))
                    else:
                        ax, ay = (rx_a, ry_a) if len(rx_a) else (lx_a, ly_a)
                    res_a = self._draw_gaze_trail(canvas, ax, ay, (0, 220, 255), (0, 255, 255), tag="AVG")
                    parts.append(f"AVG:{res_a[0]}" if res_a else "AVG:MISS")

                edf_status = "EDF " + " ".join(parts)
            else:
                edf_status = f"EDF: No SYNCTIME for Trial {self.trial_idx}"

        # 8. CSV-Polled / Backfilled Gaze Crosshair(s)
        # Left = Orange +, Right = Red +, Avg/Legacy = Red +
        csv_gaze_status = "CSV: MISSING"
        if show_csv_gaze:
            has_bino_csv = ("gaze_left_px_x" in row.index) and ("gaze_right_px_x" in row.index)
            if has_bino_csv:
                c_lx, c_ly = safe_float(row.get("gaze_left_px_x")), safe_float(row.get("gaze_left_px_y"))
                c_rx, c_ry = safe_float(row.get("gaze_right_px_x")), safe_float(row.get("gaze_right_px_y"))
                c_parts = []
                if eye_mode in ("both", "left") and is_valid_gaze(c_lx, c_ly):
                    pt_l = (int(round(c_lx)), int(round(c_ly)))
                    cv2.drawMarker(canvas, pt_l, (0, 140, 255), cv2.MARKER_CROSS, 16, 2)
                    c_parts.append(f"L:{pt_l}")
                if eye_mode in ("both", "right") and is_valid_gaze(c_rx, c_ry):
                    pt_r = (int(round(c_rx)), int(round(c_ry)))
                    cv2.drawMarker(canvas, pt_r, (60, 60, 255), cv2.MARKER_CROSS, 16, 2)
                    c_parts.append(f"R:{pt_r}")
                if eye_mode == "avg":
                    cgx, cgy = safe_float(row.get("gaze_px_x")), safe_float(row.get("gaze_px_y"))
                    if is_valid_gaze(cgx, cgy):
                        pt_a = (int(round(cgx)), int(round(cgy)))
                        cv2.drawMarker(canvas, pt_a, (60, 60, 255), cv2.MARKER_CROSS, 18, 2)
                        c_parts.append(f"AVG:{pt_a}")
                if c_parts:
                    csv_gaze_status = "CSV " + " ".join(c_parts)
            else:
                cgx, cgy = safe_float(row.get("gaze_px_x")), safe_float(row.get("gaze_px_y"))
                if is_valid_gaze(cgx, cgy):
                    pt = (int(round(cgx)), int(round(cgy)))
                    cv2.drawMarker(canvas, pt, (60, 60, 255), cv2.MARKER_CROSS, 18, 2)
                    csv_gaze_status = f"CSV: {pt}"

        # 9. Verification / Debug HUD bar along bottom
        if show_debug_hud:
            self._draw_debug_hud(canvas, idx, row, edf_status, csv_gaze_status, force_truth_overlay)

        return canvas

    def _draw_button(self, canvas, bx_pp, by_pp, w, h, label, fill_bgr, text_bgr):
        cx, cy = psychopy_to_cv(bx_pp, by_pp, self.win_w, self.win_h)
        x0, y0 = int(round(cx - w / 2.0)), int(round(cy - h / 2.0))
        x1, y1 = int(round(cx + w / 2.0)), int(round(cy + h / 2.0))
        cv2.rectangle(canvas, (x0, y0), (x1, y1), fill_bgr, -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (255, 255, 255), 1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        tx = int(round(cx - tw / 2.0))
        ty = int(round(cy + th / 2.0))
        cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, text_bgr, 1, cv2.LINE_AA)

    def _draw_debug_hud(self, canvas, idx, row, edf_status, csv_gaze_status, force_truth_overlay):
        bar_h = 62
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, self.win_h - bar_h), (self.win_w, self.win_h), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)

        t_trial = safe_float(row.get("trial_time_sec"), 0.0)
        wl_w = safe_float(row.get("wl_width"), 0.0)
        wl_c = safe_float(row.get("wl_center"), 0.0)
        zoom = safe_float(row.get("zoom"), 1.0)
        drag_mode = str(row.get("drag_mode", "none"))
        events = "" if pd.isna(row.get("events")) else str(row.get("events"))
        nod_on_slice = safe_bool(row.get("nodule_on_current_slice"), False)
        outcome = str(self.trial_row.get("outcome", ""))

        line1 = (
            f"Trial {self.trial_idx} | {self.patient_id} | Frame {idx + 1}/{len(self.df)} | "
            f"t={t_trial:.2f}s | W/L={wl_w:.0f}/{wl_c:.0f} | Zoom={zoom:.2f}x | Drag={drag_mode}"
        )
        line2 = (
            f"{edf_status}   |   {csv_gaze_status}   |   "
            f"NoduleOnSlice={'YES' if nod_on_slice else 'no'}   |   Outcome: {outcome}"
        )
        if force_truth_overlay:
            line2 += f"   |   GT({self.nodule_source})"

        cv2.putText(
            canvas, line1, (12, self.win_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 235, 235), 1, cv2.LINE_AA
        )
        cv2.putText(
            canvas, line2, (12, self.win_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 230, 255), 1, cv2.LINE_AA
        )

        # Highlight live events banner above the HUD bar
        if events:
            banner_txt = f"EVENT: {events}"
            (bw, bh), _ = cv2.getTextSize(banner_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(
                canvas, (12, self.win_h - bar_h - bh - 16), (26 + bw, self.win_h - bar_h - 4), (0, 90, 200), -1
            )
            cv2.putText(
                canvas,
                banner_txt,
                (18, self.win_h - bar_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )


# -----------------------------------------------------------------------------
# PLAYBACK & VIDEO EXPORT CONTROLLERS
# -----------------------------------------------------------------------------

def export_trial_mp4(replayer, out_path, force_truth=True, show_edf=True, show_csv=True, show_hud=True, eye_mode = "both"):
    """Render every frame of a trial directly to an MP4 video file."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, replayer.fps, (replayer.win_w, replayer.win_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

    n_frames = len(replayer.df)
    print(f"[EXPORT] Trial {replayer.trial_idx} ({replayer.patient_id}): {n_frames} frames @ {replayer.fps:.2f} fps -> {out_path}")
    t0 = time.time()
    for i in range(n_frames):
        frame = replayer.render_frame(
            i,
            force_truth_overlay=force_truth,
            show_edf_gaze=show_edf,
            show_csv_gaze=show_csv,
            show_debug_hud=show_hud,
            eye_mode=eye_mode
        )
        writer.write(frame)
        if (i + 1) % 200 == 0 or (i + 1) == n_frames:
            elapsed = time.time() - t0
            print(f"  rendered {i + 1}/{n_frames} frames ({elapsed:.1f}s)")
    writer.release()
    print(f"[DONE] Saved {out_path}")


def run_interactive_player(replayers, start_idx=0, initial_eye_mode="both"):
    """Interactive OpenCV player with scrubbing trackbar, stepping, speed control, and toggles."""
    eye_modes = ["both", "right", "left", "avg"]
    eye_mode_idx = eye_modes.index(initial_eye_mode) if initial_eye_mode in eye_modes else 0
    cur_t = start_idx
    playing = True
    speed_levels = [0.25, 0.5, 1.0, 2.0]
    speed_idx = 2  # 1.0x
    force_truth = True
    show_edf = True
    show_csv = True
    show_hud = True

    win_name = "HFAN CT Eye-Tracking Replay"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    state_box = {"frame_idx": 0, "programmatic_seek": False}

    def on_trackbar(val):
        if not state_box["programmatic_seek"]:
            state_box["frame_idx"] = val

    def attach_trial(t_i):
        rp = replayers[t_i]
        state_box["frame_idx"] = 0
        cv2.resizeWindow(win_name, min(rp.win_w, 1600), min(rp.win_h, 950))
        cv2.createTrackbar("Frame", win_name, 0, max(1, len(rp.df) - 1), on_trackbar)
        print(
            f"\n[PLAY] Trial {rp.trial_idx} ({rp.patient_id}) | {len(rp.df)} frames | "
            f"Gaze source: {rp.eyelink.source_label}"
        )

    attach_trial(cur_t)

    print(
        "\nControls:\n"
        "  SPACE       Play / Pause\n"
        "  , / .       Step -1 / +1 frame (or A / D)\n"
        "  [ / ]       Decrease / Increase playback speed (0.25x - 2x)\n"
        "  B           Cycle eye mode (BOTH / RIGHT / LEFT / AVG)\n"
        "  T           Toggle forced Ground-Truth nodule overlay\n"
        "  E / G       Toggle 1000 Hz EDF trail / CSV gaze crosshair\n"
        "  H           Toggle bottom debug HUD\n"
        "  N / P       Next / Previous trial\n"
        "  Q / ESC     Quit\n"
    )

    last_step_time = time.perf_counter()

    while True:
        rp = replayers[cur_t]
        n_frames = len(rp.df)
        f_idx = int(np.clip(state_box["frame_idx"], 0, n_frames - 1))

        frame = rp.render_frame(
            f_idx,
            force_truth_overlay=force_truth,
            show_edf_gaze=show_edf,
            show_csv_gaze=show_csv,
            show_debug_hud=show_hud,
            eye_mode=eye_modes[eye_mode_idx]
        )

        # Draw compact playback status badge at top-center
        status_str = f"{'PLAY' if playing else 'PAUSED'} {speed_levels[speed_idx]}x | EYE: {eye_modes[eye_mode_idx].upper()}"
        cv2.putText(
            frame, status_str, (rp.win_w // 2 - 110, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 1, cv2.LINE_AA
        )

        cv2.imshow(win_name, frame)
        state_box["programmatic_seek"] = True
        cv2.setTrackbarPos("Frame", win_name, f_idx)
        state_box["programmatic_seek"] = False

        # Respect original frame timing (dt_sec) scaled by playback speed
        if playing:
            dt_frame = safe_float(rp.df.iloc[f_idx].get("dt_sec"), 1.0 / rp.fps)
            if dt_frame is None or dt_frame <= 0 or dt_frame > 0.5:
                dt_frame = 1.0 / rp.fps
            target_dt = dt_frame / speed_levels[speed_idx]
            elapsed = time.perf_counter() - last_step_time
            wait_ms = max(1, int((target_dt - elapsed) * 1000))
        else:
            wait_ms = 30

        key = cv2.waitKey(wait_ms) & 0xFF
        if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
            break

        if key in (27, ord("q"), ord("Q")):
            break
        elif key == ord(" "):
            playing = not playing
            last_step_time = time.perf_counter()
        elif key in (ord(","), ord("a"), ord("A")):
            playing = False
            state_box["frame_idx"] = max(0, f_idx - 1)
        elif key in (ord("."), ord("d"), ord("D")):
            playing = False
            state_box["frame_idx"] = min(n_frames - 1, f_idx + 1)
        elif key == ord("["):
            speed_idx = max(0, speed_idx - 1)
        elif key == ord("]"):
            speed_idx = min(len(speed_levels) - 1, speed_idx + 1)
        elif key in (ord("t"), ord("T")):
            force_truth = not force_truth
        elif key in (ord("e"), ord("E")):
            show_edf = not show_edf
        elif key in (ord("g"), ord("G")):
            show_csv = not show_csv
        elif key in (ord("h"), ord("H")):
            show_hud = not show_hud
        elif key in (ord("n"), ord("N")) and cur_t < len(replayers) - 1:
            cur_t += 1
            attach_trial(cur_t)
            last_step_time = time.perf_counter()
        elif key in (ord("p"), ord("P")) and cur_t > 0:
            cur_t -= 1
            attach_trial(cur_t)
            last_step_time = time.perf_counter()
        elif key in (ord("b"), ord("B")):
            eye_mode_idx = (eye_mode_idx + 1) % len(eye_modes)
        elif playing:
            now = time.perf_counter()
            if f_idx + 1 < n_frames:
                state_box["frame_idx"] = f_idx + 1
                last_step_time = now
            else:
                playing = False

    cv2.destroyAllWindows()


# -----------------------------------------------------------------------------
# CLI ENTRYPOINT
# -----------------------------------------------------------------------------

def resolve_session_files(stem_or_trials):
    """Accept either a session stem or a *_trials.csv path and locate matching files."""
    p = str(stem_or_trials)
    if p.endswith("_trials.csv"):
        stem = p[: -len("_trials.csv")]
    elif p.endswith("_telemetry.csv"):
        stem = p[: -len("_telemetry.csv")]
    else:
        stem = p

    trials_csv = f"{stem}_trials.csv"
    telemetry_csv = f"{stem}_telemetry.csv"
    if not os.path.exists(trials_csv):
        raise FileNotFoundError(f"Trials CSV not found: {trials_csv}")
    if not os.path.exists(telemetry_csv):
        raise FileNotFoundError(f"Telemetry CSV not found: {telemetry_csv}")

    edf_auto = None
    for cand in (f"{stem}.edf", f"{stem}.asc"):
        if os.path.exists(cand):
            edf_auto = cand
            break
    return trials_csv, telemetry_csv, edf_auto


def main():
    parser = argparse.ArgumentParser(
        description="Replay & verify PsychoPy 3D Lung CT + EyeLink experiment sessions."
    )
    parser.add_argument(
        "session",
        help="Path to session stem OR *_trials.csv (e.g., data/123456_scroll_wheel_test_2026-11-30_trials.csv)",
    )
    parser.add_argument(
        "--edf",
        default=None,
        help="Optional explicit path to .edf or .asc file (auto-detected next to CSV if omitted)",
    )
    parser.add_argument(
        "--root-dir",
        default=r"C:\Users\Public\Downloads\lidc_idri",
        help="Root directory containing LIDC-IDRI-* patient folders",
    )
    parser.add_argument(
        "--xml-dir",
        default=os.path.join(os.path.expanduser("~"), "Downloads", "lidc_idri", "tcia-lidc-xml"),
        help="Directory containing tcia-lidc-xml annotation files",
    )
    parser.add_argument(
        "--trial",
        type=int,
        default=None,
        help="Specific 1-based trial_idx to load (default: load all trials in session)",
    )
    parser.add_argument(
        "--export-dir",
        default=None,
        help="Export trials to MP4 files in this directory instead of opening the interactive player",
    )
    parser.add_argument(
        "--no-truth",
        action="store_true",
        help="In export mode, only show ground-truth boxes when the participant actually pressed 't'",
    )
    parser.add_argument(
    "--eye-mode",
    choices=["both", "right", "left", "avg"],
    default="both",
    help="Initial eye display mode (press B during playback to cycle)",
    )
    args = parser.parse_args()

    trials_csv, telemetry_csv, edf_auto = resolve_session_files(args.session)
    eyelink_path = args.edf or edf_auto

    print(f"[LOAD] Trials CSV:    {trials_csv}")
    print(f"[LOAD] Telemetry CSV: {telemetry_csv}")
    eyelink_data = load_eyelink_file(eyelink_path)
    if eyelink_data.loaded:
        print(
            f"[LOAD] EyeLink:       {eyelink_data.source_label} "
            f"({len(eyelink_data.timestamps):,} samples, {len(eyelink_data.trial_anchors)} trial sync anchors)"
        )
    else:
        print("[LOAD] EyeLink:       None loaded (using CSV gaze_px_x / gaze_px_y only)")

    trials_df = pd.read_csv(trials_csv)
    telemetry_df = pd.read_csv(telemetry_csv, low_memory=False)

    if args.trial is not None:
        trials_df = trials_df[trials_df["trial_idx"] == args.trial]
        if trials_df.empty:
            sys.exit(f"Trial {args.trial} not found in {trials_csv}")

    replayers = []
    for _, t_row in trials_df.iterrows():
        t_idx = int(t_row["trial_idx"])
        t_tel = telemetry_df[telemetry_df["trial_idx"] == t_idx]
        if t_tel.empty:
            print(f"[WARN] Trial {t_idx} has no rows in telemetry CSV; skipping.")
            continue
        print(f"[INIT] Building volume for Trial {t_idx} ({t_row['patient_id']})...")
        replayers.append(TrialReplayer(t_row, t_tel, args.root_dir, args.xml_dir, eyelink_data))

    if not replayers:
        sys.exit("No playable trials found.")

    if args.export_dir:
        os.makedirs(args.export_dir, exist_ok=True)
        for rp in replayers:
            out_file = os.path.join(args.export_dir, f"trial_{rp.trial_idx:02d}_{rp.patient_id}.mp4")
            export_trial_mp4(rp, out_file, force_truth=not args.no_truth, eye_mode=args.eye_mode)
    else:
        run_interactive_player(replayers, initial_eye_mode = "both")


if __name__ == "__main__":
    main()