#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Offline 0 ms-Lag Binocular/Monocular EDF-to-CSV Telemetry Backfill Tool.

Maps every PsychoPy telemetry frame's `global_time_sec` directly to the nearest
1000 Hz EyeLink EDF/ASC gaze sample using per-trial SYNCTIME (and TRIAL_END
linear drift correction when present).
"""

import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

import replay_experiment as rp


def _valid_mask(x, y):
    return (
        np.isfinite(x)
        & np.isfinite(y)
        & (x > rp.EYELINK_MISSING_THRESHOLD)
        & (y > rp.EYELINK_MISSING_THRESHOLD)
        & (x < 1e5)
        & (y < 1e5)
    )


def backfill_telemetry_from_edf(tel_df, eyelink, eye_mode="auto", max_dt_ms=5.0):
    df = tel_df.reset_index(drop=True).copy()

    # Preserve original live-polled gaze only before the first sync
    if "edf_sync_dt_ms" not in df.columns:
        if "raw_gaze_px_x" not in df.columns:
            df["raw_gaze_px_x"] = df["gaze_px_x"]
            df["raw_gaze_px_y"] = df["gaze_px_y"]
        if "gaze_left_px_x" in df.columns and "raw_gaze_left_px_x" not in df.columns:
            df["raw_gaze_left_px_x"] = df["gaze_left_px_x"]
            df["raw_gaze_left_px_y"] = df["gaze_left_px_y"]
        if "gaze_right_px_x" in df.columns and "raw_gaze_right_px_x" not in df.columns:
            df["raw_gaze_right_px_x"] = df["gaze_right_px_x"]
            df["raw_gaze_right_px_y"] = df["gaze_right_px_y"]

    # Resolve 'auto' mode from EDF eye configuration
    resolved_mode = eye_mode
    if resolved_mode == "auto":
        if eyelink.eye_config == "BINOCULAR":
            resolved_mode = "both"
        elif "LEFT" in eyelink.eye_config:
            resolved_mode = "left"
        else:
            resolved_mode = "right"

    n = len(df)
    ts = eyelink.timestamps
    s_lx = np.full(n, np.nan, dtype=np.float64)
    s_ly = np.full(n, np.nan, dtype=np.float64)
    s_rx = np.full(n, np.nan, dtype=np.float64)
    s_ry = np.full(n, np.nan, dtype=np.float64)
    s_px = np.full(n, np.nan, dtype=np.float64)
    s_py = np.full(n, np.nan, dtype=np.float64)
    s_dt = np.full(n, np.nan, dtype=np.float64)

    print(f"\n--- Backfill Sync Report (mode={resolved_mode.upper()}, edf={eyelink.eye_config}) ---")
    for t_idx, grp in df.groupby("trial_idx", sort=True):
        t_idx_int = int(t_idx)
        if t_idx_int not in eyelink.trial_anchors:
            print(f"Trial {t_idx_int}: SKIPPED (no SYNCTIME anchor in EDF)")
            continue

        pos = grp.index.to_numpy()
        t_glob = grp["global_time_sec"].to_numpy(dtype=np.float64)
        t_edf = eyelink.map_global_to_edf_time(t_idx_int, t_glob)

        idx = np.searchsorted(ts, t_edf)
        idx_r = np.clip(idx, 0, len(ts) - 1)
        idx_l = np.clip(idx - 1, 0, len(ts) - 1)
        best_i = np.where(np.abs(ts[idx_l] - t_edf) < np.abs(ts[idx_r] - t_edf), idx_l, idx_r)

        dt_ms = (ts[best_i] - t_edf) * (1000.0 / eyelink.units_per_sec)
        in_range = np.abs(dt_ms) <= max_dt_ms

        lx = np.where(in_range & _valid_mask(eyelink.left_x[best_i], eyelink.left_y[best_i]), eyelink.left_x[best_i], np.nan)
        ly = np.where(in_range & _valid_mask(eyelink.left_x[best_i], eyelink.left_y[best_i]), eyelink.left_y[best_i], np.nan)
        rx = np.where(in_range & _valid_mask(eyelink.right_x[best_i], eyelink.right_y[best_i]), eyelink.right_x[best_i], np.nan)
        ry = np.where(in_range & _valid_mask(eyelink.right_x[best_i], eyelink.right_y[best_i]), eyelink.right_y[best_i], np.nan)

        if resolved_mode == "left":
            px, py = lx, ly
            rx_out, ry_out = np.full_like(rx, np.nan), np.full_like(ry, np.nan)
            lx_out, ly_out = lx, ly
        elif resolved_mode == "right":
            px, py = rx, ry
            lx_out, ly_out = np.full_like(lx, np.nan), np.full_like(ly, np.nan)
            rx_out, ry_out = rx, ry
        else:  # "both": binocular midpoint with single-eye fallback
            both_ok = np.isfinite(lx) & np.isfinite(rx)
            px = np.where(both_ok, 0.5 * (lx + rx), np.where(np.isfinite(rx), rx, lx))
            py = np.where(both_ok, 0.5 * (ly + ry), np.where(np.isfinite(ry), ry, ly))
            lx_out, ly_out = lx, ly
            rx_out, ry_out = rx, ry

        s_lx[pos], s_ly[pos] = np.round(lx_out, 2), np.round(ly_out, 2)
        s_rx[pos], s_ry[pos] = np.round(rx_out, 2), np.round(ry_out, 2)
        s_px[pos], s_py[pos] = np.round(px, 2), np.round(py, 2)
        s_dt[pos] = np.where(in_range, np.round(dt_ms, 3), np.nan)

        n_l = int(np.sum(np.isfinite(lx_out)))
        n_r = int(np.sum(np.isfinite(rx_out)))
        n_p = int(np.sum(np.isfinite(px)))
        max_dt = float(np.nanmax(np.abs(dt_ms[in_range]))) if np.any(in_range) else float("nan")
        print(
            f"Trial {t_idx_int} ({len(grp)} frames) | "
            f"Matched L={n_l}, R={n_r}, Primary={n_p} | Max |dt|: {max_dt:.2f} ms"
        )

    df["gaze_left_px_x"] = s_lx
    df["gaze_left_px_y"] = s_ly
    df["gaze_right_px_x"] = s_rx
    df["gaze_right_px_y"] = s_ry
    df["gaze_px_x"] = s_px
    df["gaze_px_y"] = s_py
    df["edf_sync_dt_ms"] = s_dt
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Backfill 0 ms-lag 1000 Hz EDF gaze (binocular or monocular) into *_telemetry.csv."
    )
    parser.add_argument("session", help="Path to *_trials.csv or session stem")
    parser.add_argument("--edf", default=None, help="Optional explicit path to .edf or .asc file")
    parser.add_argument(
        "--eye-mode",
        choices=["auto", "both", "right", "left"],
        default="auto",
        help="Eye stream(s) to backfill (default: auto from EDF header)",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Backup raw CSV to *_telemetry_raw.csv and overwrite *_telemetry.csv",
    )
    parser.add_argument(
        "--max-dt-ms",
        type=float,
        default=5.0,
        help="Max allowed time distance (ms) to nearest EDF sample (default: 5.0)",
    )
    args = parser.parse_args()

    trials_csv, tel_csv, edf_auto = rp.resolve_session_files(args.session)
    eyelink = rp.load_eyelink_file(args.edf or edf_auto)
    if not eyelink.loaded:
        sys.exit("No EDF/ASC samples loaded. Check the .edf path.")

    tel_df = pd.read_csv(tel_csv, low_memory=False)
    synced_df = backfill_telemetry_from_edf(
        tel_df, eyelink, eye_mode=args.eye_mode, max_dt_ms=args.max_dt_ms
    )

    if args.in_place:
        backup_path = tel_csv.replace("_telemetry.csv", "_telemetry_raw.csv")
        if not os.path.exists(backup_path):
            shutil.copy2(tel_csv, backup_path)
            print(f"\n[BACKUP] Saved untouched raw telemetry -> {backup_path}")
        out_path = tel_csv
    else:
        out_path = tel_csv.replace("_telemetry.csv", "_telemetry_synced.csv")

    synced_df.to_csv(out_path, index=False)
    print(f"[SAVED]  0 ms-aligned telemetry CSV     -> {out_path}")


if __name__ == "__main__":
    main()
