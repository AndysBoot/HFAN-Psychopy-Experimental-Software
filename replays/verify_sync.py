import argparse
import sys
import numpy as np
import pandas as pd
import replay_experiment as rp


def _eval_stream(trial_idx, label, t_global, cx, cy, ts, ex, ey, edf_sync, csv_sync, scale, units_per_sec):
    def eval_shift(shift_ms):
        t_edf = edf_sync + (t_global - csv_sync + shift_ms / 1000.0) * scale
        idx = np.searchsorted(ts, t_edf)
        idx_r = np.clip(idx, 0, len(ts) - 1)
        idx_l = np.clip(idx - 1, 0, len(ts) - 1)
        best_i = np.where(np.abs(ts[idx_l] - t_edf) < np.abs(ts[idx_r] - t_edf), idx_l, idx_r)

        dt_ms = np.abs(ts[best_i] - t_edf) * (1000.0 / units_per_sec)
        gx, gy = ex[best_i], ey[best_i]

        valid = (
            np.isfinite(cx) & np.isfinite(cy)
            & (cx > rp.EYELINK_MISSING_THRESHOLD) & (cy > rp.EYELINK_MISSING_THRESHOLD)
            & (cx < 1e5) & (cy < 1e5)
            & np.isfinite(gx) & np.isfinite(gy)
            & (gx > rp.EYELINK_MISSING_THRESHOLD) & (gy > rp.EYELINK_MISSING_THRESHOLD)
            & (gx < 1e5) & (gy < 1e5)
            & (dt_ms < 20.0)
        )
        if not np.any(valid):
            return None, 0
        return np.hypot(gx[valid] - cx[valid], gy[valid] - cy[valid]), int(np.sum(valid))

    dists_0, n_valid = eval_shift(0.0)
    if dists_0 is None:
        print(f"  Trial {trial_idx} [{label}]: 0 overlapping valid frames.")
        return

    shifts = np.arange(-50, 52, 2)
    best_shift, best_med = 0.0, float(np.median(dists_0))
    for s in shifts:
        d, _ = eval_shift(float(s))
        if d is not None:
            m = float(np.median(d))
            if m < best_med:
                best_med = m
                best_shift = float(s)

    dists_best, _ = eval_shift(best_shift)
    pct_0 = 100.0 * np.mean(dists_0 <= 5.0)
    print(
        f"  Trial {trial_idx} [{label:5s}] ({n_valid}/{len(t_global)} valid) | "
        f"0ms med/P95: {np.median(dists_0):.2f}/{np.percentile(dists_0, 95):.2f} px (<=5px: {pct_0:.1f}%) | "
        f"Best {best_shift:+.0f}ms med/P95: {np.median(dists_best):.2f}/{np.percentile(dists_best, 95):.2f} px"
    )


def check_trial_sync(trial_idx, tel_df, eyelink):
    if trial_idx not in eyelink.trial_anchors:
        print(f"Trial {trial_idx}: NO SYNCTIME anchor found in EDF.")
        return

    edf_sync, csv_sync, scale = eyelink._trial_time_scale(trial_idx)
    ts = eyelink.timestamps
    t_global = tel_df["global_time_sec"].to_numpy(dtype=np.float64)

    has_bino_csv = ("gaze_left_px_x" in tel_df.columns) and ("gaze_right_px_x" in tel_df.columns)
    if has_bino_csv:
        lx = pd.to_numeric(tel_df["gaze_left_px_x"], errors="coerce").to_numpy(dtype=np.float64)
        ly = pd.to_numeric(tel_df["gaze_left_px_y"], errors="coerce").to_numpy(dtype=np.float64)
        rx = pd.to_numeric(tel_df["gaze_right_px_x"], errors="coerce").to_numpy(dtype=np.float64)
        ry = pd.to_numeric(tel_df["gaze_right_px_y"], errors="coerce").to_numpy(dtype=np.float64)
        px = pd.to_numeric(tel_df["gaze_px_x"], errors="coerce").to_numpy(dtype=np.float64)
        py = pd.to_numeric(tel_df["gaze_px_y"], errors="coerce").to_numpy(dtype=np.float64)

        both_ok = np.isfinite(eyelink.left_x) & np.isfinite(eyelink.right_x)
        avg_ex = np.where(both_ok, 0.5 * (eyelink.left_x + eyelink.right_x), np.where(np.isfinite(eyelink.right_x), eyelink.right_x, eyelink.left_x))
        avg_ey = np.where(both_ok, 0.5 * (eyelink.left_y + eyelink.right_y), np.where(np.isfinite(eyelink.right_y), eyelink.right_y, eyelink.left_y))

        _eval_stream(trial_idx, "LEFT", t_global, lx, ly, ts, eyelink.left_x, eyelink.left_y, edf_sync, csv_sync, scale, eyelink.units_per_sec)
        _eval_stream(trial_idx, "RIGHT", t_global, rx, ry, ts, eyelink.right_x, eyelink.right_y, edf_sync, csv_sync, scale, eyelink.units_per_sec)
        _eval_stream(trial_idx, "AVG", t_global, px, py, ts, avg_ex, avg_ey, edf_sync, csv_sync, scale, eyelink.units_per_sec)
    else:
        cx = pd.to_numeric(tel_df["gaze_px_x"], errors="coerce").to_numpy(dtype=np.float64)
        cy = pd.to_numeric(tel_df["gaze_px_y"], errors="coerce").to_numpy(dtype=np.float64)
        _eval_stream(trial_idx, "GAZE", t_global, cx, cy, ts, eyelink.gaze_x, eyelink.gaze_y, edf_sync, csv_sync, scale, eyelink.units_per_sec)


def main():
    parser = argparse.ArgumentParser(description="Measure pixel error and time lag between CSV and EDF gaze.")
    parser.add_argument("session", help="Path to *_trials.csv or session stem")
    parser.add_argument("--edf", default=None, help="Optional explicit path to .edf or .asc file")
    args = parser.parse_args()

    trials_csv, tel_csv, edf_auto = rp.resolve_session_files(args.session)
    eyelink = rp.load_eyelink_file(args.edf or edf_auto)
    if not eyelink.loaded:
        sys.exit("No EDF/ASC samples loaded. Check that the .edf file exists or pass --edf.")

    print(
        f"EDF Source: {eyelink.source_label} | Eye: {eyelink.eye_config} | "
        f"Units/sec: {eyelink.units_per_sec} | Anchors: {list(eyelink.trial_anchors.keys())}"
    )
    trials_df = pd.read_csv(trials_csv)
    tel_df = pd.read_csv(tel_csv, low_memory=False)

    for t_idx in trials_df["trial_idx"]:
        check_trial_sync(int(t_idx), tel_df[tel_df["trial_idx"] == t_idx], eyelink)


if __name__ == "__main__":
    main()