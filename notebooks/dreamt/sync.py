"""Timing check of the wristband signals in the 64 Hz files against the (PSG-aligned) 100 Hz files.

Both folders contain the same E4 accelerometer signal. In the 100 Hz files it is aligned with the PSG; in the
64 Hz files it drifts against it. The offset is measured by cross-correlating movement (absolute change of the
acceleration magnitude) between the two copies in 15-minute windows across the night. Movement bursts are
irregular, so the matching peak is unambiguous; the quasi-periodic pulse signal (BVP) works less well.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import correlate
from scipy.stats import theilslopes

from .data import cached_parquet, list_participants, load_signals

SYNC_VERSION = 2      # v2: movement-based (v1 used BVP), robust line fit
GRID_HZ = 10          # both copies are resampled to 10 Hz
WINDOW_S = 900        # 15-minute windows ...
STEP_S = 900          # ... back to back
MAX_LAG_S = 600       # search lags up to +-10 minutes
INLIER_S = 3          # a window agrees with the fitted drift line if within 3 s of it
MIN_INLIERS = 5       # fewer agreeing windows -> drift not estimable for that participant


def _movement(sid: str, source: str, grid: np.ndarray | None = None):
    s = load_signals(sid, ["TIMESTAMP", "ACC_X", "ACC_Y", "ACC_Z"], source=source)
    mag = np.sqrt(s["ACC_X"].astype(np.float64) ** 2 + s["ACC_Y"] ** 2 + s["ACC_Z"] ** 2).to_numpy()
    t = s["TIMESTAMP"].to_numpy()
    if grid is None:
        grid = np.arange(np.ceil(t[0]), np.floor(t[-1]), 1 / GRID_HZ)
    x = np.interp(grid, t, mag)
    return grid, np.abs(np.diff(x, prepend=x[0]))


def lag_profile(sid: str) -> pd.DataFrame:
    """Offset (s) of the 64 Hz wristband signals relative to the 100 Hz ones per window (+ = 64 Hz is late)."""
    grid, xa = _movement(sid, "100Hz")
    _, xb = _movement(sid, "64Hz", grid)
    n, m = WINDOW_S * GRID_HZ, MAX_LAG_S * GRID_HZ
    rows = []
    for i in range(m, len(grid) - n - m, STEP_S * GRID_HZ):
        sa, sb = xa[i:i + n], xb[i - m:i + n + m]
        if sa.std() == 0 or sb.std() == 0:
            continue
        sa = (sa - sa.mean()) / sa.std()
        sb = sb - sb.mean()
        c = correlate(sb, sa, mode="valid", method="fft")
        energy = np.convolve(sb ** 2, np.ones(n), mode="valid")
        c = c / np.sqrt(energy * n + 1e-12)  # normalised cross-correlation
        k = int(np.argmax(c))
        rows.append({"SID": sid, "t_s": grid[i] + WINDOW_S / 2, "lag_s": (k - m) / GRID_HZ, "corr": c[k]})
    return pd.DataFrame(rows)


def build_sync(verbose: bool = True) -> pd.DataFrame:
    sids = [s for s in list_participants("64Hz") if s in set(list_participants("100Hz"))]
    parts = []
    for i, sid in enumerate(sids, 1):
        parts.append(lag_profile(sid))
        if verbose and (i % 10 == 0 or i == len(sids)):
            print(f"[sync] {i}/{len(sids)} participants")
    return pd.concat(parts, ignore_index=True)


def load_sync(rebuild: bool = False) -> pd.DataFrame:
    """Offset per 15-minute window for all participants. First run ~1 min, then cached."""
    return cached_parquet(f"sync_64vs100_v{SYNC_VERSION}", build_sync, rebuild=rebuild)


def drift_summary(sync: pd.DataFrame) -> pd.DataFrame:
    """Per participant: offset at the start of the 100 Hz recording (s), drift (s per hour), agreement.

    Some windows (e.g. with no movement) give a random lag, so a robust two-step fit is used: first the straight
    line that the largest number of windows agree with (within INLIER_S), then a Theil-Sen fit on those windows.
    Rows with ``reliable`` = False have too few agreeing windows for the drift to be trusted.
    """
    rows = []
    for sid, g in sync.groupby("SID"):
        h = ((g["t_s"] - g["t_s"].min()) / 3600).to_numpy()
        lag = g["lag_s"].to_numpy()
        best = np.zeros(len(g), bool)
        for i in range(len(g)):              # candidate lines through every pair of windows
            for j in range(i + 1, len(g)):
                if h[j] == h[i]:
                    continue
                slope = (lag[j] - lag[i]) / (h[j] - h[i])
                inl = np.abs(lag - (lag[i] + slope * (h - h[i]))) <= INLIER_S
                if inl.sum() > best.sum():
                    best = inl
        row = {"SID": sid, "windows": len(g), "agreeing_windows": int(best.sum())}
        if best.sum() >= MIN_INLIERS:
            slope, intercept, _, _ = theilslopes(lag[best], h[best])
            row.update(offset_s=intercept, drift_s_per_h=slope, lag_end_s=intercept + slope * h.max(),
                       hours=h.max())
        row["reliable"] = best.sum() >= MIN_INLIERS
        rows.append(row)
    return pd.DataFrame(rows).set_index("SID")
