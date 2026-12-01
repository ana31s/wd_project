"""Breathing-event detection from the wristband (analysis.ipynb steps 3-5).

The wrist cannot see airflow. It can see the body's response at the end of an event (exploratory 4.4): a
heart-rate surge (pulse peaks), a movement burst (arousal) and a drop in pulse amplitude (vessels constrict).
Each second t of the night is described by features of the wristband signals just before and after t, and a
model scores how likely it is that an event ended at t. Peaks of that score are the detected events.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, welch

LABEL_WINDOW = (-2, 8)    # seconds around the scored event end labelled as 'event ends here'
MATCH_TOL_S = 15          # a detection within 15 s of a scored event end counts as a hit
MIN_GAP_S = 20            # two detections at least 20 s apart (events last >= 10 s, plus recovery)
SMOOTH_S = 5              # the score is smoothed over 5 s before peak-picking

EVENT_FEATURES = {
    "hr_rise": "Heart-rate surge: max pulse HR in the next 10 s minus median of the previous 30 s (bpm)",
    "hr_during": "Heart-rate dip: mean of previous 15 s minus median of the 45 s before (bpm)",
    "hr_cov": "Share of the surrounding minute with a valid pulse heart rate",
    "act_burst": "Movement burst: max movement in [-3, +10] s vs the local 4-min median (log10 units)",
    "act_after": "Movement level in [-3, +10] s (log10 g)",
    "amp_drop": "Pulse amplitude in [+3, +17] s vs previous 15 s (log10 ratio, < 0 = drop)",
    "amp_during": "Pulse amplitude in the previous 20 s vs the 40 s before (log10 ratio)",
    "ang_change": "Wrist-angle change between t-10 s and t+10 s (degrees)",
    "hr_rise_ctx": "Mean heart-rate surge over +-90 s (how 'cyclic' the surrounding period is)",
    "act_burst_ctx": "Mean movement burst over +-90 s",
    "hr_sd_ctx": "SD of pulse heart rate over +-90 s",
    "amp_sd_ctx": "SD of pulse amplitude over +-90 s",
}


def _fwd(x: pd.Series, window: int, how: str, min_periods: int = 1) -> pd.Series:
    """Rolling statistic over [t, t + window - 1]."""
    return getattr(x.iloc[::-1].rolling(window, min_periods=min_periods), how)().iloc[::-1]


def event_features(sec: pd.DataFrame) -> pd.DataFrame:
    """Per-second event features of ONE participant's night (rows of dreamt.wrist.load_wrist_1hz)."""
    hr = sec["hr_ppg"].astype(float).interpolate(limit=5, limit_area="inside")
    hr_s = hr.rolling(3, center=True, min_periods=1).median()
    act = np.log10(sec["acc_std"].astype(float) + 1e-3)
    amp = np.log10(sec["bvp_std"].astype(float) + 1e-3)
    ang = np.degrees(np.arctan2(sec["acc_z"].astype(float),
                                np.sqrt(sec["acc_x"].astype(float) ** 2 + sec["acc_y"].astype(float) ** 2)))

    f = pd.DataFrame(index=sec.index)
    f["hr_rise"] = _fwd(hr_s, 11, "max", 3) - hr_s.rolling(30, min_periods=10).median().shift(1)
    f["hr_during"] = hr_s.rolling(15, min_periods=5).mean().shift(1) - hr_s.rolling(45, min_periods=15).median().shift(16)
    f["hr_cov"] = sec["hr_ppg"].notna().astype(float).rolling(61, center=True, min_periods=1).mean()
    f["act_after"] = _fwd(act, 14, "max").shift(3)
    f["act_burst"] = f["act_after"] - act.rolling(241, center=True, min_periods=30).median()
    f["amp_drop"] = _fwd(amp, 15, "median", 5).shift(-3) - amp.rolling(15, min_periods=5).median().shift(1)
    f["amp_during"] = amp.rolling(20, min_periods=5).median().shift(1) - amp.rolling(40, min_periods=10).median().shift(21)
    f["ang_change"] = (ang.shift(-10) - ang.shift(10)).abs()
    f["hr_rise_ctx"] = f["hr_rise"].rolling(181, center=True, min_periods=30).mean()
    f["act_burst_ctx"] = f["act_burst"].rolling(181, center=True, min_periods=30).mean()
    f["hr_sd_ctx"] = hr_s.rolling(181, center=True, min_periods=30).std()
    f["amp_sd_ctx"] = amp.rolling(181, center=True, min_periods=30).std()
    return f.astype(np.float32)


def end_labels(t: np.ndarray, event_ends: np.ndarray) -> np.ndarray:
    """1 for seconds within LABEL_WINDOW of a scored event end, else 0."""
    y = np.zeros(len(t), np.int8)
    t0 = t[0]
    for e in np.floor(event_ends).astype(np.int64):
        a, b = e + LABEL_WINDOW[0] - t0, e + LABEL_WINDOW[1] - t0 + 1
        y[max(a, 0):max(min(b, len(t)), 0)] = 1
    return y


def detect(t: np.ndarray, score: np.ndarray, thr: float) -> np.ndarray:
    """Times of detected events: peaks of the smoothed score above ``thr``, at least MIN_GAP_S apart."""
    s = pd.Series(score).rolling(SMOOTH_S, center=True, min_periods=1).mean().fillna(0).to_numpy()
    peaks, _ = find_peaks(s, height=thr, distance=MIN_GAP_S)
    return np.asarray(t)[peaks]


def count_matching_threshold(rows: pd.DataFrame, score: np.ndarray, true_counts: pd.Series,
                             mask_col: str = "psg_sleep", grid=None) -> float:
    """Threshold for which the number of detections inside ``mask_col`` seconds equals the true event count,
    summed over the participants in ``rows`` (each participant's seconds must be contiguous and sorted)."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2) if grid is None else grid
    total = np.zeros(len(grid))
    target = 0
    for sid, g in rows.assign(_s=score).groupby("SID", sort=False):
        t, s, m = g["t"].to_numpy(), g["_s"].to_numpy(), g[mask_col].to_numpy()
        sm = pd.Series(s).rolling(SMOOTH_S, center=True, min_periods=1).mean().fillna(0).to_numpy()
        peaks, props = find_peaks(sm, height=grid[0], distance=MIN_GAP_S)
        h = props["peak_heights"][m[peaks]]
        total += (h[None, :] >= grid[:, None]).sum(axis=1)
        target += true_counts.get(sid, 0)
    return float(grid[np.argmin(np.abs(total - target))])


def hr_cyclic_index(t: np.ndarray, hr: np.ndarray, mask: np.ndarray, min_seg_s: int = 300) -> float:
    """Share of pulse heart-rate power at 0.01-0.05 Hz (cycles of 20-100 s, the rhythm of repeated apneas)
    relative to 0.005-0.2 Hz, over continuous stretches of sleep at least 5 min long."""
    x = pd.Series(np.where(mask, hr, np.nan)).interpolate(limit=5, limit_area="inside").to_numpy()
    ok = np.isfinite(x)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    num = den = 0.0
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < min_seg_s:
            continue
        f, p = welch(x[a:b] - x[a:b].mean(), fs=1.0, nperseg=min(256, b - a))
        num += p[(f >= 0.01) & (f < 0.05)].sum() * (b - a)
        den += p[(f >= 0.005) & (f < 0.2)].sum() * (b - a)
    return num / den if den > 0 else np.nan
