"""Physiological signal processing: beat detection (ECG, PPG) and EEG band power."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, welch

EEG_BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 15), "beta": (15, 30)}


def _clean_intervals(beat_t: np.ndarray) -> pd.Series:
    """Per-second heart rate (bpm) from beat times, dropping implausible or irregular intervals.

    Intervals outside 0.33-2 s (30-180 bpm) or more than 30% away from the local median (missed or extra
    beats) are dropped.
    """
    rr = np.diff(beat_t)
    local = pd.Series(rr).rolling(9, center=True, min_periods=3).median().to_numpy()
    ok = (rr > 0.33) & (rr < 2) & (np.abs(rr / local - 1) < 0.3)
    return pd.Series(60 / rr[ok]).groupby(np.floor(beat_t[1:][ok]).astype(np.int64)).mean()


def ecg_heart_rate(t: np.ndarray, ecg: np.ndarray, fs: int = 100) -> pd.Series:
    """Per-second heart rate (bpm) from the PSG ECG using a simplified Pan-Tompkins R-peak detector.

    Band-pass 5-15 Hz -> squared derivative -> 150 ms moving average; peaks at least 0.3 s apart above 30% of
    the local (10 s block, smoothed) 98th percentile, so the threshold adapts to changes in signal amplitude.
    Good enough for averages over many beats or events, not a clinical tool.
    """
    b, a = butter(2, [5 / (fs / 2), 15 / (fs / 2)], btype="band")
    y = filtfilt(b, a, np.nan_to_num(ecg))
    w = int(0.15 * fs)
    integ = np.convolve(np.gradient(y) ** 2, np.ones(w) / w, mode="same")
    block = 10 * fs
    q = np.array([np.percentile(integ[i:i + block], 98) for i in range(0, len(integ), block)])
    q = pd.Series(q).rolling(5, center=True, min_periods=1).median().to_numpy()
    peaks, _ = find_peaks(integ, height=0.3 * np.repeat(q, block)[:len(integ)], distance=int(0.3 * fs))
    return _clean_intervals(t[peaks])


def ppg_heart_rate(t: np.ndarray, bvp: np.ndarray, fs: int) -> pd.Series:
    """Per-second heart rate (bpm) from the wristband pulse signal (BVP), beat by beat.

    Band-pass 0.5-3 Hz (30-180 bpm), then pulse peaks at least 0.35 s apart. Unlike the E4's own HR column,
    which is averaged over several seconds, this keeps fast changes; it is noisier during movement.
    """
    b, a = butter(2, [0.5 / (fs / 2), 3 / (fs / 2)], btype="band")
    y = filtfilt(b, a, np.nan_to_num(bvp))
    peaks, _ = find_peaks(y, distance=int(0.35 * fs), prominence=np.percentile(np.abs(y), 60))
    return _clean_intervals(t[peaks])


def epoch_band_power(x: np.ndarray, starts: np.ndarray, fs: int, epoch_s: int = 30) -> pd.DataFrame:
    """Relative EEG power per band (share of 0.5-30 Hz power, %) for each epoch starting at sample ``starts``."""
    n = fs * epoch_s
    idx = np.minimum(starts[:, None] + np.arange(n), len(x) - 1)
    freqs, psd = welch(x[idx], fs=fs, nperseg=4 * fs, axis=1)  # 4 s windows -> 0.25 Hz resolution
    total = psd[:, (freqs >= 0.5) & (freqs < 30)].sum(axis=1)
    out = {band: psd[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) / total * 100 for band, (lo, hi) in EEG_BANDS.items()}
    return pd.DataFrame(out)
