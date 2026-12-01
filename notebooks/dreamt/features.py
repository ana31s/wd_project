"""Per-epoch (30 s) features from the Empatica E4 wristband signals (64 Hz files).

Typical use::

    from dreamt.features import load_epoch_features
    feats = load_epoch_features()   # one row per epoch, all participants (cached after the first run)

The first run converts every 64 Hz CSV to Parquet (see dreamt.data.load_signals) and computes the features,
about 5 minutes in total; later runs read cache/features_64Hz_v<FEATURES_VERSION>.parquet in under a second.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EPOCH_S, SOURCES, STAGES
from .data import cached_parquet, load_epochs, load_signals

FEATURES_VERSION = 1

# Physiological features (used in analyses) with display names and units
FEATURE_LABELS = {
    "hr_mean": "Heart rate (bpm)",
    "hr_std": "Heart-rate fluctuation within epoch, SD (bpm)",
    "ibi_mean": "Inter-beat interval (ms)",
    "rmssd": "RMSSD (ms)",
    "acc_std": "Movement, SD of acceleration (g)",
    "eda_mean": "Skin conductance, EDA (µS)",
    "eda_std": "EDA fluctuation, SD (µS)",
    "temp_mean": "Skin temperature (°C)",
    "bvp_amp": "Pulse amplitude, BVP IQR (a.u.)",
}
# Signal-quality columns (per epoch)
QUALITY_LABELS = {
    "ibi_coverage": "Share of the epoch covered by valid beats",
    "eda_low_frac": "Share of samples with EDA < 0.05 µS (poor skin contact)",
    "bvp_spike_frac": "Share of samples with |BVP| > 500 (motion artefact)",
}

MIN_BEAT_PAIRS = 10  # fewer successive valid beat pairs in an epoch -> RMSSD / IBI set to NaN


def _epoch_matrix(x: np.ndarray, starts: np.ndarray, spe: int) -> np.ndarray:
    """(n_epochs, samples_per_epoch) view of a signal; a final partial epoch repeats its last sample."""
    idx = np.minimum(starts[:, None] + np.arange(spe), len(x) - 1)
    return x[idx]


def _beat_features(ibi: np.ndarray, fs: int, starts: np.ndarray, spe: int) -> dict[str, np.ndarray]:
    """IBI-based features per epoch.

    In the 64 Hz files IBI (seconds) is forward-filled: each detected beat interval is repeated until the next
    beat. A run of identical values whose duration matches its own value (within 25%) is one valid beat;
    much longer runs are gaps where the E4 rejected beats (e.g. motion) and are ignored. Two consecutive
    beats with exactly the same interval merge into one long run and are also dropped, a small loss.
    """
    filled = np.nan_to_num(ibi, nan=-1.0)
    run_start = np.r_[0, np.flatnonzero(np.diff(filled) != 0) + 1]
    run_end = np.r_[run_start[1:], len(ibi)]
    # In the 100 Hz files (resampled), each change of value leaves a one-sample intermediate run: ignore runs
    # shorter than 0.1 s (no real beat interval is that short) and let the previous run absorb them.
    keep = (run_end - run_start) >= 0.1 * fs
    run_start = run_start[keep]
    run_end = np.r_[run_start[1:], len(ibi)]
    value = ibi[run_start]
    duration = (run_end - run_start) / fs
    valid = ~np.isnan(value) & (np.abs(duration / np.where(value > 0, value, np.nan) - 1) < 0.25)

    n_ep = len(starts)
    epoch_of = np.searchsorted(starts, run_start, side="right") - 1
    inside = (epoch_of >= 0) & (run_start < starts[np.clip(epoch_of, 0, n_ep - 1)] + spe)

    m = valid & inside
    n_beats = np.bincount(epoch_of[m], minlength=n_ep)
    coverage = np.bincount(epoch_of[m], weights=duration[m], minlength=n_ep) / EPOCH_S
    ibi_sum = np.bincount(epoch_of[m], weights=value[m], minlength=n_ep)

    pair = valid[1:] & valid[:-1] & inside[1:]  # successive valid beats, assigned to the epoch of the 2nd
    diff2 = np.diff(value)[pair] ** 2
    ep_pair = epoch_of[1:][pair]
    n_pairs = np.bincount(ep_pair, minlength=n_ep)
    sq_sum = np.bincount(ep_pair, weights=diff2, minlength=n_ep)

    enough = n_pairs >= MIN_BEAT_PAIRS
    with np.errstate(invalid="ignore", divide="ignore"):
        rmssd = np.where(enough, np.sqrt(sq_sum / n_pairs) * 1000, np.nan)
        ibi_mean = np.where(enough, ibi_sum / n_beats * 1000, np.nan)
    return {"ibi_mean": ibi_mean, "rmssd": rmssd, "ibi_coverage": np.clip(coverage, 0, 1)}


def participant_features(sid: str, epochs: pd.DataFrame, source: str = "64Hz") -> pd.DataFrame:
    """Features for every epoch of one participant (``epochs`` = that participant's rows of load_epochs())."""
    fs = SOURCES[source]["fs"]
    spe = fs * EPOCH_S
    sig = load_signals(sid, ["TIMESTAMP", "BVP", "ACC_X", "ACC_Y", "ACC_Z", "TEMP", "EDA", "HR", "IBI"], source=source)
    starts = np.searchsorted(sig["TIMESTAMP"].to_numpy(), epochs["t_start_s"].to_numpy() - 0.5 / fs)

    def em(col):
        return _epoch_matrix(sig[col].to_numpy(dtype=np.float64), starts, spe)

    hr, eda, bvp = em("HR"), em("EDA"), em("BVP")
    acc = np.sqrt(em("ACC_X") ** 2 + em("ACC_Y") ** 2 + em("ACC_Z") ** 2) / 64  # 1/64 g -> g
    q75, q25 = np.percentile(bvp, [75, 25], axis=1)

    out = pd.DataFrame({
        "SID": sid,
        "epoch": epochs["epoch"].to_numpy(),
        "hours": (epochs["t_start_s"].to_numpy() - epochs["t_start_s"].iloc[0]) / 3600,  # since scoring start
        "stage": epochs["stage"].astype(str).to_numpy(),
        "hr_mean": hr.mean(axis=1),
        "hr_std": hr.std(axis=1),
        "acc_std": acc.std(axis=1),
        "eda_mean": eda.mean(axis=1),
        "eda_std": eda.std(axis=1),
        "temp_mean": em("TEMP").mean(axis=1),
        "bvp_amp": q75 - q25,
        "eda_low_frac": (eda < 0.05).mean(axis=1),
        "bvp_spike_frac": (np.abs(bvp) > 500).mean(axis=1),
    })
    for k, v in _beat_features(sig["IBI"].to_numpy(dtype=np.float64), fs, starts, spe).items():
        out[k] = v
    return out


def build_epoch_features(source: str = "64Hz", verbose: bool = True) -> pd.DataFrame:
    epochs = load_epochs(source)
    parts = []
    sids = epochs["SID"].unique()
    for i, (sid, ep) in enumerate(epochs.groupby("SID", sort=True), 1):
        parts.append(participant_features(sid, ep, source))
        if verbose and (i % 10 == 0 or i == len(sids)):
            print(f"[features {source}] {i}/{len(sids)} participants")
    return pd.concat(parts, ignore_index=True)


def load_epoch_features(source: str = "64Hz", rebuild: bool = False) -> pd.DataFrame:
    """Wearable features for every 30 s epoch of every participant (see FEATURE_LABELS / QUALITY_LABELS)."""
    feats = cached_parquet(f"features_{source}_v{FEATURES_VERSION}", lambda: build_epoch_features(source),
                           rebuild=rebuild)
    feats["stage"] = pd.Categorical(feats["stage"], categories=STAGES + ["Missing"])
    return feats


def within_participant_percentile(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Each value as a percentile (0-100) of the same participant's values over the night.

    Removes between-person differences in level (e.g. resting heart rate, sensor contact) so that epochs of
    different people can be pooled; 50 = that person's typical value.
    """
    return df.groupby("SID")[cols].rank(pct=True) * 100
