"""Sleep/wake estimation from the wristband: epoch features, sleep-period start and night-level sleep measures.

Used by analysis.ipynb step 1-2. The features come from dreamt.wrist.load_wrist_epochs() (whole night,
PSG-aligned, including the preparation phase 'P' before lights-off).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EPOCH_S, SLEEP_STAGES
from .models import robust_z, rolling

# Raw epoch features (dreamt.wrist) normalised within each participant's night
MOVEMENT_RAW = ["act_mean", "act_max", "angle_change"]
OTHER_RAW = ["hr_ppg_mean", "hr_ppg_std", "hr_ppg_rmssd", "hr_e4_mean", "hr_e4_std", "bvp_amp",
             "eda_mean", "eda_std", "temp_mean"]
# Context windows in epochs (centred): 1.5, 5, 10.5 and 30.5 min
CONTEXT = [3, 9, 21, 61]
MIN_SLEEP_RUN = 3  # sleep onset = first run of >= 3 consecutive sleep epochs (1.5 min) in the wrist estimate


def sleepwake_features(ep: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Model features per epoch. Returns (features, movement-only feature names, all feature names).

    * Every raw feature is expressed relative to the participant's own night (median / IQR), because levels
      such as heart rate or skin temperature mostly reflect who the person is (exploratory 3.4).
    * Context: centred rolling means over 1.5-30 min, and the mean of the previous / next 30 min, because
      stages persist for many epochs (exploratory 2.7).
    * Time: hours until the end of the recording. Recordings end at lights-on in the morning, so this encodes
      time of night without depending on when the recording was started.
    """
    out = ep[["SID", "epoch", "t_start_s", "stage"]].copy()
    raw = MOVEMENT_RAW + OTHER_RAW
    z = robust_z(ep, raw)
    out[[f"{c}_z" for c in raw]] = z.to_numpy()
    feats_mov, feats_all = [f"{c}_z" for c in MOVEMENT_RAW], [f"{c}_z" for c in raw]

    ctx_cols = ["act_mean_z", "angle_change_z", "hr_ppg_mean_z", "hr_ppg_std_z", "hr_e4_mean_z", "hr_e4_std_z",
                "bvp_amp_z", "eda_std_z", "temp_mean_z"]
    for w in CONTEXT:
        r = rolling(out, ctx_cols, w)
        for c in ctx_cols:
            name = f"{c}_c{w}"
            out[name] = r[c].to_numpy()
            (feats_mov if c in ("act_mean_z", "angle_change_z") else feats_all).append(name)
    for where in ("past", "future"):
        r = rolling(out, ["act_mean_z", "angle_change_z", "temp_mean_z", "hr_e4_mean_z"], 60, where=where)
        for c in r.columns:
            name = f"{c}_{where}60"
            out[name] = r[c].to_numpy()
            if c in ("act_mean_z", "angle_change_z"):
                feats_mov.append(name)
            else:
                feats_all.append(name)
    end = out.groupby("SID")["t_start_s"].transform("max")
    out["hours_to_end"] = (end - out["t_start_s"]) / 3600
    feats_mov.append("hours_to_end")
    feats_all = feats_mov + [f for f in feats_all if f not in feats_mov]
    return out, feats_mov, feats_all


def bed_start(p_in_bed: np.ndarray) -> int:
    """Index of the epoch where the night (in bed, lights off) starts, from P(in bed) per epoch.

    The recording is split into 'before' and 'after' at the single change point that best explains the
    probabilities (maximum likelihood: before = not in bed, after = in bed). No threshold is needed.
    """
    p = np.clip(np.nan_to_num(np.asarray(p_in_bed, float), nan=0.5), 1e-4, 1 - 1e-4)
    before = np.r_[0, np.cumsum(np.log(1 - p))]          # log-lik of 'not in bed' for epochs < k
    after = np.r_[np.cumsum(np.log(p)[::-1])[::-1], 0]   # log-lik of 'in bed' for epochs >= k
    return int(np.argmax(before + after))


def night_measures(is_sleep: np.ndarray) -> dict:
    """TST, SE, SOL, WASO and awakenings from a sleep/wake sequence covering the time in bed.

    Sleep onset is the first run of MIN_SLEEP_RUN consecutive sleep epochs, so isolated misclassified
    epochs do not end the sleep latency (the PSG reference uses the first sleep epoch, as scored).
    """
    s = np.asarray(is_sleep, bool)
    epoch_min = EPOCH_S / 60
    m = {"TIB_h": len(s) * epoch_min / 60, "TST_h": s.sum() * epoch_min / 60}
    m["SE_%"] = 100 * m["TST_h"] / m["TIB_h"] if len(s) else np.nan
    run = np.convolve(s.astype(int), np.ones(MIN_SLEEP_RUN, int), mode="valid") == MIN_SLEEP_RUN
    if run.any():
        onset = int(np.argmax(run))
        last = len(s) - 1 - int(np.argmax(s[::-1]))
        wake = (~s[onset:last + 1]).astype(int)
        m["SOL_min"] = onset * epoch_min
        m["WASO_min"] = wake.sum() * epoch_min
        m["awakenings"] = int(((wake[1:] == 1) & (wake[:-1] == 0)).sum())
    else:
        m.update(SOL_min=np.nan, WASO_min=np.nan, awakenings=np.nan)
    return m


def psg_measures(stage: np.ndarray) -> dict:
    """Same measures from PSG stage labels of the scored period ('Missing' epochs excluded)."""
    s = np.asarray(stage, str)
    s = s[s != "Missing"]
    is_sleep = np.isin(s, SLEEP_STAGES)
    epoch_min = EPOCH_S / 60
    m = {"TIB_h": len(s) * epoch_min / 60, "TST_h": is_sleep.sum() * epoch_min / 60}
    m["SE_%"] = 100 * m["TST_h"] / m["TIB_h"]
    onset = int(np.argmax(is_sleep))
    last = len(s) - 1 - int(np.argmax(is_sleep[::-1]))
    wake = (~is_sleep[onset:last + 1]).astype(int)
    m.update(SOL_min=onset * epoch_min, WASO_min=wake.sum() * epoch_min,
             awakenings=int(((wake[1:] == 1) & (wake[:-1] == 0)).sum()))
    return m
