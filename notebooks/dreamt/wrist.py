"""Full-night, PSG-aligned 1-second wristband series and 30 s epoch features for modelling.

Typical use::

    from dreamt.wrist import load_wrist_1hz, load_alignment, load_wrist_epochs
    sec = load_wrist_1hz()        # one row per second of every whole night (cached, first run ~15 min)
    align = load_alignment()      # per participant: how the two files were joined
    ep = load_wrist_epochs()      # one row per 30 s epoch, incl. the preparation phase (cached)

Why this module exists
----------------------
* The 100 Hz files hold wristband signals aligned with the PSG, but they often start after PSG scoring starts
  (missing early wake) and some stop before it ends. They never contain the preparation ('P') phase before
  lights-off, which is needed to detect the sleep period from the wrist.
* The 64 Hz files cover the whole night including 'P', but their wristband signals drift against the labels.
* In 18 participants the TIMESTAMP axis of the 100 Hz file is offset from the 64 Hz one (by up to 2.4 h).

The series is therefore built on the **64 Hz label time axis** (which covers the whole night and on which the
event table of dreamt.events is defined):

1. The 100 Hz file is placed on that axis by matching its stage-label changes to those of the 64 Hz file
   (``label_shift``; agreement is checked and stored).
2. Wherever the 100 Hz file covers the night, its (PSG-aligned) wristband signals are used.
3. Elsewhere the 64 Hz wristband signals are used, shifted by the wristband offset measured by
   cross-correlating movement in the first / last 15 min of the 100 Hz recording (``join_lags``). Within the
   few hours outside the 100 Hz coverage the drift adds only seconds, which is negligible for 30 s epochs.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.signal import correlate

from .config import EPOCH_S, SLEEP_STAGES, STAGES
from .data import cached_parquet, list_participants, load_epochs, load_signals
from .physio import ppg_heart_rate

WRIST_VERSION = 2  # v2: implausible join offsets fall back to the cohort default
EPOCH_FEATURES_VERSION = 1

WRIST_SERIES_COLUMNS = {
    "acc_std": "Movement, SD of acceleration magnitude within the second (g)",
    "acc_x": "Mean acceleration X within the second (g)",
    "acc_y": "Mean acceleration Y within the second (g)",
    "acc_z": "Mean acceleration Z within the second (g)",
    "hr": "E4 heart rate (bpm, the E4's own smoothed estimate)",
    "hr_ppg": "Heart rate from wristband pulse peaks, beat by beat (bpm)",
    "bvp_std": "Pulse amplitude, SD of BVP within the second",
    "eda": "Skin conductance (µS)",
    "temp": "Skin temperature (°C)",
    "sao2": "PSG blood oxygen saturation (%), only where the 100 Hz file covers the night (reference only)",
}
_WRIST_RAW = ["TIMESTAMP", "ACC_X", "ACC_Y", "ACC_Z", "BVP", "HR", "EDA", "TEMP"]
JOIN_WINDOW_S = 900   # movement window used to measure the wristband offset at each join
JOIN_MAX_LAG_S = 600  # search range for that offset
GRID_HZ = 10
# Once the clocks are aligned on the labels, the wristband offset is a few seconds at the start of the 100 Hz
# coverage and ~48 s at its end in every participant (drift ~7 s/h). An offset beyond 2 min means the
# cross-correlation failed (weak correlation, e.g. little movement); the cohort median is used instead.
MAX_PLAUSIBLE_LAG_S = 120
DEFAULT_LAG_S = {"start": 3.0, "end": 48.0}


# --------------------------------------------------------------------------- alignment
def _stage_per_second(sid: str, source: str) -> tuple[np.ndarray, np.ndarray]:
    fs = 64 if source == "64Hz" else 100
    s = load_signals(sid, ["TIMESTAMP", "Sleep_Stage"], source)
    return np.round(s["TIMESTAMP"].to_numpy()[::fs]).astype(np.int64), s["Sleep_Stage"].astype(str).to_numpy()[::fs]


def label_shift(sid: str) -> tuple[int, float]:
    """Shift (s) that maps the 100 Hz time axis onto the 64 Hz one (t64 = t100 + shift), and label agreement.

    The shift is the most common difference between stage-change times of the two files.
    """
    ta, sa = _stage_per_second(sid, "64Hz")
    tb, sb = _stage_per_second(sid, "100Hz")
    ca, cb = ta[1:][sa[1:] != sa[:-1]], tb[1:][sb[1:] != sb[:-1]]
    vals, cnt = np.unique((ca[:, None] - cb[None, :]).ravel(), return_counts=True)
    shift = int(vals[np.argmax(cnt)])
    lookup = pd.Series(sa, index=ta)
    lookup = lookup[~lookup.index.duplicated()]
    mapped = lookup.reindex(tb + shift).to_numpy()
    agree = float(np.mean(mapped == sb))
    return shift, agree


def _movement_on_grid(t: np.ndarray, acc: np.ndarray, grid: np.ndarray) -> np.ndarray:
    x = np.interp(grid, t, acc)
    return np.abs(np.diff(x, prepend=x[0]))


def _lag(xa: np.ndarray, xb_padded: np.ndarray) -> tuple[float, float]:
    """Lag (s) of xb relative to xa by normalised cross-correlation; xb_padded extends JOIN_MAX_LAG_S each side."""
    n, m = len(xa), JOIN_MAX_LAG_S * GRID_HZ
    if xa.std() == 0 or xb_padded.std() == 0:
        return np.nan, np.nan
    sa = (xa - xa.mean()) / xa.std()
    sb = xb_padded - xb_padded.mean()
    c = correlate(sb, sa, mode="valid", method="fft")
    energy = np.convolve(sb ** 2, np.ones(n), mode="valid")
    c = c / np.sqrt(energy * n + 1e-12)
    k = int(np.argmax(c))
    return (k - m) / GRID_HZ, float(c[k])


def join_lags(sid: str, shift: int, sig64: pd.DataFrame, sig100: pd.DataFrame) -> dict:
    """Wristband offset (s, + = 64 Hz signal is late) at the start and at the end of the 100 Hz coverage."""
    def mag(s):
        return np.sqrt(s["ACC_X"].astype(np.float64) ** 2 + s["ACC_Y"] ** 2 + s["ACC_Z"] ** 2).to_numpy()
    t64, a64 = sig64["TIMESTAMP"].to_numpy(), mag(sig64)
    t100, a100 = sig100["TIMESTAMP"].to_numpy() + shift, mag(sig100)
    out = {}
    for name, lo in [("start", t100[0]), ("end", t100[-1] - JOIN_WINDOW_S)]:
        grid = np.arange(np.ceil(lo), np.ceil(lo) + JOIN_WINDOW_S, 1 / GRID_HZ)
        pad = np.arange(grid[0] - JOIN_MAX_LAG_S, grid[-1] + JOIN_MAX_LAG_S + 1e-9, 1 / GRID_HZ)
        xa = _movement_on_grid(t100, a100, grid)
        xb = _movement_on_grid(t64, a64, pad)[:len(grid) + 2 * JOIN_MAX_LAG_S * GRID_HZ]
        out[f"lag_{name}_s"], out[f"corr_{name}"] = _lag(xa, xb)
    return out


# --------------------------------------------------------------------------- per-second summaries
def _per_second(sig: pd.DataFrame, fs: int, t_offset: float) -> pd.DataFrame:
    """Per-second wristband summaries of one file; ``t_offset`` is added to its time axis."""
    t = sig["TIMESTAMP"].to_numpy(dtype=np.float64) + t_offset
    sec = np.floor(t).astype(np.int64)
    s0 = sec[0]
    idx = sec - s0
    n = int(idx[-1]) + 1
    cnt = np.bincount(idx, minlength=n).astype(np.float64)
    cnt[cnt == 0] = np.nan

    def mean(x):
        return np.bincount(idx, weights=x, minlength=n) / cnt

    def std(x):
        m = mean(x)
        return np.sqrt(np.maximum(np.bincount(idx, weights=x * x, minlength=n) / cnt - m * m, 0))

    ax, ay, az = (sig[c].to_numpy(dtype=np.float64) / 64 for c in ("ACC_X", "ACC_Y", "ACC_Z"))  # 1/64 g -> g
    mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    bvp = sig["BVP"].to_numpy(dtype=np.float64)
    out = pd.DataFrame({
        "acc_std": std(mag), "acc_x": mean(ax), "acc_y": mean(ay), "acc_z": mean(az),
        "hr": mean(sig["HR"].to_numpy(dtype=np.float64)), "bvp_std": std(bvp),
        "eda": mean(sig["EDA"].to_numpy(dtype=np.float64)), "temp": mean(sig["TEMP"].to_numpy(dtype=np.float64)),
    }, index=pd.RangeIndex(s0, s0 + n, name="t"))
    out["hr_ppg"] = ppg_heart_rate(t, bvp, fs).reindex(out.index)
    return out


def participant_wrist_1hz(sid: str) -> tuple[pd.DataFrame, dict]:
    """Whole-night per-second wristband series of one participant on the 64 Hz label time axis."""
    sig64 = load_signals(sid, [*_WRIST_RAW, "Sleep_Stage"], "64Hz")
    sig100 = load_signals(sid, [*_WRIST_RAW, "SAO2"], "100Hz")
    shift, agree = label_shift(sid)
    lags = join_lags(sid, shift, sig64, sig100)
    for name in ("start", "end"):  # implausible offset (weak correlation, e.g. no movement) -> cohort default
        lag = lags[f"lag_{name}_s"]
        lags[f"lag_{name}_fallback"] = not (np.isfinite(lag) and abs(lag) <= MAX_PLAUSIBLE_LAG_S)
        if lags[f"lag_{name}_fallback"]:
            lags[f"lag_{name}_s"] = DEFAULT_LAG_S[name]

    s100 = _per_second(sig100, 100, shift)
    sao2 = sig100["SAO2"].to_numpy(dtype=np.float64) * 100
    sao2[(sao2 < 50) | (sao2 > 100)] = np.nan
    sec100 = np.floor(sig100["TIMESTAMP"].to_numpy() + shift).astype(np.int64)
    s100["sao2"] = pd.Series(sao2).groupby(sec100).mean().reindex(s100.index).to_numpy()
    first100, last100 = s100.index[0], s100.index[-1]

    t64 = sig64["TIMESTAMP"].to_numpy()
    grid = pd.RangeIndex(int(np.floor(t64[0])), int(np.floor(t64[-1])) + 1, name="t")
    parts = [s100.reindex(grid[(grid >= first100) & (grid <= last100)]).assign(src="100Hz")]
    for name, sel in [("start", grid[grid < first100]), ("end", grid[grid > last100])]:
        if len(sel) == 0:
            continue
        lag = lags[f"lag_{name}_s"]
        s64 = _per_second(sig64, 64, -lag)  # 64 Hz signal is late by `lag`: move it earlier
        parts.append(s64.reindex(sel).assign(sao2=np.nan, src="64Hz"))
    out = pd.concat(parts).sort_index()

    stage = pd.Series(sig64["Sleep_Stage"].astype(str).to_numpy()[::64],
                      index=np.floor(t64[::64]).astype(np.int64))
    out["stage"] = stage[~stage.index.duplicated()].reindex(out.index).ffill().to_numpy()
    out = out.reset_index()
    out.insert(0, "SID", sid)
    for c in WRIST_SERIES_COLUMNS:
        out[c] = out[c].astype(np.float32)

    info = {"SID": sid, "label_shift_s": shift, "label_agreement": agree, **lags,
            "covered_100Hz_from_s": int(first100), "covered_100Hz_to_s": int(last100),
            "night_start_s": int(grid[0]), "night_end_s": int(grid[-1]),
            "share_from_100Hz": float((out["src"] == "100Hz").mean())}
    return out, info


def _build(verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    sids = list_participants("100Hz")
    parts, infos = [], []
    for i, sid in enumerate(sids, 1):
        df, info = participant_wrist_1hz(sid)
        parts.append(df)
        infos.append(info)
        if verbose and (i % 10 == 0 or i == len(sids)):
            print(f"[wrist 1 Hz] {i}/{len(sids)} participants")
    return pd.concat(parts, ignore_index=True), pd.DataFrame(infos).set_index("SID")


_cache: dict = {}


def _ensure(rebuild: bool):
    from .config import CACHE_DIR
    sp = CACHE_DIR / f"wrist_1hz_v{WRIST_VERSION}.parquet"
    ap = CACHE_DIR / f"wrist_alignment_v{WRIST_VERSION}.parquet"
    if rebuild or not (sp.exists() and ap.exists()):
        sec, align = _build()
        sec.to_parquet(sp)
        align.to_parquet(ap)
    return sp, ap


def load_wrist_1hz(rebuild: bool = False) -> pd.DataFrame:
    """One row per second of every whole night (columns: WRIST_SERIES_COLUMNS, src, stage incl. 'P')."""
    sp, _ = _ensure(rebuild)
    sec = pd.read_parquet(sp)
    sec["stage"] = pd.Categorical(sec["stage"], categories=["P", *STAGES, "Missing"])
    sec["src"] = sec["src"].astype("category")
    return sec


def load_alignment(rebuild: bool = False) -> pd.DataFrame:
    """Per participant: label shift, wristband offsets at the joins and how much of the night is from 100 Hz."""
    _, ap = _ensure(rebuild)
    return pd.read_parquet(ap)


# --------------------------------------------------------------------------- 30 s epochs (incl. 'P')
def night_epochs() -> pd.DataFrame:
    """30 s epochs of the whole night on the 64 Hz label axis: the scored epochs of load_epochs('64Hz') plus
    epochs stepping back from the first scored epoch through the preparation phase (stage 'P')."""
    ep = load_epochs("64Hz")
    align = load_alignment()
    parts = []
    for sid, g in ep.groupby("SID", sort=True):
        g = g[["SID", "t_start_s", "stage"]].copy()
        g["stage"] = g["stage"].astype(str)
        first = g["t_start_s"].iloc[0]
        n_prep = int((first - align.loc[sid, "night_start_s"]) // EPOCH_S)
        prep = pd.DataFrame({"SID": sid, "t_start_s": first - EPOCH_S * np.arange(n_prep, 0, -1), "stage": "P"})
        parts.append(pd.concat([prep, g], ignore_index=True))
    out = pd.concat(parts, ignore_index=True)
    out["epoch"] = out.groupby("SID").cumcount()
    out["stage"] = pd.Categorical(out["stage"], categories=["P", *STAGES, "Missing"])
    return out


def _epoch_features_one(sid: str, ep: pd.DataFrame, sec: pd.DataFrame) -> pd.DataFrame:
    """Raw (not yet normalised) features of every 30 s epoch of one night."""
    t = sec["t"].to_numpy()
    starts = np.searchsorted(t, ep["t_start_s"].to_numpy())
    idx = np.minimum(starts[:, None] + np.arange(EPOCH_S), len(t) - 1)

    def m(col):
        return sec[col].to_numpy(dtype=np.float64)[idx]

    act = np.log10(m("acc_std") + 1e-3)
    ang = np.degrees(np.arctan2(m("acc_z"), np.sqrt(m("acc_x") ** 2 + m("acc_y") ** 2)))
    hr_ppg, bvp = m("hr_ppg"), m("bvp_std")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = pd.DataFrame({
            "SID": sid, "epoch": ep["epoch"].to_numpy(), "t_start_s": ep["t_start_s"].to_numpy(),
            "stage": ep["stage"].astype(str).to_numpy(),
            "act_mean": np.nanmean(act, axis=1), "act_max": np.nanmax(act, axis=1),
            "angle_change": np.nanmean(np.abs(np.diff(ang, axis=1)), axis=1),
            "angle": np.nanmedian(ang, axis=1),
            "hr_ppg_mean": np.nanmean(hr_ppg, axis=1), "hr_ppg_std": np.nanstd(hr_ppg, axis=1),
            "hr_ppg_coverage": np.mean(np.isfinite(hr_ppg), axis=1),
            "hr_e4_mean": np.nanmean(m("hr"), axis=1), "hr_e4_std": np.nanstd(m("hr"), axis=1),
            "bvp_amp": np.log10(np.nanmedian(bvp, axis=1) + 1e-3),
            "eda_mean": np.nanmean(m("eda"), axis=1), "eda_std": np.nanstd(m("eda"), axis=1),
            "temp_mean": np.nanmean(m("temp"), axis=1),
            "src_100Hz": np.mean(sec["src"].to_numpy()[idx] == "100Hz", axis=1),
        })
    # beat-to-beat variability from the per-second pulse heart rate (successive differences, bpm)
    d = np.diff(hr_ppg, axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out["hr_ppg_rmssd"] = np.sqrt(np.nanmean(d ** 2, axis=1))
    out.loc[out["hr_ppg_coverage"] < 0.5, ["hr_ppg_mean", "hr_ppg_std", "hr_ppg_rmssd"]] = np.nan
    return out


def build_wrist_epochs(verbose: bool = True) -> pd.DataFrame:
    sec_all = load_wrist_1hz()
    eps = night_epochs()
    parts = []
    for i, (sid, ep) in enumerate(eps.groupby("SID", sort=True), 1):
        parts.append(_epoch_features_one(sid, ep, sec_all[sec_all["SID"] == sid].reset_index(drop=True)))
        if verbose and (i % 20 == 0 or i == eps["SID"].nunique()):
            print(f"[wrist epochs] {i}/{eps['SID'].nunique()} participants")
    return pd.concat(parts, ignore_index=True)


def load_wrist_epochs(rebuild: bool = False) -> pd.DataFrame:
    """Raw wristband features for every 30 s epoch of the whole night, incl. the preparation phase ('P')."""
    ep = cached_parquet(f"wrist_epochs_v{WRIST_VERSION}.{EPOCH_FEATURES_VERSION}", build_wrist_epochs,
                        rebuild=rebuild)
    ep["stage"] = pd.Categorical(ep["stage"], categories=["P", *STAGES, "Missing"])
    return ep
