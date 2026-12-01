"""Pulse-wave analysis of the E4 wristband PPG (BVP): beats, fiducial points, blood-pressure surrogates and
PPG-derived respiration. Used by estimationparameters.ipynb.

Typical use::

    from dreamt import ppg
    beats = ppg.load_beats()       # one row per detected beat, all participants (cached, first run ~30 min)
    rr = ppg.load_resp_windows()   # one row per 60 s window: PPG-derived and PSG reference breathing rate
    ev = ppg.load_events_100hz()   # respiratory events from the 100 Hz files (same clock as the signals)

Everything here uses the 100 Hz files only (E4 signals resampled by the dataset authors and aligned with the
PSG), so the wristband signals, the PSG ECG / breathing signals, the stages and the events share one clock.

Processing (references in the notebook):
* Band-pass 0.5-8 Hz, 4th-order Chebyshev II (Liang et al. 2018 found Chebyshev II of order 4 best for PPG).
* Systolic peaks: Elgendi et al. (2013) two-moving-average detector via NeuroKit2 ``ppg_findpeaks``.
* Fiducial points per beat from the PPG and its 1st / 2nd derivatives (VPG / APG): onset, maximum upslope,
  systolic peak, APG a- and b-waves, dicrotic notch (APG e-wave) and diastolic peak.
* Beat quality: correlation with the local median beat template (template matching).
"""
from __future__ import annotations

import warnings

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.signal import cheby2, filtfilt, find_peaks, savgol_filter, welch, butter

from .config import CACHE_DIR, EVENT_COLS, SLEEP_STAGES, STAGES
from .data import cached_parquet, list_participants, load_signals

FS = 100
PPG_VERSION = 1
RESP_VERSION = 1
LAG_MIN_CORR = 0.5     # ECG-vs-pulse heart-rate correlation needed to trust the E4 delay estimate of a window
SQI_MIN = 0.9          # beat counts as good quality if it correlates >= 0.9 with the local median beat
RESP_WINDOW_S = 60     # breathing rate is estimated in 60 s windows ...
RESP_STEP_S = 30       # ... every 30 s
RESP_BAND = (0.1, 0.5)  # 6-30 breaths/min
RESP_FS = 4            # beat-by-beat respiratory signals are resampled at 4 Hz
FUSION_MAX_SD = 4.0    # smart fusion (Karlen et al. 2013): keep a window only if the estimates agree within SD < 4 bpm


# --------------------------------------------------------------------------- filtering
def bandpass(x: np.ndarray, lo: float = 0.5, hi: float = 8.0, fs: int = FS, order: int = 4) -> np.ndarray:
    """Zero-phase Chebyshev II band-pass (20 dB stop-band attenuation)."""
    b, a = cheby2(order, 20, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, np.nan_to_num(x))


def lowpass(x: np.ndarray, hi: float = 8.0, fs: int = FS) -> np.ndarray:
    """Low-pass only (keeps the slow baseline wander used for respiration)."""
    b, a = butter(3, hi / (fs / 2), btype="low")
    return filtfilt(b, a, np.nan_to_num(x))


def derivatives(f: np.ndarray, fs: int = FS) -> tuple[np.ndarray, np.ndarray]:
    """1st (VPG) and 2nd (APG) derivatives, Savitzky-Golay smoothed (9 samples = 90 ms, cubic)."""
    d1 = savgol_filter(f, 9, 3, deriv=1, delta=1 / fs)
    d2 = savgol_filter(f, 9, 3, deriv=2, delta=1 / fs)
    return d1, d2


# --------------------------------------------------------------------------- beats and fiducial points
def systolic_peaks_elgendi(f: np.ndarray, fs: int = FS) -> np.ndarray:
    """Systolic peaks with the package method: Elgendi (2013) detector on the NeuroKit2-cleaned signal,
    refined to the local maximum of ``f`` within +-100 ms. On the E4 signal it often counts the diastolic
    wave as an extra beat when the heart rate is low (see the notebook)."""
    clean = nk.ppg_clean(f, sampling_rate=fs, method="elgendi")
    pk = np.asarray(nk.ppg_findpeaks(clean, sampling_rate=fs, method="elgendi")["PPG_Peaks"], dtype=int)
    w = int(0.1 * fs)
    idx = np.clip(pk[:, None] + np.arange(-w, w + 1), 0, len(f) - 1)
    return np.unique(idx[np.arange(len(pk)), np.argmax(f[idx], axis=1)])


def local_period(f: np.ndarray, fs: int = FS, window_s: int = 10) -> np.ndarray:
    """Heart period (s) per sample: dominant frequency (36-150 beats/min) of the PPG in 10 s windows."""
    n = window_s * fs
    per = []
    for s in range(0, max(len(f) - n, 1), n):
        fr, p = welch(f[s:s + n], fs=fs, nperseg=min(n, len(f)), nfft=4096)
        band = (fr > 0.6) & (fr < 2.5)
        per.append(1 / fr[band][np.argmax(p[band])] if p[band].sum() > 0 else 1.0)
    per = np.repeat(per, n)
    return np.r_[per, np.full(max(len(f) - len(per), 0), per[-1])][:len(f)]


def systolic_peaks(f: np.ndarray, fs: int = FS) -> np.ndarray:
    """Systolic peaks, adaptive to the local heart period: all local maxima >= 0.3 s apart, and of any two
    closer than 65% of the local period (from the spectrum of the surrounding 10 s), only the higher is kept.
    This removes the diastolic waves that the Elgendi detector counts as beats at low heart rates."""
    per = local_period(f, fs)
    cand, _ = find_peaks(f, distance=int(0.3 * fs))
    if not len(cand):
        return cand
    keep = [cand[0]]
    for c in cand[1:]:
        if c - keep[-1] < 0.65 * per[c] * fs:
            if f[c] > f[keep[-1]]:
                keep[-1] = c
        else:
            keep.append(c)
    return np.asarray(keep, dtype=int)


def fiducials(f: np.ndarray, raw: np.ndarray, sp: np.ndarray, fs: int = FS) -> pd.DataFrame:
    """Fiducial points and features of every beat (systolic peak ``sp[i]``; beat = previous onset .. next onset).

    onset  : minimum of the PPG between the previous systolic peak and this one (pulse foot)
    ms     : maximum upslope (max of the 1st derivative) between onset and systolic peak
    a, b   : APG a-wave (max of 2nd derivative before ms) and b-wave (first min of 2nd derivative after a)
    dn     : dicrotic notch = APG e-wave: first local max of the 2nd derivative after the systolic peak, in the
             first 60% of the descending part
    dp     : diastolic peak = first local max of the PPG after dn ('peak'); if there is none, the point after dn
             where the downslope is flattest, i.e. local max of the 1st derivative ('inflection')
    """
    d1, d2 = derivatives(f, fs)
    n = len(sp)
    on = np.full(n, -1)
    for i in range(n):
        lo = sp[i - 1] if i > 0 else max(sp[i] - int(1.5 * fs), 0)
        if sp[i] - lo < 3:
            continue
        on[i] = lo + int(np.argmin(f[lo:sp[i]]))
    rows = []
    for i in range(1, n - 1):
        o, s, o_next = on[i], sp[i], on[i + 1]
        if o < 0 or o_next <= s or s - o < 3 or (o_next - o) > 2 * fs or (o_next - o) < 0.33 * fs:
            continue
        ms = o + int(np.argmax(d1[o:s + 1]))
        a = o + int(np.argmax(d2[o:ms + 1])) if ms > o else o
        b_rel = np.argmin(d2[a:s + 1]) if s > a else 0
        b = a + int(b_rel)
        desc = np.arange(s + 1, s + 1 + int(0.6 * (o_next - s)))
        dn = dp = -1
        kind = "none"
        if len(desc) > 4:
            pk2, _ = find_peaks(d2[desc])
            if len(pk2):
                dn = int(desc[pk2[0]])
                after = np.arange(dn, o_next)
                pk, _ = find_peaks(f[after])
                if len(pk):
                    dp, kind = int(after[pk[0]]), "peak"
                else:
                    pk1, _ = find_peaks(d1[after])
                    if len(pk1):
                        dp, kind = int(after[pk1[0]]), "inflection"
        amp = f[s] - f[o]
        half = f[o] + amp / 2
        above = np.flatnonzero(f[o:o_next] >= half)
        rows.append({
            "i_on": o, "i_sp": s, "i_ms": ms, "i_a": a, "i_b": b, "i_dn": dn, "i_dp": dp, "dp_kind": kind,
            "amp": amp, "rise_ms": (s - o) * 1000 / fs, "ibi_ms": (o_next - o) * 1000 / fs,
            "upslope": d1[ms] / amp if amp > 0 else np.nan,             # max upslope relative to amplitude (1/s)
            "pw50_ms": len(above) * 1000 / fs,                          # pulse width at half amplitude
            "b_a": d2[b] / d2[a] if d2[a] > 0 else np.nan,              # APG b/a ratio (arterial stiffness)
            "ri": (f[dp] - f[o]) / amp if dp >= 0 and amp > 0 else np.nan,  # reflection index
            "dt_sp_dp_ms": (dp - s) * 1000 / fs if dp >= 0 else np.nan,      # systolic-to-diastolic peak time
            "baseline": raw[o],                                          # for respiration (baseline wander)
        })
    return pd.DataFrame(rows)


def template_sqi(f: np.ndarray, on: np.ndarray, n_template: int = 30, fs: int = FS) -> np.ndarray:
    """Correlation of each beat (resampled to 50 points) with the median of the surrounding beats."""
    beats = np.full((len(on) - 1, 50), np.nan)
    for i in range(len(on) - 1):
        seg = f[on[i]:on[i + 1]]
        if 0.33 * fs <= len(seg) <= 2 * fs:
            beats[i] = np.interp(np.linspace(0, len(seg) - 1, 50), np.arange(len(seg)), seg)
    sqi = np.full(len(on), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(len(beats)):
            if np.isnan(beats[i, 0]):
                continue
            lo, hi = max(0, i - n_template // 2), min(len(beats), i + n_template // 2)
            tmpl = np.nanmedian(beats[lo:hi], axis=0)
            sqi[i] = np.corrcoef(beats[i], tmpl)[0, 1]
    return sqi


# --------------------------------------------------------------------------- ECG reference: R peaks and PAT
def r_peaks(ecg: np.ndarray, fs: int = FS) -> np.ndarray:
    _, info = nk.ecg_peaks(nk.ecg_clean(np.nan_to_num(ecg), sampling_rate=fs), sampling_rate=fs)
    return np.asarray(info["ECG_R_Peaks"], dtype=int)


def ecg_ppg_lag(r: np.ndarray, sp: np.ndarray, n: int, fs: int = FS, window_s: int = 300,
                max_lag_s: float = 15.0, min_corr: float = LAG_MIN_CORR) -> pd.DataFrame:
    """Delay (s) of the wristband pulse relative to the PSG ECG in 5-min windows.

    The two heart-rate series (from R peaks and from systolic peaks) are high-passed (30 s) so that only the
    beat-to-beat rhythm remains, and cross-correlated within +-15 s. The lag at the correlation maximum is the
    delay of the E4 signal (clock offset + pulse arrival time). Windows with correlation < ``min_corr`` are
    marked unreliable. Returns one row per window: centre (sample), lag_s, corr, reliable.
    """
    g = 10
    t = np.arange(0, n / fs, 1 / g)

    def hr_series(idx):
        tt, rr = idx[1:] / fs, np.diff(idx) / fs
        ok = (rr > 0.33) & (rr < 2)
        if ok.sum() < 10:
            return np.full(len(t), np.nan)
        x = np.interp(t, tt[ok], 60 / rr[ok])
        return x - pd.Series(x).rolling(30 * g, center=True, min_periods=1).mean().to_numpy()

    ha, hb = hr_series(r), hr_series(sp)
    m, w = int(max_lag_s * g), window_s * g
    rows = []
    for st in range(m, len(t) - w - m, w):
        a = ha[st:st + w]
        if not np.isfinite(a).all() or a.std() == 0:
            continue
        a = (a - a.mean()) / a.std()
        segs = np.lib.stride_tricks.sliding_window_view(hb[st - m:st + m + w], w)  # (2m+1, w)
        sd = segs.std(axis=1)
        c = np.where(sd > 0, ((segs - segs.mean(axis=1, keepdims=True)) * a).mean(axis=1) / np.where(sd > 0, sd, 1), -1)
        k = int(np.argmax(c))
        rows.append({"centre": (st + w / 2) / g * fs, "lag_s": (k - m) / g, "corr": c[k], "reliable": c[k] >= min_corr})
    return pd.DataFrame(rows, columns=["centre", "lag_s", "corr", "reliable"])


def beat_lag(idx: np.ndarray, lags: pd.DataFrame, fs: int = FS, max_gap_min: float = 30) -> np.ndarray:
    """E4 delay (s) at each beat: interpolated between reliable windows (smoothed over 5 windows); NaN when the
    nearest reliable window is more than 30 min away."""
    good = lags[lags["reliable"]]
    if len(good) < 2:
        return np.full(len(idx), np.nan)
    c = good["centre"].to_numpy()
    lag = pd.Series(good["lag_s"].to_numpy()).rolling(5, center=True, min_periods=1).median().to_numpy()
    out = np.interp(idx, c, lag)
    dist = np.abs(idx[:, None] - c[None, :]).min(axis=1) if len(idx) * len(c) < 5e7 else np.zeros(len(idx))
    out[dist > max_gap_min * 60 * fs] = np.nan
    return out


def pulse_arrival(r: np.ndarray, on: np.ndarray, lag_s: np.ndarray, fs: int = FS) -> np.ndarray:
    """ECG-R-to-pulse-onset delay (ms) per beat, pairing each onset with the R peak nearest to (onset - lag).
    It contains an unknown constant offset (the E4 clock), so only its *changes* are interpretable."""
    out = np.full(len(on), np.nan)
    ok = np.isfinite(lag_s)
    if not ok.any() or len(r) < 2:
        return out
    target = on[ok] - lag_s[ok] * fs
    j = np.clip(np.searchsorted(r, target), 1, len(r) - 1)
    near = np.where(np.abs(r[j] - target) < np.abs(r[j - 1] - target), r[j], r[j - 1])
    d = (on[ok] - near) / fs * 1000
    d[np.abs(near - target) > 0.2 * fs] = np.nan  # no R peak close to the expected position
    out[ok] = d
    return out


# --------------------------------------------------------------------------- respiratory events (100 Hz clock)
def events_one(sig: pd.DataFrame, sid: str) -> pd.DataFrame:
    t = sig["TIMESTAMP"].to_numpy()
    stage = sig["Sleep_Stage"].astype(str).to_numpy()
    rows = []
    for col in EVENT_COLS:
        d = np.diff(np.r_[0, sig[col].to_numpy(), 0])
        st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for a, b in zip(st, en):
            rows.append({"SID": sid, "type": col, "onset_s": t[a], "end_s": t[b - 1], "duration_s": (b - a) / FS,
                         "stage": stage[a]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- one night
def process_night(sid: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Beat table, 60 s respiration windows and events of one participant (100 Hz file)."""
    sig = load_signals(sid, ["TIMESTAMP", "BVP", "ECG", "THORAX", "ABDOMEN", "Sleep_Stage", *EVENT_COLS], "100Hz")
    t = sig["TIMESTAMP"].to_numpy()
    stage = sig["Sleep_Stage"].astype(str).to_numpy()
    bvp = sig["BVP"].to_numpy(dtype=np.float64)
    f = bandpass(bvp)
    raw = lowpass(bvp)
    sp = systolic_peaks(f)
    beats = fiducials(f, raw, sp)
    beats["sqi"] = template_sqi(f, beats["i_on"].to_numpy())
    r = r_peaks(sig["ECG"].to_numpy(dtype=np.float64))
    lags = ecg_ppg_lag(r, beats["i_sp"].to_numpy(), len(f))
    beats["lag_s"] = beat_lag(beats["i_sp"].to_numpy(), lags)
    beats["pat_ms"] = pulse_arrival(r, beats["i_on"].to_numpy(), beats["lag_s"].to_numpy())
    beats.insert(0, "SID", sid)
    beats["t_on"] = t[beats["i_on"]]
    beats["t_sp"] = t[beats["i_sp"]]
    beats["stage"] = stage[beats["i_sp"]]
    beats["hr"] = 60000 / beats["ibi_ms"]
    lags.insert(0, "SID", sid)
    lags["t"] = t[np.clip(lags["centre"].astype(int), 0, len(t) - 1)]

    resp = resp_windows(sid, beats, sig, t, stage)
    ev = events_one(sig, sid)
    return beats, resp, ev, lags


# --------------------------------------------------------------------------- respiration
def _resample(times: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    ok = np.isfinite(values)
    if ok.sum() < 4:
        return np.full(len(grid), np.nan)
    return np.interp(grid, times[ok], values[ok])


def spectral_rate(x: np.ndarray, fs: float) -> tuple[float, float]:
    """Breathing rate (breaths/min) = frequency of the largest spectral peak in RESP_BAND, and the share of
    in-band power at that peak (+-0.03 Hz), a simple measure of how clear the rhythm is."""
    x = x - np.nanmean(x)
    if not np.isfinite(x).all() or x.std() == 0:
        return np.nan, np.nan
    nfft = 1024
    fr, p = welch(x * np.hanning(len(x)), fs=fs, nperseg=len(x), nfft=nfft, window="boxcar")
    band = (fr >= RESP_BAND[0]) & (fr <= RESP_BAND[1])
    if not band.any() or p[band].sum() == 0:
        return np.nan, np.nan
    k = np.argmax(p * band)
    clarity = p[(np.abs(fr - fr[k]) <= 0.03) & band].sum() / p[band].sum()
    return fr[k] * 60, clarity


def resp_signals(beats: pd.DataFrame, grid_s: np.ndarray) -> dict[str, np.ndarray]:
    """The three respiratory modulations of the PPG (Charlton et al. 2016), resampled at RESP_FS:
    baseline wander (BW / RIIV), amplitude modulation (AM / RIAV) and frequency modulation (FM / RIFV)."""
    good = beats["sqi"] >= SQI_MIN
    tt = beats.loc[good, "t_sp"].to_numpy()
    out = {"BW": _resample(tt, beats.loc[good, "baseline"].to_numpy(), grid_s),
           "AM": _resample(tt, beats.loc[good, "amp"].to_numpy(), grid_s),
           "FM": _resample(tt, beats.loc[good, "ibi_ms"].to_numpy(), grid_s)}
    b, a = butter(2, [RESP_BAND[0] / (RESP_FS / 2), RESP_BAND[1] / (RESP_FS / 2)], btype="band")
    for k, v in out.items():
        out[k] = filtfilt(b, a, v) if np.isfinite(v).all() and len(v) > 30 else v
    return out


def resp_windows(sid: str, beats: pd.DataFrame, sig: pd.DataFrame, t: np.ndarray, stage: np.ndarray) -> pd.DataFrame:
    """PPG-derived and PSG reference breathing rate in 60 s windows (every 30 s)."""
    grid = np.arange(t[0], t[-1], 1 / RESP_FS)
    mods = resp_signals(beats, grid)
    # PSG reference: chest and abdominal effort belts, decimated to 4 Hz after the same band-pass
    b, a = butter(2, [RESP_BAND[0] / (FS / 2), RESP_BAND[1] / (FS / 2)], btype="band")
    belts = {k: np.interp(grid, t, filtfilt(b, a, np.nan_to_num(sig[c].to_numpy(dtype=np.float64))))
             for k, c in [("thorax", "THORAX"), ("abdomen", "ABDOMEN")]}
    ev_any = sig[EVENT_COLS].to_numpy().max(axis=1)
    good_t = beats.loc[beats["sqi"] >= SQI_MIN, "t_sp"].to_numpy()
    n_w, n_s = RESP_WINDOW_S * RESP_FS, RESP_STEP_S * RESP_FS
    rows = []
    for start in range(0, len(grid) - n_w, n_s):
        sl = slice(start, start + n_w)
        t0, t1 = grid[start], grid[start + n_w - 1]
        i0, i1 = np.searchsorted(t, [t0, t1])
        st = pd.Series(stage[i0:i1]).mode()
        row = {"SID": sid, "t_start": t0, "stage": st.iloc[0] if len(st) else "Missing",
               "event": bool(ev_any[i0:i1].max()) if i1 > i0 else False,
               "good_beat_share": np.sum((good_t >= t0) & (good_t < t1)) / max(len(beats[(beats["t_sp"] >= t0) & (beats["t_sp"] < t1)]), 1)}
        for k, v in {**mods, **belts}.items():
            row[f"rr_{k}"], row[f"clarity_{k}"] = spectral_rate(v[sl], RESP_FS)
        rows.append(row)
    out = pd.DataFrame(rows)
    est = out[["rr_BW", "rr_AM", "rr_FM"]]
    agree = est.std(axis=1, ddof=0) <= FUSION_MAX_SD
    out["rr_fused"] = est.mean(axis=1).where(agree & (out["good_beat_share"] >= 0.8))
    ref_ok = (out["rr_thorax"] - out["rr_abdomen"]).abs() <= 2
    out["rr_ref"] = out[["rr_thorax", "rr_abdomen"]].mean(axis=1).where(ref_ok)
    return out


# --------------------------------------------------------------------------- whole cohort (cached)
def _build(verbose: bool = True):
    beats, resp, evs, lags = [], [], [], []
    sids = list_participants("100Hz")
    for i, sid in enumerate(sids, 1):
        b, r, e, lg = process_night(sid)
        beats.append(b)
        resp.append(r)
        evs.append(e)
        lags.append(lg)
        if verbose and (i % 5 == 0 or i == len(sids)):
            print(f"[PPG] {i}/{len(sids)} participants")
    return (pd.concat(beats, ignore_index=True), pd.concat(resp, ignore_index=True), pd.concat(evs, ignore_index=True),
            pd.concat(lags, ignore_index=True))


def _paths():
    return (CACHE_DIR / f"ppg_beats_v{PPG_VERSION}.parquet", CACHE_DIR / f"ppg_resp_v{PPG_VERSION}.{RESP_VERSION}.parquet",
            CACHE_DIR / f"events_100Hz_v{PPG_VERSION}.parquet", CACHE_DIR / f"ppg_lags_v{PPG_VERSION}.parquet")


def _ensure(rebuild: bool = False):
    paths = _paths()
    if rebuild or not all(p.exists() for p in paths):
        for df, p in zip(_build(), paths):
            df.to_parquet(p)
    return paths


def load_beats(rebuild: bool = False) -> pd.DataFrame:
    """One row per detected beat of every 100 Hz night (fiducial indices, features, quality, relative PAT)."""
    return pd.read_parquet(_ensure(rebuild)[0])


def load_resp_windows(rebuild: bool = False) -> pd.DataFrame:
    """One row per 60 s window: breathing rate from each PPG modulation, fused estimate and PSG reference."""
    return pd.read_parquet(_ensure(rebuild)[1])


def load_events_100hz(rebuild: bool = False) -> pd.DataFrame:
    """Respiratory events read from the 100 Hz files (same clock as the 100 Hz signals)."""
    ev = pd.read_parquet(_ensure(rebuild)[2])
    ev["in_sleep"] = ev["stage"].isin(SLEEP_STAGES)
    return ev


def load_lags(rebuild: bool = False) -> pd.DataFrame:
    """E4-vs-ECG delay per 5-min window (lag_s, corr, reliable) for every participant."""
    return pd.read_parquet(_ensure(rebuild)[3])


# --------------------------------------------------------------------------- beats on the PSG clock
def beats_on_psg_clock(beats: pd.DataFrame, lags: pd.DataFrame, min_reliable_share: float = 0.3,
                       min_windows: int = 3) -> tuple[pd.DataFrame, pd.Series, float]:
    """Add ``lag_used`` and ``t_psg`` (beat time on the PSG clock) to the beat table.

    The E4 delay of each beat is its own 5-min window estimate where reliable; otherwise the participant's median
    of reliable windows (if it has >= ``min_windows``); otherwise the cohort median over participants with at
    least ``min_reliable_share`` reliable windows. Returns (beats, participant medians, cohort median).
    """
    rel = lags[lags["reliable"]]
    share = lags.groupby("SID")["reliable"].mean()
    part = rel.groupby("SID")["lag_s"].median()
    cohort = float(part[share.reindex(part.index) >= min_reliable_share].median())
    part = part.where(rel.groupby("SID").size().reindex(part.index) >= min_windows)
    beats = beats.copy()
    beats["lag_used"] = beats["lag_s"].fillna(beats["SID"].map(part)).fillna(cohort)
    beats["t_psg"] = beats["t_sp"] - beats["lag_used"]
    return beats, part, cohort


# --------------------------------------------------------------------------- respiratory envelopes (1 Hz)
ENVELOPE_VERSION = 2   # v2: all participants (v1 skipped nights without events)
ENVELOPE_CAP = 500     # % of the sleep median; a few nights have a near-zero median (e.g. a flat belt)


def resp_envelopes(sid: str, beats_psg: pd.DataFrame) -> pd.DataFrame:
    """1 Hz envelopes of the PPG respiratory modulations (BW, AM) and of the chest belt for one night.

    Envelope = SD over a 10 s moving window of the band-passed (0.1-0.5 Hz) respiratory signal, expressed as % of
    the participant's median during sleep and capped at ENVELOPE_CAP. Times are on the 100 Hz (PSG) clock; the
    PPG beats must already be on that clock (``beats_on_psg_clock``)."""
    g = beats_psg[beats_psg["SID"] == sid].sort_values("t_psg")
    s = load_signals(sid, ["TIMESTAMP", "THORAX"], "100Hz")
    t = s["TIMESTAMP"].to_numpy()
    grid = np.arange(np.ceil(t[0]), np.floor(t[-1]), 1 / RESP_FS)
    mods = resp_signals(g.assign(t_sp=g["t_psg"]), grid)
    b, a = butter(2, [RESP_BAND[0] / (FS / 2), RESP_BAND[1] / (FS / 2)], btype="band")
    belt = np.interp(grid, t, filtfilt(b, a, np.nan_to_num(s["THORAX"].to_numpy(dtype=np.float64))))
    raw = pd.DataFrame({"BW": mods["BW"], "AM": mods["AM"], "belt": belt}, index=grid)
    env = raw.rolling(10 * RESP_FS, center=True, min_periods=RESP_FS * 5).std()
    env = env.groupby(np.floor(env.index).astype(int)).mean()
    stage = pd.Series(g["stage"].to_numpy(), index=np.round(g["t_psg"]).astype(int))
    stage = stage[~stage.index.duplicated()].reindex(env.index).ffill()
    med = env[stage.isin(SLEEP_STAGES).to_numpy()].median().replace(0, np.nan)
    out = (100 * env / med).clip(upper=ENVELOPE_CAP)
    return out.reset_index(names="t").assign(SID=sid)


def load_resp_envelopes(rebuild: bool = False) -> pd.DataFrame:
    """1 Hz respiratory envelopes (BW, AM, belt; % of sleep median) of every night. First run ~5 min."""
    def build():
        b, _, _ = beats_on_psg_clock(load_beats(), load_lags())
        sids = list_participants("100Hz")
        parts = []
        for i, sid in enumerate(sids, 1):
            parts.append(resp_envelopes(sid, b))
            if i % 20 == 0:
                print(f"[envelopes] {i}/{len(sids)}")
        return pd.concat(parts, ignore_index=True)
    return cached_parquet(f"ppg_resp_envelopes_v{ENVELOPE_VERSION}", build, rebuild=rebuild)


def pause_runs(env: np.ndarray, mask: np.ndarray | None = None, thr: float = 50, min_s: int = 10) -> int:
    """Number of 'breathing pauses': runs of >= ``min_s`` consecutive seconds where the envelope is below ``thr``
    % of its sleep median (and inside ``mask``, if given). Missing values count as normal breathing."""
    x = np.nan_to_num(np.asarray(env, float), nan=100.0)
    below = x < thr
    if mask is not None:
        below &= np.asarray(mask, bool)
    edges = np.flatnonzero(np.diff(np.r_[0, below.astype(int), 0]))
    return int(np.sum((edges[1::2] - edges[::2]) >= min_s))
