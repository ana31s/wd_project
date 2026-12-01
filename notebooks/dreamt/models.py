"""Shared modelling and evaluation helpers: participant-wise folds, cross-validated prediction, agreement metrics.

Every model in analysis.ipynb is evaluated the same way:

* ``make_folds`` assigns each participant to one of 5 folds, balanced across the four AHI severity groups.
  The same folds are used in every step, so all predictions of a participant come from models that never saw
  that participant, and the whole chain (sleep -> events -> AHI) stays out-of-sample.
* ``cv_predict`` trains on 4 folds and predicts the 5th. When a decision threshold must be chosen, it is tuned
  on a quarter of the *training* participants held out from an extra model fit (never on the test fold).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold

from .config import SEVERITY_CUTS, SEVERITY_ORDER

N_FOLDS = 5
SEED = 0


# --------------------------------------------------------------------------- folds and preprocessing
def make_folds(info: pd.DataFrame, n_splits: int = N_FOLDS, seed: int = SEED) -> pd.Series:
    """Fold number (0..n_splits-1) per participant, stratified by AHI severity group."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = pd.Series(-1, index=info.index, name="fold")
    for k, (_, test) in enumerate(skf.split(info.index, info["AHI_SEVERITY"].cat.codes)):
        fold.iloc[test] = k
    return fold


def robust_z(df: pd.DataFrame, cols: list[str], by: str = "SID") -> pd.DataFrame:
    """Each value relative to its participant's night: (x - median) / IQR (SD if the IQR is 0)."""
    g = df.groupby(by, observed=True)[cols]
    med = g.transform("median")
    iqr = g.transform(lambda x: x.quantile(0.75) - x.quantile(0.25))
    sd = g.transform("std")
    scale = iqr.where(iqr > 0, sd).replace(0, np.nan)
    return (df[cols] - med) / scale


def rolling(df: pd.DataFrame, cols: list[str], window: int, by: str = "SID", how: str = "mean",
            where: str = "center") -> pd.DataFrame:
    """Rolling statistic within each participant. ``where``: 'center', 'past' (excl. current) or 'future'."""
    def f(x):
        if where == "future":
            x = x.iloc[::-1]
        r = x.rolling(window, center=(where == "center"), min_periods=1)
        r = getattr(r, how)()
        if where == "past":
            r = r.shift(1)
        if where == "future":
            r = r.iloc[::-1].shift(-1)
        return r
    return df.groupby(by, observed=True, group_keys=False)[cols].apply(f)


# --------------------------------------------------------------------------- cross-validation
def cv_predict(df: pd.DataFrame, features: list[str], target: str, folds: pd.Series,
               make_model: Callable, train_mask: pd.Series | None = None,
               tune: Callable[[pd.DataFrame, np.ndarray], float] | None = None,
               inner_frac: float = 0.25, seed: int = SEED, verbose: bool = True) -> tuple[pd.Series, pd.Series]:
    """Out-of-fold probabilities of ``target`` for every row of ``df`` (participant-wise folds).

    ``train_mask`` restricts which rows are used for fitting (predictions are made for all rows).
    ``tune(rows, proba) -> threshold``, if given, is applied to an inner hold-out of training participants;
    the returned Series ``thr`` holds the threshold of each row's fold.
    """
    fold_of_row = df["SID"].map(folds).to_numpy()
    fit_ok = np.ones(len(df), bool) if train_mask is None else train_mask.to_numpy()
    proba = np.full(len(df), np.nan)
    thr = np.full(len(df), np.nan)
    X, y = df[features], df[target].to_numpy()
    rng = np.random.default_rng(seed)
    for k in sorted(folds.unique()):
        test = fold_of_row == k
        train = ~test & fit_ok
        if tune is not None:
            train_sids = np.array(sorted(df.loc[~test, "SID"].unique()))
            val_sids = rng.choice(train_sids, size=int(round(inner_frac * len(train_sids))), replace=False)
            is_val = df["SID"].isin(val_sids).to_numpy()
            m = make_model().fit(X[train & ~is_val], y[train & ~is_val])
            val_rows = ~test & is_val
            t = tune(df[val_rows], m.predict_proba(X[val_rows])[:, 1])
            thr[test] = t
        m = make_model().fit(X[train], y[train])
        proba[test] = m.predict_proba(X[test])[:, 1]
        if verbose:
            print(f"  fold {k + 1}/{folds.nunique()} done", end="\r")
    if verbose:
        print()
    return pd.Series(proba, index=df.index), pd.Series(thr, index=df.index)


# --------------------------------------------------------------------------- agreement metrics
def icc_a1(est, ref) -> float:
    """Intraclass correlation ICC(A,1): two-way random effects, absolute agreement, single measurement."""
    x = np.column_stack([est, ref]).astype(float)
    x = x[np.isfinite(x).all(axis=1)]
    n, k = x.shape
    grand = x.mean()
    msr = k * ((x.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    sse = ((x - x.mean(axis=1, keepdims=True) - x.mean(axis=0, keepdims=True) + grand) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def agreement(est, ref) -> dict:
    """Night-level agreement of an estimate with the PSG reference (Bland-Altman, ICC, Spearman, MAE)."""
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    ok = np.isfinite(est) & np.isfinite(ref)
    est, ref = est[ok], ref[ok]
    d = est - ref
    bias, sd = d.mean(), d.std(ddof=1)
    slope = stats.linregress((est + ref) / 2, d).slope  # proportional bias: error changes with magnitude
    return {"n": int(ok.sum()), "bias": bias, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd,
            "mae": np.abs(d).mean(), "icc": icc_a1(est, ref), "spearman": stats.spearmanr(est, ref)[0],
            "prop_bias_slope": slope}


def bootstrap_ci(stat: Callable[[np.ndarray], float], n_items: int, n_boot: int = 2000, seed: int = SEED,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of ``stat(idx)`` where idx resamples 0..n_items-1 (e.g. participants)."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n_items, n_items)) for _ in range(n_boot)])
    vals = vals[np.isfinite(vals)]
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def severity_code(ahi) -> np.ndarray:
    """0 = normal, 1 = mild, 2 = moderate, 3 = severe (standard cut-offs 5 / 15 / 30 events/h)."""
    return np.searchsorted(SEVERITY_CUTS, np.asarray(ahi, float), side="right")


def severity_table(pred_code, ref_code) -> pd.DataFrame:
    """Confusion table of severity groups: rows = reference (PSG), columns = estimate."""
    t = pd.crosstab(pd.Categorical(np.asarray(ref_code), categories=range(4)),
                    pd.Categorical(np.asarray(pred_code), categories=range(4)), dropna=False)
    t.index = pd.Index(SEVERITY_ORDER, name="PSG")
    t.columns = pd.Index(SEVERITY_ORDER, name="Wristband")
    return t


def binary_metrics(y_true, score, thr) -> dict:
    y, pos = np.asarray(y_true, bool), np.asarray(score) >= thr
    tp, fn = (pos & y).sum(), (~pos & y).sum()
    tn, fp = (~pos & ~y).sum(), (pos & ~y).sum()
    return {"sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1)}


# --------------------------------------------------------------------------- events
def match_events(detected: np.ndarray, reference: np.ndarray, tol: float) -> np.ndarray:
    """One-to-one matching of detection times to reference times within ``tol`` seconds (greedy, by distance).

    Returns, for each reference time, the index of its matched detection or -1.
    """
    detected, reference = np.asarray(detected, float), np.asarray(reference, float)
    match = np.full(len(reference), -1)
    if not len(detected) or not len(reference):
        return match
    pairs = []
    j = np.searchsorted(detected, reference)
    for i, r in enumerate(reference):
        for jj in range(max(j[i] - 3, 0), min(j[i] + 3, len(detected))):
            dist = abs(detected[jj] - r)
            if dist <= tol:
                pairs.append((dist, i, jj))
    used = set()
    for dist, i, jj in sorted(pairs):
        if match[i] < 0 and jj not in used:
            match[i] = jj
            used.add(jj)
    return match
