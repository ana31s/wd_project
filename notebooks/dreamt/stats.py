"""Small statistics helpers."""
import numpy as np
import pandas as pd
from scipy import stats


def median_iqr(x: pd.Series) -> str:
    """'median [Q1-Q3]' as text."""
    q1, q2, q3 = x.quantile([0.25, 0.5, 0.75])
    return f"{q2:.1f} [{q1:.1f}-{q3:.1f}]"


def spearman_table(df: pd.DataFrame, rows: list[str], cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spearman rho and p-value for every (row, col) pair, ignoring missing values. Diagonal p is NaN."""
    rho = pd.DataFrame(index=rows, columns=cols, dtype=float)
    pval = rho.copy()
    for r in rows:
        for c in cols:
            if r == c:
                rho.loc[r, c], pval.loc[r, c] = 1.0, np.nan
                continue
            ok = df[[r, c]].dropna()
            rho.loc[r, c], pval.loc[r, c] = stats.spearmanr(ok[r], ok[c])
    return rho, pval
