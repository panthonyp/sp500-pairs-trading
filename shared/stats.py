"""Shared: statistical tests for pairs (Engle-Granger cointegration, half-life, rolling Z-score)."""
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

P_CUTOFF = 0.05      # cointegration p-value cutoff: fixed, never tuned (spec Phase 3)
COINT_KW = dict(trend="c", autolag="aic")   # statsmodels settings stated explicitly (spec validation checklist)


def ols(y, x):
    """Least squares for y = alpha + beta * x; returns (alpha, beta)."""
    X = np.column_stack([np.ones_like(x), x])
    a, b = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(a), float(b)


def half_life(s):
    """Ornstein-Uhlenbeck half-life: Δs_t = c + λ s_{t-1} + e, HL = -ln2/λ (trading days). λ>=0 means no mean reversion -> inf."""
    s = np.asarray(s, float)
    ds, lag = s[1:] - s[:-1], s[:-1]
    _, lam = ols(ds, lag)
    return float(-np.log(2) / lam) if lam < 0 else float("inf")


def engle_granger(y, x):
    """Engle-Granger test for one pair (y, x are log prices, aligned, no missing values).

    Runs both directions (A on B and B on A), because Engle-Granger is not symmetric.
    Rule (fixed): a pair is cointegrated only if p < 0.05 in both directions; the hedge ratio comes from the direction with the smaller p-value.
    statsmodels.coint uses MacKinnon critical values (stricter than plain ADF p-values; right for regression residuals)."""
    t_yx, p_yx, crit = coint(y, x, **COINT_KW)
    t_xy, p_xy, _ = coint(x, y, **COINT_KW)
    flip = p_xy < p_yx
    dep, ind = (x, y) if flip else (y, x)
    alpha, beta = ols(dep, ind)
    s = dep - alpha - beta * ind
    return dict(p_ab=float(p_yx), p_ba=float(p_xy), p_max=float(max(p_yx, p_xy)), t_stat=float(min(t_yx, t_xy)),
                crit_5pct=float(crit[1]), flipped=bool(flip), alpha=alpha, beta=beta,
                spread_mean=float(s.mean()), spread_std=float(s.std(ddof=1)), half_life=half_life(s))


def rolling_z(spread, lookback, min_periods=None):
    """Rolling Z-score with no look-ahead: today's Z uses today's spread, but the mean / std use only the lookback days up to yesterday (.shift(1)).
    min_periods: with fewer than lookback days of history, the minimum number of days required (default = lookback, i.e. NaN until there is enough history).
    Phase 3 uses long 6-18-month look-backs and the data only start in 2016-08, so the earliest windows have less than 18 months of history;
    engine.prepare therefore passes min_periods = min(lookback, 252): at least one full year (the formation period), more when available."""
    m = spread.rolling(lookback, min_periods=min_periods).mean().shift(1)
    sd = spread.rolling(lookback, min_periods=min_periods).std().shift(1)
    return (spread - m) / sd


def fdr_within_groups(tests, q=0.05, group="gics4"):
    """Benjamini-Hochberg false discovery rate (FDR) correction: within each window and each GICS4 industry group, adjust the p-values of ALL tested candidate pairs
    (the larger of the two directions, p_max) and keep only pairs still significant after adjustment (plus beta > 0, as in Phase 1).
    Why: an industry group tests hundreds of pairs at once, so at p < 0.05 about 5% of random pairs always "pass by chance" (Phase 1 check A:
    real pass rate 3.0%, pure random walks 1.5%). BH keeps the share of false pairs among those that pass at or below q.
    This is not tuning the p-value cutoff (which the spec forbids): q = 0.05 is a fixed conventional level, never tuned, just like the 0.05 p-value cutoff.
    Uses only formation-period test results (tests = phase1/results/all_tests.parquet), no trading-period data at all.
    Returns a boolean Series over tests: True = passes the FDR correction."""
    from statsmodels.stats.multitest import multipletests
    keep = pd.Series(False, index=tests.index)
    for _, h in tests.groupby(["k", group]):
        keep.loc[h.index] = multipletests(h.p_max.fillna(1).to_numpy(), alpha=q, method="fdr_bh")[0]
    return keep & (tests.beta > 0) & (tests.p_max < P_CUTOFF)
