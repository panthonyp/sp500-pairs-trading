"""Shared: load the Phase 0 data and cut it into windows using only information known at the time (used by every phase).

Every function only reads phase0/data/ and never modifies anything.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P0 = ROOT / "phase0" / "data"
PANEL, UNIVERSE, EVENTS = P0 / "final_panel", P0 / "universe", P0 / "corporate_actions"

FORM_LEN = 252   # formation period: 1 year of trading days (spec Phase 2)
TRADE_LEN = 63   # trading period: 3 months (spec Phase 2)


def phase_dirs(name):
    """The results/ and figures/ folders under phaseX/ (created if missing)."""
    base = ROOT / name
    res, fig = base / "results", base / "figures"
    res.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    return res, fig


@lru_cache(maxsize=1)
def load_panel():
    """Returns a dict:
    px     adjusted close (splits + dividends), days x stocks; every day Yahoo has a price (whether or not the stock is in the index)
    logp   log(px)
    member whether the stock is in the S&P 500 that day (True/False)
    spin   whether the day is a spinoff ex-date for the stock (True = that day's return is unreliable; pairs must close the day before)
    """
    px = pd.read_parquet(PANEL / "adj_close.parquet")
    member = pd.read_parquet(PANEL / "in_index.parquet").reindex_like(px).fillna(False).astype(bool)
    spin = pd.read_parquet(PANEL / "spinoff_day.parquet").reindex_like(px).fillna(False).astype(bool)
    px = px.where(px > 0)
    return dict(px=px, logp=np.log(px), member=member, spin=spin, dates=px.index)


@lru_cache(maxsize=1)
def _gics_table():
    g = pd.read_csv(UNIVERSE / "gics_monthly.csv", parse_dates=["month_end"], dtype={"gics2": str, "gics4": str})
    return g.dropna(subset=["gics4"]).sort_values("month_end")


def gics_on(date, level="gics4"):
    """GICS code of each stock on date (latest month-end snapshot <= date). Never uses later months (avoids look-ahead bias)."""
    g = _gics_table()
    g = g[g.month_end <= pd.Timestamp(date)]
    return g.groupby("asset_id")[level].last()


@lru_cache(maxsize=1)
def cik_map():
    """asset_id -> SEC CIK (company identifier). Two stocks with the same CIK are share classes of one company (GOOG/GOOGL)."""
    m = pd.read_csv(UNIVERSE / "identity_map.csv")
    return m.dropna(subset=["cik"]).groupby("asset_id").cik.first()


def windows(form_len=FORM_LEN, trade_len=TRADE_LEN):
    """Rolling (formation, trading) windows as trading-day positions, both ends inclusive.
    Window k: formation [s, s+form_len-1], trading [s+form_len, s+form_len+trade_len-1], s = k*trade_len."""
    dates = load_panel()["dates"]
    n = len(dates)
    out = []
    s = 0
    while s + form_len < n:
        f0, f1 = s, s + form_len - 1
        t0, t1 = f1 + 1, min(f1 + trade_len, n - 1)
        out.append(dict(k=len(out), f0=f0, f1=f1, t0=t0, t1=t1,
                        form_start=dates[f0].date(), form_end=dates[f1].date(),
                        trade_start=dates[t0].date(), trade_end=dates[t1].date()))
        s += trade_len
    return out


def eligible(w, min_coverage=0.95):
    """Stocks tradable at the end of the formation period:
    - in the index on the last formation day (point-in-time universe) and priced that day
    - priced on at least 95% of formation days
    - no spinoff during formation (a spinoff breaks the relationship between two stocks; spec Phase 0)"""
    P = load_panel()
    sl = slice(w["f0"], w["f1"] + 1)
    lp = P["logp"].iloc[sl]
    ok = P["member"].iloc[w["f1"]] & lp.iloc[-1].notna()
    ok &= lp.notna().mean() >= min_coverage
    ok &= ~P["spin"].iloc[sl].any()
    return ok[ok].index.tolist()
