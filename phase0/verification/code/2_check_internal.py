"""Verification step 2: re-derive what Yahoo did, from first principles, and see if it adds up.

A. OHLC sanity            Low <= Open, Close <= High; no zero or negative prices.
B. Dividend adjustment    Yahoo's Adj Close / Close must change only on ex-dividend days, by exactly
                          (1 - dividend / previous close). Re-computed for every symbol.
C. Spinoff bookings       Yahoo books a spinoff as a fractional "split" f. Re-compute what f should be
                          from the market:  f = P / (P - r * C),  P = parent's raw close the day before,
                          r = child shares per parent share (from the company releases in
                          phase0/hand_checked/spinoffs_manual.csv), C = child's raw close on its first regular-way day.
D. Missed spinoffs        Where Yahoo booked nothing, the parent's Adj Close falls on the ex-date by the
                          value handed out. Measure the fall and compare it with r * C / P.
E. Final prices           exits.csv took final_close from Yahoo's Close, which is adjusted for every
                          later split *and spinoff booking*. Undo that to get the price that traded.

"Raw" (as-traded) prices: Close x product of every later split ratio Yahoo has on file, taken from
yfinance's full split history (it includes splits after our window, which Yahoo also applies).

Outputs: phase0/verification/results/tables/*.csv

  venv/bin/python phase0/verification/code/2_check_internal.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))  # phase0/code, for config.py
from config import EVENTS, HAND, PRICES, TABLES, UNIVERSE, VERIFY  # noqa: E402
TABLES.mkdir(parents=True, exist_ok=True)
CACHE = VERIFY / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

# child shares per parent share (r), from the notes in phase0/hand_checked/spinoffs_manual.csv
# (parent Yahoo symbol, ex-date) -> list of (child Yahoo symbol, r)
RATIOS = {
    ("APD", "2016-10-03"): [("VSM", 1 / 2)], ("HON", "2016-10-03"): [("ASIX", 1 / 25)],
    ("JCI", "2016-10-31"): [("ADNT", 1 / 10)], ("DOC", "2016-11-01"): [("QCP", 1 / 5)],
    ("YUM", "2016-11-01"): [("YUMC", 1.0)], ("CAG", "2016-11-10"): [("LW", 1 / 3)],
    ("XRX", "2017-01-03"): [("CNDT", 1 / 5)], ("VAR", "2017-01-30"): [("VREX", 0.4)],
    ("CTXS", "2017-02-01"): [("LOGM", 0.1718)], ("BIIB", "2017-02-02"): [("BIVV", 1 / 2)],
    ("HPE", "2017-04-03"): [("DXC", 0.085904)], ("TGNA", "2017-06-01"): [("CARS", 1 / 3)],
    ("VNO", "2017-07-18"): [("JBGS", 1 / 2)], ("MET", "2017-08-07"): [("BHF", 1 / 11)],
    ("HPE", "2017-09-01"): [("MFGP", 0.13732611)], ("APTV", "2017-12-05"): [("DLPH", 1 / 3)],
    ("PNR", "2018-05-01"): [("NVT", 1.0)], ("DOV", "2018-05-09"): [("APY", 1 / 2)],
    ("DXC", "2018-06-01"): [("PRSP", 1 / 2)], ("HON", "2018-10-01"): [("GTX", 1 / 10)],
    ("HON", "2018-10-29"): [("REZI", 1 / 6)], ("HSIC", "2019-02-08"): [("CVET", 0.4)],
    ("GE", "2019-02-26"): [("WAB", 0.005371)], ("FMC", "2019-03-04"): [("LTHM", 0.935301)],
    ("DD", "2019-04-02"): [("DOW", 1 / 3)], ("VFC", "2019-05-23"): [("KTB", 1 / 7)],
    ("DD", "2019-06-03"): [("CTVA", 1 / 3)], ("TT", "2020-03-02"): [("IR", 0.8824)],
    ("HWM", "2020-04-01"): [("ARNC", 1 / 4)], ("RTX", "2020-04-03"): [("CARR", 1.0), ("OTIS", 0.5)],
    ("FTV", "2020-10-09"): [("VNT", 0.4)], ("PFE", "2020-11-17"): [("VTRS", 0.124079)],
    ("AIV", "2020-12-15"): [("AIRC", 1.0)], ("MRK", "2021-06-03"): [("OGN", 1 / 10)],
    ("DTE", "2021-07-01"): [("DTM", 1 / 2)], ("BBWI", "2021-08-03"): [("VSCO", 1 / 3)],
    ("IP", "2021-10-01"): [("SLVM", 1 / 11)], ("IBM", "2021-11-04"): [("KD", 1 / 5)],
    ("O", "2021-11-15"): [("ONL", 1 / 10)], ("EXC", "2022-02-02"): [("CEG", 1 / 3)],
    ("ZBH", "2022-03-01"): [("ZIMV", 1 / 10)], ("BDX", "2022-04-01"): [("EMBC", 1 / 5)],
    ("T", "2022-04-11"): [("WBD", 0.241917)], ("FBIN", "2022-12-15"): [("MBC", 1.0)],
    ("GE", "2023-01-04"): [("GEHC", 1 / 3)], ("LH", "2023-07-03"): [("FTRE", 1.0)],
    ("BWA", "2023-07-05"): [("PHIN", 1 / 5)], ("DHR", "2023-10-02"): [("VLTO", 1 / 3)],
    ("K", "2023-10-02"): [("KLG", 1 / 4)], ("MMM", "2024-04-01"): [("SOLV", 1 / 4)],
    ("GE", "2024-04-02"): [("GEV", 1 / 4)], ("J", "2024-09-30"): [("AMTM", 1.0)],
    ("LEN", "2025-01-21"): [("MRP", 1 / 2)], ("WDC", "2025-02-24"): [("SNDK", 1 / 3)],
    ("J", "2025-05-16"): [("AMTM", 0.060835)], ("FTV", "2025-06-30"): [("RAL", 1 / 3)],
    ("HON", "2025-10-30"): [("SOLS", 1 / 4)], ("DD", "2025-11-03"): [("Q", 1 / 2)],
    ("CMCSA", "2026-01-05"): [("VSNT", 1 / 25)], ("BDX", "2026-02-10"): [("WAT", 0.135343)],
    ("APTV", "2026-04-01"): [("VGNT", 1 / 3)], ("FDX", "2026-06-01"): [("FDXF", 1 / 2)],
    ("HON", "2026-06-29"): [("HONA", 1 / 2)], ("SPGI", "2026-07-01"): [("MBGL", 1.0)],
}
# events where the parent did something else on the same day (factor = spin factor x this)
SAME_DAY_SPLIT = {("HON", "2026-06-29"): 0.5,     # 1-for-2 reverse split right after the spin
                  ("DD", "2019-06-03"): 1 / 3}    # DowDuPont 1-for-3 reverse split with the Corteva spin
REAL_SPLITS = [1.25, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 50]


def split_history(sym):
    f = CACHE / f"splits_{sym}.csv"
    if f.exists():
        s = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
        return s
    try:
        s = yf.Ticker(sym).splits
        s.index = s.index.tz_localize(None).normalize()
    except Exception:
        s = pd.Series(dtype=float)
    s.rename("ratio").to_csv(f)
    return s


def child_window(sym, start):
    f = CACHE / f"child_{sym}_{start}.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0, parse_dates=True)
    s = pd.Timestamp(start)
    try:
        d = yf.Ticker(sym).history(start=s - pd.Timedelta(days=10), end=s + pd.Timedelta(days=10),
                                   auto_adjust=False)
        d.index = d.index.tz_localize(None).normalize()
    except Exception:
        d = pd.DataFrame()
    d.to_csv(f)
    return d


def raw_close(close, splits, on):
    """price that actually traded on `on`: Yahoo Close x every split ratio dated after `on`."""
    later = splits[splits.index > pd.Timestamp(on)]
    return float(close) * float(np.prod(later.values)) if len(later) else float(close)


def load(sym):
    return pd.read_parquet(PRICES / f"{sym}.parquet")


# ---------------------------------------------------------------- A + B
def ohlc_and_dividends():
    rows = []
    for f in sorted(PRICES.glob("*.parquet")):
        d = pd.read_parquet(f)
        sym = f.stem
        o, h, l, c, a = d.Open, d.High, d.Low, d.Close, d["Adj Close"]
        bad_hl = int(((l > o + 1e-6) | (l > c + 1e-6) | (h < o - 1e-6) | (h < c - 1e-6)).sum())
        nonpos = int(((c <= 0) | (a <= 0)).sum())
        fac = a / c
        step = fac.shift(1) / fac                      # >1 where history got scaled down that day
        div = d.Dividends
        expected = 1 - div / c.shift(1)
        on_div = div > 0
        err_div = (step[on_div] - expected[on_div]).abs()
        off_div = (step[~on_div] - 1).abs().iloc[1:]
        rows.append(dict(symbol=sym, days=len(d), high_low_violations=bad_hl, nonpositive=nonpos,
                         dividends=int(on_div.sum()),
                         max_err_on_div_days=round(float(err_div.max()) if len(err_div) else 0, 6),
                         factor_moves_off_div_days=int((off_div > 1e-4).sum()),
                         max_move_off_div_days=round(float(off_div.max()) if len(off_div) else 0, 6)))
    t = pd.DataFrame(rows)
    t.to_csv(TABLES / "A_B_ohlc_dividends.csv", index=False)
    return t


# ---------------------------------------------------------------- C + D
def spinoffs():
    rows = []
    for (psym, day), kids in RATIOS.items():
        if not (PRICES / f"{psym}.parquet").exists():
            rows.append(dict(parent=psym, ex_date=day, note="parent has no Yahoo data"))
            continue
        d = load(psym)
        day_ts = pd.Timestamp(day)
        if day_ts not in d.index:
            rows.append(dict(parent=psym, ex_date=day, note="ex-date not in Yahoo data"))
            continue
        i = d.index.get_loc(day_ts)
        prev = d.index[i - 1]
        psplits = split_history(psym)
        booked = d.loc[day_ts, "Stock Splits"]
        p_raw = raw_close(d.loc[prev, "Close"], psplits, prev)
        dist, kid_txt, missing = 0.0, [], []
        for ksym, r in kids:
            k = child_window(ksym, day)
            k = k[k.index >= day_ts] if len(k) else k
            if len(k) == 0 or "Close" not in k:
                missing.append(ksym)
                continue
            c_day = k.index[0]
            c_raw = raw_close(k.loc[c_day, "Close"], split_history(ksym), c_day)
            dist += r * c_raw
            kid_txt.append(f"{ksym} {r:.4g} x ${c_raw:,.2f} ({c_day:%Y-%m-%d})")
        extra = SAME_DAY_SPLIT.get((psym, day), 1.0)
        implied = p_raw / (p_raw - dist) * extra if not missing and dist < p_raw else np.nan
        adj_ret = d.loc[day_ts, "Adj Close"] / d.loc[prev, "Adj Close"] - 1
        rows.append(dict(parent=psym, ex_date=day, parent_raw_prev_close=round(p_raw, 2),
                         children="; ".join(kid_txt), child_missing=",".join(missing),
                         value_handed_out_pct=round(100 * dist / p_raw, 2) if not missing else np.nan,
                         yahoo_factor=booked if booked > 0 else np.nan, implied_factor=round(implied, 4),
                         gap_pct=round(100 * (booked / implied - 1), 2) if booked > 0 and implied == implied else np.nan,
                         adj_close_return_on_ex_date_pct=round(100 * adj_ret, 2)))
    t = pd.DataFrame(rows)
    t.to_csv(TABLES / "C_D_spinoffs.csv", index=False)
    return t


# ---------------------------------------------------------------- E
def final_prices():
    ex = pd.read_csv(EVENTS / "exits.csv", parse_dates=["exit_date", "final_price_date"])
    ex = ex[ex.final_close.notna()]
    rows = []
    for r in ex.itertuples():
        sp = split_history(r.yahoo_symbol)
        raw = raw_close(r.final_close, sp, r.final_price_date)
        later = sp[sp.index > r.final_price_date]
        rows.append(dict(asset_id=r.asset_id, ticker=r.ticker, final_price_date=r.final_price_date.date(),
                         final_close_in_exits_csv=round(r.final_close, 2), raw_close_as_traded=round(raw, 2),
                         later_split_bookings="; ".join(f"{d:%Y-%m-%d} x{v:g}" for d, v in later.items())))
    t = pd.DataFrame(rows)
    t.to_csv(TABLES / "E_final_prices.csv", index=False)
    return t


def main():
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 70)
    ab = ohlc_and_dividends()
    print("A/B  symbols:", len(ab), "| high/low violations:", int(ab.high_low_violations.sum()),
          "in", int((ab.high_low_violations > 0).sum()), "symbols | non-positive prices:", int(ab.nonpositive.sum()))
    print("     dividends checked:", int(ab.dividends.sum()), "| worst error on a dividend day:",
          ab.max_err_on_div_days.max(), "| symbols with factor moves on non-dividend days:",
          int((ab.factor_moves_off_div_days > 0).sum()))
    print(ab.sort_values("max_move_off_div_days", ascending=False).head(8).to_string(index=False))
    sp = spinoffs()
    print("\nC/D spinoffs:")
    print(sp.drop(columns=["children"]).to_string(index=False))
    fp = final_prices()
    print("\nE final prices:")
    print(fp.to_string(index=False))


if __name__ == "__main__":
    main()
