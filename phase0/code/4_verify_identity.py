"""Step 2b: check that each downloaded Yahoo series is really the company that was in the index.

For every membership stretch in identity_map.csv:
  OK              Yahoo has prices for the whole stretch (company names agree where checked)
  NO_DATA         Yahoo returned nothing (usually acquired / bankrupt / delisted)
  WRONG_COMPANY   Yahoo's data starts after the stretch ended -> the ticker now belongs
                  to someone else (e.g. SE was Spectra Energy, is now Sea Ltd)
  NAME_MISMATCH   symbol of a former member still trades, but Yahoo's company name does
                  not resemble the name the company had in the index (e.g. BBT)
  SHARED_SYMBOL   the symbol now belongs to a later company with a different CIK
                  (DOW: Dow Chemical until 2017, Dow Inc. from 2019) -> check by hand
  PARTIAL         Yahoo covers only part of the stretch
Rows with a note in phase0/hand_checked/identity_overrides.csv were checked by hand and skip the
name/shared-symbol tests.
Coverage = share of the stretch's trading days (inside the study window) with a Close.

Writes phase0/data/universe/identity_review.csv and prints the member-day coverage, i.e. how
much of the true PIT universe actually has prices.

  venv/bin/python phase0/code/4_verify_identity.py
"""
import re
from difflib import SequenceMatcher

import pandas as pd

from config import END, PRICES, START, UNIVERSE

W0, W1 = pd.Timestamp(START), pd.Timestamp(END)
STOP = {"inc", "corp", "corporation", "co", "company", "plc", "ltd", "limited", "holdings",
        "holding", "group", "the", "class", "a", "b", "c", "nv", "sa", "ag", "lp", "llc",
        "incorporated", "companies", "international", "intl", "de", "trust", "new"}


def tokens(name):
    s = re.sub(r"[^a-z0-9 ]", " ", str(name).lower().replace("&", " and ").replace(".com", "com"))
    return [w for w in s.split() if w not in STOP and w != "and"]


def names_match(a, b):
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return True                      # nothing to compare -> don't flag
    if set(ta) & set(tb):
        return True
    return SequenceMatcher(None, "".join(ta), "".join(tb)).ratio() >= 0.6


def calendar():
    """NYSE trading days in the window, taken from a stock that traded throughout."""
    for sym in ["SPY", "AAPL", "MSFT", "JNJ"]:
        p = PRICES / f"{sym}.parquet"
        if p.exists():
            return pd.read_parquet(p, columns=["Close"]).index
    raise SystemExit("need AAPL (or MSFT/JNJ) downloaded to build the trading calendar")


def main():
    idm = pd.read_csv(UNIVERSE / "identity_map.csv", parse_dates=["start", "end"])
    names = pd.read_csv(PRICES / "_yahoo_names.csv").set_index("symbol").yahoo_name if (PRICES / "_yahoo_names.csv").exists() else pd.Series(dtype=str)
    cal = calendar()
    cache = {}

    def closes(sym):
        if sym not in cache:
            p = PRICES / f"{sym}.parquet"
            cache[sym] = pd.read_parquet(p, columns=["Close"]).Close.dropna() if p.exists() else None
        return cache[sym]

    # a Yahoo symbol mapped to two different companies: only its latest holder owns it
    owner = (idm.dropna(subset=["yahoo_symbol"]).sort_values("start")
                .groupby("yahoo_symbol").tail(1).set_index("yahoo_symbol").cik)
    rows = []
    for r in idm.itertuples():
        s, e = max(r.start, W0), min(r.end if pd.notna(r.end) else W1, W1)
        days = cal[(cal >= s) & (cal < e)]
        c = closes(r.yahoo_symbol) if isinstance(r.yahoo_symbol, str) else None
        out = dict(asset_id=r.asset_id, ticker=r.ticker, start=r.start, end=r.end,
                   yahoo_symbol=r.yahoo_symbol, wiki_name=r.wiki_name, member_days=len(days))
        if c is None or c.empty:
            out.update(status="NO_DATA", covered_days=0)
        else:
            covered = c.index.isin(days).sum()
            out.update(yahoo_first=c.index.min().date(), yahoo_last=c.index.max().date(),
                       covered_days=int(covered), yahoo_name=names.get(r.yahoo_symbol, ""))
            checked = isinstance(r.override_note, str) and r.override_note.strip()
            if c.index.min() >= e:
                out["status"] = "WRONG_COMPANY"
                out["covered_days"] = 0
            elif checked:
                out["status"] = "OK" if covered >= 0.95 * max(len(days), 1) else "PARTIAL"
            elif pd.notna(r.cik) and owner.get(r.yahoo_symbol) != r.cik:
                out["status"] = "SHARED_SYMBOL"
            elif out["yahoo_name"] and not names_match(r.wiki_name, out["yahoo_name"]):
                out["status"] = "NAME_MISMATCH"
            elif len(days) and covered < 0.95 * len(days):
                out["status"] = "PARTIAL"
            else:
                out["status"] = "OK"
        out["coverage"] = round(out["covered_days"] / len(days), 3) if len(days) else None
        rows.append(out)

    rv = pd.DataFrame(rows)
    rv.to_csv(UNIVERSE / "identity_review.csv", index=False, date_format="%Y-%m-%d")
    print(rv.status.value_counts().to_string())
    good = rv.status.isin(["OK", "PARTIAL"])
    print(f"\nmember-days in window: {rv.member_days.sum():,}")
    print(f"member-days with usable prices: {rv.loc[good, 'covered_days'].sum():,} "
          f"({rv.loc[good, 'covered_days'].sum() / rv.member_days.sum():.1%})")
    print(f"assets: {rv.asset_id.nunique()}  with usable prices: {rv.loc[good, 'asset_id'].nunique()}")


if __name__ == "__main__":
    main()
