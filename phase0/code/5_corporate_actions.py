"""Step 4b: corporate-action tables the backtest needs (PDF: spinoffs, M&A, reused tickers).

Outputs (phase0/data/corporate_actions/):
  ticker_changes.csv  same company, new ticker (FB -> META). Already merged into one
                      asset by the identity map; listed here for reference.
  exits.csv           every time an asset left the index: date, exit type (acquired / bankrupt /
                      market cap / ...), the reason, whether Yahoo still has it, and the final
                      price on or before the exit date.
                      PDF rule: when a company is acquired or delisted, stop its series
                      and close open trades at this final price.
                      exit_type / verified_reason come from phase0/hand_checked/exit_reviews.csv (hand-checked
                      against S&P announcements and filings) where a row exists; otherwise they
                      are guessed from Wikipedia's text (exit_type_source says which). Wikipedia's
                      text (wiki_reason) describes the whole change, often the company ADDED.
                      final_close         price that actually traded that day (Yahoo Close x every
                                          later split ratio, including spinoff bookings)
                      final_close_yahoo   the same day in Yahoo's adjusted units (= the panel's Close)
  spinoffs.csv        spinoff events (date, parent asset, spun-off company). PDF rule:
                      end pairs that use the parent on this date and re-estimate the
                      hedge ratio from the next day. Built from Wikipedia's change
                      reasons plus the checked list in phase0/hand_checked/spinoffs_manual.csv.
  reused_tickers.csv  tickers used by more than one company: the index's own history
                      (different CIKs) and symbols Yahoo now gives to someone else.

  venv/bin/python phase0/code/5_corporate_actions.py
"""
import re

import numpy as np
import pandas as pd
import yfinance as yf

from config import END, EVENTS, PRICES, HAND, START, UNIVERSE, yahoo_symbol

SPLITS = PRICES / "_splits"          # full split history per symbol (Yahoo applies all of it to Close)
SPLITS.mkdir(exist_ok=True)

W0, W1 = pd.Timestamp(START), pd.Timestamp(END)
GAP = pd.Timedelta(days=10)

EXIT_TYPES = [
    ("bankrupt", r"bankrupt|chapter 11|insolven|receivership|fdic|seized|failed bank|bank failure"),
    ("spinoff", r"spun off|spin-off|spinoff|spin off|split into|separat"),
    ("acquired/merged", r"acqui|merg|bought|purchas|takeover|taken private|buyout|combin"),
    ("market cap", r"market cap|market capitali|capitali[sz]ation|no longer representative|rebalanc|float|liquidity"),
    ("ticker change", r"ticker|symbol change|renam|name change"),
]


def exit_type(reason):
    r = str(reason).lower()
    for name, pat in EXIT_TYPES:
        if re.search(pat, r):
            return name
    return "unknown"


def split_history(sym):
    """Every split Yahoo has on file for sym, including ones after our window (cached)."""
    f = SPLITS / f"{sym}.csv"
    if not f.exists():
        try:
            s = yf.Ticker(yahoo_symbol(sym)).splits
            s.index = s.index.tz_localize(None).normalize()
        except Exception:
            s = pd.Series(dtype=float)
        s.rename("ratio").rename_axis("date").to_csv(f)
    s = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    return s


def last_price_on_or_before(sym, date):
    """(date, as-traded close, close in Yahoo's adjusted units, last date Yahoo has)."""
    p = PRICES / f"{sym}.parquet"
    if not isinstance(sym, str) or not p.exists():
        return None, None, None, None
    c = pd.read_parquet(p, columns=["Close"]).Close.dropna()
    before = c[c.index < date] if pd.notna(date) else c
    last = c.index.max()
    if before.empty:
        return None, None, None, last
    d, adj = before.index[-1], float(before.iloc[-1])
    sp = split_history(sym)
    later = sp[sp.index > d]
    return d, adj * float(np.prod(later.values)) if len(later) else adj, adj, last


def main():
    idm = pd.read_csv(UNIVERSE / "identity_map.csv", parse_dates=["start", "end"])
    rv = pd.read_csv(UNIVERSE / "identity_review.csv", parse_dates=["start", "end"])
    ch = pd.read_csv(UNIVERSE / "wiki_changes.csv", parse_dates=["date"])
    status = rv.set_index(["ticker", "start"]).status

    # ---- ticker changes inside one asset
    rows = []
    for a, g in idm.sort_values("start").groupby("asset_id"):
        for prev, nxt in zip(g.iloc[:-1].itertuples(), g.iloc[1:].itertuples()):
            if prev.ticker != nxt.ticker and pd.notna(prev.end) and abs(nxt.start - prev.end) <= GAP:
                rows.append(dict(asset_id=a, date=nxt.start.date(), old_ticker=prev.ticker,
                                 new_ticker=nxt.ticker, cik=prev.cik, name=prev.wiki_name))
    tc = pd.DataFrame(rows)
    tc.to_csv(EVENTS / "ticker_changes.csv", index=False)

    # ---- exits: stretch ends that are not followed by a rename
    renamed_out = {(r.old_ticker, pd.Timestamp(r.date)) for r in tc.itertuples()}
    reviews = pd.read_csv(HAND / "exit_reviews.csv", comment="#", dtype=str).fillna("")
    reviews = reviews.set_index(["asset_id", "exit_date"])
    rows, phantom = [], []
    for r in idm.itertuples():
        if pd.isna(r.end) or r.end >= W1:
            continue
        if any(t == r.ticker and abs(d - r.end) <= GAP for t, d in renamed_out):
            continue
        # not an exit if another stretch of the same asset still covers that day
        # (the membership file lists KORS and CPRI side by side for 2016-2018)
        same = idm[(idm.asset_id == r.asset_id) & (idm.index != r.Index)]
        if ((same.start <= r.end) & (same.end.isna() | (same.end > r.end))).any():
            phantom.append(f"{r.ticker} {r.end.date()}")
            continue
        hit = ch[(ch.removed_ticker == r.ticker) & ((ch.date - r.end).abs() <= GAP)]
        reason = hit.reason.iloc[0] if len(hit) else ""
        replaced_by = ",".join(hit.added_ticker.dropna().astype(str)) if len(hit) else ""
        d, px, px_yahoo, last = last_price_on_or_before(r.yahoo_symbol, r.end)
        st = status.get((r.ticker, r.start), "")
        if st in ("WRONG_COMPANY", "NAME_MISMATCH"):
            d, px, px_yahoo, last = None, None, None, None       # Yahoo series is a different company
        still = last is not None and last >= W1 - pd.Timedelta(days=7)
        key = (r.asset_id, str(r.end.date()))
        if key in reviews.index:
            rv_ = reviews.loc[key]
            etype, why, src, how = rv_.exit_type, rv_.verified_reason, rv_.source_url, "reviewed"
        else:
            etype = exit_type(reason) if reason else ("unknown" if still else "delisted, reason not listed")
            why, src, how = "", "", "auto from Wikipedia text"
        rows.append(dict(asset_id=r.asset_id, ticker=r.ticker, name=r.wiki_name, exit_date=r.end.date(),
                         exit_type=etype, exit_type_source=how, verified_reason=why, source_url=src,
                         wiki_reason=reason, replaced_by=replaced_by, yahoo_symbol=r.yahoo_symbol,
                         yahoo_status=st, still_trading_on_yahoo=still,
                         final_price_date=d.date() if d is not None else None,
                         final_close=round(px, 4) if px is not None else None,
                         final_close_yahoo=round(px_yahoo, 4) if px_yahoo is not None else None))
    ex = pd.DataFrame(rows).sort_values("exit_date")
    ex.to_csv(EVENTS / "exits.csv", index=False)
    unused = set(reviews.index) - set(zip(ex.asset_id, ex.exit_date.astype(str)))
    if phantom:
        print("  not counted as exits (same company still in the index):", ", ".join(phantom))
    if unused:
        print("  exit_reviews.csv rows that match no exit:", sorted(unused))

    # ---- spinoffs: the checked list; Wikipedia's change reasons are only a cross-check
    # (the ticker Wikipedia adds that day is often the replacement, not the spun-off company)
    sp = pd.read_csv(HAND / "spinoffs_manual.csv", comment="#", parse_dates=["date"])
    spin = ch[ch.reason.str.contains(r"spun off|spin-off|spinoff|spin off|split off", case=False, na=False)]
    spin = spin[(spin.date >= W0) & (spin.date < W1)]
    unmatched = [r for r in spin.itertuples() if not ((sp.date - r.date).abs() <= GAP).any()]
    if unmatched:
        print("  Wikipedia mentions a spinoff with no checked event within 10 days:")
        for r in unmatched:
            print(f"    {r.date.date()}  +{r.added_ticker} -{r.removed_ticker}: {r.reason[:110]}")
    sp["date"] = sp.date.dt.date
    # 21st Century Fox traded as TFCFA/TFCF for its last day; the index file calls it FOXA/FOX
    ALIASES = {"TFCFA": "FOXA_2004", "TFCF": "FOX_2015"}

    def asset_on(t, d, as_child=False):
        """Asset holding ticker t around date d (by ticker, then by asset id = later ticker)."""
        if not isinstance(t, str):
            return None
        if t in ALIASES and not as_child:
            return ALIASES[t]
        d = pd.Timestamp(d)
        lo, hi = (d, d + 4 * GAP) if as_child else (d - GAP, d + GAP)
        live = idm[(idm.start <= hi) & (idm.end.isna() | (idm.end > lo))]
        for col in ["ticker", "asset_id", "yahoo_symbol"]:
            g = live[live[col] == t]
            if len(g):
                return g.asset_id.iloc[0]
        return None
    sp["parent_asset"] = [asset_on(t, d) for t, d in zip(sp.parent_ticker, sp.date)]
    sp["child_asset"] = [asset_on(t, d, as_child=True) for t, d in zip(sp.child_ticker, sp.date)]
    miss = sp[sp.parent_asset.isna()]
    if len(miss):
        print("  spinoffs whose parent could not be matched to an asset:",
              ", ".join(f"{r.parent_ticker} {r.date}" for r in miss.itertuples()))
    sp = sp.sort_values("date")
    sp.to_csv(EVENTS / "spinoffs.csv", index=False)

    # ---- reused tickers
    rows = []
    for t, g in idm.groupby("ticker"):
        if g.cik.nunique() > 1:
            for r in g.sort_values("start").itertuples():
                rows.append(dict(ticker=t, kind="reused inside the index", asset_id=r.asset_id, cik=r.cik,
                                 name=r.wiki_name, start=r.start.date(), end=r.end.date() if pd.notna(r.end) else None))
    for r in rv[rv.status.isin(["WRONG_COMPANY", "NAME_MISMATCH"])].itertuples():
        rows.append(dict(ticker=r.yahoo_symbol, kind=f"Yahoo symbol now another company ({r.status})",
                         asset_id=r.asset_id, cik=None, name=r.wiki_name, start=r.start.date(),
                         end=r.end.date() if pd.notna(r.end) else None,
                         yahoo_name=getattr(r, "yahoo_name", None), yahoo_first=r.yahoo_first))
    rt = pd.DataFrame(rows)
    rt.to_csv(EVENTS / "reused_tickers.csv", index=False)

    print(f"ticker changes: {len(tc)}")
    print(f"exits from the index: {len(ex)}")
    print(ex.exit_type.value_counts().to_string())
    print("  exit_type source:", ex.exit_type_source.value_counts().to_dict())
    print(f"  exits with a final price: {ex.final_close.notna().sum()}  without: {ex.final_close.isna().sum()}")
    print(f"spinoffs: {len(sp)} ({sp.kind.value_counts().to_dict()}); parent matched to an asset: "
          f"{sp.parent_asset.notna().sum()}; child in the index: {sp.child_asset.notna().sum()}")
    print(f"reused tickers: {rt.ticker.nunique() if len(rt) else 0}")


if __name__ == "__main__":
    main()
