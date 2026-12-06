"""Steps 3-4: verify split adjustment and scan prices for anomalies.

Split checks (PDF: "verify that your price data is correctly adjusted"):
  split_not_adjusted   on a split date, Close jumps by about the split ratio
                       (e.g. -50% on a 2-for-1), so Yahoo did not adjust it
  split_day_move       a split is recorded and the adjusted Close still moves >15% that
                       day (e.g. DD 2019-06-03: Yahoo booked the Corteva spinoff as a
                       0.472 "split" and the series jumps +18%)
  odd_split_ratio      a recorded split with an unusual ratio (e.g. 1.04 or 0.4725) -> Yahoo
                       probably booked a spinoff as a split; cross-check with spinoffs.csv
  split_like_move      a >40% move that matches a common split ratio but has no split
                       recorded -> possibly a missing split
  adj_factor_jump      Adj Close / Close changes by >1% on a day with no dividend or split
                       -> Yahoo's adjustment is inconsistent there

Anomaly scan (PDF: corporate-action flagging):
  big_move             daily Adj Close move larger than 40% either way
  volume_gap           10+ trading days in a row with no trading (zero/missing volume
                       or missing rows) while the series is otherwise alive
  price_gap            the series disappears for 20+ trading days and comes back
  stale_price          the same Close 5+ days in a row while volume is reported
  ticker_reused        the same ticker was used by two different companies (CIKs)
                       in the index -> treat as separate assets (XYZ_OLD / XYZ_NEW)
  re_entry             the same company left the index and later rejoined

Each flag says whether it happened while the company was in the index (in_index).
Writes phase0/data/corporate_actions/flags.csv. Hand-written verdicts for the flags (from web searches,
as the PDF suggests) live in phase0/hand_checked/flag_reviews.csv and are merged into
phase0/data/corporate_actions/flags_reviewed.csv.

  venv/bin/python phase0/code/6_check_prices.py
"""
import numpy as np
import pandas as pd

from config import END, EVENTS, PRICES, HAND, START, UNIVERSE

W0, W1 = pd.Timestamp(START), pd.Timestamp(END)
BIG = 0.40
SPLIT_RATIOS = [2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 50, 1.5, 1.25, 1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 8,
                1 / 10, 1 / 15, 1 / 20, 1 / 25]


def runs(mask):
    """Start/end labels and length of each run of True values in a boolean Series."""
    m = mask.astype(int).values
    if not m.any():
        return []
    edges = np.diff(np.r_[0, m, 0])
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    return [(mask.index[s], mask.index[e - 1], e - s) for s, e in zip(starts, ends)]


def in_index_fn(stretches):
    def f(date):
        return any((s <= date) and (pd.isna(e) or date < e) for s, e in stretches)
    return f


def scan(asset, sym, df, cal, inside):
    out = []

    def flag(date, check, value, detail):
        out.append(dict(asset_id=asset, yahoo_symbol=sym, date=pd.Timestamp(date).date(),
                        check=check, value=round(float(value), 4) if value is not None else None,
                        in_index=inside(pd.Timestamp(date)), detail=detail))

    df = df[(df.index >= W0) & (df.index < W1)]
    if df.empty:
        return out
    px = df["Close"]
    ret = px.pct_change(fill_method=None)
    adj_ret = df["Adj Close"].pct_change(fill_method=None)
    split = df["Stock Splits"].fillna(0)
    div = df["Dividends"].fillna(0)

    # --- split adjustment
    for d, k in split[split > 0].items():
        r = ret.get(d)
        if r is None or np.isnan(r):
            continue
        jump_if_unadjusted = 1 / k - 1
        if abs(r) > 0.2 and abs(np.log1p(r) - np.log(1 / k)) < abs(np.log1p(r)):
            flag(d, "split_not_adjusted", r, f"split {k:g}:1, Close moved {r:+.1%} (unadjusted would be {jump_if_unadjusted:+.1%})")
        elif abs(r) > 0.15:
            flag(d, "split_day_move", r, f"split {k:g}:1 recorded, yet Close moved {r:+.1%} that day "
                                         f"(odd ratios often mean Yahoo booked a spinoff as a split)")
        if not any(abs(k / s - 1) < 0.01 for s in SPLIT_RATIOS):
            flag(d, "odd_split_ratio", k, f"Yahoo recorded a {k:g}:1 split; ratios like this usually mean a "
                                          f"spinoff or special distribution was booked as a split (Close moved {r:+.1%})")
    for d, r in ret[ret.abs() > BIG].items():
        if split.get(d, 0) > 0:
            continue
        hit = [k for k in SPLIT_RATIOS if abs(np.log1p(r) - np.log(1 / k)) < 0.03]
        if hit:
            flag(d, "split_like_move", r, f"move {r:+.1%} matches a {hit[0]:g}:1 split, none recorded")
    factor = (df["Adj Close"] / df["Close"]).replace([np.inf, -np.inf], np.nan)
    fchg = factor.pct_change(fill_method=None)
    bad = fchg[(fchg.abs() > 0.01) & (div == 0) & (split == 0)]
    for d, v in bad.items():
        flag(d, "adj_factor_jump", v, "Adj Close/Close changed with no dividend or split that day")

    # --- big moves
    for d, r in adj_ret[adj_ret.abs() > BIG].items():
        flag(d, "big_move", r, f"Adj Close {r:+.1%} (Close {ret.get(d, np.nan):+.1%})")

    # --- volume gaps: no trading on calendar days between the first and last price
    life = cal[(cal >= df.index.min()) & (cal <= df.index.max())]
    vol = df["Volume"].reindex(life)
    dead = vol.isna() | (vol == 0)
    for s, e, n in runs(dead):
        if n >= 10:
            flag(s, "volume_gap", n, f"no volume for {n} trading days, {s.date()} to {e.date()}")

    # --- price gaps: missing rows inside the series
    missing = pd.Series(~life.isin(df.index), index=life)
    for s, e, n in runs(missing):
        if n >= 20:
            flag(s, "price_gap", n, f"no prices for {n} trading days, {s.date()} to {e.date()}, then trading resumes")

    # --- stale prices
    same = (px.diff() == 0) & (df["Volume"] > 0)
    for s, e, n in runs(same):
        if n >= 5:
            flag(s, "stale_price", n, f"Close unchanged {n + 1} days in a row up to {e.date()}")
    return out


def main():
    rv = pd.read_csv(UNIVERSE / "identity_review.csv", parse_dates=["start", "end"])
    idm = pd.read_csv(UNIVERSE / "identity_map.csv", parse_dates=["start", "end"])
    cal = pd.read_parquet(PRICES / "AAPL.parquet", columns=["Close"]).index
    cal = cal[(cal >= W0) & (cal < W1)]

    flags = []
    usable = rv[rv.status.isin(["OK", "PARTIAL", "NAME_MISMATCH"])]
    for (asset, sym), g in usable.groupby(["asset_id", "yahoo_symbol"]):
        df = pd.read_parquet(PRICES / f"{sym}.parquet")
        flags += scan(asset, sym, df, cal, in_index_fn(list(zip(g.start, g.end))))

    # --- PIT-level checks: reused tickers and re-entries
    for t, g in idm.groupby("ticker"):
        if g.cik.nunique() > 1:
            parts = "; ".join(f"{r.asset_id} (CIK {r.cik:.0f}, {r.wiki_name}) from {r.start.date()}" for r in g.itertuples())
            flags.append(dict(asset_id=",".join(g.asset_id.unique()), yahoo_symbol=t, date=g.start.max().date(),
                              check="ticker_reused", value=g.cik.nunique(), in_index=True, detail=parts))
    for a, g in idm.groupby("asset_id"):
        g = g.sort_values("start")
        for prev, nxt in zip(g.iloc[:-1].itertuples(), g.iloc[1:].itertuples()):
            if pd.notna(prev.end) and (nxt.start - prev.end).days > 10:
                flags.append(dict(asset_id=a, yahoo_symbol=nxt.yahoo_symbol, date=nxt.start.date(), check="re_entry",
                                  value=(nxt.start - prev.end).days, in_index=True,
                                  detail=f"left the index {prev.end.date()} as {prev.ticker}, rejoined {nxt.start.date()} as {nxt.ticker}"))

    fl = pd.DataFrame(flags).sort_values(["check", "asset_id", "date"])
    fl.to_csv(EVENTS / "flags.csv", index=False)
    print("flags by check (all / while in the index):")
    print(fl.groupby("check").agg(all=("check", "size"), in_index=("in_index", "sum")).to_string())

    # attach the hand-written reviews (web-search validation, PDF step) if there are any
    rp = HAND / "flag_reviews.csv"
    if rp.exists():
        rv_ = pd.read_csv(rp, comment="#", dtype={"date": str})
        fl["date"] = fl["date"].astype(str)
        out = fl.merge(rv_, on=["asset_id", "date", "check"], how="left")
        # flags that fall on a verified spinoff of that asset are explained by it
        spf = EVENTS / "spinoffs.csv"
        if spf.exists():
            sp = pd.read_csv(spf, parse_dates=["date"]).dropna(subset=["parent_asset"])
            for i, r in out[out.verdict.isna()].iterrows():
                d = pd.Timestamp(r.date)
                hit = sp[(sp.parent_asset == r.asset_id) & ((sp.date - d).abs() <= pd.Timedelta(days=3))]
                if len(hit):
                    h = hit.iloc[0]
                    booked = "Yahoo booked it as a split, so prices are already adjusted for the distribution" \
                        if r.check in ("odd_split_ratio", "split_day_move") else "price move from the distribution"
                    out.loc[i, ["verdict", "explanation", "action", "source"]] = [
                        "corporate_action", f"{h.kind} of {h.child_name} ({h.child_ticker}) on {h.date.date()}; {booked}",
                        "end pairs using this asset on this date; re-estimate hedge ratios from the next day",
                        "phase0/data/corporate_actions/spinoffs.csv"]
        out.to_csv(EVENTS / "flags_reviewed.csv", index=False)
        todo = out[out.in_index & out.verdict.isna()]
        print(f"reviewed: {out.verdict.notna().sum()}  in-index flags still unreviewed: {len(todo)}")
        if len(todo):
            print(todo[["check", "asset_id", "date", "detail"]].to_string(index=False))


if __name__ == "__main__":
    main()
