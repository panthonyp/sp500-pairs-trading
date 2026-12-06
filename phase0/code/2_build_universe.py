"""Step 1b: build the point-in-time (PIT) S&P 500 universe and the identity map.

Outputs (phase0/data/universe/):
  membership_intervals.csv  one row per stretch of index membership: ticker, start, end
                            (end = first day no longer a member, blank = still a member)
  monthly_constituents.csv  member list in effect at every month end in the window
  wiki_snapshots.parquet    Wikipedia's member table at each month end (name, GICS, CIK)
  wiki_changes.csv          Wikipedia's "selected changes" table (names + reasons)
  identity_map.csv          every membership stretch -> company (CIK) -> asset_id ->
                            Yahoo symbol to download. This is what fixes renames
                            (FB -> META) and reused tickers (BBT in 2026 is a different
                            company from BB&T in 2017).
  crosscheck_wikipedia.csv  months where the membership file and Wikipedia disagree

Why the CIK: tickers are not identities. They change (FB -> META) and get handed to
new companies (SE: Spectra Energy, then Sea Ltd). The SEC's CIK number stays with
the company, so stretches that share a CIK are one asset, priced on Yahoo under the
company's latest ticker.

  venv/bin/python phase0/code/2_build_universe.py
"""
import io
import re
from collections import Counter

import pandas as pd

from config import END, RAW, START, UNIVERSE, WIKI, HAND

W0, W1 = pd.Timestamp(START), pd.Timestamp(END)
RENAME_GAP = pd.Timedelta(days=10)   # old ticker leaves / new ticker joins within this -> rename
# The membership file labels a few pre-2019 stretches with a later ticker than the one
# Wikipedia (and the market) used at the time. Most still match Wikipedia later in the
# stretch; these three left the index before Wikipedia ever showed the later ticker.
WIKI_ALIASES = {"AABA": "YHOO", "KDP": "DPS", "WYND": "WYN"}


def norm_ticker(t):
    t = str(t).strip().upper().replace("-", ".")
    return re.sub(r"\[.*?\]", "", t)  # drop footnote marks like "ABC[1]"


# ---------------------------------------------------------------- membership file
def load_membership():
    df = pd.read_csv(RAW / "sp500_membership_fja05680.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["members"] = df["tickers"].str.split(",").apply(lambda xs: {norm_ticker(x) for x in xs})
    return df[["date", "members"]]


def membership_intervals(mem):
    open_since, rows = {}, []
    for date, members in zip(mem.date, mem.members):
        for t in members - open_since.keys():
            open_since[t] = date
        for t in [t for t in open_since if t not in members]:
            rows.append((t, open_since.pop(t), date))
    rows += [(t, s, pd.NaT) for t, s in open_since.items()]
    iv = pd.DataFrame(rows, columns=["ticker", "start", "end"])
    # cut stretches where the ticker passed to a different company on the same day
    sp = HAND / "stretch_splits.csv"
    if sp.exists():
        for s in pd.read_csv(sp, comment="#", parse_dates=["split_date"]).itertuples():
            hit = iv[(iv.ticker == s.ticker) & (iv.start < s.split_date) & (iv.end.isna() | (iv.end > s.split_date))]
            for i in hit.index:
                old_end = iv.at[i, "end"]
                iv.at[i, "end"] = s.split_date
                iv.loc[len(iv)] = [s.ticker, s.split_date, old_end]
    # keep stretches that overlap the study window
    iv = iv[(iv.start < W1) & (iv.end.isna() | (iv.end > W0))]
    return iv.sort_values(["ticker", "start"]).reset_index(drop=True)


def members_on(mem, date):
    return mem[mem.date <= date].iloc[-1].members


# ---------------------------------------------------------------- Wikipedia
def pick(cols, *keys):
    for c in cols:
        if any(k in c.lower() for k in keys):
            return c
    return None


def parse_snapshot(html):
    for t in pd.read_html(io.StringIO(html)):
        cols = [str(c) for c in t.columns]
        tc, cc = pick(cols, "symbol", "ticker"), pick(cols, "cik")
        if tc and cc and len(t) > 400:
            t.columns = cols
            out = pd.DataFrame({
                "ticker": t[tc].map(norm_ticker),
                "name": t[pick(cols, "security", "company")].astype(str).str.replace(r"\[.*?\]", "", regex=True).str.strip(),
                "sector": t[pick(cols, "gics sector", "sector")],
                "sub_industry": t[pick(cols, "sub")],
                "cik": pd.to_numeric(t[cc], errors="coerce"),
            })
            return out
    raise ValueError("constituents table not found")


def load_wiki_snapshots():
    frames = []
    for p in sorted(WIKI.glob("snap_*.html")):
        month, revid = p.stem.split("_")[1], p.stem.split("_")[2]
        s = parse_snapshot(p.read_text())
        s["month"] = pd.Period(month, "M").to_timestamp("M")
        s["revid"] = int(revid)
        frames.append(s)
    return pd.concat(frames, ignore_index=True)


def load_wiki_changes():
    """The "selected changes" table. Wikipedia dropped it from the page in Aug 2026,
    so use the newest saved version of the page that still has it."""
    pages = [WIKI / "current_sp500.html"] + sorted(WIKI.glob("snap_*.html"), reverse=True)
    for p in pages:
        for t in pd.read_html(io.StringIO(p.read_text())):
            if t.shape[1] != 6:
                continue
            head = " ".join(str(x) for x in t.iloc[:2].values.ravel()).lower() + " ".join(map(str, t.columns)).lower()
            if "reason" in head and "added" in head:
                t.columns = ["date", "added_ticker", "added_name", "removed_ticker", "removed_name", "reason"]
                t["date"] = pd.to_datetime(t["date"], errors="coerce", format="mixed")
                t = t.dropna(subset=["date"]).copy()
                for c in ["added_ticker", "removed_ticker"]:
                    t[c] = t[c].where(t[c].isna(), t[c].astype(str).map(norm_ticker))
                for c in ["added_name", "removed_name", "reason"]:
                    t[c] = t[c].astype(str).str.replace(r"\[\d+\]", "", regex=True).replace("nan", "")
                print(f"  changes table from {p.name}: {len(t)} rows")
                return t
    raise ValueError("changes table not found")


# ---------------------------------------------------------------- identity
def mode(values):
    values = [v for v in values if pd.notna(v)]
    return Counter(values).most_common(1)[0][0] if values else None


def attach_wiki(iv, snaps):
    """CIK and name for each membership stretch, from the snapshots taken during it."""
    by_ticker = {t: g for t, g in snaps.groupby("ticker")}
    ciks, names, how = [], [], []
    for r in iv.itertuples():
        g = by_ticker.get(r.ticker)
        end = r.end if pd.notna(r.end) else W1 + pd.Timedelta(days=62)
        hit = g[(g.month >= r.start) & (g.month < end)] if g is not None else None
        method = "snapshot during membership"
        if hit is None or hit.empty:   # stretch shorter than a month, or Wikipedia lagged
            hit = g[(g.month >= r.start - pd.Timedelta(days=45)) & (g.month < end + pd.Timedelta(days=45))] if g is not None else None
            method = "snapshot within 45 days"
        if (hit is None or hit.empty) and r.ticker in WIKI_ALIASES:
            ga = by_ticker.get(WIKI_ALIASES[r.ticker])
            hit = ga[(ga.month >= r.start) & (ga.month < end)] if ga is not None else None
            method = f"snapshot under Wikipedia ticker {WIKI_ALIASES[r.ticker]}"
        if hit is None or hit.empty:
            ciks.append(None); names.append(None); how.append("no Wikipedia match")
            continue
        ciks.append(mode(hit.cik)); names.append(mode(hit.name)); how.append(method)
    iv = iv.copy()
    iv["cik"], iv["wiki_name"], iv["cik_source"] = ciks, names, how
    return iv


def overlaps(a, b):
    a_end = a.end if pd.notna(a.end) else pd.Timestamp.max
    b_end = b.end if pd.notna(b.end) else pd.Timestamp.max
    return a.start < b_end and b.start < a_end


def build_chains(iv):
    """Group stretches of the same company (CIK) into assets.

    Same CIK at the same time = different share classes (GOOGL / GOOG) -> separate assets.
    Same CIK, not overlapping = the same asset (re-entry, or rename like FB -> META).
    """
    iv = iv.copy()
    iv["chain"] = None
    notes = {}
    n = 0
    for cik, g in iv.groupby("cik", dropna=False):
        if pd.isna(cik):
            for i in g.index:
                iv.at[i, "chain"] = f"c{n}"; n += 1
            continue
        chains = []  # list of lists of row indices
        for i in g.sort_values("start").index:
            r = iv.loc[i]
            free = [c for c in chains if not any(overlaps(iv.loc[j], r) for j in c)]
            same = [c for c in free if iv.loc[c[-1], "ticker"] == r.ticker]
            adj = [c for c in free if pd.notna(iv.loc[c[-1], "end"]) and abs(iv.loc[c[-1], "end"] - r.start) <= RENAME_GAP]
            choice = same or adj or free
            if len(choice) > 1 and not same:
                notes[i] = "ambiguous: several share classes could continue as " + r.ticker
            if choice:
                choice[0].append(i)
            else:
                chains.append([i])
        for c in chains:
            for j in c:
                iv.at[j, "chain"] = f"c{n}"
            n += 1
    iv["chain_note"] = pd.Series(notes)
    return iv


def assign_assets(iv):
    last = (iv.sort_values("start").groupby("chain").tail(1)
              .set_index("chain")[["ticker", "start", "end"]])
    iv["latest_ticker"] = iv.chain.map(last.ticker)
    iv["yahoo_symbol"] = iv["latest_ticker"].str.replace(".", "-", regex=False)
    # readable asset ids; a reused ticker gets the first year as a suffix
    first_start = iv.groupby("chain").start.min()
    counts = last.ticker.value_counts()
    ids = {c: (t if counts[t] == 1 else f"{t}_{first_start[c].year}") for c, t in last.ticker.items()}
    iv["asset_id"] = iv.chain.map(ids)
    return iv


def apply_overrides(iv):
    p = HAND / "identity_overrides.csv"
    if not p.exists():
        iv["override_note"] = None
        return iv
    ov = pd.read_csv(p, parse_dates=["start"], comment="#")
    iv["override_note"] = None
    for o in ov.itertuples():
        m = (iv.ticker == o.ticker) & (iv.start == o.start)
        if not m.any():
            print(f"  override did not match: {o.ticker} {o.start.date()}")
            continue
        for col in ["asset_id", "yahoo_symbol"]:
            v = getattr(o, col)
            if pd.notna(v) and str(v).strip():
                iv.loc[m, col] = None if str(v).strip() == "NONE" else str(v).strip()
        iv.loc[m, "override_note"] = o.note
    return iv


# ---------------------------------------------------------------- main
def main():
    mem = load_membership()
    iv = membership_intervals(mem)
    iv.to_csv(UNIVERSE / "membership_intervals.csv", index=False, date_format="%Y-%m-%d")

    months = pd.date_range(W0, W1, freq="ME")
    monthly = pd.DataFrame([(m, t) for m in months for t in sorted(members_on(mem, m))],
                           columns=["month_end", "ticker"])

    snaps = load_wiki_snapshots()
    snaps.to_parquet(UNIVERSE / "wiki_snapshots.parquet", index=False)
    changes = load_wiki_changes()
    changes.to_csv(UNIVERSE / "wiki_changes.csv", index=False, date_format="%Y-%m-%d")

    # cross-check membership file vs Wikipedia, month by month
    rows = []
    for m in months:
        w = set(snaps.loc[snaps.month == m, "ticker"])
        if not w:
            continue
        f = members_on(mem, m)
        rows.append(dict(month_end=m, n_file=len(f), n_wiki=len(w),
                         only_in_file=",".join(sorted(f - w)), only_in_wiki=",".join(sorted(w - f))))
    xc = pd.DataFrame(rows)
    xc.to_csv(UNIVERSE / "crosscheck_wikipedia.csv", index=False, date_format="%Y-%m-%d")

    iv = attach_wiki(iv, snaps)
    iv = build_chains(iv)
    iv = assign_assets(iv)
    iv = apply_overrides(iv)
    cols = ["asset_id", "ticker", "start", "end", "cik", "wiki_name", "yahoo_symbol",
            "latest_ticker", "cik_source", "chain_note", "override_note"]
    iv[cols].sort_values(["asset_id", "start"]).to_csv(UNIVERSE / "identity_map.csv", index=False, date_format="%Y-%m-%d")

    monthly = monthly.merge(iv[["ticker", "start", "end", "asset_id"]], on="ticker", how="left")
    monthly = monthly[(monthly.start <= monthly.month_end) & (monthly.end.isna() | (monthly.end > monthly.month_end))]
    # one row per company: the membership file sometimes lists one company under two tickers
    dup = monthly.duplicated(["month_end", "asset_id"], keep=False)
    if dup.any():
        pairs = monthly[dup].groupby("asset_id").ticker.agg(lambda s: "/".join(sorted(set(s))))
        print(f"  same company listed twice in some months (kept once): {', '.join(pairs)}")
    monthly = monthly.sort_values(["month_end", "asset_id", "start"]).drop_duplicates(["month_end", "asset_id"], keep="last")
    monthly[["month_end", "ticker", "asset_id"]].to_csv(UNIVERSE / "monthly_constituents.csv", index=False, date_format="%Y-%m-%d")

    # ---- report
    n_mis = (xc.only_in_file.str.len() > 0) | (xc.only_in_wiki.str.len() > 0)
    print(f"membership stretches in window: {len(iv)}  tickers: {iv.ticker.nunique()}  assets: {iv.asset_id.nunique()}")
    print(f"monthly constituents: {monthly.groupby('month_end').size().agg(['min', 'max']).to_dict()}")
    print(f"Wikipedia snapshots parsed: {snaps.month.nunique()} months, CIK found for "
          f"{iv.cik.notna().sum()}/{len(iv)} stretches")
    print(f"months where file and Wikipedia differ: {n_mis.sum()}/{len(xc)} "
          f"(median {xc.apply(lambda r: len(r.only_in_file.split(',')) if r.only_in_file else 0, axis=1).median():.0f} tickers)")
    renamed = iv[iv.ticker != iv.latest_ticker]
    print(f"stretches priced under a later ticker (renames): {len(renamed)}")
    print(f"ambiguous chains to review: {iv.chain_note.notna().sum()}  no CIK: {iv.cik.isna().sum()}")


if __name__ == "__main__":
    main()
