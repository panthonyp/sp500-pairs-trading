"""Step 6: GICS sector (2-digit) and industry group (4-digit) for every asset, point in time.

Source: the monthly Wikipedia snapshots already downloaded, which list each member's
GICS sector and sub-industry as they were at the time (so a company that was later
delisted still has its classification). Names are turned into codes with the GICS
structure table from Wikipedia's GICS page (current, 2023 structure), plus a small
hand-made table for names that GICS has since retired (gics_retired_names.csv).

The PDF's limit: do not go deeper than 4 digits. Note the PDF calls the 4-digit code
"sub-industry"; in GICS it is the industry group (sub-industry is 8 digits).

Outputs (phase0/data/universe/):
  gics_monthly.csv   month_end, asset_id, ticker, sector/sub-industry names, gics2, gics4
  gics_assets.csv    one row per asset: latest gics2/gics4 in the window, and whether
                     its classification changed while it was in the index

  venv/bin/python phase0/code/7_gics.py
"""
import io
import re

import pandas as pd

from config import HAND, UNIVERSE, WIKI

SECTOR_ALIASES = {"telecommunication services": "50", "telecommunications services": "50",
                  "telecommunications": "50", "communications services": "50",
                  "consumer discretionary": "25"}


def key(name):
    s = str(name).lower().replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def structure():
    t = pd.read_html(io.StringIO((WIKI / "gics_structure.html").read_text()))[0]
    t.columns = ["s", "s_name", "g", "g_name", "i", "i_name", "u", "u_name"]
    t = t.dropna(subset=["u"])
    lut, sectors = {}, {}
    for r in t.itertuples():
        g8 = str(int(r.u))
        lut.setdefault(key(r.u_name), g8)                # sub-industry -> 8 digits
        lut.setdefault(key(r.i_name), g8[:6])            # industry      -> 6 digits
        lut.setdefault(key(r.g_name), g8[:4])            # industry grp  -> 4 digits
        sectors[key(r.s_name)] = g8[:2]
    retired = HAND / "gics_retired_names.csv"
    if retired.exists():
        for r in pd.read_csv(retired, dtype=str, comment="#").itertuples():
            lut[key(r.name)] = r.code
    return lut, sectors


def main():
    lut, sectors = structure()
    snaps = pd.read_parquet(UNIVERSE / "wiki_snapshots.parquet")
    idm = pd.read_csv(UNIVERSE / "identity_map.csv", parse_dates=["start", "end"])
    tol = pd.Timedelta(days=45)

    # attach each snapshot row to the membership stretch it belongs to: by ticker first,
    # then by CIK for rows where Wikipedia used a ticker the membership file doesn't
    # (e.g. PCLN in 2016, which the membership file already calls BKNG)
    def within(df):
        end = df.end.fillna(pd.Timestamp("2100-01-01"))
        return df[(df.month >= df.start - tol) & (df.month < end + tol)]

    by_t = within(snaps.merge(idm[["ticker", "start", "end", "asset_id"]], on="ticker"))
    # prefer the stretch that really contains the month over one that only matches within tolerance
    by_t["inside"] = (by_t.month >= by_t.start) & (by_t.end.isna() | (by_t.month < by_t.end))
    by_t = by_t.sort_values(["month", "ticker", "inside", "start"]).drop_duplicates(["month", "ticker"], keep="last")
    rest = snaps.merge(by_t[["month", "ticker"]], on=["month", "ticker"], how="left", indicator=True)
    rest = rest[rest._merge == "left_only"].drop(columns="_merge")
    by_c = within(rest.merge(idm[["cik", "start", "end", "asset_id"]].dropna(subset=["cik"]), on="cik"))
    by_c = by_c[by_c.groupby(["month", "ticker"]).asset_id.transform("nunique") == 1]  # skip share-class ties
    by_c = by_c.drop_duplicates(["month", "ticker"])
    taken = set(zip(by_t.month, by_t.asset_id))
    by_c = by_c[[(mo, a) not in taken for mo, a in zip(by_c.month, by_c.asset_id)]]
    m = pd.concat([by_t, by_c], ignore_index=True)

    m["code"] = m.sub_industry.map(lambda n: lut.get(key(n)))
    m["gics2"] = m.sector.map(lambda n: sectors.get(key(n), SECTOR_ALIASES.get(key(n))))
    m["gics4"] = m.code.str[:4]
    m["match"] = m.code.str.len().map({8: "sub-industry", 6: "industry", 4: "industry group"})
    bad = m[m.code.isna()]
    # sector code from the sub-industry code when the sector name was missing or odd
    m["gics2"] = m.gics2.fillna(m.code.str[:2])

    out = m[["month", "asset_id", "ticker", "sector", "sub_industry", "gics2", "gics4", "match"]]
    out = out.rename(columns={"month": "month_end"}).sort_values(["asset_id", "month_end"])
    out.to_csv(UNIVERSE / "gics_monthly.csv", index=False, date_format="%Y-%m-%d")

    def summarise(g):
        g = g.dropna(subset=["gics4"])
        if g.empty:
            return pd.Series(dict(gics2=None, gics4=None, sector=None, sub_industry=None, changed=False, history=""))
        last = g.iloc[-1]
        runs = g.loc[g.gics4.ne(g.gics4.shift()), ["month_end", "gics4"]]
        return pd.Series(dict(gics2=last.gics2, gics4=last.gics4, sector=last.sector,
                              sub_industry=last.sub_industry, changed=len(runs) > 1,
                              history="; ".join(f"{r.month_end:%Y-%m} {r.gics4}" for r in runs.itertuples())))

    assets = out.groupby("asset_id").apply(summarise, include_groups=False)
    missing = sorted(set(idm.asset_id) - set(assets.dropna(subset=["gics4"]).index))
    assets = assets.reindex(sorted(idm.asset_id.unique()))
    assets.to_csv(UNIVERSE / "gics_assets.csv")

    print(f"snapshot rows matched to assets: {len(m):,}; names without a code: {len(bad):,} "
          f"({bad.sub_industry.nunique()} distinct)")
    if len(bad):
        print(bad.groupby("sub_industry").size().sort_values(ascending=False).head(40).to_string())
    print(f"assets with a GICS4 code: {assets.gics4.notna().sum()}/{len(assets)}; "
          f"changed group while in the index: {int(assets.changed.sum())}")
    if missing:
        print("assets with no classification:", ", ".join(missing))
    print(assets.groupby("gics4").size().rename("assets").to_string())


if __name__ == "__main__":
    main()
