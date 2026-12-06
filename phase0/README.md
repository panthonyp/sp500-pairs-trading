# Phase 0: clean, point-in-time S&P 500 data

**Goal (from the brief):** build a price dataset for every stock that was in the S&P 500 at any time
from **Aug 2016 to Jul 2026**, so the backtest in Phase 1 isn't limited to the companies that survived.
The data also has to be correct around splits, spinoffs, mergers and reused tickers.

**Status:** done and checked against outside sources on 2026-11-13. Phases 1–4 are built on top of it;
see [`../WORKFLOW.md`](../WORKFLOW.md).

> **Note:** the `data/` folder (about 180 MB of downloaded and processed prices) is not in this repository.
> Re-create it by running the 8 steps in section 3.

---

## 1. The one thing Phase 1 needs

Everything Phase 1 needs is in **`data/final_panel/`**. Each file is a table with one row per trading
day (2,514 days) and one column per stock (693 stocks).

| File | What's in it | How to use it |
|---|---|---|
| `adj_close.parquet` | Prices adjusted for splits **and** dividends | Use these to compute returns |
| `close.parquet` | Prices adjusted for splits only | Use these for price levels |
| `volume.parquet` | Shares traded each day | |
| `in_index.parquet` | `True` on days the stock was in the S&P 500 | **Always mask with this.** A stock only counts on days it was a member |
| `spinoff_day.parquet` | `True` on a parent company's spinoff day | **Drop that day's return.** End any pair using that stock there, and estimate a new hedge ratio from the next day |

```python
import pandas as pd
P = "phase0/data/final_panel/"
px  = pd.read_parquet(P + "adj_close.parquet")
mem = pd.read_parquet(P + "in_index.parquet")
spin = pd.read_parquet(P + "spinoff_day.parquet")
px_members = px.where(mem)                                     # prices only while in the index
rets = px_members.pct_change(fill_method=None).mask(spin)      # drop spinoff-day returns
```

Other files Phase 1 will use:

- **Sectors:** `data/universe/gics_monthly.csv` gives each stock's sector code (2 digits) and
  industry group (4 digits) as they were *at the time*.
- **Same company, different share classes:** GOOG/GOOGL, FOXA/FOX, NWSA/NWS and UAA/UA share a company
  ID (CIK) in `data/universe/identity_map.csv`. Don't pair them with each other.
- **Exits:** `data/corporate_actions/exits.csv` lists each time a stock left the index, why it left,
  and its last price.

---

## 2. Folder map

```
(repository root)
├── venv/                         Python environment (run everything with venv/bin/python; not in the repo)
└── phase0/
    ├── README.md                 this file
    ├── code/                     the pipeline, numbered in the order you run it
    │   ├── config.py             study window + every folder path (edit paths here only)
    │   ├── 1_fetch_sources.py
    │   ├── ...
    │   └── 8_coverage.py
    ├── hand_checked/             corrections I checked by hand against sources; the code applies them
    ├── data/                     (not in the repo; created by the steps below)
    │   ├── raw_downloads/        untouched downloads: membership file, 122 Wikipedia snapshots
    │   ├── yahoo_prices/         one file per stock, exactly as Yahoo sent it (never edited)
    │   ├── universe/             who was in the index when, company identities, sectors, coverage
    │   ├── corporate_actions/    exits, spinoffs, ticker changes, reused tickers, anomaly flags
    │   └── final_panel/          ★ the cleaned dataset for Phase 1
    ├── figures/                  coverage heatmap, members-vs-priced chart, plots of flagged stocks
    └── verification/
        ├── code/                 scripts that re-check the data against outside sources
        └── results/              verification_report.html ★, tables, contact sheets (the chart per stock is not in the repo)
```

---

## 3. What happens, step by step

Run these from the repository root. Each step can be re-run safely, and the download
steps skip anything they already have.

```bash
venv/bin/python phase0/code/1_fetch_sources.py
venv/bin/python phase0/code/2_build_universe.py
venv/bin/python phase0/code/3_download_prices.py
venv/bin/python phase0/code/4_verify_identity.py
venv/bin/python phase0/code/5_corporate_actions.py
venv/bin/python phase0/code/6_check_prices.py
venv/bin/python phase0/code/7_gics.py
venv/bin/python phase0/code/8_coverage.py
# only redraw the flagged-stock charts (figures/flagged_series/), without rewriting any data:
venv/bin/python phase0/code/8_coverage.py --plots-only
```

| Step | Script | What it does | What the brief asked for |
|---|---|---|---|
| 1 | `1_fetch_sources.py` | Downloads the S&P 500 membership history (github.com/fja05680/sp500). It also downloads a monthly snapshot of Wikipedia's S&P 500 list, 122 in all, each giving the company name, sector and SEC company ID (CIK) | Point-in-time universe |
| 2 | `2_build_universe.py` | Works out which companies were members on each date. It ties each ticker to a company by CIK, so renamed tickers stay one stock (FB→META) and reused tickers become separate stocks (`DD_1996` vs `DD_2017`) | Point-in-time universe, reused tickers (XYZ_OLD / XYZ_NEW) |
| 3 | `3_download_prices.py` | Downloads daily prices, dividends and splits from Yahoo (yfinance), one parquet per stock | Price pipeline, store locally |
| 4 | `4_verify_identity.py` | Checks that each Yahoo series is the right company. Yahoo sometimes gives an old ticker to a new company (SE was Spectra Energy, now it's Sea Ltd) | Reused tickers |
| 5 | `5_corporate_actions.py` | Builds the tables of exits (mergers, bankruptcies, removals for size), spinoffs, ticker changes and reused tickers, with each exiting stock's last traded price | Spinoffs, M&A / delistings |
| 6 | `6_check_prices.py` | Checks split adjustments and flags anomalies: moves over ±40%, multi-week volume gaps, prices that disappear and come back, stale prices. Every flag was looked up and given a verdict | Split check, anomaly flagging, web-search validation |
| 7 | `7_gics.py` | Assigns each stock a sector (2-digit) and industry group (4-digit), using the Wikipedia snapshots from the time, so delisted stocks get classified too | Historical GICS, no deeper than 4 digits |
| 8 | `8_coverage.py` | Builds `final_panel/` and applies the hand-checked price fixes. It forward-fills gaps of up to 3 days inside a series, and draws the missing-data heatmap and coverage charts | Plotting and coverage analysis |

### The hand-checked files (`hand_checked/`)

The scripts make their first guess automatically, and these files override them where a person checked
the facts. Each row cites its source. If you edit one, re-run the pipeline from the step that uses it.

| File | What it fixes | Used by step |
|---|---|---|
| `identity_overrides.csv` | Ticker → company → Yahoo symbol, where the automatic match was wrong | 2 |
| `stretch_splits.csv` | Dates where a ticker passed to a different company partway through a membership | 2 |
| `exit_reviews.csv` | The true reason each company left the index (102 checked against S&P announcements) | 5 |
| `spinoffs_manual.csv` | 85 spinoffs with dates and share ratios | 5 |
| `flag_reviews.csv` | A verdict for every anomaly flag (real move / data error / corporate action) | 6 |
| `gics_retired_names.csv` | Old GICS sector names that no longer exist, mapped to their codes | 7 |
| `price_corrections.csv` | 4 spinoff days where Yahoo's adjustment was wrong (see section 5) | 8 |

---

## 4. Results

- **Universe:** 693 different companies were in the index at some point in the window, with 503–505
  members each month.
- **Prices:** Yahoo has prices for 586 of the 693 companies and for **91.6% of member-days**. 585 of
  them are tradable, meaning they have a price on at least 95% of their member days.
  - In late 2016 about 90 members a month have no prices. By July 2026 only 6 are missing.
  - The 107 companies with no Yahoo prices are mostly ones that were acquired (TWTR, CELG, XLNX,
    ATVI, PXD…), went bust (SIVB, FRC…), or whose ticker now belongs to another company.
- **Splits:** all 72 splits during index membership are confirmed by OCC memos or SEC filings. No
  unadjusted splits were found.
- **Spinoffs:** 85 spinoffs. Yahoo usually records a spinoff as a fractional "split" (e.g. GE 1.281
  on 2023-01-04 for GE HealthCare), so the parent's earlier prices are already scaled down. Even
  when Yahoo gets this right, the return on the spinoff day is only accurate to a few %, so those
  72 days are marked in `spinoff_day.parquet`.
- **Anomalies:** 83 flags inside membership periods, all reviewed:
  - 14 real ±40% moves (e.g. the 2020-03-09 oil crash)
  - 54 spinoff or merger bookings
  - 6 reused tickers and 4 re-entries
  - 2 stock-dividend adjustments
  - 3 data errors
- **GICS:** all 693 companies classified. 81 changed industry group while in the index, e.g. in
  Sep 2018 GOOGL, META and EA moved to the new Communication Services sector (5020).

## 5. Mistakes found and fixed (verification, 2026-11-13)

The data was re-checked against an independent price source (MarketWatch), S&P's own announcements,
and SEC filings. Open **`verification/results/verification_report.html`** for the full report with charts.

- **Yahoo matched MarketWatch** on 33 of 38 test windows (452 stock-days). All 5 mismatches were
  spinoff days.

**Wrong spinoff days in Yahoo's data.** These are fixed in `hand_checked/price_corrections.csv`. The
raw Yahoo files are left untouched, and only `final_panel/` is corrected.

| Stock | Date | Problem | Return that day: before → after (MarketWatch) |
|---|---|---|---|
| BIIB | 2017-02-02 | Yahoo didn't adjust for the Bioverativ spinoff | −6.2% → +1.84% (+1.84%) |
| APTV | 2026-04-01 | Yahoo didn't adjust for the VGNT spinoff | −10.6% → +5.56% (+5.56%) |
| RTX | 2020-04-03 | Yahoo's adjustment for Carrier + Otis was too small | −7.8% → −1.58% (−1.58%) |
| XRX | 2017-01-03 | Yahoo adjusted for Conduent twice | +37.6% → +19.81% (+19.83%) |

**Mistakes in our own exit table.** These are fixed in `hand_checked/exit_reviews.csv`; the full
old-vs-new list is in `verification/results/tables/J_fix_exit_labels.csv`.

- **26 exit reasons were wrong:**
  - 13 companies removed for being too small had been labelled "acquired" or "spinoff". The reason
    text belonged to the company *added* that day.
  - 3 mergers (Disney / 21st Century Fox, UTC / Raytheon) had been labelled "spinoff".
  - 10 exits with a blank or "unknown" reason are now identified.
- **8 final prices** were in Yahoo's adjusted units instead of the price that actually traded, e.g.
  WYND $50.03 instead of $110.82. The full list is in `J_fix_final_prices.csv`. `final_close` is now
  the traded price, and `final_close_yahoo` is in the panel's units.
- **One fake exit** (KORS 2018, a duplicate listing) was removed.

`verification/code/5_check_fixes.py` confirmed that each fix changed only the day it was meant to.

## 6. Known gaps and open questions

- **Survivorship bias is reduced, not removed.** The membership list is complete, but Yahoo has no
  prices for most companies that were acquired or went bankrupt. Only 3 of the 82 exits by
  acquisition or bankruptcy have a final price (counted after the exit labels were corrected). Filling
  the gap needs another data source (CRSP via WRDS, Norgate, EODHD…). Decision for Phases 1–4: accept the
  gap; only stocks with prices on at least 95% of the formation window can be paired (see `../WORKFLOW.md`, section 6).
- **Spinoff days that weren't corrected.** Yahoo's adjustment is off by more than 3% from the
  market-implied one on J 2024-09-30 (−5%) and on YUM, BWA and DD (about 3% each). These days are
  masked in `spinoff_day.parquet`, but the earlier prices aren't rescaled. See
  `verification/results/tables/C_D_spinoffs.csv`.
- **Unverified exit details:** AABA's 2017 removal date (the S&P page wouldn't load), and WYND's 2018
  exit reason.
- **`DD_1996` before 2017-09:** it's unresolved whether Yahoo's history is E.I. du Pont's or Dow
  Chemical's. The merger's fixed exchange ratio kept the two prices close in that year.
- **Paramount** (CBS → VIAC → PARA → PSKY) has no usable Yahoo history, because PARA now belongs to
  another company.
- **Membership source quirks:** dates sometimes differ from Wikipedia by a few days. The source also
  lists Michael Kors twice (merged here) and leaves out Tyco for Aug 2016.

### Small definitions worth knowing

- **Adj Close** is adjusted backwards for dividends. Returns are correct, but older price *levels*
  use information from later dates.
- **Forward-filling** fills gaps of up to 3 days, and only *inside* a series. Nothing is filled after a
  stock's last real price.
- **"GICS4"** is the industry group. The brief calls it "sub-industry", but in GICS that is the
  8-digit level.

## 7. Re-running the verification

```bash
venv/bin/python phase0/verification/code/1_plot_every_stock.py      # a chart for every stock (+ contact sheets)
venv/bin/python phase0/verification/code/2_check_internal.py        # recompute Yahoo's adjustments (needs internet)
venv/bin/python phase0/verification/code/3_compare_marketwatch.py   # Yahoo vs MarketWatch
venv/bin/python phase0/verification/code/4_build_report.py          # builds verification_report.html
```

`5_check_fixes.py` compares old files with new ones, so it only runs if you saved copies of
`exits.csv` and `adj_close.parquet` before re-running the pipeline.
