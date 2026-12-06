# How Phase 0 was built, step by step

This guide breaks the finished Phase 0 back into the small steps that built it, in order, so you could
rebuild it from an empty folder. Each step covers:

- **Why:** what problem it solves
- **Small steps:** what the code actually does, in plain words
- **Output:** the files it writes
- **Check:** how you know it worked
- **Lesson:** what went wrong along the way

The scripts are in `phase0/code/`. Run each one from the project folder, e.g.
`venv/bin/python phase0/code/2_build_universe.py`.

---

## Step 0: Set up the project

**Why:** every later script needs the same dates and folder names, so they're defined once.

**Small steps:**
1. Create a virtual environment and install the libraries:
   `python3 -m venv venv` then `venv/bin/pip install pandas pyarrow yfinance requests matplotlib lxml`.
2. Write `config.py` with:
   - the study window: `START = "2016-08-01"` and `END = "2026-08-01"`. The end date is exclusive, so the
     last day is 2026-07-31.
   - one variable per folder (`RAW`, `PRICES`, `UNIVERSE`, `EVENTS`, `PANEL`, `HAND`, …), with code
     that creates each folder if it's missing.
   - a helper `yahoo_symbol()` that turns `BRK.B` into `BRK-B`, because the index writes share classes
     with a dot and Yahoo uses a dash.
3. Every other script starts with `from config import ...`.

**Lesson:** keeping all paths in one file is what made it easy to reorganize the folders later.

---

## Step 1: Download the raw sources (`1_fetch_sources.py`)

**Why:** you can't know who was in the S&P 500 in 2017 from today's list. You need a historical source.

**Small steps:**
1. **Membership history.** Download one CSV from github.com/fja05680/sp500. Each row is a date the
   index changed, plus the full comma-separated member list on that date. It's saved untouched in
   `raw_downloads/`.
2. **Wikipedia snapshots.** This source is needed because the membership file has tickers but no
   company IDs.
   - Ask Wikipedia's API for every revision of the page "List of S&P 500 companies" (`prop=revisions`,
     500 at a time, following `rvcontinue` until there are no more).
   - For each month end from Jul 2016 to Aug 2026, pick the **last revision on or before that day** and
     download its HTML (`action=parse&oldid=...`). That gives 122 files named `snap_YYYY-MM_<revid>.html`.
   - Each snapshot's table has the ticker, company name, GICS sector, GICS sub-industry and **SEC CIK**,
     all *as they were that month*.
3. **Two more pages:**
   - the current S&P 500 page, whose "changes" table lists who was added and removed, and why
   - the GICS page, whose table gives the code for each sector name
4. **Be polite to the servers and make it resumable:**
   - Send a User-Agent string.
   - If a request fails, retry and wait longer each time (5s, 10s, 20s…), following `Retry-After`.
   - Wait 2 seconds between pages.
   - Skip any snapshot already on disk.

**Output:** `raw_downloads/sp500_membership_fja05680.csv` and `raw_downloads/wikipedia/*.html`.

**Check:** 122 snapshot files exist.

---

## Step 2: Build the point-in-time universe and identity map (`2_build_universe.py`)

**Why:** this solves the PDF's survivorship-bias and reused-ticker problems. A ticker is not a company:
FB became META, and SE was Spectra Energy before it was Sea Ltd. The fix is to identify every company by
its **SEC CIK**, a number that never changes.

**Small steps:**
1. **Clean the tickers:** uppercase, turn `-` into `.`, and drop footnote marks like `[1]`.
2. **Turn change-dates into membership stretches.** Walk through the membership file in date order and
   keep a dictionary of "ticker → date it joined":
   - a ticker that appears for the first time is opened
   - a ticker that disappears is closed, giving one row: (ticker, start, end)
   - tickers still present at the end get `end = blank`, meaning still a member

   This produces `membership_intervals.csv`. "End" means the first day the stock was *no longer* a
   member.
3. **Cut the stretches listed in `hand_checked/stretch_splits.csv`.** These are places where the file
   keeps a ticker continuous although it passed to another company on that day.
4. **Keep only stretches that overlap the window** (Aug 2016 – Jul 2026).
5. **Monthly member lists:** for each month end, take the last membership row on or before it. This
   produces `monthly_constituents.csv`.
6. **Parse all 122 snapshots.**
   - `pd.read_html` finds every table on the page. Keep the one that has a ticker column, a CIK column
     and more than 400 rows.
   - Build one big table with columns `month, ticker, name, sector, sub_industry, cik`.
7. **Cross-check:** for each month, compare the file's member set with Wikipedia's and save the
   differences (`crosscheck_wikipedia.csv`). They were mostly a few days of timing.
8. **Give each stretch a CIK.** Look up the snapshots taken *during* the stretch and take the most
   common CIK.
   - If none is found (the stretch is shorter than a month), widen the search by 45 days on each side.
   - Three tickers needed aliases because the file uses a later ticker than the one Wikipedia showed
     at the time: AABA←YHOO, KDP←DPS and WYND←WYN.
9. **Group stretches into assets ("chains"):**
   - **Same CIK, not overlapping in time:** the same asset. That covers a rename (FB → META) or a
     company leaving and rejoining.
   - **Same CIK at the same time:** different share classes (GOOGL and GOOG), kept as separate assets.
   - **When two chains could continue:** prefer the same ticker, then a chain that ended within 10 days
     (a rename). Anything still ambiguous is flagged for a person to look at.
10. **Name the assets:**
    - Each chain is priced under its **latest** ticker (FB's history is downloaded as META).
    - If two different companies used the same ticker, add the year they first joined:
      `DD_1996` vs `DD_2017`. This is the PDF's XYZ_OLD / XYZ_NEW rule.
11. **Apply `hand_checked/identity_overrides.csv` last.** It holds manual fixes found in later steps,
    e.g. `NONE` when Yahoo's symbol now belongs to a different company.

**Output:**
- `identity_map.csv` gives each stretch → CIK → asset_id → Yahoo symbol.
- `monthly_constituents.csv` has one row per company per month, so a company listed twice is only
  kept once.

**Check:**
- Every month has 503–505 members.
- All 732 stretches got a CIK.
- 33 stretches are priced under a later ticker (the renames).

**Lesson:** the membership file listed Michael Kors twice (KORS and CPRI) in 2016–2018. Collapsing the
monthly list to one row per company fixed that.

---

## Step 3: Download prices (`3_download_prices.py`)

**Why:** this is the PDF's "price pipeline, store locally" step.

**Small steps:**
1. Read the list of unique Yahoo symbols from `identity_map.csv`. A company is downloaded once, under
   its latest symbol.
2. Skip symbols that already have a parquet file. This makes the script **resumable**.
3. For each symbol, call `yf.Ticker(sym).history(start, end, auto_adjust=False, actions=True)`. That
   returns:
   - `Open, High, Low, Close, Volume`, where Close is already split-adjusted by Yahoo but **not**
     dividend-adjusted
   - `Adj Close`, which is adjusted for splits **and** dividends
   - `Dividends` and `Stock Splits`, the events themselves
4. Handle Yahoo's limits:
   - If Yahoo says "Too Many Requests", wait twice as long each time (up to 2 minutes), then retry.
   - If Yahoo returns nothing, try once more after 5 seconds, then record the symbol as "no data".
   - Wait 1–1.5 seconds between symbols.
5. Strip the timezone from the dates and save `yahoo_prices/<SYMBOL>.parquet`.
6. Log every attempt in `_download_log.csv`.
7. For companies that have left the index, also save **Yahoo's current company name**
   (`_yahoo_names.csv`). Step 4 uses this to spot tickers that now belong to someone else.

**Output:** about 690 parquet files, the log, and the names file.

**Check:** the log shows which symbols failed. These are mostly acquired or bankrupt companies that Yahoo
has deleted.

---

## Step 4: Check each price series is the right company (`4_verify_identity.py`)

**Why:** Yahoo hands old tickers to new companies. Downloading "SE" today gives Sea Ltd, not Spectra
Energy, and using that series would be silently wrong.

**Small steps:**
1. Build the trading calendar from AAPL's dates, since AAPL traded every day.
2. For each membership stretch, count the trading days it was a member and how many of those Yahoo has a
   Close for.
3. Give each stretch a status, checking in this order:
   - **NO_DATA:** Yahoo returned nothing.
   - **WRONG_COMPANY:** Yahoo's data *starts after* the stretch ended, so the ticker belongs to a newer
     company.
   - **SHARED_SYMBOL:** two companies in the index map to the same symbol, and only the later one owns
     it now.
   - **NAME_MISMATCH:** Yahoo's company name doesn't resemble the index's name. The two names are
     compared by shared words after dropping "Inc", "Corp" and similar, or by a string-similarity score
     of at least 0.6.
   - **PARTIAL:** Yahoo has prices on fewer than 95% of the member days.
   - **OK:** none of the above.
4. Look up every suspicious row by hand and write the answer into `identity_overrides.csv`. Then re-run
   steps 2 and 4.

**Output:** `identity_review.csv`.

**Check:** the headline numbers are:
- **91.6% of member-days have prices**
- 586 of 693 assets are usable

---

## Step 5: Build the corporate-action tables (`5_corporate_actions.py`)

**Why:** this covers the PDF's spinoff, M&A and reused-ticker rules. The backtest needs to know *when*
to stop a pair and *at what price*.

**Small steps:**
1. **Ticker changes:** inside one asset, a stretch that ends while the next one starts within 10 days
   with a new ticker is a rename. These go in `ticker_changes.csv`.
2. **Exits:** every stretch that ends inside the window and is *not* a rename. For each exit:
   - Skip "fake" exits where another stretch of the same company still covers that day (KORS/CPRI).
   - Find the matching row in Wikipedia's changes table (within 10 days) to get a reason and the
     replacement company.
   - **Final price:** the last Yahoo Close before the exit date. Yahoo's Close is adjusted for every
     *later* split, so multiply it back by those split ratios to get the **price that actually traded**
     (`final_close`). The full split history comes from `yf.Ticker(sym).splits` and is cached in
     `yahoo_prices/_splits/`. The adjusted version is kept as `final_close_yahoo`.
   - **Exit type:** if `hand_checked/exit_reviews.csv` has a row, use it. Otherwise, guess from keywords
     in Wikipedia's text ("acqui", "merg" → acquired; "bankrupt" → bankrupt…).
3. **Spinoffs:**
   - The trusted list is `hand_checked/spinoffs_manual.csv`, with 85 events built by web search from OCC
     memos and company releases. Each row has the date, parent, child and share ratio.
   - Wikipedia's text is only a cross-check. The script prints any spinoff Wikipedia mentions that has
     no checked event within 10 days.
   - Each parent and child ticker is matched to an asset.
4. **Reused tickers:** a ticker with more than one CIK in the index, plus symbols that Step 4 found now
   belong to another company.

**Output:** `exits.csv`, `spinoffs.csv`, `ticker_changes.csv` and `reused_tickers.csv`.

**Lesson (found in verification):** Wikipedia's changes table describes the *whole* change, so the reason
text is often about the company being **added**. That mislabelled 26 exits, which is why
`exit_reviews.csv` exists.

---

## Step 6: Check splits and flag anomalies (`6_check_prices.py`)

**Why:** this covers the PDF's split check, its anomaly scan, and "web-search validation".

**Small steps:**
1. For each usable price series (window only), compute daily returns of `Close` and `Adj Close`.
2. **Split checks:**
   - `split_not_adjusted`: Close jumps by about the split ratio on a split day.
   - `split_day_move`: a split is recorded, yet Close still moves more than 15% that day.
   - `odd_split_ratio`: Yahoo recorded a ratio like 1.281. That usually means a spinoff was booked as
     a "split".
   - `split_like_move`: a move over 40% that matches a common split ratio with no split recorded.
   - `adj_factor_jump`: `Adj Close / Close` changes by more than 1% on a day with no dividend or split.
3. **Anomaly scan:**
   - `big_move`: Adj Close moves more than ±40% in a day.
   - `volume_gap`: 10+ trading days in a row with zero or missing volume.
   - `price_gap`: 20+ trading days of missing rows, then trading starts again.
   - `stale_price`: the same Close 5+ days in a row while volume is reported.
4. **Index-level checks:** `ticker_reused` (one ticker, several CIKs) and `re_entry` (a company left and
   later rejoined).
5. Each flag records whether it happened **while the company was in the index**. Only those matter.
6. **Web-search validation.** For each in-index flag, search "what happened to XYZ on date", then write
   a verdict, explanation, action and source into `hand_checked/flag_reviews.csv`:
   - `real`: a genuine market move, so keep the data
   - `artifact`: a data problem
   - `corporate_action`: handled by the event tables
   - `info`: nothing to do

   Flags that land within 3 days of a checked spinoff are explained automatically.
7. Merge the verdicts into `flags_reviewed.csv`. The script prints any in-index flag still without a
   verdict. The goal is **0**.

**Output:** `flags.csv` and `flags_reviewed.csv`.

**Check:** "in-index flags still unreviewed: 0".

---

## Step 7: Assign GICS sectors as of each month (`7_gics.py`)

**Why:** Phase 1 only pairs stocks in the same sector or industry group. Using *today's* sectors would
leak future information, because Google and Meta moved sectors in 2018.

**Small steps:**
1. **Build a lookup from name to code** using the GICS page's table:
   - each sub-industry name gets its 8-digit code
   - each industry name gets 6 digits, each industry group 4 digits, and each sector 2 digits

   Old names that GICS has since retired come from `hand_checked/gics_retired_names.csv`.
2. **Match every snapshot row (month, ticker) to an asset:**
   - first by ticker, preferring the stretch that really contains that month
   - otherwise by CIK, for cases where Wikipedia used an older ticker such as PCLN for BKNG
   - share-class ties are skipped
3. Convert the sub-industry name to a code, then keep only `gics2` (the first 2 digits) and `gics4` (the
   first 4). The PDF says not to go deeper than 4 digits.
4. **Per asset:** record its latest code, whether it changed while in the index, and its full history.

**Output:**
- `gics_monthly.csv`, used to look up the code as of a date
- `gics_assets.csv`, one row per asset

**Check:** all 693 assets have a GICS4 code, and 81 changed group while in the index.

---

## Step 8: Build the final panel and the coverage analysis (`8_coverage.py`)

**Why:** Phase 1 needs one clean table instead of 690 files. The PDF also asks for a missing-data
heatmap.

**Small steps:**
1. Use AAPL's dates in the window as the calendar: **2,514 trading days**.
2. **Membership mask:** a True/False table (days × 693 assets) that is True from each stretch's start
   up to, but not including, its end.
3. **Load each usable series** and line it up to the calendar.
   - Apply `hand_checked/price_corrections.csv`: divide all prices *before* the bad day by the factor.
     This fixes Yahoo's 4 broken spinoff days.
   - If two assets share one Yahoo series (`DD_1996` / `DD_2017`), give each one only its own years, so
     no fake "perfect pair" exists.
4. **Forward-fill gaps of up to 3 days**, and only *inside* a series (`ffill(limit=3,
   limit_area="inside")`). Nothing is filled after a stock's last price. Volume is never filled.
5. **Spinoff mask:** for each spinoff (not exchange offers), set True on the parent's first trading day
   on or after the ex-date. That gives 72 days.
6. Save `final_panel/`: `adj_close`, `close`, `volume`, `in_index` and `spinoff_day`.
7. **Tradability:** for each asset, count member days, priced days and the share missing.
   `tradable = priced on at least 95% of member days`.
8. **Charts:**
   - the heatmap (assets × months, coloured by the share of member days with no price)
   - members vs members-with-prices over time
   - one chart per flagged stock

**Check:** "member-days priced: 91.6%"; 585 tradable assets.

---

## Step 9: Verification against outside sources (`verification/code/`)

**Why:** the PDF's "Independent Validation Checklist": don't trust the pipeline just because it runs.

**Small steps:**
1. **Look at every stock** (`1_plot_every_stock.py`):
   - draw 586 charts, plus contact sheets of 48 charts per page to scan quickly
   - mark real splits, spinoff "splits" and flags on each chart
2. **Recompute Yahoo's numbers from scratch** (`2_check_internal.py`):
   - Prices: Low ≤ Open, Close ≤ High, and no zero or negative prices.
   - Dividends: `Adj Close / Close` must change only on ex-dividend days, by exactly
     `1 − dividend / previous close`. This held for all 17,166 dividends.
   - **Spinoff factors:** what Yahoo *should* have used is `P / (P − r × C)`.
     - P is the parent's close the day before.
     - r is child shares per parent share.
     - C is the child's first close.

     Compare this with Yahoo's number. This is how the RTX and missed spinoffs were found.
   - Final prices: undo the later splits to get the price that actually traded.
3. **Compare with a second vendor** (`3_compare_marketwatch.py`). MarketWatch history was read by hand
   for 38 windows of 20 days around risky dates. The two vendors may scale history differently, so the
   script compares the **shape** (daily returns), not the level. They matched on 33 of 38 windows, and
   all 5 mismatches were spinoff days.
4. **Check every exit and split against the source:** S&P press releases for exits, OCC memos and SEC
   filings for splits. The results are the `G_`, `H_` and `I_` tables.
5. **Fix and prove the fixes:**
   - Write `price_corrections.csv` and `exit_reviews.csv`, then re-run steps 5–8.
   - `5_check_fixes.py` confirms that each corrected day now matches MarketWatch and that **no other
     day changed**.
6. **Build one report** (`4_build_report.py`): `verification/results/verification_report.html`.

---

## The pattern behind all of it

Every step follows the same loop:

```
automatic script  ──►  flags / suspicious rows  ──►  look it up by hand (web, filings)
       ▲                                                      │
       └──────── re-run ◄──── write answer to hand_checked/*.csv
```

The code never hard-codes a judgment. Judgments live in `hand_checked/` with a source for each row, and
the raw downloads are never edited. That way you can always tell what Yahoo sent apart from what you
decided.
