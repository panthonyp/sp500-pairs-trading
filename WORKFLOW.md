# Pairs trading: the full workflow (Phases 0–4)

This document is the map of the whole project: what each phase does, why, where the code is, how to run it, and what came out.
The details of each phase are in the `README.md` of its folder (links in the table below).

Universe: **S&P 500 constituents, August 2016 – July 2026**, daily closes, using the stocks that were actually in the index at the time (point-in-time).

---

## 1. Pairs trading in one paragraph

Find two stocks whose prices are "tied together" (for example, two companies in the same industry). Normally the gap between their prices (the spread) moves back and forth within a range.
When the spread moves too far (say, 2 standard deviations above normal), **sell the expensive one and buy the cheap one**, then close the position when the spread returns to normal.
The profit comes from the spread reverting, and has little to do with whether the market goes up or down (market neutral).

The risk: if the relationship between the two companies has actually changed, the spread may **never come back**.

---

## 2. Phases at a glance

| Phase | Goal | What we did | Folder / doc | Status |
|---|---|---|---|---|
| **0** Data cleaning + EDA | survivorship-bias-free universe; yfinance prices stored locally; splits, spinoffs, mergers, reused tickers; anomaly detection + online verification; missing-data heatmap; historical GICS | clean data set of 693 stocks x 2,514 days, externally verified | [`phase0/`](phase0/README.md) | done |
| **1** Pair selection + cointegration | group by GICS; Engle-Granger (OLS + ADF); hedge ratio, spread, rolling Z-score | 36 rolling windows, 194,020 tests, about 161 pairs per window | [`phase1/`](phase1/README.md) | done |
| **2** Backtest + walk-forward | vectorised single-pair backtest (open at ±2, close at 0, basic costs); 1-year formation / 3-month trading, rolled forward | single-pair backtest + hand check; full-sample walk-forward | [`phase2/`](phase2/README.md) | done |
| **2.5** Execution realism | four-fill costs (7–8 bp per round trip) + borrow fee; OU half-life 2–45 days; open ±2.0 / close ±0.5 + 5-day cooldown | added one at a time, compared step by step | [`phase2_5/`](phase2_5/README.md) | done |
| **3** Tuning + diagnostics | grid search over entry / exit / stop / look-back; **look-backs of 6–18 months; judged on the whole 2017–2026 period**; checks on pair usage, data, forced exits, costs and turnover, entry/exit plots | 180 parameter sets x 2 pair sets (all pairs / FDR-corrected pairs); full diagnostics; luck test | [`phase3/`](phase3/README.md) | done |
| **4** Capital allocation + leverage | cross-sectional ranking; 200% gross leverage; inverse-volatility and other sizing methods; reject correlation > 0.7 | 9 allocation methods compared: fixed size, inverse volatility, signal strength, evidence tiers, half-Kelly, volatility target, correlation limit; robustness checks | [`phase4/`](phase4/README.md) | done |

---

## 3. How the data and code connect

```
Phase 0  phase0/data/final_panel/          prices (adjusted), index membership, spinoff dates
         phase0/data/universe/              GICS industry (as of each date), company identifier CIK
            │
            ▼
Phase 1  phase1/results/pairs_selected.csv  pairs selected in each window + alpha, beta, p-value, half-life
         phase1/results/all_tests.parquet   test results for every candidate pair in every window (used by the Phase 3 FDR correction)
            │
            ▼
shared/engine.py  ← backtest engine (used by Phases 2-4): daily entry/exit decisions, P&L, costs, forced exits
            │
            ├── Phase 2    basic rules
            ├── Phase 2.5  + realistic costs + half-life + dead band + cooldown
            ├── Phase 3    grid search over 6–18-month look-backs; trade only FDR-corrected pairs   → final trading rules
            └── Phase 4    same signals, 9 ways of deciding "how much money per trade"            → final portfolio
```

### Shared code `shared/`

| File | Content |
|---|---|
| `shared/data.py` | loads Phase 0 data; rolling windows (252-day formation, 63-day trading); universe filters; GICS lookup by date (no peeking ahead) |
| `shared/stats.py` | two-way Engle-Granger test, OLS, OU half-life, look-ahead-free rolling Z-score, FDR (Benjamini-Hochberg) correction |
| `shared/engine.py` | backtest engine `simulate()`, `walk_forward()`, metrics `metrics()`, `yearly()` |
| `shared/plot.py` | plot colours; axis ticks always as plain numbers, never scientific notation |

### How to run everything from scratch (from the repository root)

The 8 steps of Phase 0 are in [`phase0/README.md`](phase0/README.md). Then:

```bash
venv/bin/python phase1/code/1_select_pairs.py          # about 7 minutes (10 cores in parallel)
venv/bin/python phase1/code/2_checks.py                # about 2 minutes
venv/bin/python phase2/code/1_single_pair.py
venv/bin/python phase2/code/2_walk_forward.py
venv/bin/python phase2_5/code/1_execution_realism.py
venv/bin/python phase3/code/1_grid_search.py           # about 4 minutes
venv/bin/python phase3/code/2_diagnostics.py
venv/bin/python phase4/code/1_allocation.py
```

Every script starts with a description of what it does; results go to the phase's `results/` (tables) and `figures/` (plots).

---

## 4. Rules followed throughout (validation checklist)

1. **No peeking at the future (no look-ahead bias)**
   - The rolling Z-score's mean and standard deviation use data only up to yesterday: `.rolling(L).mean().shift(1)`.
   - Decisions are made at today's close and filled at **tomorrow's close**.
   - The universe and GICS industries use the information available at the time.
   - Pair selection (including the FDR correction) uses formation-period data only; sizing uses only formation statistics, the day's Z, and trades already closed.
   - Tests: changing future prices must leave past Z values completely unchanged; random walks must not make money.
2. **Fixed numbers, never tuned:**
   - cointegration p-value 0.05; FDR level q = 0.05.
   - costs 8 bp per round trip, borrow fee 0.5% a year.
   - 5-day cooldown; 1-day execution lag.
3. **Read the full output, not just True/False:**
   - `coint()` statistics, critical values and lag orders are all printed.
   - AIC and BIC lag selection were compared.
4. **Hedge ratios plotted over time** to see whether relationships are stable (Phase 1).
5. **Trades checked by hand:**
   - The first 3 trades of Phase 2 were recomputed from entry and exit prices and match the engine exactly.
   - In Phase 3, every trade (6,623 + 166) was recomputed independently from raw prices, with zero difference.
6. **Corporate events:**
   - On a spinoff, index removal or delisting, the pair is force-closed at the previous day's close and not traded again that period.
   - The hedge ratio is re-estimated in the next formation period.

---

## 5. Results (2017-08 to 2026-07, 36 trading periods stitched together, after costs)

| Version | Annual return | Annual volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| Phase 2 basic (2 bp costs) | −0.07% | 2.2% | −0.02 | −7.5% |
| Phase 2.5 final rules (8 bp + borrow + dead band + cooldown) | −0.29% | 2.0% | −0.14 | −7.4% |
| Phase 3 grid (6–18-month look-backs), all pairs: best / median of 180 sets | | | 0.05 / −0.20 | |
| Phase 3 grid, FDR pairs: median of 180 sets | | | 0.34 | |
| **Phase 3 final** (FDR pairs, 6-month look-back, open 2.0 / close 0.25) | **+3.8%** | 4.8% | **0.79** | −11.6% |
| **Phase 4 final** (same signals, equal capital split + correlation limit, positions × 1.8, market-value leverage ≤ 200%) | **+6.6%** | 7.4% | **0.91** | −13.2% |

### Conclusions

1. **Using all the pairs Phase 1 selects, the standard method does not make money, however the parameters are tuned.**
   - With 6–18-month look-backs, the best of 180 parameter sets has a Sharpe of only 0.05.
   - After an entry the spread pays back only 1–11 bp per trade on average, while one round trip costs 8 bp plus the borrow fee (Phase 3, section 4.6).
   - So the problem is not the trading rules but the pairs themselves.
2. **Why: about half of the pairs Phase 1 selects are statistical luck.**
   - 1.5% of pairs of completely unrelated random stocks pass our test; the pass rate on real data is only 3.0%.
   - The spreads of these false pairs do not come back: more than half of their trades never revert within 3 months and lose −2.9% on average when forced out.
3. **Fix: trade only pairs that pass a false discovery rate (FDR) correction** (3.6 pairs per period on average).
   - On the same grid, the median Sharpe goes from −0.20 to +0.34.
   - The final trading rules reach Sharpe 0.79; Phase 4, adding a correlation limit and scaling positions by 1.8, reaches 0.91 (+6.6% a year).
4. **Weaknesses that must be stated alongside** (details in Phase 3 section 5 and Phase 4 section 5):
   - Almost all the profit comes from 2022–2026; 2017–2021 is roughly flat (Sharpe 0.08 for the final Phase 4 version in the first half).
   - Few pairs (only 1.9 open on an average day), about 150 trades in 9 years, and the 10 most profitable trades contribute about 80% of the profit.
   - 0.79 is the best of many. Counting only the 180 sets at q = 0.05, pure luck picks a result this good 10% of the time; counting every combination looked at (including the choice of FDR level, 1,260 sets), 52% of the time. So the exact number cannot be told apart from luck; the direction, "the FDR correction improves results", is more credible.
   - The Phase 4 gain from the correlation limit (0.79 → 0.91) comes almost entirely from one trading period, August–October 2019.
   - Sensitive to the FDR level (q) and to the sizing method: with a fixed 25% of capital per trade it is only 0.30.

### Evidence that the code is correct

- On simulated spreads that **really do mean-revert**, the engine makes a lot of money (96% win rate, Sharpe about 30). On random walks that **do not** revert, the return is 0.
- A common look-ahead mistake (computing Z with the mean of the whole sample) "earns" a fake return with t = 27 on pure random data. Our rules do not.
- After the shared engine was extended for long look-backs, every daily return and every trade of Phases 2 and 2.5 is identical to before.
- An independent reviewer (a separate AI agent) checked the new Phase 3 and 4 code: changing future prices does not affect any past decision, the final Sharpe reproduces exactly, and no look-ahead bias was found; the issues it raised were fixed or documented in the READMEs.

---

## 6. Known limitations (that make results look better or worse)

- **Survivorship bias is not fully removed (optimistic).**
  - 107 companies that were acquired or went bankrupt have no Yahoo prices and cannot be traded.
  - In 2016–2019, about 90 stocks a month are missing (Phase 0).
- **Closing prices only, with a 1-day execution lag (conservative).** Faster (intraday) execution might keep more of the reversion profit, but at higher cost.
- **Costs are a fixed estimate.** Bid-ask spreads widening in volatile markets are not modelled.
- **Small sample.** The FDR version has only about 150–170 trades in 9 years; the standard error of a Sharpe ratio over 9 years is about 0.33, so confidence in the conclusions is limited.
- **The data start in 2016-08**, so the earliest windows cannot use a full 18-month look-back; the 2008 financial crisis is not in the data.
- **The early prices of DD_1996** could not be confirmed as DuPont or Dow (Phase 0).

## 7. What to try next

1. **Check whether the 2022–2026 performance persists**: wait for data after 2026, or test the same rules on 2010–2016 data (requires extending Phase 0), with no further tuning.
2. **Longer and better data**: CRSP (via WRDS), Norgate or EODHD, to remove survivorship bias and enlarge the sample.
3. **More robust pair selection**: require a pair to pass the FDR correction in two consecutive formation periods, or test over a longer formation period.
4. **Other markets or frequencies**: ETF pairs, or intraday data.
