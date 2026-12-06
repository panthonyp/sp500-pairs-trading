# Phase 3: tuning + finding out why it loses money

## What this phase answers

Phase 3 is a grid search: combine several candidate values for the entry threshold, exit threshold, stop-loss and look-back, backtest every combination, and pick the best by Sharpe.

Four design choices for this phase:

1. **Look-backs of 6–18 months**, not 20 / 40 / 60 days: a few weeks of history is too short to estimate a spread's normal level.
   - Look-back = how many past days of the spread are used to compute its "normal mean" and "normal volatility" for the Z-score.
2. **No in-sample / out-of-sample split.** Simply roll "1-year formation to pick pairs → 3-month trading → move everything forward 3 months", stitch the 36 trading periods from 2017-08 to 2026-07 together, and judge the whole stretch.
3. **Check how many of the selected pairs actually trade.** Too few pairs trading would explain why the equal-weight portfolio barely moves.
4. **Check data, forced exits, trading costs and turnover, and plot entries and exits**, to find where the strategy goes wrong.

## Conclusion in brief

- **With the 6–18-month grid and all Phase 1 pairs: no money.**
  - The best of 180 parameter sets has a Sharpe of only 0.05; the median is −0.20.
  - 6–18-month look-backs are no better than 20–60 days; in fact the longer the look-back, the worse.
- **The problem is not the trading rules but the pairs themselves.**
  - About half of the Phase 1 pairs are statistical "luck" (false positives), and their spreads simply do not come back.
  - After an entry, the average trade earns back only 1–11 basis points (bp), while one round trip costs 8 bp plus the borrow fee.
- **Fix: trade only pairs that pass a false discovery rate (FDR) correction.**
  - On the same grid, the median Sharpe becomes +0.34, and 58% of the 180 sets exceed 0.3.
  - Final strategy: Sharpe **0.79**, **+3.8%** a year, maximum drawdown **−11.6%**.
- **But its weaknesses must be stated honestly** (section 5 below):
  - Almost all the money was made in 2022–2026; 2017–2021 is roughly flat (Sharpe −0.08).
  - Only 3.6 pairs per period on average, 8 of the 36 periods have none, and there are only 166 trades in 9 years.
  - 0.79 is the best of many. Counting only the 180 sets at q = 0.05, pure luck picks a result this good 10% of the time;
    counting every combination we looked at (including the choice of FDR level q), pure luck picks a result this good 52% of the time.
    So the result is "promising", but statistically it cannot yet be shown not to be luck.

---

## 1. Set-up (`code/1_grid_search.py`)

**Grid: 5 × 3 × 3 × 4 = 180 sets**

| Parameter | Candidates |
|---|---|
| Look-back | 126 / 189 / 252 / 315 / 378 trading days (= 6 / 9 / 12 / 15 / 18 months) |
| Entry threshold \|Z\| | 1.5 / 2.0 / 2.5 |
| Exit threshold \|Z\| | 0.0 / 0.25 / 0.5 |
| Stop-loss \|Z\| | 3.5 / 4.0 / 4.5 / none |

**Fixed, never tuned** (carried over from Phase 2.5):
- cointegration p-value 0.05;
- costs 8 bp per round trip + borrow 0.5% a year;
- 5-day cooldown;
- decide at today's close, fill at tomorrow's close.

**Both pair sets are run:**

| | What it is | Per period on average |
|---|---|---|
| A all pairs | every pair selected in Phase 1 (p < 0.05 in both directions) | 161 pairs |
| B FDR pairs | from A, only those that pass a Benjamini-Hochberg false discovery rate correction (q = 0.05) | 3.6 pairs (0 in 8 periods) |

**What the FDR correction is, and why:**
- An industry group tests hundreds of pairs at once; looking only at p < 0.05, some random pairs always pass "by chance".
- Phase 1 check A already found that the pass rate on real data is 3.0%, while 1.5% of pairs of completely unrelated random stocks also pass. So about half of A is false.
- The Benjamini-Hochberg method looks at the p-values of all candidates in a group together and keeps the share of false pairs among those that pass at or below q = 5%.
- This is **not** tuning the p-value cutoff (which the spec forbids). q = 0.05 is the conventional level in statistics and, like the p-value cutoff, is fixed and never tuned.
- It uses formation-period test results only (`phase1/results/all_tests.parquet`) and never looks at trading-period data.

**Two changes to the shared engine so that long look-backs work** (`shared/engine.py`, `shared/stats.py`):
1. The data start only in 2016-08, so the earliest windows lack 18 months of history. The rule now: the Z-score uses at least one full year (the formation period), and more history when available, up to the look-back length.
2. New function `fdr_within_groups()`.
- The Phase 2 / 2.5 results were checked trade by trade and are **identical** to before (with a 60-day look-back neither change has any effect).

## 2. Grid results (`results/grid_all_pairs.csv`, `results/grid_fdr.csv`)

![Sharpe of the 36 parameter sets at each look-back](figures/grid_by_lookback.png)

| Look-back | A all pairs: median Sharpe | B FDR pairs: median Sharpe | B: 2017–21 / 2022–26 |
|---|---|---|---|
| 6 months | −0.11 | **0.47** | −0.13 / 0.91 |
| 9 months | −0.17 | 0.39 | −0.20 / 0.82 |
| 12 months | −0.23 | 0.42 | −0.23 / 0.81 |
| 15 months | −0.27 | −0.07 | −0.65 / 0.58 |
| 18 months | −0.25 | −0.20 | −0.80 / 0.34 |
| **All 180 sets** | **−0.20** (best 0.05) | **0.34** (best 0.79) | |

![Sharpe by look-back and entry threshold](figures/heatmap.png)

**How to read it:**
1. **Every cell for A (all pairs) is red**: however it is tuned, it does not make money. So the problem is not the parameters.
2. **For B (FDR pairs), a large area (6–12 months, entry 1.5–2.5) is blue (profitable)**, not just one lucky cell.
3. **15–18 months is worse for both.** Why (`results/diag_lookback_distortion.csv`):
   - A look-back longer than 1 year reaches back before the formation period.
   - α and β were fitted only on the formation period; before it, the spread is 1.6 times as volatile and its mean is 2.5 standard deviations off.
   - As a result the Z-score's mean and standard deviation are distorted: the share of days with |Z| ≥ 2 falls from 31% at 12 months to 17% at 18 months.
4. The exit threshold (0 / 0.25 / 0.5) makes almost no difference. The stop-loss also makes almost no difference for B, and hurts A (the tighter the stop, the worse).

**Final parameters** (the set with the highest full-period Sharpe among B's 180, `results/chosen.csv`):

```python
Rules(lookback=126, entry=2.0, exit=0.25, stop=None, cooldown=5, cost_bps=4.0, borrow_annual=0.005)
# pairs: Phase 1 pairs that pass the FDR correction (q = 0.05, within each window and each GICS4 industry group)
```

That is: 6-month look-back; open at |Z| ≥ 2; close once |Z| is back within 0.25; no stop-loss.

## 3. Final strategy performance (`results/daily_returns.csv`, `results/yearly.csv`)

![Equity of the 36 trading periods stitched together](figures/equity.png)

| | Phase 3 final (FDR pairs) | Same rules, all pairs | Phase 2.5 rules |
|---|---|---|---|
| Sharpe (2017-08 to 2026-07) | **0.79** | −0.12 | −0.14 |
| Annual return | **+3.8%** | −0.3% | −0.3% |
| Annual volatility | 4.8% | 2.1% | 2.0% |
| Max drawdown | −11.6% | −6.2% | −7.4% |
| Trades | 166 | 6,623 | 8,546 |
| Win rate | 67% | 58% | 60% |
| Average per trade (after costs) | **+33 bp** | −10 bp | −8 bp |

![Return by year](figures/yearly.png)

## 4. Diagnostics (`code/2_diagnostics.py`)

### 4.1 How many of the selected pairs actually trade?

![Pairs selected per period, pairs traded, average number open at once](figures/pair_usage.png)

| | All pairs | FDR pairs |
|---|---|---|
| Selected per period | 161 pairs | 3.6 pairs |
| Traded at least once | 91% | 94% |
| Open at once on an average day | 82 pairs | 1.9 pairs |
| Average gross leverage (long + short notional / capital) | 0.51 | 0.39 |
| Trading periods with no trades at all | 0 | 9 (of 36) |

**Answer:**
- With all pairs, "too few pairs trading" is **not** the problem: nine in ten pairs trade, with about 82 open on a typical day.
- That portfolio barely moves (about 2% annual volatility) because each pair gets only about 1/160 of the capital, and good and bad pairs cancel out.
- The root cause is a lack of edge, not too few pairs.
- The FDR version, in contrast, really does have "few pairs": only 1.9 open on an average day, so single trades move the result a lot (see section 5).

### 4.2 Data checks (`results/diag_data_validation.csv`, `results/diag_big_moves.csv`)

| Check | All pairs | FDR pairs |
|---|---|---|
| Every trade's P&L recomputed independently from raw prices and compared with the engine | 6,623 trades, zero difference | 166 trades, zero difference |
| Missing prices while a position is open | 0 times | 0 times |
| Price identical to the previous day while open | 0.42% of days | 0.68% of days |
| Price unchanged 3+ days in a row (halt / bad data) | 0 times | 0 times |

- There are 106 single-day moves above 20% while a position is open, each listed in `diag_big_moves.csv`.
- Only 4 are in the FDR strategy, all real events:
  - 2020-11-09, Pfizer announces its vaccine works: AXP and EXPE jump.
  - 2021-10-27, ENPH earnings.
  - 2024-02-02, META earnings.
- Larger moves (±40% and more) were already checked one by one by hand in Phase 0.

### 4.3 Forced exits (`results/diag_forced_exits.csv`)

- Spinoffs, index removals, delistings: all 35 trades (2 in the FDR version) closed at the close of the day **before** the event ✓.
- Every end-of-period exit happens on the last day of the trading period ✓.
- A variant that does not close at the end of the period and lets trades keep running (3–12 months longer) was tried:
  - Sharpe goes from about −0.1 to between −0.2 and −0.6: **worse**.
  - Why: a spread that has not reverted after 3 months usually keeps diverging. So the forced exit at period end is acting as a stop-loss, not throwing money away.

### 4.4 Costs and turnover (`results/diag_costs_turnover.csv`)

![Where the money goes](figures/costs.png)

| % of capital per year | All pairs | FDR pairs |
|---|---|---|
| Profit before costs | +0.24% | +4.29% |
| Trading costs | −0.37% | −0.35% |
| Borrow fees | −0.10% | −0.10% |
| **After costs** | **−0.26%** | **+3.83%** |
| Costs as a share of profit before costs | 208% | 11% |
| Turnover (traded value per year / capital) | 9.3x | 8.8x |

- All pairs: only 0.24% a year before costs, and costs are twice that. Costs are not the root cause; the edge is just too small to cover them.
- FDR pairs: far more profit before costs, and costs eat only a tenth of it.

### 4.5 How trades end (`results/diag_exit_reasons.csv`)

![Exit reasons](figures/exit_reasons.png)

| | All pairs | FDR pairs |
|---|---|---|
| Spread reverted, signal exit | 46% of trades, average +3.1% | 54%, average +2.9% |
| Forced out after 3 months | 53%, average −2.9% | 45%, average −2.6% |

- All pairs: more than half of the trades never revert within 3 months, and the losses exactly eat the gains.
- FDR pairs: a higher share reverts, so the whole makes money.

### 4.6 Entry and exit plots

![Actual trades for three pairs](figures/entry_exit_examples.png)

- Three examples: one trade that reverts smoothly (CHRW / LUV), one forced out at period end (D / PPL), and one pair traded twice in a single period (UDR / MAA).
- ▲▼ mark the signal day, filled at the next day's close; dots are exits (green = reverted, orange = period end).

![Average profit after entry](figures/after_entry.png)

**This plot shows the problem most directly:**
- Each trade is followed on day 1, 2, …, 42 after entry, and the average profit (before costs) is computed.
- All pairs: after an entry the average trade earns back only 1–11 bp, most of the time close to the cost of one round trip (8 bp). In other words, the signal has almost no predictive power.
- FDR pairs: +72 bp on average by day 10, +134 bp by day 28, then it starts to fall back. The spreads really do come back.

## 5. Honest weaknesses (to state up front when presenting)

1. **Almost all the return comes from 2022–2026.**
   - 2017–2021: Sharpe −0.08; 2022–2026: 1.38.
   - By year, 2019 is −7.9% and 2021 is −3.2%.
2. **Few pairs, concentrated results.**
   - 3.6 pairs per period on average, 8 periods with no pairs, only 166 trades in 9 years.
   - The 5 most profitable trades contribute about 51% of the profit, the top 10 about 79% (`results/trades.csv`).
3. **Sensitive to the FDR level** (`results/fdr_level_sensitivity.csv`):

   | q | 0.01 | 0.025 | **0.05** | 0.10 | 0.20 | 0.30 | no correction |
   |---|---|---|---|---|---|---|---|
   | Pairs per period | 1.1 | 2.3 | 3.6 | 7.4 | 15.2 | 25.6 | 161 |
   | Sharpe | 0.17 | 0.43 | **0.79** | 0.26 | 0.11 | 0.20 | −0.12 |

   - Every level beats "no correction", so the direction is stable.
   - But 0.05 is exactly the peak, not a plateau. We use 0.05 because it is the conventional level, not because it is the best.
4. **"The best of many" is optimistic** (`results/luck_test.csv`, `figures/luck_test.png`):
   - Method: assume every combination has a true Sharpe of 0 (subtract the mean from each set's returns on days with a position), resample the returns in 63-day blocks 2,000 times, and see how high "the best set" gets from luck alone.
   - Counting only the 180 sets at q = 0.05: luck typically picks 0.41, and reaches or beats our 0.79 in **10%** of cases.
   - But q = 0.05 was also fixed after seeing results. Counting every combination we looked at (all pairs + 6 FDR levels, 1,260 sets): luck typically picks 0.81 and reaches or beats 0.79 in **52%** of cases.
   - So: **0.79 cannot be told apart from pure luck statistically.** That the FDR correction clearly improves results, in a consistent direction (every q beats no correction), is fairly credible; the exact 0.79 is not.
   - More robust numbers are the median of the FDR grid, **0.34**, and the median of the 72 sets around the final parameters, **0.46** (worst 0.17). Note that 6 months is already the shortest look-back in the grid, so "around" covers only 6 and 9 months and is one-sided.
5. **Sensitive to how capital is allocated** (found in Phase 4):
   - With the same signals, using a fixed 25% of capital per trade (instead of "split each period's capital across its few pairs") gives a Sharpe of only 0.30.
   - Why: the periods with few pairs earn more, and an equal split gives each pair more money in those periods.

## Files

```
phase3/
├── code/1_grid_search.py        grid search (2 pair sets x 180 sets + other FDR levels for the luck test), parameter choice, luck test   about 4 minutes
├── code/2_diagnostics.py        diagnostics: pair usage, data, forced exits, costs and turnover, exit reasons, entry/exit plots
├── results/
│   ├── grid_all_pairs.csv, grid_fdr.csv        all results, 180 sets x 2 pair sets
│   ├── chosen.csv, chosen.json                 ★ final parameters and performance (Phase 4 reads chosen.json)
│   ├── pairs_fdr.csv, fdr_counts.csv           FDR pairs; number of pairs in each set per window
│   ├── daily_returns.csv, trades.csv, periods.csv, yearly.csv   final strategy details
│   ├── luck_test.csv, fdr_level_sensitivity.csv, grid_fdr_all_levels.csv (grids at 6 FDR levels)
│   └── diag_*.csv                              results of the section 4 checks
└── figures/  grid_by_lookback, heatmap, equity, yearly, luck_test,
              pair_usage, costs, exit_reasons, entry_exit_examples, after_entry
```

To run (from the repository root):

```bash
venv/bin/python phase3/code/1_grid_search.py
venv/bin/python phase3/code/2_diagnostics.py
```

**Next**: Phase 4 uses these signals to test different ways of allocating capital.

## Notes on the calculation

- Within each trading period, daily returns are measured against the capital at the start of that period, then compounded day by day. This makes the 9-year total return slightly high (39.6% for the final strategy vs 38.8% compounding period by period); the effect on Sharpe is under 0.01. This is how the shared engine has worked since Phase 2, and it was left unchanged so that the Phase 2 / 2.5 results stay the same.
- An independent reviewer (a separate AI agent) checked the code of this phase and Phase 4: changing future prices does not affect any past decision; every trade's Z-score, entry and exit times, and the FDR pairs can be recomputed independently; the final Sharpe of 0.791 reproduces exactly. No look-ahead bias was found.
