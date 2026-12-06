# Phase 1: pair selection and cointegration tests

## Goal (spec)

- **Narrow the search with GICS**: 500 stocks give more than 124,000 possible pairs, and testing them all statistically produces a flood of false pairs that "pass by chance".
  So pairs are formed only within the same GICS group.
- **Engle-Granger method**:
  1. Regress one stock's price on the other's with OLS.
  2. Run an ADF test on the regression residual (the spread) to see whether it is stationary and reverts to its mean.
- **Compute the hedge ratio, spread and rolling Z-score** used to generate trading signals.

## How it was done

**Rolling windows** (`shared/data.py`)
- A 252-trading-day (1-year) formation period, used to select pairs and estimate parameters.
- Followed by a 63-trading-day (3-month) trading period.
- The window moves forward 3 months at a time, 36 windows in all. The first trading period starts in 2017-08 and the last ends in 2026-07.

**Each window** (`code/1_select_pairs.py`)
1. **Universe** (point-in-time):
   - in the S&P 500 on the last formation day;
   - priced on ≥95% of formation days;
   - no spinoff during formation;
   - 416–489 stocks per window as a result.
2. **Group by GICS4 (industry group)** using the classification on the last formation day, with no look-ahead. Pairs are formed only within a group: about 5,400 candidates per window.
3. **Drop share classes of the same company** (same SEC CIK), e.g. GOOG/GOOGL, NWS/NWSA.
4. **Two-way Engle-Granger test**:
   - `statsmodels.tsa.stattools.coint(y, x, trend="c", autolag="aic")`. It uses MacKinnon critical values, which are stricter than plain ADF p-values and right for regression residuals.
   - Engle-Granger is not symmetric, so both A on B and B on A are tested.
5. **Pass rule (fixed, never tuned)**: p < 0.05 in both directions and hedge ratio β > 0.
6. **Parameters recorded**:
   - α and β from the direction with the smaller p-value.
   - spread = log P1 − α − β·log P2.
   - half-life = the number of days for the spread to close half of a deviation.

**Rolling Z-score** (`shared/stats.py`)
- Z = (today's spread − mean of the previous 60 days) / standard deviation of the previous 60 days.
- The mean and standard deviation use `.shift(1)`, so only data up to yesterday.

## Results

| | Value |
|---|---|
| Candidate pairs tested | 194,020 (36 windows) |
| Pairs that pass | 5,802, an average of 161 per window (77–340 per window) |
| Pass rate | 3.0% (1.3%–6.2% per window, see `figures/pass_rate_by_window.png`) |
| Hedge ratio β | median 0.78 (90% between 0.36 and 1.51) |
| Half-life | median 6.8 trading days |

## Checks (`code/2_checks.py`, the spec's "independent validation checklist")

**A. How many false positives?** (`results/checks_A_false_positives.csv`)

| Simulated data | Pass in one direction | Pass in both directions (our rule) |
|---|---|---|
| 1,000 pairs of independent random walks (not cointegrated by construction) | 11.1% | **1.5%** |
| 200 truly cointegrated pairs (half-life 6.6 days) | 87.0% | 80.0% |

**This is the most important finding of Phase 1.**
- The pass rate on real data is 3.0%, only twice the 1.5% from pure luck.
- As a rough estimate, **about half of the selected pairs are luck**.
- The two-way rule is much stricter than one-way: the one-way false-positive rate is 11%.

**B. statsmodels defaults** (`results/checks_B_*.csv`)
- Printed the full `coint()` output for 5 pairs: statistic, 1%/5%/10% critical values, number of lags used.
- Switching the lag order from AIC to BIC, **only 62–66% of the selected pairs stay the same**.
- The result is sensitive to this setting, which is why the spec says to read the full output and not just True/False.

**C. Are hedge ratios stable?** (`figures/hedge_ratio_stability.png`)
- 20 random pairs, with β re-estimated on a rolling 252 days.
- Over the full 10 years β varies a lot, and every one of the 20 pairs goes negative at some point.
- Relationships hold only in the short term, so pairs must be reselected and re-estimated every 3 months (walk-forward).

**D. Look-ahead bias**
- Changing prices after day 200 leaves every Z-score before day 200 unchanged ✓.

**E. Example plots** (`figures/example_pairs.png`)
- Prices, spread (±2 standard deviations) and Z-score for 4 pairs.
- The March 2020 crash makes many pairs "look" cointegrated.
- AIZ/L breaks away right at the start of its trading period and never comes back.

**F. Pass rate by industry** (`results/pass_rate_by_gics4.csv`)
- Highest: Utilities (5510) and Banks (4010), about 5%.
- Lowest: Food, Beverage & Tobacco (3020), Household & Personal Products (3030), Automobiles (2510), about 1%.

## Files

```
phase1/
├── code/1_select_pairs.py   pair selection (about 7 minutes, 10 cores in parallel)
├── code/2_checks.py         checks A–F above
├── results/pairs_selected.csv   ★ pairs that pass in each window: k, leg1, leg2, alpha, beta, p-value, half_life ...
├── results/all_tests.parquet    all 194,020 test results
├── results/windows.csv          per window: dates, stocks, candidates, passes
└── figures/                     pass rates, example pairs, hedge-ratio stability
```

**Next**: Phase 2 trades the pairs and parameters in `pairs_selected.csv` in each trading period.
