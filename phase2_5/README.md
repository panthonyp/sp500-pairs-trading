# Phase 2.5: execution realism and turnover control

## Goal (spec)

Unfiltered backtests often trade market noise so often that they produce a "quant mirage" (such as a 13,000% return).
Real-world frictions have to be added:

1. **Four-fill cost model + borrow fee**:
   - A pairs trade has twice as many fills as an ordinary trade: open = buy A, sell B; close = sell A, buy B.
   - 7–8 bp per round trip.
   - A daily borrow fee on the short leg.
2. **Ornstein-Uhlenbeck half-life filter**:
   - Half-life = the number of days for the spread to close half of a deviation.
   - Keep only pairs with 2–45 days: under 2 days is mostly noise, over 45 days ties up capital too long.
3. **Asymmetric thresholds + cooldown**:
   - Open at |Z| ≥ 2.0, close once back to |Z| ≤ 0.5 (a "dead band" that avoids trading in and out around the mean).
   - A pair cannot reopen within 5 days of closing.

## How it was done (`code/1_execution_realism.py`)

| Setting | Value | Note |
|---|---|---|
| Costs | 4 bp per 1 unit of notional traded | ≈ 8 bp per round trip (open + close) |
| Borrow fee | 0.5% a year, charged daily on the short market value | S&P 500 stocks are easy to borrow |
| Half-life | on the formation-period spread: Δs = c + λ·s(t−1), half-life = −ln2/λ | |

Costs and borrow fees are **fixed and never tuned later** (spec Phase 3).

Added one step at a time, each step running the full walk-forward (2017-08 to 2026-07):

| Version | Annual return | Sharpe | Max drawdown | Trades | Average per trade | Total costs over 9 years | Total borrow over 9 years |
|---|---|---|---|---|---|---|---|
| A Phase 2 basic (2 bp) | −0.07% | −0.02 | −7.5% | 8,100 | −4.7 bp | 2.0% | 0 |
| B + 8 bp round trip + 0.5% borrow | −0.44% | −0.19 | −7.9% | 8,100 | −11.3 bp | 4.1% | 1.3% |
| C + half-life 2–45 days | same as B | same as B | same as B | same as B | same as B | same as B | same as B |
| **D + dead band 0.5 + 5-day cooldown (final)** | **−0.29%** | **−0.14** | **−7.4%** | 8,546 | −7.5 bp | 4.3% | 1.1% |

(Costs are in portfolio-return units under "committed capital": each period's capital is split across about 161 pairs, so the numbers look small.)

## Findings

1. **Realistic costs turn "flat" into "a small loss".** The average per trade drops from −4.7 bp to −11.3 bp.
2. **The half-life filter removes no pairs at all** (`results/half_life_filter.csv`, figure `figures/half_life_hist.png`).
   - All 5,802 pairs have half-lives between 2 and 45 days, median 6.8 days.
   - Why: to pass a strict two-way cointegration test on one year (252 days) of data, a spread must revert quickly, so Phase 1 already applies this filter implicitly.
   - The rule stays in the code for future use with other data or tests.
3. **The dead band + cooldown help**: Sharpe improves from −0.19 to −0.14, and the average per trade from −11.3 to −7.5 bp.
   - Positions close earlier (exit once |Z| is back to 0.5), cutting the holding period from 25 to 19 days.
   - The number of trades actually rises slightly (8,100 → 8,546): after an earlier exit, the same pair can open again within the trading period.
   - The cooldown prevents immediate re-entries.
4. **The root problem is unchanged**:

   | Exit reason | Trades | Average per trade |
   |---|---|---|
   | Signal exit | 5,795 | +1.2% |
   | Held to period end | 2,722 | −2.8% |
   | Removed from the index | 11 | −6.2% |

## Final rules FINAL (Phases 3 and 4 keep its costs, borrow fee and cooldown)

```python
Rules(entry=2.0, exit=0.5, stop=None, lookback=60, cooldown=5, cost_bps=4.0, borrow_annual=0.005)
# pairs: those selected in Phase 1 with a half-life of 2-45 days
```

## Files

```
phase2_5/
├── code/1_execution_realism.py   A→D step-by-step comparison; defines the FINAL rules and hl_filter()
├── results/comparison.csv        the main table above
├── results/trades_D.csv, daily_returns.csv, yearly_D.csv, periods_D.csv
├── results/half_life_filter.csv
└── figures/equity_curves.png, half_life_hist.png
```
