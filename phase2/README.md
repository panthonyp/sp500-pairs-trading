# Phase 2: backtest and walk-forward validation

## Goal (spec)

1. **Basic vectorised backtest**:
   - Track the P&L of a **single pair** on one continuous timeline.
   - Open at |Z| ≥ 2, close when Z crosses 0, with basic trading costs.
2. **Walk-forward (rolling validation)**:
   - Markets change: two stocks cointegrated in 2015–2018 may be completely decoupled by 2019.
   - So each time, a 1-year "formation period" is used to estimate the hedge ratio and run the cointegration test, then the pair is traded in the following 3-month "trading period", and the window rolls forward.

## Backtest engine (`shared/engine.py`, used by every later phase)

| Rule | Setting |
|---|---|
| Spread | log P1 − α − β·log P2, with α and β from the formation period, fixed while trading |
| Entry | Z ≥ +2: short the spread (sell leg1, buy leg2); Z ≤ −2: long the spread |
| Exit | Z crosses 0 |
| Execution | decide at today's close, fill at **tomorrow's close** (avoids prices that could not have been traded; as in Gatev et al.) |
| Sizing | 1 unit of capital per pair: 1/(1+β) in leg1, β/(1+β) in leg2; share counts fixed after entry |
| Costs (basic) | 2 bp per 1 unit of notional traded (open + close ≈ 4 bp) |
| Forced exits | if either stock has a spinoff, leaves the index, or stops trading (delisted / acquired) tomorrow, close at today's close and stop trading the pair this period; everything closes on the last day of the trading period |
| Portfolio | each period splits capital equally across all selected pairs ("committed capital"; a share that is not in a trade sits idle) |

## Step 1: a single pair (`code/1_single_pair.py`)

- **Which pair**: the one with the smallest p-value in the first formation period (2016-08 to 2017-07), HSIC / A (Henry Schein / Agilent). Its α and β from that year are used, and it is **traded all the way to 2026**.
- **Results** (`results/single_pair_metrics.csv`, figure `figures/single_pair.png`):
  - Pure vectorised version: +1.3% a year over 9 years, but a −35% maximum drawdown. Parameters from 2016 cannot hold a pair's relationship together for 9 years.
  - Engine version: on 2019-02-08 HSIC spun off Covetrus, so the rules force-close the pair and stop trading it. Only 5 trades, −20%.
  - This is exactly why the spec asks for walk-forward.

**Checks**:

| Check | Result |
|---|---|
| Hand check of the first 3 trades: P&L recomputed by formula from entry and exit prices | all 3 **match the engine exactly** (`results/single_pair_hand_check.csv`) |
| 500 pairs of random walks (spread does not revert), zero cost | −0.1 bp a day on average, t = −0.8: **no money made** ✓ |
| Same random walks, but Z computed with the mean / std of the whole sample (the most common look-ahead mistake) | +2.1 bp a day, t = 26.8: **money from nothing**, showing how dangerous peeking at the future is |
| 200 simulated pairs that really revert (half-life about 4 days) | 96% win rate, Sharpe about 30: the engine's buy/sell directions are right ✓ |

## Step 2: walk-forward (`code/2_walk_forward.py`)

36 trading periods, each trading the pairs selected in Phase 1, 161 pairs per period on average.

| Metric | Value |
|---|---|
| Annual return | −0.07% |
| Annual volatility | 2.2% |
| Sharpe | −0.02 |
| Max drawdown | −7.5% |
| Trades | 8,100 |
| Win rate | 60% |
| Average holding | 25 trading days |
| Average per trade | −4.7 bp |
| Identical result on a re-run | yes |

**By year** (`results/yearly.csv`):

| 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|
| −1.2% | +1.3% | −2.2% | +0.9% | −0.7% | +2.5% | −0.1% | +0.7% | +0.3% | −1.9% |

**Why does a 60% win rate still not make money? By exit reason** (`results/trades.csv`):

| Exit reason | Trades | Average per trade |
|---|---|---|
| Signal (Z back to 0, the spread reverted) | 4,535 | **+2.1%** |
| End of trading period (no reversion in 3 months) | 3,532 | **−2.8%** |
| Removed from the index | 15 | −4.3% |
| Spinoff | 18 | −2.4% |

Trades that revert make money, but 44% of trades never revert within 3 months, and these "broken" pairs eat all the profit.
Every forced exit is recorded in the `reason` column of `trades.csv` (as the spec requires).

## Files

```
phase2/
├── code/1_single_pair.py     single-pair vectorised backtest + 4 checks
├── code/2_walk_forward.py    basic walk-forward
├── results/                  daily_returns, trades, periods, metrics, yearly, forced_exits, single_pair_*
└── figures/                  single_pair.png, equity_curve.png
```

**Next**: Phase 2.5 makes costs realistic and adds rules that cut wasted trades.
