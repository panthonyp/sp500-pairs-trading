# Phase 4: capital allocation experiments

## What this phase answers

Why this phase:
- A single market-neutral pair has low volatility and only single-digit returns.
- An institutional-grade strategy trades a book of pairs at once and manages three things: how capital is split, how much leverage, and the correlation between pairs.

**Trading signals are completely unchanged**, taken from the final Phase 3 strategy:
- FDR pairs.
- 6-month look-back, open at |Z| ≥ 2, close once back to 0.25, no stop-loss.
- Costs 8 bp per round trip + 0.5% borrow, 5-day cooldown.

Only "how much money goes into each trade" changes here.

## Conclusion in brief

- **Final version: split each period's capital equally across the selected pairs (as in Phase 3) + the spec's correlation limit, with positions scaled by 1.8 (market-value gross leverage peaks at 198%, within 200%).**
  - Sharpe **0.91**, **+6.6%** a year, volatility 7.4%, maximum drawdown **−13.2%**.
  - Sharpe is positive in both 2017–2021 and 2022–2026 (0.08 / 1.43).
- **The correlation limit lifts Sharpe from 0.79 to 0.91** and cuts the maximum drawdown from −11.6% to −7.5% (before scaling).
  - But almost all of that gain comes from one trading period (August–October 2019): without that period the two are equal (0.96 vs 0.96). See section 4.
- **Other "smarter" sizing methods are worse**, all between 0.12 and 0.37: fixed size, inverse volatility, signal strength, evidence tiers, Kelly.
  - Why: they all bet more in the periods with many pairs, and those periods (2019–2021) are exactly the ones that lost money.

## 1. Rules every method follows (`code/1_allocation.py`)

- **Gross leverage cap of 200%**: long + short notional together at most 2 times capital. The gatekeeper measures this at entry notional; once prices move, market-value leverage can be higher or lower, so the table also shows "peak market-value leverage".
- **Cross-sectional ranking (the spec's "The Oracle")**: when one day has more entry signals than remaining capacity, open in order of |Z|, largest first.
- **Only information known at the time**:
  - formation-period statistics (spread volatility, correlations, p-values);
  - Z on the entry day;
  - trades already closed.
- Implementation: at each day's close the engine passes the entry signals to a "gatekeeper" function (`gate`), which decides whether each opens and how large.

## 2. Methods tried

"Position" = the trade's long + short notional as a fraction of capital.

| Method | How money is split | Idea |
|---|---|---|
| **M0** equal share of committed capital (= Phase 3) | n pairs selected per period, 1/n each; an unused share sits idle | fixed total risk budget per period |
| **M1** fixed size | 25% per trade (at most 8 trades = 200%) | same risk per trade, however many pairs the period has |
| **M2** inverse volatility (spec) | 25% × median spread volatility of this period's pairs / this pair's spread volatility, capped to 10–50% | less money for volatile spreads, so each pair contributes similar risk |
| **M3** signal strength | 25% × \|Z\| / 2, at most 50% | bigger bets on bigger deviations |
| **M4** evidence tiers | FDR pairs (q ≤ 0.05) 25% each; weaker evidence (0.05 < q ≤ 0.20) 8% each | answers "too few pairs": more pairs to spread risk, less money on weaker evidence |
| **M5** adaptive half-Kelly | before each period, estimate mean return μ and variance σ² from trades already closed; position = 0.5 × μ / σ², capped to 0–50% | Kelly: bet in proportion to the historical edge; half is safer |
| **M6** portfolio volatility target | scale the whole M0 portfolio up / down so volatility over the past 126 days is close to 8% a year; multiplier 0.5–3, leverage within 200%; decide at today's close, adjust at tomorrow's close, adjustments pay costs | bet less when volatile, more when calm |
| **M7** M0 + correlation limit (spec) | reject a new signal if its spread returns correlate > 0.7 with any open pair (formation data, in the position's direction) | avoid several pairs that are really the same bet |
| **M8** M1 + correlation limit | same, applied to fixed sizing | does the correlation limit help under other sizing too? |

## 3. Results (2017-08 to 2026-07, after all costs, `results/comparison.csv`)

![Same signals, different ways of splitting money](figures/equity.png)

![Sharpe by method](figures/sharpe_by_method.png)

| Method | Sharpe | 2017–21 / 2022–26 | Annual return | Annual volatility | Max drawdown | Average leverage | Peak market-value leverage |
|---|---|---|---|---|---|---|---|
| M0 equal share of committed capital (Phase 3) | 0.79 | −0.08 / 1.38 | 3.8% | 4.8% | −11.6% | 0.39 | 1.14 |
| M1 fixed 25% | 0.30 | −0.35 / 1.22 | 1.4% | 5.0% | −19.5% | 0.47 | 2.10 |
| M2 inverse volatility | 0.15 | −0.69 / 1.37 | 0.6% | 4.7% | −23.2% | 0.54 | 2.10 |
| M3 signal strength | 0.12 | −0.46 / 0.99 | 0.6% | 6.7% | −29.2% | 0.59 | 2.24 |
| M4 evidence tiers | 0.14 | −0.70 / 1.31 | 0.7% | 6.2% | −23.4% | 0.86 | 2.19 |
| M5 adaptive half-Kelly | 0.18 | −0.41 / 0.79 | 0.8% | 5.0% | −18.1% | 0.29 | 2.23 |
| M6 M0 + 8% volatility target | 0.81 | −0.01 / 1.60 | 7.2% | 9.0% | −24.9% | 0.73 | 2.24 |
| **M7 M0 + correlation limit** | **0.91** | **0.08 / 1.43** | 3.7% | 4.1% | **−7.5%** | 0.35 | 1.10 |
| M8 M1 + correlation limit | 0.37 | −0.20 / 1.23 | 1.5% | 4.1% | −12.6% | 0.41 | 2.06 |
| **Final: M7 × 1.8** | **0.91** | **0.08 / 1.43** | **6.6%** | 7.4% | **−13.2%** | 0.62 | **1.98** |

(The M1–M6 gatekeepers cap leverage at 200% of entry notional; at market value it briefly exceeds 200%, peaking at 2.24x.)

## 4. Findings

1. **The correlation limit (a spec requirement) is the only thing that raises Sharpe, but the gain comes from a single episode.**
   - Over 9 years it rejects 262 times (a signal repeated on several days counts once per day), which removes about 20 actual trades (`results/gate_log_M7.csv`).
   - Example: in the August 2019 period, WU (Western Union) appears in several pairs at once (MSFT/WU, WU/ACN, WU/FIS). With one WU pair already open, the others are really the same bet and get rejected.
   - **Robustness checks** (`results/robustness_by_method.csv`, `results/robustness_stats.csv`):
     - Dropping the August–October 2019 period, M0 and M7 have the same Sharpe (0.96 vs 0.96). The entire gain comes from that period.
     - Resampling returns in 63-day blocks 2,000 times: M7 beats M0 by 0.12, with a 90% interval of −0.07 to +0.34, and in 16% of draws M7 is no better than M0.
     - So the more accurate statement is: the correlation limit **is logically sound** (it avoids doubling up on the same bet) and in this data it avoided one loss, but its effect on Sharpe is statistically uncertain.
   - Changing the threshold from 0.7 to 0.5 gives almost the same result (0.90), because the same WU trades are rejected.
2. **Why "smarter" is worse: which periods get the big bets.**
   - M0 fixes each period's total capital: in periods with few pairs each pair gets more, in periods with many pairs each gets less.
   - The other methods (M1–M5) size each trade independently of how many pairs the period has, so periods with many pairs bet more in total.
   - By period (`results/daily_returns.csv`): the 9 periods with only 1–2 pairs earn +2.9% per period on average; the 14 periods with 5–10 pairs lose −0.3% per period on average.
   - The periods with especially many pairs fall mostly between late 2019 and 2021. Around the COVID crash many stocks fell and rose together and "looked" cointegrated (Phase 1 found this too), and these pairs did not revert afterwards.
   - The explanation makes sense, but it was found after the fact on a small sample, so it should be reported as a **risk**: the Phase 3 / 4 results depend on "split each period's capital equally".
3. **Evidence tiers (M4) do not solve "too few pairs".** The weaker-evidence pairs it adds lose heavily in 2017–2021 (Sharpe −0.70).
4. **The Kelly formula (M5) sees "no edge" early in the sample and barely bets.** It makes only 75 trades and misses the profitable later years. Estimating an edge from history needs many trades, and there are too few here.
5. **The volatility target (M6) barely changes Sharpe (0.81); it only scales up returns and drawdowns.** It is not chosen, because M7 achieves a higher Sharpe with a lower drawdown.
6. **Luck in picking a method**: if none of the 9 methods were really better than M0, the "best method" picked by pure luck would typically score 0.33; luck beats our 0.91 only 6% of the time. But this test takes the Phase 3 signals as given and does not account for the luck in Phase 3 itself (see Phase 3, section 5).
7. **Leverage**:
   - M7's gross leverage at entry notional never exceeds 100%, and peaks at 110% at market value. So the final version multiplies every position by 1.8 (not 2), giving a peak market-value gross leverage of 198%, within the spec's 200% (`figures/leverage.png`).
   - Sharpe is unchanged; return, volatility and drawdown all scale by 1.8. Average leverage is 62%: much of the time only 1–2 pairs are open, or none.

![Gross leverage of the final version](figures/leverage.png)

**Final version by year** (`results/final_yearly.csv`):

| 2017* | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026* |
|---|---|---|---|---|---|---|---|---|---|
| −4.0% | +14.1% | −6.5% | +4.1% | −5.0% | +12.4% | +6.8% | +15.7% | +15.2% | +10.0% |

(* 2017 starts in August; 2026 ends in July.)

## 5. What must also be stated honestly

- **Picking a method has its own bias**: 9 methods were tried and the one with the highest Sharpe was chosen. Every method's result is listed above; nothing is hidden.
- **The correlation limit's gain comes from one trading period, August–October 2019** (see section 4, point 1).
- **The Phase 3 luck problem still applies**: counting every combination looked at, 0.79 cannot be told apart from pure luck, and Phase 4 builds on top of it.
- **Concentrated results**: of the final version's 147 trades, the 10 most profitable contribute about 78% of the profit.
- **Weak first half**: Sharpe only 0.08 in 2017–2021, with losses in both 2019 and 2021.
- So the safer statement is: the strategy performed well in 2022–2026 and was roughly flat in 2017–2021; the overall result is promising but needs new data to confirm.
- Calculation note: within each trading period, daily returns are measured against the capital at the start of the period and compounded daily, which makes the total return slightly high (+78% over 9 years for the final version; slightly lower compounding period by period); the effect on Sharpe is under 0.01 (this is how the shared engine works, left unchanged so Phase 2 / 2.5 stay the same).
- An independent reviewer (a separate AI agent) recomputed this phase: the final Sharpe reproduces exactly; changing future prices does not affect past decisions; no look-ahead bias was found. The issues it raised (timing of the volatility target, market-value leverage, the Phase 3 luck test not counting the choice of q, the correlation limit depending on one period) have all been fixed or documented above.

## Files

```
phase4/
├── code/1_allocation.py      9 allocation methods + final version (about 5 seconds)
├── results/
│   ├── comparison.csv         ★ the main table above
│   ├── daily_returns.csv      daily returns of every method
│   ├── final_trades.csv, final_yearly.csv, final_gross.csv (gross leverage at entry notional and at market value)
│   ├── robustness_by_method.csv, robustness_stats.csv   correlation-limit robustness, luck in picking a method
│   ├── gate_log_M7.csv, gate_log_final.csv    every rejected signal and the reason
│   └── half_kelly_by_window.csv               M5 position size per period
└── figures/equity.png, sharpe_by_method.png, leverage.png
```

```bash
venv/bin/python phase4/code/1_allocation.py
```
